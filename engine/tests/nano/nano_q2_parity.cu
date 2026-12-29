// tests/nano/nano_q2_parity.cu - nano_bits_parity's part "q2": the drafter's routed experts in Q2_0 (nano_q2_grouped, GpuExpertRunner)
//   same:  d is +-1 or +-1.5 times a power of two, so the same weights exist as MXFP4: both runners' outputs, whole calls of 1 .. 256 tokens, fp16
//          and bf16 rows.  Only the order of the sums differs
//   host:  any d, against sums in F64 on the host, on both kernels
//   time:  a whole call, MXFP4 and Q2_0 in turn, picks over all 512 experts
// Weights and rows are made up.  About 2.6 GiB on the card.
#include "nano_pass2.hpp"
#include "strata/kernels/nano_experts.hpp"
#include "strata/nano/act16.hpp"
#include "strata/nano/expert_runner_gpu.hpp"

namespace {
namespace sk = strata::kernels;
namespace sn = strata::nano;
constexpr int kIn = 768, kFf = 4096, kE = 512, kMade = 16, kK = 10, kMaxT = 256;
constexpr size_t kUpQ = (size_t) kFf * (kIn / 64) * 18, kDownQ = (size_t) kIn * (kFf / 64) * 18, kUpM = (size_t) kFf * (kIn / 32) * 17, kDownM = (size_t) kIn * (kFf / 32) * 17;

float half_of(uint16_t b) { _Float16 h; std::memcpy(&h, &b, 2); return (float) h; }
float act_of(uint16_t b, bool h16) { if (h16) return half_of(b); const uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; }

struct Bench {
    nano_pass2::Rig g;
    int bad = 0;
    std::vector<uint8_t> q[2], m[2];   // up, down of the made experts
    sn::GpuExpertTable tq, tm;
    sn::GpuExpertRunner *rq = nullptr, *rm = nullptr;
    float* out = nullptr;

    void make(int which, bool any_d) {
        const size_t blocks = (which == 0 ? kUpQ : kDownQ) / 18 * kMade;
        q[which].assign(blocks * 18, 0);
        m[which].assign(blocks * 34, 0);
        for (size_t b = 0; b < blocks; ++b) {
            const int e = -8 + (int) (g.rng() % 4) - (which == 0 ? 0 : 1);
            const bool h = g.rng() & 1, neg = g.rng() & 1;
            const float d = any_d ? std::ldexp(1.0f + (float) (g.rng() % 1024) / 1024.0f, e) * (neg ? -1 : 1) : std::ldexp(h ? 1.5f : 1.0f, e) * (neg ? -1 : 1);
            const _Float16 dh = (_Float16) d;
            uint8_t* o = &q[which][b * 18];
            std::memcpy(o, &dh, 2);
            uint8_t* x = &m[which][b * 34];
            x[0] = x[17] = (uint8_t) (e + 127);
            for (int j = 0; j < 64; ++j) {
                const int c = (int) (g.rng() >> 9 & 3), v = c - 1;
                o[2 + j / 4] |= (uint8_t) (c << (2 * (j % 4)));
                const int nib = v == 0 ? 0 : ((v == 2 ? (h ? 5 : 4) : (h ? 3 : 2)) | (((v < 0) != neg) ? 8 : 0));
                x[17 * (j / 32) + 1 + j % 16] |= (uint8_t) (nib << (j % 32 < 16 ? 0 : 4));
            }
        }
    }
    uint8_t* fill(const std::vector<uint8_t>& v) {
        uint8_t* d = static_cast<uint8_t*>(g.alloc(v.size() / kMade * kE));
        CK(cudaStreamSynchronize(g.st));   // alloc's zeros go in first
        CK(cudaMemcpy(d, v.data(), v.size(), cudaMemcpyHostToDevice));
        for (int e = kMade; e < kE; e += kMade) CK(cudaMemcpyAsync(d + v.size() / kMade * (size_t) e, d, v.size(), cudaMemcpyDeviceToDevice, g.st));
        CK(cudaStreamSynchronize(g.st));
        return d;
    }
    std::vector<int32_t> picks(int T) {
        std::vector<int32_t> r;
        for (int t = 0; t < T; ++t) {
            std::vector<int32_t> a;
            while ((int) a.size() < kK) {
                const int32_t e = (int32_t) (g.rng() % 3 ? g.rng() % kE : g.rng() % 24);   // some experts often
                if (std::find(a.begin(), a.end(), e) == a.end()) a.push_back(e);
            }
            r.insert(r.end(), a.begin(), a.end());
        }
        return r;
    }
    sn::ExpertCall call(int T, const int32_t* ids, const float* w, const uint16_t* x) {
        sn::ExpertCall c;
        c.moe_ord = sn::kMoeLayers; c.T = T; c.latent_in = x; c.ids = ids; c.weights = w; c.latent_out = out; c.stream = g.st;
        return c;
    }
    void run(sn::GpuExpertRunner* r, const sn::ExpertCall& c) {
        std::string err;
        const sn::ExpertRunner er = sn::gpu_expert_runner(r);
        if (!er.begin(er.user, c, err)) { ++bad; std::printf("q2: %s\n", err.c_str()); }
    }
    std::vector<float> read(int T) {
        CK(cudaStreamSynchronize(g.st));
        std::vector<float> v((size_t) T * kIn);
        CK(cudaMemcpy(v.data(), out, v.size() * 4, cudaMemcpyDeviceToHost));
        return v;
    }
    /// the largest difference of a row in parts of the row's RMS
    void close(const std::string& what, const std::vector<float>& a, const std::vector<float>& b, double limit) {
        double worst = 0, rms = 0;
        for (size_t r = 0; r < a.size(); r += kIn) {
            double s = 0, d = 0;
            for (int i = 0; i < kIn; ++i) { s += (double) a[r + i] * a[r + i]; d = std::max(d, std::fabs((double) a[r + i] - b[r + i])); if (!std::isfinite(b[r + i])) d = 1e30; }
            s = std::sqrt(s / kIn);
            worst = std::max(worst, s > 0 ? d / s : 1e30);
            rms += s;
        }
        const bool ok = worst <= limit;
        bad += !ok;
        std::printf("q2 %-34s largest difference %.1e of a row's RMS (limit %.0e; mean RMS %.3g)%s\n", what.c_str(), worst, limit, rms / (double) (a.size() / kIn), ok ? "" : "  FAILED");
    }
    std::vector<uint16_t> rows(int T, bool h16) { return nano_pass2::Rig::to16(g.gen((size_t) T * kIn, 1.0f), h16); }
    std::vector<float> weights(int T) { std::vector<float> w((size_t) T * kK); for (auto& x : w) x = 0.02f + (float) (g.rng() % 1000) * 2e-4f; return w; }

    std::vector<float> host(int T, const std::vector<int32_t>& ids, const std::vector<float>& w, const std::vector<uint16_t>& x, bool h16) {
        auto value = [](const uint8_t* row, int j) { const uint8_t* b = row + j / 64 * 18; uint16_t d; std::memcpy(&d, b, 2); return (double) half_of(d) * (((b[2 + j % 64 / 4] >> (2 * (j % 4))) & 3) - 1); };
        std::vector<float> r((size_t) T * kIn);
        std::vector<float> mid(kFf);
        for (int t = 0; t < T; ++t) for (int k = 0; k < kK; ++k) {
            const size_t e = (size_t) (ids[(size_t) (t * kK + k)] % kMade);
            for (int i = 0; i < kFf; ++i) {
                double s = 0;
                for (int j = 0; j < kIn; ++j) s += value(&q[0][e * kUpQ + (size_t) i * (kIn / 64) * 18], j) * act_of(x[(size_t) (t * kIn + j)], h16);
                double c = s > 0 ? 16.0 * std::tanh(s / 16.0) : 0.0;
                mid[(size_t) i] = act_of(nano_pass2::Rig::to16({(float) (c * c)}, h16)[0], h16);
            }
            for (int i = 0; i < kIn; ++i) {
                double s = 0;
                for (int j = 0; j < kFf; ++j) if (mid[(size_t) j] != 0) s += value(&q[1][e * kDownQ + (size_t) i * (kFf / 64) * 18], j) * mid[(size_t) j];
                r[(size_t) (t * kIn + i)] += (float) s * w[(size_t) (t * kK + k)];
            }
        }
        return r;
    }

    int go() {
        const auto t0 = std::chrono::steady_clock::now();
        std::string err;
        out = static_cast<float*>(g.alloc((size_t) kMaxT * kIn * 4));
        for (const bool any_d : {true, false}) {   // the second set stays for the times
            make(0, any_d);
            make(1, any_d);
            tq.up[sn::kMoeLayers] = fill(q[0]);
            tq.down[sn::kMoeLayers] = fill(q[1]);
            tq.q2[sn::kMoeLayers] = true;
            rq = sn::gpu_expert_runner_create(tq, kMaxT, err);
            if (!any_d) {
                tm.up[sn::kMoeLayers] = fill(m[0]);
                tm.down[sn::kMoeLayers] = fill(m[1]);
                rm = sn::gpu_expert_runner_create(tm, kMaxT, err);
            }
            if (rq == nullptr || (!any_d && rm == nullptr)) { std::printf("q2: %s\n", err.c_str()); return 1; }
            for (const bool h16 : {true, false}) {
                sn::g_act_f16 = h16;
                const std::string f = h16 ? "fp16" : "bf16";
                if (any_d) {
                    const auto ids = picks(2); const auto w = weights(2); const auto x = rows(2, h16);
                    const auto ref = host(2, ids, w, x, h16);
                    const auto c = call(2, g.up(ids), g.up(w), g.up(x));
                    for (const int path : {sk::kNanoPathScalar, sk::kNanoPathWmma}) {
                        sk::nano_experts_force_path(path);
                        run(rq, c);
                        close("host, " + f + (path == sk::kNanoPathWmma ? ", matrix cores" : ", window"), ref, read(2), 1e-3);
                    }
                    sk::nano_experts_force_path(sk::kNanoPathAuto);
                    continue;
                }
                for (const int T : {1, 2, 3, 5, 8, 9, 40, 256}) {
                    const auto c = call(T, g.up(picks(T)), g.up(weights(T)), g.up(rows(T, h16)));
                    run(rm, c);
                    const auto a = read(T);
                    run(rq, c);
                    close("MXFP4, " + f + ", T " + std::to_string(T), a, read(T), 1e-3);
                }
            }
            if (any_d) { sn::gpu_expert_runner_destroy(rq); g.release(); out = static_cast<float*>(g.alloc((size_t) kMaxT * kIn * 4)); }
        }
        sn::g_act_f16 = true;
        for (const int T : {1, 2, 3, 8, 256}) {
            std::vector<sn::ExpertCall> c;
            for (int i = 0; i < 16; ++i) c.push_back(call(T, g.up(picks(T)), g.up(weights(T)), g.up(rows(T, true))));
            double a = 1e12, b = 1e12;
            for (int r = 0; r < 4; ++r) { a = std::min(a, g.us([&](int i) { run(rm, c[(size_t) i]); })); b = std::min(b, g.us([&](int i) { run(rq, c[(size_t) i]); })); }
            std::printf("q2 time, T %3d: a whole call MXFP4 %.1f -> Q2_0 %.1f us (%+.1f %%)\n", T, a, b, 100 * (b / a - 1));
        }
        sn::gpu_expert_runner_destroy(rq);
        sn::gpu_expert_runner_destroy(rm);
        std::printf("q2: %s, %.1f s\n", bad ? "FAILED" : "ok", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return bad;
    }
};
}  // namespace

int nano_q2_parity() {
    const bool f16 = strata::nano::g_act_f16;
    int bad;
    { Bench b; bad = b.go(); }
    strata::nano::g_act_f16 = f16;
    return bad;
}
