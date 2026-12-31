// tests/cuda/experts_parity.cu - the grouped experts of a verify window on real weights: experts of one layer of a model file, plans as a
// window has them (T tokens x K experts, part of them shared between the tokens), activations with a few very large dimensions.
//
//   experts_parity combine
//   experts_parity <model.gguf> <layer> [layer ..]
//
// combine: the end of the experts (the wait for the CPU's rows, the card's rows, the weighted sum) in one launch against the launches it
// stands for, bit for bit.  Per layer and token count: the decode-once kernels against the per-column ones (bit for bit), a hash of the output (to compare two builds)
// and microseconds a call.  The plans follow each other so that a call finds none of its weights in the card's cache, as in a window.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace k = strata::kernels;

namespace {
constexpr int KE = (int) strata::core::kCompiledGeometry.n_embd, KF = (int) strata::core::kCompiledGeometry.n_ff,
              K = (int) strata::core::kCompiledGeometry.n_expert_used;
constexpr int TM = 6, CAP = TM * K, NEXP = 200, NPLAN = 12, STRIDE = 128;   // plan q's records at q * STRIDE
static_assert(CAP + 1 <= STRIDE);
int g_fail = 0;

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("HIP error line %d: %s: %s\n", __LINE__, #x, cudaGetErrorString(e_)); std::exit(2); } } while (0)

struct Plan { int ng = 0, ne = 0; std::vector<int> gid, start, tok, dst; };
Plan route(std::mt19937& rng, int T, int share) {   // share % of a token's experts are the token's before
    std::vector<int> ids, prev;
    for (int t = 0; t < T; ++t) {
        std::vector<int> cur;
        if (t) { auto p = prev; std::shuffle(p.begin(), p.end(), rng); cur.assign(p.begin(), p.begin() + K * share / 100); }
        while ((int) cur.size() < K) { const int e = (int) (rng() % NEXP); if (std::find(cur.begin(), cur.end(), e) == cur.end()) cur.push_back(e); }
        std::shuffle(cur.begin(), cur.end(), rng);
        ids.insert(ids.end(), cur.begin(), cur.end());
        prev = cur;
    }
    Plan p;
    std::vector<int> seen;
    for (int e : ids) if (std::find(seen.begin(), seen.end(), e) == seen.end()) seen.push_back(e);
    for (int e : seen) {
        p.gid.push_back(e); p.start.push_back(p.ne);
        for (int j = 0; j < (int) ids.size(); ++j) if (ids[j] == e) { p.tok.push_back(j / K); p.dst.push_back(j); ++p.ne; }
    }
    p.start.push_back(p.ne);
    p.ng = (int) p.gid.size();
    return p;
}

template <typename T> T* dalloc(size_t n) { T* p = nullptr; CK(cudaMalloc((void**) &p, n * sizeof(T))); return p; }
template <typename T> void up(T* d, const T* h, size_t n) { CK(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice)); }
double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
unsigned long long fnv(const std::vector<float>& v) {
    unsigned long long h = 1469598103934665603ull;
    for (float f : v) { uint32_t u; std::memcpy(&u, &f, 4); h = (h ^ u) * 1099511628211ull; }
    return h;
}

struct Bench {
    cudaStream_t s;
    uint8_t* blobs = nullptr; float* x = nullptr; void* xq = nullptr; void* scr = nullptr; float* out = nullptr;
    unsigned long long* ptr; int32_t *start, *n, *dst, *tok;
    std::vector<uint8_t> hb; std::vector<float> hx;
    std::vector<Plan> plans;
    int at = 0;
    double mb = 0;
    template <typename T> T* rec(T* p) const { return p + (at % NPLAN) * STRIDE; }
    template <typename F> double time(const F& f) {   // microseconds a call, the best of three rounds
        double best = 1e30;
        const int iters = 20 * NPLAN;
        for (int r = 0; r < 3; ++r) {
            for (int i = 0; i < NPLAN; ++i, ++at) f();
            CK(cudaStreamSynchronize(s));
            const double t0 = now_us();
            for (int i = 0; i < iters; ++i, ++at) f();
            CK(cudaStreamSynchronize(s));
            best = std::min(best, (now_us() - t0) / iters);
        }
        return best;
    }
    std::vector<float> result() const {
        CK(cudaStreamSynchronize(s));
        std::vector<float> o((size_t) CAP * KE);
        CK(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost));
        return o;
    }
    void clear() { at = 0; CK(cudaMemsetAsync(out, 0xff, (size_t) CAP * KE * 4, s)); }
};

void layer(Bench& b, const strata::GgufFile& f, int l, std::mt19937& rng) {
    const strata::TensorInfo* ti[3];
    const char* role[3] = {"gate", "up", "down"};
    for (int r = 0; r < 3; ++r) {
        ti[r] = f.find("blk." + std::to_string(l) + ".ffn_" + role[r] + "_exps.weight");
        if (!ti[r]) { std::printf("no %s experts in layer %d\n", role[r], l); ++g_fail; return; }
    }
    const int gu = (int) ti[0]->type, dt = (int) ti[2]->type;
    const auto L = k::native_expert_layout(gu, dt, KE, KF);
    const size_t part[3] = {L.gu_row * KF, L.gu_row * KF, L.d_row * KE}, off[3] = {0, L.up_off, L.down_off};
    if (off[2] + part[2] > L.bytes) { std::printf("layout\n"); std::exit(1); }
    b.hb.assign((size_t) NEXP * L.bytes, 0);
    for (int e = 0; e < NEXP; ++e)
        for (int r = 0; r < 3; ++r) std::memcpy(&b.hb[(size_t) e * L.bytes + off[r]], f.tensor_data(*ti[r]) + (size_t) e * part[r], part[r]);
    b.blobs = dalloc<uint8_t>(b.hb.size());
    up(b.blobs, b.hb.data(), b.hb.size());
    std::printf("layer %d: gate/up type %d, down type %d, %d x %d, %.2f MB an expert\n", l, gu, dt, KE, KF, L.bytes / 1e6);
    for (int T : {1, 2, 3, 5}) {
        const int cap = T * K;
        b.plans.clear();
        b.mb = 0;
        for (int q = 0; q < NPLAN; ++q) {
            b.plans.push_back(route(rng, T, 40));
            const Plan& p = b.plans.back();
            b.mb += p.ng * (double) L.bytes / 1e6 / NPLAN;
            std::vector<unsigned long long> hp;
            for (int id : p.gid) { if (id < 0 || id >= NEXP) std::exit(3); hp.push_back((unsigned long long) (b.blobs + (size_t) id * L.bytes)); }
            for (int e = 0; e < p.ne; ++e) if (p.tok[e] < 0 || p.tok[e] >= T || p.dst[e] < 0 || p.dst[e] >= cap) std::exit(3);
            up(b.ptr + q * STRIDE, hp.data(), hp.size()); up(b.start + q * STRIDE, p.start.data(), p.start.size());
            up(b.n + q * STRIDE, &p.ng, 1); up(b.dst + q * STRIDE, p.dst.data(), p.ne); up(b.tok + q * STRIDE, p.tok.data(), p.ne);
        }
        auto quant = [&] { k::quantize_q8_1_rows(b.x, T, KE, b.xq, b.s); };
        auto call = [&](bool old, int phase) {
            k::iq_set_old_kernels(old);
            k::native_expert_set_mode(-1, phase);
            k::native_expert_grouped(L, b.rec(b.ptr), b.rec(b.start), b.rec(b.n), b.rec(b.dst), b.rec(b.tok), cap, cap, b.xq, b.scr, b.out, b.s);
            k::iq_set_old_kernels(false);
            k::native_expert_set_mode(-1, 0);
        };
        quant();
        b.clear(); call(true, 0); const auto a = b.result();
        b.clear(); call(false, 0); const auto c = b.result();
        const bool same = std::memcmp(a.data(), c.data(), a.size() * 4) == 0;
        if (!same) ++g_fail;
        const double all = b.time([&] { quant(); call(false, 0); });
        std::printf("  T %d: %4.1f experts %5.1f MB  %s, hash %016llx;  %6.1f us a call = %3.0f GB/s (gate/up, SwiGLU %.1f, down %.1f); per column %.1f\n", T, b.mb * 1e6 / L.bytes, b.mb,
                    same ? "same bits as per column" : "FAIL: other bits", fnv(c), all, b.mb / all * 1e3, b.time([&] { call(false, 1); }), b.time([&] { call(false, 2); }),
                    b.time([&] { quant(); call(true, 0); }));
    }
    cudaFree(b.blobs);
}

// ---- the end of the experts
void combine_test() {
    constexpr int TX = k::kVerifyMaxT, R = TX * K;
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto fill = [&](std::vector<float>& v) {
        for (auto& f : v) { const uint32_t r = rng(); f = r % 16 == 0 ? -0.0f : r % 16 == 1 ? 0.0f : r % 97 == 2 ? nd(rng) * 1e30f : nd(rng); }
    };
    float *cpu = nullptr, *hits = dalloc<float>((size_t) R * KE), *parts = dalloc<float>((size_t) R * KE), *w = dalloc<float>(R), *sh = dalloc<float>((size_t) TX * KE),
          *out = dalloc<float>((size_t) (TX + 1) * KE);   // one row more: nothing may be written there
    uint32_t* flag = nullptr;
    CK(cudaHostAlloc((void**) &cpu, (size_t) R * KE * 4, cudaHostAllocMapped));
    CK(cudaHostAlloc((void**) &flag, 64, cudaHostAllocMapped));
    float* dcpu = nullptr; uint32_t* dflag = nullptr;
    CK(cudaHostGetDevicePointer((void**) &dcpu, cpu, 0));
    CK(cudaHostGetDevicePointer((void**) &dflag, flag, 0));
    int32_t *dst = dalloc<int32_t>(R), *count = dalloc<int32_t>(1);
    std::vector<float> hv((size_t) R * KE), cv(hv.size()), wv(R), sv((size_t) TX * KE);
    fill(hv); fill(cv); fill(sv);
    for (auto& f : wv) f = std::fabs(nd(rng));
    up(hits, hv.data(), hv.size()); up(w, wv.data(), wv.size()); up(sh, sv.data(), sv.size());
    std::memcpy(cpu, cv.data(), cv.size() * 4);
    uint32_t seq = 1;
    *flag = 0;
    auto old = [&](int n, uint32_t v) {
        k::copy_rows_from_mapped_after(dflag, v, parts, dcpu, (int64_t) n * K, KE, dst, count, s);
        if (n > 1) k::native_moe_combine_multi_hits_added(parts, hits, dst, count, w, sh, out, KE, K, n, s);
        else { k::moe_hit_add(parts, hits, dst, count, (int64_t) n * K, KE, s); k::native_moe_combine(parts, w, sh, out, KE, K, s); }
    };
    auto now = [&](int n, uint32_t v) { k::native_moe_combine_cpu_rows(dflag, v, dcpu, hits, dst, count, w, sh, out, KE, K, n, s); };
    auto get = [&](auto&& f, int n, bool late) {
        CK(cudaMemsetAsync(out, 0xff, (size_t) (TX + 1) * KE * 4, s));
        CK(cudaStreamSynchronize(s));
        if (late) std::memset(cpu, 0xff, cv.size() * 4);   // the CPU's rows and then the flag come after the launch
        else *flag = seq;
        f(n, seq);
        if (late) {
            CK(cudaStreamQuery(s) == cudaErrorNotReady ? cudaSuccess : cudaErrorInvalidValue);
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            std::memcpy(cpu, cv.data(), cv.size() * 4);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) flag = seq;
        }
        CK(cudaStreamSynchronize(s));
        ++seq;
        std::vector<float> o((size_t) (TX + 1) * KE);
        CK(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost));
        return o;
    };
    auto same = [](const std::vector<float>& a, const std::vector<float>& b) { return std::memcmp(a.data(), b.data(), a.size() * 4) == 0; };
    int cases = 0, bad = 0;
    for (int n = 1; n <= TX; ++n) {
        if (!k::native_moe_combine_cpu_rows_supported(dcpu, hits, sh, out, KE, K, n)) { std::printf("combine: not supported at n %d\n", n); ++g_fail; return; }
        for (int c = 0; c < 8; ++c) {
            std::vector<int32_t> rows(n * K), d(R, 0x7fffffff);   // what lies behind *count is not an entry
            for (int i = 0; i < n * K; ++i) rows[i] = i;
            std::shuffle(rows.begin(), rows.end(), rng);
            const int32_t nh = c == 0 ? 0 : c == 1 ? n * K : c == 2 ? 1 : c == 3 ? n * K - 1 : (int32_t) (rng() % (uint32_t) (n * K + 1));
            std::copy(rows.begin(), rows.begin() + nh, d.begin());
            up(dst, d.data(), d.size()); up(count, &nh, 1);
            const auto a = get(old, n, false), b = get(now, n, c % 2 == 0);
            ++cases;
            if (!same(a, b)) { ++bad; std::printf("  n %d, %d of %d rows on the card: other bits\n", n, nh, n * K); }
            for (int i = 0; i < KE; ++i) { uint32_t u; std::memcpy(&u, &b[(size_t) n * KE + i], 4); if (u != 0xffffffffu) { ++bad; std::printf("  n %d: wrote behind its rows\n", n); break; } }
        }
    }
    // the comparison sees one row taken from the other side
    int32_t d[K]; for (int i = 0; i < K; ++i) d[i] = i;
    int32_t nh = 4;
    up(dst, d, K); up(count, &nh, 1);
    const auto a = get(old, 1, false);
    nh = 5; up(count, &nh, 1);
    const bool seen = !same(a, get(now, 1, false));
    if (!seen) ++bad;
    std::printf("combine: %d cases, n 1 .. %d: %s; control %s\n", cases, TX, bad ? "FAIL" : "same bits", seen ? "seen" : "NOT SEEN");
    g_fail += bad;
    *flag = 0xffffffffu;
    for (int n : {1, 2, 3, 5}) {
        nh = n * K * 5 / 8;
        std::vector<int32_t> r(n * K);
        for (int i = 0; i < n * K; ++i) r[i] = i;
        std::shuffle(r.begin(), r.end(), rng);
        up(dst, r.data(), r.size()); up(count, &nh, 1);
        auto time = [&](auto&& f) {
            double best = 1e30;
            for (int q = 0; q < 4; ++q) {
                const double t0 = now_us();
                for (int i = 0; i < 200; ++i) f(n, 1);
                CK(cudaStreamSynchronize(s));
                best = std::min(best, (now_us() - t0) / 200);
            }
            return best;
        };
        std::printf("  n %d, %d of %d rows from the CPU: %.1f us before, %.1f us in one launch\n", n, n * K - nh, n * K, time(old), time(now));
    }
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc == 2 && std::string(argv[1]) == "combine") {
        combine_test();
        std::printf("experts_parity: %d failures\n", g_fail);
        return g_fail ? 1 : 0;
    }
    if (argc < 3) { std::printf("experts_parity combine | <model.gguf> <layer> [layer ..]\n"); return 1; }
    strata::GgufFile f(argv[1]);
    Bench b;
    CK(cudaStreamCreate(&b.s));
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> scale(KE);
    for (auto& v : scale) v = std::exp(0.6f * nd(rng));
    for (int i = 0; i < 6; ++i) scale[rng() % KE] = 25.f;   // the few very large dimensions of a hidden state
    b.hx.resize((size_t) TM * KE);
    for (int t = 0; t < TM; ++t) for (int i = 0; i < KE; ++i) b.hx[(size_t) t * KE + i] = nd(rng) * scale[i];
    b.x = dalloc<float>(b.hx.size());
    up(b.x, b.hx.data(), b.hx.size());
    b.xq = dalloc<uint8_t>(b.hx.size() / 32 * 36);
    b.scr = dalloc<uint8_t>(k::native_expert_scratch_bytes(CAP, KF));
    b.out = dalloc<float>((size_t) CAP * KE);
    b.ptr = dalloc<unsigned long long>(NPLAN * STRIDE); b.start = dalloc<int32_t>(NPLAN * STRIDE); b.n = dalloc<int32_t>(NPLAN * STRIDE);
    b.dst = dalloc<int32_t>(NPLAN * STRIDE); b.tok = dalloc<int32_t>(NPLAN * STRIDE);
    for (int i = 2; i < argc; ++i) layer(b, f, std::atoi(argv[i]), rng);
    std::printf("experts_parity: %d failures\n", g_fail);
    return g_fail ? 1 : 0;
}
