// tests/cuda/experts_parity.cu - the grouped experts of a verify window on real weights: experts of one layer of a model file, plans as a
// window has them (T tokens x K experts, part of them shared between the tokens), activations with a few very large dimensions.
//
//   experts_parity <model.gguf> <layer> [layer ..]
//
// Per layer and token count: the decode-once kernels against the per-column ones (bit for bit), a hash of the output (to compare two builds)
// and microseconds a call.  The plans follow each other so that a call finds none of its weights in the card's cache, as in a window.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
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
        std::printf("  T %d: %4.1f experts %5.1f MB  %s, hash %016llx;  %6.1f us a call = %3.0f GB/s (gate/up %.1f, + SwiGLU %.1f, down %.1f); per column %.1f\n", T, b.mb * 1e6 / L.bytes, b.mb,
                    same ? "same bits as per column" : "FAIL: other bits", fnv(c), all, b.mb / all * 1e3, b.time([&] { call(false, 3); }), b.time([&] { call(false, 1); }), b.time([&] { call(false, 2); }),
                    b.time([&] { quant(); call(true, 0); }));
    }
    cudaFree(b.blobs);
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) { std::printf("experts_parity <model.gguf> <layer> [layer ..]\n"); return 1; }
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
