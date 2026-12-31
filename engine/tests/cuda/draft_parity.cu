// tests/cuda/draft_parity.cu - the MTP drafter's joined launches (draft_kernels.hpp, q8_products.hpp, q8_experts_row) on its real weights,
// against the launches they stand for: the error of both against double precision, the same tokens, microseconds.
//
//   draft_parity <drafter's folder: dense.bin, dense.txt, experts.bin> <model.gguf>
//                [parts: any of i(nputs) p(roducts) a(ttention's inputs) r(eads) e(xperts) h(ead) t(oken)]
//
// The experts' part launches one kernel at a time: its address ranges are checked against the buffers before it starts, its ids and plan are
// copied back and checked before the next one does.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dec_attention.hpp"
#include "strata/kernels/dec_hc.hpp"
#include "strata/kernels/draft_kernels.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/q8_experts.hpp"
#include "strata/kernels/q8_products.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {
constexpr auto G = strata::core::kCompiledGeometry;
constexpr int N = (int) G.n_embd, F = (int) G.n_ff, HC = 4, K = (int) G.n_expert_used, NX = (int) G.n_expert, LR = (int) G.hc_lr;
constexpr int KV = 512, Q = 8192, O = 4096, TM = 5;   // Qwen4-35B's attention widths
constexpr float EPS = 1e-6f;
int g_fail = 0;
cudaStream_t s;

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("HIP error line %d: %s: %s\n", __LINE__, #x, cudaGetErrorString(e_)); std::exit(2); } } while (0)
void check(bool ok, const char* what) { if (!ok) { ++g_fail; std::printf("  FAIL %s\n", what); } }
std::map<const uint8_t*, size_t> g_buf;   // every buffer of the card and its size
template <typename T> T* dalloc(size_t n) {   // with 256 bytes behind it that must stay as they are
    T* p = nullptr;
    CK(cudaMalloc((void**) &p, n * sizeof(T) + 256));
    g_buf[(const uint8_t*) p] = n * sizeof(T);
    CK(cudaMemset(p, 0xff, n * sizeof(T) + 256));
    CK(cudaStreamSynchronize(nullptr));
    return p;
}
void dfree(const void* p) { CK(cudaStreamSynchronize(s)); g_buf.erase((const uint8_t*) p); CK(cudaFree((void*) p)); }   // nothing runs then
template <typename T> T* upload(const std::vector<T>& v) { T* p = dalloc<T>(v.size()); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <typename T> std::vector<T> down(const T* p, size_t n) { CK(cudaStreamSynchronize(s)); std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
template <typename T> bool guard(const T* p, size_t n) {
    const auto v = down((const uint8_t*) (p + n), 256);
    return std::all_of(v.begin(), v.end(), [](uint8_t b) { return b == 0xff; });
}
struct Range { const void* p; size_t bytes; };
template <typename T> Range r(const T* p, size_t n) { return {p, n * sizeof(T)}; }
bool inside(const Range& a) {
    auto it = g_buf.upper_bound((const uint8_t*) a.p);
    if (it == g_buf.begin()) return false;
    --it;
    return (const uint8_t*) a.p + a.bytes <= it->first + it->second;
}
void stop(const char* what, const char* why) { std::printf("not launched on: %s: %s\n", what, why); std::exit(3); }
double us(const std::function<void()>& f) {   // microseconds a call, the best of three rounds
    double best = 1e30;
    for (int r = 0; r < 3; ++r) {
        for (int i = 0; i < 10; ++i) f();
        CK(cudaStreamSynchronize(s));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 200; ++i) f();
        CK(cudaStreamSynchronize(s));
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200);
    }
    return best;
}
double rel(const std::vector<float>& o, const std::vector<double>& ref) {
    double a = 0, b = 0;
    for (size_t i = 0; i < ref.size(); ++i) { a += (o[i] - ref[i]) * (o[i] - ref[i]); b += ref[i] * ref[i]; }
    return std::sqrt(a / b);
}
double half_d(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    return (h & 0x8000 ? -1.0 : 1.0) * (e ? std::ldexp(1024.0 + m, e - 25) : std::ldexp((double) m, -24));
}
double bf(uint16_t h) { const uint32_t u = (uint32_t) h << 16; float f; std::memcpy(&f, &u, 4); return f; }
// y[r] = w_r . x[at ..], Q8_0 rows
std::vector<double> prod(const uint8_t* w, const std::vector<double>& x, size_t at, int n_in, int n_out) {
    std::vector<double> y((size_t) n_out);
    for (int r = 0; r < n_out; ++r) {
        double a = 0;
        for (int b = 0; b < n_in / 32; ++b, w += 34) {
            uint16_t h;
            std::memcpy(&h, w, 2);
            double t = 0;
            for (int i = 0; i < 32; ++i) t += (double) (int8_t) w[2 + i] * x[at + (size_t) b * 32 + i];
            a += half_d(h) * t;
        }
        y[r] = a;
    }
    return y;
}
std::vector<double> wide(const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); }

struct Tensor { size_t off = 0, bytes = 0; };
std::map<std::string, Tensor> g_t;
std::vector<uint8_t> g_dense;
uint8_t* g_dev = nullptr;
template <typename T = void> const T* dev(const char* n) { return (const T*) (g_dev + g_t.at(n).off); }
const uint8_t* host(const char* n) { return g_dense.data() + g_t.at(n).off; }

std::vector<float> hidden(std::mt19937& rng, int rows, int cols) {   // a few very large dimensions, as a hidden state has them
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> scale(cols), x((size_t) rows * cols);
    for (auto& v : scale) v = std::exp(0.6f * nd(rng));
    for (int i = 0; i < 6; ++i) scale[rng() % cols] = 25.f;
    for (int r = 0; r < rows; ++r) for (int i = 0; i < cols; ++i) x[(size_t) r * cols + i] = nd(rng) * scale[i];
    return x;
}
void line(const std::string& what, double e_old, double e_new, double t_old, double t_new) {
    const bool ok = e_new < e_old && e_new < 1e-5;
    if (!ok) ++g_fail;
    std::printf("%-44s error %.2e -> %.2e   %6.1f -> %6.1f us%s\n", what.c_str(), e_old, e_new, t_old, t_new, ok ? "" : "   FAIL");
}

// ---- the two inputs
std::vector<double> normed(const std::vector<double>& v, const float* g) {
    double q = 0;
    for (double a : v) q += a * a;
    q = 1 / std::sqrt(q / v.size() + EPS);
    std::vector<double> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = v[i] * q * g[i];
    return o;
}
void inputs(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 0.02f);
    constexpr int V = 64;
    std::vector<uint16_t> table((size_t) V * N);
    for (auto& w : table) { const float f = nd(rng) * (rng() % 200 == 0 ? 20.f : 1.f); uint32_t u; std::memcpy(&u, &f, 4); w = (uint16_t) (u >> 16); }
    const auto hx = hidden(rng, TM * HC, N);
    const std::vector<int32_t> tok{5, 63, 0, 17, 63};   // TM of them, each below V
    static_assert(TM == 5);
    uint16_t* mt = nullptr;   // the table lies in the host's memory, as the engine's does
    CK(cudaHostAlloc((void**) &mt, table.size() * 2, cudaHostAllocMapped));
    std::memcpy(mt, table.data(), table.size() * 2);
    int32_t* mw = nullptr;
    CK(cudaHostAlloc((void**) &mw, 256, cudaHostAllocMapped));
    for (int i = 0; i < 64; ++i) mw[i] = 1000 + i;
    auto* x = upload(hx); auto* dt = upload(tok);
    auto *emb = dalloc<float>(TM * N), *en = dalloc<float>(TM * N), *e2 = dalloc<float>(TM * N), *hn = dalloc<float>(TM * HC * N), *h2 = dalloc<float>(TM * HC * N),
         *R = dalloc<float>(TM * HC * N), *R1 = dalloc<float>(TM * HC * N);
    auto* xq = dalloc<uint8_t>(k::native_q8_1_bytes(N, 8));
    auto *c0 = dalloc<int32_t>(64), *c1 = dalloc<int32_t>(64);
    const float *ge = dev<float>("pre_fc_norm_embedding.weight"), *gh = dev<float>("pre_fc_norm_hidden.weight");
    const void *we = dev("fc_embedding.weight"), *wh = dev("fc_hidden.weight");
    for (const bool streams : {false, true})
        for (int T = 1; T <= TM; ++T) {
            auto old = [&] {
                k::iq_embed_rows(30, mt, (size_t) N * 2, dt, T, N, emb, s);
                k::native_qsa_rms_norm_weighted(emb, ge, en, N, T, EPS, s);
                k::native_quantize_q8_1(en, xq, N, T, s);
                k::native_mmvq(8, we, xq, e2, N, N, T, s);
                if (streams) k::native_qsa_rms_norm_grouped(x, gh, hn, N, HC, T * HC, EPS, s);
                else k::native_qsa_rms_norm_weighted(x, gh, hn, HC * N, T, EPS, s);
                for (int c = 0; c < T * HC; c += 8) {
                    const int nc = std::min(8, T * HC - c);
                    k::native_quantize_q8_1(hn + (size_t) c * N, xq, N, nc, s);
                    k::native_mmvq(8, wh, xq, h2 + (size_t) c * N, N, N, nc, s);
                }
                k::add_streams_broadcast(h2, e2, R, N, HC, T, s);
            };
            k::DraftInputs in;
            in.table = mt; in.tok = dt; in.emb_gamma = ge; in.emb_out = en; in.hidden = x; in.hidden_gamma = gh; in.hidden_out = hn; in.per_stream = streams;
            in.copies[0] = {c0, mw, 5}; in.copies[1] = {c1, mw + 16, 17}; in.n_copies = 2;
            auto fresh = [&] { k::draft_inputs(in, T, EPS, s); k::draft_input_products(wh, we, hn, en, R1, T, s); };
            std::vector<double> ref;
            const float *hge = (const float*) host("pre_fc_norm_embedding.weight"), *hgh = (const float*) host("pre_fc_norm_hidden.weight");
            for (int t = 0; t < T; ++t) {
                std::vector<double> e(N), h((size_t) HC * N);
                for (int i = 0; i < N; ++i) e[i] = bf(table[(size_t) tok[t] * N + i]);
                for (int i = 0; i < HC * N; ++i) h[i] = hx[(size_t) t * HC * N + i];
                e = normed(e, hge);
                if (streams) for (int c = 0; c < HC; ++c) { const auto o = normed({h.begin() + c * N, h.begin() + (c + 1) * N}, hgh + c * N); std::copy(o.begin(), o.end(), h.begin() + c * N); }
                else h = normed(h, hgh);
                const auto ye = prod(host("fc_embedding.weight"), e, 0, N, N);
                for (int c = 0; c < HC; ++c) { const auto y = prod(host("fc_hidden.weight"), h, (size_t) c * N, N, N); for (int i = 0; i < N; ++i) ref.push_back(y[i] + ye[i]); }
            }
            old(); const auto a = down(R, ref.size());
            fresh(); const auto b = down(R1, ref.size());
            if (!streams && T == 2) {   // the same rows as F32 values
                k::DraftInputs f = in;
                f.table = nullptr; f.emb = emb;
                k::draft_inputs(f, T, EPS, s); k::draft_input_products(wh, we, hn, en, R1, T, s);
                check(down(R1, ref.size()) == b, "inputs: F32 embeddings");
            }
            line("inputs, " + std::to_string(T) + " token(s)" + (streams ? ", a norm a stream" : ""), rel(a, ref), rel(b, ref), us(old), us(fresh));
        }
    const auto v0 = down(c0, 6), v1 = down(c1, 18);
    check(v0[0] == 1000 && v0[4] == 1004 && v0[5] == -1 && v1[0] == 1016 && v1[16] == 1032 && v1[17] == -1, "inputs: the small copies");
    check(guard(R1, TM * HC * N) && guard(hn, TM * HC * N) && guard(en, TM * N), "inputs: written past the end");
    for (void* p : {(void*) x, (void*) dt, (void*) emb, (void*) en, (void*) e2, (void*) hn, (void*) h2, (void*) R, (void*) R1, (void*) xq, (void*) c0, (void*) c1}) dfree(p);
    CK(cudaFreeHost(mt)); CK(cudaFreeHost(mw));
}

// ---- products of one input: the first p.T of its rows
struct P { const uint8_t* host; const void* dev; int n_out, T; };
void products(const std::string& what, const std::vector<P>& parts, int n_in, int T, std::mt19937& rng) {
    const auto hx = hidden(rng, T, n_in);
    auto* x = upload(hx);
    auto* xq = dalloc<uint8_t>(k::native_q8_1_bytes(n_in, T));
    std::vector<float*> y0, y1;
    std::vector<k::Q8Part> q;
    for (const P& p : parts) {
        if (p.T > T) std::exit(3);
        y0.push_back(dalloc<float>((size_t) p.T * p.n_out)); y1.push_back(dalloc<float>((size_t) p.T * p.n_out));
        q.push_back({p.dev, x, n_in, y1.back(), p.n_out, p.n_out, p.T});
    }
    auto old = [&] { k::native_quantize_q8_1(x, xq, n_in, T, s); for (size_t i = 0; i < parts.size(); ++i) k::native_mmvq(8, parts[i].dev, xq, y0[i], n_in, parts[i].n_out, parts[i].T, s); };
    auto fresh = [&] { k::q8_products(q.data(), (int) q.size(), n_in, s); };
    for (const k::Q8Part& p : q) if (!inside({p.w, (size_t) p.n_out * (n_in / 32 * 34)}) || !inside(r(p.x, (size_t) p.T * n_in)) || !inside(r(p.y, (size_t) p.T * p.n_out))) stop(what.c_str(), "an address outside its buffer");
    old(); fresh();
    double e0 = 0, e1 = 0;
    const auto xd = wide(hx);
    for (size_t i = 0; i < parts.size(); ++i) {
        const P& p = parts[i];
        std::vector<double> ref;
        for (int t = 0; t < p.T; ++t) { const auto y = prod(p.host, xd, (size_t) t * n_in, n_in, p.n_out); ref.insert(ref.end(), y.begin(), y.end()); }
        const auto a = down(y0[i], ref.size()), b = down(y1[i], ref.size());
        e0 = std::max(e0, rel(a, ref)); e1 = std::max(e1, rel(b, ref));
        check(guard(y1[i], ref.size()), "products: written past the end");
        auto wrong = b;   // the control: each value in its neighbour's place
        std::rotate(wrong.begin(), wrong.begin() + 1, wrong.end());
        check(rel(wrong, ref) > 1e-2, "products: the control was not seen");
        if (parts.size() > 1 || T > 1) {   // each row in a launch of its own: the same bits
            bool same = true;
            auto* one = dalloc<float>(p.n_out);
            for (int t = 0; t < p.T; ++t) {
                const k::Q8Part o{p.dev, x + (size_t) t * n_in, n_in, one, p.n_out, p.n_out, 1};
                k::q8_products(&o, 1, n_in, s);
                const auto v = down(one, p.n_out);
                same = same && std::memcmp(v.data(), b.data() + (size_t) t * p.n_out, v.size() * 4) == 0;
            }
            check(same, "products: the bits depend on the launch");
            dfree(one);
        }
    }
    line(what, e0, e1, us(old), us(fresh));
    for (float* p : y0) dfree(p);
    for (float* p : y1) dfree(p);
    dfree(x); dfree(xq);
}

void same_line(const std::string& what, bool ok, double t_old, double t_new) {
    if (!ok) ++g_fail;
    std::printf("%-44s %-28s %6.1f -> %6.1f us\n", what.c_str(), ok ? "the same bits" : "FAIL, other bits", t_old, t_new);
}

// ---- the attention's inputs: norms, rotations, the append to the ring of the last cells and to the host's copy
struct Kv {   // one side's K/V
    uint16_t *k, *v, *hk, *hv, *dk, *dv;   // h: the host's copy for the CPU, d: its addresses for the card
    size_t n, host;
    Kv(const std::vector<uint16_t>& pool, size_t h) : n(pool.size()), host(h) {
        k = upload(pool); v = upload(pool);
        CK(cudaHostAlloc((void**) &hk, h * 2, cudaHostAllocMapped)); CK(cudaHostAlloc((void**) &hv, h * 2, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer((void**) &dk, hk, 0)); CK(cudaHostGetDevicePointer((void**) &dv, hv, 0));
        std::memset(hk, 0x5A, h * 2); std::memset(hv, 0x5A, h * 2);
    }
    void release() { dfree(k); dfree(v); CK(cudaFreeHost(hk)); CK(cudaFreeHost(hv)); }
};
void prepare(std::mt19937& rng) {
    k::native_qsa_set_enabled(true); k::native_rope_set_enabled(true);
    const auto sh = k::qsa_real_shapes();
    const int NH = (int) sh.n_head, NKV = (int) sh.n_head_kv, HD = (int) sh.head_dim, PG = (int) sh.page_size, T = 8, KO = NKV * HD;
    if (NH * 2 * HD != Q || KO != KV) { std::printf("not these attention widths\n"); return; }
    const int slots = (32768 + 4 * T + 64) / PG, blocks = 10000, cells = blocks * PG;   // --mtp-window 32768
    const size_t page = (size_t) NKV * PG * HD;
    std::vector<uint16_t> pool((size_t) slots * page);
    for (auto& e : pool) e = (uint16_t) ((rng() & 0x83ff) | ((12 + rng() % 4) << 10));   // fp16 of 0.125 .. 2, both signs
    Kv a(pool, (size_t) blocks * page), b(pool, (size_t) blocks * page);
    std::vector<int32_t> tb(blocks);
    for (int i = 0; i < blocks; ++i) tb[i] = i % slots;   // the ring
    auto* table = upload(tb);
    const auto hq = hidden(rng, T * NH, 2 * HD), hk = hidden(rng, T * NKV, HD), hv = hidden(rng, T * NKV, HD);
    auto *qf = upload(hq), *kc = upload(hk), *k1 = upload(hk), *vc = upload(hv), *q0 = dalloc<float>(NH * HD), *q1 = dalloc<float>(NH * HD);
    auto *st = dalloc<int32_t>(T * k::kStepCount), *pos = dalloc<int32_t>(T * NH);
    const float *qn = dev<float>("self_attn.q_norm.weight"), *kn = dev<float>("self_attn.k_norm.weight");
    const auto scaling = k::rope_scaling();
    const k::KvHostPools ha{a.dk, a.dv}, hb{b.dk, b.dv};
    auto old_kv = [&](int n) {
        k::native_qsa_rms_norm_weighted(kc, kn, kc, HD, n * NKV, EPS, s);
        for (int t = 0; t < n; ++t) k::native_rope_apply(kc + (size_t) t * KO, kc + (size_t) t * KO, NKV, HD, 64, scaling, pos + t * NH, s);
        k::kv_append_steps(a.k, a.v, table, st, k::kStepCount, kc, vc, KO, n, sh, s, &ha);
    };
    auto old_q = [&](int t) {
        CK(cudaMemcpy2DAsync(q0, (size_t) HD * 4, qf, (size_t) HD * 8, (size_t) HD * 4, NH, cudaMemcpyDeviceToDevice, s));
        k::native_qsa_rms_norm_weighted(q0, qn, q0, HD, NH, EPS, s);
        k::native_rope_apply(q0, q0, NH, HD, 64, scaling, pos + t * NH, s);
    };
    auto joined = [&](bool q, bool kv, int n, int t, float eps) {
        k::DecAttnPrepare p;
        if (q) { p.q_full = qf; p.q_norm = qn; p.q = q1; }
        if (kv) { p.k = k1; p.k_norm = kn; p.v = vc; p.k_pool = b.k; p.v_pool = b.v; p.page_table = table; p.host = hb; }
        p.steps = st + t * k::kStepCount; p.max_cells = cells;
        if (!k::dec_attn_prepare(p, n, eps, sh, scaling, s)) stop("prepare", "it does not take the drafter's form");
    };
    auto cell = [&](int p0) {   // the step rows of cells p0 .., as the drafter stages them; every address of the launches behind it
        std::vector<int32_t> h((size_t) T * k::kStepCount), hp((size_t) T * NH);
        for (int t = 0; t < T; ++t) {
            const int c = p0 + t, i = t * k::kStepCount;
            if (c < 0 || c >= cells) stop("attention", "a cell outside the K/V");
            h[i] = c; h[i + 1] = c + 1; h[i + 2] = (c + 1) / 4; h[i + 3] = c + 1;
            for (int j = 0; j < NH; ++j) hp[(size_t) t * NH + j] = c;
            const int bl = c / PG;
            if (bl >= blocks || tb[bl] < 0 || !inside(r(a.k + (size_t) tb[bl] * page, page)) || !inside(r(b.v + (size_t) tb[bl] * page, page)) || ((size_t) bl + 1) * page > a.host) stop("attention", "an address outside the K/V");
        }
        CK(cudaMemcpy(st, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(pos, hp.data(), hp.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice));
    };
    auto equal = [&](const auto* x, const auto* y, size_t n) { const auto u = down(x, n), v = down(y, n); return std::memcmp(u.data(), v.data(), n * sizeof(u[0])) == 0; };
    auto stores = [&] { return equal(a.k, b.k, a.n) && equal(a.v, b.v, a.n) && std::memcmp(a.hk, b.hk, a.host * 2) == 0 && std::memcmp(a.hv, b.hv, a.host * 2) == 0; };
    bool step1 = true, rows = true;
    for (const int p0 : {0, 3, 1000, 8191, 32766, 32863, 39980}) {
        cell(p0);   // a step: one token's query, key and value
        old_kv(1); old_q(0); joined(true, true, 1, 0, EPS);
        step1 = step1 && equal(q0, q1, NH * HD) && stores();
        for (int n = 2; n <= T; ++n) {   // a round: n tokens' keys and values, then the query of one of them
            cell(p0);
            old_kv(n); joined(false, true, n, 0, EPS);
            old_q(n - 2); joined(true, false, 1, n - 2, EPS);
            rows = rows && equal(q0, q1, NH * HD) && stores();
        }
    }
    check(down(k1, hk.size()) == hk, "attention: the products were changed");
    cell(1000); old_q(0); joined(true, false, 1, 0, 1e-2f);   // the control
    check(!equal(q0, q1, NH * HD), "attention: the control was not seen");
    check(guard(b.k, b.n) && guard(b.v, b.n) && guard(q1, NH * HD), "attention: written past the end");
    cell(1000);
    same_line("norms, rotations, append (6 -> 1 launches)", step1, us([&] { old_kv(1); old_q(0); }), us([&] { joined(true, true, 1, 0, EPS); }));
    for (const int n : {2, 5}) same_line("  a round of " + std::to_string(n) + " tokens (" + std::to_string(5 + n) + " -> 2)", rows, us([&] { old_kv(n); old_q(1); }), us([&] { joined(false, true, n, 0, EPS); joined(true, false, 1, 1, EPS); }));
    CK(cudaStreamSynchronize(s));
    a.release(); b.release();
}

// ---- the three hyper-connection reads, each in the form the drafter asks for
struct Off { double d = 0, r = 0; void add(const std::vector<float>& o, const std::vector<double>& ref) { for (size_t i = 0; i < ref.size(); ++i) { d += (o[i] - ref[i]) * (o[i] - ref[i]); r += ref[i] * ref[i]; } } double rel() const { return std::sqrt(d / r); } };
void reads(std::mt19937& rng) {
    constexpr int D = HC * N, T = 8, SETS = 12;   // 12 x 8 tokens: 384 injections, enough for their error's mean
    auto *R = dalloc<float>(T * D), *bo = dalloc<float>(T * N), *inj = dalloc<float>(T * HC), *mix = dalloc<float>(T * N), *io = dalloc<float>(T * HC), *lo = dalloc<float>(T * LR), *rs = dalloc<float>(T * HC),
         *xn = dalloc<float>(T * D);
    struct Form { const char *what, *name; bool inject, write; };
    for (const Form& f : {Form{"read of the attention", "attn_hyper_connection", true, false}, Form{"read of the experts, with a write", "mlp_hyper_connection", true, true},
                          Form{"last read, with a write, no injection", "hyper_connection_mixer", false, true}}) {
        const std::string nm(f.name), wn = nm + ".hc_norm.weight", wd = nm + ".input_mix_weight_down.weight", wu = nm + ".input_mix_weight_up.weight", wi = nm + ".block_inject_weight.weight";
        if (g_t.at(wd).bytes != (size_t) LR * D * 2 || g_t.at(wu).bytes != (size_t) LR * D * 2 || g_t.at(wn).bytes != (size_t) D * 4 || (f.inject && g_t.at(wi).bytes != (size_t) HC * D * 2)) stop(f.what, "a weight of another size");
        k::FusedGrArgs x[T];
        for (int t = 0; t < T; ++t) {
            x[t].R = x[t].R_out = R + (size_t) t * D; x[t].apply = f.write;   // in place, as the drafter's
            if (f.write) { x[t].bo_prev = bo + (size_t) t * N; x[t].inj_prev = inj + t * HC; }
            x[t].w_norm = dev<float>(wn.c_str()); x[t].w_down = dev<uint16_t>(wd.c_str()); x[t].w_up = dev<uint16_t>(wu.c_str());
            if (f.inject) x[t].w_inject = dev<uint16_t>(wi.c_str());
            x[t].eps = EPS; x[t].lo = lo + (size_t) t * LR; x[t].rs = rs + t * HC; x[t].inject_out = io + t * HC; x[t].mixed = mix + (size_t) t * N;
        }
        const float* hn = (const float*) host(wn.c_str());
        const auto *hd = (const uint16_t*) host(wd.c_str()), *hu = (const uint16_t*) host(wu.c_str()), *hw = f.inject ? (const uint16_t*) host(wi.c_str()) : nullptr;
        std::vector<float> fd((size_t) LR * D), fu((size_t) LR * D), hr, hb, hi;
        for (size_t i = 0; i < fd.size(); ++i) { fd[i] = (float) bf(hd[i]); fu[i] = (float) bf(hu[i]); }
        auto fill = [&] {
            CK(cudaMemcpy(R, hr.data(), hr.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemsetAsync(io, 0xff, T * HC * 4, s)); CK(cudaStreamSynchronize(s));
        };
        auto fresh = [&](int first, int n) { if (!k::dec_hc_read(x + first, n, xn, s)) stop(f.what, "not launched"); };
        struct Got { std::vector<float> m, i, r; };
        auto got = [&] { return Got{down(mix, T * N), down(io, T * HC), down(R, T * D)}; };
        const auto raw = [](const std::vector<float>& v) { const auto* p = (const uint8_t*) v.data(); return std::vector<uint8_t>(p, p + v.size() * 4); };
        Off e[2][3], wrong;
        for (int set = 0; set < SETS; ++set) {
            hr = hidden(rng, T * HC, N); hb = hidden(rng, T, N); hi = hidden(rng, 1, T * HC);
            CK(cudaMemcpy(bo, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(inj, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice));
            std::vector<double> rm, ri, rr;   // doubles: the mix, the injections, the streams
            for (int t = 0; t < T; ++t) {
                std::vector<double> v(D), l(LR);
                for (int c = 0; c < HC; ++c) {
                    const double gw = f.write ? 2 / (1 + std::exp(-(double) hi[(size_t) t * HC + c] / HC)) : 0;
                    double q = 0;
                    for (int i = 0; i < N; ++i) { const double y = hr[(size_t) t * D + c * N + i] + gw * hb[(size_t) t * N + i]; rr.push_back(y); q += y * y; v[(size_t) c * N + i] = y; }
                    q = 1 / std::sqrt(q / N + EPS);
                    for (int i = 0; i < N; ++i) v[(size_t) c * N + i] *= q * hn[(size_t) c * N + i];
                }
                for (int j = 0; j < LR; ++j) { double y = 0; for (int i = 0; i < D; ++i) y += fd[(size_t) j * D + i] * v[i]; y /= HC; l[j] = y / (1 + std::exp(-y)); }
                if (f.inject) for (int c = 0; c < HC; ++c) { double y = 0; for (int i = 0; i < D; ++i) y += bf(hw[(size_t) c * D + i]) * v[i]; ri.push_back(y); }
                for (int i = 0; i < N; ++i) {
                    double m = 0;
                    for (int c = 0; c < HC; ++c) { double y = 0; for (int j = 0; j < LR; ++j) y += fu[((size_t) c * N + i) * LR + j] * l[j]; m += v[(size_t) c * N + i] / (1 + std::exp(-y)); }
                    rm.push_back(m / HC);
                }
            }
            fill(); k::fused_gr_read_multi(x, T, xn, s);
            const Got a = got();
            fill(); fresh(0, T);
            const Got b = got();
            e[0][0].add(a.m, rm); e[0][1].add(a.r, rr); e[1][0].add(b.m, rm); e[1][1].add(b.r, rr);
            if (f.inject) { e[0][2].add(a.i, ri); e[1][2].add(b.i, ri); }
            else for (uint8_t y : raw(b.i)) if (y != 0xff) { check(false, "reads: an injection was written"); break; }
            auto w = b.m;   // the control: each value in its neighbour's place
            std::rotate(w.begin(), w.begin() + 1, w.end());
            wrong.add(w, rm);
            if (set == 0) for (int n = 1; n < T; ++n) {   // the same rows in launches of n tokens
                fill();
                for (int t = 0; t < T; t += n) fresh(t, std::min(n, T - t));
                const Got c = got();
                if (raw(c.m) != raw(b.m) || raw(c.i) != raw(b.i) || raw(c.r) != raw(b.r)) { check(false, "reads: the bits depend on the launch"); break; }
            }
        }
        check(wrong.rel() > 1e-2, "reads: the control was not seen");
        check(guard(mix, T * N) && guard(R, T * D) && guard(io, T * HC) && guard(xn, T * D), "reads: written past the end");
        std::printf("%-44s error: mix %.2e -> %.2e, streams %.2e -> %.2e", f.what, e[0][0].rel(), e[1][0].rel(), e[0][1].rel(), e[1][1].rel());
        if (f.inject) std::printf(", injections %.2e -> %.2e", e[0][2].rel(), e[1][2].rel());
        std::printf("\n  us:");
        for (int n : {1, 2, 5, 6, 7, 8}) {
            fill();
            const double t0 = us([&] { k::fused_gr_read_multi(x, n, xn, s); });
            fill();
            std::printf("  T%d %.1f -> %.1f", n, t0, us([&] { fresh(0, n); }));
        }
        std::printf("\n");
        for (int i = 0; i < (f.inject ? 3 : 2); ++i) check(e[1][i].rel() < 1e-6 && e[1][i].rel() <= e[0][i].rel() * 1.01, "reads: the error grew");
    }
    {   // the engine's way to it: the start check of the card, then fused_gr_read_multi
#ifdef _WIN32
        _putenv_s("STRATA_HC_SPLIT", "");
#endif
        k::fused_gr_check();
        CK(cudaGetLastError());
        k::FusedGrArgs x;   // the last read, on the rows that are there
        x.R = R; x.R_out = R + D; x.apply = true; x.bo_prev = bo; x.inj_prev = inj; x.eps = EPS; x.lo = lo; x.rs = rs; x.inject_out = io; x.mixed = mix;
        x.w_norm = dev<float>("hyper_connection_mixer.hc_norm.weight"); x.w_down = dev<uint16_t>("hyper_connection_mixer.input_mix_weight_down.weight");
        x.w_up = dev<uint16_t>("hyper_connection_mixer.input_mix_weight_up.weight");
        k::fused_gr_read_multi(&x, 1, xn, s);
        const auto a = down(mix, N);
        if (!k::dec_hc_read(&x, 1, xn, s)) stop("the last read", "not launched");
        const bool same = down(mix, N) == a;
        std::printf("%-44s %s\n", "fused_gr_read_multi after the start check", same ? "runs dec_hc_read (the same bits)" : "runs another read   FAIL");
        check(same, "reads: the start check chose another read");
    }
    for (float* p : {R, bo, inj, mix, io, lo, rs, xn}) dfree(p);
}

// ---- router, experts, shared expert, their sum, the write and the last read, one launch at a time
struct Arm { std::vector<std::string> names; std::map<std::string, std::vector<double>> t; };
// the ranges a launch reads and writes; the launch alone on the card, its time by the card's own clock; what must hold before the next one
void step(Arm& arm, const char* what, const std::vector<Range>& uses, const std::function<void()>& launch, const std::function<bool()>& after) {
    static cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (e0 == nullptr) { CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); }
    for (const Range& u : uses) if (!inside(u)) stop(what, "an address outside its buffer");
    CK(cudaStreamSynchronize(s));
    CK(cudaEventRecord(e0, s)); launch(); CK(cudaEventRecord(e1, s));
    CK(cudaStreamSynchronize(s));
    CK(cudaGetLastError());
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    if (!after()) stop(what, "its result does not hold");
    if (arm.t.find(what) == arm.t.end()) arm.names.push_back(what);
    arm.t[what].push_back(ms * 1e3);
}
double total(const Arm& a, const char* title) {   // the sum of the medians
    double sum = 0;
    std::printf("  %s, %d launches:", title, (int) a.names.size());
    for (const auto& n : a.names) { auto v = a.t.at(n); std::sort(v.begin(), v.end()); sum += v[v.size() / 2]; std::printf(" %s %.1f", n.c_str(), v[v.size() / 2]); }
    std::printf("\n");
    return sum;
}
void moe(const uint8_t* experts, const std::vector<uint8_t>& hexp, std::mt19937& rng) {
    const auto hx = hidden(rng, 1, N), hr = hidden(rng, HC, N);
    const std::vector<float> hinj{0.7f, -1.3f, 2.1f, 0.2f};
    auto L = k::native_expert_layout(8, 8, N, F);
    L.act_f32 = k::q8_experts_f32(L);
    const auto* se = dev<uint8_t>("mlp.shared_expert.gate_proj.weight");
    const bool blob = L.act_f32 && dev<uint8_t>("mlp.shared_expert.up_proj.weight") == se + L.up_off && dev<uint8_t>("mlp.shared_expert.down_proj.weight") == se + L.down_off;
    check(blob, "the shared expert's matrices are no blob of the experts' layout");
    if (!blob) return;
    auto *x = upload(hx), *R = upload(hr), *R1 = dalloc<float>(HC * N), *R2 = dalloc<float>(HC * N), *inj = upload(hinj);
    auto *logits = dalloc<float>(NX), *w = dalloc<float>(K), *logits1 = dalloc<float>(NX), *w1 = dalloc<float>(K), *sg = dalloc<float>(1), *sg0 = dalloc<float>(1), *shared = dalloc<float>(N),
         *sgt = dalloc<float>(F), *sup = dalloc<float>(F), *parts0 = dalloc<float>(K * N), *parts = dalloc<float>((K + 1) * N), *y = dalloc<float>(N), *y1 = dalloc<float>(N), *mix = dalloc<float>(N),
         *mix1 = dalloc<float>(N), *lo = dalloc<float>(LR), *rs = dalloc<float>(HC), *xn = dalloc<float>(HC * N), *dummy = dalloc<float>(HC), *h = dalloc<float>((K + 1) * F);
    auto *ids = dalloc<int32_t>(K), *ids1 = dalloc<int32_t>(K), *gs = dalloc<int32_t>(K + 1), *cnt = dalloc<int32_t>(4), *dst = dalloc<int32_t>(K), *tok = dalloc<int32_t>(K);
    auto* gp = dalloc<unsigned long long>(K);
    const size_t XQ = k::native_q8_1_bytes(N, 1), SCR = k::native_expert_scratch_bytes(K, F);
    auto *xq = dalloc<uint8_t>(XQ), *scr = dalloc<uint8_t>(SCR);
    const auto *gate = dev<uint16_t>("mlp.gate.weight"), *sgate = dev<uint16_t>("mlp.shared_expert_gate.weight");
    auto finite = [](const std::vector<float>& v) { return std::all_of(v.begin(), v.end(), [](float f) { return std::isfinite(f); }); };
    auto good_ids = [&](const int32_t* p) {   // each an expert of the table, none twice
        const auto v = down(p, K);
        for (int i = 0; i < K; ++i) {
            if (v[i] < 0 || v[i] >= NX || !inside(r(experts + (size_t) v[i] * L.bytes, L.bytes))) return false;
            for (int j = 0; j < i; ++j) if (v[j] == v[i]) return false;
        }
        return true;
    };
    auto good_plan = [&] {   // every group an expert of the table, the entries in order, each output row once
        const auto i = down(ids, K), st = down(gs, K + 1), c = down(cnt, 2), d = down(dst, K), t = down(tok, K);
        const auto p = down(gp, K);
        if (c[0] != K || c[1] != K) return false;
        std::vector<int> seen(K, 0);
        for (int g = 0; g < K; ++g) {
            if (st[g] != g || st[g + 1] != g + 1 || p[g] != (unsigned long long) (experts + (size_t) i[g] * L.bytes) || !inside({(const void*) p[g], L.bytes}) || t[g] != 0 || d[g] < 0 || d[g] >= K || seen[d[g]]++) return false;
        }
        return true;
    };
    const std::vector<Range> plan{r(gp, K), r(gs, K + 1), r(cnt, 4), r(dst, K), r(tok, K)};
    auto with = [&](std::vector<Range> v) { v.insert(v.end(), plan.begin(), plan.end()); return v; };
    const Range shared_blob = r(se, L.bytes);
    Arm a0, a1;
    for (int round = 0; round < 20; ++round) {
        // as before: the F32 experts by a plan, the shared expert from int8 rows (its sigmoid and scaling are done here, their launch is not timed)
        step(a0, "router", {r(x, N), r(gate, (size_t) NX * N), r(logits, NX)}, [&] { k::bf16_gemv_fp32_mmvf(x, gate, logits, N, NX, s); }, [&] { return finite(down(logits, NX)); });
        step(a0, "top-k", {r(logits, NX), r(ids, K), r(w, K)}, [&] { k::router_top10(logits, 1, NX, K, ids, w, s); }, [&] { return good_ids(ids) && finite(down(w, K)); });
        step(a0, "plan", with({r(ids, K)}), [&] { k::moe_group_resident(ids, K, K, experts, (int64_t) L.bytes, gp, gs, cnt, dst, tok, s); }, good_plan);
        step(a0, "gate/up", with({r(x, N), r(scr, SCR)}), [&] { k::native_expert_set_mode(-1, 1); k::native_expert_grouped(L, gp, gs, cnt, dst, tok, K, K, x, scr, parts0, s); }, good_plan);
        step(a0, "down", with({r(scr, SCR), r(parts0, K * N)}), [&] { k::native_expert_set_mode(-1, 2); k::native_expert_grouped(L, gp, gs, cnt, dst, tok, K, K, x, scr, parts0, s); }, [&] { return good_plan() && finite(down(parts0, K * N)); });
        k::native_expert_set_mode(-1, 0);
        step(a0, "int8 rows", {r(x, N), r(xq, XQ)}, [&] { k::native_quantize_q8_1(x, xq, N, 1, s); }, [&] { return guard(xq, XQ); });
        step(a0, "sh gate", {shared_blob, r(xq, XQ), r(sgt, F)}, [&] { k::native_mmvq(8, se, xq, sgt, N, F, 1, s); }, [&] { return finite(down(sgt, F)); });
        step(a0, "sh up", {shared_blob, r(xq, XQ), r(sup, F)}, [&] { k::native_mmvq(8, se + L.up_off, xq, sup, N, F, 1, s); }, [&] { return finite(down(sup, F)); });
        step(a0, "sh swiglu", {r(sgt, F), r(sup, F), r(xq, XQ)}, [&] { k::native_swiglu_quantize_q8_1(sgt, sup, xq, F, 1, s); }, [&] { return guard(xq, XQ); });
        step(a0, "sh down", {shared_blob, r(xq, XQ), r(shared, N)}, [&] { k::native_mmvq(8, se + L.down_off, xq, shared, F, N, 1, s); }, [&] { return finite(down(shared, N)); });
        step(a0, "sh scalar", {r(x, N), r(sgate, N), r(sg0, 1)}, [&] { k::bf16_gemv_fp32_mmvf(x, sgate, sg0, N, 1, s); }, [&] { return finite(down(sg0, 1)); });
        {
            auto v = down(shared, N);
            const float f = 1.f / (1.f + std::exp(-down(sg0, 1)[0]));
            for (auto& e : v) e *= f;
            CK(cudaMemcpy(shared, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        }
        step(a0, "sum", {r(parts0, K * N), r(w, K), r(shared, N), r(y, N)}, [&] { k::native_moe_combine(parts0, w, shared, y, N, K, s); }, [&] { return finite(down(y, N)); });
        // joined
        step(a1, "router", {r(x, N), r(gate, (size_t) NX * N), r(logits1, NX)}, [&] { k::bf16_gemv_fp32_mmvf_multi(x, N, gate, logits1, NX, N, NX, 1, s); }, [&] { return finite(down(logits1, NX)); });
        step(a1, "sh scalar", {r(x, N), r(sgate, N), r(sg, 1)}, [&] { k::bf16_gemv_fp32_mmvf_multi(x, N, sgate, sg, 1, N, 1, 1, s); }, [&] { return finite(down(sg, 1)); });
        step(a1, "top-k", {r(logits1, NX), r(ids1, K), r(w1, K)}, [&] { k::router_top10(logits1, 1, NX, K, ids1, w1, s); }, [&] { return good_ids(ids1) && finite(down(w1, K)); });
        step(a1, "gate/up", {r(ids1, K), shared_blob, r(x, N), r(h, (K + 1) * F)}, [&] { k::q8_experts_row_gate_up(ids1, K, experts, se, x, h, s); }, [&] { return good_ids(ids1) && finite(down(h, (K + 1) * F)); });
        step(a1, "down", {r(ids1, K), shared_blob, r(h, (K + 1) * F), r(parts, (K + 1) * N)}, [&] { k::q8_experts_row_down(ids1, K, experts, se, h, parts, s); }, [&] { return good_ids(ids1) && finite(down(parts, (K + 1) * N)); });
        step(a1, "sum", {r(parts, (K + 1) * N), r(w1, K), r(sg, 1), r(y1, N)}, [&] { k::draft_combine(parts, w1, sg, y1, s); }, [&] { return finite(down(y1, N)); });
    }
    const auto a = down(y, N), b = down(y1, N);
    const auto i0 = down(ids, K); const auto w0 = down(w, K);
    check(down(ids1, K) == i0 && down(w1, K) == w0, "the router's ids and weights");
    {
        const auto p0 = down(parts0, K * N), p1 = down(parts, K * N);
        check(p0 == p1, "the routed experts' rows: other bits than by a plan");
    }
    std::vector<double> ref(N, 0.0);
    const auto xd = wide(hx);
    auto expert = [&](const uint8_t* e) {
        auto g = prod(e, xd, 0, N, F);
        const auto u = prod(e + L.up_off, xd, 0, N, F);
        for (int i = 0; i < F; ++i) g[i] = g[i] / (1 + std::exp(-g[i])) * u[i];
        return prod(e + L.down_off, g, 0, F, N);
    };
    for (int e = 0; e < K; ++e) { const auto v = expert(&hexp[(size_t) i0[e] * L.bytes]); for (int i = 0; i < N; ++i) ref[i] += w0[e] * v[i]; }
    double sgd = 0;
    for (int i = 0; i < N; ++i) sgd += bf(((const uint16_t*) host("mlp.shared_expert_gate.weight"))[i]) * xd[i];
    { const auto v = expert(host("mlp.shared_expert.gate_proj.weight")); for (int i = 0; i < N; ++i) ref[i] += v[i] / (1 + std::exp(-sgd)); }
    check(guard(y1, N) && guard(parts, (K + 1) * N) && guard(h, (K + 1) * F) && guard(sg, 1), "experts: written past the end");
    const double t0 = total(a0, "before"), t1 = total(a1, "joined");
    line("router, experts, shared expert, sum", rel(a, ref), rel(b, ref), t0, t1);

    // the write of the block's output: a launch of its own, or a part of the last read
    k::FusedGrArgs fa;
    fa.w_norm = dev<float>("hyper_connection_mixer.hc_norm.weight");
    fa.w_down = dev<uint16_t>("hyper_connection_mixer.input_mix_weight_down.weight");
    fa.w_up = dev<uint16_t>("hyper_connection_mixer.input_mix_weight_up.weight");
    fa.eps = EPS; fa.lo = lo; fa.rs = rs; fa.inject_out = dummy;
    const k::GrShapes gsh{N, HC, LR};
    const std::vector<Range> read{r(fa.w_norm, HC * N), r(fa.w_down, (size_t) LR * HC * N), r(fa.w_up, (size_t) LR * HC * N), r(lo, LR), r(rs, HC), r(dummy, HC), r(xn, HC * N), r(y1, N), r(inj, HC)};
    auto reads = [&](std::vector<Range> v) { v.insert(v.end(), read.begin(), read.end()); return v; };
    Arm b0, b1;
    for (int round = 0; round < 20; ++round) {
        step(b0, "write", {r(R, HC * N), r(y1, N), r(inj, HC), r(R1, HC * N)}, [&] { k::gr_write_multi(R, y1, inj, gsh, R1, 1, s); }, [&] { return finite(down(R1, HC * N)); });
        step(b0, "read", reads({r(R1, HC * N), r(mix, N)}), [&] {
            k::FusedGrArgs f = fa;
            f.R = R1; f.R_out = R1; f.apply = false; f.mixed = mix;
            k::fused_gr_read_multi(&f, 1, xn, s);
        }, [&] { return finite(down(mix, N)); });
        CK(cudaMemcpy(R2, R, (size_t) HC * N * 4, cudaMemcpyDeviceToDevice));   // the joined write is in place
        step(b1, "read and write", reads({r(R2, HC * N), r(mix1, N)}), [&] {
            k::FusedGrArgs f = fa;
            f.R = R2; f.R_out = R2; f.apply = true; f.bo_prev = y1; f.inj_prev = inj; f.mixed = mix1;
            k::fused_gr_read_multi(&f, 1, xn, s);
        }, [&] { return finite(down(mix1, N)); });
    }
    const auto r1 = down(R1, HC * N), r2 = down(R2, HC * N), m1 = down(mix, N), m2 = down(mix1, N);
    const double dr = rel(r2, wide(r1)), dm = rel(m2, wide(m1)), moved = rel(r2, wide(hr));
    const double u0 = total(b0, "before"), u1 = total(b1, "joined");
    std::printf("%-44s streams differ by %.1e%s, the mix by %.1e (the write changes %.1e)   %6.1f -> %6.1f us\n", "the write as a part of the last read", dr, r1 == r2 ? " (same bits)" : "", dm, moved, u0, u1);
    check(moved > 1e-4 && dr < 2e-7 && dm < 1e-6, "the joined write");
    CK(cudaStreamSynchronize(s));   // (the buffers live until the program ends)
}

// ---- the choice of the token
void pick(std::mt19937& rng) {
    constexpr int NM = 248320, J = 3;
    std::normal_distribution<float> nd(0.f, 2.5f);
    auto *l = dalloc<float>(NM), *R = upload(hidden(rng, HC, N)), *R0 = dalloc<float>(HC * N), *R1 = dalloc<float>(HC * N), *pd = dalloc<float>(1);
    std::vector<int32_t> table(NM);
    for (int i = 0; i < NM; ++i) table[i] = (int32_t) ((i * 7ll + 13) % 300000);
    auto* dt = upload(table);
    auto *id = dalloc<int32_t>(1), *t0 = dalloc<int32_t>(1), *t1 = dalloc<int32_t>(1), *row = upload(std::vector<int32_t>{0});
    auto *as = dalloc<uint8_t>(k::argmax_rows_scratch_bytes(1)), *ts = dalloc<uint8_t>(k::row_top_prob_scratch_bytes(1)), *ps = dalloc<uint8_t>(k::draft_pick_scratch_bytes());
    CK(cudaMemset(as, 0, k::argmax_rows_scratch_bytes(1))); CK(cudaMemset(ts, 0, k::row_top_prob_scratch_bytes(1))); CK(cudaMemset(ps, 0, k::draft_pick_scratch_bytes()));
    int32_t* m = nullptr;
    CK(cudaHostAlloc((void**) &m, 1024, cudaHostAllocMapped));
    std::memset(m, 0xff, 1024);
    int32_t *out0 = m, *out1 = m + 32, *force = m + 64;
    float *p0 = (float*) (m + 96), *p1 = (float*) (m + 128);
    auto argmax = [&](int n) { k::argmax_rows(l, 1, n, as, id, s); };
    auto rest = [&](int n) {   // reads l[*id] and table[*id]
        k::row_top_prob_split(l, 1, n, id, pd, ts, s);
        k::map_ids(id, dt, 1, s);
        k::mtp_select(R, HC * N, id, row, R0, t0, out0, J, s, pd, p0);
        k::force_token(t0, force, J, s);
    };
    auto fresh = [&](int n) {
        k::DraftPick a;
        a.logits = l; a.n = n; a.table = dt; a.R = R; a.R_next = R1; a.R_words = HC * N; a.tok = t1; a.force = force; a.out = out1; a.prob = p1; a.j = J; a.scratch = ps;
        k::draft_pick(a, s);
    };
    int cases = 0, bad = 0, none = 0;
    double e0 = 0, e1 = 0;
    auto one = [&](const std::vector<float>& h, int f) {
        const int n = (int) h.size();
        if (n < 1 || !inside(r(l, n)) || !inside(r(dt, n)) || !inside(r(R, HC * N)) || !inside(r(R1, HC * N))) stop("pick", "an address outside its buffer");
        force[J] = f;
        out0[J] = out1[J] = -7;
        CK(cudaMemcpy(l, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        argmax(n);
        const int32_t at = down(id, 1)[0];
        if (at < 0 || at >= n) stop("the probability", "the index lies outside the logits");
        rest(n);
        (void) down(t0, 1);
        fresh(n);
        CK(cudaStreamSynchronize(s));
        ++cases;
        if (out0[J] < 0 || out0[J] != out1[J] || down(t0, 1) != down(t1, 1) || down(R0, HC * N) != down(R1, HC * N) || out1[J - 1] != -1 || out1[J + 1] != -1) {
            ++bad;
            std::printf("  case %d (%d logits): token %d, before %d\n", cases, n, out1[J], out0[J]);
        }
        double top = -INFINITY, sum = 0;
        bool nan = false;
        for (float v : h) { nan = nan || v != v; if (v > top) top = v; }
        if (nan || std::isinf(top)) {   // no draft: --spec-min-p must not let it pass
            ++none;
            if (p1[J] != 0.0f) { ++bad; std::printf("  case %d (%d logits): probability %g, not 0\n", cases, n, p1[J]); }
            return;
        }
        for (float v : h) sum += std::exp(v - top);
        e0 = std::max(e0, std::fabs(p0[J] * sum - 1)); e1 = std::max(e1, std::fabs(p1[J] * sum - 1));
    };
    for (int n : {1, 5, 1023, 1024, 1025, 4097, 61441, 62102, NM})
        for (int c = 0; c < 6; ++c) {
            std::vector<float> h(n);
            for (auto& v : h) v = nd(rng) - (c == 1 ? 40.f : 0.f);
            if (c == 2) for (int i = 0; i < 4; ++i) h[rng() % n] = 30.f;             // equals: the lowest index
            if (c == 3) h[n - 1] = 25.f;                                             // the last, and a forced token
            if (c == 4) { for (auto& v : h) v = -INFINITY; if (n > 3) h[3] = -1e30f; }
            if (c == 5) for (int i = 0; i < n; ++i) h[i] = i % 3 == 1 ? -0.f : i % 3 == 2 ? 0.f : -1.f - (i % 7);   // -0 equals +0
            one(h, c == 3 ? 4242 : -1);
        }
    one(std::vector<float>(3000, -INFINITY), -1);                              // nothing to choose: index 0
    { std::vector<float> h(3000, 1.f); h[2] = NAN; h[2999] = 2.f; one(h, -1); }   // a NaN is never chosen
    for (const int n : {1, 3000, 62102}) one(std::vector<float>(n, NAN), -1);
    { std::vector<float> h(62102, 1.f); for (int i = 1024; i < 4096; ++i) h[i] = NAN; one(h, -1); }   // blocks of NaN between good ones
    { std::vector<float> h(62102, 1.f); h[62101] = NAN; one(h, -1); }
    { std::vector<float> h(3000, 1.f); h[7] = INFINITY; one(h, -1); }
    check(bad == 0, "pick: another token, next row or a neighbour's word");
    check(guard(ps, k::draft_pick_scratch_bytes()) && guard(R1, HC * N) && guard(t1, 1), "pick: written past the end");
    std::vector<float> h(62102);
    for (auto& v : h) v = nd(rng);
    one(h, -1);   // checked once, then the same logits again for the times
    const double a = us([&] { argmax(62102); rest(62102); }), b = us([&] { fresh(62102); });
    std::printf("%-44s %d cases (%d without a probability): %s; probability's error %.1e -> %.1e   %6.1f -> %6.1f us\n", "the token, its probability, the next row", cases, none, bad ? "FAIL" : "the same tokens", e0, e1, a, b);
    check(e1 < 2e-6, "pick: the probability");
}

std::vector<uint8_t> file(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { std::printf("cannot read %s\n", p.c_str()); std::exit(1); }
    std::vector<uint8_t> v((size_t) f.tellg());
    f.seekg(0);
    f.read((char*) v.data(), (std::streamsize) v.size());
    return v;
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
#ifdef _WIN32   // what the engine sets on these cards (arch_defaults.cpp), and the hyper-connection read before dec_hc_read
    _putenv_s("STRATA_MMVF_ROWS", "1"); _putenv_s("STRATA_TSUM", "1"); _putenv_s("STRATA_SMALL_UNR", "3");
    _putenv_s("STRATA_ATTN_LANECELL", "1"); _putenv_s("STRATA_ATTN_MERGE_V2", "1"); _putenv_s("STRATA_HC_SPLIT", "2");
#endif
    if (argc < 3) { std::printf("draft_parity <drafter's folder> <model.gguf> [parts]\n"); return 1; }
    const std::string parts = argc > 3 ? argv[3] : "ipareht";
    auto want = [&](char c) { return parts.find(c) != std::string::npos; };
    const std::string dir = argv[1];
    if (!k::draft_kernels_ok(N, G.hc, K)) { std::printf("not this shape\n"); return 0; }
    std::mt19937 rng(11);
    g_dense = file(dir + "/dense.bin");
    {
        std::ifstream f(dir + "/dense.txt");
        std::string l, name, kind;
        long long r, c, off, bytes;
        while (std::getline(f, l)) { std::istringstream is(l); if (is >> name >> kind >> r >> c >> off >> bytes) g_t[name] = {(size_t) off, (size_t) bytes}; }
    }
    for (const auto& [n, t] : g_t) if (t.off + t.bytes > g_dense.size()) { std::printf("%s ends behind the file\n", n.c_str()); return 1; }
    auto P1 = [&](const char* n, int n_in, int n_out, int T) {
        if (g_t.at(n).bytes != (size_t) n_in / 32 * 34 * n_out) { std::printf("%s has another shape\n", n); std::exit(1); }
        return P{host(n), dev(n), n_out, T};
    };
    CK(cudaStreamCreate(&s));
    g_dev = upload(g_dense);
    P1("fc_embedding.weight", N, N, 1); P1("fc_hidden.weight", N, N, 1);
    if (want('i')) inputs(rng);
    if (want('p')) {
    products("K, V and Q of one token", {P1("self_attn.k_proj.weight", N, KV, 1), P1("self_attn.v_proj.weight", N, KV, 1), P1("self_attn.q_proj.weight", N, Q, 1)}, N, 1, rng);
    products("K and V of 5 tokens", {P1("self_attn.k_proj.weight", N, KV, 5), P1("self_attn.v_proj.weight", N, KV, 5)}, N, 5, rng);
    products("Q of one token", {P1("self_attn.q_proj.weight", N, Q, 1)}, N, 1, rng);
    products("the attention's output", {P1("self_attn.o_proj.weight", O, N, 1)}, O, 1, rng);
    }
    if (want('a')) prepare(rng);
    if (want('r')) reads(rng);
    if (want('e')) {
        const auto hexp = file(dir + "/experts.bin");
        if (hexp.size() != (size_t) NX * k::native_expert_layout(8, 8, N, F).bytes) { std::printf("experts.bin has another size\n"); return 1; }
        auto* e = upload(hexp);
        moe(e, hexp, rng);
        dfree(e);
    }
    if (want('h')) {
        strata::GgufFile f(argv[2]);
        const auto* t = f.find("output.weight");
        const int rows = 62102;
        if (t == nullptr || (int) t->type != 8 || t->shape.size() < 2 || t->shape[0] != (uint64_t) N || t->shape[1] < (uint64_t) rows) { std::printf("no such Q8_0 head\n"); return 1; }
        std::vector<uint8_t> w((size_t) rows * (N / 32 * 34));
        std::memcpy(w.data(), f.tensor_data(*t), w.size());
        auto* d = upload(w);
        for (int T : {1, 2, 3, 5}) products("the head, " + std::to_string(rows) + " rows, " + std::to_string(T) + " token(s)", {P{w.data(), d, rows, T}}, N, T, rng);
        dfree(d);
    }
    if (want('t')) pick(rng);
    std::printf("draft_parity: %d failures\n", g_fail);
    return g_fail ? 1 : 0;
}
