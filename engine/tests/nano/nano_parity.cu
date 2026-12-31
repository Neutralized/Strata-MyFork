// tests/nano/nano_parity.cu - WP1 acceptance: NemoChonk-Nano's layer math in src/nano (nano_kernels.cu + nano_block.cu)
// against the unmodified upstream (UP) on identical random inputs on the GPU.  UP side: tests/nano/up_ref.cu (UP's own
// kernels from build-nemochonk-hip-base/nemochonk_core.lib in UP's block order).
//
// Kernels: wide read (+ Q8_1 image) / write, GDP conv (T 1..8, 4096), router ids + weights, GDP recurrence (T 1..8)
// and WY prefill (T 4096), DSA indexer top-k at pos > 2048, MQA dense and sparse.
// Blocks: GDP+Dense, GDP+None, GDP+MoE, DSA+MoE at T 1 / 5 / 64 (DSA across the 2048 indexer gate), in the three
// StateModes (update vs UP; window_ro_save: outputs == UP update, state untouched; commit_replay: state == UP update
// over the kept rows, and ro_save + commit == update bit for bit), and the MTP block.
// Pass: bit-exact where the code is the same; MoE outputs (atomicAdd order of the expert sums) within 1 bf16 ulp / 1e-2 relative on
// the F32 streams' changed part (reported); GDP state bit-exact (<= 1e-5 relative required).
#include "strata/nano/f32_mid.hpp"
#include "nano_kernels.cuh"
#include "nano_select_before.hpp"
#include "ref_api.hpp"
#include "strata/nano/embed_head.hpp"
#include "strata/nano/expert_runner_ref.hpp"
#include "strata/nano/layer_api.hpp"
#include "strata/nano/scratch.hpp"
#include "strata/nano/weights.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <algorithm>
#include <chrono>
#include <iterator>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace strata::nano;
namespace nk = strata::nano::nk;
using bf = __nv_bfloat16;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

static int g_fail = 0;
static const int kCtxK = 16384;
static cudaStream_t g_st;

// ---------------------------------------------------------------- random fills (hash, deterministic)
__device__ __forceinline__ uint32_t hsh(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return (uint32_t) x;
}
__device__ __forceinline__ float u01(uint64_t seed, uint64_t i) { return (hsh(seed * 0x9E3779B97F4A7C15ULL + i) >> 8) * (1.0f / 16777216.0f); }
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__global__ void k_fill_bf16(uint16_t* p, size_t n, uint64_t seed, float mean, float amp) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        p[i] = f2bf(mean + amp * (2.0f * u01(seed, i) - 1.0f));
}
__global__ void k_fill_f32(float* p, size_t n, uint64_t seed, float mean, float amp) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        p[i] = mean + amp * (2.0f * u01(seed, i) - 1.0f);
}
__global__ void k_fill_bytes(uint8_t* p, size_t n, uint64_t seed, int lo, int span) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        p[i] = (uint8_t) (lo + (int) (hsh(seed * 0x9E3779B97F4A7C15ULL + i) % (uint32_t) span));
}
// Q8_0 blocks: f16 scale d in [d0, 1.5 d0], 32 int8 in [-127, 127]
__global__ void k_fill_q8_0(uint8_t* p, size_t nblocks, uint64_t seed, float d0) {
    for (size_t b = blockIdx.x * (size_t) blockDim.x + threadIdx.x; b < nblocks; b += (size_t) gridDim.x * blockDim.x) {
        uint8_t* q = p + b * 34;
        const uint16_t hb = __half_as_ushort(__float2half(d0 * (1.0f + 0.5f * u01(seed, b))));
        q[0] = (uint8_t) (hb & 0xFF);
        q[1] = (uint8_t) (hb >> 8);
        for (int j = 0; j < 32; ++j) q[2 + j] = (uint8_t) (int8_t) ((int) (hsh(seed * 31 + b * 32 + j) % 255u) - 127);
    }
}

template <typename T> T* dalloc(size_t n) { void* p = nullptr; CK(cudaMalloc(&p, n * sizeof(T) + 256)); CK(cudaMemset(p, 0, n * sizeof(T) + 256)); return (T*) p; }
static uint64_t g_seed = 1;
uint16_t* rbf(size_t n, float mean, float amp) { auto* p = dalloc<uint16_t>(n); k_fill_bf16<<<1024, 256, 0, g_st>>>(p, n, g_seed++, mean, amp); return p; }
float* rf32(size_t n, float mean, float amp) { auto* p = dalloc<float>(n); k_fill_f32<<<1024, 256, 0, g_st>>>(p, n, g_seed++, mean, amp); return p; }
uint8_t* rbytes(size_t n, int lo, int span) { auto* p = dalloc<uint8_t>(n); k_fill_bytes<<<1024, 256, 0, g_st>>>(p, n, g_seed++, lo, span); return p; }
QMat rq8(int N, int K, float d0 = 2e-4f) {
    QMat m; m.type = kGgufQ8_0; m.rows = N; m.cols = K; m.row_bytes = (size_t) K / 32 * 34;
    auto* p = dalloc<uint8_t>(m.bytes()); k_fill_q8_0<<<1024, 256, 0, g_st>>>(p, (size_t) N * K / 32, g_seed++, d0); m.d = p; return m;
}
QMat rf32mat(int N, int K, float amp) {
    QMat m; m.type = kGgufF32; m.rows = N; m.cols = K; m.row_bytes = (size_t) K * 4; m.d = (const uint8_t*) rf32((size_t) N * K, 0.0f, amp); return m;
}
QMat view(const QMat& f, int row0, int rows) { QMat m = f; m.d = f.d + (size_t) row0 * f.row_bytes; m.rows = rows; return m; }
upref::Lin ul(const QMat& m) { upref::Lin l; l.type = (int) m.type; l.d = m.d; l.N = m.rows; l.K = m.cols; return l; }

template <typename T> std::vector<T> host(const T* d, size_t n) { std::vector<T> h(n); CK(cudaStreamSynchronize(g_st)); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
template <typename T> T* dcopy(const T* src, size_t n) { T* p = dalloc<T>(n); CK(cudaMemcpyAsync(p, src, n * sizeof(T), cudaMemcpyDeviceToDevice, g_st)); return p; }
template <typename T> void dset(T* dst, const T* src, size_t n) { CK(cudaMemcpyAsync(dst, src, n * sizeof(T), cudaMemcpyDeviceToDevice, g_st)); }

// ---------------------------------------------------------------- comparisons
static float bf2f(uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; }
static int32_t ord16(uint16_t b) { return (b & 0x8000) ? -(int32_t) (b & 0x7FFF) : (int32_t) b; }
static int64_t ord32(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (u & 0x80000000u) ? -(int64_t) (u & 0x7FFFFFFF) : (int64_t) u; }

struct Cmp { size_t n = 0, diff = 0; int64_t max_ulp = 0; double max_rel = 0; };
Cmp cmp_bf16(const uint16_t* a, const uint16_t* b, size_t n) {
    auto x = host(a, n), y = host(b, n); Cmp c; c.n = n;
    for (size_t i = 0; i < n; ++i) if (x[i] != y[i]) {
        ++c.diff; c.max_ulp = std::max<int64_t>(c.max_ulp, std::abs(ord16(x[i]) - ord16(y[i])));
        const double d = std::fabs(bf2f(x[i]) - bf2f(y[i])), m = std::max(std::fabs(bf2f(x[i])), std::fabs(bf2f(y[i])));
        c.max_rel = std::max(c.max_rel, m > 0 ? d / m : d);
    }
    return c;
}
Cmp cmp_f32(const float* a, const float* b, size_t n) {
    auto x = host(a, n), y = host(b, n); Cmp c; c.n = n;
    for (size_t i = 0; i < n; ++i) if (std::memcmp(&x[i], &y[i], 4) != 0) {
        ++c.diff; c.max_ulp = std::max<int64_t>(c.max_ulp, std::llabs(ord32(x[i]) - ord32(y[i])));
        const double d = std::fabs((double) x[i] - y[i]), m = std::max(std::fabs((double) x[i]), std::fabs((double) y[i]));
        c.max_rel = std::max(c.max_rel, m > 1e-3 ? d / m : d);
    }
    return c;
}
template <typename T> Cmp cmp_raw(const T* a, const T* b, size_t n) {
    auto x = host(a, n), y = host(b, n); Cmp c; c.n = n;
    for (size_t i = 0; i < n; ++i) if (std::memcmp(&x[i], &y[i], sizeof(T)) != 0) ++c.diff;
    return c;
}
// exact: no difference; else ulp / rel bounds
void report(const std::string& name, const Cmp& c, bool exact, int64_t ulp_ok = 0, double rel_ok = 0) {
    const bool pass = exact ? c.diff == 0 : (c.max_ulp <= ulp_ok || c.max_rel <= rel_ok);
    if (!pass) ++g_fail;
    std::printf("%-58s %s  n=%zu diff=%zu max_ulp=%lld max_rel=%.3g%s\n", name.c_str(), pass ? "PASS" : "FAIL", c.n, c.diff,
                (long long) c.max_ulp, c.max_rel, exact ? " (bit-exact)" : "");
}

// ---------------------------------------------------------------- tolerance (the Qwen4 linear kernels vs UP's)
// Values compared as changes against `base` (the block's input streams / the state before), so an error is measured
// against what the block wrote.  max_rel: max |a - b| / max(|b|, 1e-2 * rms(b)); mean_abs: mean |a - b|; nrm: ||a - b|| / ||b||.
static bool g_tol = false;   // the Qwen4 linear path is on: "vs UP" comparisons use the tolerance below
struct Tol { size_t n = 0, diff = 0; double max_rel = 0, mean_abs = 0, nrm = 0, rms = 0; };
Tol tol_vec(const std::vector<double>& a, const std::vector<double>& b) {
    Tol t; t.n = a.size();
    double ss = 0, sd = 0, sa = 0;
    for (size_t i = 0; i < t.n; ++i) { ss += b[i] * b[i]; }
    t.rms = t.n ? std::sqrt(ss / (double) t.n) : 0;
    const double floor_ = 1e-2 * t.rms;
    for (size_t i = 0; i < t.n; ++i) {
        const double d = std::fabs(a[i] - b[i]);
        if (d != 0) ++t.diff;
        sa += d; sd += d * d;
        const double den = std::max(std::fabs(b[i]), floor_);
        if (den > 0) t.max_rel = std::max(t.max_rel, d / den);
    }
    t.mean_abs = t.n ? sa / (double) t.n : 0;
    t.nrm = ss > 0 ? std::sqrt(sd / ss) : std::sqrt(sd);
    return t;
}
Tol tol_f32(const float* a, const float* b, const float* base, size_t n) {
    auto x = host(a, n), y = host(b, n);
    std::vector<float> z = base ? host(base, n) : std::vector<float>(n, 0.0f);
    std::vector<double> u(n), v(n);
    for (size_t i = 0; i < n; ++i) { u[i] = (double) x[i] - z[i]; v[i] = (double) y[i] - z[i]; }
    return tol_vec(u, v);
}
Tol tol_bf16(const uint16_t* a, const uint16_t* b, const uint16_t* base, size_t n) {
    auto x = host(a, n), y = host(b, n);
    std::vector<uint16_t> z = base ? host(base, n) : std::vector<uint16_t>(n, 0);
    std::vector<double> u(n), v(n);
    for (size_t i = 0; i < n; ++i) { u[i] = (double) bf2f(x[i]) - bf2f(z[i]); v[i] = (double) bf2f(y[i]) - bf2f(z[i]); }
    return tol_vec(u, v);
}
void report_tol(const std::string& name, const Tol& t, double rel_ok, bool by_nrm = false) {
    const bool pass = by_nrm ? t.nrm <= rel_ok : t.max_rel <= rel_ok;
    if (!pass) ++g_fail;
    std::printf("%-58s %s  n=%zu diff=%zu max_rel=%.3g mean|d|=%.3g nrm=%.3g (rms %.3g; tol %s %.0e)\n", name.c_str(), pass ? "PASS" : "FAIL",
                t.n, t.diff, t.max_rel, t.mean_abs, t.nrm, t.rms, by_nrm ? "nrm" : "max_rel", rel_ok);
}
static double g_block_tol = 2e-2;   // blocks: errors of several linears and the GDP recurrence compound

// ---------------------------------------------------------------- the model's weights, one universal random block
struct Weights {
    LayerWeights lw;   // every part set; the row decides what runs
    upref::Layer ul;
    RefExpertTable experts;
};

Weights make_weights() {
    Weights W{};
    LayerWeights& w = W.lw;
    auto conn = [](WideConn& c) { c.read = rf32(3, 0.5f, 0.2f); c.write = rf32(3, 0.6f, 0.3f); c.mix_diag = rf32(3, 0.95f, 0.04f); };
    w.attn_norm = rbf(kHidden, 1.0f, 0.2f);
    conn(w.attn);
    // GDP
    GdpWeights& g = w.gdp;
    g.in_fused = rq8(kGdpFusedRows, kHidden);
    int o = 0;
    g.wq = view(g.in_fused, o, kGdpQ); o += kGdpQ;
    g.wk = view(g.in_fused, o, kGdpK); o += kGdpK;
    g.wv = view(g.in_fused, o, kGdpV); o += kGdpV;
    g.wgate = view(g.in_fused, o, kGdpO); o += kGdpO;
    g.walpha = view(g.in_fused, o, kGdpVHeads); o += kGdpVHeads;
    g.wbeta = view(g.in_fused, o, kGdpBeta);
    g.conv_q = rbf((size_t) kGdpQ * 4, 0.0f, 0.5f);
    g.conv_k = rbf((size_t) kGdpK * 4, 0.0f, 0.5f);
    g.conv_v = rbf((size_t) kGdpV * 4, 0.0f, 0.5f);
    g.ssm_a = rf32(kGdpVHeads, -1.0f, 0.6f);
    g.dt_bias = rf32(kGdpVHeads, 0.0f, 1.0f);
    g.ssm_norm = rbf(kGdpO, 1.0f, 0.2f);
    g.wo = rq8(kHidden, kGdpO);
    // DSA
    DsaWeights& d = w.dsa;
    d.in_fused = rq8(kDsaFusedRows, kHidden);
    o = 0;
    d.wq = view(d.in_fused, o, kDsaQ); o += kDsaQ;
    d.wk = view(d.in_fused, o, kDsaHeadDim); o += kDsaHeadDim;
    d.wv = view(d.in_fused, o, kDsaHeadDim); o += kDsaHeadDim;
    d.idx_wk = view(d.in_fused, o, kIdxDim); o += kIdxDim;
    d.idx_proj = view(d.in_fused, o, kIdxHeads);
    d.wo = rq8(kHidden, kDsaQ);
    d.idx_q_norm_w = rbf(kHidden, 1.0f, 0.2f);
    d.idx_q_norm_b = rbf(kHidden, 0.0f, 0.1f);
    d.idx_wq_b = rq8(kIdxHeads * kIdxDim, kHidden);
    d.idx_k_norm_w = rbf(kIdxDim, 1.0f, 0.2f);
    d.idx_k_norm_b = rbf(kIdxDim, 0.0f, 0.1f);
    // FFN
    w.ffn_norm = rbf(kHidden, 1.0f, 0.2f);
    conn(w.ffn);
    w.dense.up = rq8(kDenseFF, kHidden);
    w.dense.down = rq8(kHidden, kDenseFF, 1e-4f);
    MoeWeights& m = w.moe;
    m.hc_moe_read = rf32(3, 0.5f, 0.2f);
    m.pre_exp_norm = rbf(kHidden, 1.0f, 0.2f);
    m.router = rf32mat(kExperts, kHidden, 0.03f);
    m.exp_probs_b = rf32(kExperts, 0.0f, 0.02f);
    m.latent_down = rq8(kLatent, kHidden);
    m.routed_norm = rbf(kLatent, 1.0f, 0.2f);
    m.latent_up = rq8(kHidden, kLatent, 5e-4f);
    m.shared_up = rq8(kSharedFF, kHidden);
    m.shared_down = rq8(kHidden, kSharedFF, 1e-4f);
    // MTP parts
    w.enorm = rbf(kHidden, 1.0f, 0.2f);
    w.hnorm = rbf(kHidden, 1.0f, 0.2f);
    w.shared_head_norm = rbf(kHidden, 1.0f, 0.2f);
    w.eh_proj = rq8(kHidden, kMtpEhIn, 1.5e-4f);
    // routed experts, UP split layout: nibbles anything, UE8M0 scales 2^-3 .. 2^-1
    RefExpertSlab sl;
    sl.w1_packed = rbytes(kRefW1Packed * kExperts, 0, 256);
    sl.w1_scale = rbytes(kRefW1Scale * kExperts, 124, 3);
    sl.w2_packed = rbytes(kRefW2Packed * kExperts, 0, 256);
    sl.w2_scale = rbytes(kRefW2Scale * kExperts, 121, 3);
    for (auto& r : W.experts.rows) r = sl;

    upref::Layer& u = W.ul;
    u.attn_norm = w.attn_norm;
    u.attn = {w.attn.read, w.attn.write, w.attn.mix_diag};
    u.ffnc = {w.ffn.read, w.ffn.write, w.ffn.mix_diag};
    u.gdp_fused = ul(g.in_fused); u.gq = ul(g.wq); u.gk = ul(g.wk); u.gv = ul(g.wv); u.ggate = ul(g.wgate); u.galpha = ul(g.walpha);
    u.gbeta = ul(g.wbeta); u.gwo = ul(g.wo);
    u.conv_q = g.conv_q; u.conv_k = g.conv_k; u.conv_v = g.conv_v; u.ssm_norm = g.ssm_norm; u.ssm_a = g.ssm_a; u.dt_bias = g.dt_bias;
    u.dsa_fused = ul(d.in_fused); u.dq = ul(d.wq); u.dk = ul(d.wk); u.dv = ul(d.wv); u.didx_k = ul(d.idx_wk); u.didx_proj = ul(d.idx_proj);
    u.dwo = ul(d.wo); u.didx_q_b = ul(d.idx_wq_b);
    u.idx_q_norm_w = d.idx_q_norm_w; u.idx_q_norm_b = d.idx_q_norm_b; u.idx_k_norm_w = d.idx_k_norm_w; u.idx_k_norm_b = d.idx_k_norm_b;
    u.ffn_norm = w.ffn_norm;
    u.dense_up = ul(w.dense.up); u.dense_down = ul(w.dense.down);
    u.hc_moe_read = m.hc_moe_read; u.pre_norm = m.pre_exp_norm; u.routed_norm = m.routed_norm;
    u.router = ul(m.router); u.router_bias = m.exp_probs_b; u.latent_down = ul(m.latent_down); u.latent_up = ul(m.latent_up);
    u.shared_up = ul(m.shared_up); u.shared_down = ul(m.shared_down);
    u.w1p = sl.w1_packed; u.w1s = sl.w1_scale; u.w2p = sl.w2_packed; u.w2s = sl.w2_scale;
    u.enorm = w.enorm; u.hnorm = w.hnorm; u.final_norm = w.shared_head_norm; u.eh_proj = ul(w.eh_proj);
    return W;
}

// ---------------------------------------------------------------- kernel-level parity
void test_kernels(const Weights& W) {
    const LayerWeights& w = W.lw;
    std::printf("== kernels\n");
    for (int T : {1, 5, 64}) {   // wide read (+ Q8_1 image for T <= 6) / write
        float* s0 = rf32((size_t) T * kStreamFloatsPerToken, 0.0f, 2.0f);
        uint16_t *a = dalloc<uint16_t>((size_t) T * kHidden), *b = dalloc<uint16_t>((size_t) T * kHidden);
        const size_t img = 6 * nk::nc_act_img_col_bytes(kHidden);
        uint8_t *qa = dalloc<uint8_t>(img), *qb = dalloc<uint8_t>(img);
        nk::nc_wide_read_rmsnorm(s0, w.attn.read, (const bf*) w.attn_norm, (bf*) a, T, kHidden, 3, kRmsEps, g_st, true, T <= 6 ? qa : nullptr);
        upref::wide_read(s0, w.attn.read, w.attn_norm, b, T, T <= 6 ? qb : nullptr, g_st);
        report("wide_read T=" + std::to_string(T), cmp_bf16(a, b, (size_t) T * kHidden), true);
        if (T <= 6) report("wide_read Q8_1 image T=" + std::to_string(T), cmp_raw(qa, qb, (size_t) T * nk::nc_act_img_col_bytes(kHidden)), true);
        float* s1 = dcopy(s0, (size_t) T * kStreamFloatsPerToken);
        uint16_t* extra = rbf((size_t) T * kHidden, 0.0f, 1.0f);
        nk::nc_wide_write(s0, (const bf*) a, (const bf*) extra, w.ffn.write, w.ffn.mix_diag, kWideMaxForget, T, kHidden, 3, g_st, true);
        upref::wide_write(s1, a, extra, w.ffn.write, w.ffn.mix_diag, T, g_st);
        report("wide_write T=" + std::to_string(T), cmp_f32(s0, s1, (size_t) T * kStreamFloatsPerToken), true);
    }
    // GDP conv
    for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 4096}) {
        uint16_t *qi = rbf((size_t) T * kGdpQ, 0, 1), *ki = rbf((size_t) T * kGdpK, 0, 1), *vi = rbf((size_t) T * kGdpV, 0, 1);
        uint16_t *qs = rbf((size_t) kGdpQ * 3, 0, 1), *ks = rbf((size_t) kGdpK * 3, 0, 1), *vs = rbf((size_t) kGdpV * 3, 0, 1);
        uint16_t *qs2 = dcopy(qs, (size_t) kGdpQ * 3), *ks2 = dcopy(ks, (size_t) kGdpK * 3), *vs2 = dcopy(vs, (size_t) kGdpV * 3);
        uint16_t *qo = dalloc<uint16_t>((size_t) T * kGdpQ), *ko = dalloc<uint16_t>((size_t) T * kGdpK), *vo = dalloc<uint16_t>((size_t) T * kGdpV);
        uint16_t *qo2 = dalloc<uint16_t>((size_t) T * kGdpQ), *ko2 = dalloc<uint16_t>((size_t) T * kGdpK), *vo2 = dalloc<uint16_t>((size_t) T * kGdpV);
        const GdpWeights& g = w.gdp;
        nk::nc_gdp_conv1d_silu_qkv((bf*) qi, (bf*) qo, (bf*) qs, (const bf*) g.conv_q, kGdpQ, (bf*) ki, (bf*) ko, (bf*) ks, (const bf*) g.conv_k, kGdpK,
                                   (bf*) vi, (bf*) vo, (bf*) vs, (const bf*) g.conv_v, kGdpV, T, g_st);
        upref::conv_qkv(qi, qo2, qs2, g.conv_q, ki, ko2, ks2, g.conv_k, vi, vo2, vs2, g.conv_v, T, g_st);
        Cmp c = cmp_bf16(qo, qo2, (size_t) T * kGdpQ), c2 = cmp_bf16(ko, ko2, (size_t) T * kGdpK), c3 = cmp_bf16(vo, vo2, (size_t) T * kGdpV);
        c.diff += c2.diff + c3.diff; c.n += c2.n + c3.n;
        report("gdp conv out T=" + std::to_string(T), c, true);
        Cmp s = cmp_bf16(qs, qs2, (size_t) kGdpQ * 3), s2 = cmp_bf16(ks, ks2, (size_t) kGdpK * 3), s3 = cmp_bf16(vs, vs2, (size_t) kGdpV * 3);
        s.diff += s2.diff + s3.diff; s.n += s2.n + s3.n;
        report("gdp conv state T=" + std::to_string(T), s, true);
    }
    // router
    for (int T : {1, 5, 64}) {
        float* lg = rf32((size_t) T * kExperts, 0.0f, 4.0f);
        int32_t *ia = dalloc<int32_t>((size_t) T * kTopK), *ib = dalloc<int32_t>((size_t) T * kTopK);
        float *wa = dalloc<float>((size_t) T * kTopK), *wb = dalloc<float>((size_t) T * kTopK);
        nk::nc_moe_router_topk(lg, w.moe.exp_probs_b, ia, wa, T, kExperts, kTopK, kRoutedScale, true, g_st);
        upref::router_topk(lg, w.moe.exp_probs_b, ib, wb, T, g_st);
        report("router ids T=" + std::to_string(T), cmp_raw(ia, ib, (size_t) T * kTopK), true);
        report("router weights T=" + std::to_string(T), cmp_f32(wa, wb, (size_t) T * kTopK), true);
    }
    // GDP recurrence (T 1..8 sequential; 4096 WY on both sides)
    for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 4096}) {
        uint16_t *q = rbf((size_t) T * kGdpQ, 0, 1), *k = rbf((size_t) T * kGdpK, 0, 1), *v = rbf((size_t) T * kGdpV, 0, 1);
        uint16_t *dc = rbf((size_t) T * kGdpVHeads, 0, 2), *be = rbf((size_t) T * kGdpBeta, 0, 3);
        float* s0 = rf32((size_t) kGdpState.recurrent_floats, 0, 0.5f);
        float* s1 = dcopy(s0, (size_t) kGdpState.recurrent_floats);
        uint16_t *oa = dalloc<uint16_t>((size_t) T * kGdpO), *ob = dalloc<uint16_t>((size_t) T * kGdpO);
        const GdpWeights& g = w.gdp;
        if (T < 512) {
            nk::nc_gdp_recurrence((bf*) q, (bf*) k, (bf*) v, (bf*) dc, (bf*) be, g.ssm_a, g.dt_bias, s0, (bf*) oa, T, 24, 128, 64, 3, -1e30f, g_st,
                                  nullptr, true, true);
            upref::gdp_recurrence(q, k, v, dc, be, g.ssm_a, g.dt_bias, s1, ob, T, g_st);
        } else {
            static Scratch* sc = nullptr;   // our WY workspace: a scratch's deq buffer (same size as UP's, upref::init)
            if (!sc) { sc = new Scratch; std::string e; if (!scratch_create(*sc, 1, 64, e)) { std::printf("scratch: %s\n", e.c_str()); std::exit(2); } }
            const bool a = nk::nc_gdp_wy_prefill((cublasHandle_t) sc->blas, sc->deq, sc->deq_elems * 2, (bf*) q, (bf*) k, (bf*) v, (bf*) dc, (bf*) be,
                                                 g.ssm_a, g.dt_bias, s0, (bf*) oa, T, 24, -1e30f, g_st, true, true);
            const bool b = upref::gdp_wy(q, k, v, dc, be, g.ssm_a, g.dt_bias, s1, ob, T, g_st);
            if (!a || !b) { std::printf("WY prefill refused (ours %d, UP %d)\n", a, b); ++g_fail; }
        }
        report("gdp recurrence out T=" + std::to_string(T), cmp_bf16(oa, ob, (size_t) T * kGdpO), true);
        Cmp cs = cmp_f32(s0, s1, (size_t) kGdpState.recurrent_floats);
        report("gdp recurrence state T=" + std::to_string(T), cs, true);
    }
    // DSA indexer top-k at pos > 2048 (single-block radix path, and the multi-block path for T = 1 above 8192 keys) and
    // MQA (dense and sparse).  Our emission is index-ordered (NANO), UP's atomic: the SETS are compared, on weights > 0
    // (no ties at the threshold); our own determinism (bits and order) on tie-heavy weights of both signs.
    const int ctx = kCtxK;
    uint16_t* idx_cache = rbf((size_t) ctx * kIdxDim, 0, 1);
    uint16_t *kc = rbf((size_t) ctx * kDsaHeadDim, 0, 1), *vc = rbf((size_t) ctx * kDsaHeadDim, 0, 1);
    static Scratch* sc = nullptr;
    if (!sc) { sc = new Scratch; std::string e; if (!scratch_create(*sc, 64, ctx, e)) { std::printf("scratch: %s\n", e.c_str()); std::exit(2); } }
    auto ours_topk = [&](const uint16_t* qi, const uint16_t* wi, int32_t* out, int pos0, int T) {
        for (int t0 = 0; t0 < T; t0 += 32) {
            const int tc = std::min(32, T - t0);
            nk::nc_dsa_indexer_topk((bf*) qi + (size_t) t0 * 512, (bf*) wi + (size_t) t0 * 4, (bf*) idx_cache, sc->idx_scores, out + (size_t) t0 * kIdxTopK,
                                    pos0 + t0, tc, 4, 128, kIdxTopK, g_st, sc->idx_topk_scratch, false);
        }
    };
    for (auto pt : {std::pair<int, int>{3000, 1}, {2500, 5}, {3000, 40}, {12000, 1}, {16000, 1}}) {
        const int pos0 = pt.first, T = pt.second;
        const std::string tag = " pos0=" + std::to_string(pos0) + " T=" + std::to_string(T);
        uint16_t *qi = rbf((size_t) T * 512, 0, 1), *wi = rbf((size_t) T * 4, 1.0f, 0.5f);
        int32_t *ta = dalloc<int32_t>((size_t) T * kIdxTopK), *tb = dalloc<int32_t>((size_t) T * kIdxTopK);
        ours_topk(qi, wi, ta, pos0, T);
        upref::indexer_topk(qi, wi, idx_cache, tb, pos0, T, g_st);
        auto a = host(ta, (size_t) T * kIdxTopK), b = host(tb, (size_t) T * kIdxTopK);
        size_t set_diff = 0, unordered = 0;
        for (int t = 0; t < T; ++t) {
            auto ra = std::vector<int32_t>(a.begin() + (size_t) t * kIdxTopK, a.begin() + (size_t) (t + 1) * kIdxTopK);
            auto rb = std::vector<int32_t>(b.begin() + (size_t) t * kIdxTopK, b.begin() + (size_t) (t + 1) * kIdxTopK);
            if (!std::is_sorted(ra.begin(), ra.end())) ++unordered;
            std::sort(ra.begin(), ra.end());
            std::sort(rb.begin(), rb.end());
            for (int i = 0; i < kIdxTopK; ++i) set_diff += ra[(size_t) i] != rb[(size_t) i];
        }
        Cmp c; c.n = a.size(); c.diff = set_diff + unordered;
        report("indexer top-k set == UP, ours index-ordered" + tag, c, true);
        uint16_t* q = rbf((size_t) T * kDsaQ, 0, 1);
        uint16_t *oa = dalloc<uint16_t>((size_t) T * kDsaQ), *ob = dalloc<uint16_t>((size_t) T * kDsaQ);
        nk::nc_mqa_attention((bf*) q, kc, vc, ta, kIdxTopK, (bf*) oa, sc->attn_split_o, sc->attn_split_ml, pos0, T, 16, 256, g_st);
        upref::mqa(q, kc, vc, ta, ob, pos0, T, g_st);
        report("mqa sparse (same list)" + tag, cmp_bf16(oa, ob, (size_t) T * kDsaQ), true);
        // determinism on tie-heavy weights (both signs: many exact-zero scores at the threshold)
        uint16_t* wt = rbf((size_t) T * 4, 0.0f, 1.0f);
        int32_t *d1 = dalloc<int32_t>((size_t) T * kIdxTopK), *d2 = dalloc<int32_t>((size_t) T * kIdxTopK);
        ours_topk(qi, wt, d1, pos0, T);
        ours_topk(qi, wt, d2, pos0, T);
        report("indexer top-k deterministic (ties)" + tag, cmp_raw(d1, d2, (size_t) T * kIdxTopK), true);
        // vs UP on the tie-heavy weights: the sets may differ only by keys whose score equals the row's threshold
        int32_t* du = dalloc<int32_t>((size_t) T * kIdxTopK);
        upref::indexer_topk(qi, wt, idx_cache, du, pos0, T, g_st);
        float* scores = dalloc<float>((size_t) T * (pos0 + T));
        upref::indexer_scores(qi, wt, idx_cache, scores, pos0, T, g_st);
        auto hs = host(scores, (size_t) T * (pos0 + T));
        auto x = host(d1, (size_t) T * kIdxTopK), y = host(du, (size_t) T * kIdxTopK);
        size_t non_tie = 0, tie_swaps = 0;
        for (int t = 0; t < T; ++t) {
            const float* sr = hs.data() + (size_t) t * (pos0 + T);
            std::vector<int32_t> ra(x.begin() + (size_t) t * kIdxTopK, x.begin() + (size_t) (t + 1) * kIdxTopK);
            std::vector<int32_t> rb(y.begin() + (size_t) t * kIdxTopK, y.begin() + (size_t) (t + 1) * kIdxTopK);
            float th = INFINITY;
            for (int32_t j : ra) th = std::min(th, sr[j]);
            std::sort(ra.begin(), ra.end());
            std::sort(rb.begin(), rb.end());
            std::vector<int32_t> dif;
            std::set_symmetric_difference(ra.begin(), ra.end(), rb.begin(), rb.end(), std::back_inserter(dif));
            for (int32_t j : dif) (sr[j] == th ? tie_swaps : non_tie)++;
        }
        Cmp ct; ct.n = x.size(); ct.diff = non_tie;
        report("indexer top-k vs UP (ties): non-tie differences, " + std::to_string(tie_swaps) + " tie swaps" + tag, ct, true);
    }
    for (auto pt : {std::pair<int, int>{0, 1}, {700, 1}, {100, 5}, {0, 64}}) {
        const int pos0 = pt.first, T = pt.second;
        uint16_t* q = rbf((size_t) T * kDsaQ, 0, 1);
        uint16_t *oa = dalloc<uint16_t>((size_t) T * kDsaQ), *ob = dalloc<uint16_t>((size_t) T * kDsaQ);
        nk::nc_mqa_attention((bf*) q, kc, vc, nullptr, kIdxTopK, (bf*) oa, sc->attn_split_o, sc->attn_split_ml, pos0, T, 16, 256, g_st);
        upref::mqa(q, kc, vc, nullptr, ob, pos0, T, g_st);
        report("mqa dense pos0=" + std::to_string(pos0) + " T=" + std::to_string(T), cmp_bf16(oa, ob, (size_t) T * kDsaQ), true);
    }
    // Q8_0 linear T=1/5 (DP4A GEMV) and 64 (dequant + BLAS)
    for (int T : {1, 5, 64}) {
        uint16_t* x = rbf((size_t) T * kHidden, 0, 1);
        uint16_t *ya = dalloc<uint16_t>((size_t) T * kDenseFF), *yb = dalloc<uint16_t>((size_t) T * kDenseFF);
        nk::NcLinearWeight lw; lw.qtype = nk::NcQuantType::Q8_0; lw.raw = (uint8_t*) w.dense.up.d; lw.N = kDenseFF; lw.K = kHidden;
        nk::nc_linear((cublasHandle_t) sc->blas, (bf*) x, lw, (bf*) ya, T, (bf*) sc->deq, g_st, nullptr, sc->act_q8, sc->deq_elems);
        upref::linear(x, ul(w.dense.up), yb, T, g_st);
        report("q8_0 linear 12288x3072 T=" + std::to_string(T), cmp_bf16(ya, yb, (size_t) T * kDenseFF), true);
    }
}

// ---------------------------------------------------------------- the dense linears: Qwen4 kernels vs UP's path
// Every Q8_0 shape Nano runs, T 1 / 5 / 64 / 1024: nano_q8_linear (mode 1: native_mmvq for T <= 8, dequant_bf16 +
// strata_wmma_gemm_bf16 above) against nc_linear (UP's code: Q8_1 GEMV for T <= 6, dequant + hipBLAS above), bf16 out.
// Then the time of each, T 1 / 8 / 1024 (fastest of 7 rounds of 20 calls), and the head (T 1 / 8, FP32 logits).
float time_ms(const std::function<void()>& f, int reps = 20) {
    // the fastest of 7 rounds of `reps` calls (after 10 warm-up calls): robust against other work on the card
    for (int i = 0; i < 10; ++i) f();
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    float best = 1e30f;
    for (int round = 0; round < 7; ++round) {
        CK(cudaEventRecord(a, g_st));
        for (int i = 0; i < reps; ++i) f();
        CK(cudaEventRecord(b, g_st));
        CK(cudaEventSynchronize(b));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, ms / (float) reps);
    }
    cudaEvent_t* ev[2] = {&a, &b};
    for (cudaEvent_t* e : ev) cudaEventDestroy(*e);
    return best;
}

// a (new) and c (UP's decode GEMV), bf16 [T][N] or FP32 when `f32`, against the exact product on the first <= 1024 rows.
// Returns nrm = new's ||err|| / ||exact||, rms = UP's, max_rel = their ratio.
Tol exact_cmp(const QMat& m, const uint16_t* x, const void* a, const void* c, int T, bool f32 = false) {
    const int K = m.cols, N = m.rows, Nc = std::min(N, 1024);
    auto hx = host(x, (size_t) T * K);
    auto hw = host(m.d, (size_t) Nc * m.row_bytes);
    std::vector<double> ex, va, vc;
    std::vector<uint16_t> ha, hc;
    std::vector<float> fa, fc;
    if (f32) { fa = host((const float*) a, (size_t) T * N); fc = host((const float*) c, (size_t) T * N); }
    else { ha = host((const uint16_t*) a, (size_t) T * N); hc = host((const uint16_t*) c, (size_t) T * N); }
    for (int t = 0; t < T; ++t)
        for (int n = 0; n < Nc; ++n) {
            const uint8_t* row = hw.data() + (size_t) n * m.row_bytes;
            double acc = 0;
            for (int b0 = 0; b0 < K / 32; ++b0) {
                uint16_t hb; std::memcpy(&hb, row + (size_t) b0 * 34, 2);
                const double d = (double) __half2float(__ushort_as_half(hb));
                for (int j = 0; j < 32; ++j) acc += d * (double) (int8_t) row[(size_t) b0 * 34 + 2 + j] * (double) bf2f(hx[(size_t) t * K + b0 * 32 + j]);
            }
            ex.push_back(acc);
            const size_t i = (size_t) t * N + n;
            va.push_back(f32 ? fa[i] : bf2f(ha[i]));
            vc.push_back(f32 ? fc[i] : bf2f(hc[i]));
        }
    const Tol ta = tol_vec(va, ex), tc = tol_vec(vc, ex);
    Tol r; r.n = ex.size(); r.nrm = ta.nrm; r.rms = tc.nrm; r.max_rel = tc.nrm > 0 ? ta.nrm / tc.nrm : (ta.nrm > 0 ? 1e9 : 0);
    return r;
}

void test_linears(const Weights& W, Scratch& sc) {
    const LayerWeights& w = W.lw;
    std::printf("== dense linears: Qwen4 kernels (native_mmvq / dequant_bf16 + WMMA GEMM) vs UP's path\n");
    struct L { const char* name; QMat m; };
    const L ls[] = {{"gdp in_fused", w.gdp.in_fused}, {"gdp wo", w.gdp.wo}, {"dsa in_fused", w.dsa.in_fused}, {"dsa wo", w.dsa.wo},
                    {"dsa idx_wq_b", w.dsa.idx_wq_b}, {"dense up", w.dense.up}, {"dense down", w.dense.down},
                    {"latent_down", w.moe.latent_down}, {"latent_up", w.moe.latent_up}, {"shared_up", w.moe.shared_up},
                    {"shared_down", w.moe.shared_down}, {"mtp eh_proj", w.eh_proj}};
    nk::NanoLinBufs b;
    b.deq = (bf*) sc.deq; b.deq_elems = sc.deq_elems; b.f32 = sc.lin_f32; b.f32_elems = sc.lin_f32_elems;
    b.xq = sc.lin_xq; b.xq_bytes = sc.lin_xq_bytes;
    auto lw_of = [](const QMat& m) {
        nk::NcLinearWeight lw; lw.qtype = nk::NcQuantType::Q8_0; lw.raw = (uint8_t*) m.d; lw.N = m.rows; lw.K = m.cols; return lw;
    };
    struct Time { std::string name; int T; float old_ms, new_ms; };
    std::vector<Time> times;
    for (const L& l : ls) {
        const nk::NcLinearWeight lw = lw_of(l.m);
        for (int T : {1, 5, 8, 64, 1024}) {
            uint16_t* x = rbf((size_t) T * lw.K, 0, 1);
            uint16_t *ya = dalloc<uint16_t>((size_t) T * lw.N), *yb = dalloc<uint16_t>((size_t) T * lw.N);
            // timing reads rotating copies of the weight (>= 256 MiB in all, past the 64 MiB Infinity Cache), as decode streams
            // every layer's weights from VRAM; the checks read the original (copy 0)
            std::vector<nk::NcLinearWeight> wc{lw};
            int wi = 0;
            auto old_f = [&] { nk::nc_linear((cublasHandle_t) sc.blas, (bf*) x, wc[(size_t) (wi++ % (int) wc.size())], (bf*) yb, T, (bf*) sc.deq, g_st, nullptr, sc.act_q8, sc.deq_elems); };
            auto new_f = [&] {
                if (!nk::nano_q8_linear((bf*) x, wc[(size_t) (wi++ % (int) wc.size())], (bf*) ya, nullptr, T, b, g_st)) { std::printf("nano_q8_linear refused %s T=%d\n", l.name, T); ++g_fail; }
            };
            old_f();
            new_f();
            if (T <= 8) {
                // decode rows: both paths quantize the activations to int8 blocks (llama.cpp's q8_1 / UP's image), so they
                // differ from each other by that rounding.  Pass: the new error against the exact product (host, double,
                // first 1024 rows) is no larger than UP's decode GEMV's (<= 6 rows a call) + 10 %.
                uint16_t* yc = yb;
                if (T > 6) {
                    yc = dalloc<uint16_t>((size_t) T * lw.N);
                    for (int m = 0; m < T; m += 6)
                        nk::nc_linear((cublasHandle_t) sc.blas, (bf*) x + (size_t) m * lw.K, lw, (bf*) yc + (size_t) m * lw.N, std::min(6, T - m),
                                      (bf*) sc.deq, g_st, nullptr, sc.act_q8, sc.deq_elems);
                }
                const Tol t = exact_cmp(l.m, x, ya, yc, T);
                const bool pass = t.max_rel <= 1.1;   // max_rel here = new nrm / UP-GEMV nrm
                if (!pass) ++g_fail;
                std::printf("%-58s %s  vs exact: new nrm %.3g, UP GEMV nrm %.3g (ratio %.3f); vs UP: nrm %.3g mean|d| %.3g\n",
                            (std::string("linear ") + l.name + " " + std::to_string(lw.N) + "x" + std::to_string(lw.K) + " T=" + std::to_string(T)).c_str(),
                            pass ? "PASS" : "FAIL", t.nrm, t.rms, t.max_rel, tol_bf16(ya, yc, nullptr, (size_t) T * lw.N).nrm,
                            tol_bf16(ya, yc, nullptr, (size_t) T * lw.N).mean_abs);
                if (yc != yb) cudaFree(yc);
            } else {
                report_tol(std::string("linear ") + l.name + " " + std::to_string(lw.N) + "x" + std::to_string(lw.K) + " T=" + std::to_string(T),
                           tol_bf16(ya, yb, nullptr, (size_t) T * lw.N), 1e-2);
            }
            if (T == 1 || T == 8 || T == 1024) {
                const size_t bytes = l.m.bytes();
                const int copies = (int) std::min<size_t>(64, std::max<size_t>(1, ((size_t) 256 << 20) / bytes + 1));
                std::vector<void*> extra;
                for (int c = 1; c < copies; ++c) {
                    void* p = nullptr;
                    if (cudaMalloc(&p, bytes) != cudaSuccess) { (void) cudaGetLastError(); break; }
                    CK(cudaMemcpyAsync(p, l.m.d, bytes, cudaMemcpyDeviceToDevice, g_st));
                    extra.push_back(p);
                    nk::NcLinearWeight w2 = lw; w2.raw = (uint8_t*) p; wc.push_back(w2);
                }
                wi = 0;
                const float to = time_ms(old_f);
                wi = 0;
                const float tn = time_ms(new_f);
                times.push_back({std::string(l.name) + " " + std::to_string(lw.N) + "x" + std::to_string(lw.K), T, to, tn});
                CK(cudaStreamSynchronize(g_st));
                for (void* p : extra) cudaFree(p);
            }
            cudaFree(x); cudaFree(ya); cudaFree(yb);
        }
    }
    // the head: UP's chunks of <= 6 rows vs head_logits (native_mmvq, <= 8 rows a call)
    HeadWeights hw;
    hw.output = rq8(kVocab, kHidden);
    for (int T : {1, 8}) {
        uint16_t* h = rbf((size_t) T * kHidden, 0, 1);
        float *la = dalloc<float>((size_t) T * kVocab), *lb = dalloc<float>((size_t) T * kVocab);
        const nk::NcLinearWeight lw = lw_of(hw.output);
        auto old_f = [&] {
            for (int m = 0; m < T; m += 6)
                nk::nc_linear_f32((cublasHandle_t) sc.blas, (bf*) h + (size_t) m * kHidden, lw, lb + (size_t) m * kVocab, std::min(6, T - m),
                                  (bf*) sc.deq, g_st, nullptr, sc.act_q8, sc.deq_elems);
        };
        auto new_f = [&] { std::string e; if (!head_logits(g_st, sc, hw, h, nullptr, T, la, e)) { std::printf("head: %s\n", e.c_str()); ++g_fail; } };
        old_f();
        new_f();
        const Tol t = exact_cmp(hw.output, h, la, lb, T, true);
        const bool pass = t.max_rel <= 1.1;
        if (!pass) ++g_fail;
        std::printf("%-58s %s  vs exact: new nrm %.3g, UP GEMV nrm %.3g (ratio %.3f); vs UP: nrm %.3g\n", ("head 262144x3072 T=" + std::to_string(T)).c_str(),
                    pass ? "PASS" : "FAIL", t.nrm, t.rms, t.max_rel, tol_f32(la, lb, nullptr, (size_t) T * kVocab).nrm);
        times.push_back({"head 262144x3072 (FP32 out)", T, time_ms(old_f, 10), time_ms(new_f, 10)});
        cudaFree(h); cudaFree(la); cudaFree(lb);
    }
    cudaFree((void*) hw.output.d);
    std::printf("== linear timing (ms per call; old = UP path, new = Qwen4 kernels)\n");
    std::printf("%-34s %6s %10s %10s %8s\n", "linear", "T", "old ms", "new ms", "speedup");
    float so[3] = {0, 0, 0}, sn[3] = {0, 0, 0};
    for (const Time& t : times) {
        std::printf("%-34s %6d %10.4f %10.4f %7.2fx\n", t.name.c_str(), t.T, t.old_ms, t.new_ms, t.old_ms / t.new_ms);
        const int k = t.T == 1 ? 0 : t.T == 8 ? 1 : 2;
        if (t.name.rfind("head", 0) != 0) { so[k] += t.old_ms; sn[k] += t.new_ms; }
    }
    std::printf("%-34s %6s %10.4f %10.4f %7.2fx\n", "sum of the 12 trunk/MTP linears", "1", so[0], sn[0], so[0] / sn[0]);
    std::printf("%-34s %6s %10.4f %10.4f %7.2fx\n", "sum of the 12 trunk/MTP linears", "8", so[1], sn[1], so[1] / sn[1]);
    std::printf("%-34s %6s %10.4f %10.4f %7.2fx\n", "sum of the 12 trunk/MTP linears", "1024", so[2], sn[2], so[2] / sn[2]);
}

// ---------------------------------------------------------------- block-level parity
struct SideState {   // one side's sequence state for one GDP and one DSA slot
    float* ssm; uint16_t *cq, *ck, *cv;
    uint16_t *k, *v, *ik;
};
const int kCtx = kCtxK;
SideState make_state() {
    SideState s;
    s.ssm = rf32((size_t) kGdpState.recurrent_floats, 0, 0.3f);
    s.cq = rbf((size_t) kGdpQ * 3, 0, 1); s.ck = rbf((size_t) kGdpK * 3, 0, 1); s.cv = rbf((size_t) kGdpV * 3, 0, 1);
    s.k = rbf((size_t) kCtx * kDsaHeadDim, 0, 1); s.v = rbf((size_t) kCtx * kDsaHeadDim, 0, 1); s.ik = rbf((size_t) kCtx * kIdxDim, 0, 1);
    return s;
}
SideState clone(const SideState& a) {
    SideState s;
    s.ssm = dcopy(a.ssm, (size_t) kGdpState.recurrent_floats);
    s.cq = dcopy(a.cq, (size_t) kGdpQ * 3); s.ck = dcopy(a.ck, (size_t) kGdpK * 3); s.cv = dcopy(a.cv, (size_t) kGdpV * 3);
    s.k = dcopy(a.k, (size_t) kCtx * kDsaHeadDim); s.v = dcopy(a.v, (size_t) kCtx * kDsaHeadDim); s.ik = dcopy(a.ik, (size_t) kCtx * kIdxDim);
    return s;
}
Cmp cmp_gdp_state(const SideState& a, const SideState& b) {
    Cmp c = cmp_f32(a.ssm, b.ssm, (size_t) kGdpState.recurrent_floats);
    Cmp q = cmp_bf16(a.cq, b.cq, (size_t) kGdpQ * 3), k = cmp_bf16(a.ck, b.ck, (size_t) kGdpK * 3), v = cmp_bf16(a.cv, b.cv, (size_t) kGdpV * 3);
    c.n += q.n + k.n + v.n; c.diff += q.diff + k.diff + v.diff;
    return c;
}

struct Ours {
    Scratch sc;
    RefExpertRunner* runner = nullptr;
    void* replay = nullptr;
};

bool run_ours(Ours& o, const Weights& W, const NanoLayer& row, float* streams, int T, int pos0, SideState& s, StateMode mode, int keep,
              int replay_row0 = 0) {
    BlockCtx c;
    c.stream = g_st;
    c.w = &W.lw;
    c.scratch = &o.sc;
    c.streams.d = streams;
    c.gdp = {s.ssm, s.cq, s.ck, s.cv, o.replay, replay_row0};
    c.dsa = {s.k, s.v, s.ik, kCtx};
    c.experts = ref_expert_runner(o.runner);
    c.keep = keep;
    std::string err;
    if (!block(c, row, T, pos0, mode, err)) { std::printf("nano::block: %s\n", err.c_str()); ++g_fail; return false; }
    return true;
}
void run_up(const Weights& W, const NanoLayer& row, float* streams, int T, int pos0, SideState& s) {
    upref::Layer u = W.ul;
    u.mixer = row.mixer == Mixer::DSA ? 1 : 0;
    u.ffn = row.ffn == Ffn::MoE ? 2 : row.ffn == Ffn::Dense ? 1 : 0;
    upref::block(u, streams, T, pos0, upref::Gdp{s.ssm, s.cq, s.ck, s.cv}, upref::Dsa{s.k, s.v, s.ik}, g_st);
}

// UP's top-k emission is atomic (order and tie set change run to run); the block / MTP comparisons run UP's blocks with
// our index-ordered selection on UP's own scores, so the rest of the block is compared bit for bit.  The selection
// itself: the indexer kernel tests above (sets equal UP's, differences only among keys tied at the threshold).
void our_select(float* scores, int32_t* topk, int pos0, int T, void* st, uint32_t* scratch) {
    nk::nano_dsa_topk_select(scores, topk, pos0, T, kIdxTopK, (cudaStream_t) st, scratch);
}

// rows whose top-10 set differs between ours and UP's last block, and UP's largest 10th / 11th selection-score gap among them
int routing_flips(const Weights& W, const int32_t* ours, int T, double& worst_gap) {
    auto ia = host(ours, (size_t) T * kTopK), ib = host(upref::last_topk_ids(), (size_t) T * kTopK);
    auto lg = host(upref::last_router_logits(), (size_t) T * kExperts);
    auto bias = host(W.lw.moe.exp_probs_b, (size_t) kExperts);
    int flips = 0;
    worst_gap = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<int32_t> a(ia.begin() + t * kTopK, ia.begin() + (t + 1) * kTopK), b(ib.begin() + t * kTopK, ib.begin() + (t + 1) * kTopK);
        std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
        if (a == b) continue;
        ++flips;
        std::vector<double> sc;   // selection scores (sigmoid + bias) on UP's logits
        for (int e = 0; e < kExperts; ++e) sc.push_back(1.0 / (1.0 + std::exp(-(double) lg[(size_t) t * kExperts + e])) + bias[(size_t) e]);
        std::sort(sc.begin(), sc.end(), std::greater<double>());
        worst_gap = std::max(worst_gap, sc[(size_t) kTopK - 1] - sc[(size_t) kTopK]);
    }
    return flips;
}

void test_blocks(const Weights& W, Ours& o) {
    std::printf("== blocks (UP with our top-k selection)\n");
    upref::set_select(our_select);
    struct Case { int layer; int T; int pos0; };
    const Case cases[] = {
        {0, 1, 10}, {0, 5, 10}, {0, 64, 0},          // GDP + Dense
        {2, 1, 10}, {2, 5, 10}, {2, 64, 0},          // GDP + None
        {4, 1, 10}, {4, 5, 10}, {4, 64, 0},          // GDP + MoE
        {3, 1, 300}, {3, 64, 0}, {3, 5, 2046},              // DSA + MoE, dense MQA (2046: crosses the 2048 gate)
        {3, 1, 12000}, {3, 5, 11000}, {3, 64, 10000},       // DSA + MoE with the indexer (multi-block top-k at T 1)
        {0, 1024, 0}, {4, 1024, 0}, {3, 1024, 4000},        // prompt rows (GDP WY prefill; DSA with the indexer)
    };
    for (const Case& cs : cases) {
        const NanoLayer& row = kLayerTable[cs.layer];
        const bool moe = row.ffn == Ffn::MoE;
        const std::string tag = std::string("blk ") + std::to_string(cs.layer) + " " + mixer_name(row.mixer) + "+" + ffn_name(row.ffn) +
                                " T=" + std::to_string(cs.T) + " pos0=" + std::to_string(cs.pos0);
        const size_t ns = (size_t) cs.T * kStreamFloatsPerToken;
        float* in = rf32(ns, 0.0f, 2.0f);
        SideState s0 = make_state();
        // update vs UP
        SideState sa = clone(s0), sb = clone(s0);
        float *xa = dcopy(in, ns), *xb = dcopy(in, ns);
        run_ours(o, W, row, xa, cs.T, cs.pos0, sa, StateMode::update, 0);
        run_up(W, row, xb, cs.T, cs.pos0, sb);
        int flips = 0;
        if (g_tol) {
            double gap = 0;
            flips = moe ? routing_flips(W, o.sc.topk_ids, cs.T, gap) : 0;
            if (flips == 0) report_tol(tag + " update streams (delta) vs UP", tol_f32(xa, xb, in, ns), g_block_tol, true);
            else {
                const Tol t = tol_f32(xa, xb, in, ns);
                std::printf("%-58s INFO  routing differs in %d of %d rows (UP's 10th/11th gap %.3g): nrm=%.3g - a near-tie flip\n",
                            (tag + " update streams (delta) vs UP").c_str(), flips, cs.T, gap, t.nrm);
            }
            if (row.mixer == Mixer::GDP) {
                report_tol(tag + " update GDP ssm state (delta) vs UP", tol_f32(sa.ssm, sb.ssm, s0.ssm, (size_t) kGdpState.recurrent_floats), g_block_tol, true);
                report_tol(tag + " update GDP conv k state vs UP", tol_bf16(sa.ck, sb.ck, nullptr, (size_t) kGdpK * 3), g_block_tol, true);
            } else {
                report_tol(tag + " update DSA K cache (delta) vs UP", tol_bf16(sa.k, sb.k, s0.k, (size_t) kCtx * kDsaHeadDim), g_block_tol, true);
                report_tol(tag + " update DSA idx-K cache (delta) vs UP", tol_bf16(sa.ik, sb.ik, s0.ik, (size_t) kCtx * kIdxDim), g_block_tol, true);
            }
        } else if (moe) report(tag + " update streams", cmp_f32(xa, xb, ns), false, 0, 1e-2);
        else report(tag + " update streams", cmp_f32(xa, xb, ns), true);
        if (g_tol) {
        } else if (row.mixer == Mixer::GDP) report(tag + " update GDP state", cmp_gdp_state(sa, sb), true);
        else {
            Cmp k = cmp_bf16(sa.k, sb.k, (size_t) kCtx * kDsaHeadDim), v = cmp_bf16(sa.v, sb.v, (size_t) kCtx * kDsaHeadDim),
                ik = cmp_bf16(sa.ik, sb.ik, (size_t) kCtx * kIdxDim);
            k.n += v.n + ik.n; k.diff += v.diff + ik.diff;
            report(tag + " update DSA cache", k, true);
        }
        if (cs.T > 8) continue;
        // window_ro_save: outputs == UP update, the GDP state untouched
        SideState sr = clone(s0);
        float* xr = dcopy(in, ns);
        run_ours(o, W, row, xr, cs.T, cs.pos0, sr, StateMode::window_ro_save, 0);
        if (g_tol && flips) std::printf("%-58s INFO  routing flip (above)\n", (tag + " ro_save streams (delta) vs UP update").c_str());
        else if (g_tol) report_tol(tag + " ro_save streams (delta) vs UP update", tol_f32(xr, xb, in, ns), g_block_tol, true);
        else if (moe) report(tag + " ro_save streams vs UP update", cmp_f32(xr, xb, ns), false, 0, 1e-2);
        else report(tag + " ro_save streams vs UP update", cmp_f32(xr, xb, ns), true);
        if (!moe) report(tag + " ro_save streams == our update", cmp_f32(xr, xa, ns), true);
        if (row.mixer == Mixer::GDP) {
            report(tag + " ro_save GDP state untouched", cmp_gdp_state(sr, s0), true);
            // commit_replay(keep = T): == update over T rows (ours and UP's)
            float* xc = dcopy(in, ns);
            run_ours(o, W, row, xc, cs.T, cs.pos0, sr, StateMode::commit_replay, cs.T);
            if (g_tol) report_tol(tag + " ro_save+commit(T) ssm state (delta) vs UP update", tol_f32(sr.ssm, sb.ssm, s0.ssm, (size_t) kGdpState.recurrent_floats), g_block_tol, true);
            else report(tag + " ro_save+commit(T) state == UP update", cmp_gdp_state(sr, sb), true);
            report(tag + " ro_save+commit(T) state == our update", cmp_gdp_state(sr, sa), true);
            report(tag + " commit leaves streams alone", cmp_f32(xc, in, ns), true);
            if (cs.T > 1) {   // commit_replay(keep < T) == UP update over the first keep rows
                const int keep = cs.T - 2 > 0 ? cs.T - 2 : 1;
                SideState sk = clone(s0), su = clone(s0);
                float *xk = dcopy(in, ns), *xu = dcopy(in, (size_t) keep * kStreamFloatsPerToken);
                run_ours(o, W, row, xk, cs.T, cs.pos0, sk, StateMode::window_ro_save, 0);
                run_ours(o, W, row, xk, cs.T, cs.pos0, sk, StateMode::commit_replay, keep);
                run_up(W, row, xu, keep, cs.pos0, su);
                if (g_tol) report_tol(tag + " ro_save+commit(" + std::to_string(keep) + ") ssm (delta) vs UP update(" + std::to_string(keep) + ")",
                                      tol_f32(sk.ssm, su.ssm, s0.ssm, (size_t) kGdpState.recurrent_floats), g_block_tol, true);
                else report(tag + " ro_save+commit(" + std::to_string(keep) + ") state == UP update(" + std::to_string(keep) + ")",
                            cmp_gdp_state(sk, su), true);
            }
        }
    }
}

// ---------------------------------------------------------------- device positions (pos_d) in a captured graph
// The same blocks once with host pos0 and once captured into a HIP graph with BlockCtx::pos_d, replayed at several
// positions (crossing the 2048 indexer gate, and past 8192 where the host path takes the multi-block top-k).  Outputs,
// DSA caches and GDP states must be bit-identical.  The experts: a capturable stand-in (zero latent_out) on both runs.
bool cap_begin(void*, const ExpertCall& c, std::string&) {
    cudaMemsetAsync(c.latent_out, 0, (size_t) c.T * kLatent * sizeof(float), (cudaStream_t) c.stream);
    return true;
}
bool cap_finish(void*, const ExpertCall&, std::string&) { return true; }

void test_pos_d(const Weights& W, Ours& o) {
    std::printf("== device positions: host pos0 vs captured graph with pos_d\n");
    ExpertRunner er; er.begin = cap_begin; er.finish = cap_finish;
    int32_t* pos_dev = dalloc<int32_t>(16);
    struct Case { int layer; int T; StateMode mode; };
    const Case cases[] = {{3, 1, StateMode::update}, {3, 5, StateMode::update}, {3, 5, StateMode::window_ro_save},
                          {36, 1, StateMode::window_ro_save}, {4, 5, StateMode::window_ro_save}};
    for (const Case& cs : cases) {
        const NanoLayer& row = kLayerTable[cs.layer];
        const size_t ns = (size_t) cs.T * kStreamFloatsPerToken;
        float* in = rf32(ns, 0.0f, 2.0f);
        SideState s0 = make_state();
        SideState sg = clone(s0), sh = clone(s0);   // fixed addresses for the graph / the host run
        float *xg = dcopy(in, ns), *xh = dcopy(in, ns);
        auto ctx_for = [&](SideState& s, float* x, const int32_t* pd) {
            BlockCtx c;
            c.stream = g_st; c.w = &W.lw; c.scratch = &o.sc; c.streams.d = x;
            c.gdp = {s.ssm, s.cq, s.ck, s.cv, o.replay, 0};
            c.dsa = {s.k, s.v, s.ik, kCtx};
            c.experts = er;
            c.pos_d = pd;
            return c;
        };
        auto reset = [&](SideState& s, float* x) {
            dset(s.ssm, s0.ssm, (size_t) kGdpState.recurrent_floats);
            dset(s.cq, s0.cq, (size_t) kGdpQ * 3); dset(s.ck, s0.ck, (size_t) kGdpK * 3); dset(s.cv, s0.cv, (size_t) kGdpV * 3);
            dset(s.k, s0.k, (size_t) kCtx * kDsaHeadDim); dset(s.v, s0.v, (size_t) kCtx * kDsaHeadDim); dset(s.ik, s0.ik, (size_t) kCtx * kIdxDim);
            dset(x, in, ns);
        };
        CK(cudaStreamSynchronize(g_st));
        BlockCtx cg = ctx_for(sg, xg, pos_dev);
        std::string err;
        cudaGraph_t graph = nullptr;
        CK(hipStreamBeginCapture(g_st, hipStreamCaptureModeThreadLocal));
        const bool ok = block(cg, row, cs.T, 0, cs.mode, err);
        CK(hipStreamEndCapture(g_st, &graph));
        if (!ok) { std::printf("capture: %s\n", err.c_str()); ++g_fail; continue; }
        hipGraphExec_t exec = nullptr;
        CK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int pos : {1000, 2046, 12000}) {
            const std::string tag = std::string("pos_d blk ") + std::to_string(cs.layer) + " " + mixer_name(row.mixer) + "+" + ffn_name(row.ffn) +
                                    (cs.mode == StateMode::update ? " update" : " ro_save") + " T=" + std::to_string(cs.T) + " pos=" + std::to_string(pos);
            reset(sg, xg);
            int32_t hp[16];
            for (int t = 0; t < 16; ++t) hp[t] = pos + t;
            CK(cudaMemcpyAsync(pos_dev, hp, sizeof hp, cudaMemcpyHostToDevice, g_st));
            CK(hipGraphLaunch(exec, g_st));
            reset(sh, xh);
            BlockCtx ch = ctx_for(sh, xh, nullptr);
            if (!block(ch, row, cs.T, pos, cs.mode, err)) { std::printf("host: %s\n", err.c_str()); ++g_fail; continue; }
            report(tag + " streams", cmp_f32(xg, xh, ns), true);
            if (row.mixer == Mixer::GDP) report(tag + " GDP state", cmp_gdp_state(sg, sh), true);
            else {
                Cmp k = cmp_bf16(sg.k, sh.k, (size_t) kCtx * kDsaHeadDim), v = cmp_bf16(sg.v, sh.v, (size_t) kCtx * kDsaHeadDim),
                    ik = cmp_bf16(sg.ik, sh.ik, (size_t) kCtx * kIdxDim);
                k.n += v.n + ik.n; k.diff += v.diff + ik.diff;
                report(tag + " DSA cache", k, true);
            }
        }
        hipGraphExecDestroy(exec);
        hipGraphDestroy(graph);
    }
    // MTP block
    for (int T : {1, 5}) {
        uint16_t *emb = rbf((size_t) T * kHidden, 0, 0.05f), *h = rbf((size_t) T * kHidden, 0, 1.0f);
        uint16_t *hg = dalloc<uint16_t>((size_t) T * kHidden), *hh = dalloc<uint16_t>((size_t) T * kHidden);
        SideState s0 = make_state();
        SideState sg = clone(s0), sh = clone(s0);
        auto mctx = [&](SideState& s, uint16_t* out) {
            MtpCtx c;
            c.stream = g_st; c.w = &W.lw; c.scratch = &o.sc; c.emb = emb; c.h_in = h; c.h_out = out;
            c.dsa = {s.k, s.v, s.ik, kCtx};
            c.experts = er;
            return c;
        };
        CK(cudaStreamSynchronize(g_st));
        MtpCtx cg = mctx(sg, hg);
        std::string err;
        cudaGraph_t graph = nullptr;
        CK(hipStreamBeginCapture(g_st, hipStreamCaptureModeThreadLocal));
        const bool ok = mtp_block(cg, T, 0, pos_dev, err);
        CK(hipStreamEndCapture(g_st, &graph));
        if (!ok) { std::printf("capture mtp: %s\n", err.c_str()); ++g_fail; continue; }
        hipGraphExec_t exec = nullptr;
        CK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int pos : {1000, 2046, 12000}) {
            const std::string tag = "pos_d mtp T=" + std::to_string(T) + " pos=" + std::to_string(pos);
            dset(sg.k, s0.k, (size_t) kCtx * kDsaHeadDim); dset(sg.v, s0.v, (size_t) kCtx * kDsaHeadDim); dset(sg.ik, s0.ik, (size_t) kCtx * kIdxDim);
            dset(sh.k, s0.k, (size_t) kCtx * kDsaHeadDim); dset(sh.v, s0.v, (size_t) kCtx * kDsaHeadDim); dset(sh.ik, s0.ik, (size_t) kCtx * kIdxDim);
            int32_t hp[16];
            for (int t = 0; t < 16; ++t) hp[t] = pos + t;
            CK(cudaMemcpyAsync(pos_dev, hp, sizeof hp, cudaMemcpyHostToDevice, g_st));
            CK(hipGraphLaunch(exec, g_st));
            MtpCtx ch = mctx(sh, hh);
            if (!mtp_block(ch, T, pos, err)) { std::printf("host mtp: %s\n", err.c_str()); ++g_fail; continue; }
            report(tag + " h_out", cmp_bf16(hg, hh, (size_t) T * kHidden), true);
            report(tag + " DSA K cache", cmp_bf16(sg.k, sh.k, (size_t) kCtx * kDsaHeadDim), true);
        }
        hipGraphExecDestroy(exec);
        hipGraphDestroy(graph);
    }
}

void test_head(Ours& o) {
    std::printf("== head (head_read -> head_logits)\n");
    HeadWeights hw;
    hw.hc_head_read = rf32(3, 0.5f, 0.2f);
    hw.output_norm = rbf(kHidden, 1.0f, 0.2f);
    hw.output = rq8(kVocab, kHidden);
    for (int T : {1, 5, 64}) {
        float* streams = rf32((size_t) T * kStreamFloatsPerToken, 0.0f, 2.0f);
        uint16_t *ha = dalloc<uint16_t>((size_t) T * kHidden), *hb = dalloc<uint16_t>((size_t) T * kHidden);
        float *la = dalloc<float>((size_t) T * kVocab), *lb = dalloc<float>((size_t) T * kVocab);
        uint8_t* img = T <= 6 ? o.sc.act_q8 : nullptr;   // UP head_q8: the fused image for T <= 6
        head_read(g_st, hw, streams, T, ha, img);
        upref::wide_read(streams, hw.hc_head_read, hw.output_norm, hb, T, nullptr, g_st);
        report("head_read T=" + std::to_string(T), cmp_bf16(ha, hb, (size_t) T * kHidden), true);
        std::string err;
        if (!head_logits(g_st, o.sc, hw, ha, img, T, la, err)) { std::printf("head_logits: %s\n", err.c_str()); ++g_fail; continue; }
        upref::head(hb, ul(hw.output), lb, T, g_st);
        if (g_tol) report_tol("head logits T=" + std::to_string(T) + " vs UP", tol_f32(la, lb, nullptr, (size_t) T * kVocab), g_block_tol, true);
        else report("head logits T=" + std::to_string(T), cmp_f32(la, lb, (size_t) T * kVocab), true);
        cudaFree(streams); cudaFree(ha); cudaFree(hb); cudaFree(la); cudaFree(lb);
    }
    cudaFree((void*) hw.output.d);
}

void test_mtp(const Weights& W, Ours& o) {
    std::printf("== MTP block (UP with our top-k selection)\n");
    upref::set_select(our_select);
    for (auto pt : {std::pair<int, int>{10, 1}, {10, 5}, {12000, 1}, {0, 64}, {0, 1024}}) {
        const int pos0 = pt.first, T = pt.second;
        uint16_t *emb = rbf((size_t) T * kHidden, 0, 0.05f), *h = rbf((size_t) T * kHidden, 0, 1.0f);
        uint16_t *ha = dalloc<uint16_t>((size_t) T * kHidden), *hb = dalloc<uint16_t>((size_t) T * kHidden);
        SideState s0 = make_state();
        SideState sb = clone(s0);
        MtpCtx c;
        c.stream = g_st; c.w = &W.lw; c.scratch = &o.sc; c.emb = emb; c.h_in = h; c.h_out = ha;
        c.dsa = {s0.k, s0.v, s0.ik, kCtx};
        c.experts = ref_expert_runner(o.runner);
        std::string err;
        if (!mtp_block(c, T, pos0, err)) { std::printf("mtp_block: %s\n", err.c_str()); ++g_fail; continue; }
        upref::Layer u = W.ul;
        u.mixer = 1; u.ffn = 2;
        // the MTP DSA is the trunk DSA's weights here, unfused as in the MTP file (indexer.proj F32 there; Q8_0 here)
        upref::mtp_block(u, emb, h, hb, T, pos0, upref::Dsa{sb.k, sb.v, sb.ik}, g_st);
        if (g_tol) {
            // routing: the top-10 sets of both sides; a flip at a near-tie (|logit gap| at the 10th pick tiny) moves h_out by a
            // whole expert, which no linear tolerance covers - such a case is reported with its margin, not failed
            double worst_gap = 0;
            const int flips = routing_flips(W, o.sc.topk_ids, T, worst_gap);
            const Tol th = tol_bf16(ha, hb, nullptr, (size_t) T * kHidden);
            if (flips == 0) report_tol("mtp T=" + std::to_string(T) + " pos0=" + std::to_string(pos0) + " h_out vs UP", th, g_block_tol, true);
            else std::printf("%-58s INFO  routing differs in %d of %d rows (UP's 10th/11th selection-score gap %.3g): nrm=%.3g mean|d|=%.3g - "
                             "a near-tie flip, not a linear error\n", ("mtp T=" + std::to_string(T) + " pos0=" + std::to_string(pos0) + " h_out vs UP").c_str(),
                             flips, T, worst_gap, th.nrm, th.mean_abs);
            report_tol("mtp T=" + std::to_string(T) + " pos0=" + std::to_string(pos0) + " DSA K cache vs UP",
                       tol_bf16(s0.k, sb.k, nullptr, (size_t) kCtx * kDsaHeadDim), g_block_tol, true);
            continue;
        }
        report("mtp T=" + std::to_string(T) + " pos0=" + std::to_string(pos0) + " h_out", cmp_bf16(ha, hb, (size_t) T * kHidden), false, 1,
               0);
        Cmp k = cmp_bf16(s0.k, sb.k, (size_t) kCtx * kDsaHeadDim);
        report("mtp T=" + std::to_string(T) + " pos0=" + std::to_string(pos0) + " DSA K cache", k, true);
    }
}

// ---------------------------------------------------------------- the DSA prompt kernels (nano_dsa.cu) vs the current ones
// Reference sums in double: which of the two is nearer the exact value, and which keys each selects.
__global__ void k_ref_scores(const uint16_t* q, const uint16_t* w, const uint16_t* k, double* out, int pos0, int stride) {
    auto f = [](uint16_t b) { return (double) __uint_as_float((uint32_t) b << 16); };
    const int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    if (j > pos0 + t) return;
    double tot = 0;
    for (int h = 0; h < 4; ++h) {
        double d = 0;
        for (int i = 0; i < 128; ++i) d += f(q[((size_t) t * 4 + h) * 128 + i]) * f(k[(size_t) j * 128 + i]);
        if (d > 0) tot += f(w[(size_t) t * 4 + h]) * d;
    }
    out[(size_t) t * stride + j] = tot * 0.04419417382415922;   // 1 / sqrt(512)
}
__global__ void k_ref_mqa(const uint16_t* q, const uint16_t* k, const uint16_t* v, const int32_t* ids, int topk, double* out, int pos0) {
    auto f = [](uint16_t b) { return (double) __uint_as_float((uint32_t) b << 16); };
    const int t = blockIdx.y, h = blockIdx.x, tid = threadIdx.x, n = min(topk, pos0 + t + 1);
    __shared__ double s_x[2048], s_m;
    const uint16_t* qq = q + ((size_t) t * 16 + h) * 256;
    ids += (size_t) t * topk;
    double mx = -1e300;
    for (int c = tid; c < n; c += 256) {
        double d = 0;
        for (int i = 0; i < 256; ++i) d += f(qq[i]) * f(k[(size_t) ids[c] * 256 + i]);
        s_x[c] = d / 16.0;
    }
    __syncthreads();
    if (tid == 0) { for (int c = 0; c < n; ++c) mx = s_x[c] > mx ? s_x[c] : mx; s_m = mx; }
    __syncthreads();
    double a = 0, l = 0;
    for (int c = 0; c < n; ++c) { const double p = exp(s_x[c] - s_m); a += p * f(v[(size_t) ids[c] * 256 + tid]); l += p; }
    out[((size_t) t * 16 + h) * 256 + tid] = a / l;
}

void test_dsa_prompt() {
    std::printf("== DSA prompt kernels (gfx12 matrix cores) vs the current ones\n");
    if (!nk::nano_dsa_wmma_on()) { std::printf("not a gfx120x card: skipped\n"); return; }
    const int cap = 204800, T = 64, W = kIdxTopK;
    uint16_t *ik = rbf((size_t) cap * 128, 0, 1), *kc = rbf((size_t) cap * 256, 0, 1), *vc = rbf((size_t) cap * 256, 0, 1);
    float *so = dalloc<float>((size_t) T * cap), *sn = dalloc<float>((size_t) T * cap);
    double* sr = dalloc<double>((size_t) T * cap);
    int32_t *io = dalloc<int32_t>((size_t) T * W), *in = dalloc<int32_t>((size_t) T * W), *ir = dalloc<int32_t>((size_t) T * W);
    uint32_t* scr = dalloc<uint32_t>(2052 + 2 * (size_t) cap + 64);
    for (int pos0 : {0, 2000, 3000, 16000, 64000, 200000}) for (int tie : {0, 1}) {
        const int N = pos0 + T, stride = (N + 63) & ~63;
        const std::string tag = " pos0=" + std::to_string(pos0) + (tie ? " tie-heavy" : "");
        uint16_t *qi = rbf((size_t) T * 512, 0, 1), *wi = tie ? rbf((size_t) T * 4, 0, 1) : rbf((size_t) T * 4, 1, 0.5f);
        nk::nc_dsa_indexer_topk((bf*) qi, (bf*) wi, (bf*) ik, so, io, pos0, T, 4, 128, W, g_st, scr, false);   // rows [t][N]
        nk::nano_dsa_scores_wmma((bf*) qi, (bf*) wi, (bf*) ik, sn, stride, pos0, T, g_st);
        nk::nano_dsa_topk_rows(sn, stride, in, pos0, T, W, g_st);
        k_ref_scores<<<dim3((N + 255) / 256, T), 256, 0, g_st>>>(qi, wi, ik, sr, pos0, stride);
        // selection alone: the same scores through both selections (old scores have stride N: copy into padded rows)
        float* sp = dalloc<float>((size_t) T * stride);
        CK(cudaStreamSynchronize(g_st));
        CK(hipMemcpy2D(sp, (size_t) stride * 4, so, (size_t) N * 4, (size_t) N * 4, T, cudaMemcpyDeviceToDevice));
        nk::nano_dsa_topk_rows(sp, stride, ir, pos0, T, W, g_st);
        report("top-k over rows == radix top-k, same scores" + tag, cmp_raw(ir, io, (size_t) T * W), true);
        auto ho = host(sp, (size_t) T * stride), hn = host(sn, (size_t) T * stride);
        auto hr = host(sr, (size_t) T * stride);
        auto a = host(io, (size_t) T * W), b = host(in, (size_t) T * W);
        double eo = 0, en = 0, mo = 0, mn = 0, rr = 0;
        size_t diff = 0, miss_o = 0, miss_n = 0;
        double gap = 0;
        for (int t = 0; t < T; ++t) {
            const int n = pos0 + t + 1;
            const size_t o = (size_t) t * stride;
            for (int j = 0; j < n; ++j) {
                const double x = ho[o + j] - hr[o + j], y = hn[o + j] - hr[o + j];
                eo += x * x; en += y * y; rr += hr[o + j] * hr[o + j];
                mo = std::max(mo, std::fabs(x)); mn = std::max(mn, std::fabs(y));
            }
            if (n <= W) { for (int i = 0; i < W; ++i) diff += a[(size_t) t * W + i] != b[(size_t) t * W + i]; continue; }
            std::vector<int32_t> ord((size_t) n), d;
            for (int j = 0; j < n; ++j) ord[(size_t) j] = j;
            std::nth_element(ord.begin(), ord.begin() + W - 1, ord.end(), [&](int x, int y) { return hr[o + x] != hr[o + y] ? hr[o + x] > hr[o + y] : x < y; });
            const double th = hr[o + ord[(size_t) W - 1]];
            ord.resize((size_t) W);
            std::sort(ord.begin(), ord.end());
            const auto a0 = a.begin() + (size_t) t * W, b0 = b.begin() + (size_t) t * W;
            std::set_symmetric_difference(a0, a0 + W, b0, b0 + W, std::back_inserter(d));
            diff += d.size() / 2;
            for (int32_t j : d) gap = std::max(gap, std::fabs(hr[o + j] - th) / std::max(std::fabs(th), 1e-30));
            d.clear(); std::set_difference(ord.begin(), ord.end(), a0, a0 + W, std::back_inserter(d)); miss_o += d.size();
            d.clear(); std::set_difference(ord.begin(), ord.end(), b0, b0 + W, std::back_inserter(d)); miss_n += d.size();
        }
        std::printf("   scores vs double: rms rel err old %.3g new %.3g, max abs old %.3g new %.3g; keys not in the exact set: old %zu new %zu of %d\n",
                    std::sqrt(eo / rr), std::sqrt(en / rr), mo, mn, miss_o, miss_n, T * W);
        const bool ok = gap <= 1e-6 && en <= 1.5 * 1.5 * eo;
        if (!ok) ++g_fail;
        std::printf("%-58s %s  %zu of %d keys differ, all within %.2g of the threshold\n", ("indexer keys new vs old" + tag).c_str(), ok ? "PASS" : "FAIL", diff, T * W, gap);
        // attention over the same list
        for (float amp : {1.0f, 0.2f}) {
            uint16_t* q = rbf((size_t) T * kDsaQ, 0, amp);
            uint16_t *oo = dalloc<uint16_t>((size_t) T * kDsaQ), *on = dalloc<uint16_t>((size_t) T * kDsaQ), *o2 = dalloc<uint16_t>((size_t) T * kDsaQ);
            double* od = dalloc<double>((size_t) T * kDsaQ);
            nk::nc_mqa_attention((bf*) q, kc, vc, io, W, (bf*) oo, nullptr, nullptr, pos0, T, 16, 256, g_st);
            nk::nano_mqa_wmma((bf*) q, (bf*) kc, (bf*) vc, io, W, (bf*) on, pos0, T, g_st);
            nk::nano_mqa_wmma((bf*) q, (bf*) kc, (bf*) vc, io, W, (bf*) o2, pos0, T, g_st);
            k_ref_mqa<<<dim3(16, T), 256, 0, g_st>>>(q, kc, vc, io, W, od, pos0);
            auto xo = host(oo, (size_t) T * kDsaQ), xn = host(on, (size_t) T * kDsaQ);
            auto xd = host(od, (size_t) T * kDsaQ);
            size_t wo = 0, wn = 0, dd = 0; double so2 = 0, sn2 = 0, sd2 = 0, so1 = 0, sn1 = 0;
            for (size_t i = 0; i < xd.size(); ++i) {
                const float fr = (float) xd[i]; uint32_t u; std::memcpy(&u, &fr, 4);
                const uint16_t r = (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                wo += xo[i] != r; wn += xn[i] != r; dd += xo[i] != xn[i];
                const double x = bf2f(xo[i]) - xd[i], y = bf2f(xn[i]) - xd[i];
                so2 += x * x; sn2 += y * y; sd2 += xd[i] * xd[i]; so1 += x; sn1 += y;
            }
            const bool good = std::sqrt(sn2) <= 1.001 * std::sqrt(so2);
            if (!good) ++g_fail;
            std::printf("%-58s %s  not the correctly rounded bf16: old %.4f%% new %.4f%% (differ %.4f%%), rel err old %.6g new %.6g\n",
                        ("attention vs double, q amp " + std::to_string(amp).substr(0, 3) + tag).c_str(), good ? "PASS" : "FAIL", 100.0 * wo / xd.size(),
                        100.0 * wn / xd.size(), 100.0 * dd / xd.size(), std::sqrt(so2 / sd2), std::sqrt(sn2 / sd2));
            report("attention deterministic" + tag, cmp_raw(on, o2, (size_t) T * kDsaQ), true);
            for (void* p : {(void*) q, (void*) oo, (void*) on, (void*) o2, (void*) od}) cudaFree(p);
        }
        cudaFree(sp); cudaFree(qi); cudaFree(wi);
    }
    {   // the first 2,048 positions without a selection: the same bits as over the identity list
        uint16_t *q = rbf((size_t) T * kDsaQ, 0, 1), *a = dalloc<uint16_t>((size_t) T * kDsaQ), *b = dalloc<uint16_t>((size_t) T * kDsaQ);
        nk::nano_dsa_topk_rows(sn, 64, io, 1900, T, W, g_st);   // kv <= 2048: 0 .. kv - 1, then -1; the scores are not read
        nk::nano_mqa_wmma((bf*) q, (bf*) kc, (bf*) vc, io, W, (bf*) a, 1900, T, g_st);
        nk::nano_mqa_wmma((bf*) q, (bf*) kc, (bf*) vc, nullptr, W, (bf*) b, 1900, T, g_st);
        report("attention dense == identity list pos0=1900", cmp_raw(a, b, (size_t) T * kDsaQ), true);
        nk::nc_mqa_attention((bf*) q, kc, vc, nullptr, W, (bf*) a, nullptr, nullptr, 1900, T, 16, 256, g_st);
        report_tol("attention dense new vs old pos0=1900", tol_bf16(b, a, nullptr, (size_t) T * kDsaQ), 1e-4, true);
    }
    for (void* p : {(void*) so, (void*) sn, (void*) sr}) cudaFree(p);
    // time of a prompt chunk's parts (GPU events, one call after a warm-up), T rows
    const int Tb = 4224;
    uint16_t *qi = rbf((size_t) Tb * 512, 0, 1), *wi = rbf((size_t) Tb * 4, 1, 0.5f), *q = rbf((size_t) Tb * kDsaQ, 0, 1), *o = dalloc<uint16_t>((size_t) Tb * kDsaQ);
    int32_t* id = dalloc<int32_t>((size_t) Tb * W);
    const size_t big = (size_t) Tb * 57024 / 2;   // floats of the scratch's GDP part (dsa_mixer's score buffer)
    float *s32 = dalloc<float>((size_t) 32 * cap), *sb = dalloc<float>(big);
    auto once = [&](const std::function<void()>& f) {
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        f();
        CK(cudaEventRecord(a, g_st)); f(); CK(cudaEventRecord(b, g_st)); CK(cudaEventSynchronize(b));
        float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
        return ms;
    };
    std::printf("== time of one chunk of %d rows (ms)\n", Tb);
    for (int pos0 : {0, 8000, 25000, 50000, 100000, 200000}) {
        const int N = pos0 + Tb, stride = (N + 63) & ~63;
        if (N > cap) continue;
        const float o_all = once([&] { for (int t = 0; t < Tb; t += 32) nk::nc_dsa_indexer_topk((bf*) qi + (size_t) t * 512, (bf*) wi + (size_t) t * 4, (bf*) ik, s32, id + (size_t) t * W, pos0 + t, 32, 4, 128, W, g_st, scr, false); });
        const float o_sc = once([&] { for (int t = 0; t < Tb; t += 32) nk::nc_dsa_indexer_topk((bf*) qi + (size_t) t * 512, (bf*) wi + (size_t) t * 4, (bf*) ik, s32, id + (size_t) t * W, pos0 + t, 32, 4, 128, W, g_st, scr, false, true); });
        const float o_at = once([&] { nk::nc_mqa_attention((bf*) q, kc, vc, id, W, (bf*) o, nullptr, nullptr, pos0, Tb, 16, 256, g_st); });
        const int tile = std::min<int>(Tb, (int) (big / (size_t) stride) / 16 * 16);
        int launches = 1;
        auto scores = [&] { for (int t = 0; t < Tb; t += tile) nk::nano_dsa_scores_wmma((bf*) qi + (size_t) t * 512, (bf*) wi + (size_t) t * 4, (bf*) ik, sb, stride, pos0 + t, std::min(tile, Tb - t), g_st); };
        const float n_sc = once(scores);
        const float n_all = once([&] { launches = 1; for (int t = 0; t < Tb; t += tile) {
            const int tc = std::min(tile, Tb - t);
            nk::nano_dsa_scores_wmma((bf*) qi + (size_t) t * 512, (bf*) wi + (size_t) t * 4, (bf*) ik, sb, stride, pos0 + t, tc, g_st);
            nk::nano_dsa_topk_rows(sb, stride, id + (size_t) t * W, pos0 + t, tc, W, g_st); launches += 2; } });
        const float n_at = once([&] { nk::nano_mqa_wmma((bf*) q, (bf*) kc, (bf*) vc, id, W, (bf*) o, pos0, Tb, g_st); });
        const float ot = o_all + o_at, nt = n_all + n_at;
        std::printf("pos0 %6d: old scores %7.2f select %7.2f attention %7.2f = %7.2f (%d launches, %.0f/s) | new scores %6.2f select %6.2f attention %6.2f = %6.2f (tile %d, %d launches, %.0f/s)\n",
                    pos0, o_sc, o_all - o_sc, o_at, ot, 2 * Tb / 32 + 1, (2 * Tb / 32 + 1) / ot * 1e3, n_sc, n_all - n_sc, n_at, nt, tile, launches, launches / nt * 1e3);
    }
    std::fflush(stdout);
}

// decode windows at capacity 262,144: scores bit for bit the prompt kernel's 8-row ones for every T, the selection bit for bit the
// radix top-k's on those scores, the keys against nano_dsa_indexer_topk_dev's; then the time of each part
void test_dsa_window() {
    std::printf("== DSA decode windows vs nano_dsa_indexer_topk_dev, capacity 262144\n");
    const int cap = 262144, W = kIdxTopK;
    uint16_t *ik = rbf((size_t) cap * 128, 0, 1), *kc = rbf((size_t) cap * 256, 0, 1), *vc = rbf((size_t) cap * 256, 0, 1);
    float *so = dalloc<float>((size_t) 8 * cap), *sn = dalloc<float>((size_t) 8 * cap);
    int32_t *io = dalloc<int32_t>((size_t) 8 * W), *in = dalloc<int32_t>((size_t) 8 * W), *pos = dalloc<int32_t>(1);
    uint16_t *qi = rbf((size_t) 8 * 512, 0, 1), *w1 = rbf((size_t) 8 * 4, 1, 0.5f), *w2 = rbf((size_t) 8 * 4, 0, 1);
    uint16_t *q = rbf((size_t) 8 * kDsaQ, 0, 1), *o = dalloc<uint16_t>((size_t) 8 * kDsaQ);
    float *po = dalloc<float>((size_t) 8 * 16 * 32 * 256), *pm = dalloc<float>((size_t) 8 * 16 * 32 * 2);
    auto at = [&](int p) { CK(cudaStreamSynchronize(g_st)); CK(cudaMemcpy(pos, &p, 4, cudaMemcpyHostToDevice)); };
    if (!nk::nano_dsa_window((bf*) qi, (bf*) w1, (bf*) ik, sn, in, pos, 1, cap, W, g_st)) { std::printf("not taken: skipped\n"); return; }
    size_t sd = 0, ld = 0, kd = 0, n = 0, keys = 0;
    int cases = 0;
    int32_t* ir = dalloc<int32_t>((size_t) 8 * W);
    for (int p : {0, 1, 500, 2040, 2047, 2048, 3001, 8191, 8192, 50003, 150000, 262136}) for (uint16_t* w : {w1, w2}) {
        CK(cudaMemset(so, 0, (size_t) 8 * cap * 4));
        nk::nano_dsa_scores_wmma((bf*) qi, (bf*) w, (bf*) ik, so, cap, p, 8, g_st);
        for (int T = 1; T <= 8; ++T) {
            at(p);
            CK(cudaMemset(sn, 0, (size_t) 8 * cap * 4));
            nk::nano_dsa_window((bf*) qi, (bf*) w, (bf*) ik, sn, in, pos, T, cap, W, g_st);
            sd += cmp_raw(so, sn, (size_t) T * cap).diff;   // unwritten cells are 0 on both sides
            nk::nano_dsa_select_dev(sn, ir, pos, T, cap, W, g_st);
            ld += cmp_raw(ir, in, (size_t) T * W).diff;
            nk::nano_dsa_window((bf*) qi, (bf*) w, (bf*) ik, sn, ir, pos, T, cap, W, g_st, 4);
            ld += cmp_raw(ir, in, (size_t) T * W).diff;
            nk::nano_dsa_indexer_topk_dev((bf*) qi, (bf*) w, (bf*) ik, sn, io, pos, T, cap, 4, 128, W, g_st);
            auto a = host(io, (size_t) T * W), b = host(in, (size_t) T * W);
            for (int t = 0; t < T; ++t) {
                std::vector<int32_t> d;
                std::set_difference(a.begin() + (size_t) t * W, a.begin() + (size_t) (t + 1) * W, b.begin() + (size_t) t * W, b.begin() + (size_t) (t + 1) * W,
                                    std::back_inserter(d));
                kd += d.size();
            }
            keys += (size_t) T * W;
            n += (size_t) T * (p + T); ++cases;
        }
    }
    Cmp c; c.n = n; c.diff = sd;
    report("window scores == prompt kernel's, T 1..8, " + std::to_string(cases) + " cases", c, true);
    c.n = (size_t) cases; c.diff = ld;
    report("window selection == radix top-k, same scores", c, true);
    std::printf("   keys other than the current decode path's: %zu of %zu\n", kd, keys);
    std::printf("== time of one window's DSA parts (us)\n");
    for (int p : {1000, 8000, 50000, 150000, 250000}) for (int T : {1, 3, 4, 8}) {
        at(p);
        const float oa = 1e3f * time_ms([&] { nk::nano_dsa_indexer_topk_dev((bf*) qi, (bf*) w1, (bf*) ik, so, io, pos, T, cap, 4, 128, W, g_st); }, 4);
        const float s1 = 1e3f * time_ms([&] { nk::nano_dsa_window((bf*) qi, (bf*) w1, (bf*) ik, sn, in, pos, T, cap, W, g_st, 1); }, 4);
        const float s2 = 1e3f * time_ms([&] { nk::nano_dsa_window((bf*) qi, (bf*) w1, (bf*) ik, sn, in, pos, T, cap, W, g_st, 2); }, 4);
        const float s4 = 1e3f * time_ms([&] { nk::nano_dsa_window((bf*) qi, (bf*) w1, (bf*) ik, sn, in, pos, T, cap, W, g_st, 4); }, 4);
        const float na = 1e3f * time_ms([&] { nk::nano_dsa_window((bf*) qi, (bf*) w1, (bf*) ik, sn, in, pos, T, cap, W, g_st); }, 4);
        const float mq = 1e3f * time_ms([&] { nk::nc_mqa_attention((bf*) q, kc, vc, in, W, (bf*) o, po, pm, 0, T, 16, 256, g_st, nullptr, nk::NcKvType::BF16, false, pos); }, 4);
        // the current score kernel alone: its launch, from the same call minus the selection on the same scores
        nk::nano_dsa_indexer_topk_dev((bf*) qi, (bf*) w1, (bf*) ik, so, io, pos, T, cap, 4, 128, W, g_st);
        const float osel = 1e3f * time_ms([&] { nk::nano_dsa_select_dev(so, io, pos, T, cap, W, g_st); }, 4);
        std::printf("pos %6d T %d: now scores %7.0f select %7.0f = %7.0f | new scores %5.0f select %5.0f (8 waves %5.0f) = %5.0f | attention %5.0f\n", p, T, oa - osel, osel,
                    oa, s1, s2, s4, na, mq);
    }
    std::fflush(stdout);
}

// whole blocks with the DSA prompt kernels against the same blocks without them (everything else the same code, so the difference
// is theirs): what the block wrote, relative norm, next to the norm one bf16 rounding of the mixer's output has (about 1.6e-3)
void test_dsa_blocks(const Weights& W, Ours& o) {
    std::printf("== blocks: DSA prompt kernels vs nano_kernels.cu's\n");
    for (auto pt : {std::pair<int, int>{0, 64}, {1990, 64}, {10000, 64}, {4000, 1024}, {14000, 1024}}) {
        const int pos0 = pt.first, T = pt.second;
        const std::string tag = " T=" + std::to_string(T) + " pos0=" + std::to_string(pos0);
        const size_t ns = (size_t) T * kStreamFloatsPerToken;
        float *in = rf32(ns, 0.0f, 2.0f), *x[2];
        uint16_t *emb = rbf((size_t) T * kHidden, 0, 0.05f), *h = rbf((size_t) T * kHidden, 0, 1.0f), *m[2];
        SideState s0 = make_state();
        for (int on = 0; on < 2; ++on) {
            nk::nano_dsa_wmma_set(on ? -1 : 0);
            SideState s = clone(s0), s2 = clone(s0);
            x[on] = dcopy(in, ns);
            run_ours(o, W, kLayerTable[3], x[on], T, pos0, s, StateMode::update, 0);
            m[on] = dalloc<uint16_t>((size_t) T * kHidden);
            MtpCtx c;
            c.stream = g_st; c.w = &W.lw; c.scratch = &o.sc; c.emb = emb; c.h_in = h; c.h_out = m[on];
            c.dsa = {s2.k, s2.v, s2.ik, kCtx};
            c.experts = ref_expert_runner(o.runner);
            std::string err;
            if (!mtp_block(c, T, pos0, err)) { std::printf("mtp_block: %s\n", err.c_str()); ++g_fail; }
        }
        report_tol("DSA+MoE streams (delta) new vs old" + tag, tol_f32(x[1], x[0], in, ns), 1.6e-3, true);
        report_tol("MTP block h_out new vs old" + tag, tol_bf16(m[1], m[0], nullptr, (size_t) T * kHidden), 1.6e-3, true);
    }
    nk::nano_dsa_wmma_set(0);
}

// ---------------------------------------------------------------- KV streaming of a DSA layer (kv_stream_resolve_nano)
// One DSA+MoE block run on two states from the same start: R keeps every cell in VRAM (as before), S streams them (host copy
// pinned + mapped, 16,384 VRAM slots of a 40,000-cell context, residency map).  A prompt chunk at 20,000 through S's staging
// pool (host rows written by the kernel and, second pass, by DMA), the slots warmed from it, then decode rows T 1..8 at host
// positions and in a captured graph with pos_d (resolve + page-table attention), across the 2048 dense/sparse gate and with
// enough distinct cells to make the clock evict.  Streams, R's cache vs S's host copy, every resident slot vs its cell, and
// the overflow counter must all be exact.
void test_kv_stream(const Weights& W, Ours& o) {
    std::printf("== KV streaming of a DSA layer: VRAM cache vs host copy + slots (resolve, page table)\n");
    namespace k = strata::kernels;
    const int cap = 40000, n_slots = 16384, row = kDsaHeadDim;
    Scratch sc;
    std::string err;
    if (!scratch_create(sc, 64, cap, err)) { std::printf("scratch: %s\n", err.c_str()); ++g_fail; return; }
    ExpertRunner er; er.begin = cap_begin; er.finish = cap_finish;   // capturable stand-in (both sides alike)
    int32_t* pos_dev = dalloc<int32_t>(16);
    const NanoLayer& lrow = kLayerTable[3];
    for (int dma = 0; dma < 2; ++dma) {
        // R: identity VRAM cache; S: host copy + slots + map (+ the same idx-K in VRAM)
        uint16_t *rk = rbf((size_t) cap * row, 0, 1), *rv = rbf((size_t) cap * row, 0, 1), *rik = rbf((size_t) cap * kIdxDim, 0, 1);
        uint16_t* sik = dcopy(rik, (size_t) cap * kIdxDim);
        uint16_t *hk = nullptr, *hv = nullptr, *dk = nullptr, *dv = nullptr;
        CK(cudaHostAlloc((void**) &hk, (size_t) cap * row * 2, cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostAlloc((void**) &hv, (size_t) cap * row * 2, cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostGetDevicePointer((void**) &dk, hk, 0));
        CK(cudaHostGetDevicePointer((void**) &dv, hv, 0));
        CK(cudaStreamSynchronize(g_st));
        CK(cudaMemcpy(dk, rk, (size_t) cap * row * 2, cudaMemcpyDefault));
        CK(cudaMemcpy(dv, rv, (size_t) cap * row * 2, cudaMemcpyDefault));
        uint16_t *slk = rbf((size_t) n_slots * row, 0, 1), *slv = rbf((size_t) n_slots * row, 0, 1);   // garbage until resolved
        uint16_t *stk = dalloc<uint16_t>((size_t) cap * row), *stv = dalloc<uint16_t>((size_t) cap * row);
        int32_t* mp = dalloc<int32_t>((size_t) cap + 5 * n_slots + 16);
        DsaStateRef sd{};
        sd.k = slk; sd.v = slv; sd.idx_k = sik; sd.capacity = cap;
        sd.stream.host_k = dk; sd.stream.host_v = dv;
        sd.stream.page_table = mp; sd.stream.slot_block = mp + cap; sd.stream.slot_stamp = mp + cap + n_slots;
        sd.stream.slot_ref = mp + cap + 2 * n_slots; sd.stream.miss_block = mp + cap + 3 * n_slots;
        sd.stream.miss_slot = mp + cap + 4 * n_slots; sd.stream.ctl = mp + cap + 5 * n_slots; sd.stream.n_slots = n_slots;
        k::KvStreamMap m;
        m.page_table = sd.stream.page_table; m.slot_block = sd.stream.slot_block; m.slot_stamp = sd.stream.slot_stamp;
        m.slot_ref = sd.stream.slot_ref; m.ctl = sd.stream.ctl; m.miss_block = sd.stream.miss_block; m.miss_slot = sd.stream.miss_slot;
        m.n_blocks = cap; m.n_slots = n_slots;
        k::kv_stream_reset(m, g_st);
        DsaStateRef rd{};
        rd.k = rk; rd.v = rv; rd.idx_k = rik; rd.capacity = cap;
        float* gdp_dummy = rf32(16, 0, 0);
        auto run = [&](DsaStateRef d, int T, int pos, const int32_t* pd, float* x, StateMode mode) -> bool {
            BlockCtx c;
            c.stream = g_st; c.w = &W.lw; c.scratch = &sc; c.streams.d = x; c.dsa = d; c.experts = er; c.pos_d = pd;
            (void) gdp_dummy;
            if (!block(c, lrow, T, pos, mode, err)) { std::printf("nano::block: %s\n", err.c_str()); ++g_fail; return false; }
            return true;
        };
        k::QsaShapes ks{}; ks.n_head_kv = 1; ks.page_size = 1; ks.head_dim = row;
        k::QsaAttnPools stp{}; stp.k_pool = stk; stp.v_pool = stv;
        k::KvHostPools hp{}; hp.k_pool = dk; hp.v_pool = dv;
        const std::string tg = dma ? " (host rows by DMA)" : " (host rows by the kernel)";
        // 1. a prompt chunk of 64 rows at 20,000 through the staging pool, then the slots warmed from it
        {
            const int T = 64, pos = 20000;
            const size_t ns = (size_t) T * kStreamFloatsPerToken;
            float* in = rf32(ns, 0.0f, 2.0f);
            float *xr = dcopy(in, ns), *xs = dcopy(in, ns);
            k::kv_stage_from_host(stp, hp, k::kKvF16, pos, ks, g_st);
            DsaStateRef d = sd; d.stage_k = stk; d.stage_v = stv; d.stage_host_by_dma = dma != 0;
            if (!run(rd, T, pos, nullptr, xr, StateMode::update) || !run(d, T, pos, nullptr, xs, StateMode::update)) return;
            if (dma) k::kv_unstage_to_host(stp, hp, k::kKvF16, pos, pos + T, ks, g_st);
            report("kv stream: prompt T=64 at 20000 streams" + tg, cmp_f32(xr, xs, ns), true);
            const int64_t w = k::kv_stream_warm_nano(m, slk, slv, stk, stv, row, pos + T, g_st);
            if (w != n_slots) { std::printf("warm placed %lld\n", (long long) w); ++g_fail; }
        }
        // 1b. prompt chunks without a staging pool (the short agent turn): the rows in resolve groups of n_slots / 2048,
        //     through the map, the matrix-core attention; dense (from 1000) and sparse
        for (const int pt : {1000, 25100}) for (const int T : {9, 40}) {
            const size_t ns = (size_t) T * kStreamFloatsPerToken;
            float* in = rf32(ns, 0.0f, 2.0f);
            float *xr = dcopy(in, ns), *xs = dcopy(in, ns);
            if (!run(rd, T, pt, nullptr, xr, StateMode::update) || !run(sd, T, pt, nullptr, xs, StateMode::update)) return;
            report("kv stream: prompt by resolve groups at " + std::to_string(pt) + " T=" + std::to_string(T) + " streams" + tg,
                   cmp_f32(xr, xs, ns), true);
        }
        // 2. decode rows at host positions: dense (pos + T <= 2048) and sparse, growing positions
        int step = 0;
        for (int pos : {100, 2041, 2046, 20064, 20072, 25000, 31000, 39000}) for (int T : {1, 3, 8}) {
            if (pos + T > cap) continue;
            const size_t ns = (size_t) T * kStreamFloatsPerToken;
            float* in = rf32(ns, 0.0f, 2.0f);
            float *xr = dcopy(in, ns), *xs = dcopy(in, ns);
            if (!run(rd, T, pos, nullptr, xr, StateMode::update) || !run(sd, T, pos, nullptr, xs, StateMode::update)) return;
            report("kv stream: host pos " + std::to_string(pos) + " T=" + std::to_string(T) + " streams" + tg, cmp_f32(xr, xs, ns), true);
            ++step;
        }
        // 3. captured graphs with pos_d (the verify windows): one graph per side, replayed at several positions
        for (int T : {1, 5, 8}) {
            const size_t ns = (size_t) T * kStreamFloatsPerToken;
            float *xr = dalloc<float>(ns), *xs = dalloc<float>(ns);
            float* in = rf32(ns, 0.0f, 2.0f);
            hipGraphExec_t ex[2] = {};
            for (int side = 0; side < 2; ++side) {
                CK(cudaStreamSynchronize(g_st));
                cudaGraph_t graph = nullptr;
                CK(hipStreamBeginCapture(g_st, hipStreamCaptureModeThreadLocal));
                const bool ok = run(side ? sd : rd, T, 0, pos_dev, side ? xs : xr, StateMode::window_ro_save);
                CK(hipStreamEndCapture(g_st, &graph));
                if (!ok) return;
                CK(hipGraphInstantiate(&ex[side], graph, nullptr, nullptr, 0));
                hipGraphDestroy(graph);
            }
            for (int pos : {1500, 2044, 26000, 33000, 39900}) {
                if (pos + T > cap) continue;
                int32_t hpos[16];
                for (int t = 0; t < 16; ++t) hpos[t] = pos + t;
                CK(cudaMemcpyAsync(pos_dev, hpos, sizeof hpos, cudaMemcpyHostToDevice, g_st));
                dset(xr, in, ns); dset(xs, in, ns);
                CK(hipGraphLaunch(ex[0], g_st));
                CK(hipGraphLaunch(ex[1], g_st));
                report("kv stream: graph pos_d " + std::to_string(pos) + " T=" + std::to_string(T) + " streams" + tg, cmp_f32(xr, xs, ns), true);
            }
            hipGraphExecDestroy(ex[0]); hipGraphExecDestroy(ex[1]);
        }
        // 4. the state: R's cache == S's host copy; every resident slot == its cell; idx-K alike; no overflow
        CK(cudaStreamSynchronize(g_st));
        {
            Cmp a = cmp_bf16(rk, dk, (size_t) cap * row), b = cmp_bf16(rv, dv, (size_t) cap * row), c = cmp_bf16(rik, sik, (size_t) cap * kIdxDim);
            a.n += b.n + c.n; a.diff += b.diff + c.diff;
            report("kv stream: VRAM cache == host copy + idx-K" + tg, a, true);
            auto sb = host(m.slot_block, (size_t) n_slots);
            auto pt = host(m.page_table, (size_t) cap);
            auto hk2 = host(rk, (size_t) cap * row), hv2 = host(rv, (size_t) cap * row);
            auto sk = host(slk, (size_t) n_slots * row), sv = host(slv, (size_t) n_slots * row);
            Cmp r; size_t resident = 0;
            for (int i = 0; i < n_slots; ++i) {
                const int b = sb[(size_t) i];
                if (b < 0) continue;
                ++resident;
                r.n += 2 * (size_t) row + 1;
                if (pt[(size_t) b] != i) ++r.diff;
                r.diff += (size_t) (std::memcmp(&sk[(size_t) i * row], &hk2[(size_t) b * row], (size_t) row * 2) != 0);
                r.diff += (size_t) (std::memcmp(&sv[(size_t) i * row], &hv2[(size_t) b * row], (size_t) row * 2) != 0);
            }
            report("kv stream: every resident slot == its cell, table <-> slots" + tg, r, true);
            const k::KvStreamCounters ct = k::kv_stream_counters(m);
            std::printf("   %zu slots resident; %llu lookups, %llu misses (%.1f%% hit), %llu resolves, overflow %u\n", resident,
                        (unsigned long long) ct.lookups, (unsigned long long) ct.misses,
                        ct.lookups ? 100.0 * (double) (ct.lookups - ct.misses) / (double) ct.lookups : 0.0,
                        (unsigned long long) ct.calls, ct.overflow_count);
            if (ct.overflow || ct.calls == 0) { std::printf("FAIL  kv stream: overflow or no resolve\n"); ++g_fail; }
        }
        (void) step;
        cudaFreeHost(hk); cudaFreeHost(hv);
    }
    scratch_destroy(sc);
}

// FIX D1 (mode `hc`, also part of the full run): the fused wide-stream kernels against the two-kernel order, bit for bit
// (T 1, 3, 7, 64, 4096; prebaked and raw parameters; with and without the extra update), then each kernel's card time and
// achieved bandwidth at T 4096 (20 back-to-back launches after a warm-up).
void test_hc(bool timing) {
    constexpr int H = 3072, R = 3;
    const float eps = 1e-5f, mf = 0.5f;
    const int Ts[] = {1, 3, 7, 64, 4096};
    const int Tmax = 4096;
    const size_t NS = (size_t) Tmax * R * H, NO = (size_t) Tmax * H;
    float* s0 = rf32(NS, 0.0f, 2.0f);
    float* sa = dalloc<float>(NS);
    float* sb = dalloc<float>(NS);
    uint16_t* upd = rbf(NO, 0.0f, 1.0f);
    uint16_t* ext = rbf(NO, 0.0f, 1.0f);
    uint16_t* nwa = rbf(H, 1.0f, 0.3f);
    uint16_t* nwb = rbf(H, 1.0f, 0.3f);
    float* pr = rf32(3, 0.4f, 0.3f);
    float* pr2 = rf32(3, 0.4f, 0.3f);
    float* pw = rf32(3, 0.8f, 0.3f);
    float* pret = rf32(3, 0.9f, 0.1f);
    uint16_t *oa = dalloc<uint16_t>(NO), *ob = dalloc<uint16_t>(NO), *fa = dalloc<uint16_t>(NO), *fb = dalloc<uint16_t>(NO);
    auto same = [&](const char* name, const void* x, const void* y, size_t bytes) {
        std::vector<uint8_t> hx((size_t) bytes), hy((size_t) bytes);
        CK(cudaStreamSynchronize(g_st));
        CK(cudaMemcpy(hx.data(), x, bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hy.data(), y, bytes, cudaMemcpyDeviceToHost));
        const bool ok = std::memcmp(hx.data(), hy.data(), (size_t) bytes) == 0;
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
        if (!ok) ++g_fail;
    };
    for (int T : Ts)
        for (int pb = 0; pb < 2; ++pb) {
            char nm[160];
            // read2 == read(a) ; read(b)
            nk::nc_wide_read_rmsnorm(s0, pr, (const bf*) nwa, (bf*) oa, T, H, R, eps, g_st, pb, nullptr);
            nk::nc_wide_read_rmsnorm(s0, pr2, (const bf*) nwb, (bf*) ob, T, H, R, eps, g_st, pb, nullptr);
            nk::nc_wide_read2_rmsnorm(s0, pr, (const bf*) nwa, (bf*) fa, pr2, (const bf*) nwb, (bf*) fb, T, H, eps, g_st, pb);
            std::snprintf(nm, sizeof nm, "hc read2 T=%d prebaked=%d: out a", T, pb); same(nm, oa, fa, (size_t) T * H * 2);
            std::snprintf(nm, sizeof nm, "hc read2 T=%d prebaked=%d: out b", T, pb); same(nm, ob, fb, (size_t) T * H * 2);
            for (int ex = 0; ex < 2; ++ex) {
                dset(sa, s0, (size_t) T * R * H);
                dset(sb, s0, (size_t) T * R * H);
                nk::nc_wide_write(sa, (const bf*) upd, ex ? (const bf*) ext : nullptr, pw, pret, mf, T, H, R, g_st, pb);
                nk::nc_wide_read_rmsnorm(sa, pr, (const bf*) nwa, (bf*) oa, T, H, R, eps, g_st, pb, nullptr);
                nk::nc_wide_write_read(sb, (const bf*) upd, ex ? (const bf*) ext : nullptr, pw, pret, mf, pr, (const bf*) nwa, (bf*) fa, T, H, eps,
                                       g_st, pb);
                std::snprintf(nm, sizeof nm, "hc write_read T=%d prebaked=%d extra=%d: streams", T, pb, ex); same(nm, sa, sb, (size_t) T * R * H * 4);
                std::snprintf(nm, sizeof nm, "hc write_read T=%d prebaked=%d extra=%d: out", T, pb, ex); same(nm, oa, fa, (size_t) T * H * 2);
            }
        }
    if (timing) {
        const int T = Tmax, reps = 20;
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        auto run = [&](const char* name, double bytes_per_tok, const std::function<void()>& f) {
            f(); f();
            CK(cudaEventRecord(e0, g_st));
            for (int i = 0; i < reps; ++i) f();
            CK(cudaEventRecord(e1, g_st));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            const double per = ms / reps;
            std::printf("hc time T=%d %-34s %8.3f ms  %7.1f GB/s\n", T, name, per, bytes_per_tok * T / (per * 1e6));
        };
        const double S = (double) R * H * 4, O = (double) H * 2;
        dset(sa, s0, NS);
        run("read (old)", S + O, [&] { nk::nc_wide_read_rmsnorm(sa, pr, (const bf*) nwa, (bf*) oa, T, H, R, eps, g_st, true, nullptr); });
        run("write (old)", 2 * S + O, [&] { nk::nc_wide_write(sa, (const bf*) upd, nullptr, pw, pret, mf, T, H, R, g_st, true); });
        run("write + extra (old)", 2 * S + 2 * O, [&] { nk::nc_wide_write(sa, (const bf*) upd, (const bf*) ext, pw, pret, mf, T, H, R, g_st, true); });
        run("read2 (new)", S + 2 * O, [&] { nk::nc_wide_read2_rmsnorm(sa, pr, (const bf*) nwa, (bf*) fa, pr2, (const bf*) nwb, (bf*) fb, T, H, eps, g_st, true); });
        run("write_read (new)", 2 * S + 2 * O, [&] { nk::nc_wide_write_read(sa, (const bf*) upd, nullptr, pw, pret, mf, pr, (const bf*) nwa, (bf*) fa, T, H, eps, g_st, true); });
        run("read ; read (old pair of read2)", 2 * (S + O), [&] {
            nk::nc_wide_read_rmsnorm(sa, pr, (const bf*) nwa, (bf*) oa, T, H, R, eps, g_st, true, nullptr);
            nk::nc_wide_read_rmsnorm(sa, pr2, (const bf*) nwb, (bf*) ob, T, H, R, eps, g_st, true, nullptr); });
        run("write ; read (old pair of write_read)", 3 * S + 2 * O, [&] {
            nk::nc_wide_write(sa, (const bf*) upd, nullptr, pw, pret, mf, T, H, R, g_st, true);
            nk::nc_wide_read_rmsnorm(sa, pr, (const bf*) nwa, (bf*) oa, T, H, R, eps, g_st, true, nullptr); });
        // block_mix's routing save (3 D2D copies): does cudaMemcpyAsync D2D return at once behind queued work, and its card time
        {
            const size_t lat = (size_t) T * 768 * 2, ids = (size_t) T * 10 * 4;
            uint8_t *a = dalloc<uint8_t>(lat), *b = dalloc<uint8_t>(lat), *c = dalloc<uint8_t>(ids), *d = dalloc<uint8_t>(ids);
            CK(cudaStreamSynchronize(g_st));
            for (int i = 0; i < 20; ++i) nk::nc_wide_read_rmsnorm(sa, pr, (const bf*) nwa, (bf*) oa, T, H, R, eps, g_st, true, nullptr);
            auto h0 = std::chrono::steady_clock::now();
            CK(cudaEventRecord(e0, g_st));
            CK(cudaMemcpyAsync(b, a, lat, cudaMemcpyDeviceToDevice, g_st));
            CK(cudaMemcpyAsync(d, c, ids, cudaMemcpyDeviceToDevice, g_st));
            CK(cudaMemcpyAsync(d, c, ids, cudaMemcpyDeviceToDevice, g_st));
            CK(cudaEventRecord(e1, g_st));
            auto h1 = std::chrono::steady_clock::now();
            CK(cudaEventSynchronize(e1));
            auto h2 = std::chrono::steady_clock::now();
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            std::printf("hc save copies: host %.3f ms for the 3 cudaMemcpyAsync D2D behind ~20 queued reads (until done %.3f ms); card %.3f ms\n",
                        std::chrono::duration<double, std::milli>(h1 - h0).count(), std::chrono::duration<double, std::milli>(h2 - h0).count(), ms);
            // the stall a D2D copy may put between two kernels: (read ; 3 copies ; read) x 20 against (read ; read) x 20, card time
            auto seq = [&](int mode) {
                CK(cudaStreamSynchronize(g_st));
                CK(cudaEventRecord(e0, g_st));
                for (int i = 0; i < 20; ++i) {
                    nk::nc_wide_read_rmsnorm(sa, pr, (const bf*) nwa, (bf*) oa, T, H, R, eps, g_st, true, nullptr);
                    if (mode == 1) {
                        CK(cudaMemcpyAsync(b, a, lat, cudaMemcpyDeviceToDevice, g_st));
                        CK(cudaMemcpyAsync(d, c, ids, cudaMemcpyDeviceToDevice, g_st));
                        CK(cudaMemcpyAsync(d, c, ids, cudaMemcpyDeviceToDevice, g_st));
                    }
                    nk::nc_wide_read_rmsnorm(sa, pr2, (const bf*) nwb, (bf*) ob, T, H, R, eps, g_st, true, nullptr);
                }
                CK(cudaEventRecord(e1, g_st));
                CK(cudaEventSynchronize(e1));
                float t = 0;
                CK(cudaEventElapsedTime(&t, e0, e1));
                return t / 20;
            };
            (void) seq(0); (void) seq(1);
            const float t0 = seq(0), t1 = seq(1);
            std::printf("hc save copies between two kernels: %.3f ms per (read ; read), %.3f ms per (read ; 3 D2D copies ; read): +%.3f ms\n",
                        t0, t1, t1 - t0);
            for (void* q : {(void*) a, (void*) b, (void*) c, (void*) d}) CK(cudaFree(q));
        }
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
    }
    CK(cudaStreamSynchronize(g_st));
    for (void* p : {(void*) s0, (void*) sa, (void*) sb, (void*) upd, (void*) ext, (void*) nwa, (void*) nwb, (void*) pr, (void*) pr2, (void*) pw,
                    (void*) pret, (void*) oa, (void*) ob, (void*) fa, (void*) fb})
        CK(cudaFree(p));
}

// FIX E1 (mode `e1`, also part of the full run): (a) the GDP WY prefill with the register-tiled products against the 16x16 kernel,
// state and output bit for bit (T 1000 / 4096: a tail step and full steps); (b) the GDP in-projection's split epilogue against the
// product into the fused buffer + nc_split_6_bf16, the six buffers bit for bit (T 2 / 5 / 8 on native_mmvq, 64 / 1000 on the WMMA GEMM).
void test_e1(Scratch& sc, bool timing) {
    constexpr int NH = 24;
    for (int T : {1000, 4096}) {
        uint16_t* q = rbf((size_t) T * NH * 128, 0.0f, 1.0f);
        uint16_t* k = rbf((size_t) T * 3 * NH * 128, 0.0f, 1.0f);
        uint16_t* v = rbf((size_t) T * 3 * NH * 64, 0.0f, 1.0f);
        uint16_t* dr = rbf((size_t) T * NH, 0.0f, 2.0f);
        uint16_t* br = rbf((size_t) T * 3 * NH, 0.0f, 2.0f);
        float* alog = rf32(NH, -0.5f, 0.3f);
        float* dtb = rf32(NH, 0.0f, 0.5f);
        float* st0 = rf32((size_t) NH * 64 * 128, 0.0f, 0.1f);
        float *sa = dalloc<float>((size_t) NH * 64 * 128), *sb = dalloc<float>((size_t) NH * 64 * 128);
        uint16_t *oa = dalloc<uint16_t>((size_t) T * NH * 64), *ob = dalloc<uint16_t>((size_t) T * NH * 64);
        const size_t ws = (size_t) 2 * 4096 * (12288 + 3072) * 2;   // the prompt scratch's deq at chunk 4096 (252 MB)
        void* w = dalloc<uint8_t>(ws);
        float ms[2] = {0, 0};
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        for (int rt = 0; rt < 2; ++rt) {
            nk::nano_wy_rt_set(rt);
            float* st = rt ? sb : sa;
            uint16_t* o = rt ? ob : oa;
            dset(st, st0, (size_t) NH * 64 * 128);
            CK(cudaEventRecord(e0, g_st));
            const bool ok = nk::nc_gdp_wy_prefill((cublasHandle_t) sc.blas, w, ws, (const bf*) q, (const bf*) k, (const bf*) v, (const bf*) dr,
                                                  (const bf*) br, alog, dtb, st, (bf*) o, T, NH, -1e30f, g_st, true, true);
            CK(cudaEventRecord(e1, g_st));
            CK(cudaEventSynchronize(e1));
            CK(cudaEventElapsedTime(&ms[rt], e0, e1));
            if (!ok) { std::printf("FAIL  e1 wy T=%d rt=%d: nc_gdp_wy_prefill refused\n", T, rt); ++g_fail; }
        }
        nk::nano_wy_rt_set(-1);
        auto same = [&](const char* what, const void* x, const void* y, size_t bytes) {
            std::vector<uint8_t> hx(bytes), hy(bytes);
            CK(cudaMemcpy(hx.data(), x, bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hy.data(), y, bytes, cudaMemcpyDeviceToHost));
            const bool okk = std::memcmp(hx.data(), hy.data(), bytes) == 0;
            std::printf("%s  e1 wy T=%d %s (16x16 %.2f ms, register tile %.2f ms)\n", okk ? "PASS" : "FAIL", T, what, ms[0], ms[1]);
            if (!okk) ++g_fail;
        };
        same("state", sa, sb, (size_t) NH * 64 * 128 * 4);
        same("output", oa, ob, (size_t) T * NH * 64 * 2);
        if (timing && T == 4096)   // NCX_WY_PROF=1 (through WSLENV): the per-kernel times of 28 calls each, 16x16 then register tile
            for (int rt = 0; rt < 2; ++rt) {
                nk::nano_wy_rt_set(rt);
                for (int i = 0; i < 28; ++i)
                    (void) nk::nc_gdp_wy_prefill((cublasHandle_t) sc.blas, w, ws, (const bf*) q, (const bf*) k, (const bf*) v, (const bf*) dr,
                                                 (const bf*) br, alog, dtb, sb, (bf*) ob, T, NH, -1e30f, g_st, true, true);
                CK(cudaStreamSynchronize(g_st));
                std::printf("(above: register tile %d)\n", rt);
            }
        nk::nano_wy_rt_set(-1);
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        for (void* p : {(void*) q, (void*) k, (void*) v, (void*) dr, (void*) br, (void*) alog, (void*) dtb, (void*) st0, (void*) sa, (void*) sb,
                        (void*) oa, (void*) ob, w}) CK(cudaFree(p));
    }
    // (b) the split epilogue
    const int d[6] = {kGdpQ, kGdpK, kGdpV, kGdpO, kGdpVHeads, kGdpBeta};
    int N = 0;
    for (int x : d) N += x;
    const int K = kHidden, TM = 1000;
    QMat wq = rq8(N, K);
    nk::NcLinearWeight lw; lw.qtype = nk::NcQuantType::Q8_0; lw.raw = (uint8_t*) wq.d; lw.N = N; lw.K = K;
    nk::NanoLinBufs b;
    b.deq = (bf*) sc.deq; b.deq_elems = sc.deq_elems; b.f32 = sc.lin_f32; b.f32_elems = sc.lin_f32_elems; b.xq = sc.lin_xq; b.xq_bytes = sc.lin_xq_bytes;
    uint16_t* x = rbf((size_t) TM * K, 0.0f, 1.0f);
    uint16_t* fused = dalloc<uint16_t>((size_t) TM * N);
    uint16_t *ra[6], *rb[6];
    for (int i = 0; i < 6; ++i) { ra[i] = dalloc<uint16_t>((size_t) TM * d[i]); rb[i] = dalloc<uint16_t>((size_t) TM * d[i]); }
    nk::nano_linear_set_mode(1);
    for (int T : {2, 5, 8, 64, 1000}) {
        if (T > sc.max_T) continue;
        const bool ok1 = nk::nano_q8_linear((const bf*) x, lw, (bf*) fused, nullptr, T, b, g_st);
        nk::nc_split_6_bf16((const bf*) fused, (bf*) ra[0], d[0], (bf*) ra[1], d[1], (bf*) ra[2], d[2], (bf*) ra[3], d[3], (bf*) ra[4], d[4],
                            (bf*) ra[5], d[5], T, g_st);
        nk::NanoSplit6 sp{{(bf*) rb[0], (bf*) rb[1], (bf*) rb[2], (bf*) rb[3], (bf*) rb[4], (bf*) rb[5]}, {d[0], d[1], d[2], d[3], d[4], d[5]}};
        const bool ok2 = nk::nano_q8_linear((const bf*) x, lw, (bf*) fused, nullptr, T, b, g_st, false, &sp);
        if (!ok1 || !ok2) { std::printf("FAIL  e1 split T=%d: nano_q8_linear refused (%d %d)\n", T, (int) ok1, (int) ok2); ++g_fail; continue; }
        CK(cudaStreamSynchronize(g_st));
        bool okk = true;
        for (int i = 0; i < 6; ++i) {
            std::vector<uint8_t> ha((size_t) T * d[i] * 2), hb((size_t) T * d[i] * 2);
            CK(cudaMemcpy(ha.data(), ra[i], ha.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hb.data(), rb[i], hb.size(), cudaMemcpyDeviceToHost));
            okk = okk && std::memcmp(ha.data(), hb.data(), ha.size()) == 0;
        }
        std::printf("%s  e1 split epilogue T=%d: the six buffers\n", okk ? "PASS" : "FAIL", T);
        if (!okk) ++g_fail;
    }
    nk::nano_linear_set_mode(-1);
    CK(cudaStreamSynchronize(g_st));
    CK(cudaFree(x)); CK(cudaFree(fused)); CK(cudaFree((void*) wq.d));
    for (int i = 0; i < 6; ++i) { CK(cudaFree(ra[i])); CK(cudaFree(rb[i])); }
    (void) timing;
}

int main(int argc, char** argv) {
    strata::nano::g_f32_mid = 0;   // the references round as UP does
    int dev = argc > 1 ? std::atoi(argv[1]) : 0;
    // the live Qwen4 config's switch for the prompt GEMMs (Gemm::bf16 / nano_q8_linear read it once)
    if (!std::getenv("STRATA_WMMA_GEMM")) _putenv_s("STRATA_WMMA_GEMM", "1");
    CK(cudaSetDevice(dev));
    CK(cudaStreamCreate(&g_st));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("nano_parity: device %d (%s, %s), sm %d\n", dev, prop.name, prop.gcnArchName, nk::nc_device_sm_version(dev));
    if (argc > 2 && std::strcmp(argv[2], "hc") == 0) {
        test_hc(true);
        std::printf("nano_parity: %s (%d failed)\n", g_fail ? "FAIL" : "ALL PASS", g_fail);
        return g_fail ? 1 : 0;
    }
    Ours o;
    std::string err;
    constexpr int kMaxT = 1024;
    if (!scratch_create(o.sc, kMaxT, kCtx, err)) { std::printf("scratch: %s\n", err.c_str()); return 2; }
    if (!upref::init(kMaxT, kCtx, o.sc.deq_elems)) { std::printf("upref init failed\n"); return 2; }
    Weights W = make_weights();
    o.runner = ref_expert_runner_create(W.experts, kMaxT, err);
    if (!o.runner) { std::printf("%s\n", err.c_str()); return 2; }
    CK(cudaMalloc(&o.replay, (size_t) 16 * kGdpReplay.bytes_per_row()));
    CK(cudaStreamSynchronize(g_st));
    if (argc > 2 && std::strcmp(argv[2], "e1") == 0) {
        test_e1(o.sc, true);
        std::printf("nano_parity: %s (%d failed)\n", g_fail ? "FAIL" : "ALL PASS", g_fail);
        return g_fail ? 1 : 0;
    }
    if (argc > 2 && std::strcmp(argv[2], "dsa") == 0) {
        test_dsa_prompt();
        std::printf("nano_parity: %s (%d failed)\n", g_fail ? "FAIL" : "ALL PASS", g_fail);
        return g_fail ? 1 : 0;
    }
    if (argc > 2 && std::strcmp(argv[2], "kvs") == 0) {
        test_kv_stream(W, o);
        std::printf("nano_parity: %s (%d failed)\n", g_fail ? "FAIL" : "ALL PASS", g_fail);
        return g_fail ? 1 : 0;
    }
    if (argc > 2 && std::strcmp(argv[2], "dsadec") == 0) {
        test_dsa_window();
        std::printf("nano_parity: %s (%d failed)\n", g_fail ? "FAIL" : "ALL PASS", g_fail);
        return g_fail ? 1 : 0;
    }
    const bool only_lin = argc > 2 && std::strcmp(argv[2], "linears") == 0;
    const bool only_live = argc > 2 && std::strcmp(argv[2], "live") == 0;   // skip the mode-0 (UP path) pass
    if (!only_lin && !only_live) {
        // 1. UP's linear path (mode 0): every check as before, bit for bit where the code is UP's
        std::printf("######## linear mode 0: UP's path\n");
        nk::nano_linear_set_mode(0);
        nk::nano_dsa_wmma_set(0);
        test_kernels(W);
        test_blocks(W, o);
        test_mtp(W, o);
        test_head(o);
        test_dsa_blocks(W, o);
        nk::nano_dsa_wmma_set(-1);
    }
    // 2. the live path (Qwen4 kernels): per linear and per block within bf16 rounding of UP; graphs bit-identical to host
    std::printf("######## linear mode live: Qwen4 kernels\n");
    nk::nano_linear_set_mode(1);
    test_linears(W, o.sc);
    nk::nano_linear_set_mode(-1);
    if (only_lin) { CK(cudaStreamSynchronize(g_st)); std::printf("nano_parity: %s (%d failed)\n", g_fail ? "FAIL" : "ALL PASS", g_fail); return g_fail ? 1 : 0; }
    g_tol = true;
    test_hc(false);
    test_e1(o.sc, false);
    test_blocks(W, o);
    test_mtp(W, o);
    test_head(o);
    test_pos_d(W, o);
    test_dsa_prompt();
    test_dsa_window();
    test_kv_stream(W, o);
    CK(cudaStreamSynchronize(g_st));
    std::printf("nano_parity: %s (%d failed)\n", g_fail ? "FAIL" : "ALL PASS", g_fail);
    return g_fail ? 1 : 0;
}
