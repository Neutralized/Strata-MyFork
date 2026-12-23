// tests/nano/nano_experts_parity.cu - WP3a acceptance: the main engine's NemoChonk-Nano router and routed-expert kernels
// against UP's on identical random inputs, T = 1, 4, 16, 512 (the exact scalar expert path, forced); then the fast paths
// (WMMA / dp4a, gfx12) against the exact path with timings, T = 1 .. 4096 (fast_paths below).
// Arguments: --dev N (HIP device), --fast-only (only the fast-path section), --ts 1,8,512 (its T list).
//
// The reference kernels below are UP's, copied from the UNMODIFIED upstream
// src-nemochonk-base/engine/src/nemochonk/nc_kernels.cu (router k_moe_router_topk_par :3634-3709 without the PDL calls;
// k_mxfp4_w1_act_grouped / k_mxfp4_w2_accum_grouped :3910-4105, their non-sm_80 paths; helpers :61-73, 75-87, 110-119,
// 128-145, 3603-3632).  __nv_bfloat16 is spelled uint16_t (the bits UP's HIP path writes).  UP reads its own layout
// (value-ordered nibbles + a separate scale array); the harness converts the GGUF blocks the engine reads into it.
//
// Checked: router ids identical and weights within 1e-6 relative; the up rows (bf16 after ClampedReLU2) bit-identical
// (native_expert_grouped Fmt 39 path, same grouping as UP); the routed latent sum within 1 bf16 ulp of UP's
// (the GPU-resident ExpertRunner and the native_expert_grouped path).
#include "strata/nano/f32_mid.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/nano_experts.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/nano/expert_runner_gpu.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

namespace up {
// ---- UP helpers (non-sm_80 paths) ----
__device__ __forceinline__ uint16_t nc_f32_to_bf16_dev(float x) {
    uint32_t i = __float_as_uint(x);
    uint16_t raw = ((i & 0x7FFFFFFFu) > 0x7F800000u) ? static_cast<uint16_t>((i >> 16) | 64u)
                                                     : static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
    return raw;
}
__device__ __forceinline__ float nc_bf16_to_f32_dev(uint16_t raw) { return __uint_as_float(static_cast<uint32_t>(raw) << 16); }
__device__ __forceinline__ float2 nc_bf162_to_f32x2_dev(uint32_t pair_bits) {
    float2 r;
    r.x = __uint_as_float((pair_bits & 0xFFFFu) << 16);
    r.y = __uint_as_float(pair_bits & 0xFFFF0000u);
    return r;
}
__device__ __forceinline__ float d_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_bf16_round(float x) { return nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(x)); }
__device__ __forceinline__ float d_clamped_relu2(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    c = d_bf16_round(c);
    return (c > 0.0f) ? (c * c) : 0.0f;
}
__device__ __forceinline__ float d_e8m0_to_f32(uint8_t e) {
    if (e == 0) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}
__device__ __forceinline__ float d_e2m1_2x_reg(uint32_t nib) {
    uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    float v = __uint2float_rn(mag);
    uint32_t bits = __float_as_uint(v) | ((nib & 8u) << 28);
    return __uint_as_float(bits);
}
__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ bool nc_f32_isnan_bits(float x) { return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u; }
__device__ __forceinline__ bool nc_f32_isfinite_bits(float x) { return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u; }
__device__ __forceinline__ float nc_sanitize_router_key(float v) {
    if (nc_f32_isnan_bits(v)) return -FLT_MAX;
    if (!nc_f32_isfinite_bits(v)) return (__float_as_uint(v) & 0x80000000u) ? -FLT_MAX : FLT_MAX;
    return v;
}
__device__ __forceinline__ float nc_safe_sigmoid(float lg) {
    if (nc_f32_isnan_bits(lg)) return 0.0f;
    if (!nc_f32_isfinite_bits(lg)) return (__float_as_uint(lg) & 0x80000000u) ? 0.0f : 1.0f;
    if (lg <= -88.0f) return 0.0f;
    if (lg >= 88.0f) return 1.0f;
    float s = d_sigmoid(lg);
    return nc_f32_isfinite_bits(s) ? s : 0.0f;
}
__device__ __forceinline__ bool better_pair(float v_a, int i_a, float v_b, int i_b) {
    const bool va = (i_a != 0x7FFFFFFF);
    const bool vb = (i_b != 0x7FFFFFFF);
    if (va != vb) return va;
    if (!va) return false;
    return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

__global__ void k_moe_router_topk_par(const float* __restrict__ logits, const float* __restrict__ biases,
                                      int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights, int E, int K,
                                      float routed_scale, bool bias_in_score_space) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int e0 = tid;
    const int e1 = tid + 256;
    float b0 = (biases && e0 < E) ? biases[e0] : 0.0f;
    float b1 = (biases && e1 < E) ? biases[e1] : 0.0f;
    if (nc_f32_isnan_bits(b0)) b0 = 0.0f;
    if (nc_f32_isnan_bits(b1)) b1 = 0.0f;
    const float* l_row = logits + (int64_t) t * E;
    int32_t id0 = (e0 < E) ? e0 : 0x7FFFFFFF;
    int32_t id1 = (e1 < E) ? e1 : 0x7FFFFFFF;
    float ky0 = -FLT_MAX, sc0 = 0.0f;
    float ky1 = -FLT_MAX, sc1 = 0.0f;
    if (e0 < E) {
        float lg = l_row[e0];
        sc0 = nc_safe_sigmoid(lg);
        ky0 = nc_sanitize_router_key(bias_in_score_space ? (sc0 + b0) : (lg + b0));
    }
    if (e1 < E) {
        float lg = l_row[e1];
        sc1 = nc_safe_sigmoid(lg);
        ky1 = nc_sanitize_router_key(bias_in_score_space ? (sc1 + b1) : (lg + b1));
    }
    __shared__ float s_val[2][8];
    __shared__ int32_t s_idx[2][8];
    __shared__ float s_sc[2][8];
    __shared__ float s_out_w[16];
    float sum_w = 0.0f;
    int32_t* ids = topk_ids + (int64_t) t * K;
    float* wts = topk_weights + (int64_t) t * K;
    for (int k = 0; k < K; ++k) {
        float bv = ky0;
        int32_t bi = id0;
        float bs = sc0;
        if (better_pair(ky1, id1, bv, bi)) { bv = ky1; bi = id1; bs = sc1; }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
        }
        const int buf = k & 1;
        if (lane == 0) { s_val[buf][wid] = bv; s_idx[buf][wid] = bi; s_sc[buf][wid] = bs; }
        __syncthreads();
        float wv = s_val[buf][0];
        int32_t wi = s_idx[buf][0];
        float ws = s_sc[buf][0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float ov = s_val[buf][w];
            const int32_t oi = s_idx[buf][w];
            if (better_pair(ov, oi, wv, wi)) { wv = ov; wi = oi; ws = s_sc[buf][w]; }
        }
        if (tid == 0) {
            const bool valid_win = (wi >= 0 && wi < E);
            ids[k] = valid_win ? wi : 0;
            const float safe_ws = valid_win ? ws : 0.0f;
            s_out_w[k] = safe_ws;
            sum_w += safe_ws;
        }
        int32_t win = wi;
        if (id0 == win) { id0 = 0x7FFFFFFF; ky0 = -FLT_MAX; sc0 = 0.0f; }
        if (id1 == win) { id1 = 0x7FFFFFFF; ky1 = -FLT_MAX; sc1 = 0.0f; }
    }
    if (tid == 0) {
        float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < K; ++k) wts[k] = s_out_w[k] * inv;
    }
}

struct GpuExpertGroup {
    const uint8_t* w1_packed;
    const uint8_t* w1_scale;
    const uint8_t* w2_packed;
    const uint8_t* w2_scale;
    int32_t tok_offset;
    int32_t count;
};

__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_grouped(const uint16_t* __restrict__ latent_in,
                                                                 const GpuExpertGroup* __restrict__ groups,
                                                                 const int32_t* __restrict__ group_tok_ids,
                                                                 uint16_t* __restrict__ inter_out, int inter_dim,
                                                                 int latent_dim, float clamp_scale, float inv_clamp) {
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int sub_wid = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row = blockIdx.x * 16 + sub_wid;
    const int cnt = grp.count;
    __shared__ int32_t s_toks[8];
    if (threadIdx.x < cnt) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
    __syncthreads();
    if (row >= inter_dim) return;
    const int n_blocks = latent_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t) row * (latent_dim >> 1));
    const uint8_t* sp = grp.w1_scale + (int64_t) row * n_blocks;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
            float w0 = d_e2m1_2x_reg(p) * sc_half;
            float w1 = d_e2m1_2x_reg(p >> 4) * sc_half;
            float w2 = d_e2m1_2x_reg(p >> 8) * sc_half;
            float w3 = d_e2m1_2x_reg(p >> 12) * sc_half;
            float w4 = d_e2m1_2x_reg(p >> 16) * sc_half;
            float w5 = d_e2m1_2x_reg(p >> 20) * sc_half;
            float w6 = d_e2m1_2x_reg(p >> 24) * sc_half;
            float w7 = d_e2m1_2x_reg(p >> 28) * sc_half;
            const int xoff = (blk << 2) + u;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t) s_toks[m] * latent_dim) + xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                         fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, acc[m]))))))));
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float s = acc[m];
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        if (sub_lane == 0)
            inter_out[(int64_t) (grp.tok_offset + m) * inter_dim + row] = nc_f32_to_bf16_dev(d_clamped_relu2(s, clamp_scale, inv_clamp));
    }
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_grouped(const uint16_t* __restrict__ inter_in,
                                                                   const GpuExpertGroup* __restrict__ groups,
                                                                   const int32_t* __restrict__ group_tok_ids,
                                                                   const float* __restrict__ group_weights,
                                                                   float* __restrict__ latent_accum, int latent_dim,
                                                                   int inter_dim) {
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    const int cnt = grp.count;
    if (row >= latent_dim) return;
    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t) row * (inter_dim >> 1));
    const uint8_t* sp = grp.w2_scale + (int64_t) row * n_blocks;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
            float w0 = d_e2m1_2x_reg(p) * sc_half;
            float w1 = d_e2m1_2x_reg(p >> 4) * sc_half;
            float w2 = d_e2m1_2x_reg(p >> 8) * sc_half;
            float w3 = d_e2m1_2x_reg(p >> 12) * sc_half;
            float w4 = d_e2m1_2x_reg(p >> 16) * sc_half;
            float w5 = d_e2m1_2x_reg(p >> 20) * sc_half;
            float w6 = d_e2m1_2x_reg(p >> 24) * sc_half;
            float w7 = d_e2m1_2x_reg(p >> 28) * sc_half;
            const int xoff = (blk << 2) + u;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(inter_in + (int64_t) (grp.tok_offset + m) * inter_dim) + xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                         fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, acc[m]))))))));
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            int tok = group_tok_ids[grp.tok_offset + m];
            float wt = group_weights[grp.tok_offset + m];
            atomicAdd(&latent_accum[(int64_t) tok * latent_dim + row], s * wt);
        }
    }
}
}  // namespace up

namespace {
constexpr int E = 512, K = 10, L = 768, I = 4096;
constexpr int EX = 64;   // experts with weights (ids of the expert test are drawn from these)
constexpr size_t kUpRow = (L / 32) * 17, kDnRow = (I / 32) * 17;
constexpr size_t kUpBytes = (size_t) I * kUpRow, kDnBytes = (size_t) L * kDnRow;

uint16_t f2bf(float f) {
    uint32_t i;
    std::memcpy(&i, &f, 4);
    return (uint16_t) ((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
}
float bf2f(uint16_t b) {
    uint32_t i = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &i, 4);
    return f;
}
// GGUF rows (n_rows x n_in, 17-byte blocks) -> UP: value-ordered nibbles [n_rows][n_in/2] + scales [n_rows][n_in/32]
void to_up(const uint8_t* gg, int n_rows, int n_in, uint8_t* packed, uint8_t* scale) {
    const int nb = n_in / 32;
    for (int r = 0; r < n_rows; ++r)
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = gg + ((size_t) r * nb + b) * 17;
            scale[(size_t) r * nb + b] = blk[0];
            uint8_t nib[32];
            for (int j = 0; j < 16; ++j) { nib[j] = blk[1 + j] & 15; nib[j + 16] = blk[1 + j] >> 4; }
            uint8_t* dst = packed + (size_t) r * (n_in / 2) + (size_t) b * 16;
            for (int j = 0; j < 16; ++j) dst[j] = (uint8_t) (nib[2 * j] | (nib[2 * j + 1] << 4));
        }
}
// distance in bf16 ulps of UP's value (the ulp of |ref| in bf16: 2^(exp - 7))
double ulps(float got, float ref) {
    const double a = std::fabs((double) ref);
    int ex;
    std::frexp(a > 0 ? a : 1e-30, &ex);   // a = m * 2^ex, m in [0.5, 1)
    const double ulp = std::ldexp(1.0, ex - 1 - 7);
    return std::fabs((double) got - (double) ref) / ulp;
}
}  // namespace

int fast_paths();
std::vector<int> g_ts = {1, 2, 4, 8, 16, 64, 512, 1024, 4096};   // --ts 1,8,512: the fast section's T list
int main(int argc, char** argv) {
    strata::nano::g_f32_mid = 0;   // the references round as UP does
    bool fast_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast-only") == 0) fast_only = true;
        if (std::strcmp(argv[i], "--ts") == 0 && i + 1 < argc) {
            g_ts.clear();
            for (const char* q = argv[++i]; *q;) {
                g_ts.push_back(std::atoi(q));
                while (*q && *q != ',') ++q;
                if (*q == ',') ++q;
            }
        }
        if (std::strcmp(argv[i], "--dev") == 0 && i + 1 < argc) CK(cudaSetDevice(std::atoi(argv[++i])));
    }
    {
        int dev = 0;
        cudaDeviceProp pr{};
        CK(cudaGetDevice(&dev));
        CK(cudaGetDeviceProperties(&pr, dev));
        std::printf("device %d: %s\n", dev, pr.name);
    }
    if (fast_only) return fast_paths();
    // the UP comparison below checks the exact (scalar) path bit for bit
    strata::kernels::nano_experts_force_path(strata::kernels::kNanoPathScalar);
    std::mt19937 rng(20261220);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> ud(0, 255);
    bool ok = true;

    // ---- experts: GGUF MXFP4 blocks, scales 2^-7 .. 2^-4 (e8m0 120..123), every nibble
    std::vector<uint8_t> h_up((size_t) EX * kUpBytes), h_dn((size_t) EX * kDnBytes);
    auto fill = [&](std::vector<uint8_t>& v) {
        for (size_t i = 0; i < v.size(); i += 17) {
            v[i] = (uint8_t) (120 + (ud(rng) & 3));
            for (int j = 1; j < 17; ++j) v[i + j] = (uint8_t) ud(rng);
        }
    };
    fill(h_up);
    fill(h_dn);
    std::vector<uint8_t> h_w1p((size_t) EX * I * (L / 2)), h_w1s((size_t) EX * I * (L / 32)), h_w2p((size_t) EX * L * (I / 2)),
        h_w2s((size_t) EX * L * (I / 32));
    for (int e = 0; e < EX; ++e) {
        to_up(h_up.data() + e * kUpBytes, I, L, h_w1p.data() + (size_t) e * I * (L / 2), h_w1s.data() + (size_t) e * I * (L / 32));
        to_up(h_dn.data() + e * kDnBytes, L, I, h_w2p.data() + (size_t) e * L * (I / 2), h_w2s.data() + (size_t) e * L * (I / 32));
    }
    uint8_t *d_up, *d_dn, *d_w1p, *d_w1s, *d_w2p, *d_w2s, *d_blob;
    CK(cudaMalloc(&d_up, h_up.size()));
    CK(cudaMalloc(&d_dn, h_dn.size()));
    CK(cudaMalloc(&d_w1p, h_w1p.size()));
    CK(cudaMalloc(&d_w1s, h_w1s.size()));
    CK(cudaMalloc(&d_w2p, h_w2p.size()));
    CK(cudaMalloc(&d_w2s, h_w2s.size()));
    strata::kernels::NativeExpertLayout NL = strata::kernels::native_expert_layout(39, 39, L, I);
    NL.down_by_neuron = 0;
    if (!strata::kernels::native_expert_supported(39, 39, L, I) || NL.up_off != 0 || NL.down_off != kUpBytes ||
        NL.bytes != kUpBytes + kDnBytes) {
        std::printf("FAIL native_expert_layout(39): up_off %zu down_off %zu bytes %zu\n", NL.up_off, NL.down_off, NL.bytes);
        return 1;
    }
    CK(cudaMalloc(&d_blob, (size_t) EX * NL.bytes));
    CK(cudaMemcpy(d_up, h_up.data(), h_up.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dn, h_dn.data(), h_dn.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w1p, h_w1p.data(), h_w1p.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w1s, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w2p, h_w2p.data(), h_w2p.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w2s, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice));
    for (int e = 0; e < EX; ++e) {
        CK(cudaMemcpy(d_blob + e * NL.bytes, h_up.data() + e * kUpBytes, kUpBytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_blob + e * NL.bytes + NL.down_off, h_dn.data() + e * kDnBytes, kDnBytes, cudaMemcpyHostToDevice));
    }

    const int maxT = 512;
    std::string err;
    strata::nano::GpuExpertTable tab;
    tab.up[0] = d_up;
    tab.down[0] = d_dn;
    strata::nano::GpuExpertRunner* runner = strata::nano::gpu_expert_runner_create(tab, maxT, err);
    if (!runner) { std::printf("FAIL runner: %s\n", err.c_str()); return 1; }
    const strata::nano::ExpertRunner er = strata::nano::gpu_expert_runner(runner);

    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    float *d_logits, *d_bias, *d_w_up, *d_w_me, *d_accum, *d_out_run, *d_parts, *d_gw;
    int32_t *d_ids_up, *d_ids_me, *d_ids_x, *d_gtok, *d_gstart, *d_ngroups, *d_etok, *d_edst;
    uint16_t *d_x, *d_inter_up, *d_inter_me;
    up::GpuExpertGroup* d_groups;
    unsigned long long* d_gptr;
    CK(cudaMalloc(&d_logits, (size_t) maxT * E * 4));
    CK(cudaMalloc(&d_bias, E * 4));
    CK(cudaMalloc(&d_w_up, (size_t) maxT * K * 4));
    CK(cudaMalloc(&d_w_me, (size_t) maxT * K * 4));
    CK(cudaMalloc(&d_ids_up, (size_t) maxT * K * 4));
    CK(cudaMalloc(&d_ids_me, (size_t) maxT * K * 4));
    CK(cudaMalloc(&d_ids_x, (size_t) maxT * K * 4));
    CK(cudaMalloc(&d_x, (size_t) maxT * L * 2));
    CK(cudaMalloc(&d_accum, (size_t) maxT * L * 4));
    CK(cudaMalloc(&d_out_run, (size_t) maxT * L * 4));
    CK(cudaMalloc(&d_parts, (size_t) maxT * K * L * 4));
    CK(cudaMalloc(&d_inter_up, (size_t) maxT * K * I * 2));
    const size_t scratch_b = strata::kernels::native_expert_scratch_bytes((int64_t) maxT * K, I);
    void* d_scratch;
    CK(cudaMalloc(&d_scratch, scratch_b));
    d_inter_me = (uint16_t*) d_scratch;
    CK(cudaMalloc(&d_gtok, (size_t) maxT * K * 4));
    int32_t* d_slot;
    float *d_ones, *d_accum_ent;
    CK(cudaMalloc(&d_slot, (size_t) maxT * K * 4));
    CK(cudaMalloc(&d_ones, (size_t) maxT * K * 4));
    CK(cudaMalloc(&d_accum_ent, (size_t) maxT * K * L * 4));
    {
        std::vector<int32_t> sl((size_t) maxT * K);
        std::vector<float> one((size_t) maxT * K, 1.0f);
        for (size_t i = 0; i < sl.size(); ++i) sl[i] = (int32_t) i;
        CK(cudaMemcpy(d_slot, sl.data(), sl.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ones, one.data(), one.size() * 4, cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&d_gw, (size_t) maxT * K * 4));
    CK(cudaMalloc(&d_groups, (size_t) maxT * K * sizeof(up::GpuExpertGroup)));
    CK(cudaMalloc(&d_gptr, (size_t) EX * 8));
    CK(cudaMalloc(&d_gstart, (size_t) (EX + 1) * 4));
    CK(cudaMalloc(&d_ngroups, 4));
    CK(cudaMalloc(&d_etok, (size_t) maxT * K * 4));
    CK(cudaMalloc(&d_edst, (size_t) maxT * K * 4));

    std::vector<float> h_bias(E);
    for (auto& b : h_bias) b = 0.02f * nd(rng);
    CK(cudaMemcpy(d_bias, h_bias.data(), E * 4, cudaMemcpyHostToDevice));

    for (int T : {1, 4, 16, 512}) {
        // ---- router
        std::vector<float> h_logits((size_t) T * E);
        for (auto& v : h_logits) v = 1.5f * nd(rng);
        // a few exact ties and extremes
        h_logits[3] = h_logits[7];
        if (T > 1) { h_logits[E + 11] = 100.0f; h_logits[E + 12] = -100.0f; }
        CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice));
        up::k_moe_router_topk_par<<<T, 256, 0, st>>>(d_logits, d_bias, d_ids_up, d_w_up, E, K, 3.16f, true);
        strata::kernels::router_sigmoid_bias_topk(d_logits, d_bias, T, E, K, 3.16f, true, d_ids_me, d_w_me, st);
        CK(cudaStreamSynchronize(st));
        std::vector<int32_t> iu((size_t) T * K), im((size_t) T * K);
        std::vector<float> wu((size_t) T * K), wm((size_t) T * K);
        CK(cudaMemcpy(iu.data(), d_ids_up, iu.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(im.data(), d_ids_me, im.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wu.data(), d_w_up, wu.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wm.data(), d_w_me, wm.size() * 4, cudaMemcpyDeviceToHost));
        int id_diff = 0;
        double w_rel = 0;
        for (size_t i = 0; i < iu.size(); ++i) {
            id_diff += iu[i] != im[i];
            w_rel = std::max(w_rel, std::fabs((double) wu[i] - wm[i]) / std::max(1e-30, std::fabs((double) wu[i])));
        }
        const bool r_ok = id_diff == 0 && w_rel <= 1e-6;
        ok &= r_ok;
        std::printf("T=%3d router: ids differ %d / %zu, weights max rel %.3g  %s\n", T, id_diff, iu.size(), w_rel, r_ok ? "ok" : "FAIL");

        // ---- experts: ids distinct per token from the EX experts with weights; the router's weights
        std::vector<int32_t> ids((size_t) T * K);
        for (int t = 0; t < T; ++t) {
            std::vector<int> pool(EX);
            for (int e = 0; e < EX; ++e) pool[e] = e;
            std::shuffle(pool.begin(), pool.end(), rng);
            for (int r = 0; r < K; ++r) ids[(size_t) t * K + r] = pool[r];
        }
        std::vector<uint16_t> hx((size_t) T * L);
        for (auto& v : hx) v = f2bf(nd(rng));
        CK(cudaMemcpy(d_ids_x, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        // host grouping (sorted by expert, entry order within): UP groups of <= 8 and one native group per expert
        std::vector<int32_t> gtok, etok, edst, gstart;
        std::vector<float> gw;
        std::vector<up::GpuExpertGroup> groups;
        std::vector<unsigned long long> gptr;
        for (int e = 0; e < EX; ++e) {
            const int s0 = (int) gtok.size();
            for (int i = 0; i < T * K; ++i)
                if (ids[i] == e) { gtok.push_back(i / K); gw.push_back(wu[i]); etok.push_back(i / K); edst.push_back(i); }
            const int s1 = (int) gtok.size();
            if (s1 == s0) continue;
            gstart.push_back(s0);
            gptr.push_back((unsigned long long) (uintptr_t) (d_blob + e * NL.bytes));
            for (int o = s0; o < s1; o += 8)
                groups.push_back({d_w1p + (size_t) e * I * (L / 2), d_w1s + (size_t) e * I * (L / 32), d_w2p + (size_t) e * L * (I / 2),
                                  d_w2s + (size_t) e * L * (I / 32), o, std::min(8, s1 - o)});
        }
        gstart.push_back((int) gtok.size());
        const int ng = (int) gptr.size();
        CK(cudaMemcpy(d_gtok, gtok.data(), gtok.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gw, gw.data(), gw.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_groups, groups.data(), groups.size() * sizeof(up::GpuExpertGroup), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gptr, gptr.data(), gptr.size() * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gstart, gstart.data(), gstart.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ngroups, &ng, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_etok, etok.data(), etok.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_edst, edst.data(), edst.size() * 4, cudaMemcpyHostToDevice));
        // UP (weights = the router's UP weights, the same values as ours)
        CK(cudaMemcpy(d_w_me, wu.data(), wu.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemsetAsync(d_accum, 0, (size_t) T * L * 4, st));
        up::k_mxfp4_w1_act_grouped<<<dim3(I / 16, (unsigned) groups.size()), 128, 0, st>>>(d_x, d_groups, d_gtok, d_inter_up, I, L,
                                                                                            16.0f, 1.0f / 16.0f);
        up::k_mxfp4_w2_accum_grouped<<<dim3(L / 4, (unsigned) groups.size()), 128, 0, st>>>(d_inter_up, d_groups, d_gtok, d_gw,
                                                                                              d_accum, L, I);
        // UP's down per entry: weight 1, each slot into its own zeroed row (one add to 0: UP's unweighted expert output)
        CK(cudaMemsetAsync(d_accum_ent, 0, (size_t) T * K * L * 4, st));
        up::k_mxfp4_w2_accum_grouped<<<dim3(L / 4, (unsigned) groups.size()), 128, 0, st>>>(d_inter_up, d_groups, d_slot, d_ones,
                                                                                              d_accum_ent, L, I);
        // ours, 1: native_expert_grouped (Fmt 39), per-entry rows, then the rank-order combine
        strata::kernels::native_expert_grouped(NL, d_gptr, d_gstart, d_ngroups, d_edst, d_etok, ng, (int64_t) T * K, d_x, d_scratch,
                                               d_parts, st);
        // ours, 2: the GPU-resident runner (its own device grouping)
        strata::nano::ExpertCall call;
        call.layer = 2;
        call.moe_ord = 0;
        call.T = T;
        call.latent_in = d_x;
        call.ids = d_ids_x;
        call.weights = d_w_me;
        call.latent_out = d_out_run;
        call.stream = st;
        if (!er.begin(er.user, call, err) || !er.finish(er.user, call, err)) { std::printf("FAIL runner call: %s\n", err.c_str()); return 1; }
        CK(cudaStreamSynchronize(st));
        CK(cudaGetLastError());
        // the native path's inter rows (same slots as UP's) must be bit-identical
        const size_t n_int = (size_t) T * K * I;
        std::vector<uint16_t> hiu(n_int), him(n_int);
        CK(cudaMemcpy(hiu.data(), d_inter_up, n_int * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(him.data(), d_inter_me, n_int * 2, cudaMemcpyDeviceToHost));
        size_t inter_diff = 0, nonzero = 0;
        for (size_t i = 0; i < n_int; ++i) { inter_diff += hiu[i] != him[i]; nonzero += hiu[i] != 0; }
        // outputs
        std::vector<float> acc((size_t) T * L), run((size_t) T * L), parts((size_t) T * K * L);
        CK(cudaMemcpy(acc.data(), d_accum, acc.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(run.data(), d_out_run, run.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(parts.data(), d_parts, parts.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<float> ent((size_t) T * K * L);
        CK(cudaMemcpy(ent.data(), d_accum_ent, ent.size() * 4, cudaMemcpyDeviceToHost));
        size_t ent_diff = 0;
        for (size_t sl = 0; sl < edst.size(); ++sl)
            for (int c = 0; c < L; ++c) ent_diff += std::memcmp(&ent[sl * L + c], &parts[(size_t) edst[sl] * L + c], 4) != 0;
        double c_run = 0, c_nat = 0;   // error in bf16 ulps of sum_r |w_r * p_r| (the sum's own rounding scale)
        double u_run = 0, u_nat = 0, a_run = 0, mag = 0;
        size_t exact_run = 0;
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < L; ++c) {
                float s = 0.0f;
                for (int r = 0; r < K; ++r) s = s + parts[((size_t) t * K + r) * L + c] * wu[(size_t) t * K + r];
                const float ref = acc[(size_t) t * L + c], got = run[(size_t) t * L + c];
                double cond = 0;
                for (int r = 0; r < K; ++r) cond += std::fabs((double) parts[((size_t) t * K + r) * L + c] * wu[(size_t) t * K + r]);
                c_run = std::max(c_run, std::fabs((double) got - ref) / (cond > 0 ? std::ldexp(1.0, std::ilogb(cond) - 7) : 1.0));
                c_nat = std::max(c_nat, std::fabs((double) s - ref) / (cond > 0 ? std::ldexp(1.0, std::ilogb(cond) - 7) : 1.0));
                u_run = std::max(u_run, ulps(got, ref));
                u_nat = std::max(u_nat, ulps(s, ref));
                a_run = std::max(a_run, std::fabs((double) got - ref));
                mag = std::max(mag, std::fabs((double) ref));
                exact_run += got == ref;
            }
        // the bound: up rows and per-entry expert outputs bit-identical; the weighted sum differs from UP's only by the order
        // of the 10 adds (UP: atomicAdd, itself unordered), so within 1 bf16 ulp of sum |w * p|
        const bool e_ok = inter_diff == 0 && ent_diff == 0 && c_run <= 1.0 && c_nat <= 1.0;
        ok &= e_ok;
        std::printf("T=%3d experts: up rows bf16 differ %zu / %zu (%zu nonzero); per-entry expert rows differ %zu / %zu; latent sum vs UP:"
                    " runner max %.4f bf16 ulp of the value, %.2e ulp of sum|w*p| (max abs %.3g, |ref| <= %.3g, %zu / %d bit-equal),"
                    " native_expert_grouped %.4f / %.2e  %s\n",
                    T, inter_diff, n_int, nonzero, ent_diff, edst.size() * (size_t) L, u_run, c_run, a_run, mag, exact_run, T * L, u_nat,
                    c_nat, e_ok ? "ok" : "FAIL");
    }

    // ---- timing (info): the runner alone, 20 calls each
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (int T : {1, 512}) {
        strata::nano::ExpertCall call;
        call.T = T; call.latent_in = d_x; call.ids = d_ids_x; call.weights = d_w_me; call.latent_out = d_out_run; call.stream = st;
        std::vector<int32_t> ids((size_t) T * K);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) ((i * 7 + i / K) % EX);
        CK(cudaMemcpy(d_ids_x, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        er.begin(er.user, call, err);
        CK(cudaEventRecord(e0, st));
        for (int i = 0; i < 20; ++i) er.begin(er.user, call, err);
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        std::printf("timing T=%3d: %.3f ms per runner call (64 experts with weights, info only)\n", T, ms / 20);
    }
    strata::nano::gpu_expert_runner_destroy(runner);
    std::printf(ok ? "NANO EXPERTS PARITY OK\n" : "NANO EXPERTS PARITY FAIL\n");
    strata::kernels::nano_experts_force_path(strata::kernels::kNanoPathAuto);
    const int fr = fast_paths();
    return (ok && fr == 0) ? 0 : 1;
}

// ---- the fast paths (WMMA / dp4a) against the exact scalar path: all 512 experts with weights (1.7 GB, the real
// memory traffic), uniform random routing, log-normal channel scales in the latent (outliers for the int8 planes).
// Checked per T: up rows (bf16 inter, matched by (token, rank): the plan orders an expert's entries by atomicAdd) and the
// combined routed output; up: max rel over elements with |ref| >= 1% of the tensor's max |ref|; out: max of
// |diff| / max(|ref|, row rms); mean |diff|; normwise max |diff| / max |ref|.  Timing: plan + grouped +
// combine (one runner call), 20 calls after 2 warm-ups, per path.
namespace {
uint64_t g_xs = 0x9E3779B97F4A7C15ull;
inline uint64_t xr64() { g_xs ^= g_xs << 13; g_xs ^= g_xs >> 7; g_xs ^= g_xs << 17; return g_xs; }
struct Cmp { double max_rel = 0, mean_abs = 0, norm = 0; size_t over = 0, n = 0; };
}  // namespace

int fast_paths() {
    namespace sk = strata::kernels;
    constexpr int EF = 512;
    const int maxT = 4096;
    const size_t up_stride = kUpBytes, dn_stride = kDnBytes;
    std::vector<uint8_t> h_w(up_stride);
    uint8_t *d_up, *d_dn;
    CK(cudaMalloc(&d_up, (size_t) EF * up_stride));
    CK(cudaMalloc(&d_dn, (size_t) EF * dn_stride));
    for (int pass = 0; pass < 2; ++pass)
        for (int e = 0; e < EF; ++e) {
            const size_t bytes = pass == 0 ? up_stride : dn_stride;
            for (size_t i = 0; i < bytes; i += 17) {
                const uint64_t r = xr64(), r2 = xr64(), r3 = xr64();
                h_w[i] = (uint8_t) (118 + (r3 % 7));
                std::memcpy(&h_w[i + 1], &r, 8);
                std::memcpy(&h_w[i + 9], &r2, 8);
            }
            CK(cudaMemcpy((pass == 0 ? d_up : d_dn) + (size_t) e * bytes, h_w.data(), bytes, cudaMemcpyHostToDevice));
        }
    std::vector<float> chs(L);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& c : chs) c = std::exp(nd(rng));
    const int64_t n_ent_max = (int64_t) maxT * K;
    const int64_t cap_max = sk::nano_plan_cap_groups(n_ent_max, EF);
    uint16_t *d_x, *d_inter_a, *d_inter_b;
    float *d_parts_a, *d_parts_b, *d_out_a, *d_out_b, *d_w;
    int32_t *d_ids, *d_gstart, *d_ng, *d_etok, *d_edst;
    unsigned long long *d_gup, *d_gdn;
    CK(cudaMalloc(&d_x, (size_t) maxT * L * 2));
    CK(cudaMalloc(&d_inter_a, (size_t) n_ent_max * I * 2));
    CK(cudaMalloc(&d_inter_b, (size_t) n_ent_max * I * 2));
    CK(cudaMalloc(&d_parts_a, (size_t) n_ent_max * L * 4));
    CK(cudaMalloc(&d_parts_b, (size_t) n_ent_max * L * 4));
    CK(cudaMalloc(&d_out_a, (size_t) maxT * L * 4));
    CK(cudaMalloc(&d_out_b, (size_t) maxT * L * 4));
    CK(cudaMalloc(&d_w, (size_t) n_ent_max * 4));
    CK(cudaMalloc(&d_ids, (size_t) n_ent_max * 4));
    CK(cudaMalloc(&d_gstart, (size_t) (cap_max + 1) * 4));
    CK(cudaMalloc(&d_ng, 4));
    CK(cudaMalloc(&d_etok, (size_t) n_ent_max * 4));
    CK(cudaMalloc(&d_edst, (size_t) n_ent_max * 4));
    CK(cudaMalloc(&d_gup, (size_t) cap_max * 8));
    CK(cudaMalloc(&d_gdn, (size_t) cap_max * 8));
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    const int paths[] = {sk::kNanoPathScalar, sk::kNanoPathDp4a, sk::kNanoPathWmmaSmall, sk::kNanoPathWmma};
    const char* pname[] = {"", "scalar", "dp4a", "wmma", "wmma_small"};
    bool ok = true;
    auto call = [&](int T, int path, uint16_t* inter, float* parts, float* out) {
        const int64_t cap = sk::nano_plan_cap_groups((int64_t) T * K, EF);
        sk::nano_experts_force_path(path);
        sk::nano_expert_plan(d_ids, T, K, EF, d_up, up_stride, d_dn, dn_stride, d_gup, d_gdn, d_gstart, d_ng, d_etok, d_edst, cap, st);
        sk::nano_mxfp4_grouped(d_gup, d_gdn, 0, d_gstart, d_ng, d_etok, d_edst, cap, d_x, inter, parts, L, I, L, 16.0f, st, sk::NanoDown::Rows);
        sk::nano_expert_combine(parts, d_w, out, T, K, L, st);
    };
    for (int T : g_ts) {
        if (T < 1 || T > maxT) continue;
        const int64_t ne = (int64_t) T * K;
        std::vector<int32_t> ids((size_t) ne);
        std::vector<float> wts((size_t) ne);
        for (int t = 0; t < T; ++t) {
            int picked[K];
            for (int r = 0; r < K; ++r) {
                int e;
                bool dup;
                do {
                    e = (int) (xr64() % EF);
                    dup = false;
                    for (int q = 0; q < r; ++q) dup |= picked[q] == e;
                } while (dup);
                picked[r] = e;
                ids[(size_t) t * K + r] = e;
                wts[(size_t) t * K + r] = 0.05f + 0.3f * (float) (xr64() % 1000) / 1000.0f;
            }
        }
        std::vector<uint16_t> hx((size_t) T * L);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < L; ++c) hx[(size_t) t * L + c] = f2bf(nd(rng) * chs[c]);
        CK(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, wts.data(), wts.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        // reference: the exact path
        call(T, sk::kNanoPathScalar, d_inter_a, d_parts_a, d_out_a);
        CK(cudaStreamSynchronize(st));
        CK(cudaGetLastError());
        std::vector<uint16_t> ia((size_t) ne * I), ib((size_t) ne * I), ibr((size_t) ne * I);
        std::vector<float> oa((size_t) T * L), ob((size_t) T * L);
        std::vector<int32_t> dst_a((size_t) ne), dst_b((size_t) ne), row_of_dst((size_t) ne);
        CK(cudaMemcpy(ia.data(), d_inter_a, ia.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(dst_a.data(), d_edst, dst_a.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(oa.data(), d_out_a, oa.size() * 4, cudaMemcpyDeviceToHost));
        double imax = 0;
        for (uint16_t v : ia) imax = std::max(imax, (double) std::fabs(bf2f(v)));
        float times[5] = {0, 0, 0, 0, 0};
        for (int path : paths) {
            // timing
            const int iters = T >= 1024 && (path == sk::kNanoPathScalar || path == sk::kNanoPathDp4a) ? 3 : 20;
            call(T, path, d_inter_b, d_parts_b, d_out_b);
            call(T, path, d_inter_b, d_parts_b, d_out_b);
            float best = 1e30f;   // the fastest of 3 batches (other GPU / CPU load only slows a batch down)
            for (int rep = 0; rep < 3; ++rep) {
                CK(cudaEventRecord(e0, st));
                for (int i = 0; i < iters; ++i) call(T, path, d_inter_b, d_parts_b, d_out_b);
                CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1));
                CK(cudaGetLastError());
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                best = std::min(best, ms / iters);
            }
            times[path] = best;
            if (path == sk::kNanoPathScalar) continue;
            CK(cudaMemcpy(ibr.data(), d_inter_b, ibr.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ob.data(), d_out_b, ob.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(dst_b.data(), d_edst, dst_b.size() * 4, cudaMemcpyDeviceToHost));
            // the plan orders an expert's entries by atomicAdd: inter row e of run b -> the row of the same (token, rank) in run a
            for (int64_t e = 0; e < ne; ++e) row_of_dst[(size_t) dst_b[(size_t) e]] = (int32_t) e;
            for (int64_t e = 0; e < ne; ++e)
                std::memcpy(&ib[(size_t) e * I], &ibr[(size_t) row_of_dst[(size_t) dst_a[(size_t) e]] * I], (size_t) I * 2);
            if (T == 1 && path == sk::kNanoPathDp4a) {
                // diagnosis: host emulation of the dp4a arithmetic for entry 0's up row (expert ids[dst_a[0]], token 0)
                const int ex = ids[(size_t) dst_a[0]];
                std::vector<uint8_t> wrow(kUpBytes);
                CK(cudaMemcpy(wrow.data(), d_up + (size_t) ex * up_stride, kUpBytes, cudaMemcpyDeviceToHost));
                double emax_emu = 0, emax_gpu = 0, emax_ref = 0;
                for (int r = 0; r < I; ++r) {
                    double exact = 0, emu = 0;
                    for (int b = 0; b < L / 32; ++b) {
                        const uint8_t* blk = &wrow[(size_t) r * kUpRow + (size_t) b * 17];
                        const double sc = blk[0] == 0 ? 0.0 : std::ldexp(0.5, blk[0] - 127);
                        float xv[32], mx = 0;
                        for (int j = 0; j < 32; ++j) { xv[j] = bf2f(hx[(size_t) b * 32 + j]); mx = std::max(mx, std::fabs(xv[j])); }
                        const float inv = mx > 0 ? 32512.0f / mx : 0.0f;
                        long long dot = 0;
                        for (int j = 0; j < 32; ++j) {
                            const int nib = j < 16 ? (blk[1 + j] & 15) : (blk[1 + j - 16] >> 4);
                            static const int mag[8] = {0, 1, 2, 3, 4, 6, 8, 12};
                            const int wv = (nib & 8) ? -mag[nib & 7] : mag[nib & 7];
                            exact += wv * sc * xv[j];
                            int q = (int) std::nearbyint(xv[j] * inv);
                            q = std::max(-32512, std::min(32512, q));
                            dot += (long long) wv * q;
                        }
                        emu += (double) dot * sc * (mx / 32512.0);
                    }
                    emax_ref = std::max(emax_ref, std::fabs(exact));
                    emax_emu = std::max(emax_emu, std::fabs(emu - exact));
                    (void) emax_gpu;
                }
                std::printf("dp4a diag: up pre-activation emulation vs exact (double): max |d| %.3e, max |exact| %.3e\n", emax_emu, emax_ref);
                size_t flips = 0;
                double worst = 0;
                for (int r = 0; r < I; ++r) {
                    const double a = bf2f(ia[(size_t) r]), b = bf2f(ib[(size_t) r]);
                    if (a != b) { ++flips; worst = std::max(worst, std::fabs(a - b)); }
                }
                std::printf("dp4a diag: entry 0 up row: %zu / %d differ from exact, worst |d| %.3e\n", flips, I, worst);
            }
            Cmp cu, co;
            double sum_abs = 0, maxd = 0;
            for (size_t i = 0; i < ia.size(); ++i) {
                const double r = bf2f(ia[i]), g = bf2f(ib[i]), d = std::fabs(g - r);
                sum_abs += d;
                maxd = std::max(maxd, d);
                if (std::fabs(r) >= 0.01 * imax) {
                    const double rel = d / std::fabs(r);
                    cu.max_rel = std::max(cu.max_rel, rel);
                    cu.over += rel > 1e-2;
                    ++cu.n;
                }
            }
            cu.mean_abs = sum_abs / (double) ia.size();
            cu.norm = imax > 0 ? maxd / imax : 0;
            sum_abs = 0;
            double onorm = 0;
            for (int t = 0; t < T; ++t) {
                double rmax = 0, rss = 0;
                for (int c = 0; c < L; ++c) {
                    rmax = std::max(rmax, (double) std::fabs(oa[(size_t) t * L + c]));
                    rss += (double) oa[(size_t) t * L + c] * oa[(size_t) t * L + c];
                }
                const double rrms = std::sqrt(rss / L);
                for (int c = 0; c < L; ++c) {
                    const double r = oa[(size_t) t * L + c], g = ob[(size_t) t * L + c], d = std::fabs(g - r);
                    sum_abs += d;
                    onorm = std::max(onorm, rmax > 0 ? d / rmax : 0.0);
                    {   // relative to max(|ref|, the row's rms): a sum that cancels to ~0 is judged at the row's scale
                        const double rel = d / std::max(std::fabs(r), rrms);
                        co.max_rel = std::max(co.max_rel, rel);
                        co.over += rel > 1e-2;
                        ++co.n;
                    }
                }
            }
            co.mean_abs = sum_abs / (double) oa.size();
            co.norm = onorm;
            // the bound: up rows within ~1e-2 relative (bf16 rounding of the exact path; elements past 1e-2 are ClampedReLU2 /
            // bf16 rounding-boundary flips, allowed up to 1e-4 of the checked elements, normwise <= 1e-2); outputs max rel <= 1e-2
            const bool p_ok = cu.norm <= 1e-2 && cu.over <= cu.n / 10000 + 1 && co.max_rel <= 1e-2;
            if (path != sk::kNanoPathDp4a) ok &= p_ok;   // dp4a: opt-in, reported only
            std::printf("T=%4d %-10s up rows: max rel %.3e (>1e-2: %zu / %zu) mean|d| %.3e norm %.3e | out: max rel %.3e (>1e-2: %zu / %zu)"
                        " mean|d| %.3e norm %.3e  %s\n",
                        T, pname[path], cu.max_rel, cu.over, cu.n, cu.mean_abs, cu.norm, co.max_rel, co.over, co.n, co.mean_abs, co.norm,
                        p_ok ? "ok" : (path == sk::kNanoPathDp4a ? "over (opt-in path, info)" : "FAIL"));
        }
        if (T >= 64) {   // the WMMA prompt path's up / down split (the plan + combine are in both)
            float split[2];
            for (int which = 1; which <= 2; ++which) {
                sk::nano_experts_debug_only(which);
                float best = 1e30f;
                for (int rep = 0; rep < 3; ++rep) {
                    CK(cudaEventRecord(e0, st));
                    for (int i = 0; i < 10; ++i) call(T, sk::kNanoPathWmma, d_inter_b, d_parts_b, d_out_b);
                    CK(cudaEventRecord(e1, st));
                    CK(cudaEventSynchronize(e1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    best = std::min(best, ms / 10);
                }
                split[which - 1] = best;
            }
            sk::nano_experts_debug_only(0);
            std::printf("T=%4d wmma split ms: up only %.3f, down only %.3f\n", T, split[0], split[1]);
        }
        sk::nano_experts_force_path(sk::kNanoPathAuto);
        const int64_t cap = sk::nano_plan_cap_groups((int64_t) T * K, EF);
        const int autop = sk::nano_experts_path_for(cap, L, I, L);
        std::printf("T=%4d timing ms/call: scalar %.3f  dp4a %.3f  wmma_small %.3f  wmma %.3f  (auto -> %s, cap_groups %lld)\n",
                    T, times[sk::kNanoPathScalar], times[sk::kNanoPathDp4a], times[sk::kNanoPathWmmaSmall], times[sk::kNanoPathWmma],
                    pname[autop], (long long) cap);
    }
    sk::nano_experts_force_path(sk::kNanoPathAuto);
    std::printf(ok ? "NANO FAST PATHS PARITY OK\n" : "NANO FAST PATHS PARITY FAIL\n");
    return ok ? 0 : 1;
}
