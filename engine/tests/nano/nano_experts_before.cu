// tests/nano/nano_experts_before.cu - the exact expert kernels as they were before the format and the row count became
// template arguments (engine commit b4732bf8e, copied verbatim): nano_bits_parity checks the engine's kernels against
// them bit for bit.  Its own file, so that it is compiled with nano_experts.cu's own options (cmake/strata_gpu_engine.cmake).
#include "strata/kernels/nano_experts.hpp"
#include "strata/nano/f32_mid.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace nano_experts_before {
using strata::kernels::kMxfp4BlockBytes;
// ---- UP's device helpers (nc_kernels.cu:61-73, 75-87, 110-119, 128-139), the non-sm_80 paths: the same bits on HIP
__device__ __forceinline__ uint16_t nx_f32_to_bf16(float x) {
    const uint32_t i = __float_as_uint(x);
    return ((i & 0x7FFFFFFFu) > 0x7F800000u) ? (uint16_t) ((i >> 16) | 64u)
                                             : (uint16_t) ((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
}
__device__ __forceinline__ float nx_bf16_to_f32(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }
__device__ __forceinline__ float nx_bf16_round(float x) { return nx_bf16_to_f32(nx_f32_to_bf16(x)); }
__device__ __forceinline__ float nx_clamped_relu2(float x, float clamp_scale, float inv_clamp) {   // inv_clamp < 0: f32_mid, no rounding before the square
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * fabsf(inv_clamp));
    if (inv_clamp > 0.0f) c = nx_bf16_round(c);
    return (c > 0.0f) ? (c * c) : 0.0f;
}
inline float nx_inv_clamp(float clamp) { return strata::nano::f32_mid() ? -1.0f / clamp : 1.0f / clamp; }
__device__ __forceinline__ float nx_e8m0(uint8_t e) {
    if (e == 0) return 0.0f;
    return __uint_as_float((uint32_t) e << 23);
}
// 2 * |E2M1| = {0,1,2,3,4,6,8,12}, sign bit 3
__device__ __forceinline__ float nx_e2m1_2x(uint32_t nib) {
    const uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    const float v = __uint2float_rn(mag);
    return __uint_as_float(__float_as_uint(v) | ((nib & 8u) << 28));
}
__device__ __forceinline__ float2 nx_bf162(uint32_t p) {
    float2 r;
    r.x = __uint_as_float((p & 0xFFFFu) << 16);
    r.y = __uint_as_float(p & 0xFFFF0000u);
    return r;
}

// One GGUF MXFP4 block (17 bytes, any alignment) -> its 32 values as 4 words of 8 nibbles in VALUE order (UP's packed
// layout: word u holds values 8u .. 8u+7, value 8u+i in bits 4i..4i+3), and the half scale.
__device__ __forceinline__ void nx_load_block(const uint8_t* __restrict__ b, uint32_t (&w)[4], float& sc_half) {
    sc_half = 0.5f * nx_e8m0(b[0]);
    uint32_t q[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        q[j] = (uint32_t) b[1 + 4 * j] | ((uint32_t) b[2 + 4 * j] << 8) | ((uint32_t) b[3 + 4 * j] << 16) |
               ((uint32_t) b[4 + 4 * j] << 24);
    // values 0..15: low nibbles of qs[0..15]; 16..31: high nibbles.  q[j] holds qs[4j..4j+3].
#pragma unroll
    for (int h = 0; h < 2; ++h) {        // h = 0: low nibbles -> words 0, 1; h = 1: high nibbles -> words 2, 3
#pragma unroll
        for (int half = 0; half < 2; ++half) {   // word 2h + half: qs[8 half .. 8 half + 7]
            const uint32_t a = q[2 * half], c = q[2 * half + 1];
            const uint32_t sa = h ? (a >> 4) : a, sc = h ? (c >> 4) : c;
            w[2 * h + half] = (sa & 0xFu) | ((sa >> 4) & 0xF0u) | ((sa >> 8) & 0xF00u) | ((sa >> 12) & 0xF000u) |
                              ((sc & 0xFu) << 16) | ((sc << 12) & 0xF00000u) | ((sc << 8) & 0xF000000u) |
                              ((sc << 4) & 0xF0000000u);
        }
    }
}

// the activations' 16 bits: bf16, or fp16 (h16, f32_mid.hpp g_act_f16)
__device__ __forceinline__ float nx_half(uint32_t b) {
    const uint16_t r = (uint16_t) b;
    half h;
    __builtin_memcpy(&h, &r, 2);
    return __half2float(h);
}
__device__ __forceinline__ float2 nx_162(uint32_t p, bool h16) { return h16 ? make_float2(nx_half(p), nx_half(p >> 16)) : nx_bf162(p); }
__device__ __forceinline__ uint16_t nx_16(float x, bool h16) {
    if (!h16) return nx_f32_to_bf16(x);
    const half h = __float2half(x > 65504.0f ? 65504.0f : x);   // a clamped ReLU^2: never negative
    uint16_t r;
    __builtin_memcpy(&r, &h, 2);
    return r;
}

#define NX_DECODE8(p, sc)                                                                         \
    const float w0 = nx_e2m1_2x(p) * sc, w1 = nx_e2m1_2x(p >> 4) * sc, w2 = nx_e2m1_2x(p >> 8) * sc,  \
                w3 = nx_e2m1_2x(p >> 12) * sc, w4 = nx_e2m1_2x(p >> 16) * sc,                     \
                w5 = nx_e2m1_2x(p >> 20) * sc, w6 = nx_e2m1_2x(p >> 24) * sc,                     \
                w7 = nx_e2m1_2x(p >> 28) * sc;
#define NX_FMA8(acc, xv)                                                                                  \
    {                                                                                                     \
        const float2 x0 = nx_162(xv.x, h16), x1 = nx_162(xv.y, h16), x2 = nx_162(xv.z, h16), x3 = nx_162(xv.w, h16);  \
        acc = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,                                 \
              fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, acc))))))));                    \
    }

// up: 16 rows a 128-thread block, 8 lanes a row (UP k_mxfp4_w1_act_grouped); a group's entries in chunks of 8
__global__ void __launch_bounds__(128) nano_up_kernel(const unsigned long long* __restrict__ grp_up,
                                                      const int32_t* __restrict__ grp_start,
                                                      const int32_t* __restrict__ n_groups,
                                                      const int32_t* __restrict__ ent_tok, const uint16_t* __restrict__ x,
                                                      uint16_t* __restrict__ inter, int n_in, int n_ff, float clamp,
                                                      float inv_clamp, bool h16) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int sub_wid = threadIdx.x >> 3, sub_lane = threadIdx.x & 7;
    const int row = blockIdx.x * 16 + sub_wid;
    const int n_blocks = n_in >> 5;
    const uint8_t* wrow = reinterpret_cast<const uint8_t*>(grp_up[g]) + (size_t) row * (size_t) n_blocks * kMxfp4BlockBytes;
    __shared__ int32_t s_toks[8];
    for (int m0 = e0; m0 < e1; m0 += 8) {
        const int cnt = min(8, e1 - m0);
        __syncthreads();
        if ((int) threadIdx.x < cnt) s_toks[threadIdx.x] = ent_tok[m0 + threadIdx.x];
        __syncthreads();
        if (row >= n_ff) continue;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int blk = sub_lane; blk < n_blocks; blk += 8) {
            uint32_t wd[4];
            float sc_half;
            nx_load_block(wrow + (size_t) blk * kMxfp4BlockBytes, wd, sc_half);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t p = wd[u];
                NX_DECODE8(p, sc_half)
                const int xoff = (blk << 2) + u;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m >= cnt) break;
                    const uint4 xv = reinterpret_cast<const uint4*>(x + (int64_t) s_toks[m] * n_in)[xoff];
                    NX_FMA8(acc[m], xv)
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
                inter[(int64_t) (m0 + m) * n_ff + row] = nx_16(nx_clamped_relu2(s, clamp, inv_clamp), h16);
        }
    }
}

// down: 4 rows a 128-thread block, 32 lanes a row (UP k_mxfp4_w2_accum_grouped), unweighted rows out
__global__ void __launch_bounds__(128) nano_down_kernel(const unsigned long long* __restrict__ grp_up,
                                                        const unsigned long long* __restrict__ grp_down, size_t down_off,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_dst,
                                                        const uint16_t* __restrict__ inter, float* __restrict__ out,
                                                        int n_ff, int n_out, bool h16) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= n_out) return;   // whole warps: no block barrier below
    const int n_blocks = n_ff >> 5;
    const uint8_t* base = grp_down ? reinterpret_cast<const uint8_t*>(grp_down[g])
                                   : reinterpret_cast<const uint8_t*>(grp_up[g]) + down_off;
    const uint8_t* wrow = base + (size_t) row * (size_t) n_blocks * kMxfp4BlockBytes;
    for (int m0 = e0; m0 < e1; m0 += 8) {
        const int cnt = min(8, e1 - m0);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int blk = lane; blk < n_blocks; blk += 32) {
            uint32_t wd[4];
            float sc_half;
            nx_load_block(wrow + (size_t) blk * kMxfp4BlockBytes, wd, sc_half);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t p = wd[u];
                NX_DECODE8(p, sc_half)
                const int xoff = (blk << 2) + u;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m >= cnt) break;
                    const uint4 xv = reinterpret_cast<const uint4*>(inter + (int64_t) (m0 + m) * n_ff)[xoff];
                    NX_FMA8(acc[m], xv)
                }
            }
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= cnt) break;
            float s = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
            if (lane == 0) out[(int64_t) ent_dst[m0 + m] * n_out + row] = s;
        }
    }
}
#undef NX_DECODE8
#undef NX_FMA8

void grouped(const unsigned long long* grp_up, const unsigned long long* grp_down, size_t down_off, const int32_t* grp_start,
                    const int32_t* n_groups, const int32_t* ent_tok, const int32_t* ent_dst, int64_t cap_groups, const uint16_t* x,
                    uint16_t* inter, float* out, int n_in, int n_ff, int n_out, float clamp, cudaStream_t s) {
    const dim3 g1((unsigned) ((n_ff + 15) / 16), (unsigned) cap_groups);
    nano_up_kernel<<<g1, 128, 0, s>>>(grp_up, grp_start, n_groups, ent_tok, x, inter, n_in, n_ff, clamp, nx_inv_clamp(clamp), strata::nano::g_act_f16);
    const dim3 g2((unsigned) ((n_out + 3) / 4), (unsigned) cap_groups);
    nano_down_kernel<<<g2, 128, 0, s>>>(grp_up, grp_down, down_off, grp_start, n_groups, ent_dst, inter, out, n_ff, n_out, strata::nano::g_act_f16);
}
}  // namespace nano_experts_before
