// src/kernels/cuda/nano_experts.cu - NemoChonk-Nano's routed experts on the GPU (WP3a).  See
// include/strata/kernels/nano_experts.hpp for the contract and the UP mapping; the GPU-resident ExpertRunner
// (include/strata/nano/expert_runner_gpu.hpp) is at the end of this file.
#include "strata/kernels/nano_experts.hpp"
#include "strata/kernels/mxfp4_by_neuron.hpp"
#include "strata/nano/expert_runner_gpu.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "strata/kernels/dp4a.hpp"
#include "strata/nano/f32_mid.hpp"
#include "lane_ops.cuh"

#include <string>
#include <type_traits>

namespace strata::kernels {
namespace {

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
__device__ __forceinline__ float2 nx_bf162(uint32_t p) {
    float2 r;
    r.x = __uint_as_float((p & 0xFFFFu) << 16);
    r.y = __uint_as_float(p & 0xFFFF0000u);
    return r;
}

typedef const STRATA_GLOBAL_MEM uint8_t* nx_bytes;   // weights: a pointer from an integer table, known to be the card's memory

#if STRATA_LANE_OPS_AMD
// One GGUF MXFP4 block (17 bytes, any alignment): its 16 code bytes and half its scale.  Values 0 .. 15 are the low nibbles of the code
// bytes, 16 .. 31 the high ones.
typedef uint32_t nx_u4a1 __attribute__((ext_vector_type(4), aligned(1)));
__device__ __forceinline__ void nx_load_block(nx_bytes b, uint32_t (&q)[4], float& sc_half) {
    sc_half = 0.5f * nx_e8m0(b[0]);
    const nx_u4a1 v = *(const STRATA_GLOBAL_MEM nx_u4a1*) (b + 1);
    q[0] = v.x; q[1] = v.y; q[2] = v.z; q[3] = v.w;
}
// 4 nibbles (one a byte) -> 4 floats 2 x E2M1: their upper two bytes from tables, a zero keeps its sign
__device__ __forceinline__ void nx_nib4_f32(uint32_t x, float* f) {
    const uint32_t idx = x & 0x07070707u;
    const uint32_t hb = __builtin_amdgcn_perm(0x41414040u, 0x40403F00u, idx) | ((x & 0x08080808u) << 4);
    const uint32_t lb = __builtin_amdgcn_perm(0x4000C080u, 0x40008000u, idx);
    f[0] = __uint_as_float(__builtin_amdgcn_perm(hb, lb, 0x04000C0Cu));
    f[1] = __uint_as_float(__builtin_amdgcn_perm(hb, lb, 0x05010C0Cu));
    f[2] = __uint_as_float(__builtin_amdgcn_perm(hb, lb, 0x06020C0Cu));
    f[3] = __uint_as_float(__builtin_amdgcn_perm(hb, lb, 0x07030C0Cu));
}
// the block's values 8 u .. 8 u + 7
__device__ __forceinline__ void nx_decode8(const uint32_t (&q)[4], int u, float (&w)[8]) {
    const uint32_t a = q[2 * (u & 1)], b = q[2 * (u & 1) + 1];
    nx_nib4_f32(u >= 2 ? (a >> 4) & 0x0F0F0F0Fu : a & 0x0F0F0F0Fu, w);
    nx_nib4_f32(u >= 2 ? (b >> 4) & 0x0F0F0F0Fu : b & 0x0F0F0F0Fu, w + 4);
}
#else
// 2 * |E2M1| = {0,1,2,3,4,6,8,12}, sign bit 3
__device__ __forceinline__ float nx_e2m1_2x(uint32_t nib) {
    const uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    const float v = __uint2float_rn(mag);
    return __uint_as_float(__float_as_uint(v) | ((nib & 8u) << 28));
}
// One GGUF MXFP4 block (17 bytes, any alignment) -> its 32 values as 4 words of 8 nibbles in VALUE order (UP's packed
// layout: word u holds values 8u .. 8u+7, value 8u+i in bits 4i..4i+3), and the half scale.
__device__ __forceinline__ void nx_load_block(nx_bytes b, uint32_t (&w)[4], float& sc_half) {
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
__device__ __forceinline__ void nx_decode8(const uint32_t (&w4)[4], int u, float (&w)[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = nx_e2m1_2x(w4[u] >> (4 * i));
}
#endif

// Q2_0 (GGUF 42): 64 values in 18 bytes, the fp16 d and 16 code bytes, value j = ((codes >> 2 j) & 3) - 1 times d
constexpr size_t kQ2BlockBytes = 18;
// 4 codes (8 bits) -> one a byte
__device__ __forceinline__ uint32_t nx_q2_spread(uint32_t c) {
    c = (c | (c << 12)) & 0x000F000Fu;
    return (c | (c << 6)) & 0x03030303u;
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
    const half h = __float2half(lanes::clamp_half(x));
    uint16_t r;
    __builtin_memcpy(&r, &h, 2);
    return r;
}

#define NX_DECODE8(q, u, sc)                                                                      \
    float c8[8];                                                                                  \
    nx_decode8(q, u, c8);                                                                         \
    const float w0 = c8[0] * sc, w1 = c8[1] * sc, w2 = c8[2] * sc, w3 = c8[3] * sc, w4 = c8[4] * sc,  \
                w5 = c8[5] * sc, w6 = c8[6] * sc, w7 = c8[7] * sc;
#define NX_FMA8(acc, xv)                                                                                  \
    {                                                                                                     \
        const float2 x0 = nx_162(xv.x, h16), x1 = nx_162(xv.y, h16), x2 = nx_162(xv.z, h16), x3 = nx_162(xv.w, h16);  \
        acc = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,                                 \
              fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, acc))))))));                    \
    }

// 8 activations (4 words) times 8 Q2_0 codes without their d, added to t.  fp16 activations on gfx12: pairs, each product exact.
#if STRATA_LANE_OPS_AMD && defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define NX_Q2_DOT2 1
typedef _Float16 nx_h2 __attribute__((ext_vector_type(2)));
#endif
struct nx_q2w { uint32_t p[4]; };   // 8 weights -1, 0, 1, 2 as fp16 pairs (NX_Q2_DOT2 with fp16 activations), else p[0] = the 16 code bits
template <bool H16>
__device__ __forceinline__ nx_q2w nx_q2_weights(uint32_t c16) {
    nx_q2w w;
#if defined(NX_Q2_DOT2)
    if constexpr (H16) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t hb = __builtin_amdgcn_perm(0u, 0x403C00BCu, nx_q2_spread((c16 >> (8 * h)) & 0xFFu));   // the upper bytes; the lower ones are 0
            w.p[2 * h] = __builtin_amdgcn_perm(hb, 0u, 0x05010400u);
            w.p[2 * h + 1] = __builtin_amdgcn_perm(hb, 0u, 0x07030602u);
        }
        return w;
    }
#endif
    w.p[0] = c16;
    return w;
}
template <bool H16>
__device__ __forceinline__ float nx_q2_dot8(const nx_q2w& w, uint4 xv, float t) {
    const uint32_t x[4] = {xv.x, xv.y, xv.z, xv.w};
#if defined(NX_Q2_DOT2)
    if constexpr (H16) {
#pragma unroll
        for (int j = 0; j < 4; ++j) t = __builtin_amdgcn_fdot2(__builtin_bit_cast(nx_h2, w.p[j]), __builtin_bit_cast(nx_h2, x[j]), t, false);
        return t;
    }
#endif
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 v = nx_162(x[j], H16);
        t = fmaf((float) ((int) ((w.p[0] >> (4 * j)) & 3u) - 1), v.x, t);
        t = fmaf((float) ((int) ((w.p[0] >> (4 * j + 2)) & 3u) - 1), v.y, t);
    }
    return t;
}

// nx_row_dot for a Q2_0 row: n_blocks counts halves of 32 values here too, so a lane has the values it has in an MXFP4 row.  A half is
// summed without its d, which is applied once.
template <bool H16, int R, int LANES>
__device__ __forceinline__ void nx_row_dot_q2(nx_bytes wrow, const uint4* const* xr, int lane, int n_blocks, float* acc) {
    constexpr int A = R <= 2 ? 4 : 1;   // the words requested together, as in nx_row_dot
    for (int blk = lane; blk < n_blocks; blk += LANES) {
        uint4 xs[R][A];
        if constexpr (A == 4) {
#pragma unroll
            for (int m = 0; m < R; ++m) {
                const uint4* x = xr[m] + (unsigned) (blk << 2);
#pragma unroll
                for (int u = 0; u < 4; ++u) xs[m][u] = x[u];
            }
        }
        const STRATA_GLOBAL_MEM uint16_t* b = (const STRATA_GLOBAL_MEM uint16_t*) (wrow + (size_t) (blk >> 1) * kQ2BlockBytes);
        const uint32_t db = b[0];
        uint32_t c[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) c[u] = b[1 + 4 * (blk & 1) + u];
        float t[R];
#pragma unroll
        for (int m = 0; m < R; ++m) t[m] = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if constexpr (A == 1) {
#if STRATA_LANE_OPS_AMD
                asm volatile("" ::: "memory");   // see nx_row_dot
#endif
#pragma unroll
                for (int m = 0; m < R; ++m) xs[m][0] = xr[m][(blk << 2) + u];
            }
            const nx_q2w w = nx_q2_weights<H16>(c[u]);
#pragma unroll
            for (int m = 0; m < R; ++m) t[m] = nx_q2_dot8<H16>(w, xs[m][A == 4 ? u : 0], t[m]);
        }
        const float d = nx_half(db);
#pragma unroll
        for (int m = 0; m < R; ++m) acc[m] = fmaf(d, t[m], acc[m]);
    }
}

// Lane `lane`'s part of one weight row times R activation rows (acc[m] += w . xr[m]): the row's blocks lane, lane + LANES, ..
// The number format and R are template arguments: neither is tested in the inner loop.  A block's activations are requested before the
// first of them is waited for: all of them for R <= 2 (nearly every group of a decode window), a word's R rows for more (registers).
// The products and the order of the fused adds are the same for every R.
template <bool H16, int R, int LANES>
__device__ __forceinline__ void nx_row_dot(nx_bytes wrow, const uint4* const* xr, int lane, int n_blocks, float* acc) {
    constexpr bool h16 = H16;
    constexpr int A = R <= 2 ? 4 : 1;   // the words requested together
    for (int blk = lane; blk < n_blocks; blk += LANES) {
        uint4 xs[R][A];
        if constexpr (A == 4) {
#pragma unroll
            for (int m = 0; m < R; ++m) {
                const uint4* x = xr[m] + (unsigned) (blk << 2);
#pragma unroll
                for (int u = 0; u < 4; ++u) xs[m][u] = x[u];
            }
        }
        uint32_t wd[4];
        float sc_half;
        nx_load_block(wrow + (size_t) blk * kMxfp4BlockBytes, wd, sc_half);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if constexpr (A == 1) {
                asm volatile("" ::: "memory");   // the scheduler would request the next words too: more registers than 12 waves have
#pragma unroll
                for (int m = 0; m < R; ++m) xs[m][0] = xr[m][(blk << 2) + u];
            }
            NX_DECODE8(wd, u, sc_half)
#pragma unroll
            for (int m = 0; m < R; ++m) NX_FMA8(acc[m], xs[m][A == 4 ? u : 0])
        }
    }
}
// One weight row times a chunk of cnt <= 8 activation rows (row(m)), 2 O lanes a row: store(m, sum) in one lane for each m.  Every size is
// its own code: no test of cnt in the loop, and no registers for rows that are not there.
template <bool H16, int R, int O, bool Q2 = false, typename Row, typename Store>
__device__ __forceinline__ void nx_chunk(nx_bytes wrow, int cnt, int lane, int n_blocks, Row&& row, Store&& store) {
    if constexpr (R < 8) {
        if (cnt != R) { nx_chunk<H16, R + 1, O, Q2>(wrow, cnt, lane, n_blocks, row, store); return; }
    }
    constexpr int P = lanes::pow2_ceil(R), SH = lanes::tshift<P, 2 * O>();
    const uint4* xr[R];
#pragma unroll
    for (int m = 0; m < R; ++m) xr[m] = reinterpret_cast<const uint4*>(row(m));
    float acc[P] = {};
    if constexpr (Q2) nx_row_dot_q2<H16, R, 2 * O>(wrow, xr, lane, n_blocks, acc);
    else nx_row_dot<H16, R, 2 * O>(wrow, xr, lane, n_blocks, acc);
    const float s = lanes::tsum<P, O>(acc, lane);   // P sums at once
    if ((lane & ((1 << SH) - 1)) == 0 && (lane >> SH) < R) store(lane >> SH, s);
}

template <bool Q2>
__device__ __forceinline__ size_t nx_row_bytes(int n_blocks) { return Q2 ? (size_t) (n_blocks >> 1) * kQ2BlockBytes : (size_t) n_blocks * kMxfp4BlockBytes; }

// up: 16 rows a 128-thread block, 8 lanes a row (UP k_mxfp4_w1_act_grouped); a group's entries in chunks of 8.  Q2: Q2_0 rows
template <bool H16, bool Q2 = false>
__global__ void __launch_bounds__(128) nano_up_kernel(const unsigned long long* __restrict__ grp_up,
                                                      const int32_t* __restrict__ grp_start,
                                                      const int32_t* __restrict__ n_groups,
                                                      const int32_t* __restrict__ ent_tok, const uint16_t* __restrict__ x,
                                                      uint16_t* __restrict__ inter, int n_in, int n_ff, float clamp,
                                                      float inv_clamp) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int sub_wid = threadIdx.x >> 3, sub_lane = threadIdx.x & 7;
    const int row = blockIdx.x * 16 + sub_wid;
    if (row >= n_ff) return;   // whole groups of 8 lanes: no block barrier below
    const int n_blocks = n_in >> 5;
    const nx_bytes wrow = (nx_bytes) grp_up[g] + (size_t) row * nx_row_bytes<Q2>(n_blocks);
    for (int m0 = e0; m0 < e1; m0 += 8) {
        const int cnt = min(8, e1 - m0);
        nx_chunk<H16, 1, 4, Q2>(wrow, cnt, sub_lane, n_blocks, [&](int m) { return x + (int64_t) ent_tok[m0 + m] * n_in; }, [&](int m, float s) {
            inter[(int64_t) (m0 + m) * n_ff + row] = nx_16(nx_clamped_relu2(s, clamp, inv_clamp), H16);
        });
    }
}

// down: 4 rows a 128-thread block, 32 lanes a row (UP k_mxfp4_w2_accum_grouped), unweighted rows out
template <bool H16, bool Q2 = false>
__global__ void __launch_bounds__(128) nano_down_kernel(const unsigned long long* __restrict__ grp_up,
                                                        const unsigned long long* __restrict__ grp_down, size_t down_off,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_dst,
                                                        const uint16_t* __restrict__ inter, float* __restrict__ out,
                                                        int n_ff, int n_out) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= n_out) return;   // whole warps: no block barrier below
    const int n_blocks = n_ff >> 5;
    const nx_bytes base = grp_down ? (nx_bytes) grp_down[g] : (nx_bytes) grp_up[g] + down_off;
    const nx_bytes wrow = base + (size_t) row * nx_row_bytes<Q2>(n_blocks);
    for (int m0 = e0; m0 < e1; m0 += 8) {
        const int cnt = min(8, e1 - m0);
        nx_chunk<H16, 1, 16, Q2>(wrow, cnt, lane, n_blocks, [&](int m) { return inter + (int64_t) (m0 + m) * n_ff; },
                          [&](int m, float s) { out[(int64_t) ent_dst[m0 + m] * n_out + row] = s; });
    }
}
#undef NX_DECODE8
#undef NX_FMA8

#if STRATA_LANE_OPS_AMD
// ---- down with the weights by neuron (mxfp4_by_neuron.hpp) for groups of few entries: 128 rows a 128-thread block, 32 a wave.  A lane has
// the 32-value blocks it has in nano_down_kernel (lane, lane + 32, ..) and walks them in that kernel's order, for its wave's rows at once
// and only over the values that are not 0 in every entry: a product with 0 changes no sum, so with finite weights the bits are the same
// (only a sum that underflowed to -0 would keep that sign).
constexpr int kNvStrides = 8;   // blocks a lane, at most (n_ff / 1024)
constexpr int kNvAhead = 8;     // columns requested together

// bit p: value p ^ 7 of 8 is not 0 (NaN and infinity are not, -0 is), so rising bits are the values 7 .. 0
__device__ __forceinline__ uint32_t nx_nonzero8(uint4 v) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    uint32_t r = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t t = (w[j] & 0x7FFF7FFFu) + 0x7FFF7FFFu;   // bits 15 and 31
        r |= (((t >> 14) & 2u) | (t >> 31)) << (6 - 2 * j);
    }
    return r;
}

// A chunk of cnt <= 8 entries (activation rows x0 + m * n_ff) times the rows row0 .. row0 + 31 of each of the block's waves.  A wave holds
// 64 sums at most: 32 rows at once for 1 and 2 entries, else 2 or 4 passes of 16 or 8 rows.
template <bool H16, int R>
__device__ __forceinline__ void nx_neuron_chunk(nx_bytes base, int cnt, const uint16_t* x0, const int32_t* dst, float* out,
                                                uint32_t (*s_act)[32], int wid, int lane, int row0, int n_ff, int n_out) {
    if constexpr (R < 8) {
        if (cnt != R) { nx_neuron_chunk<H16, R + 1>(base, cnt, x0, dst, out, s_act, wid, lane, row0, n_ff, n_out); return; }
    }
    const int nq = n_ff >> 10;
    lanes::lds_barrier();   // the chunk before has read its masks
    for (int q = wid; q < nq; q += 4) {   // the block's lanes share the search
        uint4 v[R][4];
#pragma unroll
        for (int m = 0; m < R; ++m) {
            const uint4* x = reinterpret_cast<const uint4*>(x0 + (int64_t) m * n_ff + (q * 32 + lane) * 32);
#pragma unroll
            for (int u = 0; u < 4; ++u) v[m][u] = x[u];
        }
        uint32_t act = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint4 o = v[0][u];
#pragma unroll
            for (int m = 1; m < R; ++m) { o.x |= v[m][u].x; o.y |= v[m][u].y; o.z |= v[m][u].z; o.w |= v[m][u].w; }
            act |= nx_nonzero8(o) << (8 * u);
        }
        s_act[q][lane] = act;
    }
    lanes::lds_barrier();

    constexpr int RW = R <= 2 ? 32 : R <= 4 ? 16 : 8, G = RW * lanes::pow2_ceil(R) / 32;
    constexpr int CW = RW == 8 ? 2 : 4;   // words of a column a pass reads
    const size_t block_bytes = mxfp4_neuron_block_bytes(n_out);
    for (int first = 0; first < 32; first += RW) {   // the pass's first row
        const int sh = (first >> 4) * 4, word0 = (first & 15) >> 2;
        float acc[32 * G];
#pragma unroll
        for (int i = 0; i < 32 * G; ++i) acc[i] = 0.0f;
        for (int q = 0; q < nq; ++q) {
            uint32_t act = s_act[q][lane];
            if (act == 0) continue;
            const int b = q * 32 + lane;
            const nx_bytes blk = base + (size_t) b * block_bytes;
            const uint16_t* x = x0 + b * 32;
            const nx_bytes codes = blk + mxfp4_neuron_col_offset(n_out, 0) + (row0 >> 1) + 4 * word0;
            const int col_bytes = (int) mxfp4_neuron_col_bytes(n_out);
            uint32_t se[RW / 4], cw[kNvAhead][CW], xw[kNvAhead][R];
            int n = 0;
            auto load = [&]() {
                n = __builtin_popcount(act);
                int k = 0;
#pragma unroll
                for (int a = 0; a < kNvAhead; ++a) {
                    k = act != 0 ? __builtin_ctz(act) ^ 7 : k;   // none left: the last one again, not used
                    act &= act - 1;
#pragma unroll
                    for (int i = 0; i < CW; ++i) cw[a][i] = *(const STRATA_GLOBAL_MEM uint32_t*) (codes + k * col_bytes + 4 * i);
#pragma unroll
                    for (int m = 0; m < R; ++m) xw[a][m] = x[(int64_t) m * n_ff + k];
                }
            };
#pragma unroll
            for (int i = 0; i < RW / 4; ++i) se[i] = *(const STRATA_GLOBAL_MEM uint32_t*) (blk + row0 + first + 4 * i);
            load();
            float sc[RW];
#pragma unroll
            for (int i = 0; i < RW; ++i) sc[i] = 0.5f * nx_e8m0((uint8_t) (se[i >> 2] >> (8 * (i & 3))));
            for (;;) {
#pragma unroll
                for (int a = 0; a < kNvAhead; ++a) {
                    if (a >= n) continue;
                    float xv[R];
#pragma unroll
                    for (int m = 0; m < R; ++m) xv[m] = H16 ? nx_half(xw[a][m]) : nx_bf16_to_f32((uint16_t) xw[a][m]);
#pragma unroll
                    for (int i = 0; i < RW / 4; ++i) {
                        float f[4];
                        nx_nib4_f32((cw[a][i & (CW - 1)] >> (RW == 32 ? (i >> 2) * 4 : sh)) & 0x0F0F0F0Fu, f);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float w = f[j] * sc[4 * i + j];
#pragma unroll
                            for (int m = 0; m < R; ++m) acc[m * RW + 4 * i + j] = fmaf(w, xv[m], acc[m * RW + 4 * i + j]);
                        }
                    }
                }
                if (act == 0) break;
                load();
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float s = lanes::tsum<32>(acc + 32 * g, lane);   // 32 sums at once, lane i has the i-th
            const int m = (32 * g + lane) / RW, r = (32 * g + lane) % RW;
            if (m < R) out[(int64_t) dst[m] * n_out + row0 + first + r] = s;
        }
    }
}

template <bool H16>
__global__ void __launch_bounds__(128) nano_down_neuron_kernel(const unsigned long long* __restrict__ grp_down, size_t down_off,
                                                               const int32_t* __restrict__ grp_start,
                                                               const int32_t* __restrict__ n_groups,
                                                               const int32_t* __restrict__ ent_dst,
                                                               const uint16_t* __restrict__ inter, float* __restrict__ out,
                                                               int n_ff, int n_out) {
    __shared__ uint32_t s_act[kNvStrides][32];   // of a lane's blocks: the values that are not 0 in every entry (nx_nonzero8's order)
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, row0 = (int) blockIdx.x * 128 + wid * 32;
    for (int m0 = e0; m0 < e1; m0 += 8)
        nx_neuron_chunk<H16, 1>((nx_bytes) grp_down[g] + down_off, min(8, e1 - m0), inter + (int64_t) m0 * n_ff, ent_dst + m0, out, s_act, wid, lane, row0,
                                n_ff, n_out);
}
#endif

// ---- the fast paths (HIP, gfx12): WMMA (bf16 x bf16 -> f32 matrix cores) and dp4a (int8 dot products) ---------------
// Shared structure: a block = NW warps x 16 weight rows (NR = 16 NW rows of the output), blockIdx.y = a group.  The K axis
// runs in slices of 256 values: of the slice's MXFP4 blocks of the NR rows (8 a row) the 16 code bytes go to LDS as they are,
// the scale as a byte apart from them, the entries' activation slice next to both; each lane then reads its row's block as
// one 64-bit word qs[8h .. 8h+7] (h = lane / 16) + the scale.  A block's rows lie next to each other: a wave reads every bank once.  Value 8h + j of the block is the low nibble of qs[8h + j],
// value 16 + 8h + j its high nibble, so one lane's 8 bytes feed both 16-wide k tiles of the block.
//
// WMMA: the weights are decoded WITHOUT their scale to bf16 (2 x E2M1 = 0, +-1 .. +-12: exact), the activations stay
// bf16 (exact), so every product is exact and the matrix core sums them in f32; a 32-value block's two tiles give
// t[16 entries x 16 rows], then acc = fma(t, scale / 2, acc) per block.  Only the summation order differs from the
// scalar path.  gfx12 fragments (wave32): lane l holds A row / B column l % 16 with k = 8 (l / 16) .. +7, C element
// i = A row 8 (l / 16) + i.  GT > 1: adjacent groups with the same weights (one expert's groups of <= 8) are merged
// into one tile of up to 16 MF entries, so an expert's weights are read once per tile instead of once per group.
//
// dp4a: the activation slice is quantized per 32 values to two int8 planes (q = round(x * 32512 / max|x|),
// q = 256 hi + lo, about 16-bit accurate: below the bf16 rounding of the result), the weights to int8 2 x E2M1, and
// four sudot4 per plane give a block's integer dot product, scaled by (w scale / 2) * (x max / 32512).
#if defined(__HIPCC__)
#define NX_FAST_PATHS 1
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define NX_GFX12 1
#endif

constexpr int kKs = 256;                    // K values a slice
constexpr int kBs = kKs / 32;               // blocks of a row's slice
constexpr int kXs = kKs + 8;                // bf16 a staged activation row (WMMA), padded against bank conflicts

typedef short nx_bf8 __attribute__((ext_vector_type(8)));
typedef float nx_f8 __attribute__((ext_vector_type(8)));

// 4 nibbles (one a byte, values 0..15) -> 4 bf16 of 2 x E2M1 (two words, value order)
__device__ __forceinline__ void nx_nib4_bf16(uint32_t x, uint32_t& p0, uint32_t& p1) {
    const uint32_t idx = x & 0x07070707u;
    const uint32_t hb = __builtin_amdgcn_perm(0x41414040u, 0x40403F00u, idx) | ((x & 0x08080808u) << 4);
    const uint32_t lb = __builtin_amdgcn_perm(0x4000C080u, 0x40008000u, idx);
    p0 = __builtin_amdgcn_perm(hb, lb, 0x05010400u);
    p1 = __builtin_amdgcn_perm(hb, lb, 0x07030602u);
}
template <bool H16>
__device__ __forceinline__ void nx_nib4_16(uint32_t x, uint32_t& p0, uint32_t& p1) {   // the same values as fp16: their lower byte is 0
    if constexpr (!H16) { nx_nib4_bf16(x, p0, p1); return; }
    const uint32_t hb = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, x & 0x07070707u) | ((x & 0x08080808u) << 4);
    p0 = __builtin_amdgcn_perm(hb, 0u, 0x05010400u);
    p1 = __builtin_amdgcn_perm(hb, 0u, 0x07030602u);
}
// half an e8m0 scale as the exponent byte of an F32: 0 for a zero or a flushed denormal, 255 stays an infinity (0.5f * nx_e8m0)
__device__ __forceinline__ uint32_t nx_half_e8(uint32_t e) { return e == 255u ? 255u : e > 1u ? e - 1u : 0u; }
// the same for four, one a byte: 1 less where a byte is neither 0 nor 255
__device__ __forceinline__ uint32_t nx_half_e8x4(uint32_t w) {
    const uint32_t some = ((w & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | w, not_all = ((~w & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | ~w;
    return w - ((some & not_all & 0x80808080u) >> 7);
}
#if defined(NX_GFX12)
typedef _Float16 nx_h8 __attribute__((ext_vector_type(8)));
template <bool H16>
__device__ __forceinline__ nx_f8 nx_mm(nx_bf8 a, nx_bf8 b, nx_f8 c) {
    if constexpr (H16) return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(nx_h8, a), __builtin_bit_cast(nx_h8, b), c);
    else return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
#endif
// 4 nibbles (one a byte) -> 4 int8 of 2 x E2M1
__device__ __forceinline__ uint32_t nx_nib4_i8(uint32_t x) {
    const uint32_t idx = x & 0x07070707u;
    const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, idx);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, idx);
    const uint32_t m = ((x >> 3) & 0x01010101u) * 0xFFu;
    return (pos & ~m) | (neg & m);
}

// MODE 0 = WMMA, 1 = dp4a.  UP: A rows = x[ent_idx[e]] (K = n_in), out = inter[e] (bf16, ClampedReLU2); else A rows =
// inter[e] (K = n_ff), out = out[ent_idx[e]] (f32, unweighted).  MR = entries a pass (WMMA: 16 MF; dp4a: 8).
// BYN: the weights by neuron (mxfp4_by_neuron.hpp).  Only the staging differs: a wave loads one block's 32 columns, 128 rows each (64 bytes),
// and turns them into the row blocks' 16 code bytes, so the tiles, the scales and the order of the sums are the same.
// Q2: Q2_0 rows.  Again only the staging differs: a half block's 32 codes become the 16 code bytes of an MXFP4 block (-1, 0, 1 and 2 are among its
// values), and the scale is the block's d.
template <int MODE, bool UP, int NW, int MF, int GT, int NTN, int RC, bool H16, bool BYN = false, bool Q2 = false>
__global__ void __launch_bounds__(NW * 32) nano_fast_kernel(const unsigned long long* __restrict__ grp_up,
                                                             const unsigned long long* __restrict__ grp_down, size_t down_off,
                                                             const int32_t* __restrict__ grp_start,
                                                             const int32_t* __restrict__ n_groups,
                                                             const int32_t* __restrict__ ent_idx,
                                                             const uint16_t* __restrict__ A, uint16_t* __restrict__ inter_out,
                                                             float* __restrict__ out, int K, int N, float clamp,
                                                             float inv_clamp) {
#if defined(NX_GFX12)
    constexpr int NT = NW * 32, NR = NW * 16 * NTN;
    constexpr int MR = MODE == 0 ? 16 * MF : 8;
    constexpr int WPT = NR * kBs / NT;            // weight blocks a thread stages per slice
    constexpr int XPT = (MR * (kKs / 8) + NT - 1) / NT;  // 16-byte activation chunks a thread stages per slice
    static_assert(NR * kBs % NT == 0, "whole passes over the slice's blocks");
    static_assert(MODE == 0 || (MR * (kKs / 8)) % NT == 0, "dp4a staging: whole 4-thread blocks a pass");
    static_assert(!BYN || (!UP && NR == 128 && NT == 32 * kBs), "by neuron: a wave a block of the slice, 128 rows");
    __shared__ __align__(16) uint4 s_w[kBs][NR + (BYN ? 5 : 1)];     // + 1: the staging threads' 8 blocks of a row in different banks too
    static_assert(!Q2 || (MODE == 0 && !BYN), "Q2_0: rows on the matrix cores");
    using nx_we = std::conditional_t<Q2, uint16_t, uint8_t>;   // Q2_0: d as it is, fp16
    __shared__ __align__(BYN ? 4 : sizeof(nx_we)) nx_we s_we[kBs][NR];
    // WMMA: bf16 rows [MR][kXs]; dp4a: hi plane [MR][kKs], lo plane [MR][kKs] (int8), scales [MR][8]
    constexpr int kXBytes = MODE == 0 ? MR * kXs * 2 : 2 * MR * kKs;
    __shared__ __align__(16) uint8_t s_x[kXBytes];
    __shared__ float s_xsc[MODE == 0 ? 1 : MR * (kKs / 32)];
    // WMMA up: the bf16 output tile [MR][NR + 8], written to inter as 16-byte rows
    constexpr int kOs = NR + 8;
    __shared__ __align__(16) uint16_t s_o[(MODE == 0 && UP) ? MR * kOs : 8];

    const int g = blockIdx.y;
    const int ng = *n_groups;
    if (g >= ng) return;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, n = lane & 15, h = lane >> 4;
    auto wptr = [&](int i) -> unsigned long long {
        if (UP) return grp_up[i];
        return grp_down ? grp_down[i] : grp_up[i] + down_off;
    };
    const unsigned long long wp = wptr(g);
    int last = g;
    if (GT > 1) {
        // the position of g in its run of groups with the same weights: a tile starts every GT groups of the run
        int p = 0;
        for (int base = 0;; base += 32) {
            const int i = g - 1 - base - lane;
            const bool same = i >= 0 && wptr(i) == wp;
            const unsigned long long ns = __ballot(!same);
            if (ns) { p = base + __ffsll((long long) ns) - 1; break; }
        }
        if (p % GT) return;   // the whole block: every warp computes the same p
        for (int j = 1; j < GT && g + j < ng && wptr(g + j) == wp; ++j) last = g + j;
    }
    const int e0 = grp_start[g], e1 = grp_start[last + 1];
    const nx_bytes wbase = (nx_bytes) wp;
    const size_t row_bytes = nx_row_bytes<Q2>(K >> 5);

    nx_u4a1 wreg[WPT];
    uint32_t we[WPT];
    typedef uint32_t nx_u4 __attribute__((ext_vector_type(4)));
    nx_u4 xreg[XPT];   // a plain vector: HIP's uint4 is a class, and the compiler of ROCm 10.2.0 keeps an array of it in scratch or shared memory
    int xrow[XPT];   // the activation row of each staged chunk (-1: padding), set once a pass: no index load in the K loop
    // by neuron: the thread's columns are 8 u + col8 of block w, its rows 32 row32 .. + 31 of the 128.  The rows of a row32 are staged a few
    // banks further on (skew, in words), so that a wave's 32 stores of one word go to 32 banks
    const int col8 = lane >> 2, row32 = lane & 3;
    auto skew = [](int r32) { return 2 * (r32 & 1) + 16 * (r32 >> 1); };
    auto load_slice = [&](int ks, int row0) {
        if constexpr (BYN) {
            const nx_bytes blk = wbase + (size_t) ((ks >> 5) + w) * mxfp4_neuron_block_bytes(N);
            we[0] = *(const STRATA_GLOBAL_MEM uint32_t*) (blk + row0 + 4 * lane);   // 4 rows' scales
#pragma unroll
            for (int u = 0; u < 4; ++u)
                wreg[u] = *(const STRATA_GLOBAL_MEM nx_u4a1*) (blk + mxfp4_neuron_col_offset(N, 8 * u + col8) + (row0 >> 1) + 16 * row32);
        }
#pragma unroll
        for (int u = 0; u < (BYN ? 0 : WPT); ++u) {
            const int i = threadIdx.x + u * NT, r = i >> 3, c = i & 7;
            if constexpr (Q2) {
                const STRATA_GLOBAL_MEM uint16_t* b = (const STRATA_GLOBAL_MEM uint16_t*) (wbase + (size_t) (row0 + r) * row_bytes + (size_t) ((ks >> 6) + (c >> 1)) * kQ2BlockBytes);
                we[u] = b[0];
                typedef uint32_t u2a2 __attribute__((ext_vector_type(2), aligned(2)));
                const u2a2 v = *(const STRATA_GLOBAL_MEM u2a2*) (b + 1 + 4 * (c & 1));
                wreg[u].x = v.x;
                wreg[u].y = v.y;
                continue;
            }
            const nx_bytes src = wbase + (size_t) (row0 + r) * row_bytes + (size_t) ((ks >> 5) + c) * kMxfp4BlockBytes;
            we[u] = src[0];
            wreg[u] = *(const STRATA_GLOBAL_MEM nx_u4a1*) (src + 1);
        }
#pragma unroll
        for (int u = 0; u < XPT; ++u) {
            const int i = threadIdx.x + u * NT;
            const int c = i & 31;
            nx_u4 v = {0, 0, 0, 0};
            if (xrow[u] >= 0) v = *reinterpret_cast<const nx_u4*>(A + (int64_t) xrow[u] * K + ks + c * 8);
            xreg[u] = v;
        }
    };
    auto store_slice = [&]() {
        if constexpr (BYN) {
            // 4 x 4 bytes are turned between the lanes of 4 neighbouring columns: lane j of them ends with 4 columns of the rows 4 m + j
            const uint32_t sel1 = (col8 & 1) ? 0x03070105u : 0x06020400u, sel2 = (col8 & 2) ? 0x03020706u : 0x05040100u;
            uint32_t* d = reinterpret_cast<uint32_t*>(&s_w[w][0]) + 128 * row32 + skew(row32) + 4 * (col8 & 3) + (col8 >> 2);
#pragma unroll
            for (int u = 0; u < 2; ++u) {   // code bytes 8 u + col8 of a row block: columns 8 u + col8 (low nibble) and 16 further (high)
                const uint32_t a[4] = {wreg[u].x, wreg[u].y, wreg[u].z, wreg[u].w}, b[4] = {wreg[u + 2].x, wreg[u + 2].y, wreg[u + 2].z, wreg[u + 2].w};
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const uint32_t p[2] = {(a[m] & 0x0F0F0F0Fu) | ((b[m] & 0x0F0F0F0Fu) << 4), ((a[m] >> 4) & 0x0F0F0F0Fu) | (b[m] & 0xF0F0F0F0u)};
#pragma unroll
                    for (int h16 = 0; h16 < 2; ++h16) {   // rows 32 row32 + 16 h16 + 4 m ..
                        const uint32_t t = __builtin_amdgcn_perm(lanes::lane_xor<4>(p[h16]), p[h16], sel1);
                        d[64 * h16 + 16 * m + 2 * u] = __builtin_amdgcn_perm(lanes::lane_xor<8>(t), t, sel2);
                    }
                }
            }
            reinterpret_cast<uint32_t*>(&s_we[w][0])[lane] = nx_half_e8x4(we[0]);
        }
#pragma unroll
        for (int u = 0; u < (BYN ? 0 : WPT); ++u) {
            const int i = threadIdx.x + u * NT, r = i >> 3, c = i & 7;
            if constexpr (Q2) {
                uint32_t q[4];
#pragma unroll
                for (int k = 0; k < 4; ++k)   // code byte 4 k + b: value 4 k + b in its low nibble, 16 further in the high one
                    q[k] = __builtin_amdgcn_perm(0u, 0x0402000Au, nx_q2_spread((wreg[u].x >> (8 * k)) & 0xFFu)) |
                           (__builtin_amdgcn_perm(0u, 0x0402000Au, nx_q2_spread((wreg[u].y >> (8 * k)) & 0xFFu)) << 4);
                s_w[c][r] = make_uint4(q[0], q[1], q[2], q[3]);
                s_we[c][r] = (nx_we) we[u];
                continue;
            }
            s_w[c][r] = make_uint4(wreg[u].x, wreg[u].y, wreg[u].z, wreg[u].w);
            s_we[c][r] = (uint8_t) nx_half_e8(we[u]);
        }
#pragma unroll
        for (int u = 0; u < XPT; ++u) {
            const int i = threadIdx.x + u * NT;
            const int r = i >> 5, c = i & 31;
            if (MODE == 0) {
                if (r < MR) *reinterpret_cast<nx_u4*>(s_x + (r * kXs + c * 8) * 2) = xreg[u];
            } else {
                // 4 consecutive threads = one 32-value block
                const uint32_t uu[4] = {xreg[u].x, xreg[u].y, xreg[u].z, xreg[u].w};
                float f[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 p = nx_162(uu[j], H16);
                    f[2 * j] = p.x;
                    f[2 * j + 1] = p.y;
                }
                float mx = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(f[j]));
                mx = fmaxf(mx, lanes::lane_xor<1>(mx));
                mx = fmaxf(mx, lanes::lane_xor<2>(mx));
                const float inv = mx > 0.0f ? 32512.0f / mx : 0.0f;
                uint32_t hi[2] = {0, 0}, lo[2] = {0, 0};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int q = __float2int_rn(f[j] * inv);
                    q = max(-32512, min(32512, q));
                    const int qh = (q + 128) >> 8, ql = q - qh * 256;
                    hi[j >> 2] |= (uint32_t) (qh & 255) << (8 * (j & 3));
                    lo[j >> 2] |= (uint32_t) (ql & 255) << (8 * (j & 3));
                }
                *reinterpret_cast<uint2*>(s_x + r * kKs + c * 8) = make_uint2(hi[0], hi[1]);
                *reinterpret_cast<uint2*>(s_x + MR * kKs + r * kKs + c * 8) = make_uint2(lo[0], lo[1]);
                if ((c & 3) == 0) s_xsc[r * (kKs / 32) + (c >> 2)] = mx * (1.0f / 32512.0f);
            }
        }
    };

    for (int m0 = e0; m0 < e1; m0 += MR) {
        const int cnt = min(MR, e1 - m0);
        nx_f8 acc[MODE == 0 ? MF : 1][NTN];
        float dacc[MODE == 0 ? 1 : MR][NTN];
#pragma unroll
        for (int j = 0; j < NTN; ++j) {
#pragma unroll
            for (int f = 0; f < (MODE == 0 ? MF : 1); ++f)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[f][j][i] = 0.0f;
#pragma unroll
            for (int m = 0; m < (MODE == 0 ? 1 : MR); ++m) dacc[m][j] = 0.0f;
        }
#pragma unroll
        for (int u = 0; u < XPT; ++u) {
            const int r = (int) (threadIdx.x + u * NT) >> 5;
            xrow[u] = r < cnt ? (UP ? ent_idx[m0 + r] : m0 + r) : -1;
        }
        // RC row chunks of NR rows, K / kKs slices each, as one pipeline: the next step's slice is in flight during this one
        const int nks = K / kKs, n_steps = RC * nks;
        load_slice(0, blockIdx.x * RC * NR);
        for (int stp = 0; stp < n_steps; ++stp) {
            const int row0 = (blockIdx.x * RC + stp / nks) * NR;
            const bool chunk_end = (stp % nks) == nks - 1;
            lanes::lds_barrier();   // the previous slice (or pass) is read
            store_slice();
            lanes::lds_barrier();
            if (stp + 1 < n_steps) load_slice(((stp + 1) % nks) * kKs, (blockIdx.x * RC + (stp + 1) / nks) * NR);
#pragma unroll 2
            for (int kb = 0; kb < kKs / 32; ++kb) {
                nx_bf8 a0[MODE == 0 ? MF : 1], a1[MODE == 0 ? MF : 1];
                if (MODE == 0) {
#pragma unroll
                    for (int f = 0; f < (MODE == 0 ? MF : 1); ++f) {
                        if (f == 0 || f * 16 < cnt) {
                            const uint16_t* xr = reinterpret_cast<const uint16_t*>(s_x) + (f * 16 + n) * kXs + kb * 32 + 8 * h;
                            a0[f] = __builtin_bit_cast(nx_bf8, *reinterpret_cast<const uint4*>(xr));
                            a1[f] = __builtin_bit_cast(nx_bf8, *reinterpret_cast<const uint4*>(xr + 16));
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NTN; ++j) {
                    const int wrow = (w * NTN + j) * 16 + n;
                    const float sc = Q2 ? 0.5f * nx_half(s_we[kb][wrow]) : __uint_as_float((uint32_t) s_we[kb][wrow] << 23);
                    const uint2 q01 = reinterpret_cast<const uint2*>(&s_w[kb][wrow])[h + (BYN ? skew(wrow >> 5) / 2 : 0)];
                    const uint32_t q0 = q01.x, q1 = q01.y;
                    if (MODE == 0) {
                        uint32_t b[8];
                        nx_nib4_16<H16>(q0 & 0x0F0F0F0Fu, b[0], b[1]);
                        nx_nib4_16<H16>(q1 & 0x0F0F0F0Fu, b[2], b[3]);
                        nx_nib4_16<H16>((q0 >> 4) & 0x0F0F0F0Fu, b[4], b[5]);
                        nx_nib4_16<H16>((q1 >> 4) & 0x0F0F0F0Fu, b[6], b[7]);
                        const nx_bf8 b0 = __builtin_bit_cast(nx_bf8, make_uint4(b[0], b[1], b[2], b[3]));
                        const nx_bf8 b1 = __builtin_bit_cast(nx_bf8, make_uint4(b[4], b[5], b[6], b[7]));
#pragma unroll
                        for (int f = 0; f < (MODE == 0 ? MF : 1); ++f) {
                            if (f == 0 || f * 16 < cnt) {
                                nx_f8 t = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                                t = nx_mm<H16>(a0[f], b0, t);
                                t = nx_mm<H16>(a1[f], b1, t);
#pragma unroll
                                for (int i = 0; i < 8; ++i) acc[f][j][i] = fmaf(t[i], sc, acc[f][j][i]);
                            }
                        }
                    } else {
                        const int wl0 = (int) nx_nib4_i8(q0 & 0x0F0F0F0Fu), wl1 = (int) nx_nib4_i8(q1 & 0x0F0F0F0Fu);
                        const int wh0 = (int) nx_nib4_i8((q0 >> 4) & 0x0F0F0F0Fu), wh1 = (int) nx_nib4_i8((q1 >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                        for (int m = 0; m < (MODE == 0 ? 1 : MR); ++m) {
                            if (m >= cnt) break;
                            const uint8_t* xh = s_x + m * kKs + kb * 32 + 8 * h;
                            const uint8_t* xl = xh + MR * kKs;
                            const uint2 ha = *reinterpret_cast<const uint2*>(xh), hb = *reinterpret_cast<const uint2*>(xh + 16);
                            const uint2 la = *reinterpret_cast<const uint2*>(xl), lb = *reinterpret_cast<const uint2*>(xl + 16);
                            int s = __builtin_amdgcn_sudot4(true, wl0, true, (int) ha.x, 0, false);
                            s = __builtin_amdgcn_sudot4(true, wl1, true, (int) ha.y, s, false);
                            s = __builtin_amdgcn_sudot4(true, wh0, true, (int) hb.x, s, false);
                            s = __builtin_amdgcn_sudot4(true, wh1, true, (int) hb.y, s, false);
                            int t = __builtin_amdgcn_sudot4(true, wl0, true, (int) la.x, 0, false);
                            t = __builtin_amdgcn_sudot4(true, wl1, true, (int) la.y, t, false);
                            t = __builtin_amdgcn_sudot4(true, wh0, true, (int) lb.x, t, false);
                            t = __builtin_amdgcn_sudot4(true, wh1, true, (int) lb.y, t, false);
                            dacc[m][j] = fmaf((float) (s * 256 + t), sc * s_xsc[m * (kKs / 32) + kb], dacc[m][j]);
                        }
                    }
                }
            }
            if (!chunk_end) continue;
            // epilogue of this row chunk
#pragma unroll
            for (int j = 0; j < NTN; ++j) {
                const int row = row0 + (w * NTN + j) * 16 + n;
                if (MODE == 0) {
#pragma unroll
                    for (int f = 0; f < (MODE == 0 ? MF : 1); ++f)
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int m = f * 16 + 8 * h + i;
                            if (UP) {
                                if (f == 0 || f * 16 < cnt)
                                    s_o[m * kOs + (w * NTN + j) * 16 + n] = nx_16(nx_clamped_relu2(acc[f][j][i], clamp, inv_clamp), H16);
                            } else if (m < cnt) {
                                out[(int64_t) ent_idx[m0 + m] * N + row] = acc[f][j][i];
                            }
                            acc[f][j][i] = 0.0f;
                        }
                } else {
#pragma unroll
                    for (int m = 0; m < (MODE == 0 ? 1 : MR); ++m) {
                        const float v = dacc[m][j] + lanes::lane_xor<16>(dacc[m][j]);
                        if (m < cnt && h == 0) {
                            if (UP) inter_out[(int64_t) (m0 + m) * N + row] = nx_16(nx_clamped_relu2(v, clamp, inv_clamp), H16);
                            else out[(int64_t) ent_idx[m0 + m] * N + row] = v;
                        }
                        dacc[m][j] = 0.0f;
                    }
                }
            }
            if (MODE == 0 && UP) {
                lanes::lds_barrier();
                for (int i = threadIdx.x; i < MR * (NR / 8); i += NT) {
                    const int r = i / (NR / 8), c = i - r * (NR / 8);
                    if (r < cnt)
                        *reinterpret_cast<uint4*>(inter_out + (int64_t) (m0 + r) * N + row0 + c * 8) =
                            *reinterpret_cast<const uint4*>(s_o + r * kOs + c * 8);
                }
            }
        }
    }
#endif
}
#endif  // __HIPCC__

// The grouping, one block: counting sort of the T * k picks by expert, groups of <= 8 entries
constexpr int kPlanThreads = 1024;
constexpr int kPlanMaxExperts = 1024;
__global__ void __launch_bounds__(kPlanThreads) nano_plan_kernel(const int32_t* __restrict__ ids, int n_ent, int k,
                                                                 int n_expert, const uint8_t* up_base, size_t up_stride,
                                                                 const uint8_t* down_base, size_t down_stride,
                                                                 unsigned long long* __restrict__ grp_up,
                                                                 unsigned long long* __restrict__ grp_down,
                                                                 int32_t* __restrict__ grp_start, int32_t* __restrict__ n_groups,
                                                                 int32_t* __restrict__ ent_tok, int32_t* __restrict__ ent_dst) {
    static_assert(kPlanMaxExperts <= kPlanThreads, "a thread an expert");
    __shared__ int s_cnt[kPlanMaxExperts], s_ebase[kPlanMaxExperts], s_ents[32], s_grps[32];
    const int e = threadIdx.x, lane = e & 31, w = e >> 5;
    if (e < n_expert) s_cnt[e] = 0;
    lanes::lds_barrier();
    for (int i = threadIdx.x; i < n_ent; i += blockDim.x) {
        int x = ids[i];
        x = x < 0 ? 0 : (x >= n_expert ? n_expert - 1 : x);
        atomicAdd(&s_cnt[x], 1);
    }
    lanes::lds_barrier();
    // the entries and groups of the experts before this one: within the wave, then the waves before it
    const int c = e < n_expert ? s_cnt[e] : 0, ng = (c + 7) >> 3;
    const int ents = (int) lanes::lane_scan((uint32_t) c, lane), grps = (int) lanes::lane_scan((uint32_t) ng, lane);
    if (lane == 31) { s_ents[w] = ents; s_grps[w] = grps; }
    lanes::lds_barrier();
    const uint32_t we = lanes::lane_scan((uint32_t) s_ents[lane], lane), wg = lanes::lane_scan((uint32_t) s_grps[lane], lane);
    const int eb = ents - c + (w > 0 ? (int) lanes::lane_read(we, w - 1) : 0), gb = grps - ng + (w > 0 ? (int) lanes::lane_read(wg, w - 1) : 0);
    if (e == 31) { grp_start[wg] = n_ent; *n_groups = (int) wg; }
    if (e < n_expert) {
        s_ebase[e] = eb;
        const unsigned long long up = (unsigned long long) (uintptr_t) (up_base + (size_t) e * up_stride);
        const unsigned long long dn = (unsigned long long) (uintptr_t) (down_base + (size_t) e * down_stride);
        for (int g = 0; g < ng; ++g) {
            grp_up[gb + g] = up;
            grp_down[gb + g] = dn;
            grp_start[gb + g] = eb + 8 * g;
        }
    }
    lanes::lds_barrier();
    // s_ebase becomes each expert's cursor
    for (int i = threadIdx.x; i < n_ent; i += blockDim.x) {
        int x = ids[i];
        x = x < 0 ? 0 : (x >= n_expert ? n_expert - 1 : x);
        const int slot = atomicAdd(&s_ebase[x], 1);
        ent_tok[slot] = i / k;
        ent_dst[slot] = i;
    }
}

__global__ void nano_combine_kernel(const float* __restrict__ parts, const float* __restrict__ weights,
                                    float* __restrict__ out, int k, int n_out) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_out) return;
    const float* p = parts + (int64_t) t * k * n_out + c;
    const float* w = weights + (int64_t) t * k;
    float s = 0.0f;
    for (int r = 0; r < k; ++r) {
#if defined(__HIPCC__)
        const float prod = p[(int64_t) r * n_out] * w[r];
#else
        const float prod = __fmul_rn(p[(int64_t) r * n_out], w[r]);
#endif
        s = s + prod;
    }
    out[(int64_t) t * n_out + c] = s;
}

// the same, 4 values a thread (n_out a multiple of 4, 16-byte aligned rows)
__global__ void __launch_bounds__(256) nano_combine4_kernel(const float4* __restrict__ parts, const float* __restrict__ weights,
                                                            float4* __restrict__ out, int k, int n4) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    const int t = blockIdx.y, c = (int) (blockIdx.x * 256u + threadIdx.x);
    if (c >= n4) return;
    const float4* p = parts + (int64_t) t * k * n4 + c;
    const float* w = weights + (int64_t) t * k;
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int r = 0; r < k; ++r, p += n4) {
        const float4 v = *p;
        const float wr = w[r];
#if defined(__HIPCC__)
        s.x = s.x + v.x * wr; s.y = s.y + v.y * wr; s.z = s.z + v.z * wr; s.w = s.w + v.w * wr;
#else
        s.x += __fmul_rn(v.x, wr); s.y += __fmul_rn(v.y, wr); s.z += __fmul_rn(v.z, wr); s.w += __fmul_rn(v.w, wr);
#endif
    }
    out[(int64_t) t * n4 + c] = s;
}

// ---- the wait for the pool's rows, the weighted sum and its RMS norm in one launch
struct NxSumNorm {
    NanoExpertRows from;
    const float* weights;
    const uint16_t* norm_w;
    uint16_t* normed;
    float* sum;
    int n_out;
    float eps;
};
__device__ __forceinline__ void nx_wait(const volatile uint32_t* flag, uint32_t value, volatile uint32_t* err) {   // verify_kernels.cu bounded_wait
#if defined(__HIPCC__) && defined(_WIN32)
    constexpr unsigned long long kCapTicks = 120'000'000ull;   // 1.2 s, a tick is 10 ns
    const unsigned long long t0 = wall_clock64();
#endif
    while (*lanes::global_mem(flag) < value) {
        strata_spin_pause();
#if defined(__HIPCC__) && defined(_WIN32)
        if (wall_clock64() - t0 > kCapTicks) {
            *lanes::global_mem(err) = 1u;
            break;
        }
#endif
    }
    __threadfence_system();
}
// s + v * w, the product and the sum each rounded: nano_combine4_kernel's step
__device__ __forceinline__ void nx_add_scaled(float4& s, const float4& v, float w) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
    s.x = s.x + v.x * w; s.y = s.y + v.y * w; s.z = s.z + v.z * w; s.w = s.w + v.w * w;
#else
    s.x += __fmul_rn(v.x, w); s.y += __fmul_rn(v.y, w); s.z += __fmul_rn(v.z, w); s.w += __fmul_rn(v.w, w);
#endif
}
__device__ __forceinline__ float nx_mean(float total, int n) {   // a division, as k_rmsnorm_tmpl's
#if defined(__HIPCC__)
#pragma clang fp reciprocal(off)
#endif
    return total / (float) n;
}
// block = token, KT rows of N values.  The first N / 4 threads add up four values each, nano_combine4_kernel's sums (they start at +0, so a
// row's -0 needs no 0 + v first), and leave them in local memory; then every thread takes the values thread + 256 j, as k_rmsnorm_tmpl adds
// their squares up.
template <int KT, int N, bool WAIT, bool H16>
__global__ void __launch_bounds__(256) nano_sum_norm_kernel(const NxSumNorm a) {
    constexpr int NV = N / 256, N4 = N / 4;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    __shared__ float4 s_x[N4];
    __shared__ float s_warp[8];
    __shared__ uint32_t s_hit;
    float wt[KT], nw[NV];
#pragma unroll
    for (int r = 0; r < KT; ++r) wt[r] = a.weights[t * KT + r];
#pragma unroll
    for (int j = 0; j < NV; ++j) nw[j] = nx_bf16_to_f32(a.norm_w[tid + 256 * j]);
    uint32_t hit = (1u << KT) - 1u;   // bit r: row r is on the card
    if constexpr (WAIT) {
        if (tid == 0) s_hit = 0u;
        lanes::lds_barrier();
        const int c = *a.from.count;
        for (int i = tid; i < c; i += 256) {
            const int r = a.from.hit_rows[i] - t * KT;
            if (r >= 0 && r < KT) atomicOr(&s_hit, 1u << r);
        }
        lanes::lds_barrier();
        const uint32_t all = hit;
        hit = lanes::lane_read(s_hit, 0);
        if (tid == 0 && hit != all) nx_wait(a.from.flag, a.from.value, a.from.err);   // rows of the card's own need nothing from the pool
        __syncthreads();
    }
    if (tid < N4) {
        float4 v[KT], s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int r = 0; r < KT; ++r) {   // all on their way before the first is used
            const float* rows = (hit >> r) & 1u ? a.from.rows : a.from.cpu_rows;
            v[r] = ((const float4*) lanes::global_mem(rows))[((int64_t) t * KT + r) * N4 + tid];
        }
#pragma unroll
        for (int r = 0; r < KT; ++r) nx_add_scaled(s, v[r], wt[r]);
        if (a.sum != nullptr) ((float4*) a.sum)[(int64_t) t * N4 + tid] = s;
        s_x[tid] = s;
    }
    lanes::lds_barrier();
    float x[NV], sumsq = 0.0f;
#pragma unroll
    for (int j = 0; j < NV; ++j) {
        x[j] = ((const float*) s_x)[tid + 256 * j];
        sumsq = fmaf(x[j], x[j], sumsq);
    }
    sumsq = lanes::lane_sum(sumsq);
    if (lane == 0) s_warp[wid] = sumsq;
    lanes::lds_barrier();
    float tot = tid < 8 ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = lanes::lane_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(nx_mean(tot, a.n_out) + a.eps);
    lanes::lds_barrier();
    const float inv = s_warp[0];
#pragma unroll
    for (int j = 0; j < NV; ++j) a.normed[(int64_t) t * N + tid + 256 * j] = nx_16(x[j] * inv * nw[j], H16);
}

bool fail(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return false;
    std::fprintf(stderr, "nano experts: %s: %s\n", what, cudaGetErrorString(e));
    return true;
}

}  // namespace

namespace {
// the window's down half by neuron, after any up kernel (the shape: nano_down_by_neuron_supported)
template <bool H16>
void neuron_launch(const unsigned long long* grp_up, const unsigned long long* grp_down, size_t down_off, const int32_t* grp_start, const int32_t* n_groups,
                   const int32_t* ent_dst, int64_t cap_groups, const uint16_t* inter, float* out, int n_ff, int n_out, cudaStream_t s) {
#if STRATA_LANE_OPS_AMD
    nano_down_neuron_kernel<H16><<<dim3((unsigned) (n_out / 128), (unsigned) cap_groups), 128, 0, s>>>(grp_down ? grp_down : grp_up, grp_down ? 0 : down_off, grp_start,
                                                                                                     n_groups, ent_dst, inter, out, n_ff, n_out);
    fail("down by neuron");
#endif
}
template <bool H16>
void exact_launch(const unsigned long long* grp_up, const unsigned long long* grp_down, size_t down_off, const int32_t* grp_start,
                  const int32_t* n_groups, const int32_t* ent_tok, const int32_t* ent_dst, int64_t cap_groups, const uint16_t* x,
                  uint16_t* inter, float* out, int n_in, int n_ff, int n_out, float clamp, cudaStream_t s, NanoDown down) {
    const dim3 g1((unsigned) ((n_ff + 15) / 16), (unsigned) cap_groups);
    nano_up_kernel<H16><<<g1, 128, 0, s>>>(grp_up, grp_start, n_groups, ent_tok, x, inter, n_in, n_ff, clamp, nx_inv_clamp(clamp));
    if (fail("up")) return;
    if (down == NanoDown::Neuron) { neuron_launch<H16>(grp_up, grp_down, down_off, grp_start, n_groups, ent_dst, cap_groups, inter, out, n_ff, n_out, s); return; }
    const dim3 g2((unsigned) ((n_out + 3) / 4), (unsigned) cap_groups);
    nano_down_kernel<H16><<<g2, 128, 0, s>>>(grp_up, grp_down, down_off, grp_start, n_groups, ent_dst, inter, out, n_ff, n_out);
    fail("down");
}
int g_debug_only = 0;
#if defined(NX_FAST_PATHS)
// up: NW warps x NTN tiles of 16 rows; down: NWD warps x NTND tiles
template <int MODE, int NW, int MF, int GT, int NTN, int NWD, int NTND, int RCU, bool H16>
void fast_launch_as(const unsigned long long* grp_up, const unsigned long long* grp_down, size_t down_off, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_tok, const int32_t* ent_dst, int64_t cap_groups, const uint16_t* x,
                 uint16_t* inter, float* out, int n_in, int n_ff, int n_out, float clamp, cudaStream_t s, NanoDown down) {
    const dim3 gu((unsigned) (n_ff / (NW * 16 * NTN * RCU)), (unsigned) cap_groups), gd((unsigned) (n_out / (NWD * 16 * NTND)), (unsigned) cap_groups);
    if (g_debug_only != 2)
        nano_fast_kernel<MODE, true, NW, MF, GT, NTN, RCU, H16><<<gu, NW * 32, 0, s>>>(grp_up, grp_down, down_off, grp_start, n_groups, ent_tok, x,
                                                                           inter, out, n_in, n_ff, clamp, nx_inv_clamp(clamp));
    if (fail("fast up") || g_debug_only == 1) return;
    if (down == NanoDown::Neuron) {
        if constexpr (MODE == 0 && NWD == 8 && NTND == 1)   // the prompt's; the others take the window's kernel
            nano_fast_kernel<MODE, false, NWD, MF, GT, NTND, 1, H16, true><<<gd, NWD * 32, 0, s>>>(grp_up, grp_down, down_off, grp_start, n_groups, ent_dst, inter,
                                                                                               inter, out, n_ff, n_out, clamp, nx_inv_clamp(clamp));
        else neuron_launch<H16>(grp_up, grp_down, down_off, grp_start, n_groups, ent_dst, cap_groups, inter, out, n_ff, n_out, s);
        fail("fast down by neuron");
        return;
    }
    nano_fast_kernel<MODE, false, NWD, MF, GT, NTND, 1, H16><<<gd, NWD * 32, 0, s>>>(grp_up, grp_down, down_off, grp_start, n_groups, ent_dst, inter,
                                                                           inter, out, n_ff, n_out, clamp, nx_inv_clamp(clamp));
    fail("fast down");
}
template <int MODE, int NW, int MF, int GT, int NTN, int NWD, int NTND, int RCU, typename... A>
void fast_launch(A... a) {
    if (strata::nano::g_act_f16) fast_launch_as<MODE, NW, MF, GT, NTN, NWD, NTND, RCU, true>(a...);
    else fast_launch_as<MODE, NW, MF, GT, NTN, NWD, NTND, RCU, false>(a...);
}
#endif
int g_force_path = kNanoPathAuto;
int env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? std::atoi(v) : dflt;
}
#if defined(NX_FAST_PATHS)
bool device_is_gfx12() {
    static std::atomic<int> cache[64];   // 0 = not asked yet, 1 = gfx12, 2 = other (zero-initialized: no init race)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (dev < 0 || dev >= 64) return false;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t pr{};
        const hipError_t r = hipGetDeviceProperties(&pr, dev);
        if (r != hipSuccess) (void) hipGetLastError();   // only our own failure is cleared: a caller's pending error stays
        v = (r == hipSuccess && std::strncmp(pr.gcnArchName, "gfx120", 6) == 0) ? 1 : 2;
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}
#endif
}  // namespace

bool nano_down_by_neuron_supported(int n_ff, int n_out) {
#if STRATA_LANE_OPS_AMD
    return n_out % 128 == 0 && n_ff % 1024 == 0 && n_ff / 1024 <= kNvStrides;
#else
    (void) n_ff; (void) n_out;
    return false;
#endif
}

bool nano_mxfp4_down(bool prompt, bool by_neuron, const unsigned long long* grp_down, const int32_t* grp_start, const int32_t* n_groups,
                     const int32_t* ent_dst, int64_t cap_groups, const uint16_t* inter, float* out, int n_ff, int n_out, void* stream) {
    if (cap_groups <= 0) return true;
    cudaStream_t s = (cudaStream_t) stream;
    const bool h16 = strata::nano::g_act_f16;
    if (prompt) {
#if defined(NX_FAST_PATHS)
        if (n_ff % kKs != 0 || n_out % 128 != 0 || !device_is_gfx12()) return false;
        const dim3 gd((unsigned) (n_out / 128), (unsigned) cap_groups);
        auto go = [&]<bool H16, bool BYN>() {   // fast_launch's down half on kNanoPathWmma
            nano_fast_kernel<0, false, 8, 2, 4, 1, 1, H16, BYN><<<gd, 256, 0, s>>>(nullptr, grp_down, 0, grp_start, n_groups, ent_dst, inter, nullptr,
                                                                                  out, n_ff, n_out, 1.0f, 1.0f);
        };
        if (h16) by_neuron ? go.template operator()<true, true>() : go.template operator()<true, false>();
        else by_neuron ? go.template operator()<false, true>() : go.template operator()<false, false>();
        return !fail("prompt down");
#else
        return false;
#endif
    }
    if (by_neuron) {
#if STRATA_LANE_OPS_AMD
        if (!nano_down_by_neuron_supported(n_ff, n_out)) return false;
        const dim3 gd((unsigned) (n_out / 128), (unsigned) cap_groups);
        if (h16) nano_down_neuron_kernel<true><<<gd, 128, 0, s>>>(grp_down, 0, grp_start, n_groups, ent_dst, inter, out, n_ff, n_out);
        else nano_down_neuron_kernel<false><<<gd, 128, 0, s>>>(grp_down, 0, grp_start, n_groups, ent_dst, inter, out, n_ff, n_out);
        return !fail("window down by neuron");
#else
        return false;
#endif
    }
    const dim3 gd((unsigned) ((n_out + 3) / 4), (unsigned) cap_groups);
    if (h16) nano_down_kernel<true><<<gd, 128, 0, s>>>(nullptr, grp_down, 0, grp_start, n_groups, ent_dst, inter, out, n_ff, n_out);
    else nano_down_kernel<false><<<gd, 128, 0, s>>>(nullptr, grp_down, 0, grp_start, n_groups, ent_dst, inter, out, n_ff, n_out);
    return !fail("window down");
}

void nano_experts_force_path(int path) { g_force_path = path; }
void nano_experts_debug_only(int which) { g_debug_only = which; }

int nano_experts_path_for(int64_t cap_groups, int n_in, int n_ff, int n_out) {
#if defined(NX_FAST_PATHS)
    static const bool wmma_on = env_int("STRATA_NANO_WMMA_EXPERTS", 1) != 0;
    static const bool dp4a_on = env_int("STRATA_NANO_DP4A_EXPERTS", 0) != 0;
    static const int wmma_min = env_int("STRATA_NANO_WMMA_MIN_GROUPS", kNanoWmmaMinGroups);
    const bool shape_ok = n_in % kKs == 0 && n_ff % kKs == 0 && n_ff % 512 == 0 && n_out % 128 == 0;   // the launches' row tiling
    if (!shape_ok || !device_is_gfx12()) return kNanoPathScalar;
    if (g_force_path != kNanoPathAuto) return g_force_path >= kNanoPathScalar && g_force_path <= kNanoPathWmmaSmall ? g_force_path : kNanoPathScalar;
    if (wmma_on && cap_groups >= wmma_min) return kNanoPathWmma;
    if (dp4a_on) return kNanoPathDp4a;
    return kNanoPathScalar;
#else
    (void) cap_groups; (void) n_in; (void) n_ff; (void) n_out;
    return kNanoPathScalar;
#endif
}

bool nano_mxfp4_grouped(const unsigned long long* grp_up, const unsigned long long* grp_down, size_t down_off,
                        const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const int32_t* ent_dst,
                        int64_t cap_groups, const uint16_t* x, uint16_t* inter, float* out, int n_in, int n_ff, int n_out,
                        float clamp, void* stream, NanoDown down) {
    if (cap_groups <= 0) return true;
    return nano_mxfp4_grouped_on(nano_experts_path_for(cap_groups, n_in, n_ff, n_out), grp_up, grp_down, down_off, grp_start, n_groups, ent_tok,
                          ent_dst, cap_groups, x, inter, out, n_in, n_ff, n_out, clamp, stream, down);
}

bool nano_mxfp4_grouped_on(int path, const unsigned long long* grp_up, const unsigned long long* grp_down, size_t down_off,
                           const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const int32_t* ent_dst,
                           int64_t cap_groups, const uint16_t* x, uint16_t* inter, float* out, int n_in, int n_ff, int n_out,
                           float clamp, void* stream, NanoDown down) {
    if (cap_groups <= 0) return true;
    if (down == NanoDown::Neuron && !nano_down_by_neuron_supported(n_ff, n_out)) return false;
    cudaStream_t s = (cudaStream_t) stream;
    (void) path;
#if defined(NX_FAST_PATHS)
    switch (path) {
    case kNanoPathWmma:   // prompt: 128 rows a step (8 warps x 1 tile), up 4 row chunks a block, tiles of <= 32 entries (4 merged groups)
        fast_launch<0, 8, 2, 4, 1, 8, 1, 4>(grp_up, grp_down, down_off, grp_start, n_groups, ent_tok, ent_dst, cap_groups, x, inter, out, n_in,
                                         n_ff, n_out, clamp, s, down);
        return true;
    case kNanoPathWmmaSmall:   // decode: one group a tile (16 entries a pass), up 64 rows / down 32 rows a block
        fast_launch<0, 4, 1, 1, 1, 2, 1, 1>(grp_up, grp_down, down_off, grp_start, n_groups, ent_tok, ent_dst, cap_groups, x, inter, out, n_in,
                                         n_ff, n_out, clamp, s, down);
        return true;
    case kNanoPathDp4a:
        fast_launch<1, 4, 1, 1, 1, 2, 1, 1>(grp_up, grp_down, down_off, grp_start, n_groups, ent_tok, ent_dst, cap_groups, x, inter, out, n_in,
                                         n_ff, n_out, clamp, s, down);
        return true;
    default: break;
    }
#endif
    if (strata::nano::g_act_f16) exact_launch<true>(grp_up, grp_down, down_off, grp_start, n_groups, ent_tok, ent_dst, cap_groups, x, inter, out, n_in, n_ff, n_out, clamp, s, down);
    else exact_launch<false>(grp_up, grp_down, down_off, grp_start, n_groups, ent_tok, ent_dst, cap_groups, x, inter, out, n_in, n_ff, n_out, clamp, s, down);
    return true;
}

namespace {
template <bool H16>
void q2_launch(bool wmma, const unsigned long long* grp_up, const unsigned long long* grp_down, const int32_t* grp_start, const int32_t* n_groups,
               const int32_t* ent_tok, const int32_t* ent_dst, int64_t cap_groups, const uint16_t* x, uint16_t* inter, float* out, int n_in, int n_ff,
               int n_out, float clamp, cudaStream_t s) {
#if defined(NX_FAST_PATHS)
    if (wmma) {   // kNanoPathWmma's tiles
        const dim3 gu((unsigned) (n_ff / 512), (unsigned) cap_groups), gd((unsigned) (n_out / 128), (unsigned) cap_groups);
        nano_fast_kernel<0, true, 8, 2, 4, 1, 4, H16, false, true><<<gu, 256, 0, s>>>(grp_up, grp_down, 0, grp_start, n_groups, ent_tok, x, inter, out,
                                                                                     n_in, n_ff, clamp, nx_inv_clamp(clamp));
        if (fail("Q2_0 fast up")) return;
        nano_fast_kernel<0, false, 8, 2, 4, 1, 1, H16, false, true><<<gd, 256, 0, s>>>(grp_up, grp_down, 0, grp_start, n_groups, ent_dst, inter, inter,
                                                                                      out, n_ff, n_out, clamp, nx_inv_clamp(clamp));
        fail("Q2_0 fast down");
        return;
    }
#endif
    (void) wmma;
    const dim3 g1((unsigned) ((n_ff + 15) / 16), (unsigned) cap_groups), g2((unsigned) ((n_out + 3) / 4), (unsigned) cap_groups);
    nano_up_kernel<H16, true><<<g1, 128, 0, s>>>(grp_up, grp_start, n_groups, ent_tok, x, inter, n_in, n_ff, clamp, nx_inv_clamp(clamp));
    if (fail("Q2_0 up")) return;
    nano_down_kernel<H16, true><<<g2, 128, 0, s>>>(grp_up, grp_down, 0, grp_start, n_groups, ent_dst, inter, out, n_ff, n_out);
    fail("Q2_0 down");
}
}  // namespace

bool nano_q2_grouped(const unsigned long long* grp_up, const unsigned long long* grp_down, const int32_t* grp_start, const int32_t* n_groups,
                     const int32_t* ent_tok, const int32_t* ent_dst, int64_t cap_groups, const uint16_t* x, uint16_t* inter, float* out, int n_in,
                     int n_ff, int n_out, float clamp, void* stream) {
    if (grp_down == nullptr || n_in % 64 != 0 || n_ff % 64 != 0) return false;
    if (cap_groups <= 0) return true;
    const bool wmma = nano_experts_path_for(cap_groups, n_in, n_ff, n_out) == kNanoPathWmma;
    if (strata::nano::g_act_f16) q2_launch<true>(wmma, grp_up, grp_down, grp_start, n_groups, ent_tok, ent_dst, cap_groups, x, inter, out, n_in, n_ff, n_out, clamp, (cudaStream_t) stream);
    else q2_launch<false>(wmma, grp_up, grp_down, grp_start, n_groups, ent_tok, ent_dst, cap_groups, x, inter, out, n_in, n_ff, n_out, clamp, (cudaStream_t) stream);
    return true;
}

int64_t nano_plan_cap_groups(int64_t n_entries, int n_expert) {
    return std::min<int64_t>(n_entries, n_entries / 8 + 1 + std::min<int64_t>(n_entries, n_expert));
}

void nano_expert_plan(const int32_t* ids, int T, int k, int n_expert, const uint8_t* up_base, size_t up_stride,
                      const uint8_t* down_base, size_t down_stride, unsigned long long* grp_up,
                      unsigned long long* grp_down, int32_t* grp_start, int32_t* n_groups, int32_t* ent_tok,
                      int32_t* ent_dst, int64_t cap_groups, void* stream) {
    (void) cap_groups;
    if (n_expert > kPlanMaxExperts) { std::fprintf(stderr, "nano_expert_plan: %d experts\n", n_expert); return; }
    nano_plan_kernel<<<1, kPlanThreads, 0, (cudaStream_t) stream>>>(ids, T * k, k, n_expert, up_base, up_stride, down_base,
                                                                   down_stride, grp_up, grp_down, grp_start, n_groups,
                                                                   ent_tok, ent_dst);
    fail("plan");
}

void nano_expert_combine(const float* parts, const float* weights, float* out, int T, int k, int n_out, void* stream) {
    if (T <= 0) return;
    if ((n_out & 3) == 0 && ((reinterpret_cast<uintptr_t>(parts) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0) {
        nano_combine4_kernel<<<dim3((unsigned) ((n_out / 4 + 255) / 256), (unsigned) T), 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<const float4*>(parts), weights, reinterpret_cast<float4*>(out), k, n_out / 4);
        fail("combine");
        return;
    }
    nano_combine_kernel<<<dim3((unsigned) ((n_out + 255) / 256), (unsigned) T), 256, 0, (cudaStream_t) stream>>>(
        parts, weights, out, k, n_out);
    fail("combine");
}

bool nano_expert_combine_norm(const NanoExpertRows& from, const float* weights, const uint16_t* norm_w, uint16_t* normed, float* sum, int T,
                              int k, int n_out, float eps, void* stream) {
    constexpr int KT = strata::nano::kTopK, N = strata::nano::kLatent;
    static_assert(N % 256 == 0 && N <= 1024 && KT < 32, "nano_sum_norm_kernel's rows");
    if (k != KT || n_out != N || T < 1) return false;
    if (((reinterpret_cast<uintptr_t>(from.rows) | reinterpret_cast<uintptr_t>(from.cpu_rows) | reinterpret_cast<uintptr_t>(sum)) & 15u) != 0) return false;
    const bool wait = from.flag != nullptr, h16 = strata::nano::g_act_f16;
    const auto kernel = wait ? (h16 ? nano_sum_norm_kernel<KT, N, true, true> : nano_sum_norm_kernel<KT, N, true, false>)
                             : (h16 ? nano_sum_norm_kernel<KT, N, false, true> : nano_sum_norm_kernel<KT, N, false, false>);
    kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(NxSumNorm{from, weights, norm_w, normed, sum, n_out, eps});
    return !fail("sum and norm");
}

}  // namespace strata::kernels

// ---- the GPU-resident ExpertRunner --------------------------------------------------------------------------------
namespace strata::nano {

struct GpuExpertRunner {
    GpuExpertTable table{};
    int max_T = 0;
    int64_t cap_groups = 0;
    unsigned long long* grp_up = nullptr;
    unsigned long long* grp_down = nullptr;
    int32_t* grp_start = nullptr;
    int32_t* n_groups = nullptr;
    int32_t* ent_tok = nullptr;
    int32_t* ent_dst = nullptr;
    uint16_t* inter = nullptr;
    float* parts = nullptr;
    void* block = nullptr;
};

namespace {
size_t al256(size_t b) { return (b + 255) & ~(size_t) 255; }

bool runner_begin(void* user, const ExpertCall& call, std::string& err) {
    namespace sk = strata::kernels;
    auto* r = static_cast<GpuExpertRunner*>(user);
    if (call.T < 1 || call.T > r->max_T) { err = "nano gpu experts: T " + std::to_string(call.T) + " outside 1.." + std::to_string(r->max_T); return false; }
    if (call.moe_ord < 0 || call.moe_ord >= kExpertTableRows || !r->table.up[call.moe_ord] || !r->table.down[call.moe_ord]) {
        err = "nano gpu experts: no resident experts for moe_ord " + std::to_string(call.moe_ord);
        return false;
    }
    const bool q2 = r->table.q2[call.moe_ord];
    const auto row_bytes = q2 ? &sk::q2_row_bytes : &sk::mxfp4_row_bytes;
    const size_t up_stride = (size_t) kExpertShape.n_ff * row_bytes(kExpertShape.n_in);
    const size_t down_stride = (size_t) kExpertShape.n_out * row_bytes(kExpertShape.n_ff);
    const int64_t n_ent = (int64_t) call.T * kTopK;
    const int64_t cap = sk::nano_plan_cap_groups(n_ent, kExperts);
    sk::nano_expert_plan(call.ids, call.T, kTopK, kExperts, r->table.up[call.moe_ord], up_stride, r->table.down[call.moe_ord],
                         down_stride, r->grp_up, r->grp_down, r->grp_start, r->n_groups, r->ent_tok, r->ent_dst, cap,
                         call.stream);
    // (the resident tables are the model file's tensors as they are: rows)
    if (q2) (void) sk::nano_q2_grouped(r->grp_up, r->grp_down, r->grp_start, r->n_groups, r->ent_tok, r->ent_dst, cap, call.latent_in, r->inter, r->parts,
                                      kExpertShape.n_in, kExpertShape.n_ff, kExpertShape.n_out, kExpertShape.act_clamp, call.stream);
    else (void) sk::nano_mxfp4_grouped(r->grp_up, r->grp_down, 0, r->grp_start, r->n_groups, r->ent_tok, r->ent_dst, cap, call.latent_in,
                           r->inter, r->parts, kExpertShape.n_in, kExpertShape.n_ff, kExpertShape.n_out,
                           kExpertShape.act_clamp, call.stream, sk::NanoDown::Rows);
    sk::NanoExpertRows rows;
    rows.rows = r->parts;
    if (call.normed != nullptr && sk::nano_expert_combine_norm(rows, call.weights, call.norm_w, call.normed, nullptr, call.T, kTopK, kExpertShape.n_out,
                                                              call.norm_eps, call.stream)) *call.normed_done = true;
    else sk::nano_expert_combine(r->parts, call.weights, call.latent_out, call.T, kTopK, kExpertShape.n_out, call.stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { err = std::string("nano gpu experts: ") + cudaGetErrorString(e); return false; }
    return true;
}
bool runner_finish(void*, const ExpertCall&, std::string&) { return true; }   // all work is enqueued by begin
}  // namespace

GpuExpertRunner* gpu_expert_runner_create(const GpuExpertTable& table, int max_T, std::string& err) {
    namespace sk = strata::kernels;
    if (max_T < 1) { err = "nano gpu experts: max_T < 1"; return nullptr; }
    auto* r = new GpuExpertRunner;
    r->table = table;
    r->max_T = max_T;
    const int64_t n_ent = (int64_t) max_T * kTopK;
    r->cap_groups = sk::nano_plan_cap_groups(n_ent, kExperts);
    const size_t b_up = al256((size_t) r->cap_groups * 8), b_start = al256((size_t) (r->cap_groups + 1) * 4), b_n = 256,
                 b_ent = al256((size_t) n_ent * 4), b_inter = al256((size_t) n_ent * kExpertShape.n_ff * 2),
                 b_parts = al256((size_t) n_ent * kExpertShape.n_out * 4);
    const size_t total = 2 * b_up + b_start + b_n + 2 * b_ent + b_inter + b_parts;
    if (cudaMalloc(&r->block, total) != cudaSuccess) {
        err = "nano gpu experts: cudaMalloc of " + std::to_string(total) + " bytes failed";
        (void) cudaGetLastError();
        delete r;
        return nullptr;
    }
    uint8_t* p = static_cast<uint8_t*>(r->block);
    r->grp_up = (unsigned long long*) p; p += b_up;
    r->grp_down = (unsigned long long*) p; p += b_up;
    r->grp_start = (int32_t*) p; p += b_start;
    r->n_groups = (int32_t*) p; p += b_n;
    r->ent_tok = (int32_t*) p; p += b_ent;
    r->ent_dst = (int32_t*) p; p += b_ent;
    r->inter = (uint16_t*) p; p += b_inter;
    r->parts = (float*) p;
    return r;
}

void gpu_expert_runner_destroy(GpuExpertRunner* r) {
    if (!r) return;
    if (r->block) (void) cudaFree(r->block);
    delete r;
}

size_t gpu_expert_runner_scratch_bytes(int max_T) {
    const int64_t n_ent = (int64_t) max_T * kTopK;
    const int64_t cap = strata::kernels::nano_plan_cap_groups(n_ent, kExperts);
    return 2 * al256((size_t) cap * 8) + al256((size_t) (cap + 1) * 4) + 256 + 2 * al256((size_t) n_ent * 4) +
           al256((size_t) n_ent * kExpertShape.n_ff * 2) + al256((size_t) n_ent * kExpertShape.n_out * 4);
}

ExpertRunner gpu_expert_runner(GpuExpertRunner* r) {
    ExpertRunner er;
    er.user = r;
    er.begin = &runner_begin;
    er.finish = &runner_finish;
    return er;
}

}  // namespace strata::nano
