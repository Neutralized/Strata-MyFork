// q8_rows.cuh - rows of Q8_0 weights (34 bytes for 32 values: the fp16 scale, then int8) times F32 activations, the weights exact and every
// product and sum in F32.  What the kernels for such weights share (q8_experts.cu, q8_products.cu, draft_kernels.cu).
//
// Such a launch reads its weights once and waits for them, so it needs many 16-byte loads in flight.  A lane holds one block (32 weights) of a
// row at a time; the lanes' parts are added by lanes::tsum, whose bits do not depend on how many sums the wave makes at once.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <type_traits>

#include "lane_ops.cuh"

namespace strata::kernels::q8 {

constexpr int BLOCK = 34;   // bytes
constexpr int CHUNK = 4;    // rows of activations taken with one read of the weights

typedef const STRATA_GLOBAL_MEM uint8_t* Weights;

struct Codes { uint32_t w[4]; };   // 16 int8
__device__ __forceinline__ Codes load16(Weights p) {
    Codes c;
#if STRATA_LANE_OPS_AMD && defined(__HIP_DEVICE_COMPILE__)
    typedef uint32_t u4 __attribute__((ext_vector_type(4), aligned(1)));   // RDNA loads 16 bytes from any address
    const u4 v = *(const STRATA_GLOBAL_MEM u4*) p;
    c.w[0] = v.x; c.w[1] = v.y; c.w[2] = v.z; c.w[3] = v.w;
#else
    const uint16_t* h = (const uint16_t*) p;
#pragma unroll
    for (int i = 0; i < 4; ++i) c.w[i] = (uint32_t) h[2 * i] | ((uint32_t) h[2 * i + 1] << 16);
#endif
    return c;
}
__device__ __forceinline__ float scale_of(uint32_t bits) {
    const uint16_t b = (uint16_t) bits;
    __half h;
    __builtin_memcpy(&h, &b, 2);
    return __half2float(h);
}
/// t + the products of 16 weights and activations, in order
__device__ __forceinline__ float dot16(const Codes& c, const float4 (&x)[4], float t) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int v = (int) c.w[i];
        t = fmaf((float) ((v << 24) >> 24), x[i].x, t);
        t = fmaf((float) ((v << 16) >> 24), x[i].y, t);
        t = fmaf((float) ((v << 8) >> 24), x[i].z, t);
        t = fmaf((float) (v >> 24), x[i].w, t);
    }
    return t;
}

/// acc[m * R + r] += this lane's blocks (b, b + LANES, ..) of the row r of `rows` times the activations x[m]
template <int BLOCKS, int LANES, int M, int R>
__device__ __forceinline__ void add_blocks(const Weights (&rows)[R], const float* const (&x)[M], int b, float (&acc)[M * R]) {
#pragma unroll
    for (int s = 0; s < (BLOCKS + LANES - 1) / LANES; ++s, b += LANES) {
        if (BLOCKS % LANES != 0 && b >= BLOCKS) break;
        Codes q[R][2];
        uint32_t d[R];
        float4 a[M][2][4];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const Weights p = rows[r] + b * BLOCK;
            d[r] = *(const STRATA_GLOBAL_MEM uint16_t*) p;
            q[r][0] = load16(p + 2);
            q[r][1] = load16(p + 18);
        }
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int i = 0; i < 8; ++i) a[m][i / 4][i % 4] = ((const float4*) x[m])[b * 8 + i];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m)
                acc[m * R + r] = fmaf(scale_of(d[r]), dot16(q[r][1], a[m][1], dot16(q[r][0], a[m][0], 0.0f)), acc[m * R + r]);
    }
}

/// f<M>() for the M = min(n, CHUNK) rows of activations taken together
template <typename F>
__device__ __forceinline__ void with_entries(int n, const F& f) {
    switch (n) {
        case 1: f(std::integral_constant<int, 1>{}); break;
        case 2: f(std::integral_constant<int, 2>{}); break;
        case 3: f(std::integral_constant<int, 3>{}); break;
        default: f(std::integral_constant<int, CHUNK>{}); break;
    }
}

}  // namespace strata::kernels::q8
