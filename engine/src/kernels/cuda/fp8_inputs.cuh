// src/kernels/cuda/fp8_inputs.cuh - what an FFN's up projection stores: the clamped ReLU^2 of its sums, and their rounding to the values
// an FP8 (E4M3, a power of two as the scale of every 32 inputs) matrix takes.
#pragma once

#include "lane_ops.cuh"

namespace strata::kernels::lanes {

__device__ __forceinline__ float clamped_relu2(float s, float act, float inv_act) {
    const float c = s > 0.0f ? act * tanhf(s * inv_act) : 0.0f;
    return c * c;
}
/// 2^(the exponent of x), 0 for 0
__device__ __forceinline__ float pow2_of(float x) { return __uint_as_float(__float_as_uint(x) & 0x7F800000u); }

/// the larger of two (of which a NaN is one)
__device__ __forceinline__ float larger(float a, float b) {
#if STRATA_LANE_OPS_AMD && defined(__GFX12__)
    return __builtin_elementwise_maximum(a, b);
#else
    return fmaxf(a, b);
#endif
}
/// The reference's rounding of an FP8 matrix's inputs, in F32.  V values a lane, 32 / V neighbouring lanes hold a block's 32.  t + v - t with
/// t = 1.5 * 2^k rounds v to F32's step at 2^k, ties to even: 8 bits of v for the bf16 the reference rounds from, then 4 bits, or the step
/// of E4M3's denormals, which is that of the block's smallest normal number.  A zero may lose its sign; a NaN or an infinity gives a NaN.
template <int V>
__device__ __forceinline__ void fp8_round(float* v) {
    constexpr float C8 = 98304.0f, C4 = 1572864.0f;   // 1.5 * 2^16, 1.5 * 2^20
    float a = fabsf(v[0]);
#pragma unroll
    for (int i = 1; i < V; ++i) a = larger(a, fabsf(v[i]));
    a = __uint_as_float(lane_umax<16 / V>(__float_as_uint(a)));   // (none is negative: they compare as their bits)
    const float ta = pow2_of(a);
    a = fmaf(ta, -C8, fmaf(ta, C8, a));                    // (the largest value rounded is the largest rounded value)
    // 2^(s + 8): the exponent of `a`, one more above 1.75 = 448 / 256
    const float top = __uint_as_float((__float_as_uint(a) + 0x1FFFFFu) & 0x7F800000u), low = top * 0x1p-14f;   // low = 2^(s - 6)
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const float t = pow2_of(v[i]), x = fmaf(t, -C8, fmaf(t, C8, v[i])), u = fmaxf(t, low);
        v[i] = fmaf(u, -C4, fmaf(u, C4, x));
    }
}

}  // namespace strata::kernels::lanes
