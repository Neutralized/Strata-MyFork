// lane_ops.cuh - what a wave's 32 lanes and a block's local memory exchange, in the cheapest instructions of RDNA: DPP / permlanex16 in
// place of ds_bpermute, a barrier that orders local memory only, ballots in place of prefix sums of flags.  STRATA_LANE_OPS_AMD 0 (CUDA,
// wave64 gfx906): the same results from the shuffles and __syncthreads.
//
// All 32 lanes of a wave must be active (an inactive partner gives 0, as ds_bpermute does), except where a comment says otherwise.
#pragma once

#include <cuda_runtime.h>

#include "s26_tsum.cuh"

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/hip_unsloth_wmma.hpp"
#define STRATA_LANE_OPS_AMD 1
#else
#define STRATA_LANE_OPS_AMD 0
#endif

namespace strata::kernels::lanes {

using s26ts::tsum;         // P sums over a wave at once: P - 1 + (5 - log2 P) exchanges in place of 5 P, the same bits
using s26ts::pow2_ceil;
using s26ts::log2c;
/// tsum<P>(v, lane) returns value `lane >> shift<P>()`; the first lane that has value j is `j << shift<P>()`
template <int P, int LANES = 32>
__host__ __device__ constexpr int tshift() { return log2c(LANES) - log2c(P); }

/// v of lane `lane ^ O`
template <int O>
__device__ __forceinline__ uint32_t lane_xor(uint32_t v) {
#if STRATA_LANE_OPS_AMD
    if constexpr (O == 16) return __builtin_amdgcn_permlanex16(0u, v, 0x76543210u, 0xfedcba98u, false, false);
    else return __builtin_amdgcn_update_dpp(0u, v, 0x160 + O, 0xf, 0xf, false);
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}
template <int O>
__device__ __forceinline__ float lane_xor(float v) { return __uint_as_float(lane_xor<O>(__float_as_uint(v))); }
template <int O>
__device__ __forceinline__ int lane_xor(int v) { return (int) lane_xor<O>((uint32_t) v); }

/// `for (o = O; o > 0; o >>= 1) v += shfl_xor(v, o)`: O = 16 the wave's sum, 4 the sum of a group of 8 lanes
template <int O = 16, typename T>
__device__ __forceinline__ T lane_sum(T v) {
    v += lane_xor<O>(v);
    if constexpr (O > 1) return lane_sum<O / 2>(v);
    else return v;
}
/// the same with fmaxf
template <int O = 16>
__device__ __forceinline__ float lane_fmax(float v) {
    v = fmaxf(v, lane_xor<O>(v));
    if constexpr (O > 1) return lane_fmax<O / 2>(v);
    else return v;
}
/// the same with the larger of two unsigned integers
template <int O = 16>
__device__ __forceinline__ uint32_t lane_umax(uint32_t v) {
    const uint32_t o = lane_xor<O>(v);
    v = o > v ? o : v;
    if constexpr (O > 1) return lane_umax<O / 2>(v);
    else return v;
}
/// the largest value of the wave
__device__ __forceinline__ uint64_t lane_max(uint64_t v) {
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        const uint32_t h = (uint32_t) (v >> 32), l = (uint32_t) v;
        const uint32_t oh = i == 0 ? lane_xor<16>(h) : i == 1 ? lane_xor<8>(h) : i == 2 ? lane_xor<4>(h) : i == 3 ? lane_xor<2>(h) : lane_xor<1>(h);
        const uint32_t ol = i == 0 ? lane_xor<16>(l) : i == 1 ? lane_xor<8>(l) : i == 2 ? lane_xor<4>(l) : i == 3 ? lane_xor<2>(l) : lane_xor<1>(l);
        const uint64_t o = ((uint64_t) oh << 32) | ol;
        if (o > v) v = o;
    }
    return v;
}
/// v of lane L, in every lane
__device__ __forceinline__ uint32_t lane_read(uint32_t v, int L) {
#if STRATA_LANE_OPS_AMD
    return __builtin_amdgcn_readlane(v, L);
#else
    return __shfl_sync(0xffffffffu, v, L);
#endif
}
__device__ __forceinline__ float lane_read(float v, int L) { return __uint_as_float(lane_read(__float_as_uint(v), L)); }
__device__ __forceinline__ int lane_read(int v, int L) { return (int) lane_read((uint32_t) v, L); }
__device__ __forceinline__ double lane_read(double v, int L) {
    uint32_t w[2];
    __builtin_memcpy(w, &v, 8);
    w[0] = lane_read(w[0], L);
    w[1] = lane_read(w[1], L);
    __builtin_memcpy(&v, w, 8);
    return v;
}

/// the sum of v over the lanes 0 .. lane
__device__ __forceinline__ uint32_t lane_scan(uint32_t v, int lane) {
#if STRATA_LANE_OPS_AMD
    v += __builtin_amdgcn_update_dpp(0u, v, 0x111, 0xf, 0xf, false);   // row_shr:1, 2, 4, 8: within 16 lanes
    v += __builtin_amdgcn_update_dpp(0u, v, 0x112, 0xf, 0xf, false);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x114, 0xf, 0xf, false);
    v += __builtin_amdgcn_update_dpp(0u, v, 0x118, 0xf, 0xf, false);
    const uint32_t half = __builtin_amdgcn_permlanex16(0u, v, 0xffffffffu, 0xffffffffu, false, false);   // the other half's lane 15
    return v + (lane >= 16 ? half : 0u);
#else
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t x = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += x;
    }
    return v;
#endif
}

/// how many of the lanes 0 .. lane - 1 have v set; `all`: how many of the wave's have
__device__ __forceinline__ int lane_count(bool v, int lane, int& all) {
#if STRATA_LANE_OPS_AMD
    const uint32_t m = __builtin_amdgcn_ballot_w32(v);
    all = __builtin_popcount(m);
    (void) lane;
    return (int) __builtin_amdgcn_mbcnt_lo(m, 0u);
#else
    const uint32_t x = lane_scan(v ? 1u : 0u, lane);
    all = (int) lane_read(x, 31);
    return (int) x - (v ? 1 : 0);
#endif
}

/// the lowest lane that has v set, in every lane; 32 when none has
__device__ __forceinline__ int lane_first(bool v, int lane) {
#if STRATA_LANE_OPS_AMD
    const uint32_t m = __builtin_amdgcn_ballot_w32(v);
    (void) lane;
    return m != 0u ? __builtin_ctz(m) : 32;
#else
    return 32 - (int) lane_umax(v ? (uint32_t) (32 - lane) : 0u);
#endif
}

/// __syncthreads() for a block that passes only local (shared) memory between its threads.  Global memory another thread wrote needs the full one.
__device__ __forceinline__ void lds_barrier() {
#if STRATA_LANE_OPS_AMD
    hip_unsloth::hip_lds_barrier();
#else
    __syncthreads();
#endif
}

/// A pointer known to point to global memory (the card's or the host's): without this a pointer made from an integer, or a volatile access,
/// becomes a FLAT instruction, which waits for local memory too.  The scope of an access does not change.
#if STRATA_LANE_OPS_AMD && defined(__HIP_DEVICE_COMPILE__)
#define STRATA_GLOBAL_MEM __attribute__((address_space(1)))
#else
#define STRATA_GLOBAL_MEM
#endif
template <typename T>
__device__ __forceinline__ STRATA_GLOBAL_MEM T* global_mem(T* p) { return (STRATA_GLOBAL_MEM T*) p; }

/// x within what fp16 holds, a NaN stays one: `x > 65504 ? 65504 : x < -65504 ? -65504 : x`
__device__ __forceinline__ float clamp_half(float x) {
#if STRATA_LANE_OPS_AMD && defined(__GFX12__)
    return __builtin_elementwise_minimum(__builtin_elementwise_maximum(x, -65504.0f), 65504.0f);   // one v_maximumminimum_f32
#else
    return x > 65504.0f ? 65504.0f : x < -65504.0f ? -65504.0f : x;
#endif
}
/// x / H for a constant H, the same bits as the division: the quotient from 1 / H corrected once with its exact remainder.  Holds for
/// H = 48, 96, 127, 192, 768 and 3072 (every mantissa) for x at least 1e-30 (far below, the remainder is denormal); an infinity stays one.
template <int H>
__device__ __forceinline__ float div_const(float x) {
    constexpr float r = 1.0f / (float) H;
    const float q = x * r;
    return fabsf(x) == INFINITY ? x : fmaf(fmaf(-(float) H, q, x), r, q);
}

/// A float's place in the order as an unsigned key; -0 and +0 share one.  Not for a NaN.
__device__ __forceinline__ uint32_t order_key(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u << 1) == 0u) u = 0u;
    return u ^ ((uint32_t) ((int32_t) u >> 31) | 0x80000000u);
}

}  // namespace strata::kernels::lanes
