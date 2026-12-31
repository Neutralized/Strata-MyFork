// dec_lanes.cuh - what the decode window's joined kernels (dec_*.cu) share: 16-byte accesses to the card's memory, BF16 products, activations.
// Generic; RDNA's 32-lane waves only (STRATA_DEC_AMD 1).  Include it before the kernels and keep contraction off in them: the bits of a sum
// must not depend on what the compiler joins for one token count.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#include "lane_ops.cuh"

#if STRATA_LANE_OPS_AMD && !defined(STRATA_NANO)
#define STRATA_DEC_AMD 1
#else
#define STRATA_DEC_AMD 0
#endif

#if STRATA_DEC_AMD
#define STRATA_CARD STRATA_GLOBAL_MEM   // the card's (or mapped host) memory: no FLAT access

namespace strata::kernels::dec {

typedef uint32_t U32x4 __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t U32x2 __attribute__((ext_vector_type(2), aligned(4)));
typedef float F32x4 __attribute__((ext_vector_type(4), aligned(4)));

template <typename V, typename T>
__device__ __forceinline__ V load(STRATA_CARD const T* p) { return *reinterpret_cast<STRATA_CARD const V*>(p); }

__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
/// 4 bf16 weights times 4 values: one product, three fused adds
__device__ __forceinline__ float dot4(uint32_t w0, uint32_t w1, F32x4 x) {
    return fmaf(bf_hi(w1), x.w, fmaf(bf_lo(w1), x.z, fmaf(bf_hi(w0), x.y, bf_lo(w0) * x.x)));
}
__device__ __forceinline__ float sigmoid(float v) { return 1.0f / (1.0f + __expf(-v)); }

}  // namespace strata::kernels::dec
#endif
