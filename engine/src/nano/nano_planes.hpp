// nano_planes.hpp - NemoChonk-Nano's output head in two halves (nano_planes.cu): the drafter's head is the upper half of the trunk's.
#pragma once
#include "nano_kernels.cuh"

#include <cstddef>
#include <cstdint>

namespace strata::nano::nk {

bool nano_planes_shape(int K, int N);
/// Q: `rows` Q8_0 rows of K / 32 blocks of 34 bytes, the rows row0.. of N.  They go into the two halves W (N rows' bytes, not Q's memory).
bool nano_planes_make(const void* Q, void* W, int K, int N, int row0, int rows, cudaStream_t st);
/// out[T][N], T <= 8, from both halves: the Q8_0 head (nano_q8x_linear's bits).  A: bf16 or fp16 (nano_act_f16).
bool nano_planes_full(const void* W, const uint16_t* A, float* out, int K, int N, int T, cudaStream_t st);
/// out[T][N], T <= 8, from the upper half (the drafter's head), activations in int8 (into `act`, nano_planes_act_bytes(T)).
/// act_ready: they are there already (nano_add2_rmsnorm wrote them), A is not read.
size_t nano_planes_act_bytes(int T);
bool nano_planes_upper(const void* W, const uint16_t* A, float* out, int K, int N, int T, void* act, cudaStream_t st, bool act_ready = false);

/// The activations of the drafter's head: blocks of 32 as scale * int8.
struct PlanesAct { int8_t q[3072]; float s[96]; };
/// One block, v: this lane's value (a warp a block)
__device__ __forceinline__ void planes_act_block(float v, int blk, int lane, PlanesAct& out) {
    float mx = fabsf(v), bad = v * 0.0f;        // (a NaN or an infinity makes the scale, and so every logit, a NaN)
    for (int o = 16; o > 0; o >>= 1) { const float y = __shfl_xor_sync(0xFFFFFFFFu, mx, o); mx = y > mx ? y : mx; bad += __shfl_xor_sync(0xFFFFFFFFu, bad, o); }
    const float s = mx * (1.0f / 127.0f), q = mx > 0.0f ? rintf(fminf(fmaxf(v / s, -127.0f), 127.0f)) : 0.0f;
    out.q[blk * 32 + lane] = (int8_t) (int) q;
    if (lane == 0) out.s[blk] = s + bad;
}

}  // namespace strata::nano::nk
