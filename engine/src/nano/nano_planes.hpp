// nano_planes.hpp - NemoChonk-Nano's output head in two halves (nano_planes.cu): the drafter's head is the upper half of the trunk's.
#pragma once
#include "nano_kernels.cuh"
#include "../kernels/cuda/lane_ops.cuh"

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

/// The short head: nano_planes_upper for one activation row and some of the N rows, slot by slot.  Slots 0 .. first - 1 are the rows of
/// those ids, slot first + i is row list[i] (any order, each id once and not below `first`) for i < *count, at most max_list.  list and
/// count are device memory read when the kernels run, so a captured graph takes another count.  out[slot]: the bits nano_planes_upper gives
/// that row (-infinity for an id outside 0 .. N - 1); slots from first + *count on are not written.
int nano_planes_short_slots(int first, int max_list);   ///< the floats `out` needs
bool nano_planes_upper_short(const void* W, const uint16_t* A, float* out, int K, int N, int first, const int32_t* list, const int32_t* count, int max_list,
                             void* act, cudaStream_t st, bool act_ready = false);
/// Behind it, one launch without scratch: *id = argmax_rows' pick among the slots, as a token id (ties to the lowest id, a NaN never, 0
/// when nothing is above -infinity); *prob = its softmax over the slots only.  The other rows' share s is missing from the sum:
/// *prob = p / (1 - s), never below the whole head's p for the same pick.  No slots at all: id 0, probability 0.
bool nano_planes_short_pick(const float* logits, int first, const int32_t* list, const int32_t* count, int max_list, int32_t* id, float* prob, cudaStream_t st);

/// The activations of the drafter's head: blocks of 32 as scale * int8.
struct PlanesAct { int8_t q[3072]; float s[96]; };
/// the wave's largest mx (a NaN is never larger) and its sum of bad
template <int O = 16>
__device__ __forceinline__ void planes_act_reduce(float& mx, float& bad) {
    const float y = strata::kernels::lanes::lane_xor<O>(mx);
    mx = y > mx ? y : mx;
    bad += strata::kernels::lanes::lane_xor<O>(bad);
    if constexpr (O > 1) planes_act_reduce<O / 2>(mx, bad);
}
/// One block, v: this lane's value (a warp a block)
__device__ __forceinline__ void planes_act_block(float v, int blk, int lane, PlanesAct& out) {
    float mx = fabsf(v), bad = v * 0.0f;        // (a NaN or an infinity makes the scale, and so every logit, a NaN)
    planes_act_reduce(mx, bad);
    const float s = mx * (1.0f / 127.0f), q = mx > 0.0f ? rintf(fminf(fmaxf(v / s, -127.0f), 127.0f)) : 0.0f;
    out.q[blk * 32 + lane] = (int8_t) (int) q;
    if (lane == 0) out.s[blk] = s + bad;
}

}  // namespace strata::nano::nk
