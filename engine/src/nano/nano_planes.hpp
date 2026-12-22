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
size_t nano_planes_act_bytes(int T);
bool nano_planes_upper(const void* W, const uint16_t* A, float* out, int K, int N, int T, void* act, cudaStream_t st);

}  // namespace strata::nano::nk
