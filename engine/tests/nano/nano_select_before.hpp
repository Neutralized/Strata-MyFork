// tests/nano/nano_select_before.hpp - a prompt's selection in two launches a tile, as it was before nano_dsa_select (nano_select_before.cu)
#pragma once
#include "nano_kernels.cuh"

namespace strata::nano::nk {
/// scores[t * stride + j] for j <= pos_start + t (4 heads x 128)
void nano_dsa_scores_wmma(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k, float* scores, int stride,
                          int pos_start, int T, cudaStream_t st);
/// k_dsa_radix_topk's output for T rows (`stride` a multiple of 4)
void nano_dsa_topk_rows(const float* scores, int stride, int32_t* out, int pos_start, int T, int topk, cudaStream_t st);
}  // namespace strata::nano::nk
