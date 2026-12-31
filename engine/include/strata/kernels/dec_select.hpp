// dec_select.hpp - the block scores and the top-k of a decode window: every key block and every score read once.
//
// For the indexer of qsa.hpp (4 query heads of 128, 4 cells a block), histories up to 278,528 cells.  RDNA only; the Nano shape does not have it.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// block_scores_multi_kernel's scores, the same bits, for nq (1 .. 8) queries over one sequence's keys.  False: not served, nothing launched.
bool dec_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks, float* scores, void* stream);
/// block_topk_wide_kernel's ids.  False: not served, nothing launched.
bool dec_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap, int32_t* ids, void* stream);
/// Runs the top-k once over nothing and waits for it, so that `stream` owns the scratch memory it needs (276 bytes a lane, the most of a
/// window's kernels).  Call it with nothing in flight: the runtime grows a stream's scratch inside a launch and waits there for the earlier
/// launches that use it, which never end when they wait for this same host thread.  False: an error of the card; true where there is no such kernel.
bool dec_select_reserve(void* stream);

}  // namespace strata::kernels
