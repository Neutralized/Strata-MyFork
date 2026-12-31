// The selection of a prompt read without a table of scores (qsa_prompt_select.cu): matrix cores of gfx12.
#pragma once

#include <cstdint>

#include "strata/kernels/qsa.hpp"

namespace strata::kernels {

inline constexpr int64_t kPromptSelectRows = 2048;   ///< the most queries of one call

#if defined(STRATA_NANO)   // (Nano has its own: nano_dsa_select)
inline bool qsa_prompt_select_on(int64_t) { return false; }
inline uint64_t qsa_prompt_select_bytes(int64_t) { return 0; }
inline bool qsa_prompt_select(const float*, const float*, const int32_t*, int64_t, int64_t, int64_t, const QsaShapes&, int32_t*, void*, void*) { return false; }
#else
/// Whether every visible card can run it, for up to `max_blocks` blocks (STRATA_SELECT_OLD=1 or STRATA_SELECT_WMMA=0: no).
bool qsa_prompt_select_on(int64_t max_blocks);
/// The scratch of a call with nq queries.
uint64_t qsa_prompt_select_bytes(int64_t nq);

/// ids [nq, cap]: each query's cells, ascending - exactly those qsa_block_topk takes from qsa_block_scores (the FP32 scores that decode uses, not the
/// matrix-core scorer's).  `steps`: the queries' step values, `n_bid_last` the last query's kStepNBid (they rise).  `scratch`: 16-byte aligned; after
/// the launches its first nq integers hold how many blocks each query's list took, or -1 where the query was searched in full.
/// False (nothing launched): not this geometry.
bool qsa_prompt_select(const float* pooled, const float* q_idx, const int32_t* steps, int64_t nq, int64_t n_bid_last, int64_t cap, const QsaShapes& s,
                       int32_t* ids, void* scratch, void* stream);
#endif

}  // namespace strata::kernels
