// dec_attention.hpp - the attention block of a decode window between its products and its block scores, in one launch.  An attention over
// every cell (the MTP drafter's) uses it without the indexer's parts.
//
// For the family of qsa.hpp: query heads and K/V heads of 256, indexer keys of 128 with one key per 4 cells, 64 rotated dimensions, K and V
// stored as fp16 or int8 (kv_q8.hpp).  RDNA only (dec_lanes.cuh); the Nano shape does not have it.
#pragma once

#include <cstdint>

#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"

namespace strata::kernels {

/// What the launch reads and writes for n rows of one sequence (row t's cell: steps[t * kStepCount + kStepPos]).
/// Four parts, each left out where its first pointer is null: the queries (q_full), K and V (k), the indexer's queries (qi) and its keys (key).
struct DecAttnPrepare {
    const float* q_full = nullptr;   ///< [n][n_head][512]: a head's query, then its gate
    const float* q_norm = nullptr;
    float* q = nullptr;              ///< out [n][n_head][256]: normed and rotated
    float* qi = nullptr;             ///< in and out [n][idx_n_head][128]: the indexer's queries, normed and rotated
    const float* qi_norm = nullptr;
    const float* k = nullptr;        ///< [n][n_head_kv][256]: normed, rotated and stored as the cell's K
    const float* k_norm = nullptr;
    const float* v = nullptr;        ///< [n][n_head_kv][256]: stored as the cell's V
    uint16_t* k_pool = nullptr;      ///< an fp16 K/V: its two pools ...
    uint16_t* v_pool = nullptr;
    int8_t* k_q = nullptr;           ///< ... or an int8 one's codes and scales, as kv_append_q8_steps writes them
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    const int32_t* page_table = nullptr;
    KvHostPools host;                ///< the streamed K/V's copy in the host's memory (the same format), or none
    const float* key = nullptr;      ///< [n][128]: the indexer's keys, appended to ...
    const float* key_norm = nullptr;
    QsaIndexerBuffers indexer;       ///< ... these, as native_qsa_indexer_append_steps does
    float* tail_copy = nullptr;      ///< the indexer's tail before the append (3 x 128), or null
    const int32_t* steps = nullptr;
    int64_t max_cells = 0;
};

/// False, and nothing launched, where the kernel does not serve the shape, the K/V's format or the card's build.
bool dec_attn_prepare(const DecAttnPrepare& a, int n, float eps, const QsaShapes& s, const RopeScaling& scaling, void* stream);

}  // namespace strata::kernels
