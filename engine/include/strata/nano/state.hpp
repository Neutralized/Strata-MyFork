// include/strata/nano/state.hpp - NemoChonk-Nano's per-sequence state and stage hand-off sizes: what the session,
// the verify window / commit, the prefix cache, the conversation snapshots and the layer split allocate and copy.
//
// Layouts follow UP (src-nemochonk-base nc_engine.cu GdpState / DsaCache, nc_kernels.cu) so ported kernels index them
// unchanged.  Header-only, GPU-free.
#pragma once

#include "strata/nano/layer_table.hpp"
#include "strata/nano/shape.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::nano {

/// One GDP layer's recurrent state (32 of them, slot = NanoLayer::mixer_ord).  UP nc_engine.cu:3599-3602.
///   ssm   F32  [kGdpVHeads][kGdpVDim][kGdpKDim] = [24][64][128]   (head h, value row j, key column k)
///   conv  bf16 channel-major [C][3] (3 history taps, oldest first), in three parts as UP allocates them:
///         q [3072][3], k [9216][3], v [4608][3]  (conv_bf16 = 16896 * 3 in total, q then k then v)
struct StateDesc {
    int64_t recurrent_floats;   ///< F32 elements of the ssm state
    int64_t conv_bf16;          ///< bf16 elements of the conv history (all three parts)
    int64_t conv_q_bf16, conv_k_bf16, conv_v_bf16;
    constexpr int64_t bytes() const { return recurrent_floats * 4 + conv_bf16 * 2; }
};
inline constexpr StateDesc kGdpState{
    (int64_t) kGdpVHeads * kGdpVDim * kGdpKDim,          // 196608 floats = 768 KiB
    (int64_t) kGdpConvCh * (kGdpConvK - 1),              // 50688 bf16 = 99 KiB
    (int64_t) kGdpQ * (kGdpConvK - 1), (int64_t) kGdpK * (kGdpConvK - 1), (int64_t) kGdpV * (kGdpConvK - 1),
};
static_assert(kGdpState.conv_q_bf16 + kGdpState.conv_k_bf16 + kGdpState.conv_v_bf16 == kGdpState.conv_bf16, "nano: conv parts");

/// One DSA layer's cache (8 trunk layers, slot = NanoLayer::mixer_ord; the MTP block has one more of its own).
/// Per token position, bf16 rows, all kept in VRAM (UP alloc_dsa_cache, --kv bf16):
///   k      [pos][256]    v [pos][256]    (MQA: one KV head, NoPE: no rotation is ever applied)
///   idx_k  [pos][128]    the indexer's LayerNorm'd key, one per position (no pooling: Qwen's 4-cell blocks do not exist)
/// A rejected window row's cells are simply overwritten when the position is processed again: no snapshot needed.
struct DsaState {
    int64_t k_bf16_per_token;
    int64_t v_bf16_per_token;
    int64_t idx_bf16_per_token;
    constexpr int64_t bytes_per_token() const { return 2 * (k_bf16_per_token + v_bf16_per_token + idx_bf16_per_token); }
};
/// --kv: the 16-bit format of K, V and the indexer keys in every DSA cache of the process.  false: bf16 (the default); true: fp16, 11 bits of
/// mantissa instead of 8 and values up to 65504.  Set once by set_kv_f16 (nano_dsa.cu) before anything is allocated; the row sizes are the same.
inline bool g_kv_f16 = false;
bool set_kv_f16(bool on);   ///< false: a card here has no matrix-core attention, which alone reads fp16 (nothing is changed then)
inline constexpr DsaState kDsaState{kDsaKvHeads * kDsaHeadDim, kDsaKvHeads * kDsaHeadDim, kIdxDim};
static_assert(kDsaState.bytes_per_token() == 1280, "nano: 1280 B per DSA layer and token");
/// All trunk DSA layers, per token: 10 KiB (2.5 GiB at 262144 tokens).
inline constexpr int64_t kDsaBytesPerToken = kDsaLayers * kDsaState.bytes_per_token();

/// The wide residual: 3 F32 streams per token, layout [T][kStreams][kHidden] (UP d_streams, nc_embed_to_wide_streams).
/// The stage hand-off of a layer split is exactly this, 36 KiB per token: Nano applies every write inside its block, so
/// there is no pending write or inject to carry (the Qwen hand-off's [R][bo][inj] tail does not exist).
inline constexpr int64_t kStreamFloatsPerToken = (int64_t) kStreams * kHidden;   // 9216
inline constexpr int64_t kHandoffFloatsPerToken = kStreamFloatsPerToken;
inline constexpr bool kHandoffHasPending = false;

/// What a verify window (StateMode::window_ro_save) keeps per GDP layer and window row so the commit can replay the
/// accepted prefix without the trunk: the pre-conv q|k|v row (bf16, conv channel order) and the per-head gate inputs
/// after their projections (alpha: 24 F32, beta: 72 F32).  WP1/WP4 may change this if the port needs more; the size
/// lives here so the session allocates it in one place.
struct GdpReplayDesc {
    int64_t conv_in_bf16;
    int64_t gate_floats;
    constexpr int64_t bytes_per_row() const { return conv_in_bf16 * 2 + gate_floats * 4; }
};
inline constexpr GdpReplayDesc kGdpReplay{kGdpConvCh, kGdpVHeads + kGdpBeta};

/// Per-sequence totals (one card holding everything): GDP states, and DSA bytes for `tokens` positions.
inline constexpr int64_t kGdpStateBytesAll = kGdpLayers * kGdpState.bytes();   // ~27.8 MiB
constexpr int64_t dsa_bytes(int64_t tokens) { return tokens * kDsaBytesPerToken; }

}  // namespace strata::nano
