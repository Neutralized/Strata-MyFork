// include/strata/nano/layer_api.hpp - the one entry every engine site calls for a NemoChonk-Nano block, and the MTP block.
//
// The Nano build swaps the architecture and keeps the machinery: the eager path (layer.cpp), the verify window and its
// commit (verify.cpp), the prompt (prefill.cpp, chunk-major and layer-major) and the MTP drafter (mtp.cpp) each REPLACE
// their Qwen layer body with `nano::block`.  Everything around it - captured graphs, pipeline windows, the layer split,
// the expert tiers (resident / cache / split-pin / CPU pool), the prefix cache, the server - keeps working on the same
// buffers, because the block reads and writes only what is described here.
//
// The math is UP's (src-nemochonk-base engine/src/nemochonk, nc_engine.cu forward ~4540-4680):
//   1. MoE layer: r = rms(wide_read(streams, hc_moe_read), ffn_pre_exp_norm)  [PRE-mixer]  -> sigmoid router + bias,
//      top-10, normalized * 3.16; xl = latent_down(r) (3072 -> 768).  ExpertRunner::begin is called here, so the CPU
//      pool / doorbell can start while the mixer runs.
//   2. x = rms(wide_read(streams, hc_attn_read), attn_norm); mixer (GDP or DSA); wide_write(streams, out, hc_attn_*).
//   3. Dense layer: x = rms(wide_read(streams, hc_ffn_read), ffn_norm); up -> ClampedReLU2 -> down; wide_write.
//      MoE layer: shared expert on rms(wide_read(streams, hc_ffn_read), ffn_norm); ExpertRunner::finish gives the
//      routed latent sum; routed = latent_up(rms(sum, ffn_routed_norm)); wide_write(streams, routed + shared, hc_ffn_*).
//      None layer: nothing after the mixer.
//
// GPU-free header: device pointers are raw (bf16 = uint16_t bits), the stream is a void* holding the cudaStream_t /
// hipStream_t.  The weights and scratch are opaque here: WP2 defines `LayerWeights`, WP1 defines `Scratch`.
#pragma once

#include "strata/nano/layer_table.hpp"
#include "strata/nano/shape.hpp"
#include "strata/nano/state.hpp"

#include <cstdint>
#include <string>

namespace strata::nano {

/// How a block treats the sequence state.  The trunk's three state uses, as the Qwen engine has them:
enum class StateMode : uint8_t {
    /// Prompt chunks and plain decode: GDP conv + ssm advance over all T rows; K/V and idx-K written at pos0..pos0+T-1.
    update = 0,
    /// Verify window (T <= kWindowMaxT): K/V and idx-K written for all T rows (later overwritten if rejected); the GDP
    /// state is READ, never written - each row runs on the state advanced by the window's earlier rows in registers /
    /// scratch - and each row's replay inputs (kGdpReplay) go to BlockCtx::gdp.replay at row `replay_row0 + t`.
    window_ro_save = 1,
    /// Commit of a verify window: advance the GDP state over the first `keep` rows from the saved replay inputs.  No
    /// mixer output, no FFN, no stream write; DSA layers do nothing (their cells are already written).
    commit_replay = 2,
};

/// The wide residual for T tokens: F32 [T][kStreams][kHidden], read and written in place.  Also the stage hand-off.
struct StreamsBuf {
    float* d = nullptr;
    int64_t row_stride = kStreamFloatsPerToken;   ///< floats between tokens (a hand-off ring may use a larger stride)
};

/// One GDP layer's state (slot NanoLayer::mixer_ord), layouts in state.hpp.
struct GdpStateRef {
    float* ssm = nullptr;          ///< F32 [24][64][128]
    uint16_t* conv_q = nullptr;    ///< bf16 [3072][3]
    uint16_t* conv_k = nullptr;    ///< bf16 [9216][3]
    uint16_t* conv_v = nullptr;    ///< bf16 [4608][3]
    void* replay = nullptr;        ///< window_ro_save writes / commit_replay reads: rows of kGdpReplay.bytes_per_row()
    int replay_row0 = 0;           ///< the window's first row in `replay` (pipelined slot groups use hbase)
};

/// One DSA layer's cache (slot NanoLayer::mixer_ord, or the MTP block's own).
/// KV streaming of a DSA layer (the Qwen4 engine's QSA KV streaming, kernels/kv_stream.hpp, with one cell a page): the
/// authoritative K/V of every cell in pinned, device-mapped host memory (identity layout [capacity][256]); VRAM holds
/// `n_slots` cells and the residency map.  The map's arrays mirror strata::kernels::KvStreamMap (this header stays
/// GPU-free); session.hpp's nano_dsa_map() builds one from them.
struct DsaStreamRef {
    uint16_t* host_k = nullptr;    ///< bf16 [capacity][256], device-mapped pointer into pinned RAM
    uint16_t* host_v = nullptr;
    uint8_t* host_cpu_base = nullptr;      ///< the allocation both lie in, as the CPU addresses it, as the card does, and its bytes
    uint8_t* host_device_base = nullptr;
    uint64_t host_bytes = 0;
    int32_t* page_table = nullptr; ///< (capacity,) cell -> slot, or -1
    int32_t* slot_block = nullptr; ///< (n_slots,) the KvStreamMap arrays
    int32_t* slot_stamp = nullptr;
    int32_t* slot_ref = nullptr;
    int32_t* ctl = nullptr;
    int32_t* miss_block = nullptr;
    int32_t* miss_slot = nullptr;
    int64_t n_slots = 0;
    bool on() const { return host_k != nullptr; }
};

struct DsaStateRef {
    uint16_t* k = nullptr;         ///< bf16 [capacity][256]; streamed: the VRAM slots [n_slots][256] (or `stage_k`)
    uint16_t* v = nullptr;         ///< bf16 [capacity][256]; streamed: the VRAM slots [n_slots][256] (or `stage_v`)
    uint16_t* idx_k = nullptr;     ///< bf16 [capacity][128] (always in VRAM: the indexer scans every key)
    int64_t capacity = 0;          ///< positions allocated
    DsaStreamRef stream;           ///< on(): the K/V is streamed (k / v are the slots)
    /// A streamed layer on the prompt path: [0, pos0) of the host copy staged into this full-layer pool (identity layout)
    /// by the caller; the block's readers read it as an unstreamed cache, its append writes it as well as the host copy
    /// (unless `stage_host_by_dma`: the caller copies the rows there) and the resident slots.  Null: reads resolve.
    uint16_t* stage_k = nullptr;
    uint16_t* stage_v = nullptr;
    bool stage_host_by_dma = false;
};

/// The routed experts' shape: what the expert tiers (GPU grouped kernels, expert cache, CPU pool, packer) store and run.
/// Nano: gate-less MXFP4 up [768 -> 4096], ClampedReLU2(16), MXFP4 down [4096 -> 768]; the expert works in the latent.
enum class ExpertAct : uint8_t { SwiGLU = 0, ClampedReLU2 = 1 };
struct ExpertShape {
    bool has_gate;           ///< false: up only (no gate matrix, no gate row in the pack)
    uint32_t up_type;        ///< GGUF type id of ffn_up_exps (39 = MXFP4)
    uint32_t down_type;      ///< GGUF type id of ffn_down_exps (39 = MXFP4)
    int n_in;                ///< input width (= kLatent, not kHidden)
    int n_out;               ///< output width (= kLatent)
    int n_ff;                ///< hidden width
    ExpertAct act;
    float act_clamp;         ///< ClampedReLU2's clamp scale
};
inline constexpr uint32_t kGgufMxfp4 = 39;
inline constexpr ExpertShape kExpertShape{false, kGgufMxfp4, kGgufMxfp4, kLatent, kLatent, kExpertFF, ExpertAct::ClampedReLU2, kClamp};

/// The routed-expert call of one MoE block, handed to the machinery (expert tiers + CPU pool).  All device pointers.
struct ExpertCall {
    int layer = 0;                     ///< 0..39
    int moe_ord = 0;                   ///< NanoLayer::moe_ord: the expert table / cache row
    int T = 0;
    const uint16_t* latent_in = nullptr;   ///< bf16 [T][768]: latent_down(rms(pre-mixer read)) - the experts' input
    const int32_t* ids = nullptr;          ///< [T][10] expert ids, selection by sigmoid + exp_probs_b
    const float* weights = nullptr;        ///< [T][10] sigmoid scores (no bias), normalized, * 3.16
    float* latent_out = nullptr;           ///< F32 [T][768]: sum_k weights * expert_k(latent_in), written by `begin` or `finish` unless *normed_done
    void* stream = nullptr;
    /// Optional (normed null: not offered): what the block does with latent_out next, its RMS norm with the weights norm_w into normed
    /// [T][768].  A runner that does this itself, in begin or finish, sets *normed_done and may leave latent_out alone.
    const uint16_t* norm_w = nullptr;
    uint16_t* normed = nullptr;
    float norm_eps = 0.0f;
    bool* normed_done = nullptr;
};

/// The machinery's side of the MoE.  `begin` is enqueued right after the router (before the mixer): publish misses to
/// the CPU ring, start GPU hits.  `finish` is enqueued after the shared expert: wait for the CPU rows and combine into
/// latent_out, or into `normed` where that is offered.  Both enqueue work on call.stream (graph-capturable when the tier is); false with `err` on failure.
struct ExpertRunner {
    void* user = nullptr;
    bool (*begin)(void* user, const ExpertCall& call, std::string& err) = nullptr;
    bool (*finish)(void* user, const ExpertCall& call, std::string& err) = nullptr;
};

/// What a MoE block's first half leaves for its second (block_mix / block_experts), one per call of a layer-major walk.
struct MoeSave {
    uint16_t* latent_in = nullptr;    ///< device bf16 [T][768]
    int32_t* ids = nullptr;           ///< device [T][10]
    float* weights = nullptr;         ///< device [T][10]
    uint16_t* shared_out = nullptr;   ///< device bf16 [T][3072]
};

struct LayerWeights;   ///< WP2: one block's device weights (norms, hc read/write/mix, mixer, dense / shared / router / latent)
struct Scratch;        ///< WP1: per-device activation scratch sized for the largest T the caller runs

/// A block's last write of the streams, left to the next block's first launch (BlockCtx::carry).  The updates lie in the scratch.
struct StreamWrite {
    const void* update = nullptr;     ///< [T][3072]; null: nothing is left
    const void* extra = nullptr;      ///< added to it, or null
    const float* write = nullptr;
    const float* mix = nullptr;
    bool f32 = false;                 ///< the updates are F32, else bf16
};

/// Everything one block call needs besides the layer row.  The caller (eager / verify / commit / prefill / lm / split
/// stage) owns all of it; `block` never allocates.
struct BlockCtx {
    void* stream = nullptr;                 ///< cudaStream_t / hipStream_t
    const LayerWeights* w = nullptr;        ///< this layer's weights
    Scratch* scratch = nullptr;
    StreamsBuf streams;                     ///< in/out, T rows
    GdpStateRef gdp;                        ///< used when row.mixer == GDP
    DsaStateRef dsa;                        ///< used when row.mixer == DSA
    ExpertRunner experts;                   ///< used when row.ffn == MoE
    const int32_t* pos_d = nullptr;         ///< optional device [T] positions (a captured graph reads them); else pos0 + t
    int keep = 0;                           ///< commit_replay: rows to make permanent (1..T)
    /// Optional, one for a row of block() calls on the same stream, scratch and T with nothing recorded between them: a write the block
    /// before left is done with this block's first read of the streams, in one launch.  `carry_out`: this block may leave its own - never
    /// when anything but the next block reads the streams (the head, a hand-off, a trace).
    StreamWrite* carry = nullptr;
    bool carry_out = false;
    /// Optional, a stage's borders, mapped rows as the streams' (contiguous, 16-byte aligned).  `rows_in`: the first block takes the streams from
    /// there (they are on the card afterwards).  `rows_out`: the last block's streams go there, and the card's are not to be read after it.
    const float* rows_in = nullptr;
    float* rows_out = nullptr;
    /// Measurement only (the prompt path's STRATA_NANO_PF_KINDS=1; nullptr everywhere else, and never set while a graph is
    /// captured): called with a BlockKind before each part of the block is enqueued, on the block's stream.
    void (*mark)(void* user, int kind, void* stream) = nullptr;
    void* mark_user = nullptr;
};
/// The parts a BlockCtx::mark names (a part lasts until the next mark)
enum BlockKind : int { kKindHc = 0, kKindRouter, kKindGdp, kKindDsa, kKindDense, kKindShared, kKindExpBegin, kKindExpFinish,
                       kKindRoutedUp, kKindOut, kKindCount };

/// Runs one trunk block for T tokens at positions pos0 .. pos0+T-1 (T >= 1; window modes T <= kWindowMaxT).
/// Enqueue-only (no host sync inside, except what the ExpertRunner does), so it can be captured into a graph.
bool block(BlockCtx& ctx, const NanoLayer& row, int T, int64_t pos0, StateMode mode, std::string& err);
/// The same MoE block in two halves (StateMode::update only): router, mixer and shared expert, then the routed experts and the
/// write.  A walk runs the first for all of a layer's sub-chunks, then the second for all: same values, but the layer's
/// streamed experts travel while every mixer runs.
bool block_mix(BlockCtx& ctx, const NanoLayer& row, int T, int64_t pos0, const MoeSave& save, std::string& err);
bool block_experts(BlockCtx& ctx, const NanoLayer& row, int T, const MoeSave& save, std::string& err);

/// The MTP head block (mtp-*.gguf, blk.40): input the next tokens' embeddings and the trunk's FINAL NORMED h
/// (bf16 [T][3072], i.e. what the LM head reads), x = eh_proj(concat(rms(emb, enorm), rms(h, hnorm))) (6144 -> 3072),
/// then ONE bf16 residual (no wide streams): DSA mixer with its own indexer and cache, latent MoE whose router reads
/// rms(x_res, ffn_pre_exp_norm) (shortcut), shared expert; out_h = rms(residual, final norm) for the shared LM head.
/// UP nc_engine.cu run_mtp_batch:3009-3051.
struct MtpCtx {
    /// Rows a call whose router (nc_kquant_linear_f32) takes each row by itself; more go on matrix cores together, whose sums round otherwise.
    static constexpr int kRowwise = 6;
    void* stream = nullptr;
    const LayerWeights* w = nullptr;        ///< the MTP block's weights (WP2 loads them from the MTP GGUF)
    Scratch* scratch = nullptr;
    const void* tok_table = nullptr;        ///< the Q8_0 token_embd rows (kVocab x kTokenRowBytes, 16-byte aligned; on this card or mapped)
    const int32_t* tok = nullptr;           ///< device [T]: the tokens, whose rows go exactly into the first norm; below 0: row t of `emb`
    const uint16_t* emb = nullptr;          ///< [T][3072] in the activations' 16 bits: embeddings without a token (a picture's); every row's without a tok_table
    const uint16_t* h_in = nullptr;         ///< bf16 [T][3072] the trunk's (or previous draft step's) final normed h
    uint16_t* h_out = nullptr;              ///< bf16 [T][3072] normed h for the LM head and the next draft step; null: only the rows' K, V and indexer keys
    const int32_t* h_row = nullptr;         ///< optional device word, read when the block runs: h_out gets this row only, as its row 0
    /// Optional, with device positions and no h_row: the device word that holds the last row's position.  Then only that row goes past its K,
    /// V and indexer key (attention, experts) and h_out gets it alone, as row 0:
    /// the bits it has among up to kRowwise rows.
    const int32_t* last_pos = nullptr;
    void* h_act = nullptr;                  ///< optional (draft_head_act), one row in h_out only: also its activations for the drafter's head
    DsaStateRef dsa;                        ///< the MTP block's own DSA cache
    ExpertRunner experts;                   ///< the MTP experts are one extra expert-table row (moe_ord = kMoeLayers)
};
bool mtp_block(MtpCtx& ctx, int T, int64_t pos0, std::string& err);

}  // namespace strata::nano
