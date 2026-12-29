// include/strata/nano/prompt_layout.hpp - where a prompt call's working memory lies when every row goes through the fp16 / F32 path
// (scratch.hpp prompt_lean): one region a stage, in which buffers that never hold something at the same time share their bytes.
//
// One table (prompt_items) says for every buffer how big it is and during which steps of a block it holds something.  prompt_layout()
// places them so that two buffers with a step in common never overlap; the loan's price and its carve both use it.  All steps run on
// the stage's one compute stream, so "a step later" means the memory's last reader is done before its next writer starts.
//
// A block is of one of two kinds, the GDP one (its FFN: none, dense or MoE) and the DSA one (always MoE).  Several sub-chunks of a
// layer repeat the kind's steps; what must outlive a sub-chunk is the staged K/V (until kBack) and, in the two-half walk, the rows of
// MoeSave, which are not in this region.  The K/V of a layer leaves the region at kBack, before the experts take its place.
//
// Header-only and GPU-free: tests/nano/nano_prompt_layout_test.cpp plays whole walks on it.
#pragma once

#include "strata/kernels/window_limits.hpp"
#include "strata/nano/layer_table.hpp"
#include "strata/nano/shape.hpp"
#include "strata/nano/state.hpp"
#include "strata/nano/weights.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace strata::nano::prompt {

/// The steps, in the order a block runs them.  G: a GDP block's, S: a DSA block's; the rest is the same for both.
enum PromptStep : int {
    kEmbed,                                    ///< the token rows on their way into the streams, before the first block
    // the first launch of a block reads the streams and does the write the block before left (BlockCtx::carry): its updates are read here.
    // "After0": the block before had no FFN, so it left the mixer's update, else the FFN's
    kGReadAfter0, kGRead, kGRouter, kGLatent, kGIn, kGConv, kGRec, kGNorm, kGOut, kGWrite, kGUp, kGDown, kGAdd,
    kSStageAfter0, kSReadAfter0, kSStage,      ///< kSStage: the layer's cells from the host copy, queued in front of its first launch
    kSRead, kSRouter, kSLatent, kSIn, kSPre, kSQin, kSQuery, kSScore, kSAttn, kSOut, kSWrite, kSUp, kSDown, kSAdd,
    kSBack,                                    ///< the layer's new cells to the host copy, its last ones to the slots
    kRunExperts, kCombine, kRoutedNorm, kGRoutedUp, kSRoutedUp, kRoutedWrite,
    kPromptSteps
};
constexpr uint64_t step(PromptStep s) { return uint64_t(1) << s; }
constexpr uint64_t steps(PromptStep a, PromptStep b) { return ((uint64_t(2) << b) - 1) & ~((uint64_t(1) << a) - 1); }

enum PromptItem : int {
    kIAlways,                                  ///< what a call of up to 8 rows (a prompt's tail) uses, small: at no other buffer's place
    kIEmb, kIMix, kIShared, kIRouted, kIStage, kIInter, kIParts, kIAccum, kILatentNorm,
    kGNormed, kGShortcut, kGRouterLogits, kGDeq, kGF32, kGWy, kGQ, kGK, kGV, kGGate, kGGates, kGQc, kGKc, kGVc, kGO32, kGONorm, kGFfnIn, kGInner,
    kSNormed, kSShortcut, kSRouterLogits, kSDeq, kSF32, kSQ, kSK, kSV, kSIdxK, kSIdxW, kSQinRows, kSIdxQ, kSLists, kSTopk, kSO, kSFfnIn, kSInner,
    kPromptItems
};

struct PromptNeed {
    int64_t T = 0;                 ///< the rows of one block call: the chunk
    int64_t cells = 0;             ///< the context
    size_t stage_bytes = 0;        ///< one DSA layer's staged K/V (the cells the request fills), 0: it is not staged here
    bool first = false;            ///< the stage embeds
    bool wy = false;               ///< the GDP's recurrence may run in blocks of 32 rows (prompt_wy(): not on gfx12), which takes a workspace
};
struct PromptBuffer { size_t bytes; uint64_t live; };

/// kIAlways: F32 updates [8][3][3072] and SSM output [8][1536], decay and beta [16][96], the recurrence's 24 counters, q8_1 rows [8][12288]; up to
/// 8 parts, each 256-aligned
inline constexpr size_t kPromptMixFloats = 8 * (size_t) (3 * kHidden + kGdpO), kPromptGateFloats = (size_t) strata::kernels::kWindowMaxT * (kGdpVHeads + kGdpBeta);
inline constexpr size_t kPromptXqBytes = 8 * (size_t) (kDenseFF / 32) * 36;
/// Rounded copies (fp16) of a product's inputs that are read again afterwards, 4096 rows at a time; F32 rows of any product of up to 8 rows
constexpr size_t prompt_f32_floats(int64_t T) { return std::max((size_t) std::min<int64_t>(T, 4096) * kHidden / 2, (size_t) std::min<int64_t>(T, 8) * kGdpFusedRows); }
/// A weight is unpacked in slices of at most so many values, which are still in the card's cache when the product reads them
inline constexpr size_t kPromptSlice = (size_t) 4096 * kHidden;
inline constexpr size_t kPromptGdpWeight = std::min((size_t) kGdpFusedRows * kHidden, kPromptSlice);
inline constexpr size_t kPromptDsaWeight = std::min((size_t) std::max<int>(kDsaFusedRows, kSharedFF) * kHidden, kPromptSlice);
/// The GDP's recurrence in blocks of 32 rows takes as many a launch as fit its workspace
constexpr size_t prompt_wy_bytes(int64_t T) { return std::max((size_t) kGdpFusedRows * kHidden * 2, (size_t) T * 4 * (kDenseFF + kHidden)); }
/// The experts' neurons between their two products: entries at a time.  At least T, so the entries of one expert are never cut.  A batch more
/// costs about 30 us a layer, half the buffer saves some 40 slots of the expert cache's loan
constexpr size_t prompt_inter_rows(int64_t T) { return (size_t) std::min<int64_t>(T * kTopK, std::max<int64_t>(4 * T, 10240)); }
/// The indexer's selection (nano_dsa_select): a row's list holds up to twice the keys it picks, 8 bytes each (its bound and count included), whatever
/// the context.  Calls of more than 4096 rows select in parts
inline constexpr int kPromptListKeys = 2 * kIdxTopK;
inline constexpr size_t kPromptListRow = (size_t) kPromptListKeys * 8, kPromptListBytes = 4096 * kPromptListRow;

constexpr std::array<PromptBuffer, kPromptItems> prompt_items(const PromptNeed& n) {
    const size_t T = (size_t) n.T, bf = 2, f32 = 4, H = kHidden;
    const uint64_t after0 = step(kGReadAfter0) | step(kSStageAfter0) | step(kSReadAfter0), after = step(kGRead) | step(kSStage) | step(kSRead);
    std::array<PromptBuffer, kPromptItems> b{};
    b[kIAlways] = {(kPromptMixFloats + kPromptGateFloats + kGdpVHeads) * f32 + kPromptXqBytes + 8 * 256, ~uint64_t(0)};
    b[kIEmb] = {n.first ? T * H * bf : 0, step(kEmbed)};
    // the updates of the streams; the last one of a block may wait for the next block's first launch
    b[kIMix] = {T * H * f32, steps(kGOut, kGWrite) | steps(kSOut, kSWrite) | after0};
    b[kIShared] = {T * H * f32, steps(kGDown, kGAdd) | steps(kSDown, kSBack) | steps(kRunExperts, kRoutedWrite) | after};
    b[kIRouted] = {T * H * f32, steps(kGRoutedUp, kRoutedWrite) | after};
    b[kIStage] = {n.stage_bytes, steps(kSStageAfter0, kSBack)};
    b[kIInter] = {prompt_inter_rows(n.T) * kExpertFF * bf, step(kRunExperts)};
    b[kIParts] = {T * kTopK * kLatent * f32, steps(kRunExperts, kCombine)};
    b[kIAccum] = {T * kLatent * f32, steps(kCombine, kRoutedNorm)};
    b[kILatentNorm] = {T * kLatent * bf, steps(kRoutedNorm, kSRoutedUp)};
    // ---- a GDP block
    b[kGNormed] = {T * H * bf, steps(kGReadAfter0, kGIn)};
    b[kGShortcut] = {T * H * bf, steps(kGReadAfter0, kGLatent)};
    b[kGRouterLogits] = {T * kExperts * f32, step(kGRouter)};
    b[kGDeq] = {kPromptGdpWeight * bf, step(kGLatent) | step(kGIn) | step(kGOut) | steps(kGUp, kGDown) | step(kGRoutedUp)};
    b[kGF32] = {prompt_f32_floats(n.T) * f32, step(kGLatent) | step(kGIn) | steps(kGUp, kGDown)};
    b[kGWy] = {n.wy ? prompt_wy_bytes(n.T) : 0, step(kGRec)};
    b[kGQ] = {T * kGdpQ * bf, steps(kGIn, kGConv)};
    b[kGK] = {T * kGdpK * bf, steps(kGIn, kGConv)};
    b[kGV] = {T * kGdpV * bf, steps(kGIn, kGConv)};
    b[kGGate] = {T * kGdpO * bf, steps(kGIn, kGNorm)};
    b[kGGates] = {T * (kGdpVHeads + kGdpBeta) * f32, steps(kGIn, kGRec)};
    b[kGQc] = {T * kGdpQ * bf, steps(kGConv, kGRec)};
    b[kGKc] = {T * kGdpK * bf, steps(kGConv, kGRec)};
    b[kGVc] = {T * kGdpV * bf, steps(kGConv, kGRec)};
    b[kGO32] = {T * kGdpO * f32, steps(kGRec, kGNorm)};
    b[kGONorm] = {T * kGdpO * bf, steps(kGNorm, kGOut)};
    b[kGFfnIn] = {T * H * bf, steps(kGWrite, kGUp)};
    b[kGInner] = {T * kDenseFF * bf, steps(kGUp, kGDown)};
    // ---- a DSA block
    b[kSNormed] = {T * H * bf, step(kSReadAfter0) | steps(kSRead, kSQin)};
    b[kSShortcut] = {T * H * bf, step(kSReadAfter0) | steps(kSRead, kSLatent)};
    b[kSRouterLogits] = {T * kExperts * f32, step(kSRouter)};
    b[kSDeq] = {kPromptDsaWeight * bf, step(kSLatent) | step(kSIn) | steps(kSQin, kSQuery) | step(kSOut) | steps(kSUp, kSDown) | step(kSRoutedUp)};
    b[kSF32] = {prompt_f32_floats(n.T) * f32, step(kSLatent) | step(kSIn) | steps(kSQin, kSQuery) | steps(kSUp, kSDown)};
    b[kSQ] = {T * kDsaQ * bf, steps(kSIn, kSAttn)};
    b[kSK] = {T * kDsaHeadDim * bf, steps(kSIn, kSPre)};
    b[kSV] = {T * kDsaHeadDim * bf, steps(kSIn, kSPre)};
    b[kSIdxK] = {T * kIdxDim * bf, steps(kSIn, kSPre)};
    b[kSIdxW] = {T * kIdxHeads * bf, steps(kSIn, kSScore)};
    b[kSQinRows] = {T * H * bf, steps(kSQin, kSQuery)};
    b[kSIdxQ] = {T * kIdxHeads * kIdxDim * bf, steps(kSQuery, kSScore)};
    b[kSLists] = {std::min(T * kPromptListRow, kPromptListBytes), step(kSScore)};
    b[kSTopk] = {T * kIdxTopK * sizeof(int32_t), steps(kSScore, kSAttn)};
    b[kSO] = {T * kDsaQ * bf, steps(kSAttn, kSOut)};
    b[kSFfnIn] = {T * H * bf, steps(kSWrite, kSUp)};
    b[kSInner] = {T * kSharedFF * bf, steps(kSUp, kSDown)};
    return b;
}

struct PromptLayout {
    std::array<size_t, kPromptItems> at{}, bytes{};   ///< 256-aligned; bytes 0: the buffer is not there
    size_t total = 0;
};

/// The biggest first, each at the lowest place that is free during all of its steps.
constexpr PromptLayout prompt_layout(const PromptNeed& n) {
    const std::array<PromptBuffer, kPromptItems> item = prompt_items(n);
    PromptLayout l;
    std::array<int, kPromptItems> order{};
    for (int i = 0; i < kPromptItems; ++i) {
        l.bytes[(size_t) i] = (item[(size_t) i].bytes + 255) / 256 * 256;
        int k = i;
        for (; k > 0 && l.bytes[(size_t) order[(size_t) k - 1]] < l.bytes[(size_t) i]; --k) order[(size_t) k] = order[(size_t) k - 1];
        order[(size_t) k] = i;
    }
    const auto shares = [&](int a, int b) { return a != b && l.bytes[(size_t) a] != 0 && (item[(size_t) a].live & item[(size_t) b].live) != 0; };
    for (int o = 0; o < kPromptItems; ++o) {
        const int i = order[(size_t) o];
        if (l.bytes[(size_t) i] == 0) break;
        size_t at = 0;
        for (bool moved = true; moved;) {
            moved = false;
            for (int p = 0; p < o; ++p) {
                const int q = order[(size_t) p];
                if (!shares(q, i) || at + l.bytes[(size_t) i] <= l.at[(size_t) q] || l.at[(size_t) q] + l.bytes[(size_t) q] <= at) continue;
                at = l.at[(size_t) q] + l.bytes[(size_t) q];
                moved = true;
            }
        }
        l.at[(size_t) i] = at;
        l.total = std::max(l.total, at + l.bytes[(size_t) i]);
    }
    return l;
}

/// The region's bytes.
constexpr size_t prompt_region_bytes(const PromptNeed& n) { return prompt_layout(n).total; }

/// `whole` (its staged K/V holds every cell) for a request that ends at cell `end` (0: not known): the K/V of the cells up to there, on a grid.
/// A smaller buffer can make the first fit above a larger region; the whole one stays then, since the start's loan was sized with it.
constexpr PromptNeed prompt_need_to(const PromptNeed& whole, int64_t end) {
    const int64_t cells = (end + 4095) / 4096 * 4096;
    if (end <= 0 || cells >= whole.cells || whole.stage_bytes == 0) return whole;
    PromptNeed n = whole;
    n.stage_bytes = whole.stage_bytes / (size_t) whole.cells * (size_t) cells;
    return prompt_region_bytes(n) <= prompt_region_bytes(whole) ? n : whole;
}

/// The device buffers of a stage's prompt path in front of its staging slots, in the loan's order: take(which, bytes) for each.  The loan's
/// price, its first carve and a new one all read this one list.
/// (With `lean` the embedding rows, the experts' rows and the staged K/V take turns with the blocks' working memory in kNbScratch.)
enum PromptBuf { kNbScratch, kNbStreams, kNbEmb, kNbH, kNbParts, kNbInter, kNbGptr, kNbGstart, kNbEtok, kNbEdst, kNbGcount, kNbLat, kNbIds, kNbWts, kNbKvStage, kNbCount };
inline constexpr int kPromptMaxRounds = 64;                                      ///< the rounds a layer's streamed experts may take
/// The batches a layer's experts run in: two that follow each other in a round hold more than prompt_inter_rows entries together, so there
/// are fewer than 2 * 10 / 4 beside one a round and the one in front of them
inline constexpr int kPromptMaxBatches = kPromptMaxRounds + 1 + kTopK;
inline constexpr size_t kPromptCountBytes = (size_t) kPromptMaxBatches * 4;
struct PromptLoan {
    PromptNeed need;               ///< the region's (its T may be above the chunk's)
    int64_t T = 0, rows = 0;       ///< the chunk; the rows of a super-chunk
    bool last = false;             ///< the stage reads the head
    bool lean = true;              ///< prompt_lean(); else scratch_bytes is the old scratch's
    size_t scratch_bytes = 0;
    size_t stage_bytes = 0;        ///< a staging pool of its own beside the region
};
template <typename F>
constexpr void prompt_buffers(const PromptLoan& p, F&& take) {
    const size_t T = (size_t) p.T, ent = T * kTopK, grp = ent + kExperts + 1, R = (size_t) p.rows;
    take(kNbScratch, p.lean ? prompt_region_bytes(p.need) : p.scratch_bytes);
    take(kNbStreams, R * kHandoffFloatsPerToken * 4);                      // a layer-major super-chunk's rows (or a chunk's)
    if (p.need.first && !p.lean) take(kNbEmb, T * kHidden * 2);
    if (p.last || !p.lean) take(kNbH, R * kHidden * 2);                    // the final h: the last stage (a walk of bf16 updates parks rows there)
    if (!p.lean) { take(kNbParts, ent * kLatent * 4); take(kNbInter, ent * kExpertFF * 2); }
    take(kNbGptr, grp * 8);
    take(kNbGstart, (grp + 1) * 4);
    take(kNbEtok, ent * 4);
    take(kNbEdst, ent * 4);
    take(kNbGcount, kPromptCountBytes);
    take(kNbLat, R * kLatent * 2);                                         // the two-half walk: latents, routing
    take(kNbIds, R * kTopK * 4);
    take(kNbWts, R * kTopK * 4);
    if (p.stage_bytes > 0) take(kNbKvStage, p.stage_bytes);                // KV streaming: one DSA layer's staging pool (take_stage)
}

/// Chunks are laid out on this grid, a chunk between two steps like the next one.
constexpr int64_t prompt_grid(int64_t chunk) { return (std::max<int64_t>(chunk, 1) + 255) / 256 * 256; }
/// What the start's loan holds in front of its staging slots: the most `front(chunk)` of any chunk a request may be read in, up to the
/// start's own.  The region does not grow evenly (3,840 rows need more than 4,096), so a request could else lend a few slots more than the
/// start, and those slots' experts have no copy in RAM.
template <typename Front>
constexpr uint64_t prompt_start_front(int64_t chunk, Front&& front) {
    uint64_t most = front(chunk);
    for (int64_t c = 256; c < prompt_grid(chunk); c += 256) most = std::max(most, front(c));
    return most;
}

/// The staging slots a stage's prompt path needs, at most `cap` and at least 16: the most experts any of its layers [lo, hi) misses once the
/// loan with these slots has taken the tail of the stage's expert cache.  `host_res`: the cache slot of each (layer, expert), negative where
/// none holds it; `first_lent(s)`: the cache's first lent slot with s staging slots.  More staging slots lend more, so a layer misses no
/// fewer: the count only climbs, to the smallest one that is enough (or to the cap: the experts then stream in rounds).
template <typename FirstLent>
int prompt_staging_slots(const int32_t* host_res, int64_t lo, int64_t hi, int cap, FirstLent&& first_lent) {
    for (int s = std::min(16, cap);;) {
        const int64_t first = first_lent(s);
        int most = s;
        for (int64_t l = lo; l < hi; ++l) {
            if (!has_moe((int) l)) continue;
            int held = 0;
            for (int64_t e = 0; e < kExperts; ++e) {
                const int32_t slot = host_res[l * kExperts + e];
                held += slot >= 0 && slot < first ? 1 : 0;
            }
            most = std::max(most, kExperts - held);
        }
        if (most == s || most >= cap) return std::min(most, cap);
        s = most;
    }
}

constexpr bool dsa_blocks_are_moe() {
    for (int l = 0; l < kLayers; ++l)
        if (is_dsa(l) && !has_moe(l)) return false;
    return true;
}
static_assert(dsa_blocks_are_moe(), "prompt_layout: a DSA block without experts needs steps of its own");
static_assert(kPromptSteps < 63);

/// The rows of a layer-major super-chunk for a read of `n` tokens with room for `cap` rows: the whole read where it fits, else even
/// super-chunks in 256-token steps, their count rounded to the nearest of n / target (a tail of a few hundred rows streams every expert
/// again: 16.6K as 8192 + 8192 + 215 cost +2.7 s, as 3 x 5.6K +1.4 s) and as many as the cap needs.  Not monotone in n: 15,361 tokens are
/// read in shorter super-chunks than 15,360, so a loan for several reads holds the most of them, not those of the longest.
/// Given room for exactly the rows it answers for a cap, it answers the same rows again.
constexpr int64_t prompt_super_chunk(int64_t n, int64_t cap, int64_t target, bool even) {
    if (n <= cap) return n;
    if (!even) return cap;
    const int64_t k = std::max<int64_t>({1, (n + target / 2) / target, (n + cap - 1) / cap});
    return std::min(cap, ((n + k - 1) / k + 255) / 256 * 256);
}

}  // namespace strata::nano::prompt
