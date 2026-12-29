// include/strata/kernels/nano_experts.hpp - NemoChonk-Nano's routed experts on the GPU (WP3a): MXFP4 (GGUF type 39),
// gate-less up [768 -> 4096], ClampedReLU2(16), down [4096 -> 768], bf16 activations in.
//
// The arithmetic is UP's grouped kernels (src-nemochonk-base engine/src/nemochonk/nc_kernels.cu
// k_mxfp4_w1_act_grouped / k_mxfp4_w2_accum_grouped, the non-sm_120 path): per weight row 8 lanes (up) or 32 lanes
// (down) stride over the 32-value blocks, w = e2m1x2(nibble) * (0.5 * 2^(e-127)), each lane accumulates
// acc = fma(w0, x0, fma(w1, x1, ... fma(w7, x7, acc))) per 8 values, xor-shuffle sum; up output rounded to bf16 after
// UP's ClampedReLU2 (tanh clamp rounded to bf16, squared).  One entry's numbers do not depend on how entries are
// grouped, so the grouping below changes speed only.  Differences to UP: the routed sum is combined in rank order
// (UP: atomicAdd of s * w in arbitrary order), and e8m0 = 0 decodes to 0 as in UP (ggml: 2^-128).
//
// Weights are raw GGUF MXFP4 blocks (17 bytes: e8m0, qs[16]; value j < 16 = low nibble of qs[j], j >= 16 = high nibble
// of qs[j - 16]), rows of n_in / 32 blocks, expert-major (ffn_up_exps [E][n_ff][n_in], ffn_down_exps [E][n_out][n_ff]).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

inline constexpr int kGgufMxfp4 = 39;
inline constexpr size_t kMxfp4BlockBytes = 17;   ///< per 32 values
inline constexpr size_t mxfp4_row_bytes(int64_t n) { return (size_t) (n / 32) * kMxfp4BlockBytes; }
inline constexpr int kGgufQ2_0 = 42;
inline constexpr size_t q2_row_bytes(int64_t n) { return (size_t) (n / 64) * 18; }

/// Grouped experts: group g (g < *n_groups, at most cap_groups) uses the up rows at grp_up[g] and the down rows at
/// grp_down[g] (grp_down == nullptr: grp_up[g] + down_off, the native blob [up rows | down rows]); its entries
/// [grp_start[g], grp_start[g + 1]) read bf16 row ent_tok[e] of x ([*][n_in], 16-byte aligned) and write F32 row
/// ent_dst[e] of `out` ([*][n_out]), the expert's UNWEIGHTED output.  `inter` is bf16 scratch [cap_entries][n_ff]
/// (row = entry index e).  n_in, n_ff multiples of 256 / 32; n_ff % 16 == 0, n_out % 4 == 0.  Enqueue only.
/// `down` names the form of the down weights behind the pointers, which every caller must know: GGUF rows, or by neuron
/// (mxfp4_by_neuron.hpp; the same bits).  False, nothing launched: this build or shape has no kernel by neuron.
enum class NanoDown { Rows, Neuron };
bool nano_down_by_neuron_supported(int n_ff, int n_out);
bool nano_mxfp4_grouped(const unsigned long long* grp_up, const unsigned long long* grp_down, size_t down_off,
                        const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const int32_t* ent_dst,
                        int64_t cap_groups, const uint16_t* x, uint16_t* inter, float* out, int n_in, int n_ff, int n_out,
                        float clamp, void* stream, NanoDown down);

/// nano_mxfp4_grouped with Q2_0 weights (GGUF type 42, 18 bytes per 64 values, rows, expert-major; n_in and n_ff multiples of 64): the same
/// groups, entries and outputs, on the matrix cores where nano_experts_path_for says kNanoPathWmma, else on the window's kernel.  A block's
/// products are summed without its d; a denormal fp16 d (below 6.1e-5) counts as 0.  grp_down is needed.
bool nano_q2_grouped(const unsigned long long* grp_up, const unsigned long long* grp_down, const int32_t* grp_start, const int32_t* n_groups,
                     const int32_t* ent_tok, const int32_t* ent_dst, int64_t cap_groups, const uint16_t* x, uint16_t* inter, float* out, int n_in,
                     int n_ff, int n_out, float clamp, void* stream);

/// The down half of nano_mxfp4_grouped alone, on the prompt's kernel (wmma below, gfx12 only) or the window's (scalar), with the weights at
/// grp_down[g] as GGUF rows or by neuron (mxfp4_by_neuron.hpp; finite weights): the same bits from both forms.  By neuron needs n_out % 128
/// == 0 and, in the window's kernel, n_ff a multiple of 1024 up to 8192.  False: this build or card has no such kernel, or a launch failed.
bool nano_mxfp4_down(bool prompt, bool by_neuron, const unsigned long long* grp_down, const int32_t* grp_start, const int32_t* n_groups,
                     const int32_t* ent_dst, int64_t cap_groups, const uint16_t* inter, float* out, int n_ff, int n_out, void* stream);

/// The kernel paths behind nano_mxfp4_grouped (same contract; the fast ones on HIP gfx1200/gfx1201 only, else scalar):
///  scalar     = the exact UP arithmetic above: the decode path (T <= 8: groups of 1-2 entries, bandwidth-bound; as fast as
///               the others there and the exact one);
///  wmma       = gfx12 matrix cores, bf16 x bf16 -> f32: the weights decoded without their scale (2 x E2M1, exact in
///               bf16), so every product is exact, f32 sums in another order, the e8m0 scale per 32 values in f32.
///               Adjacent groups of one expert merged into tiles of <= 32 entries, 128 rows a step, up: 4 row chunks a
///               block (one prefetch pipeline), bf16 rows out through LDS.  The prompt path: 3.1x (T 512) .. 7.9x (T 4096)
///               the scalar path on the RX 9060 XT (tests/nano/nano_experts_parity.cu);
///  wmma_small = the same arithmetic, one group a tile, up 64 / down 32 rows a block (A/B only: not faster than scalar);
///  dp4a       = int8 sudot4, the activations per 32 values as two int8 planes (~16-bit): within 4e-3 relative of
///               the exact routed output but ~100x its mean error, up rows past 1e-2 relative in ~0.5%; <= 7% faster
///               than scalar at T 8, slower at T 1-2.  Opt-in (STRATA_NANO_DP4A_EXPERTS=1) for the decode path.
/// Auto: wmma when cap_groups >= STRATA_NANO_WMMA_MIN_GROUPS (default kNanoWmmaMinGroups = 81: above a window of 8
/// tokens x 10 picks; prefill rounds of fewer groups are small) and STRATA_NANO_WMMA_EXPERTS != 0 (default on); else
/// dp4a when STRATA_NANO_DP4A_EXPERTS=1 (default off); else scalar.
inline constexpr int kNanoPathAuto = 0, kNanoPathScalar = 1, kNanoPathDp4a = 2, kNanoPathWmma = 3, kNanoPathWmmaSmall = 4;
inline constexpr int kNanoWmmaMinGroups = 81;
/// The path nano_mxfp4_grouped takes for this call on the current device.
int nano_experts_path_for(int64_t cap_groups, int n_in, int n_ff, int n_out);
/// nano_mxfp4_grouped on a given path (nano_experts_path_for's answer for this shape): the parts of a round launched one after the
/// other all take the whole round's, so every row gets the bits of one launch.
bool nano_mxfp4_grouped_on(int path, const unsigned long long* grp_up, const unsigned long long* grp_down, size_t down_off,
                           const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const int32_t* ent_dst,
                           int64_t cap_groups, const uint16_t* x, uint16_t* inter, float* out, int n_in, int n_ff, int n_out,
                           float clamp, void* stream, NanoDown down);
/// Tests / A-B: force a path (kNanoPathAuto = the rule above); a fast path still needs gfx12 and the shapes.
void nano_experts_force_path(int path);
/// Tests: 0 = both kernels, 1 = the fast paths' up kernel only, 2 = their down kernel only (timing split).
void nano_experts_debug_only(int which);

/// The grouping of T tokens' top-k picks (ids [T][k]) for nano_mxfp4_grouped, on the device (graph-capturable):
/// entries sorted by expert, groups of at most 8 entries; ent_tok = entry / k, ent_dst = entry (row t * k + r).
/// Buffers: grp_up / grp_down [cap_groups], grp_start [cap_groups + 1], n_groups [1], ent_tok / ent_dst [T * k],
/// with cap_groups >= nano_plan_cap_groups(T * k, n_expert).  Expert e's rows at up_base + e * up_stride etc.
int64_t nano_plan_cap_groups(int64_t n_entries, int n_expert);
void nano_expert_plan(const int32_t* ids, int T, int k, int n_expert, const uint8_t* up_base, size_t up_stride,
                      const uint8_t* down_base, size_t down_stride, unsigned long long* grp_up,
                      unsigned long long* grp_down, int32_t* grp_start, int32_t* n_groups, int32_t* ent_tok,
                      int32_t* ent_dst, int64_t cap_groups, void* stream);

/// out[t][c] = sum over r in rank order of fl(parts[t * k + r][c] * weights[t * k + r]), from 0.0f (UP adds the same
/// rounded products into a zeroed row, in arbitrary order).
void nano_expert_combine(const float* parts, const float* weights, float* out, int T, int k, int n_out, void* stream);

/// Where T tokens' unweighted rows [T * k][n_out] are.  flag == nullptr: all in `rows`.  Else, as wait_handoff_rows: the rows listed in
/// hit_rows[0, *count) in `rows` (the card's), the others in cpu_rows (mapped) once *flag >= value; a wait that gives up sets *err = 1.
struct NanoExpertRows {
    const float* rows = nullptr;
    const float* cpu_rows = nullptr;
    const int32_t* hit_rows = nullptr;
    const int32_t* count = nullptr;
    const uint32_t* flag = nullptr;
    uint32_t value = 0;
    uint32_t* err = nullptr;
};
/// The wait, nano_expert_combine and the sum's RMS norm (nc_rmsnorm_f32_to_bf16 with the weights norm_w, bf16 [n_out]) in one launch, the
/// same bits: normed [T][n_out] in the activations' 16-bit format, and the sum itself into `sum` [T][n_out] unless that is null.
/// false: nothing was launched (only the model's k and n_out are compiled, and the rows must lie on 16 bytes).
bool nano_expert_combine_norm(const NanoExpertRows& from, const float* weights, const uint16_t* norm_w, uint16_t* normed, float* sum, int T,
                              int k, int n_out, float eps, void* stream);

}  // namespace strata::kernels
