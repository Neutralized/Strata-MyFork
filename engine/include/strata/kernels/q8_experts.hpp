// include/strata/kernels/q8_experts.hpp - a window's routed experts whose three matrices are Q8_0 (GGUF type 8), from F32 activations: the
// weights as they are (int8 times the block's fp16 scale), every product and sum in F32.  The CPU's rows do the same (native_expert.cpp,
// NativeFmt::gu_act = kNativeActF32), so an expert's result has the same error wherever it runs: about 2e-7 of the exact one, where int8
// activations (q8_1) give 1.6e-2.
#pragma once

#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/iq_kernels.hpp"

namespace strata::kernels {

/// Whether a layout can take F32 rows (NativeExpertLayout::act_f32): Q8_0 gate, up and down of the shape the engine is built for.
bool q8_experts_f32(const NativeExpertLayout& L) noexcept;
/// The same for a layer of the model: its CPU rows are computed from F32 too (native_fmt), and no Hadamard rotation stands in between.
inline bool q8_experts_f32(const cpu::NativeFmt& f) {
    return f.gu_act == cpu::kNativeActF32 && !f.had_gu && !f.had_d && q8_experts_f32(native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff));
}

/// The two launches of native_expert_grouped for such a layout; its groups and entries, `x` F32 [*][n_embd], both 16-byte aligned.
/// h [entries][n_ff] = silu(gate x) * (up x), row e for entry e.
void q8_expert_gate_up(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                       const int32_t* ent_tok, int64_t grid_groups, const float* x, float* h, void* stream);
/// out [*][n_embd] = down h, row ent_dst[e] for entry e.
void q8_expert_down(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                    const int32_t* ent_dst, int64_t grid_groups, const float* h, float* out, void* stream);
/// The same two launches for one row of x and k + 1 experts whose addresses need no plan: the experts ids[i] of a table of blobs at `base`,
/// then the blob at `extra` (the shared expert of a drafter layer has their shape).  h [k + 1][n_ff], out [k + 1][n_embd].
void q8_experts_row_gate_up(const int32_t* ids, int k, const uint8_t* base, const uint8_t* extra, const float* x, float* h, void* stream);
void q8_experts_row_down(const int32_t* ids, int k, const uint8_t* base, const uint8_t* extra, const float* h, float* out, void* stream);
/// Both launches for the n <= kQ8Blobs experts of a short prompt, blobs[i] on the card: expert i has the entries [start[i], start[i + 1]), `start` on
/// the card; entry e reads the row ent_tok[e] of x and writes the rows e of h [*][n_ff] and out [*][n_embd].
inline constexpr int kQ8Blobs = 128;
void q8_experts_blobs(const uint8_t* const* blobs, int n, const int32_t* start, const int32_t* ent_tok, const float* x, float* h, float* out, void* stream);

}  // namespace strata::kernels
