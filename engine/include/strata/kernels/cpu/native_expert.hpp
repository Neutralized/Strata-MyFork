// include/strata/kernels/cpu/native_expert.hpp - plan v0.3 P6: one routed expert in its GGUF form on the CPU.
//
// The IQ2_XS / IQ3_XXS model files keep their experts in i-quant formats (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
// IQ3_S gate/up; Q2_0 or IQ4_NL down) whose values cannot be re-expressed in the Q2_0 pack form.  A native expert
// blob is the three GGUF slices back to back, [gate rows | up rows | down rows]. Activations use the weight type's
// ggml `vec_dot_type`; dispatch selects a format-specific kernel or ggml's per-token dot. The arithmetic mode
// controls whether grouping tokens may change the selected row arithmetic.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "strata/core/geometry.hpp"

namespace strata::kernels::cpu {

/// Bytes of the quantized activation of a row of `n` values: the larger of Q8_K (292 bytes per 256) and a 32-block
/// format at 36 bytes per 32 (Q8_1 and friends).
constexpr size_t native_act_bytes_for(int64_t n) {
    const size_t q8k = (size_t) (n / 256) * 292, q81 = (size_t) (n / 32) * 36;
    return q8k > q81 ? q8k : q81;
}
/// Whether an expert takes F32 activations although its weights are quantized: Q8_0 gate, up and down (q8_experts.hpp has the card's side).
constexpr bool q8_expert_acts_f32(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    return gu_type == 8 && d_type == 8 && n_embd == strata::core::kCompiledGeometry.n_embd && n_ff == strata::core::kCompiledGeometry.n_ff;
}
/// Bytes of the largest activation any native layer uses: a row of F32 values (Q8_0 experts, Nano), never below 4096.
inline constexpr size_t kNativeActBytes =
    (size_t) strata::core::kCompiledGeometry.n_embd * sizeof(float) > 4096 ? (size_t) strata::core::kCompiledGeometry.n_embd * sizeof(float) : 4096;
static_assert(native_act_bytes_for(strata::core::kCompiledGeometry.n_embd) <= kNativeActBytes);
/// Bytes of the largest quantized down activation (640 values as Q8_0: 20 x 34, or Q8_K 3 x 292); never below 1024,
/// and it grows with the compiled expert width (1024 values as Q8_K need 1168).
inline constexpr size_t kNativeHBytes =
    native_act_bytes_for(strata::core::kCompiledGeometry.n_ff) > 1024 ? native_act_bytes_for(strata::core::kCompiledGeometry.n_ff) : 1024;

/// Arithmetic fixed for one pool batch. WindowInvariant preserves the legacy singleton result at every width.
enum class NativeArithmetic { Default, WindowInvariant };

/// One layer's native expert geometry.
struct NativeFmt {
    int gu_type = -1, d_type = -1;      ///< ggml types of gate/up and of down
    int gu_act = -1, d_act = -1;        ///< their vec_dot_type (the activation formats)
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;       ///< bytes per weight row
    size_t up_off = 0, down_off = 0;    ///< inside the blob
    size_t bytes = 0;                   ///< the whole blob
    size_t act_bytes = 0, h_bytes = 0;  ///< quantized activation sizes (n_embd of gu_act, n_ff of d_act)
    /// NVFP4 (ggml type 40) only: the blob ends with {s_gate, s_up, s_down, 0} at this offset, the per-expert
    /// weight_scale_2 the block format has no room for (tools/iq_pack.py). 0 = no tail. Each scale goes on its own
    /// projection's FP32 output: gate * s_gate, up * s_up, down * s_down. Do not fold s_down into up: the hidden
    /// drops to ~1e-5 and its q8 block scale becomes an FP16 subnormal (expert error 2-12% instead of 1.1%).
    size_t tail_off = 0;
    /// prism.hadamard (hadamard.hpp): the experts of this layer are stored in a rotated basis, and
    /// native_quant_act / native_quant_h apply y = H_block (signs * x) before quantizing.  had_block 0 = none.
    int had_block = 0;
    bool had_gu = false, had_d = false;
    int layer = -1;                     ///< the layer this format belongs to (set by expert_layout_load; STRATA_ACT_DUMP only)
    const float* gu_signs = nullptr;    ///< n_embd signs for x (nullptr: identity)
    const float* d_signs = nullptr;     ///< n_ff signs for h (nullptr: identity)
    /// Nano MXFP4 and Q8_0 experts: the down rows read the F32 intermediate as it is (h_bytes = n_ff floats).  The pool hands its
    /// own ff rows to native_down_rows instead of quantizing them into its hq buffers (which are sized for int8).
    bool h_f32 = false;
    /// MXFP4 down rows stored by neuron (mxfp4_by_neuron.hpp) instead of as in the GGUF: the form of every blob behind
    /// `down_off`, of the same size.  Set for a whole layout at once, see ExpertLayout::down_by_neuron.
    bool down_by_neuron = false;
};
constexpr int kNvfp4Type = 40;
constexpr size_t kNvfp4Tail = 16;
/// NemoChonk-Nano (STRATA_NANO; the other shapes run ggml-cpu's formats): routed experts are gate-less MXFP4 (ggml type 39, 17-byte blocks
/// {e8m0, qs[16]}: value j in the low nibble of qs[j], value j + 16 in the high one) up [n_embd -> n_ff] and down
/// [n_ff -> n_embd] in the 768-wide latent, ClampedReLU2 with clamp 16 between them, F32 activations (no int8 / VNNI
/// quantization).  The arithmetic is UP's (src-nemochonk-base nc_cpu_mxfp4*.cpp) step for step.
constexpr int kMxfp4Type = 39;
constexpr size_t kMxfp4BlockBytes = 17;
constexpr float kNanoActClamp = 16.0f;
/// The F32 "activation format" of an MXFP4 or Q8_0 layer (gu_act / d_act): ggml's GGML_TYPE_F32 id.
constexpr int kNativeActF32 = 0;

/// A Q8_0 expert back on int8 activations: a Hadamard-folded layer, whose rotation runs in front of the quantizers.
inline void q8_expert_acts_int8(NativeFmt& f) {
    f.gu_act = f.d_act = 8;   // Q8_0, 34 bytes of 32 values
    f.act_bytes = (size_t) (f.n_embd / 32) * 34;
    f.h_bytes = (size_t) (f.n_ff / 32) * 34;
    f.h_f32 = false;
}

/// Whether this build has the ggml-cpu path.
bool native_experts_available() noexcept;
/// Fills `f` for a layer; false (with a reason) when ggml-cpu has no dot product for a type.  Nano build: only MXFP4 up /
/// MXFP4 down (kMxfp4Type, no gate, n_ff <= the pool's FF scratch), any other pair is refused.
bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err);

/// x (n_embd floats) -> the gate/up activation (act_bytes), rotated first when the layer is Hadamard-folded.
void native_quant_act(const NativeFmt& f, const float* x, void* dst);
/// h (n_ff floats) -> the down activation (h_bytes), rotated first when the layer is Hadamard-folded.
void native_quant_h(const NativeFmt& f, const float* h, void* dst);

/// From how many tokens native_gu_rows gives this gate/up type to a multi-token kernel (#152; ggml-cpu's per-token dot
/// below that).  1: a token's rows are the same alone and in any group.
int native_gu_mt_min(int gu_type);
/// Nano (MXFP4): ff[t][r] = ClampedReLU2(up_r . x[t]), x[t] the F32 latent native_quant_act copied; nt <= MAXT (8).
/// Default arithmetic is UP's: one token = its single-row dot, 2..8 tokens = its multi-token row (another rounding);
/// WindowInvariant gives every token its single-row dot.
/// The other formats: ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]).
void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1);
/// out[t][r] = down_r . hq[t] for rows r in [r0, r1).  Nano (MXFP4): hq[t] is the F32 ff row (h_f32), same
/// arithmetic rule as native_gu_rows; the router weight is applied by the caller.
void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1);

/// Nano, down rows by neuron (f.down_by_neuron): the neurons of one expert that are not 0 for at least one of nt <= MAXT tokens, in the
/// order the rows add them, with their values.  Found once an expert, read by every task of its down rows.
struct NativeActive {
    int n = 0, nt = 0;
    std::vector<uint32_t> col;   ///< neuron | (neurons of the same block and lane still to come) << 16
    std::vector<float> a;        ///< nt values a neuron
};
void native_active(const NativeFmt& f, const void* const* hq, int nt, NativeActive& active);
/// native_down_rows (or its invariant form) by neuron: `active` = native_active's answer for the same f, hq and nt.  The bits are those of
/// the GGUF's rows (finite weights; a sum that underflowed to -0 may keep its sign).  Any r0, r1; multiples of 32 waste no work.
/// native_down_rows itself takes f.down_by_neuron too and then looks for the active neurons at every call.
void native_down_rows_active(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, const NativeActive& active,
                             NativeArithmetic arithmetic, float* const* out, int r0, int r1);

/// Same per-token result as the corresponding legacy nt=1 call on this build and CPU.
/// Kernels that already satisfy this contract retain their grouped execution.
void native_gu_rows_invariant(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt,
                              float* const* ff, int r0, int r1);
void native_down_rows_invariant(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt,
                                float* const* out, int r0, int r1);

}  // namespace strata::kernels::cpu
