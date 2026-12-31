// include/strata/prefill/moe_fused_q8.hpp - the prompt experts of a layer whose gate, up and down are Q8_0 (Qwen4's), on gfx12 matrix cores.
//
// They take the place of quantize_act_native() and experts_native() (moe_fused_iq.hpp), in the same call shape: an activation and an H value have 16 bits
// in place of 8, two int8 digits with exact int32 dots, so an expert's row is within about 9e-5 of the exact one where 8 bits give 1.7e-2.  The
// weights are read once for 128 routed rows, which pays for the second product.
//
// Generic: any compiled expert shape of whole 128-row blocks.  HIP only; native_supported() takes a Q8_0 / Q8_0 pair on gfx12 alone.
#pragma once

#include "strata/prefill/moe_fused_iq.hpp"

#include <cstddef>
#include <cstdint>

#if (defined(STRATA_USE_HIP) || defined(__HIPCC__)) && !defined(STRATA_NANO)
#define STRATA_Q8_PROMPT 1
#else
#define STRATA_Q8_PROMPT 0
#endif

namespace strata::prefill::fused {

inline constexpr int kQ8TileRows = 128;   ///< routed rows a work item

/// A layer of these GGUF types that native_supported() takes runs on q8_experts().
constexpr bool q8_pair(int gu_type, int d_type) { return STRATA_Q8_PROMPT != 0 && gu_type == 8 && d_type == 8; }
/// Bytes of `rows` activation rows of `cols` values (a multiple of 64), of the input and of H.
constexpr size_t q8_act_bytes(int64_t rows, int64_t cols) { return (size_t) rows * (size_t) (cols / 64) * 144; }

#if STRATA_Q8_PROMPT
/// x [rows][cols] FP32 -> `xa` (q8_act_bytes(rows, cols)).
void q8_quantize_act(const float* x, int64_t rows, int64_t cols, void* xa, void* stream);
/// The tables of group() or group_bounds() for tiles of kQ8TileRows rows, once behind either and before the layer's q8_experts() calls.
void q8_tiles(void* scratch, int n_expert, void* stream);
/// experts_native() for such a layer; H in `ha` (q8_act_bytes(n, n_ff)), the down rows FP32.
void q8_experts(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa, const int32_t* src, void* ha, float* dm,
                void* stream);
#else
inline void q8_quantize_act(const float*, int64_t, int64_t, void*, void*) {}
inline void q8_tiles(void*, int, void*) {}
inline void q8_experts(const Batch&, const NativeGeom&, int, int64_t, const void*, const void*, const int32_t*, void*, float*, void*) {}
#endif

}  // namespace strata::prefill::fused
