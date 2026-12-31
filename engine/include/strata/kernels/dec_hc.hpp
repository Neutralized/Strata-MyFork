// dec_hc.hpp - the hyper-connection read of a decode window in two launches (7 and 8 tokens: four), a token's bits the same at every width.
//
// For 4 streams, n_embd in whole 512s, a low rank in whole 32s and BF16 projections (Qwen4-35B: 2,048 and 256, Flash-Next: 2,560 and 320).
// RDNA only; the Nano shape does not have it.
#pragma once

#include "strata/kernels/fused_gr.hpp"

namespace strata::kernels {

/// fused_gr_read_multi's work for 1 .. 8 tokens, their q8_1 images too where every a[t].q8_mixed is set.  `scratch`: fused_gr_read_multi's
/// xn_scratch.  a[t].lo and a[t].rs are not written.  False, and nothing launched, for another shape, other weights or another card.
/// stamps: gpu_stamp's buffer for the times before the first launch and between the two ([at], [at + 1]), or null.
bool dec_hc_read(const FusedGrArgs* a, int n_tok, float* scratch, void* stream, unsigned long long* stamps = nullptr, int at = 0);

}  // namespace strata::kernels
