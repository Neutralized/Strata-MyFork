// dec_head.hpp - the output head of a decode window: rows of Q8_0 weights times 1 .. 8 tokens' q8_1 images.
//
// For n_in 2,048 (Qwen4-35B) and 2,560 (Flash-Next).  RDNA only; the Nano shape does not have it.
#pragma once

namespace strata::kernels {

/// y[t * n_out + row], xq as native_mmvq takes it.  A block's 32 products are summed as integers, so a value has one rounding a block less
/// than native_mmvq's sum of quarter blocks.  A token's bits are the same for every T.  False, and nothing launched, for another shape or card.
bool dec_head(const void* weights, const void* xq, float* y, int n_in, int n_out, int T, void* stream);

}  // namespace strata::kernels
