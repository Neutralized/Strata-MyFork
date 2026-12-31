// include/strata/nano/window_rows.hpp - the rows NemoChonk-Nano's decode buffers hold (GPU-free: tests/nano/nano_sizes_test.cpp).
#pragma once

#include "strata/kernels/window_limits.hpp"

#include <algorithm>

namespace strata::nano {

/// The rows of the longest decode window this start can run: --spec as the options left it (raised for the suffix and prompt lookup's
/// rows), with --batch at least the narrow window and a row a slot; the most the build allows with --batch -1 (the slots are counted
/// later) and with STRATA_NANO_TIGHT_BUFFERS=0 (`tight` false).
constexpr int window_rows(bool tight, int spec, int batch) {
    if (!tight || batch < 0) return strata::kernels::kWindowMaxT;
    return std::clamp(batch != 0 ? std::max({spec, (int) strata::kernels::kVerifyNarrowT, batch}) : spec, 1, (int) strata::kernels::kWindowMaxT);
}

}  // namespace strata::nano
