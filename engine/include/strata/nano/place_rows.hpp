// strata/nano/place_rows.hpp - rows that came to the card packed, put to their places (src/nano/nano_rows.cu).
#pragma once
#include <cstdint>

namespace strata::nano {
/// out[dst[i]] = packed[i] for i in [0, rows): rows of `row_floats` F32 (a multiple of 4), copied as bits.  `dst` holds each place
/// once; `packed` and `out` do not overlap and are 16-byte aligned.  Enqueue only.
bool place_rows(const void* packed, const int32_t* dst, void* out, int64_t rows, int row_floats, void* stream);
}  // namespace strata::nano
