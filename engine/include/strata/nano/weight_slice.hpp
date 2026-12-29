// include/strata/nano/weight_slice.hpp - a Q8_0 weight multiplied in slices: its rows go to 16 bits a slice at a time (GPU-free:
// tests/nano/nano_sizes_test.cpp).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::nano {

/// The matrix cores' product takes the weight's rows by 128 (hip_wmma_gemm_128x128_bk64): a slice is whole tiles.
inline constexpr int64_t kSliceTile = 128;
/// The rows a slice of the drafter's prompt pass has room for: 6 tiles, a quarter of eh_proj [3072 x 6144] (9 MiB instead of 36).
inline constexpr int64_t kKvSliceRows = 6 * kSliceTile;

/// The rows [0, rows) of a K-column weight unpacked at a time into `elems` elements: all of them where they fit, else whole tiles where
/// one fits, else what fits (0: not one row).
constexpr int64_t slice_rows(int64_t rows, int64_t K, size_t elems) {
    const int64_t fit = (int64_t) (elems / (size_t) K);
    return fit >= rows ? rows : fit >= kSliceTile ? fit / kSliceTile * kSliceTile : fit;
}

}  // namespace strata::nano
