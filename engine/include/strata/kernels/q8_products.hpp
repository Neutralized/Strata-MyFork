// q8_products.hpp - Q8_0 matrices times F32 rows, several matrices of one width in one launch.  The activations stay F32 (no q8_1 blocks), so
// a value is within about 3e-7 of the exact product, where int8 activations give 1e-2.
//
// Generic: widths of 512, 2,048, 2,560, 4,096 and 6,144 (add one in q8_products), any number of rows.  Not in the Nano shape.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// y[t * ldy + r] = w_r . x[t * ldx ..] for the rows r < n_out and t < T
struct Q8Part {
    const void* w = nullptr;   ///< [n_out][n_in] Q8_0
    const float* x = nullptr;  ///< 16-byte aligned, ldx a multiple of 4
    int64_t ldx = 0;
    float* y = nullptr;
    int64_t ldy = 0;
    int n_out = 0, T = 1;
};
inline constexpr int kQ8Parts = 4;

bool q8_products_ok(int64_t n_in) noexcept;
/// One launch for parts[0 .. n); throws on arguments it does not have.  A value's bits depend on its row and its activations alone.
void q8_products(const Q8Part* parts, int n, int64_t n_in, void* stream);

}  // namespace strata::kernels
