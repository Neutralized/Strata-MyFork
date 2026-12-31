// include/strata/kernels/mxfp4_by_neuron.hpp - an MXFP4 matrix [rows][width] stored by column ("by neuron": the down matrix behind an
// activation with exact zeros, whose zero columns then need not be read).  The same bytes as the GGUF rows, permuted: no code and no scale
// gets another value, the size stays, and it can be undone.
//
// GGUF: rows of width / 32 blocks; a block = the scale (e8m0) and 16 code bytes, value j < 16 the low nibble of byte j, j >= 16 the high
// nibble of byte j - 16.  By neuron: width / 32 blocks of rows * 17 bytes, block b = the columns 32 b .. 32 b + 31:
//   [0, rows)                             the scale of (row r, block b) at r
//   rows + k * rows / 2, k = 0 .. 31      the codes of column 32 b + k; every 16 bytes hold 32 rows: byte 16 g + j has row 32 g + j in its
//                                         low nibble and row 32 g + 16 + j in its high one
// rows and width are multiples of 32.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#if (defined(__SSE2__) || defined(_M_X64)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
#include <emmintrin.h>
#define STRATA_BY_NEURON_SSE2 1
#endif

namespace strata::kernels {

inline constexpr bool mxfp4_by_neuron_shape(int64_t rows, int64_t width) { return rows > 0 && width > 0 && rows % 32 == 0 && width % 32 == 0; }
/// bytes of a block of 32 columns; block b begins at b times this
inline constexpr size_t mxfp4_neuron_block_bytes(int64_t rows) { return (size_t) rows * 17; }
/// column k (0 .. 31) of a block: its codes' offset in the block, and their bytes
inline constexpr size_t mxfp4_neuron_col_bytes(int64_t rows) { return (size_t) rows / 2; }
inline constexpr size_t mxfp4_neuron_col_offset(int64_t rows, int k) { return (size_t) rows + (size_t) k * mxfp4_neuron_col_bytes(rows); }
/// row r in a column: its byte, and the shift of its nibble
inline constexpr size_t mxfp4_neuron_row_byte(int64_t r) { return (size_t) (r / 32 * 16 + r % 16); }
inline constexpr int mxfp4_neuron_row_shift(int64_t r) { return r % 32 < 16 ? 0 : 4; }

/// GGUF rows -> by neuron, by the definition above.  Not in place.
inline void mxfp4_to_neuron_ref(const uint8_t* src, uint8_t* dst, int64_t rows, int64_t width) {
    const size_t row_bytes = (size_t) (width / 32) * 17, block = mxfp4_neuron_block_bytes(rows);
    std::memset(dst, 0, row_bytes * (size_t) rows);
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t b = 0; b < width / 32; ++b) {
            const uint8_t* q = src + (size_t) r * row_bytes + (size_t) b * 17;
            uint8_t* o = dst + (size_t) b * block;
            o[r] = q[0];
            for (int k = 0; k < 32; ++k) {
                const int v = k < 16 ? q[1 + k] & 15 : q[1 + k - 16] >> 4;
                o[mxfp4_neuron_col_offset(rows, k) + mxfp4_neuron_row_byte(r)] |= (uint8_t) (v << mxfp4_neuron_row_shift(r));
            }
        }
}

/// by neuron -> GGUF rows, by the definition.  Not in place.
inline void mxfp4_from_neuron(const uint8_t* src, uint8_t* dst, int64_t rows, int64_t width) {
    const size_t row_bytes = (size_t) (width / 32) * 17, block = mxfp4_neuron_block_bytes(rows);
    std::memset(dst, 0, row_bytes * (size_t) rows);
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t b = 0; b < width / 32; ++b) {
            const uint8_t* o = src + (size_t) b * block;
            uint8_t* q = dst + (size_t) r * row_bytes + (size_t) b * 17;
            q[0] = o[r];
            for (int k = 0; k < 32; ++k) {
                const int v = (o[mxfp4_neuron_col_offset(rows, k) + mxfp4_neuron_row_byte(r)] >> mxfp4_neuron_row_shift(r)) & 15;
                q[1 + (k & 15)] |= (uint8_t) (k < 16 ? v : v << 4);
            }
        }
}

/// mxfp4_to_neuron_ref, 32 rows of a block at a time (16 x 16 bytes transposed twice)
inline void mxfp4_to_neuron(const uint8_t* src, uint8_t* dst, int64_t rows, int64_t width) {
#if defined(STRATA_BY_NEURON_SSE2)
    const size_t row_bytes = (size_t) (width / 32) * 17, block = mxfp4_neuron_block_bytes(rows), col = mxfp4_neuron_col_bytes(rows);
    const __m128i lo = _mm_set1_epi8(15);
    const auto transpose = [](__m128i* a) {
        __m128i t[16];
        for (int s = 0; s < 4; ++s) {
            for (int i = 0; i < 8; ++i) { t[2 * i] = _mm_unpacklo_epi8(a[i], a[i + 8]); t[2 * i + 1] = _mm_unpackhi_epi8(a[i], a[i + 8]); }
            for (int i = 0; i < 16; ++i) a[i] = t[i];
        }
    };
    for (int64_t r = 0; r < rows; r += 32)
        for (int64_t b = 0; b < width / 32; ++b) {
            uint8_t* o = dst + (size_t) b * block;
            __m128i x[16], y[16];   // the code bytes of rows r + i and r + 16 + i
            for (int i = 0; i < 16; ++i) {
                const uint8_t *p = src + (size_t) (r + i) * row_bytes + (size_t) b * 17, *q = p + 16 * row_bytes;
                o[r + i] = p[0];
                o[r + 16 + i] = q[0];
                x[i] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 1));
                y[i] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 1));
            }
            transpose(x);
            transpose(y);
            uint8_t* c = o + rows + r / 2;
            for (int j = 0; j < 16; ++j) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(c + (size_t) j * col), _mm_or_si128(_mm_and_si128(x[j], lo), _mm_slli_epi16(_mm_and_si128(y[j], lo), 4)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(c + (size_t) (j + 16) * col), _mm_or_si128(_mm_and_si128(_mm_srli_epi16(x[j], 4), lo), _mm_andnot_si128(lo, y[j])));
            }
        }
#else
    mxfp4_to_neuron_ref(src, dst, rows, width);
#endif
}

/// Whether every weight is finite, which leaving out a zero activation needs (infinity * 0 is a NaN): the kernels compute
/// 2 x E2M1 (at most 12) times half the scale 2^(e - 127), finite up to e = 252; 255 is e8m0's NaN.  On GGUF rows.
inline constexpr int kMxfp4MaxFiniteScale = 252;
inline bool mxfp4_scales_finite(const uint8_t* src, int64_t rows, int64_t width) {
    int most = 0;
    for (size_t i = 0, n = (size_t) rows * (size_t) (width / 32); i < n; ++i) most = src[i * 17] > most ? src[i * 17] : most;
    return most <= kMxfp4MaxFiniteScale;
}
/// the same on a matrix by neuron, whose scales lie together
inline bool mxfp4_neuron_scales_finite(const uint8_t* m, int64_t rows, int64_t width) {
    uint8_t most = 0;
    for (int64_t b = 0; b < width / 32; ++b, m += mxfp4_neuron_block_bytes(rows))
        for (int64_t r = 0; r < rows; ++r) most = m[r] > most ? m[r] : most;
    return most <= kMxfp4MaxFiniteScale;
}

}  // namespace strata::kernels
