// strata/nano/load_convert.hpp - the 16-bit / F32 conversions of the weights' load, eight values at a time where the CPU has
// AVX2.  Integer steps only, so every value has the scalar functions' bits, a signalling NaN too.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strata::nano::load {

/// UP nc_dq::f32_to_bf16_rn, bit for bit.
inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t) (u >> 16);
}

/// UP nc_dq::fp16_to_f32.
inline float fp16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m != 0) {
            uint32_t mm = m;
            int shift = -14;
            while ((mm & 0x0400u) == 0) { mm <<= 1; --shift; }
            u = s | ((uint32_t) (shift + 127) << 23) | ((mm & 0x03FFu) << 13);
        } else {
            u = s;
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

#if defined(__x86_64__) || defined(_M_X64)
inline bool simd() { static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c"); return ok; }
__attribute__((target("avx2,f16c"))) inline size_t fp16_rows_simd(const uint8_t* in, size_t n, uint8_t* out) {
    const __m256i top = _mm256_set1_epi32(0x7C00), low = _mm256_set1_epi32(0x7FFF), inf = _mm256_set1_epi32(0x7F800000);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128((const __m128i*) (in + 2 * i));
        const __m256i w = _mm256_cvtepu16_epi32(h), a = _mm256_and_si256(w, low);
        const __m256i f = _mm256_castps_si256(_mm256_cvtph_ps(h));
        // a NaN keeps its payload: vcvtph2ps would set the quiet bit
        const __m256i nan = _mm256_or_si256(_mm256_slli_epi32(_mm256_srli_epi32(w, 15), 31), _mm256_or_si256(inf, _mm256_slli_epi32(a, 13)));
        _mm256_storeu_si256((__m256i*) (out + 4 * i), _mm256_blendv_epi8(f, nan, _mm256_cmpgt_epi32(a, top)));
    }
    return i;
}
__attribute__((target("avx2"))) inline size_t bf16_rows_simd(const float* in, size_t n, uint16_t* out) {
    const __m256i low = _mm256_set1_epi32(0x7FFFFFFF), inf = _mm256_set1_epi32(0x7F800000), half = _mm256_set1_epi32(0x7FFF);
    const __m256i one = _mm256_set1_epi32(1), quiet = _mm256_set1_epi32(0x40);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256i r[2];
        for (int k = 0; k < 2; ++k) {
            const __m256i u = _mm256_loadu_si256((const __m256i*) (in + i + 8 * (size_t) k)), t = _mm256_srli_epi32(u, 16);
            const __m256i v = _mm256_srli_epi32(_mm256_add_epi32(u, _mm256_add_epi32(half, _mm256_and_si256(t, one))), 16);
            r[k] = _mm256_blendv_epi8(v, _mm256_or_si256(t, quiet), _mm256_cmpgt_epi32(_mm256_and_si256(u, low), inf));
        }
        _mm256_storeu_si256((__m256i*) (out + i), _mm256_permute4x64_epi64(_mm256_packus_epi32(r[0], r[1]), 0xD8));
    }
    return i;
}
/// Stops before the first 16 values with a low half that is not 0 (`exact` false then).
__attribute__((target("avx2"))) inline size_t exact_rows_simd(const uint8_t* in, size_t n, uint16_t* out, bool& exact) {
    const __m256i low = _mm256_set1_epi32(0xFFFF);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i a = _mm256_loadu_si256((const __m256i*) (in + 4 * i)), b = _mm256_loadu_si256((const __m256i*) (in + 4 * i + 32));
        if (!_mm256_testz_si256(_mm256_or_si256(a, b), low)) { exact = false; return i; }
        const __m256i p = _mm256_packus_epi32(_mm256_srli_epi32(a, 16), _mm256_srli_epi32(b, 16));
        _mm256_storeu_si256((__m256i*) (out + i), _mm256_permute4x64_epi64(p, 0xD8));
    }
    return i;
}
#endif

/// n fp16 values at `in` (any alignment) to F32
inline void fp16_rows(const uint8_t* in, size_t n, float* out) {
    size_t i = 0;
#if defined(__x86_64__) || defined(_M_X64)
    if (simd()) i = fp16_rows_simd(in, n, (uint8_t*) out);
#endif
    for (; i < n; ++i) {
        uint16_t h;
        std::memcpy(&h, in + 2 * i, 2);
        const float f = fp16_to_f32(h);
        std::memcpy(out + i, &f, 4);
    }
}
/// n F32 values to bf16, nearest even
inline void bf16_rows(const float* in, size_t n, uint16_t* out) {
    size_t i = 0;
#if defined(__x86_64__) || defined(_M_X64)
    if (simd()) i = bf16_rows_simd(in, n, out);
#endif
    for (; i < n; ++i) out[i] = f32_to_bf16_rn(in[i]);
}
/// n F32 values at `in` (any alignment) that all are bf16 values, as bf16; false (out then unspecified) when one is not
inline bool bf16_exact_rows(const uint8_t* in, size_t n, uint16_t* out) {
    size_t i = 0;
    bool exact = true;
#if defined(__x86_64__) || defined(_M_X64)
    if (simd()) i = exact_rows_simd(in, n, out, exact);
    if (!exact) return false;
#endif
    for (; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, in + 4 * i, 4);
        if (u & 0xFFFFu) return false;
        out[i] = (uint16_t) (u >> 16);
    }
    return exact;
}

}  // namespace strata::nano::load
