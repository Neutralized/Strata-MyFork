// strata/nano/act16.hpp - the host's side of the 16-bit activation rows (f32_mid.hpp g_act_f16: fp16, else bf16).
#pragma once
#include "strata/nano/f32_mid.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strata::nano {
inline float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16, exp = (h >> 10) & 31u, man = h & 0x3FFu;
    uint32_t b;
    if (exp == 31) b = sign | 0x7F800000u | (man << 13);
    else if (exp != 0) b = sign | ((exp + 112u) << 23) | (man << 13);
    else { const float f = (float) man * 5.9604644775390625e-8f; return sign ? -f : f; }   // man * 2^-24
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
/// nearest even, the largest finite value instead of an infinity, a NaN stays one (nano_kernels.cu nano_f32_to_half)
inline uint16_t float_to_half(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    const uint16_t sign = (uint16_t) ((b >> 16) & 0x8000u);
    b &= 0x7FFFFFFFu;
    if (b > 0x7F800000u) return (uint16_t) (sign | 0x7E00u);
    if (b >= 0x477FE000u) return (uint16_t) (sign | 0x7BFFu);
    if (b < 0x38800000u) {   // under 2^-14: a multiple of 2^-24
        float a;
        std::memcpy(&a, &b, 4);
        const float s = a * 16777216.0f;   // exact
        uint32_t n = (uint32_t) s;
        const float r = s - (float) n;
        n += r > 0.5f || (r == 0.5f && (n & 1u));
        return (uint16_t) (sign | n);
    }
    b -= 112u << 23;
    const uint32_t v = (b + 0xFFFu + ((b >> 13) & 1u)) >> 13;
    return (uint16_t) (sign | (v > 0x7BFFu ? 0x7BFFu : v));
}
#if defined(__x86_64__) || defined(_M_X64)
inline bool act16_simd() { static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c"); return ok; }
__attribute__((target("avx2,f16c"))) inline void act16_widen_simd(const uint16_t* in, size_t n, float* out) {
    for (size_t i = 0; i < n; i += 8) _mm256_storeu_ps(out + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (in + i))));
}
__attribute__((target("avx2,f16c"))) inline void act16_q8_0_simd(const uint8_t* row, int n, uint16_t* out) {   // finite scales
    const __m256 lim = _mm256_set1_ps(65504.0f), nlim = _mm256_set1_ps(-65504.0f);
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 34;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const __m256 d = _mm256_set1_ps(half_to_float(dh));
        for (int j = 0; j < 32; j += 8) {
            const __m256 q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*) (blk + 2 + j))));
            const __m256 v = _mm256_max_ps(nlim, _mm256_min_ps(lim, _mm256_mul_ps(d, q)));
            _mm_storeu_si128((__m128i*) (out + b * 32 + j), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
    }
}
#endif
/// fp16 [n] to F32, exact
inline void act16_widen(const uint16_t* in, size_t n, float* out) {
#if defined(__x86_64__) || defined(_M_X64)
    if (act16_simd() && n % 8 == 0) { act16_widen_simd(in, n, out); return; }
#endif
    for (size_t i = 0; i < n; ++i) out[i] = half_to_float(in[i]);
}
/// One Q8_0 row to fp16: d * q in F32, rounded once
inline void act16_q8_0_row(const uint8_t* row, int n, uint16_t* out) {
#if defined(__x86_64__) || defined(_M_X64)
    bool finite = act16_simd();
    for (int b = 0; finite && b < n / 32; ++b) finite = (row[(size_t) b * 34 + 1] & 0x7C) != 0x7C;
    if (finite) { act16_q8_0_simd(row, n, out); return; }
#endif
    for (int b = 0; b < n / 32; ++b) {
        uint16_t dh;
        std::memcpy(&dh, row + (size_t) b * 34, 2);
        const float d = half_to_float(dh);
        const int8_t* q = (const int8_t*) (row + (size_t) b * 34 + 2);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = float_to_half(d * (float) q[j]);
    }
}
/// F32 rows on the card to the rows' 16-bit format (nano_kernels.cu)
void act16_rows(const float* in, uint16_t* out, int64_t n, void* stream);
}  // namespace strata::nano
