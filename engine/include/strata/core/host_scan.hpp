// strata/core/host_scan.hpp - the host's plain loops over tables and token lists, eight lanes at a time where the CPU has
// AVX2, else the scalar loop.  Every function gives the scalar loop's result.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__)) && !defined(__CUDACC__)
#define STRATA_SCAN_AVX2 1
#include <immintrin.h>
#define STRATA_SCAN_FN __attribute__((target("avx2"))) inline
#endif

namespace strata::core::scan {

#if defined(STRATA_SCAN_AVX2)
/// AVX2 on this CPU and enabled by the system.  Read here: the header serves programs that link nothing else.
inline bool detect_avx2() {
    unsigned r[4];   // eax, ebx, ecx, edx
    const auto id = [&r](unsigned leaf) { __asm__ volatile("cpuid" : "=a"(r[0]), "=b"(r[1]), "=c"(r[2]), "=d"(r[3]) : "a"(leaf), "c"(0)); };
    id(0);
    if (r[0] < 7) return false;
    id(1);
    if ((r[2] & (1u << 27)) == 0 || (r[2] & (1u << 28)) == 0) return false;   // OSXSAVE, AVX
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    if ((lo & 6u) != 6u) return false;
    id(7);
    return (r[1] & (1u << 5)) != 0;
}
inline const bool g_avx2 = detect_avx2();

STRATA_SCAN_FN size_t outside_avx2(const int64_t* t, size_t n, uint32_t limit) {
    // inside: the high half is 0 and the low half is below `limit` (unsigned, as max(x, limit - 1) == limit - 1)
    const __m256i top = _mm256_set1_epi64x((long long) (limit - 1u));
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256i v = _mm256_loadu_si256((const __m256i*) (t + i));
        const unsigned in = (unsigned) _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_max_epu32(v, top), top));
        if (in != 0xFFFFFFFFu) return i + (size_t) (__builtin_ctz(~in) / 8);
    }
    return i;
}
STRATA_SCAN_FN size_t outside_avx2(const int32_t* t, size_t n, uint32_t limit) {
    const __m256i top = _mm256_set1_epi32((int) (limit - 1u));
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256i v = _mm256_loadu_si256((const __m256i*) (t + i));
        const unsigned in = (unsigned) _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_max_epu32(v, top), top)));
        if (in != 0xFFu) return i + (size_t) __builtin_ctz(~in);
    }
    return i;
}
STRATA_SCAN_FN size_t same_avx2(const int32_t* a, const int32_t* b, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const unsigned eq = (unsigned) _mm256_movemask_ps(_mm256_castsi256_ps(
            _mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i*) (a + i)), _mm256_loadu_si256((const __m256i*) (b + i)))));
        if (eq != 0xFFu) return i + (size_t) __builtin_ctz(~eq);
    }
    return i;
}
STRATA_SCAN_FN size_t same_avx2(const int32_t* a, const int64_t* b, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256i w = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i*) (a + i)));
        const unsigned eq = (unsigned) _mm256_movemask_pd(_mm256_castsi256_pd(
            _mm256_cmpeq_epi64(w, _mm256_loadu_si256((const __m256i*) (b + i)))));
        if (eq != 0xFu) return i + (size_t) __builtin_ctz(~eq);
    }
    return i;
}
STRATA_SCAN_FN size_t narrow_avx2(const int64_t* in, size_t n, int32_t* out) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 lo = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i*) (in + i)));
        const __m256 hi = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i*) (in + i + 4)));
        const __m256i p = _mm256_castps_si256(_mm256_shuffle_ps(lo, hi, 0x88));   // the low halves: 0 1 4 5 | 2 3 6 7
        _mm256_storeu_si256((__m256i*) (out + i), _mm256_permute4x64_epi64(p, 0xD8));
    }
    return i;
}
STRATA_SCAN_FN uint64_t negative_avx2(const int32_t* v) {   // 64 values
    uint64_t m = 0;
    for (int j = 0; j < 8; ++j)
        m |= (uint64_t) (unsigned) _mm256_movemask_ps(_mm256_loadu_ps((const float*) (v + 8 * j))) << (8 * j);
    return m;
}
STRATA_SCAN_FN uint64_t positive_avx2(const int32_t* v) {
    const __m256i zero = _mm256_setzero_si256();
    uint64_t m = 0;
    for (int j = 0; j < 8; ++j)
        m |= (uint64_t) (unsigned) _mm256_movemask_ps(_mm256_castsi256_ps(
                 _mm256_cmpgt_epi32(_mm256_loadu_si256((const __m256i*) (v + 8 * j)), zero))) << (8 * j);
    return m;
}
STRATA_SCAN_FN uint64_t at_least_avx2(const float* v, float lim) {
    const __m256 l = _mm256_set1_ps(lim);
    uint64_t m = 0;
    for (int j = 0; j < 8; ++j)
        m |= (uint64_t) (unsigned) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v + 8 * j), l, _CMP_GE_OQ)) << (8 * j);
    return m;
}
STRATA_SCAN_FN void swap_ends_avx2(const float* u, const int32_t* r, int n8, float& most, float& least) {   // n8: a multiple of 8
    __m256 hi = _mm256_set1_ps(most), lo = _mm256_set1_ps(least);
    const __m256 none_hi = hi, none_lo = lo;
    for (int i = 0; i < n8; i += 8) {
        const __m256 v = _mm256_loadu_ps(u + i), miss = _mm256_loadu_ps((const float*) (r + i));   // (the sign bit: not in VRAM)
        hi = _mm256_max_ps(hi, _mm256_blendv_ps(none_hi, v, miss));
        lo = _mm256_min_ps(lo, _mm256_blendv_ps(v, none_lo, miss));
    }
    alignas(32) float h[8], l[8];
    _mm256_store_ps(h, hi);
    _mm256_store_ps(l, lo);
    for (int j = 0; j < 8; ++j) { most = h[j] > most ? h[j] : most; least = l[j] < least ? l[j] : least; }
}
STRATA_SCAN_FN size_t usage_avx2(float* u, size_t n, double* heat, float decay, float* snap) {
    const __m256 d = _mm256_set1_ps(decay);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(u + i);
        _mm256_storeu_ps(snap + i, v);
        if (heat != nullptr) {
            _mm256_storeu_pd(heat + i, _mm256_add_pd(_mm256_loadu_pd(heat + i), _mm256_cvtps_pd(_mm256_castps256_ps128(v))));
            _mm256_storeu_pd(heat + i + 4, _mm256_add_pd(_mm256_loadu_pd(heat + i + 4), _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1))));
        }
        _mm256_storeu_ps(u + i, _mm256_mul_ps(v, d));
    }
    return i;
}
#define STRATA_SCAN_TRY(expr) (g_avx2 ? (expr) : (size_t) 0)
#else
#define STRATA_SCAN_TRY(expr) ((size_t) 0)
#endif

/// The index of the first id outside [0, limit), n when there is none.
template <class Id>
size_t first_outside(const Id* t, size_t n, int64_t limit) {
    size_t i = 0;
#if defined(STRATA_SCAN_AVX2)
    if (limit > 0 && limit <= INT32_MAX) i = STRATA_SCAN_TRY(outside_avx2(t, n, (uint32_t) limit));
#endif
    for (; i < n; ++i)
        if (t[i] < 0 || (int64_t) t[i] >= limit) return i;
    return n;
}

/// How many leading ids two lists of n share (int32 against int32 or int64, compared as int64).
inline size_t common_prefix(const int32_t* a, const int32_t* b, size_t n) {
    size_t i = STRATA_SCAN_TRY(same_avx2(a, b, n));
    while (i < n && a[i] == b[i]) ++i;
    return i;
}
inline size_t common_prefix(const int32_t* a, const int64_t* b, size_t n) {
    size_t i = STRATA_SCAN_TRY(same_avx2(a, b, n));
    while (i < n && (int64_t) a[i] == b[i]) ++i;
    return i;
}

/// out[i] = (int32_t) in[i]
inline void narrow(const int64_t* in, size_t n, int32_t* out) {
    for (size_t i = STRATA_SCAN_TRY(narrow_avx2(in, n, out)); i < n; ++i) out[i] = (int32_t) in[i];
}

/// Bit j of the result: v[j] < 0 / v[j] > 0 / v[j] >= lim, for the n <= 64 values of one word.
inline uint64_t negative_bits(const int32_t* v, int n) {
#if defined(STRATA_SCAN_AVX2)
    if (n == 64 && g_avx2) return negative_avx2(v);
#endif
    uint64_t m = 0;
    for (int j = 0; j < n; ++j) m |= (uint64_t) (v[j] < 0) << j;
    return m;
}
inline uint64_t positive_bits(const int32_t* v, int n) {
#if defined(STRATA_SCAN_AVX2)
    if (n == 64 && g_avx2) return positive_avx2(v);
#endif
    uint64_t m = 0;
    for (int j = 0; j < n; ++j) m |= (uint64_t) (v[j] > 0) << j;
    return m;
}
inline uint64_t at_least_bits(const float* v, int n, float lim) {
#if defined(STRATA_SCAN_AVX2)
    if (n == 64 && g_avx2) return at_least_avx2(v, lim);
#endif
    uint64_t m = 0;
    for (int j = 0; j < n; ++j) m |= (uint64_t) (v[j] >= lim) << j;
    return m;
}
inline int lowest_bit(uint64_t m) {   // m != 0
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_ctzll(m);
#else
    int j = 0;
    while (((m >> j) & 1u) == 0) ++j;
    return j;
#endif
}
/// fn(base + j) for every set bit j, ascending
template <class Fn>
void each_bit(uint64_t m, int base, Fn&& fn) {
    for (; m != 0; m &= m - 1) fn(base + lowest_bit(m));
}
/// fn(e) for every e in [0, n) with v[e] < 0, ascending (the experts a residency row does not hold)
template <class Fn>
void each_negative(const int32_t* v, int n, Fn&& fn) {
    for (int b = 0; b < n; b += 64) each_bit(negative_bits(v + b, n - b < 64 ? n - b : 64), b, fn);
}
inline int count_negative(const int32_t* v, int n) {
    int c = 0;
    for (int b = 0; b < n; b += 64)
        for (uint64_t m = negative_bits(v + b, n - b < 64 ? n - b : 64); m != 0; m &= m - 1) ++c;
    return c;
}

/// Can the adaptive tier swap anything in a layer: its most used missing expert (r < 0), used at least `enough`, is ahead of the least
/// used resident one by `gain`.
inline bool swap_pays(const float* u, const int32_t* r, int n, float enough, float gain) {
    float most = -std::numeric_limits<float>::infinity(), least = std::numeric_limits<float>::infinity();
    int i = 0;
#if defined(STRATA_SCAN_AVX2)
    if (g_avx2) swap_ends_avx2(u, r, i = n & ~7, most, least);
#endif
    for (; i < n; ++i) {
        if (r[i] < 0) most = u[i] > most ? u[i] : most;
        else least = u[i] < least ? u[i] : least;
    }
    return most >= enough && !(most < least + gain);
}

/// One round of the routing counts: snap = u, heat += u (null: not kept), u *= decay.
inline void usage_round(float* u, size_t n, double* heat, float decay, float* snap) {
    for (size_t i = STRATA_SCAN_TRY(usage_avx2(u, n, heat, decay, snap)); i < n; ++i) {
        snap[i] = u[i];
        if (heat != nullptr) heat[i] += (double) snap[i];
        u[i] *= decay;
    }
}
#undef STRATA_SCAN_TRY

}  // namespace strata::core::scan
