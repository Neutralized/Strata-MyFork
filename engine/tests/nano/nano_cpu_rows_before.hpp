// tests/nano/nano_cpu_rows_before.hpp - the MXFP4 expert rows of native_expert.cpp at 3c0338658, verbatim: the reference of
// nano_cpu_rows_parity.cpp and nano_cpu_rows_bench.cpp.
#pragma once
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/nano/f32_mid.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace before {
using namespace strata::kernels::cpu;

inline float mx_e8m0(uint8_t e) noexcept {   // UP's e8m0_to_f32: 0 for e == 0 (the block is skipped)
    if (e == 0) return 0.0f;
    const uint32_t bits = (uint32_t) e << 23;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float mx_bf16_round(float x) noexcept {   // UP's bf16_round_f32
    uint32_t u;
    std::memcpy(&u, &x, sizeof(float));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    std::memcpy(&x, &u, sizeof(float));
    return x;
}

inline float mx_clamped_relu2(float x) noexcept {   // UP's clamped_relu2_scalar, clamp 16
    if (x <= 0.0f) return 0.0f;
    float c = kNanoActClamp * std::tanh(x / kNanoActClamp);
    if (!strata::nano::f32_mid()) c = mx_bf16_round(c);
    if (strata::nano::g_act_f16) return c * c;   // fp16 rows on the cards (f32_mid.hpp): here the row is F32 anyway, so it is not rounded
    return c > 0.0f ? mx_bf16_round(c * c) : 0.0f;
}

// Portable rows (a CPU without AVX2/FMA): same block order, scalar sums - not UP's bits, never taken on the target PCs.
constexpr float kMxE2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                               -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
float mx_dot_scalar(const uint8_t* row, const float* x, int K) noexcept {
    float total = 0.0f;
    for (int b = 0; b < K / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * kMxfp4BlockBytes;
        const float sc = mx_e8m0(blk[0]);
        if (sc == 0.0f) continue;
        const float* xb = x + b * 32;
        float bacc = 0.0f;
        for (int j = 0; j < 16; ++j)
            bacc += kMxE2M1[blk[1 + j] & 0x0F] * xb[j] + kMxE2M1[blk[1 + j] >> 4] * xb[j + 16];
        total += bacc * sc;
    }
    return total;
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
#define STRATA_MX_AVX2 1
#define MX_AVX2 __attribute__((target("avx2,fma")))

MX_AVX2 inline float mx_hsum(__m256 v) noexcept {   // UP's hsum256_ps_avx2
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// One block's 32 doubled E2M1 values in element order: q0 = values 0..15, q1 = values 16..31 (int8)
MX_AVX2 inline void mx_block_q(const uint8_t* blk, __m128i& q0, __m128i& q1) noexcept {
    const __m128i lut_2x = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
    q0 = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
    q1 = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
}

// The weights of an expert the cards do not hold come from RAM, and computing on one token takes about as long as reading it: the
// row kernels ask for the bytes kMxPrefetch ahead (every second 17-byte block: once a cache line), so the two overlap.  PF = false:
// the hardware prefetchers alone.  The values are the same either way.
constexpr size_t kMxPrefetch = 2048;

// UP's nc_mxfp4_dot_f32_avx2_impl (= each row of nc_mxfp4_gemv_4rows_avx2_impl): per block mul + 3 fmadd, then
// fmadd(block, 0.5 * scale, total); four rows interleaved for the loads, each row's arithmetic unchanged.
// `ahead`: the prefetch distance, at least the four rows read at once.
template <bool PF>
MX_AVX2 void mx_dot4_avx2(const uint8_t* const* rows, int nr, const float* x, int K, float* out, size_t ahead) noexcept {
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int b = 0; b < K / 32; ++b) {
        const float* xb = x + b * 32;
        const __m256 x0 = _mm256_loadu_ps(xb + 0), x1 = _mm256_loadu_ps(xb + 8);
        const __m256 x2 = _mm256_loadu_ps(xb + 16), x3 = _mm256_loadu_ps(xb + 24);
        for (int i = 0; i < nr; ++i) {
            const uint8_t* blk = rows[i] + (size_t) b * kMxfp4BlockBytes;
            if (PF && (b & 1) == 0) _mm_prefetch(reinterpret_cast<const char*>(blk) + ahead, _MM_HINT_T0);
            const uint8_t e = blk[0];
            if (e == 0) continue;
            const __m256 vs = _mm256_set1_ps(0.5f * mx_e8m0(e));
            __m128i q0, q1;
            mx_block_q(blk, q0, q1);
            __m256 ba = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), x0);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), x1, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), x2, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), x3, ba);
            acc[i] = _mm256_fmadd_ps(ba, vs, acc[i]);
        }
    }
    for (int i = 0; i < nr; ++i) out[i] = mx_hsum(acc[i]);
}

// UP's nc_mxfp4_row_multi_tok_avx2_impl: the block's weights scaled once (w = q * 0.5 scale), then per token 4 fmadd.
template <bool PF>
MX_AVX2 void mx_row_multi_avx2(const uint8_t* row, const float* const* x, int cnt, int K, float* out) noexcept {
    __m256 acc[8];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm256_setzero_ps();
    for (int b = 0; b < K / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * kMxfp4BlockBytes;
        if (PF && (b & 1) == 0) _mm_prefetch(reinterpret_cast<const char*>(blk) + kMxPrefetch, _MM_HINT_T0);
        const uint8_t e = blk[0];
        if (e == 0) continue;
        const __m256 vs = _mm256_set1_ps(0.5f * mx_e8m0(e));
        __m128i q0, q1;
        mx_block_q(blk, q0, q1);
        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vs);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), vs);
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vs);
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), vs);
        const int off = b * 32;
        for (int m = 0; m < cnt; ++m) {
            const float* xb = x[m] + off;
            __m256 a = acc[m];
            a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0), a);
            a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), a);
            a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), a);
            a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), a);
            acc[m] = a;
        }
    }
    for (int m = 0; m < cnt; ++m) out[m] = mx_hsum(acc[m]);
}
// WindowInvariant for 2..MAXT tokens: mx_dot4_avx2's per-token arithmetic bit for bit (mul + 3 fmadd per block, then
// fmadd(block, 0.5 * scale, total), same hsum), with the block's weights decoded once for all tokens.  A row's value
// is then the same in a 1-token decode window and in an N-token verify window (spec == no-spec).
template <bool PF>
MX_AVX2 void mx_row_multi_inv_avx2(const uint8_t* row, const float* const* x, int cnt, int K, float* out) noexcept {
    __m256 acc[MAXT];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm256_setzero_ps();
    for (int b = 0; b < K / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * kMxfp4BlockBytes;
        if (PF && (b & 1) == 0) _mm_prefetch(reinterpret_cast<const char*>(blk) + kMxPrefetch, _MM_HINT_T0);
        const uint8_t e = blk[0];
        if (e == 0) continue;
        const __m256 vs = _mm256_set1_ps(0.5f * mx_e8m0(e));
        __m128i q0, q1;
        mx_block_q(blk, q0, q1);
        const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
        const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
        const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
        const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));
        const int off = b * 32;
        for (int m = 0; m < cnt; ++m) {
            const float* xb = x[m] + off;
            __m256 ba = _mm256_mul_ps(w0, _mm256_loadu_ps(xb + 0));
            ba = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), ba);
            ba = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), ba);
            ba = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), ba);
            acc[m] = _mm256_fmadd_ps(ba, vs, acc[m]);
        }
    }
    for (int m = 0; m < cnt; ++m) out[m] = mx_hsum(acc[m]);
}

// mx_clamped_relu2 on n values in place, eight at a time, the same bits: tanh as the rational approximation P(x) / Q(x) of
// degree 13 / 6 (a few ulp off std::tanh), which the rounding to bf16 hides unless the 16 dropped bits lie within 64 of the
// tie - those values take the scalar function.  Checked against it on every positive float up to 1e6; above 7.9 * 16 tanh is 1.
MX_AVX2 void mx_clamped_relu2_avx2(float* v, int n) noexcept {
    const bool mid = strata::nano::f32_mid(), wide = strata::nano::g_act_f16;
    const __m256 zero = _mm256_setzero_ps();
    const __m256i one = _mm256_set1_epi32(1), half = _mm256_set1_epi32(0x7FFF), low = _mm256_set1_epi32(0xFFFF);
    const __m256i high = _mm256_set1_epi32((int) 0xFFFF0000u);
    auto round_bf16 = [&](__m256i u) MX_AVX2 {   // mx_bf16_round
        const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), one);
        return _mm256_and_si256(_mm256_add_epi32(u, _mm256_add_epi32(half, lsb)), high);
    };
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 in = _mm256_loadu_ps(v + i);
        const __m256 pos = _mm256_cmp_ps(in, zero, _CMP_GT_OQ);
        if (_mm256_testz_ps(pos, pos)) { _mm256_storeu_ps(v + i, zero); continue; }
        const __m256 x = _mm256_min_ps(_mm256_mul_ps(_mm256_and_ps(in, pos), _mm256_set1_ps(1.0f / kNanoActClamp)), _mm256_set1_ps(7.9f));
        const __m256 x2 = _mm256_mul_ps(x, x);
        __m256 p = _mm256_set1_ps(-2.76076847742355e-16f);
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(2.00018790482477e-13f));
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-8.60467152213735e-11f));
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(5.12229709037114e-08f));
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(1.48572235717979e-05f));
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(6.37261928875436e-04f));
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(4.89352455891786e-03f));
        p = _mm256_mul_ps(p, x);
        __m256 q = _mm256_set1_ps(1.19825839466702e-06f);
        q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(1.18534705686654e-04f));
        q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(2.26843463243900e-03f));
        q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(4.89352518554385e-03f));
        const __m256i u = _mm256_castps_si256(_mm256_mul_ps(_mm256_set1_ps(kNanoActClamp), _mm256_div_ps(p, q)));
        const __m256i off = _mm256_abs_epi32(_mm256_sub_epi32(_mm256_and_si256(u, low), _mm256_set1_epi32(0x8000)));
        int near_tie = _mm256_movemask_ps(_mm256_and_ps(pos, _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(64), off))));
        if (mid) near_tie = 0;   // one rounding, at the end: a value on its edge may take the other neighbour, as on the cards
        const __m256 c = _mm256_castsi256_ps(mid ? u : round_bf16(u));
        const __m256i sq0 = _mm256_castps_si256(_mm256_mul_ps(c, c)), sq = wide ? sq0 : round_bf16(sq0);
        alignas(32) float in_s[8];
        if (near_tie != 0) _mm256_store_ps(in_s, in);
        _mm256_storeu_ps(v + i, _mm256_and_ps(_mm256_castsi256_ps(sq), pos));
        for (int k = 0; near_tie != 0; ++k, near_tie >>= 1)
            if (near_tie & 1) v[i + k] = mx_clamped_relu2(in_s[k]);
    }
    if (mid && i < n) {   // the last n % 8 through the same eight lanes: a value must not depend on where the pool cut the rows
        alignas(32) float tail[8] = {};
        std::memcpy(tail, v + i, sizeof(float) * (size_t) (n - i));
        mx_clamped_relu2_avx2(tail, 8);
        std::memcpy(v + i, tail, sizeof(float) * (size_t) (n - i));
        return;
    }
    for (; i < n; ++i) v[i] = mx_clamped_relu2(v[i]);
}
#undef MX_AVX2
#endif

// STRATA_NANO_CPU_FAST=0: no software prefetch and the scalar activation (the same values, slower)
bool mx_fast() {
    static const bool on = [] { const char* e = std::getenv("STRATA_NANO_CPU_FAST"); return e == nullptr || e[0] != '0'; }();
    return on;
}

// Rows [r0, r1) of one MXFP4 matrix (row_bytes apart from `w`) against `nt` F32 inputs of K values: y[t][r - r0 + 0]
// via `put(t, r, value)`.  multi: UP's multi-token row for 2..8 tokens; otherwise every token takes the single-row dot.
template <class Put>
void mx_rows(const uint8_t* w, size_t row_bytes, int K, const float* const* x, int nt, int r0, int r1, bool multi,
             Put put) {
#if defined(STRATA_MX_AVX2)
    static const bool avx2 = cpu_avx2_ok(), fast = mx_fast();
    if (avx2) {
        if (multi && nt > 1) {
            const auto row = fast ? mx_row_multi_avx2<true> : mx_row_multi_avx2<false>;
            float om[MAXT];
            for (int r = r0; r < r1; ++r) {
                row(w + (size_t) r * row_bytes, x, nt, K, om);
                for (int t = 0; t < nt; ++t) put(t, r, om[t]);
            }
            return;
        }
        if (nt > 1) {   // WindowInvariant: the single-token arithmetic, weights decoded once per row
            const auto row = fast ? mx_row_multi_inv_avx2<true> : mx_row_multi_inv_avx2<false>;
            float om[MAXT];
            for (int r = r0; r < r1; ++r) {
                row(w + (size_t) r * row_bytes, x, nt, K, om);
                for (int t = 0; t < nt; ++t) put(t, r, om[t]);
            }
            return;
        }
        const auto dot4 = fast ? mx_dot4_avx2<true> : mx_dot4_avx2<false>;
        const size_t ahead = (std::max)(kMxPrefetch, 4 * row_bytes);
        for (int t = 0; t < nt; ++t)
            for (int r = r0; r < r1; r += 4) {
                const int nr = (std::min)(4, r1 - r);
                const uint8_t* rows[4];
                for (int i = 0; i < nr; ++i) rows[i] = w + (size_t) (r + i) * row_bytes;
                float o4[4];
                dot4(rows, nr, x[t], K, o4, ahead);
                for (int i = 0; i < nr; ++i) put(t, r + i, o4[i]);
            }
        return;
    }
#endif
    (void) multi;
    for (int t = 0; t < nt; ++t)
        for (int r = r0; r < r1; ++r) put(t, r, mx_dot_scalar(w + (size_t) r * row_bytes, x[t], K));
}

template <NativeArithmetic Arithmetic>
void nano_up_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0,
                  int r1) {
    const float* x[MAXT];
    for (int t = 0; t < nt; ++t) x[t] = static_cast<const float*>(act[t]);
#if defined(STRATA_MX_AVX2)
    static const bool vec = cpu_avx2_ok() && mx_fast();
    if (vec) {   // the rows first, then their activation eight at a time
        mx_rows(blob + f.up_off, f.gu_row, (int) f.n_embd, x, nt, r0, r1, Arithmetic == NativeArithmetic::Default,
                [ff](int t, int r, float v) { ff[t][r] = v; });
        for (int t = 0; t < nt; ++t) mx_clamped_relu2_avx2(ff[t] + r0, r1 - r0);
        return;
    }
#endif
    mx_rows(blob + f.up_off, f.gu_row, (int) f.n_embd, x, nt, r0, r1, Arithmetic == NativeArithmetic::Default,
            [ff](int t, int r, float v) { ff[t][r] = mx_clamped_relu2(v); });
}

template <NativeArithmetic Arithmetic>
void nano_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out, int r0,
                    int r1) {
    const float* h[MAXT];
    for (int t = 0; t < nt; ++t) h[t] = static_cast<const float*>(hq[t]);
    mx_rows(blob + f.down_off, f.d_row, (int) f.n_ff, h, nt, r0, r1, Arithmetic == NativeArithmetic::Default,
            [out](int t, int r, float v) { out[t][r] = v; });
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
/// the list of active neurons of nano_mx_rows.hpp at 9cd099bab, verbatim
__attribute__((target("avx2,fma"))) inline void mx_active_avx2(const float* const* h, int nt, int K, NativeActive& A) {
    const __m256 z = _mm256_setzero_ps();
    int n = 0;
    float* a = A.a.data();
    for (int b = 0; b < K; b += 32) {
        uint32_t u = 0;
        for (int t = 0; t < nt; ++t)
            for (int j = 0; j < 4; ++j)   // NaN is not 0, -0 is
                u |= (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(h[t] + b + 8 * j), z, _CMP_NEQ_UQ)) << (8 * j);
        for (int i = 0; u != 0 && i < 8; ++i) {
            uint32_t m = (u >> i) & 0x01010101u;
            for (int left = __builtin_popcount(m); m != 0; m &= m - 1) {
                const int k = b + i + __builtin_ctz(m);
                A.col[(size_t) n++] = (uint32_t) k | (uint32_t) --left << 16;
                for (int t = 0; t < nt; ++t) *a++ = h[t][k];
            }
        }
    }
    A.n = n;
}
#endif

}  // namespace before
