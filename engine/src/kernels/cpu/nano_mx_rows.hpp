// src/kernels/cpu/nano_mx_rows.hpp - NemoChonk-Nano's routed experts on the CPU: MXFP4 up -> ClampedReLU2(16) -> MXFP4 down,
// F32 activations.  Included by native_expert.cpp and by the row kernels' parity test and benchmark (tests/nano).
//
// UP's arithmetic (src-nemochonk-base engine/src/nemochonk/nc_cpu_mxfp4_avx2.cpp / nc_cpu_mxfp4.cpp), read from the GGUF
// blocks in place.  UP repacks a type-39 block into OCP order first (convert_mxfp4_blk_to_ocp); its unpacklo / unpackhi
// of the low / high nibble lookups then hold values 0..15 / 16..31 - exactly the low / high nibble lookups of the GGUF
// block itself, so the same registers, the same FMA order and the same horizontal sum give UP's bits.
#pragma once
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/nano/f32_mid.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strata::kernels::cpu::mx {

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
inline constexpr float kMxE2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
inline float mx_dot_scalar(const uint8_t* row, const float* x, int K) noexcept {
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

struct alignas(64) MxScale { float v[256]; };
constexpr MxScale mx_scale_table() {   // 0.5 * mx_e8m0(e), from its bits: 0, the subnormal 2^-127, 2^(e - 128), inf
    MxScale t{};
    for (uint32_t e = 1; e < 256; ++e) t.v[e] = std::bit_cast<float>(e == 1 ? 0x00400000u : e == 255 ? 0x7F800000u : (e - 1) << 23);
    return t;
}
inline constexpr MxScale kMxHalfScale = mx_scale_table();

MX_AVX2 inline float mx_hsum(__m256 v) noexcept {   // UP's hsum256_ps_avx2: ((0+4) + (1+5)) + ((2+6) + (3+7))
    const __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 p = _mm_add_ps(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(_mm_add_ss(p, _mm_movehl_ps(p, p)));
}
MX_AVX2 inline __m128 mx_hsum4(const __m256* a) noexcept {   // mx_hsum of a[0..3], the same pairs
    const __m256 s02 = _mm256_add_ps(_mm256_permute2f128_ps(a[0], a[2], 0x20), _mm256_permute2f128_ps(a[0], a[2], 0x31));
    const __m256 s13 = _mm256_add_ps(_mm256_permute2f128_ps(a[1], a[3], 0x20), _mm256_permute2f128_ps(a[1], a[3], 0x31));
    const __m256 p = _mm256_add_ps(_mm256_shuffle_ps(s02, s13, 0x88), _mm256_shuffle_ps(s02, s13, 0xDD));
    const __m128 lo = _mm256_castps256_ps128(p), hi = _mm256_extractf128_ps(p, 1);   // 0 0 1 1 | 2 2 3 3
    return _mm_add_ps(_mm_shuffle_ps(lo, hi, 0x88), _mm_shuffle_ps(lo, hi, 0xDD));
}
template <int N>
MX_AVX2 inline void mx_hsums(const __m256* a, float* out) noexcept {
    int i = 0;
    for (; i + 4 <= N; i += 4) _mm_storeu_ps(out + i, mx_hsum4(a + i));
    for (; i < N; ++i) out[i] = mx_hsum(a[i]);
}

// One block's 32 doubled E2M1 values in element order: w[0..1] = values 0..15, w[2..3] = values 16..31
MX_AVX2 inline void mx_block_w(const uint8_t* blk, __m256* w) noexcept {
    const __m128i lut_2x = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
    const __m128i q0 = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
    const __m128i q1 = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
    w[0] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
    w[1] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
    w[2] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
    w[3] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));
}

// The weights of an expert the cards do not hold come from RAM, and computing on one token takes about as long as reading it: the
// row kernels ask for the bytes kMxPrefetch ahead (every second 17-byte block: once a cache line), so the two overlap.  PF = false:
// the hardware prefetchers alone.  The values are the same either way.
constexpr size_t kMxPrefetch = 2048;

// Rows [r0, r1) of a matrix (rb bytes a row) against `x`: out[t][r].  The row and token counts of a kernel are template
// arguments, so its sums stay in registers.
using MxRowsFn = void (*)(const uint8_t* w, size_t rb, int K, const float* const* x, int r0, int r1, float* const* out);

// UP's nc_mxfp4_dot_f32_avx2_impl (= each row of nc_mxfp4_gemv_4rows_avx2_impl): per block mul + 3 fmadd, then
// fmadd(block, 0.5 * scale, total); NR rows interleaved for the loads, each row's arithmetic unchanged.
// `ahead`: the prefetch distance, at least the four rows read at once.
template <int NR, bool PF>
MX_AVX2 inline void mx_dot(const uint8_t* w, size_t rb, const float* x, int K, float* out, size_t ahead) noexcept {
    __m256 acc[NR];
    for (int i = 0; i < NR; ++i) acc[i] = _mm256_setzero_ps();
    for (int b = 0; b < K / 32; ++b) {
        const float* xb = x + b * 32;
        const __m256 x0 = _mm256_loadu_ps(xb + 0), x1 = _mm256_loadu_ps(xb + 8);
        const __m256 x2 = _mm256_loadu_ps(xb + 16), x3 = _mm256_loadu_ps(xb + 24);
        for (int i = 0; i < NR; ++i) {
            const uint8_t* blk = w + (size_t) i * rb + (size_t) b * kMxfp4BlockBytes;
            if (PF && (b & 1) == 0) _mm_prefetch(reinterpret_cast<const char*>(blk) + ahead, _MM_HINT_T0);
            const uint8_t e = blk[0];
            if (e == 0) continue;
            __m256 q[4];
            mx_block_w(blk, q);
            __m256 ba = _mm256_mul_ps(q[0], x0);
            ba = _mm256_fmadd_ps(q[1], x1, ba);
            ba = _mm256_fmadd_ps(q[2], x2, ba);
            ba = _mm256_fmadd_ps(q[3], x3, ba);
            acc[i] = _mm256_fmadd_ps(ba, _mm256_broadcast_ss(&kMxHalfScale.v[e]), acc[i]);
        }
    }
    mx_hsums<NR>(acc, out);
}
template <bool PF>
MX_AVX2 void mx_rows_1(const uint8_t* w, size_t rb, int K, const float* const* x, int r0, int r1, float* const* out) {
    const size_t ahead = (std::max)(kMxPrefetch, 4 * rb);
    const float* x0 = x[0];
    float* o = out[0];
    int r = r0;
    for (; r + 4 <= r1; r += 4) mx_dot<4, PF>(w + (size_t) r * rb, rb, x0, K, o + r, ahead);
    for (; r < r1; ++r) mx_dot<1, PF>(w + (size_t) r * rb, rb, x0, K, o + r, ahead);
}

// NT = 2..MAXT tokens, the block's weights decoded once for all of them.
// INV (WindowInvariant): mx_dot's per-token arithmetic bit for bit (mul + 3 fmadd per block, then fmadd(block, 0.5 * scale,
// total), same hsum).  A row's value is then the same in a 1-token decode window and in an N-token verify window (spec == no-spec).
// Otherwise UP's nc_mxfp4_row_multi_tok_avx2_impl: the weights scaled once (w = q * 0.5 scale), then per token 4 fmadd.
template <int NT, bool PF, bool INV>
MX_AVX2 void mx_rows_n(const uint8_t* w, size_t rb, int K, const float* const* x, int r0, int r1, float* const* out) {
    const float* xt[NT];
    for (int m = 0; m < NT; ++m) xt[m] = x[m];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 acc[NT];
        for (int m = 0; m < NT; ++m) acc[m] = _mm256_setzero_ps();
        for (int b = 0; b < K / 32; ++b) {
            const uint8_t* blk = row + (size_t) b * kMxfp4BlockBytes;
            if (PF && (b & 1) == 0) _mm_prefetch(reinterpret_cast<const char*>(blk) + kMxPrefetch, _MM_HINT_T0);
            const uint8_t e = blk[0];
            if (e == 0) continue;
            const __m256 vs = _mm256_broadcast_ss(&kMxHalfScale.v[e]);
            __m256 q[4];
            mx_block_w(blk, q);
            if constexpr (!INV)
                for (int j = 0; j < 4; ++j) q[j] = _mm256_mul_ps(q[j], vs);
            for (int m = 0; m < NT; ++m) {
                const float* xb = xt[m] + b * 32;
                if constexpr (INV) {
                    __m256 ba = _mm256_mul_ps(q[0], _mm256_loadu_ps(xb + 0));
                    ba = _mm256_fmadd_ps(q[1], _mm256_loadu_ps(xb + 8), ba);
                    ba = _mm256_fmadd_ps(q[2], _mm256_loadu_ps(xb + 16), ba);
                    ba = _mm256_fmadd_ps(q[3], _mm256_loadu_ps(xb + 24), ba);
                    acc[m] = _mm256_fmadd_ps(ba, vs, acc[m]);
                } else {
                    __m256 a = _mm256_fmadd_ps(q[0], _mm256_loadu_ps(xb + 0), acc[m]);
                    a = _mm256_fmadd_ps(q[1], _mm256_loadu_ps(xb + 8), a);
                    a = _mm256_fmadd_ps(q[2], _mm256_loadu_ps(xb + 16), a);
                    acc[m] = _mm256_fmadd_ps(q[3], _mm256_loadu_ps(xb + 24), a);
                }
            }
        }
        float om[NT];
        mx_hsums<NT>(acc, om);
        for (int m = 0; m < NT; ++m) out[m][r] = om[m];
    }
}
static_assert(MAXT == 8);
template <bool PF, bool INV>
inline constexpr MxRowsFn kMxRows[MAXT + 1] = {nullptr, mx_rows_1<PF>, mx_rows_n<2, PF, INV>, mx_rows_n<3, PF, INV>, mx_rows_n<4, PF, INV>,
                                               mx_rows_n<5, PF, INV>, mx_rows_n<6, PF, INV>, mx_rows_n<7, PF, INV>, mx_rows_n<8, PF, INV>};

// mx_clamped_relu2 on n values in place, eight at a time, the same bits: tanh as the rational approximation P(x) / Q(x) of
// degree 13 / 6 (a few ulp off std::tanh), which the rounding to bf16 hides unless the 16 dropped bits lie within 64 of the
// tie - those values take the scalar function.  Checked against it on every positive float up to 1e6; above 7.9 * 16 tanh is 1.
// MID = f32_mid(): one rounding, at the end, so a value on its edge may take the other neighbour, as on the cards.  WIDE = g_act_f16.
template <bool MID, bool WIDE>
MX_AVX2 void mx_clamped_relu2_avx2(float* v, int n) noexcept {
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
        const __m256 c = _mm256_castsi256_ps(MID ? u : round_bf16(u));
        const __m256i sq0 = _mm256_castps_si256(_mm256_mul_ps(c, c)), sq = WIDE ? sq0 : round_bf16(sq0);
        _mm256_storeu_ps(v + i, _mm256_and_ps(_mm256_castsi256_ps(sq), pos));
        if constexpr (!MID) {
            const __m256i off = _mm256_abs_epi32(_mm256_sub_epi32(_mm256_and_si256(u, low), _mm256_set1_epi32(0x8000)));
            int near_tie = _mm256_movemask_ps(_mm256_and_ps(pos, _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(64), off))));
            if (near_tie == 0) continue;
            alignas(32) float in_s[8];
            _mm256_store_ps(in_s, in);
            for (int k = 0; near_tie != 0; ++k, near_tie >>= 1)
                if (near_tie & 1) v[i + k] = mx_clamped_relu2(in_s[k]);
        }
    }
    if (i == n) return;
    if constexpr (MID) {   // the last n % 8 through the same eight lanes: a value must not depend on where the pool cut the rows
        alignas(32) float tail[8] = {};
        std::memcpy(tail, v + i, sizeof(float) * (size_t) (n - i));
        mx_clamped_relu2_avx2<MID, WIDE>(tail, 8);
        std::memcpy(v + i, tail, sizeof(float) * (size_t) (n - i));
    } else {
        for (; i < n; ++i) v[i] = mx_clamped_relu2(v[i]);
    }
}
using MxActFn = void (*)(float* v, int n);
inline MxActFn mx_act_fn() {   // by the two switches as they are now: the tests set them while running
    static constexpr MxActFn fn[2][2] = {{mx_clamped_relu2_avx2<false, false>, mx_clamped_relu2_avx2<false, true>},
                                         {mx_clamped_relu2_avx2<true, false>, mx_clamped_relu2_avx2<true, true>}};
    return fn[strata::nano::f32_mid()][strata::nano::g_act_f16];
}
#endif

// STRATA_NANO_CPU_FAST=0: no software prefetch and the scalar activation (the same values, slower)
struct MxCpu { bool avx2, fast; };
inline MxCpu mx_cpu() {
    static const MxCpu c = [] { const char* e = std::getenv("STRATA_NANO_CPU_FAST"); return MxCpu{cpu_avx2_ok(), e == nullptr || e[0] != '0'}; }();
    return c;
}

// Rows [r0, r1) of one MXFP4 matrix (row_bytes apart from `w`) against `nt` F32 inputs of K values: out[t][r].
// multi: UP's multi-token row for 2..8 tokens; otherwise every token gets the single-row dot's bits.
inline void mx_rows(MxCpu cpu, const uint8_t* w, size_t row_bytes, int K, const float* const* x, int nt, int r0, int r1, bool multi,
                    float* const* out) {
    if (nt <= 0) return;
#if defined(STRATA_MX_AVX2)
    if (cpu.avx2) {
        const MxRowsFn* const fn = multi ? (cpu.fast ? kMxRows<true, false> : kMxRows<false, false>)
                                         : (cpu.fast ? kMxRows<true, true> : kMxRows<false, true>);
        fn[nt](w, row_bytes, K, x, r0, r1, out);
        return;
    }
#endif
    (void) cpu;
    (void) multi;
    for (int t = 0; t < nt; ++t)
        for (int r = r0; r < r1; ++r) out[t][r] = mx_dot_scalar(w + (size_t) r * row_bytes, x[t], K);
}

template <NativeArithmetic Arithmetic>
void nano_up_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0,
                  int r1) {
    const float* x[MAXT];
    for (int t = 0; t < nt; ++t) x[t] = static_cast<const float*>(act[t]);
    const MxCpu cpu = mx_cpu();
    mx_rows(cpu, blob + f.up_off, f.gu_row, (int) f.n_embd, x, nt, r0, r1, Arithmetic == NativeArithmetic::Default, ff);
    // the rows first, then their activation eight at a time
#if defined(STRATA_MX_AVX2)
    if (cpu.avx2 && cpu.fast) {
        const MxActFn relu2 = mx_act_fn();
        for (int t = 0; t < nt; ++t) relu2(ff[t] + r0, r1 - r0);
        return;
    }
#endif
    for (int t = 0; t < nt; ++t)
        for (int r = r0; r < r1; ++r) ff[t][r] = mx_clamped_relu2(ff[t][r]);
}

template <NativeArithmetic Arithmetic>
void nano_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out, int r0,
                    int r1) {
    const float* h[MAXT];
    for (int t = 0; t < nt; ++t) h[t] = static_cast<const float*>(hq[t]);
    mx_rows(mx_cpu(), blob + f.down_off, f.d_row, (int) f.n_ff, h, nt, r0, r1, Arithmetic == NativeArithmetic::Default, out);
}

#if defined(STRATA_MX_AVX2)
#undef MX_AVX2
#endif
}  // namespace strata::kernels::cpu::mx
