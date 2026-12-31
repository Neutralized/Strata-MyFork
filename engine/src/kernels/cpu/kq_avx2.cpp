// src/kernels/cpu/kq_avx2.cpp - Unsloth UD-Q4_K_XL's expert rows (Q4_K gate/up, Q5_1 and Q8_0 down) for several tokens at once, and the BF16
// router dots of the routing-aware prefetch.
//
// The dot kernels themselves (one weight row against up to 8 tokens' quantised activations, every token's result bit-identical to the
// single-token Avx2 dot of the quant layer) are in kq_dots_avx2.cpp; this file is the glue: the token-group loop, the SwiGLU of the gate / up
// rows and the BF16 router dots (an estimate only: no bit contract).
//
// The gain over one-token dots is the weight-side work and the weight bytes, read once per verify window instead of once per token.
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/cpu/row_prefetch.hpp"
#include "kq_dots_avx2.hpp"   // kqd::q4k_dot, q5_1_dot_nt, q8_0_dot_nt (and the block types)

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

constexpr int MAXT = 8;   // the verify window's tokens per group (kVerifyMaxT)

// sum of the 8 lanes: (high half + low half), then the two 64-bit halves, then the two lanes
inline float bf16_hsum8(const __m256 x) {
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

void dot_rows(int type, const uint8_t* row, int n, const void* const* act, int nt, float* res) {
    switch (type) {
        case 12: kqd::q4k_dot((const block_q4_K*) row, n / QK_K, act, nt, res); break;
        case 7: kqd::q5_1_dot_nt((const block_q5_1*) row, n / QK5_1, act, nt, res); break;
        case 8: kqd::q8_0_dot_nt((const block_q8_0*) row, n / QK8_0, act, nt, res); break;
        default: break;
    }
}

// ---- Q8_0 weights, F32 activations
constexpr int kQ8Block = 34;   // bytes of 32 weights: the fp16 scale, then int8
inline __m256 weights8(const uint8_t* p) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*) p))); }
/// res[t] = the row (nb blocks) . x[t], M tokens: per lane of 8, the block's four products in order times its scale, added block by block
template <int M>
inline void q8f32_dot(const uint8_t* w, int nb, const float* const* x, float* res) {
    __m256 acc[M];
    for (int t = 0; t < M; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb;) {
        const int m = nb - b < 8 ? nb - b : 8;
        alignas(16) uint16_t half[8] = {};
        alignas(32) float scale[8];
        for (int i = 0; i < m; ++i) std::memcpy(half + i, w + (size_t) i * kQ8Block, 2);
        _mm256_store_ps(scale, _mm256_cvtph_ps(_mm_load_si128((const __m128i*) half)));
        for (int i = 0; i < m; ++i, ++b, w += kQ8Block) {
            const __m256 w0 = weights8(w + 2), w1 = weights8(w + 10), w2 = weights8(w + 18), w3 = weights8(w + 26), d = _mm256_broadcast_ss(scale + i);
            for (int t = 0; t < M; ++t) {
                const float* v = x[t] + (size_t) b * 32;
                __m256 s = _mm256_mul_ps(w0, _mm256_loadu_ps(v));
                s = _mm256_fmadd_ps(w1, _mm256_loadu_ps(v + 8), s);
                s = _mm256_fmadd_ps(w2, _mm256_loadu_ps(v + 16), s);
                s = _mm256_fmadd_ps(w3, _mm256_loadu_ps(v + 24), s);
                acc[t] = _mm256_fmadd_ps(d, s, acc[t]);
            }
        }
    }
    for (int t = 0; t < M; ++t) res[t] = bf16_hsum8(acc[t]);
}
inline void q8f32_row(const uint8_t* w, int nb, const float* const* x, int nt, float* res) {
    for (int t = 0; t < nt; t += 4)
        switch (nt - t) {
            case 1: q8f32_dot<1>(w, nb, x + t, res + t); break;
            case 2: q8f32_dot<2>(w, nb, x + t, res + t); break;
            case 3: q8f32_dot<3>(w, nb, x + t, res + t); break;
            default: q8f32_dot<4>(w, nb, x + t, res + t); break;
        }
}
/// e^x to about 1 ulp, x within [-87, 88]
inline __m256 exp8(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(88.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(_mm256_mul_ps(p, r), r, r);
    p = _mm256_add_ps(p, _mm256_set1_ps(1.0f));
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23)));
}

}  // namespace

void q8f32_rows(const uint8_t* w, size_t row_bytes, int n, const float* const* x, int nt, float* const* out, int r0, int r1, int ahead, int hint) {
    float res[16];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* p = w + (size_t) r * row_bytes;
        if (ahead > 0 && r + ahead < r1) row_prefetch_range(p + (size_t) ahead * row_bytes, row_bytes, hint);
        for (int t = 0; t < nt; t += 16) {
            const int m = nt - t < 16 ? nt - t : 16;
            q8f32_row(p, n / 32, x + t, m, res);
            for (int k = 0; k < m; ++k) out[t + k][r] = res[k];
        }
    }
}

void q8f32_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const float* const* x, int nt, float* const* ff, int r0, int r1,
                   int ahead, int hint) {
    for (int t0 = 0; t0 < nt; t0 += 16) {
        const int m = nt - t0 < 16 ? nt - t0 : 16;
        for (int c = r0; c < r1; c += 8) {   // 8 hidden columns: their gate and up values, then SwiGLU
            const int k = r1 - c < 8 ? r1 - c : 8;
            alignas(32) float gate[16][8] = {}, up[16][8] = {}, h[8];
            float res[16];
            for (int i = 0; i < k; ++i) {
                const uint8_t* g = blob + (size_t) (c + i) * gu_row;
                const uint8_t* u = g + up_off;
                if (t0 == 0 && ahead > 0 && c + i + ahead < r1) {
                    row_prefetch_range(g + (size_t) ahead * gu_row, gu_row, hint);
                    row_prefetch_range(u + (size_t) ahead * gu_row, gu_row, hint);
                }
                q8f32_row(g, n / 32, x + t0, m, res);
                for (int t = 0; t < m; ++t) gate[t][i] = res[t];
                q8f32_row(u, n / 32, x + t0, m, res);
                for (int t = 0; t < m; ++t) up[t][i] = res[t];
            }
            for (int t = 0; t < m; ++t) {
                const __m256 a = _mm256_load_ps(gate[t]), e = exp8(_mm256_sub_ps(_mm256_setzero_ps(), a));
                _mm256_store_ps(h, _mm256_mul_ps(_mm256_div_ps(a, _mm256_add_ps(_mm256_set1_ps(1.0f), e)), _mm256_load_ps(up[t])));
                std::memcpy(ff[t0 + t] + c, h, (size_t) k * sizeof(float));
            }
        }
    }
}

void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int m = nt - t0 < 4 ? nt - t0 : 4;
        const float* x0 = x + (size_t) t0 * cols;
        const float* x1 = x0 + cols;
        const float* x2 = x1 + cols;
        const float* x3 = x2 + cols;
        for (int r = 0; r < rows; ++r) {
            const uint16_t* wr = w + (size_t) r * (size_t) cols;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(),
                   a3 = _mm256_setzero_ps();
            for (int c = 0; c + 8 <= cols; c += 8) {
                const __m256 wf = _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (wr + c))), 16));
                a0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x0 + c), a0);
                if (m > 1) a1 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x1 + c), a1);
                if (m > 2) a2 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x2 + c), a2);
                if (m > 3) a3 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x3 + c), a3);
            }
            out[(size_t) t0 * rows + r] = bf16_hsum8(a0);
            if (m > 1) out[(size_t) (t0 + 1) * rows + r] = bf16_hsum8(a1);
            if (m > 2) out[(size_t) (t0 + 2) * rows + r] = bf16_hsum8(a2);
            if (m > 3) out[(size_t) (t0 + 3) * rows + r] = bf16_hsum8(a3);
        }
    }
}

void bf16_rows_dot(const uint16_t* w, int rows, int cols, const float* x, float* out) {
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t) r * (size_t) cols;
        __m256 acc = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            const __m256i h = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (wr + c)));
            acc = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(h, 16)), _mm256_loadu_ps(x + c), acc);
        }
        float s = bf16_hsum8(acc);
        for (; c < cols; ++c) {
            const uint32_t b = (uint32_t) wr[c] << 16;
            float f;
            std::memcpy(&f, &b, 4);
            s += f * x[c];
        }
        out[r] = s;
    }
}

void kq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        float g[MAXT], u[MAXT];
        for (int r = r0; r < r1; ++r) {
            dot_rows(type, blob + (size_t) r * gu_row, n, act + t0, m, g);
            dot_rows(type, blob + up_off + (size_t) r * gu_row, n, act + t0, m, u);
            // native_gu_rows' own SwiGLU expression: the same bits as the per-token ggml path
            for (int t = 0; t < m; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
}

void kq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        float s[MAXT];
        for (int r = r0; r < r1; ++r) {
            dot_rows(type, w + (size_t) r * row_bytes, n, act + t0, m, s);
            for (int t = 0; t < m; ++t) out[t0 + t][r] = s[t];
        }
    }
}

}  // namespace strata::kernels::cpu
