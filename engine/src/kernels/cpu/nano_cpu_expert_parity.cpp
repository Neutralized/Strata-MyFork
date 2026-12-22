// src/kernels/cpu/nano_cpu_expert_parity.cpp - the Nano CPU expert path (native_expert.cpp, MXFP4 up -> ClampedReLU2(16)
// -> MXFP4 down, F32 activations) against UP's CPU expert arithmetic, on random MXFP4 blocks at the real shape
// (768 -> 4096 -> 768) and T = 1, 3, 16 tokens routed to one expert.
//
// UP = src-nemochonk-base engine/src/nemochonk: the AVX2 row functions of nc_cpu_mxfp4_avx2.cpp, clamped_relu2_scalar /
// bf16_round_f32 / e8m0_to_f32 of nc_cpu_mxfp4.cpp and convert_mxfp4_blk_to_ocp of nc_gguf.hpp, copied verbatim below
// (only the namespace and `static` changed), and CpuMxfp4Pool::run_single_range's MXFP4 group logic (phases 0 and 1):
// one token = gemv_4rows, 2..8 tokens = row_multi_tok; UP groups at most 8 tokens, so T = 16 runs as 8 + 8.
// Checked: native_gu_rows / native_down_rows (Default) vs UP's groups, the WindowInvariant rows vs UP's one-token
// path, and ExpertPool::run_split_multi_native (the engine's entry, Default) vs UP.  CPU only; rc 77 without AVX2.
#include "strata/nano/f32_mid.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace up {
// ---- verbatim from nc_cpu_mxfp4.cpp ----
static inline float e8m0_to_f32(uint8_t e) noexcept {
    if (e == 0) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float v;
    std::memcpy(&v, &bits, sizeof(float));
    return v;
}

static inline float bf16_round_f32(float x) noexcept {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(float));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    std::memcpy(&x, &u, sizeof(float));
    return x;
}

static inline float clamped_relu2_scalar(float x, float clamp_scale) noexcept {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * std::tanh(x / clamp_scale);
    c = bf16_round_f32(c);
    return c > 0.0f ? bf16_round_f32(c * c) : 0.0f;
}

// ---- verbatim from nc_gguf.hpp (nc_dq) ----
inline void convert_mxfp4_blk_to_ocp(const uint8_t* src, uint8_t* dst_packed, uint8_t* dst_scale,
                                     int64_t rows, int64_t K) noexcept {
    const int64_t nb = K / 32;
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* srow = src + r * nb * 17;
        uint8_t* prow = dst_packed + r * (K / 2);
        uint8_t* erow = dst_scale + r * nb;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = srow + b * 17;
            erow[b] = blk[0];
            uint8_t nib[32];
            for (int j = 0; j < 16; ++j) {
                nib[j]      = blk[1 + j] & 0x0Fu;
                nib[j + 16] = blk[1 + j] >> 4;
            }
            uint8_t* pb = prow + b * 16;
            for (int j = 0; j < 16; ++j) {
                pb[j] = (uint8_t)((nib[2 * j] & 0x0Fu) | ((nib[2 * j + 1] & 0x0Fu) << 4));
            }
        }
    }
}

// ---- verbatim from nc_cpu_mxfp4_avx2.cpp ----
inline float hsum256_ps_avx2(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline float e8m0_to_f32_avx2(uint8_t e) noexcept {
    if (e == 0) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

void nc_mxfp4_gemv_4rows_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                   const uint8_t* scale_base,  size_t scale_stride,
                                   const float* x, int K, float out4[4]) noexcept {
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    const uint8_t* p0 = packed_base, *p1 = p0 + packed_stride, *p2 = p1 + packed_stride, *p3 = p2 + packed_stride;
    const uint8_t* s0 = scale_base,  *s1 = s0 + scale_stride,  *s2 = s1 + scale_stride,  *s3 = s2 + scale_stride;

    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = x + (b << 5);
        const __m256 x0 = _mm256_loadu_ps(xb + 0),  x1 = _mm256_loadu_ps(xb + 8);
        const __m256 x2 = _mm256_loadu_ps(xb + 16), x3 = _mm256_loadu_ps(xb + 24);
        auto do_row = [&](const uint8_t* pr, uint8_t e, __m256& acc) {
            if (e == 0) return;
            const __m256 vs = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e));
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + (b << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
            const __m128i q0 = _mm_unpacklo_epi8(lo, hi), q1 = _mm_unpackhi_epi8(lo, hi);
            __m256 ba = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), x0);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), x1, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), x2, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), x3, ba);
            acc = _mm256_fmadd_ps(ba, vs, acc);
        };
        do_row(p0, s0[b], acc0); do_row(p1, s1[b], acc1);
        do_row(p2, s2[b], acc2); do_row(p3, s3[b], acc3);
    }
    out4[0] = hsum256_ps_avx2(acc0); out4[1] = hsum256_ps_avx2(acc1);
    out4[2] = hsum256_ps_avx2(acc2); out4[3] = hsum256_ps_avx2(acc3);
}

void nc_mxfp4_row_multi_tok_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                      const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept {
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc[8];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const __m256 vs = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
        const __m128i q1 = _mm_unpackhi_epi8(lo, hi);

        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vs);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), vs);
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vs);
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), vs);

        const int off = b << 5;
        for (int m = 0; m < cnt; ++m) {
            const float* xb = x_ptrs[m] + off;
            __m256 a = acc[m];
            a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0),  a);
            a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8),  a);
            a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), a);
            a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), a);
            acc[m] = a;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = hsum256_ps_avx2(acc[m]);
}

// ---- CpuMxfp4Pool::run_single_range, MXFP4 group: phase 0 (rows of w1 -> clamped_relu2) and phase 1 (rows of w2),
// one group of `cnt` tokens, weight 1, one thread (the result of a row does not depend on the tiling) ----
void expert_group(const uint8_t* w1p, const uint8_t* w1s, const uint8_t* w2p, const uint8_t* w2s,
                  const float* const* x, int cnt, int H, int I, float clamp, float* const* out, float* inter) {
    const size_t w1_pstride = (size_t) (H >> 1), w1_sstride = (size_t) (H >> 5);
    const size_t w2_pstride = (size_t) (I >> 1), w2_sstride = (size_t) (I >> 5);
    if (cnt == 1) {
        for (int r = 0; r < I; r += 4) {   // I % 4 == 0
            float o4[4];
            nc_mxfp4_gemv_4rows_avx2_impl(w1p + (size_t) r * w1_pstride, w1_pstride, w1s + (size_t) r * w1_sstride, w1_sstride, x[0], H, o4);
            for (int i = 0; i < 4; ++i) inter[r + i] = clamped_relu2_scalar(o4[i], clamp);
        }
        for (int r = 0; r < H; r += 4) {
            float o4[4];
            nc_mxfp4_gemv_4rows_avx2_impl(w2p + (size_t) r * w2_pstride, w2_pstride, w2s + (size_t) r * w2_sstride, w2_sstride, inter, I, o4);
            for (int i = 0; i < 4; ++i) out[0][r + i] = 0.0f + o4[i] * 1.0f;
        }
        return;
    }
    float om[8];
    for (int r = 0; r < I; ++r) {
        nc_mxfp4_row_multi_tok_avx2_impl(w1p + (size_t) r * w1_pstride, w1s + (size_t) r * w1_sstride, x, cnt, H, om);
        for (int m = 0; m < cnt; ++m) inter[(size_t) m * I + r] = clamped_relu2_scalar(om[m], clamp);
    }
    const float* xi[8];
    for (int m = 0; m < cnt; ++m) xi[m] = inter + (size_t) m * I;
    for (int r = 0; r < H; ++r) {
        nc_mxfp4_row_multi_tok_avx2_impl(w2p + (size_t) r * w2_pstride, w2s + (size_t) r * w2_sstride, xi, cnt, I, om);
        for (int m = 0; m < cnt; ++m) out[m][r] = 0.0f + om[m] * 1.0f;
    }
}
}  // namespace up

namespace cpu = strata::kernels::cpu;

namespace {
constexpr int kH = 768, kI = 4096;   // Nano kExpertShape: latent 768, ff 4096

struct Err {
    double max_rel = 0.0;   // max |a - b| / max(|b|, 1e-30) over nonzero references
    double max_abs = 0.0;
    long long diff = 0, n = 0;
    void add(float a, float b) {
        ++n;
        if (std::memcmp(&a, &b, 4) != 0) ++diff;
        const double d = std::fabs((double) a - (double) b);
        max_abs = std::max(max_abs, d);
        if (b != 0.0f) max_rel = std::max(max_rel, d / std::fabs((double) b));
        else if (d != 0.0) max_rel = std::max(max_rel, 1.0);
    }
};

// Random GGUF type-39 rows: e mostly in [118, 127] (UP-like magnitudes), ~2% zero scales, random nibbles.
void fill_rows(std::vector<uint8_t>& v, size_t rows, int K, std::mt19937& g) {
    const int nb = K / 32;
    v.resize(rows * (size_t) nb * 17);
    std::uniform_int_distribution<int> nib(0, 255), ex(118, 127), z(0, 49);
    for (size_t i = 0; i < rows * (size_t) nb; ++i) {
        uint8_t* blk = v.data() + i * 17;
        blk[0] = z(g) == 0 ? 0 : (uint8_t) ex(g);
        for (int j = 0; j < 16; ++j) blk[1 + j] = (uint8_t) nib(g);
    }
}
}  // namespace

int main() {
    strata::nano::g_f32_mid = 0;   // the references round as UP does
    if (!cpu::cpu_avx2_ok()) {
        std::printf("nano_cpu_expert_parity: no AVX2/FMA on this CPU - skipped\n");
        return 77;
    }
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(cpu::kMxfp4Type, cpu::kMxfp4Type, kH, kI, f, err)) {
        std::printf("native_fmt refused the Nano shape: %s\n", err.c_str());
        return 1;
    }
    {   // a Qwen pair is refused in the Nano build
        cpu::NativeFmt q;
        std::string e2;
        if (cpu::native_fmt(12, 8, kH, kI, q, e2)) { std::printf("native_fmt accepted Q4_K/Q8_0 in the Nano build\n"); return 1; }
    }
    std::mt19937 g(20261220);
    std::vector<uint8_t> up_rows, down_rows;
    fill_rows(up_rows, kI, kH, g);
    fill_rows(down_rows, kH, kI, g);
    std::vector<uint8_t> blob(f.bytes);
    if (up_rows.size() != f.down_off || up_rows.size() + down_rows.size() != f.bytes) { std::printf("blob size mismatch\n"); return 1; }
    std::memcpy(blob.data(), up_rows.data(), up_rows.size());
    std::memcpy(blob.data() + f.down_off, down_rows.data(), down_rows.size());
    // UP's OCP form of the same weights
    std::vector<uint8_t> w1p((size_t) kI * kH / 2), w1s((size_t) kI * kH / 32), w2p((size_t) kH * kI / 2), w2s((size_t) kH * kI / 32);
    up::convert_mxfp4_blk_to_ocp(up_rows.data(), w1p.data(), w1s.data(), kI, kH);
    up::convert_mxfp4_blk_to_ocp(down_rows.data(), w2p.data(), w2s.data(), kH, kI);

    cpu::ExpertPool pool(3, false);
    bool ok = true;
    for (int T : {1, 3, 16}) {
        std::vector<std::vector<float>> x((size_t) T, std::vector<float>(kH));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : x) for (float& a : v) a = nd(g);

        // UP reference: groups of at most 8 tokens (Default) and one token at a time (WindowInvariant's reference)
        std::vector<std::vector<float>> ref_g((size_t) T, std::vector<float>(kH)), ref_1((size_t) T, std::vector<float>(kH));
        std::vector<float> inter((size_t) 8 * kI);
        for (int t0 = 0; t0 < T; t0 += cpu::MAXT) {
            const int cnt = std::min(cpu::MAXT, T - t0);
            const float* xp[8];
            float* op[8];
            for (int m = 0; m < cnt; ++m) { xp[m] = x[(size_t) (t0 + m)].data(); op[m] = ref_g[(size_t) (t0 + m)].data(); }
            up::expert_group(w1p.data(), w1s.data(), w2p.data(), w2s.data(), xp, cnt, kH, kI, 16.0f, op, inter.data());
        }
        for (int t = 0; t < T; ++t) {
            const float* xp[1] = {x[(size_t) t].data()};
            float* op[1] = {ref_1[(size_t) t].data()};
            up::expert_group(w1p.data(), w1s.data(), w2p.data(), w2s.data(), xp, 1, kH, kI, 16.0f, op, inter.data());
        }

        // ours: native_quant_act -> native_gu_rows -> native_down_rows, MAXT tokens per call (the pool's job width)
        Err e_def, e_inv, e_pool;
        for (int inv = 0; inv < 2; ++inv) {
            for (int t0 = 0; t0 < T; t0 += cpu::MAXT) {
                const int nt = std::min(cpu::MAXT, T - t0);
                std::vector<std::vector<float>> act((size_t) nt, std::vector<float>(kH)), ff((size_t) nt, std::vector<float>(kI)),
                    out((size_t) nt, std::vector<float>(kH));
                const void* ap[cpu::MAXT];
                const void* hp[cpu::MAXT];
                float* fp[cpu::MAXT];
                float* opp[cpu::MAXT];
                for (int m = 0; m < nt; ++m) {
                    cpu::native_quant_act(f, x[(size_t) (t0 + m)].data(), act[(size_t) m].data());
                    ap[m] = act[(size_t) m].data(); fp[m] = ff[(size_t) m].data(); hp[m] = ff[(size_t) m].data(); opp[m] = out[(size_t) m].data();
                }
                // two row ranges each, as the pool cuts them
                for (int c = 0; c < 2; ++c) {
                    const int r0 = kI * c / 2, r1 = kI * (c + 1) / 2;
                    if (inv) cpu::native_gu_rows_invariant(f, blob.data(), ap, nt, fp, r0, r1);
                    else cpu::native_gu_rows(f, blob.data(), ap, nt, fp, r0, r1);
                }
                for (int c = 0; c < 3; ++c) {
                    const int r0 = kH * c / 3, r1 = kH * (c + 1) / 3;
                    if (inv) cpu::native_down_rows_invariant(f, blob.data(), hp, nt, opp, r0, r1);
                    else cpu::native_down_rows(f, blob.data(), hp, nt, opp, r0, r1);
                }
                for (int m = 0; m < nt; ++m)
                    for (int r = 0; r < kH; ++r)
                        (inv ? e_inv : e_def).add(out[(size_t) m][(size_t) r], (inv ? ref_1 : ref_g)[(size_t) (t0 + m)][(size_t) r]);
            }
        }
        // the engine entry: ExpertPool::run_split_multi_native (Default arithmetic, ff rows handed to the down rows)
        {
            std::vector<cpu::ExpertJobMulti> jobs((size_t) ((T + cpu::MAXT - 1) / cpu::MAXT));
            std::vector<std::vector<float>> act((size_t) T, std::vector<float>(kH)), out((size_t) T, std::vector<float>(kH, -1.0f));
            for (size_t j = 0; j < jobs.size(); ++j) {
                jobs[j].blob = blob.data();
                const int t0 = (int) j * cpu::MAXT;
                jobs[j].nt = std::min(cpu::MAXT, T - t0);
                for (int m = 0; m < jobs[j].nt; ++m) {
                    cpu::native_quant_act(f, x[(size_t) (t0 + m)].data(), act[(size_t) (t0 + m)].data());
                    jobs[j].nact[m] = act[(size_t) (t0 + m)].data();
                    jobs[j].out[m] = out[(size_t) (t0 + m)].data();
                }
            }
            pool.run_split_multi_native(f, jobs.data(), (int) jobs.size());
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < kH; ++r) e_pool.add(out[(size_t) t][(size_t) r], ref_g[(size_t) t][(size_t) r]);
        }
        auto line = [&](const char* what, const Err& e) {
            const bool pass = e.max_rel <= 1e-6;
            ok = ok && pass;
            std::printf("T=%-2d %-34s max rel %.3e  max abs %.3e  differing bits %lld / %lld  %s\n", T, what, e.max_rel,
                        e.max_abs, e.diff, e.n, pass ? "OK" : "FAIL");
        };
        line("rows Default vs UP groups", e_def);
        line("rows WindowInvariant vs UP 1-token", e_inv);
        line("ExpertPool native vs UP groups", e_pool);
    }
    std::printf("nano_cpu_expert_parity: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
