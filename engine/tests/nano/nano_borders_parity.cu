// tests/nano/nano_borders_parity.cu - nano_bits_parity's part "borders": what a stage's first and last launches make of a window's or a
// prompt's rows.
//   tokens: the tokens' Q8_0 rows into the streams on the card.  Every value must be scale * int8 as double precision gives it (a F32 holds it);
//           the path before (fp16 / bf16 on the host, then widened) is measured against the same product.  Mapped rows written anew for every
//           launch, as a window's are; rows on the card, as a prompt's
//   concat: the drafter's first norm on the Q8_0 rows: the bits of the norm of the exact F32 rows; its error against double precision, before and
//           now; rows without a token (a picture's) as before
//   hand-off: the last write into the mapped rows and the first reads from them, against the launches with the copies: bit for bit; the
//           host reads the rows as soon as end_mark's word is there, and they are written anew for every launch
//   prompt: prefill.cpp nano_stage's pieces with pictures among the tokens: the tokens exact, the pictures as before
#include "nano_kernels.cuh"
#include "nano_joined.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/nano/act16.hpp"
#include "strata/nano/f32_mid.hpp"
#include "strata/nano/shape.hpp"
#include "strata/platform/cpu_relax.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)
using namespace strata::nano;
using namespace strata::nano::nk;
namespace sk = strata::kernels;
using bf = __nv_bfloat16;

namespace before {   // nano_joined.cu's embedding of the drafter's tokens as it was
__device__ __forceinline__ uint16_t jn_st(float x, bool f16) {
    if (f16) {   // the largest finite value instead of an infinity, a NaN stays one
        const __half h = __float2half(x > 65504.0f ? 65504.0f : x < -65504.0f ? -65504.0f : x);
        uint16_t r;
        __builtin_memcpy(&r, &h, 2);
        return r;
    }
    const uint32_t i = __float_as_uint(x);
    return ((i & 0x7FFFFFFFu) > 0x7F800000u) ? (uint16_t) ((i >> 16) | 64u) : (uint16_t) ((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
}
__device__ __forceinline__ uint32_t jn_st2(float a, float b, bool f16) { return (uint32_t) jn_st(a, f16) | ((uint32_t) jn_st(b, f16) << 16); }
void jn_check(const char* what) {
    const cudaError_t e = cudaPeekAtLastError();
    if (e != cudaSuccess && e != cudaErrorNotReady) { std::fprintf(stderr, "[nano] FATAL: %s: %s\n", what, cudaGetErrorString(e)); std::abort(); }
}
// ---- iq_kernels.cu dq_q8_0 (blocks of an fp16 scale and 32 int8), then the row in 16 bits; four values a thread
__global__ void __launch_bounds__(256) k_nano_embed_rows16(const uint8_t* __restrict__ table, size_t row_bytes, const int32_t* __restrict__ tokens, int H,
                                                           uint2* __restrict__ out, bool h16) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= H / 4) return;
    const uint8_t* b = table + (size_t) tokens[t] * row_bytes + (size_t) (i >> 3) * 34;
    float d = __half2float(*reinterpret_cast<const __half*>(b));
#if STRATA_LANE_OPS_AMD && defined(__HIP_DEVICE_COMPILE__)
    __asm__("" : "+v"(d));   // the scale as its own conversion: v_fma_mix, which the product may become, takes an fp16 denormal as 0
#endif
    const int v = *reinterpret_cast<const int*>(b + 2 + (i & 7) * 4);
    const float q0 = (float) ((v << 24) >> 24), q1 = (float) ((v << 16) >> 24), q2 = (float) ((v << 8) >> 24), q3 = (float) (v >> 24);
    out[(int64_t) t * (H / 4) + i] = make_uint2(jn_st2(q0 * d, q1 * d, h16), jn_st2(q2 * d, q3 * d, h16));
}
void nano_embed_rows16(const void* table, size_t row_bytes, const int32_t* tokens, int T, int H, uint16_t* out, void* stream) {
    if (T < 1) return;
    if (H % 32 != 0 || T > 65535) { std::fprintf(stderr, "[nano] FATAL: nano_embed_rows16: %d rows of %d\n", T, H); std::abort(); }
    k_nano_embed_rows16<<<dim3((unsigned) ((H / 4 + 255) / 256), (unsigned) T), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(table), row_bytes, tokens,
                                                                                                               H, reinterpret_cast<uint2*>(out), nano_act_f16());
    jn_check("nano_embed_rows16");
}
}  // namespace before

namespace {
constexpr int H = kHidden, NB = H / 32;
constexpr size_t RB = (size_t) NB * 34;
cudaStream_t st;
std::mt19937 rng(20261223);

template <class T> T* card(size_t n) { T* d; CK(cudaMalloc(&d, n * sizeof(T))); return d; }
template <class T> struct Mapped {   // as the windows' staging
    T *h = nullptr, *d = nullptr;
    explicit Mapped(size_t n) {
        CK(cudaHostAlloc((void**) &h, n * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostGetDevicePointer((void**) &d, h, 0));
        std::memset(h, 0, n * sizeof(T));
    }
    ~Mapped() { (void) cudaFreeHost(h); }
};
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
void fence() { std::atomic_thread_fence(std::memory_order_seq_cst); strata_store_fence(); }
template <class F> double us(F&& f) {   // the best of 4 x 6
    double best = 1e12;
    for (int r = 0; r < 4; ++r) {
        CK(cudaStreamSynchronize(st));
        const auto t = std::chrono::steady_clock::now();
        for (int i = 0; i < 6; ++i) f();
        CK(cudaStreamSynchronize(st));
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 6);
    }
    return best;
}

// ---- a table of token rows: the first ones take every fp16 code as a scale once (denormals, both zeros, infinities, NaN), the others
// scales like a model's; int8 of every value, -128 among them
constexpr int kOdd = (65536 + NB - 1) / NB, kRows = kOdd + 300;
std::vector<uint8_t> table() {
    std::vector<uint8_t> t((size_t) kRows * RB);
    for (auto& x : t) x = (uint8_t) rng();
    for (int r = 0; r < kRows; ++r) for (int b = 0; b < NB; ++b) {
        const uint16_t s = r < kOdd ? (uint16_t) (r * NB + b) : (uint16_t) (0x1000u + rng() % 0x1800u);
        std::memcpy(&t[(size_t) r * RB + (size_t) b * 34], &s, 2);
    }
    return t;
}
double product(const std::vector<uint8_t>& t, int row, int h) {
    const uint8_t* b = &t[(size_t) row * RB + (size_t) (h / 32) * 34];
    uint16_t s;
    std::memcpy(&s, b, 2);
    const int e = (s >> 10) & 31, m = s & 1023;
    const double a = e == 31 ? (m ? std::nan("") : INFINITY) : e ? std::ldexp(1024 + m, e - 25) : std::ldexp(m, -24);
    return (s & 0x8000 ? -a : a) * (double) (int8_t) b[2 + h % 32];
}
bool same(float x, double want) {   // bit for bit, the zeros' signs too; a NaN is a NaN
    if (std::isnan(want)) return std::isnan(x);
    const float w = (float) want;
    return (double) w == want && std::memcmp(&x, &w, 4) == 0;
}
struct Off { size_t n = 0, off = 0; double worst = 0; };   // values that are not the product, and how far (finite ones)
void judge(Off& o, float x, double want) {
    ++o.n;
    if (same(x, want)) return;
    ++o.off;
    if (std::isfinite(want) && want != 0) o.worst = std::max(o.worst, std::fabs((double) x / want - 1));
}

int tokens(const std::vector<uint8_t>& tab) {
    int bad = 0;
    constexpr int TM = 600, G = 3 * H;   // G guard values behind the last row
    Mapped<uint8_t> rows((size_t) TM * RB);
    Mapped<int32_t> pos((size_t) TM + 4);
    Mapped<uint16_t> rows16((size_t) TM * H);
    uint8_t* rows_d = card<uint8_t>((size_t) TM * RB);
    uint16_t* r16_d = card<uint16_t>((size_t) TM * H);
    int32_t* pos_d = card<int32_t>((size_t) TM + 4);
    float* s = card<float>((size_t) TM * 3 * H + G);
    for (int act = 0; act < 2; ++act) for (int usual = 0; usual < 2; ++usual) for (int on_card = 0; on_card < 2; ++on_card) {
        g_act_f16 = act != 0;   // (the exact rows do not depend on it)
        Off now, was;
        size_t apart = 0, wrong_pos = 0, past = 0;
        int runs = 0, next = 0;
        for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 16, 40, 512, TM}) for (int k = 0; k < (T <= 16 ? 60 : 3); ++k, ++runs) {
            std::vector<int> id((size_t) T);
            for (int& x : id) x = usual ? kOdd + (int) (rng() % (kRows - kOdd)) : next++ % kOdd;
            for (int t = 0; t < T; ++t) {
                std::memcpy(rows.h + (size_t) t * RB, &tab[(size_t) id[(size_t) t] * RB], RB);
                act16_q8_0_row(&tab[(size_t) id[(size_t) t] * RB], H, rows16.h + (size_t) t * H);
                pos.h[t] = (int32_t) rng();
            }
            fence();
            CK(cudaMemsetAsync(s, 0xAB, ((size_t) T * 3 * H + G) * 4, st));
            CK(cudaMemsetAsync(pos_d, 0xAB, ((size_t) T + 1) * 4, st));
            if (on_card) CK(cudaMemcpyAsync(rows_d, rows.h, (size_t) T * RB, cudaMemcpyHostToDevice, st));
            nano_token_streams(on_card ? rows_d : rows.d, s, T, H, pos.d, pos_d, st);
            const auto a = down(s, (size_t) T * 3 * H + G);
            const auto p = down(pos_d, (size_t) T + 1);
            for (int t = 0; t < T; ++t) {
                wrong_pos += p[(size_t) t] != pos.h[t];
                for (int h = 0; h < H; ++h) {
                    const size_t i = (size_t) t * 3 * H + h;
                    judge(now, a[i], product(tab, id[(size_t) t], h));
                    apart += std::memcmp(&a[i], &a[i + H], 4) != 0 || std::memcmp(&a[i], &a[i + 2 * H], 4) != 0;
                }
            }
            wrong_pos += (uint32_t) p[(size_t) T] != 0xABABABABu;
            for (size_t i = (size_t) T * 3 * H; i < a.size(); ++i) { uint32_t u; std::memcpy(&u, &a[i], 4); past += u != 0xABABABABu; }
            if (k == 0 && act) {   // the launches before: copy, then widen
                CK(cudaMemsetAsync(pos_d, 0xAB, ((size_t) T + 1) * 4, st));
                nano_token_streams(rows.d, s, T, H, nullptr, nullptr, st);
                wrong_pos += (uint32_t) down(pos_d, 1)[0] != 0xABABABABu;   // no positions asked for: none written
                sk::copy_from_mapped((float*) r16_d, (const float*) rows16.d, (int64_t) T * H / 2, st);
                nc_embed_to_wide_streams((const bf*) r16_d, s, T, H, 3, st);
                const auto b = down(s, (size_t) T * 3 * H);
                for (int t = 0; t < T; ++t) for (int h = 0; h < H; ++h) judge(was, b[(size_t) t * 3 * H + h], product(tab, id[(size_t) t], h));
            }
        }
        bad += now.off != 0 || apart != 0 || wrong_pos != 0 || past != 0 || (act && was.off == 0);
        std::printf("borders tokens, %s scales, rows %s: %d runs, %zu of %zu values are not the exact product, %zu unlike between streams, %zu wrong positions, %zu past the end",
                    usual ? "usual" : "all  ", on_card ? "on the card" : "mapped     ", runs, now.off, now.n, apart, wrong_pos, past);
        if (act) std::printf("; before: %zu of %zu, up to %.1e of the value", was.off, was.n, was.worst);
        std::printf("\n");
    }
    g_act_f16 = true;
    for (int T : {1, 2, 3, 8, 512}) {
        const double before = us([&] { sk::copy_i32_from_mapped(pos_d, pos.d, T, st); sk::copy_from_mapped((float*) r16_d, (const float*) rows16.d, (int64_t) T * H / 2, st);
                                       nc_embed_to_wide_streams((const bf*) r16_d, s, T, H, 3, st); });
        const double after = us([&] { nano_token_streams(rows.d, s, T, H, pos.d, pos_d, st); });
        const auto host = [&](auto&& f) { double best = 1e12; for (int r = 0; r < 50; ++r) { const auto t0 = std::chrono::steady_clock::now(); for (int t = 0; t < T; ++t) f(&tab[(size_t) ((r * T + t) % kRows) * RB], t); best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()); } return best; };
        const double h0 = host([&](const uint8_t* r, int t) { act16_q8_0_row(r, H, rows16.h + (size_t) t * H); }), h1 = host([&](const uint8_t* r, int t) { std::memcpy(rows.h + (size_t) t * RB, r, RB); });
        std::printf("borders tokens T %3d: card %.1f -> %.1f us, host %.2f -> %.2f us\n", T, before, after, h0, h1);
    }
    CK(cudaFree(rows_d)); CK(cudaFree(r16_d)); CK(cudaFree(pos_d)); CK(cudaFree(s));
    return bad;
}

// ---- the drafter's concat norm
int concat(const std::vector<uint8_t>& tab) {
    int bad = 0;
    constexpr int TM = 256;
    const float eps = kRmsEps;
    Mapped<uint8_t> mapped(tab.size());   // the drafter reads a mapped copy of the table on another card, else the trunk's own
    std::memcpy(mapped.h, tab.data(), tab.size());
    fence();
    uint8_t* on_card = card<uint8_t>(tab.size());
    CK(cudaMemcpy(on_card, tab.data(), tab.size(), cudaMemcpyHostToDevice));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> we((size_t) H), wh((size_t) H), h16((size_t) TM * H), e16((size_t) TM * H);
    const auto bf16 = [&](float f) { uint32_t b; std::memcpy(&b, &f, 4); return (uint16_t) (b >> 16); };
    const auto widen = [](uint16_t w) { const uint32_t b = (uint32_t) w << 16; float f; std::memcpy(&f, &b, 4); return f; };
    for (auto& x : we) x = bf16(1.0f + 0.3f * nd(rng));
    for (auto& x : wh) x = bf16(1.0f + 0.3f * nd(rng));
    uint16_t *dwe = card<uint16_t>(H), *dwh = card<uint16_t>(H), *dh = card<uint16_t>((size_t) TM * H), *de = card<uint16_t>((size_t) TM * H);
    CK(cudaMemcpy(dwe, we.data(), H * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dwh, wh.data(), H * 2, cudaMemcpyHostToDevice));
    int32_t* dt = card<int32_t>(TM);
    float* f32 = card<float>((size_t) TM * H);
    uint16_t *n1 = card<uint16_t>((size_t) TM * H), *n2 = card<uint16_t>((size_t) TM * H), *old16 = card<uint16_t>((size_t) TM * H), *out = card<uint16_t>((size_t) TM * 2 * H + H);
    for (int act = 0; act < 2; ++act) for (int usual = 0; usual < 2; ++usual) {
        g_act_f16 = act != 0;
        for (size_t i = 0; i < h16.size(); ++i) { h16[i] = act ? float_to_half(3 * nd(rng)) : bf16(3 * nd(rng)); e16[i] = act ? float_to_half(nd(rng)) : bf16(nd(rng)); }
        CK(cudaMemcpy(dh, h16.data(), h16.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(de, e16.data(), e16.size() * 2, cudaMemcpyHostToDevice));
        size_t diff = 0, past = 0, n = 0, right[2] = {}, pictures = 0;
        double err[2] = {}, ref = 0;
        int next = 0;
        for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 40, TM}) for (int k = 0; k < (T <= 8 ? 24 : 6); ++k) {
            const bool some = k % 3 == 2;   // rows without a token among them
            std::vector<int32_t> id((size_t) T);
            std::vector<float> x((size_t) T * H);
            for (int t = 0; t < T; ++t) {
                id[(size_t) t] = usual ? kOdd + (int32_t) (rng() % (kRows - kOdd)) : next++ % kOdd;
                if (some && rng() % 2) { id[(size_t) t] = -1; ++pictures; }
                for (int h = 0; h < H; ++h) {
                    const uint16_t e = e16[(size_t) t * H + h];
                    x[(size_t) t * H + h] = id[(size_t) t] >= 0 ? (float) product(tab, id[(size_t) t], h) : act ? half_to_float(e) : widen(e);
                }
            }
            CK(cudaMemcpyAsync(dt, id.data(), (size_t) T * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(f32, x.data(), x.size() * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemsetAsync(out, 0xAB, ((size_t) T * 2 * H + H) * 2, st));
            nano_token_rmsnorm_concat(k & 1 ? on_card : mapped.d, dt, some ? de : nullptr, dwe, dh, dwh, out, T, H, eps, st);
            nc_rmsnorm_f32_to_bf16(f32, (const bf*) dwe, (bf*) n1, T, H, eps, st, nullptr);
            nc_rmsnorm_bf16((const bf*) dh, (const bf*) dwh, (bf*) n2, T, H, eps, st);
            const auto o = down(out, (size_t) T * 2 * H + H), a = down(n1, (size_t) T * H), b = down(n2, (size_t) T * H);
            const auto nan16 = [&](uint16_t v) { return (v & 0x7FFFu) > (act ? 0x7C00u : 0x7F80u); };
            for (int t = 0; t < T; ++t) for (int h = 0; h < H; ++h) {
                const uint16_t p = o[(size_t) t * 2 * H + h], q = a[(size_t) t * H + h];
                diff += p != q && !(nan16(p) && nan16(q));
                diff += o[(size_t) t * 2 * H + H + h] != b[(size_t) t * H + h];
            }
            for (size_t i = (size_t) T * 2 * H; i < o.size(); ++i) past += o[i] != 0xABAB;
            if (!usual || some) continue;
            before::nano_embed_rows16(on_card, RB, dt, T, H, old16, st);
            nano_rmsnorm_concat(old16, dwe, dh, dwh, out, T, H, eps, st);
            const auto was = down(out, (size_t) T * 2 * H);
            for (int t = 0; t < T; ++t) {
                double sq = 0;
                for (int h = 0; h < H; ++h) { const double v = product(tab, id[(size_t) t], h); sq += v * v; }
                const double inv = 1 / std::sqrt(sq / H + (double) eps);
                for (int h = 0; h < H; ++h) {
                    const double want = product(tab, id[(size_t) t], h) * inv * widen(we[(size_t) h]);
                    const uint16_t v[2] = {was[(size_t) t * 2 * H + h], o[(size_t) t * 2 * H + h]};
                    for (int j = 0; j < 2; ++j) {
                        const double g = act ? half_to_float(v[j]) : widen(v[j]);
                        err[j] += (g - want) * (g - want);
                        if (act) right[j] += v[j] == float_to_half((float) want);
                    }
                    ref += want * want; ++n;
                }
            }
        }
        // (now only the stored result is rounded; before, the row as well)
        bad += diff != 0 || past != 0 || pictures == 0 || (usual && !(err[1] < 0.75 * err[0])) || (usual && act && !((double) right[1] > 0.998 * (double) n));
        std::printf("borders concat %s, %s scales: %zu values unlike the norm of the exact rows, %zu past the end, %zu rows without a token", act ? "fp16" : "bf16", usual ? "usual" : "all  ", diff, past, pictures);
        if (usual) std::printf("; error against double %.2e -> %.2e", std::sqrt(err[0] / ref), std::sqrt(err[1] / ref));
        if (usual && act) std::printf(", the nearest fp16 in %.2f %% -> %.2f %%", 100.0 * (double) right[0] / (double) n, 100.0 * (double) right[1] / (double) n);
        std::printf("\n");
    }
    g_act_f16 = true;
    for (int T : {1, 2, 3, 8, TM}) for (int m = 0; m < 2; ++m) {
        const uint8_t* t0 = m ? mapped.d : on_card;
        std::vector<int32_t> id((size_t) T);
        for (auto& x : id) x = kOdd + (int32_t) (rng() % (kRows - kOdd));
        CK(cudaMemcpy(dt, id.data(), (size_t) T * 4, cudaMemcpyHostToDevice));
        const double a = us([&] { before::nano_embed_rows16(t0, RB, dt, T, H, old16, st); nano_rmsnorm_concat(old16, dwe, dh, dwh, out, T, H, eps, st); });
        const double b = us([&] { nano_token_rmsnorm_concat(t0, dt, nullptr, dwe, dh, dwh, out, T, H, eps, st); });
        std::printf("borders concat T %3d, table %s: %.1f -> %.1f us\n", T, m ? "mapped" : "on the card", a, b);
    }
    for (void* p : {(void*) on_card, (void*) dwe, (void*) dwh, (void*) dh, (void*) de, (void*) dt, (void*) f32, (void*) n1, (void*) n2, (void*) old16, (void*) out}) CK(cudaFree(p));
    return bad;
}

// ---- the streams from card to card
std::vector<float> values(size_t n, float s, int kind) {   // 0: normal; 1: few values, zeros of both signs; 2: denormals and huge ones too; 3: infinities and NaN too
    std::normal_distribution<float> nd(0.0f, s);
    const float odd[10] = {1e-40f, -3e-42f, 60000.0f * s, -60000.0f * s, 1e-30f, 3e-6f, -4e-7f, INFINITY, -INFINITY, NAN};
    std::vector<float> v(n);
    for (auto& x : v) {
        if (kind == 1) { const int k = (int) (rng() % 13); x = k == 0 ? -0.0f : k == 1 ? 0.0f : (float) (k - 7) * 0.25f * s; }
        else { x = nd(rng); if (kind >= 2 && rng() % 97 == 0) x = odd[rng() % (kind == 3 ? 10 : 7)]; }
    }
    return v;
}
size_t unlike(const float* a, const float* b, size_t n) {   // a NaN equals a NaN
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += std::memcmp(a + i, b + i, 4) != 0 && !(std::isnan(a[i]) && std::isnan(b[i]));
    return d;
}
size_t unlike16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, bool half) {
    const auto nan = [&](uint16_t v) { return (v & 0x7FFFu) > (half ? 0x7C00u : 0x7F80u); };
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += a[i] != b[i] && !(nan(a[i]) && nan(b[i]));
    return d;
}
template <class T> void put(T* d, const std::vector<T>& v) { CK(cudaMemcpyAsync(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, st)); CK(cudaStreamSynchronize(st)); }
int hand_off() {
    int bad = 0;
    constexpr int TM = 16;
    constexpr size_t S = 3 * (size_t) H;
    const float eps = kRmsEps;
    Mapped<float> rows((size_t) TM * S + H), old_rows((size_t) TM * S + H);
    Mapped<uint32_t> word(16);
    float *s = card<float>((size_t) TM * S + H), *u = card<float>((size_t) TM * H), *e = card<float>((size_t) TM * H);
    float *ra = card<float>(3), *rb = card<float>(3), *wr = card<float>(3), *keep = card<float>(3);
    uint16_t *na = card<uint16_t>(H), *nb = card<uint16_t>(H), *oa = card<uint16_t>((size_t) TM * H + H), *ob = card<uint16_t>((size_t) TM * H + H);
    put(ra, std::vector<float>{0.9f, 0.4f, 0.7f}); put(rb, std::vector<float>{0.2f, 1.1f, 0.5f});
    put(wr, std::vector<float>{0.8f, 1.3f, 0.6f}); put(keep, std::vector<float>{0.97f, 0.99f, 0.95f});
    const auto bf16s = [&](size_t n, float sc, int kind) {
        const auto f = values(n, sc, kind);
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) { uint32_t b; std::memcpy(&b, &f[i], 4); v[i] = (b & 0x7fffffffu) > 0x7f800000u ? 0x7fc0 : (uint16_t) (b >> 16); }
        return v;
    };
    put(na, bf16s(H, 1.0f, 0)); put(nb, bf16s(H, 1.0f, 0));
    CK(cudaStreamSynchronize(st));
    size_t d_out = 0, d_late = 0, d_kept = 0, d_in = 0, d_read = 0, past = 0;
    int runs = 0;
    uint32_t seq = 0;
    for (int mid = 0; mid < 2; ++mid) for (int act = 0; act < 2; ++act) for (int kind = 0; kind < 4; ++kind) for (int T : {1, 2, 3, 4, 5, 6, 7, 8, TM}) for (int k = 0; k < 6; ++k, ++runs) {
        g_f32_mid = mid; g_act_f16 = act != 0;
        const size_t n = (size_t) T * S;
        const auto s0 = values(n, 2.0f, kind);
        if (mid) { put(u, values((size_t) T * H, 1.0f, kind)); put(e, values((size_t) T * H, 0.5f, kind)); }
        else { put((uint16_t*) u, bf16s((size_t) T * H, 1.0f, kind)); put((uint16_t*) e, bf16s((size_t) T * H, 0.5f, kind)); }
        const bf* extra = k & 1 ? (const bf*) e : nullptr;
        // out: before
        put(s, s0);
        nc_wide_write(s, (const bf*) u, extra, wr, keep, kWideMaxForget, T, H, 3, st, true, mid != 0);
        sk::copy_from_mapped(old_rows.d, s, (int64_t) n, st);
        CK(cudaStreamSynchronize(st));
        // now; the host waits for the word alone, as the next stage's launch does
        put(s, s0);
        CK(cudaStreamSynchronize(st));
        for (size_t i = 0; i < n + H; ++i) rows.h[i] = -7.5f;
        fence();
        nano_wide_write_out(s, u, extra, mid != 0, wr, keep, rows.d, T, H, st);
        sk::end_mark(word.d, ++seq, st);
        (void) cudaStreamQuery(st);   // Windows submits the batch, as the engine does behind a window
        const auto t0 = std::chrono::steady_clock::now();
        while (*(volatile uint32_t*) word.h != seq) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) { std::printf("borders hand-off: no end word\n"); std::exit(2); }
            strata_cpu_pause();
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const std::vector<float> at_once(rows.h, rows.h + n + H);
        CK(cudaStreamSynchronize(st));
        d_late += unlike(at_once.data(), old_rows.h, n);
        d_out += unlike(rows.h, old_rows.h, n);
        for (size_t i = n; i < n + H; ++i) past += rows.h[i] != -7.5f;
        const auto kept = down(s, n);
        d_kept += std::memcmp(kept.data(), s0.data(), n * 4) != 0;
        // in: rows new for this run, before and now
        const auto r0 = values(n, 2.0f, kind);
        std::memcpy(rows.h, r0.data(), n * 4);
        std::memcpy(old_rows.h, r0.data(), n * 4);
        fence();
        const auto clear = [&] { CK(cudaMemsetAsync(s, 0xAB, (n + H) * 4, st)); CK(cudaMemsetAsync(oa, 0xAB, (size_t) (T + 1) * H * 2, st)); CK(cudaMemsetAsync(ob, 0xAB, (size_t) (T + 1) * H * 2, st)); };
        clear();
        sk::copy_from_mapped(s, old_rows.d, (int64_t) n, st);
        nc_wide_read2_rmsnorm(s, ra, (const bf*) na, (bf*) oa, rb, (const bf*) nb, (bf*) ob, T, H, eps, st, true);
        const auto a = down(oa, (size_t) (T + 1) * H), b = down(ob, (size_t) (T + 1) * H);
        clear();
        nano_hand_read2(rows.d, s, ra, na, oa, rb, nb, ob, T, H, eps, st);
        const auto a2 = down(oa, (size_t) (T + 1) * H), b2 = down(ob, (size_t) (T + 1) * H);   // (the guard row with them)
        const auto s2 = down(s, n + H);
        d_read += unlike16(a, a2, act != 0) + unlike16(b, b2, act != 0);
        d_in += std::memcmp(s2.data(), r0.data(), n * 4) != 0;
        for (size_t i = n; i < n + H; ++i) { uint32_t w; std::memcpy(&w, &s2[i], 4); past += w != 0xABABABABu; }
    }
    bad += d_out != 0 || d_late != 0 || d_kept != 0 || d_in != 0 || d_read != 0 || past != 0;
    std::printf("borders hand-off: %d runs; out: %zu values differ (%zu when the word came), %zu runs changed the card's streams; in: %zu runs with other streams, %zu values of the reads differ; %zu past the end\n",
                runs, d_out, d_late, d_kept, d_in, d_read, past);
    g_f32_mid = 1; g_act_f16 = true;
    put(s, values((size_t) TM * S, 2.0f, 0)); put(u, values((size_t) TM * H, 1.0f, 0)); put(e, values((size_t) TM * H, 0.5f, 0));
    CK(cudaStreamSynchronize(st));
    for (int T : {1, 2, 3, 8}) {
        const double o0 = us([&] { nc_wide_write(s, (const bf*) u, (const bf*) e, wr, keep, kWideMaxForget, T, H, 3, st, true, true); sk::copy_from_mapped(rows.d, s, (int64_t) T * (int64_t) S, st); });
        const double o1 = us([&] { nano_wide_write_out(s, u, e, true, wr, keep, rows.d, T, H, st); });
        const double i0 = us([&] { sk::copy_from_mapped(s, rows.d, (int64_t) T * (int64_t) S, st); nc_wide_read2_rmsnorm(s, ra, (const bf*) na, (bf*) oa, rb, (const bf*) nb, (bf*) ob, T, H, eps, st, true); });
        const double i1 = us([&] { nano_hand_read2(rows.d, s, ra, na, oa, rb, nb, ob, T, H, eps, st); });
        std::printf("borders hand-off T %d: out %.1f -> %.1f us, in %.1f -> %.1f us\n", T, o0, o1, i0, i1);
    }
    for (void* p : {(void*) s, (void*) u, (void*) e, (void*) ra, (void*) rb, (void*) wr, (void*) keep, (void*) na, (void*) nb, (void*) oa, (void*) ob}) CK(cudaFree(p));
    return bad;
}

// prefill.cpp nano_stage's loop over a sub-chunk's pieces (the calls of embed_head.hpp by the kernels behind them); before: the loop it replaced
void prompt_rows(const std::vector<uint8_t>& tab, const std::vector<int32_t>& tokens, const std::vector<const float*>& embd_rows, uint16_t* emb_h, uint16_t* emb_d, float* streams) {
    const int64_t T = (int64_t) tokens.size();
    constexpr int64_t kPiece = 512;
    const auto picture = [&](int64_t t) -> const float* { return embd_rows[(size_t) t]; };
    for (int64_t t0p = 0, m = 0; t0p < T; t0p += m) {
        const bool pic = picture(t0p) != nullptr;
        m = 1;
        while (m < std::min(kPiece, T - t0p) && (picture(t0p + m) != nullptr) == pic) ++m;
        uint16_t* const rows_h = emb_h + (size_t) t0p * H;
        uint16_t* const rows_d = emb_d + (size_t) t0p * H;
        const size_t rb = pic ? (size_t) H * 2 : RB;
        for (int64_t t = 0; t < m; ++t) {
            if (!pic) {
                std::memcpy(reinterpret_cast<uint8_t*>(rows_h) + (size_t) t * rb, tab.data() + (size_t) tokens[(size_t) (t0p + t)] * rb, rb);
                continue;
            }
            act16_narrow(picture(t0p + t), (size_t) H, rows_h + (size_t) t * H);
        }
        CK(cudaMemcpyAsync(rows_d, rows_h, (size_t) m * rb, cudaMemcpyHostToDevice, st));
        float* const s = streams + (size_t) t0p * 3 * H;
        if (pic) nc_embed_to_wide_streams((const bf*) rows_d, s, (int) m, H, 3, st);
        else nano_token_streams(rows_d, s, (int) m, H, nullptr, nullptr, st);
        if (t0p + m < T && cudaStreamQuery(st) == cudaErrorNotReady) (void) cudaGetLastError();
    }
}
void prompt_rows_before(const std::vector<uint8_t>& tab, const std::vector<int32_t>& tokens, const std::vector<const float*>& embd_rows, uint16_t* emb_h, uint16_t* emb_d, float* streams) {
    const int64_t T = (int64_t) tokens.size();
    constexpr int64_t kPiece = 512;
    for (int64_t t0p = 0; t0p < T; t0p += kPiece) {
        const int64_t m = std::min(kPiece, T - t0p);
        for (int64_t t = 0; t < m; ++t) {
            uint16_t* e = emb_h + (size_t) (t0p + t) * H;
            if (const float* pic = embd_rows[(size_t) (t0p + t)]; pic != nullptr) act16_narrow(pic, (size_t) H, e);
            else act16_q8_0_row(tab.data() + (size_t) tokens[(size_t) (t0p + t)] * RB, H, e);
        }
        CK(cudaMemcpyAsync(emb_d + (size_t) t0p * H, emb_h + (size_t) t0p * H, (size_t) m * H * 2, cudaMemcpyHostToDevice, st));
        nc_embed_to_wide_streams((const bf*) (emb_d + (size_t) t0p * H), streams + (size_t) t0p * 3 * H, (int) m, H, 3, st);
        if (t0p + m < T && cudaStreamQuery(st) == cudaErrorNotReady) (void) cudaGetLastError();
    }
}
int prompt(const std::vector<uint8_t>& tab) {
    int bad = 0;
    constexpr int TM = 3000;
    uint16_t *emb_h, *emb_d = card<uint16_t>((size_t) TM * H);
    CK(cudaHostAlloc((void**) &emb_h, (size_t) TM * H * 2, cudaHostAllocPortable));
    float* s = card<float>((size_t) TM * 3 * H);
    std::vector<float> pics((size_t) 64 * H);   // bf16 values as float32
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (auto& x : pics) { x = nd(rng); uint32_t u; std::memcpy(&u, &x, 4); u &= 0xFFFF0000u; std::memcpy(&x, &u, 4); }
    g_act_f16 = true;
    for (int T : {1, 129, 512, 513, 1400, TM}) for (int kind = 0; kind < 5; ++kind) {   // no picture; one; first and last row; every other row; all
        std::vector<int32_t> tok((size_t) T);
        std::vector<const float*> pic((size_t) T, nullptr);
        for (int t = 0; t < T; ++t) {
            tok[(size_t) t] = kOdd + (int32_t) (rng() % (kRows - kOdd));
            const bool p = kind == 1 ? t >= T / 3 && t < T / 3 + 300 : kind == 2 ? t == 0 || t == T - 1 : kind == 3 ? t % 2 == 1 : kind == 4;
            if (p) pic[(size_t) t] = &pics[(size_t) (rng() % 64) * H];
        }
        CK(cudaMemsetAsync(s, 0xAB, (size_t) T * 3 * H * 4, st));
        prompt_rows_before(tab, tok, pic, emb_h, emb_d, s);
        const auto a = down(s, (size_t) T * 3 * H);
        CK(cudaMemsetAsync(s, 0xAB, (size_t) T * 3 * H * 4, st));
        prompt_rows(tab, tok, pic, emb_h, emb_d, s);
        const auto b = down(s, (size_t) T * 3 * H);
        Off now, was;
        size_t pictures = 0, apart = 0;
        for (int t = 0; t < T; ++t) {
            const size_t i = (size_t) t * 3 * H;
            if (pic[(size_t) t] != nullptr) { pictures += std::memcmp(&a[i], &b[i], (size_t) 3 * H * 4) != 0; continue; }
            for (int h = 0; h < H; ++h) { judge(now, b[i + h], product(tab, tok[(size_t) t], h)); judge(was, a[i + h], product(tab, tok[(size_t) t], h)); }
            apart += std::memcmp(&b[i], &b[i + H], (size_t) H * 4) != 0 || std::memcmp(&b[i], &b[i + 2 * H], (size_t) H * 4) != 0;
        }
        bad += now.off != 0 || pictures != 0 || apart != 0 || (now.n != 0 && was.off == 0);
        std::printf("borders prompt T %4d, pictures %d: %zu token values are not the exact product (before %zu of %zu), %zu picture rows differ, %zu rows unlike between streams\n", T, kind,
                    now.off, was.off, was.n, pictures, apart);
    }
    CK(cudaFreeHost(emb_h)); CK(cudaFree(emb_d)); CK(cudaFree(s));
    return bad;
}
}  // namespace

/// Failed groups of cases (0: all right).  The current device.
int nano_borders_parity() {
    const int mid = g_f32_mid;
    const bool act = g_act_f16;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const auto tab = table();
    int bad = tokens(tab);
    bad += concat(tab);
    bad += hand_off();
    bad += prompt(tab);
    g_f32_mid = mid;
    g_act_f16 = act;
    std::printf("borders: %s\n", bad ? "FAILED" : "all right");
    CK(cudaStreamDestroy(st));
    return bad;
}
