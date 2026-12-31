// tests/nano/nano_moe_parity.cu - nano_bits_parity's part "moe": the steps of a window's MoE block against the launches they replace.
//   router:   the router's product and the experts' input projection in one launch against the two
//   inner:    the shared expert's and the dense layer's inner rows as F32 and as fp16, both against F64
// and its part "decsig": what a window's MoE block and the host tell each other
//   doorbell: the ring's number stored against counted up in host memory, in a captured graph that rings and waits as a window does
//   sum:      the wait for the pool's rows, the weighted sum and its norm in one launch against the three; no, some and all rows from the
//             card, a flag that comes late and one that never comes (each of these waits ends after 1.2 s on Windows)
//   plan:     the wait for a window's plan and its copy with 16 bytes a read against 4 (nano_decsig_before.cu); the same two flags
//   layers:   both in a captured graph of several rings that read the same mapped words, other rows and another plan at each ring, against
//             the old launches one at a time
#include "nano_kernels.cuh"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/nano_experts.hpp"
#include "strata/kernels/verify_kernels.hpp"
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
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)
using namespace strata::nano;
using namespace strata::nano::nk;
namespace sk = strata::kernels;
namespace decsig_before {
void wait_handoff_copy_i32(const uint32_t* flag, uint32_t value, uint32_t* err, int32_t* dst, const int32_t* src, int64_t n, void* stream);
}

namespace {
cudaStream_t st;
std::mt19937 rng(37);
int bad = 0;
std::vector<void*> held, pinned;   // the case's buffers

void* alloc(size_t n) { void* d; CK(cudaMalloc(&d, n)); CK(cudaMemset(d, 0, n)); CK(cudaDeviceSynchronize()); held.push_back(d); return d; }
template <class T> T* up(const std::vector<T>& v) { T* d = static_cast<T*>(alloc(std::max<size_t>(1, v.size()) * sizeof(T))); if (!v.empty()) CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
template <class T> struct Mapped { T *h, *d; };
template <class T> Mapped<T> mapped(size_t n) {   // as the verifier's words: mapped, coherent
    Mapped<T> m; void* d;
    CK(cudaHostAlloc((void**) &m.h, std::max<size_t>(64, n * sizeof(T)), cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&d, m.h, 0));
    m.d = static_cast<T*>(d); std::memset(m.h, 0, std::max<size_t>(64, n * sizeof(T))); pinned.push_back(m.h);
    return m;
}
void release() { CK(cudaStreamSynchronize(st)); for (void* p : held) CK(cudaFree(p)); for (void* p : pinned) CK(cudaFreeHost(p)); held.clear(); pinned.clear(); }
void fence() { std::atomic_thread_fence(std::memory_order_seq_cst); strata_store_fence(); }
double clock_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
constexpr int K = kTopK, IO = kLatent;

// kind 0: normal; 1: few distinct values, zeros of both signs; 2: one value in 97 a denormal, a huge or a tiny one; 3: also infinities and NaN
std::vector<float> gen(size_t n, float s, int kind = 0) {
    std::normal_distribution<float> nd(0.0f, s);
    std::vector<float> v(n);
    const float inf = std::numeric_limits<float>::infinity(), odd[10] = {1e-40f, -3e-42f, 60000.0f * s, -60000.0f * s, 1e-30f, 3e-6f, -4e-7f, inf, -inf, std::nanf("")};
    for (auto& x : v) {
        if (kind == 1) { const int k = (int) (rng() % 13); x = k < 3 ? -0.0f : k == 3 ? 0.0f : (float) (k - 7) * 0.25f * s; }
        else { x = nd(rng); if (kind >= 2 && rng() % 97 == 0) x = odd[rng() % (kind == 3 ? 10 : 7)]; }
    }
    return v;
}
std::vector<uint16_t> to16(const std::vector<float>& f, bool half) {
    std::vector<uint16_t> r(f.size());
    for (size_t i = 0; i < f.size(); ++i) {
        if (half) { const _Float16 h = (_Float16) f[i]; std::memcpy(&r[i], &h, 2); }
        else { uint32_t b; std::memcpy(&b, &f[i], 4); r[i] = (b & 0x7fffffffu) > 0x7f800000u ? 0x7fc0 : (uint16_t) ((b + ((b >> 16) & 1u) + 0x7FFFu) >> 16); }
    }
    return r;
}
enum Kind { RAW, F32, HALF, BF16 };
struct Out { void* p; size_t bytes; Kind kind; };
std::vector<uint8_t> result(const std::vector<Out>& o) {   // a NaN equals a NaN
    std::vector<uint8_t> all;
    CK(cudaStreamSynchronize(st));
    for (const Out& x : o) {
        std::vector<uint8_t> b(x.bytes);
        CK(cudaMemcpy(b.data(), x.p, x.bytes, cudaMemcpyDeviceToHost));
        if (x.kind == F32) for (size_t i = 0; i + 4 <= b.size(); i += 4) { uint32_t u; std::memcpy(&u, &b[i], 4); if ((u & 0x7fffffffu) > 0x7f800000u) { u = 0x7fc00000u; std::memcpy(&b[i], &u, 4); } }
        if (x.kind == HALF || x.kind == BF16) for (size_t i = 0; i + 2 <= b.size(); i += 2) { uint16_t u; std::memcpy(&u, &b[i], 2); if ((u & 0x7fffu) > (x.kind == HALF ? 0x7c00u : 0x7f80u)) { u = 0x7fff; std::memcpy(&b[i], &u, 2); } }
        all.insert(all.end(), b.begin(), b.end());
    }
    return all;
}
using Go = std::function<void()>;
std::vector<uint8_t> run(const std::vector<Out>& o, const Go& f) { for (const Out& x : o) CK(cudaMemsetAsync(x.p, 0xAB, x.bytes, st)); f(); return result(o); }
size_t differ(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    size_t n = 0, live = 0;
    for (size_t i = 0; i < a.size(); ++i) { n += a[i] != b[i]; live += a[i] != 0xAB; }
    return live == 0 ? a.size() : n;   // (nothing written is no agreement)
}
double us(const Go& f) {
    double best = 1e12;
    for (int r = 0; r < 4; ++r) {
        CK(cudaStreamSynchronize(st));
        const double t = clock_s();
        for (int i = 0; i < 8; ++i) f();
        CK(cudaStreamSynchronize(st));
        best = std::min(best, (clock_s() - t) / 8 * 1e6);
    }
    return best;
}

std::vector<uint8_t> q8_rows(int N, int cols, int kind) {   // Q8_0; kind 2, 3: also scales 0, fp16 denormals and large ones, 3: infinities and NaN
    std::vector<uint8_t> w((size_t) N * (cols / 32) * 34);
    for (auto& x : w) x = (uint8_t) rng();
    for (size_t b = 0; b < w.size() / 34; ++b) {
        uint16_t v = (uint16_t) (0x1400u + rng() % 0x0C00u);
        if (kind >= 2 && rng() % 97 == 0) { const uint16_t odd[6] = {0, 0x0003, 0x8200, 0x5C00, 0x7C00, 0x7E00}; v = odd[rng() % (kind == 3 ? 6 : 4)]; }
        std::memcpy(&w[b * 34], &v, 2);
    }
    return w;
}
// ---- the router's product (bf16 matrix, F32 out) and latent_down (Q8_0, fp16 out) of the same rows
void router() {
    using bf = __nv_bfloat16;
    const bool act0 = g_act_f16; g_act_f16 = true;
    size_t diff = 0, cases = 0; std::string times;
    for (int kind = 0; kind < 4; ++kind) for (int T = 1; T <= 6; ++T) for (int rep = 0; rep < 2; ++rep) {
        const bf *a = (const bf*) up(to16(gen((size_t) T * kHidden, 1.0f, kind), true)), *wr = (const bf*) up(to16(gen((size_t) kExperts * kHidden, 0.05f, kind), false));
        const uint8_t* wq = up(q8_rows(IO, kHidden, kind)); constexpr size_t kDeq = 16 * (size_t) kHidden; bf* deq = (bf*) alloc(kDeq * 2);
        float* l = (float*) alloc((size_t) T * kExperts * 4); bf* o = (bf*) alloc((size_t) T * IO * 2);
        const Go old = [&] {
            NcLinearWeight w; w.qtype = NcQuantType::F32_IN_BF16; w.raw = (uint8_t*) wr; w.N = kExperts; w.K = kHidden;
            nc_linear_f32(cublasHandle_t{}, a, w, l, T, deq, st, nullptr, nullptr, kDeq);
            bad += !nano_q8x_linear(a, wq, kHidden, IO, T, o, nullptr, nullptr, st);
        };
        const Go now = [&] { bad += !nano_bf16_q8x_linear(a, wr, kExperts, l, wq, IO, o, kHidden, T, st); };
        const std::vector<Out> os = {{l, (size_t) T * kExperts * 4, F32}, {o, (size_t) T * IO * 2, HALF}};
        diff += differ(run(os, old), run(os, now)); ++cases;
        if (kind == 0 && rep == 0 && T <= 4) { char b[96]; const double t0 = us(old), t1 = us(now); std::snprintf(b, sizeof b, "  T%d %.1f -> %.1f", T, t0, t1); times += b; }
        release();
    }
    bad += nano_bf16_q8x_linear(nullptr, nullptr, kExperts, nullptr, nullptr, IO, nullptr, kHidden, 7, st);   // 7 rows: the matrix cores' product stays
    g_act_f16 = act0;
    bad += diff != 0;
    std::printf("moe router and latent_down: %zu cases, %zu differing bytes; us%s\n", cases, diff, times.c_str());
}

template <class T> std::vector<T> get(const T* d, size_t n) { std::vector<T> h(n); CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
double inner(double s) { s = s > 0 ? kClamp * std::tanh(s / kClamp) : 0; return s * s; }   // the clamped ReLU^2
double half_at(const uint16_t* p, size_t i) { _Float16 h; std::memcpy(&h, p + i, 2); return (double) h; }
// Y = D inner(U x): U [ff][in], D [out][ff], x fp16 [T][in]
std::vector<double> two_layers(const std::vector<double>& U, const std::vector<double>& D, const std::vector<uint16_t>& x, int T, int in, int ff, int out) {
    std::vector<double> Y((size_t) T * out), xr((size_t) in), h((size_t) ff);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < in; ++k) xr[(size_t) k] = half_at(x.data(), (size_t) t * in + k);
        for (int f = 0; f < ff; ++f) { double q = 0; for (int k = 0; k < in; ++k) q += U[(size_t) f * in + k] * xr[(size_t) k]; h[(size_t) f] = inner(q); }
        for (int o = 0; o < out; ++o) { double q = 0; for (int f = 0; f < ff; ++f) q += D[(size_t) o * ff + f] * h[(size_t) f]; Y[(size_t) t * out + o] = q; }
    }
    return Y;
}
double error(const std::vector<float>& y, const std::vector<double>& Y) {
    double e = 0, q = 0;
    for (size_t i = 0; i < Y.size(); ++i) { e += (y[i] - Y[i]) * (y[i] - Y[i]); q += Y[i] * Y[i]; }
    return std::sqrt(e / q);
}
void inner_rows() {
    using bf = __nv_bfloat16;
    const bool act0 = g_act_f16; g_act_f16 = true;
    // with huge inputs (kind 2) nearly every inner value is 0 or the clamp's 256: exact in fp16 too
    const auto limit = [](int kind, double old) { return kind == 2 ? std::max(old * 1.01, 3e-6) : old * 0.05; };
    for (int ff : {kSharedFF, kDenseFF}) for (int kind : {0, 2}) {
        constexpr int TM = 8;
        auto wu = q8_rows(ff, kHidden, 0), wd = q8_rows(kHidden, ff, 0);
        const auto scale = [](std::vector<uint8_t>& w, float s) { for (size_t b = 0; b < w.size() / 34; ++b) { _Float16 d; std::memcpy(&d, &w[b * 34], 2); d = (_Float16) ((float) d * s); std::memcpy(&w[b * 34], &d, 2); } };
        scale(wu, 0.125f);   // sums of a few units: below the clamp
        const auto wide = [](const std::vector<uint8_t>& w, int N, int cols) {
            std::vector<double> v((size_t) N * cols);
            for (size_t i = 0; i < v.size(); ++i) { const uint8_t* b = &w[i / 32 * 34]; _Float16 d; std::memcpy(&d, b, 2); v[i] = (double) d * (int8_t) b[2 + i % 32]; }
            return v;
        };
        const auto x = to16(gen((size_t) TM * kHidden, 1.0f, kind), true);
        const auto Y = two_layers(wide(wu, ff, kHidden), wide(wd, kHidden, ff), x, TM, kHidden, ff, kHidden);
        const uint8_t *du = up(wu), *dd = up(wd); const bf* dx = (const bf*) up(x);
        float *in = (float*) alloc((size_t) TM * ff * 4), *o = (float*) alloc((size_t) TM * kHidden * 4), *o2 = (float*) alloc((size_t) TM * kHidden * 4);
        size_t diff = 0; std::string line;
        for (int T = 1; T <= TM; ++T) {
            const std::vector<double> want(Y.begin(), Y.begin() + (long) T * kHidden);
            const Go old = [&] { bad += !nano_q8x_linear(dx, du, kHidden, ff, T, (bf*) in, nullptr, nullptr, st, kClamp) || !nano_q8x_linear((const bf*) in, dd, ff, kHidden, T, nullptr, o, nullptr, st); };
            const Go now = [&] { bad += !nano_q8x_linear(dx, du, kHidden, ff, T, nullptr, in, nullptr, st, kClamp) || !nano_q8x_linear_from_f32(in, dd, ff, kHidden, T, o, st); };
            old();
            // the old inner rows, widened: the product of F32 rows is the same arithmetic
            const auto h = get((const uint16_t*) in, (size_t) T * ff); std::vector<float> hw(h.size()); for (size_t i = 0; i < h.size(); ++i) hw[i] = (float) half_at(h.data(), i);
            const float* dh = up(hw);
            const std::vector<Out> a = {{o, (size_t) T * kHidden * 4, F32}}, b = {{o2, (size_t) T * kHidden * 4, F32}};
            const auto was = result(a); diff += differ(was, run(b, [&] { bad += !nano_q8x_linear_from_f32(dh, dd, ff, kHidden, T, o2, st); }));
            const double e0 = error(get(o, want.size()), want); now(); const double e1 = error(get(o, want.size()), want);
            bad += !(e1 < limit(kind, e0));
            char c[96]; const double t0 = us(old), t1 = us(now); std::snprintf(c, sizeof c, "  T%d %.2e -> %.2e, %.1f -> %.1f us", T, e0, e1, t0, t1); line += c;
        }
        bad += diff != 0;
        std::printf("moe inner rows, %s, inputs %d: %zu differing bytes on the same rows; error%s\n", ff == kSharedFF ? "shared" : "dense", kind, diff, line.c_str());
        release();
    }
    g_act_f16 = act0;
}

// Launches `f`, which is to wait for a flag that is down, and says whether it was waiting `delay` seconds after it could start.  In front of
// it stand a gate, open once `f` and all the rest are submitted, and a word that says the gate's launch is through; behind it a word that
// must not have come yet.  w: 64 mapped words (gate, start, end, the gate's error, 16 apart).  to_end: `f` has nothing to wait for; true when it ended
bool under_way(const Mapped<uint32_t>& w, const Go& f, double delay, bool to_end = false) {
    volatile uint32_t* h = w.h;
    h[0] = h[16] = h[32] = 0; fence();
    sk::wait_handoff(w.d, 1, w.d + 48, 0ull, st); sk::end_mark(w.d + 16, 1, st);
    f();
    sk::end_mark(w.d + 32, 1, st); (void) cudaStreamQuery(st);
    h[0] = 1;
    const auto comes = [&](int i) { const double t = clock_s(); while (h[i] != 1) { strata_cpu_pause(); if (clock_s() - t > 1.0) return false; } return true; };
    if (!comes(16)) return false;
    if (to_end) return comes(32);
    const double t = clock_s(); while (clock_s() - t < delay) strata_cpu_pause();
    return h[32] == 0;
}
struct Late {   // cases whose flag came late
    size_t n = 0, waited = 0, passed = 0, wrong = 0;
    int failed() const { return waited == 0 || passed != 0 || wrong != 0; }
    std::string text() const {
        return "flag raised late: " + std::to_string(n) + " cases, " + std::to_string(waited) + " seen waiting, " + std::to_string(passed) + " went on without it, " + std::to_string(wrong) + " wrong";
    }
};

// ---- a window's rings: each layer's latent and ids go to the same mapped words, the host copies them at the ring and lets the next layer go
void doorbell() {
    constexpr int kRings = 19, kWindows = 1500;
    for (int T : {1, 2, 3, 8}) {
        const size_t nl = (size_t) T * IO, ni = (size_t) T * K;
        std::vector<std::vector<uint16_t>> lat(kRings); std::vector<std::vector<int32_t>> ids(kRings);
        std::vector<const float*> dl(kRings); std::vector<const int32_t*> di(kRings);
        for (int r = 0; r < kRings; ++r) {   // every 16-bit pattern: the payload must not pass through arithmetic
            lat[r].resize(nl); ids[r].resize(ni);
            for (auto& x : lat[r]) x = (uint16_t) rng();
            for (auto& x : ids[r]) x = (int32_t) (rng() % (unsigned) kExperts);
            dl[r] = (const float*) up(lat[r]); di[r] = up(ids[r]);
        }
        const float* wt = up(std::vector<float>(ni, 0.5f));
        auto lm = mapped<uint16_t>(nl); auto im = mapped<int32_t>(ni); auto wm = mapped<float>(ni); auto seq = mapped<uint32_t>(16), flag = mapped<uint32_t>(16), err = mapped<uint32_t>(16);
        double t[2];
        for (int now = 0; now < 2; ++now) {
            cudaGraph_t g; cudaGraphExec_t ex;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            for (int r = 0; r < kRings; ++r) {
                if (now) sk::doorbell_publish_value(dl[r], di[r], nullptr, T * IO / 2, T * K, (float*) lm.d, im.d, nullptr, seq.d, (uint32_t) r + 1, st);
                else sk::doorbell_publish(dl[r], di[r], wt, T * IO / 2, T * K, (float*) lm.d, im.d, wm.d, seq.d, st);
                sk::wait_handoff(flag.d, (uint32_t) r + 1, err.d, 0ull, st);
            }
            CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0)); CK(cudaGraphDestroy(g));
            int never = 0, stale = 0, count = 0;
            const double t0 = clock_s();
            for (int w = 0; w < kWindows && never == 0; ++w) {
                for (int i = 0; i < 16; ++i) ((volatile uint32_t*) seq.h)[i] = 0;
                *(volatile uint32_t*) flag.h = 0;
                fence();
                CK(cudaGraphLaunch(ex, st)); (void) cudaStreamQuery(st);
                for (int r = 0; r < kRings; ++r) {
                    const double s = clock_s();
                    while (*(volatile uint32_t*) seq.h < (uint32_t) r + 1) { strata_cpu_pause(); if (clock_s() - s > 1.0) { ++never; break; } }
                    if (never) { *(volatile uint32_t*) flag.h = UINT32_MAX; break; }
                    stale += *(volatile uint32_t*) seq.h != (uint32_t) r + 1 || std::memcmp(lm.h, lat[r].data(), nl * 2) != 0 || std::memcmp(im.h, ids[r].data(), ni * 4) != 0;
                    fence();
                    *(volatile uint32_t*) flag.h = (uint32_t) r + 1;
                }
                CK(cudaStreamSynchronize(st));
                count += never == 0 && *(volatile uint32_t*) seq.h != (uint32_t) kRings;
            }
            t[now] = (clock_s() - t0) / kWindows / kRings * 1e6;
            CK(cudaGraphExecDestroy(ex));
            const bool wrong = never || stale || count || err.h[0] != 0;
            if (now) bad += wrong;   // (the old one: for comparison)
            std::printf("decsig doorbell T %d, %s: %d windows of %d rings, %d never came, %d with another number or payload, %d windows ended on another number\n", T,
                        now ? "stored" : "counted on the card", kWindows, kRings, never, stale, count);
        }
        std::printf("decsig doorbell T %d: a ring and its answer %.1f -> %.1f us\n", T, t[0], t[1]);
        release();
    }
}

// ---- the experts' rows -> their weighted sum -> its norm
void sum_norm() {
    using bf = __nv_bfloat16;
    const bool act0 = g_act_f16;
    size_t diff = 0, cases = 0, held_n = 0, held_bad = 0; Late late;
    std::string times;
    for (int act = 0; act < 2; ++act) for (int kind = 0; kind < 4; ++kind) for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 16}) for (int hits = 0; hits < 5; ++hits) {
        // hits 0: none, 1: about half, 2: all, 3: the first token's only, 4: as 1, the list in another order and with rows of other tokens
        g_act_f16 = act != 0;
        const int ne = T * K;
        const auto cpu = gen((size_t) ne * IO, 1.0f, kind);
        auto y = mapped<float>((size_t) ne * IO); std::memcpy(y.h, cpu.data(), cpu.size() * 4);
        std::vector<int32_t> list;
        for (int i = 0; i < ne; ++i) if (hits == 2 || (hits == 3 && i < K) || (hits % 3 == 1 && rng() % 2)) list.push_back(i);
        if (hits == 4) std::shuffle(list.begin(), list.end(), rng);
        const int32_t n = (int32_t) list.size(); list.resize((size_t) ne, 0);
        const int32_t *dst = up(list), *cnt = up(std::vector<int32_t>{n});
        const float *hr = up(gen((size_t) ne * IO, 1.0f, kind)), *w = up(gen((size_t) ne, 0.4f, kind == 3 ? 2 : kind));
        const uint16_t* nw = up(to16(gen(IO, 1.0f), false));
        float *parts = (float*) alloc((size_t) ne * IO * 4), *sum = (float*) alloc((size_t) T * IO * 4);
        uint16_t* o = (uint16_t*) alloc((size_t) T * IO * 2);
        auto flag = mapped<uint32_t>(16), err = mapped<uint32_t>(16);
        const auto way = mapped<uint32_t>(64);
        flag.h[0] = 7; fence();
        const Go old = [&] {
            sk::wait_handoff_rows(flag.d, 7, err.d, parts, y.d, hr, ne, IO, dst, cnt, st);
            sk::nano_expert_combine(parts, w, sum, T, K, IO, st);
            nc_rmsnorm_f32_to_bf16(sum, (const bf*) nw, (bf*) o, T, IO, kRmsEps, st, nullptr);
        };
        const auto joined = [&](float* s) { return [&, s] { bad += !sk::nano_expert_combine_norm({hr, y.d, dst, cnt, flag.d, 7, err.d}, w, nw, o, s, T, K, IO, kRmsEps, st); }; };
        const Out on{o, (size_t) T * IO * 2, act ? HALF : BF16}, os{sum, (size_t) T * IO * 4, F32};
        const auto a = run({on, os}, old), an = std::vector<uint8_t>(a.begin(), a.begin() + (long) on.bytes);
        diff += differ(a, run({on, os}, joined(sum))) + differ(an, run({on}, joined(nullptr))); cases += 2;
        // the pool's rows and the flag only once the kernel waits: what it reads must be what was written before the flag
        if (kind == 0) for (int i = 0; i < (T <= 3 ? 40 : 8); ++i) {
            std::fill(y.h, y.h + (size_t) ne * IO, 1e9f + (float) i); *(volatile uint32_t*) flag.h = 6; fence();
            CK(cudaMemsetAsync(o, 0xAB, on.bytes, st));
            const bool all = n == ne, ok = under_way(way, joined(nullptr), 1e-4 * (1 + i % 4), all);
            if (all) { ++held_n; held_bad += !ok; }   // every row the card's: ends without the flag
            else { ++late.n; late.waited += ok; late.passed += !ok && *(volatile uint32_t*) (way.h + 32) == 1; }
            std::memcpy(y.h, cpu.data(), cpu.size() * 4); fence(); *(volatile uint32_t*) flag.h = 7;
            late.wrong += differ(an, result({on})) != 0;
        }
        if (err.h[0] != 0) { std::printf("decsig sum: a wait gave up although its flag was there\n"); ++bad; }
        if (kind == 0 && act && T <= 3 && hits < 3) { char b[96]; const double t0 = us(old), t1 = us(joined(nullptr)); std::snprintf(b, sizeof b, "  T%d %s %.1f -> %.1f", T, hits == 0 ? "no hits" : hits == 1 ? "some" : "all", t0, t1); times += b; }
        // the flag never comes: both take the rows as they are and say so
        if (kind == 0 && act && T == 2) {
            *(volatile uint32_t*) flag.h = 6; fence();
            const auto b0 = run({on, os}, old); const uint32_t e0 = err.h[0]; err.h[0] = 0; fence();
            const auto b1 = run({on, os}, joined(sum)); const uint32_t e1 = err.h[0];
            const size_t d = differ(b0, b1); const uint32_t want = hits == 2 ? 0u : 1u;
            std::printf("decsig sum, no flag, hits %d: gave up %u and %u (want %u), %zu differing bytes\n", hits, e0, e1, want, d);
            bad += d != 0 || e0 != want || e1 != want;
        }
        release();
    }
    for (int act = 0; act < 2; ++act) for (int kind = 0; kind < 4; ++kind) for (int T : {1, 2, 3, 8, 300}) {   // the drafter's: every row on the card
        g_act_f16 = act != 0;
        const float *hr = up(gen((size_t) T * K * IO, 1.0f, kind)), *w = up(gen((size_t) T * K, 0.4f, kind == 3 ? 2 : kind));
        const uint16_t* nw = up(to16(gen(IO, 1.0f), false));
        float* sum = (float*) alloc((size_t) T * IO * 4); uint16_t* o = (uint16_t*) alloc((size_t) T * IO * 2);
        const Go old = [&] { sk::nano_expert_combine(hr, w, sum, T, K, IO, st); nc_rmsnorm_f32_to_bf16(sum, (const bf*) nw, (bf*) o, T, IO, kRmsEps, st, nullptr); };
        const Go now = [&] { bad += !sk::nano_expert_combine_norm({hr}, w, nw, o, nullptr, T, K, IO, kRmsEps, st); };
        const Out on{o, (size_t) T * IO * 2, act ? HALF : BF16};
        diff += differ(run({on}, old), run({on}, now)); ++cases;
        if (kind == 0 && act && T <= 3) { char b[96]; const double t0 = us(old), t1 = us(now); std::snprintf(b, sizeof b, "  drafter T%d %.1f -> %.1f", T, t0, t1); times += b; }
        release();
    }
    {   // refused, nothing launched: another k, another width, rows off 16 bytes
        const float* x = (const float*) alloc(4096); uint16_t* o = (uint16_t*) alloc(2 * IO);
        bad += sk::nano_expert_combine_norm({x}, x, o, o, nullptr, 1, K - 1, IO, kRmsEps, st) || sk::nano_expert_combine_norm({x}, x, o, o, nullptr, 1, K, IO - 256, kRmsEps, st) ||
               sk::nano_expert_combine_norm({x + 1}, x, o, o, nullptr, 1, K, IO, kRmsEps, st);
        release();
    }
    g_act_f16 = act0;
    bad += diff != 0 || late.failed() || held_bad != 0;
    std::printf("decsig sum and norm: %zu cases, %zu differing bytes; %s; every row on the card: %zu cases, %zu did not end without the flag; us%s\n", cases, diff, late.text().c_str(), held_n,
                held_bad, times.c_str());
}

// ---- a window's plan: the wait for flag A and the copy to the card
int plan_words(int T) { const int cap = T * K, p = (4 + (cap + 1) + 2 * cap + 1) & ~1; return (p + 4 * cap + cap + 1 + 3) & ~3; }   // verify.cpp NanoWinSizes
void plan() {
    size_t diff = 0, cases = 0; Late late;
    std::string times;
    std::vector<int> sizes = {1, 3, 4, 5, 127, 128, 511, 512, 513, 514, 515, 516, 2049};
    for (int T : {1, 2, 3, 4, 6, 8, 16}) sizes.push_back(plan_words(T));
    for (int n : sizes) for (int off : {0, 1}) {   // off: neither side on 16 bytes
        std::vector<int32_t> v((size_t) n + 8), odd((size_t) n + 8, -1);
        for (auto& x : v) x = (int32_t) rng();
        auto src = mapped<int32_t>(v.size()); std::memcpy(src.h, v.data(), v.size() * 4);
        int32_t* dst = (int32_t*) alloc(v.size() * 4);
        auto flag = mapped<uint32_t>(16), err = mapped<uint32_t>(16);
        const auto way = mapped<uint32_t>(64);
        flag.h[0] = 7; fence();
        const Go old = [&] { decsig_before::wait_handoff_copy_i32(flag.d, 7, err.d, dst + off, src.d + off, n, st); };
        const Go now = [&] { sk::wait_handoff_copy_i32(flag.d, 7, err.d, dst + off, src.d + off, n, st); };
        const std::vector<Out> all = {{dst, v.size() * 4, RAW}};   // the words behind the copy too
        const auto a = run(all, old);
        diff += differ(a, run(all, now)); ++cases;
        diff += std::memcmp(a.data() + 4 * off, v.data() + off, (size_t) n * 4) != 0;
        for (int i = 0; i < 40; ++i) {   // the words and the flag only once the kernel waits
            std::memcpy(src.h, odd.data(), odd.size() * 4); *(volatile uint32_t*) flag.h = 6; fence();
            CK(cudaMemsetAsync(dst, 0xAB, v.size() * 4, st));
            const bool ok = under_way(way, now, 1e-4 * (1 + i % 4));
            ++late.n; late.waited += ok; late.passed += !ok && *(volatile uint32_t*) (way.h + 32) == 1;
            std::memcpy(src.h, v.data(), v.size() * 4); fence(); *(volatile uint32_t*) flag.h = 7;
            late.wrong += differ(a, result(all)) != 0;
        }
        if (err.h[0] != 0) { std::printf("decsig plan: a wait gave up although its flag was there\n"); ++bad; }
        for (int T : {1, 2, 3, 4, 8, 16}) if (off == 0 && n == plan_words(T)) { char b[96]; const double t0 = us(old), t1 = us(now); std::snprintf(b, sizeof b, "  %d rows' plan (%d words) %.1f -> %.1f", T, n, t0, t1); times += b; }
        if (n == plan_words(4) && off == 0) {   // the flag never comes
            *(volatile uint32_t*) flag.h = 6; fence();
            const auto b0 = run(all, old); const uint32_t e0 = err.h[0]; err.h[0] = 0; fence();
            const auto b1 = run(all, now); const uint32_t e1 = err.h[0];
            const size_t d = differ(b0, b1);
            std::printf("decsig plan, no flag: gave up %u and %u (want 1), %zu differing bytes\n", e0, e1, d);
            bad += d != 0 || e0 != 1 || e1 != 1;
        }
        release();
    }
    bad += diff != 0 || late.failed();
    std::printf("decsig plan: %zu cases, %zu differing bytes; %s; us%s\n", cases, diff, late.text().c_str(), times.c_str());
}

// ---- a window's MoE layers in one graph, as nano_record strings them: ring, plan, rows.  Every ring reads its plan and the pool's rows where the
// ring before it read others: what a cache kept from there would show as that ring's result
void layers() {
    using bf = __nv_bfloat16;
    constexpr int kRings = 19, kWindows = 3 * kRings;
    const bool act0 = g_act_f16; g_act_f16 = true;
    for (int T : {1, 2, 3, 4, 8}) {
        const size_t ne = (size_t) T * K, nr = ne * IO, no = (size_t) T * IO, nw = (size_t) plan_words(T), list = 4 + (ne + 1);
        std::vector<std::vector<float>> cpu(kRings); std::vector<std::vector<int32_t>> pl(kRings);   // variant (ring + window) % kRings at a ring
        std::vector<const int32_t*> pd(kRings); std::vector<const float*> w(kRings);
        for (int v = 0; v < kRings; ++v) {
            cpu[v] = gen(nr, 1.0f); pl[v].resize(nw);
            for (auto& x : pl[v]) x = (int32_t) rng();
            int32_t n = 0;   // the card's rows: none, about half, all, the first token's, about half
            for (size_t i = 0; i < ne; ++i) if (v % 5 == 2 || (v % 5 == 3 && i < (size_t) K) || (v % 5 % 3 == 1 && rng() % 2)) pl[v][list + n++] = (int32_t) i;
            pl[v][1] = n;
            pd[v] = up(pl[v]); w[v] = up(gen(ne, 0.4f));
        }
        const float *hr = up(gen(nr, 1.0f)), *lat = up(gen(no / 2, 1.0f)); const int32_t* ids = up(std::vector<int32_t>(ne, 1)); const uint16_t* norm = up(to16(gen(IO, 1.0f), false));
        float *parts = (float*) alloc(nr * 4), *sum = (float*) alloc(no * 4); uint16_t* o = (uint16_t*) alloc(kRings * no * 2);
        int32_t *plan_d = (int32_t*) alloc(nw * 4), *seen = (int32_t*) alloc(kRings * nw * 4);
        auto lm = mapped<float>(no / 2), y = mapped<float>(nr); auto im = mapped<int32_t>(ne), pm = mapped<int32_t>(nw);
        auto seq = mapped<uint32_t>(16), flagA = mapped<uint32_t>(16), flag = mapped<uint32_t>(16), err = mapped<uint32_t>(16);
        volatile uint32_t *hs = seq.h, *hA = flagA.h, *hf = flag.h;
        std::vector<std::vector<uint16_t>> want(kRings);   // the first windows by the old launches, each ring finished before the next one's rows are written
        *hf = 1; fence();
        for (int win = 0; win < kRings; ++win) {
            for (int r = 0; r < kRings; ++r) {
                const int v = (r + win) % kRings;
                std::memcpy(y.h, cpu[v].data(), nr * 4); fence();
                sk::wait_handoff_rows(flag.d, 1, err.d, parts, y.d, hr, (int64_t) ne, IO, pd[v] + list, pd[v] + 1, st);
                sk::nano_expert_combine(parts, w[r], sum, T, K, IO, st);
                nc_rmsnorm_f32_to_bf16(sum, (const bf*) norm, (bf*) o + r * no, T, IO, kRmsEps, st, nullptr);
                CK(cudaStreamSynchronize(st));
            }
            want[win] = get(o, kRings * no);
        }
        cudaGraph_t g; cudaGraphExec_t ex;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int r = 0; r < kRings; ++r) {
            const uint32_t k = (uint32_t) r + 1;
            sk::doorbell_publish_value(lat, ids, nullptr, T * IO / 2, T * K, lm.d, im.d, nullptr, seq.d, k, st);
            sk::wait_handoff_copy_i32(flagA.d, k, err.d, plan_d, pm.d, (int64_t) nw, st);
            bad += !sk::nano_expert_combine_norm({hr, y.d, plan_d + list, plan_d + 1, flag.d, k, err.d + 1}, w[r], norm, o + r * no, nullptr, T, K, IO, kRmsEps, st);
            sk::copy_i32_from_mapped(seen + r * nw, plan_d, (int64_t) nw, st);
        }
        CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0)); CK(cudaGraphDestroy(g));
        const auto pause = [](double s) { const double t = clock_s(); while (clock_s() - t < s) strata_cpu_pause(); };
        int never = 0, rows = 0, plans = 0;
        for (int win = 0; win < kWindows && never == 0; ++win) {
            *hs = *hA = *hf = 0; fence();
            CK(cudaMemsetAsync(o, 0xAB, kRings * no * 2, st)); CK(cudaMemsetAsync(seen, 0xAB, kRings * nw * 4, st));
            CK(cudaGraphLaunch(ex, st)); (void) cudaStreamQuery(st);
            for (int r = 0; r < kRings; ++r) {
                const int v = (r + win) % kRings; const uint32_t k = (uint32_t) r + 1;
                const double t = clock_s();
                while (*hs < k) { strata_cpu_pause(); if (clock_s() - t > 1.0) { ++never; break; } }
                if (never) { *hA = *hf = UINT32_MAX; break; }
                if (win % 2) pause(2e-5);   // every other window the card waits while the ring before's words still lie there
                std::memcpy(pm.h, pl[v].data(), nw * 4); fence(); *hA = k;
                if (win % 2) pause(4e-5);
                std::memcpy(y.h, cpu[v].data(), nr * 4); fence(); *hf = k;
            }
            CK(cudaStreamSynchronize(st));
            if (never) break;
            const auto a = get(o, kRings * no); const auto p = get(seen, kRings * nw);
            for (int r = 0; r < kRings; ++r) {
                rows += std::memcmp(&a[r * no], &want[win % kRings][r * no], no * 2) != 0;
                plans += std::memcmp(&p[r * nw], pl[(r + win) % kRings].data(), nw * 4) != 0;
            }
        }
        CK(cudaGraphExecDestroy(ex));
        bad += never || rows || plans || err.h[0] != 0 || err.h[1] != 0;
        std::printf("decsig layers T %d: %d windows of %d rings in one graph, %d never came, %d rings with other rows than the old launches, %d with another plan, gave up %u %u\n", T, kWindows,
                    kRings, never, rows, plans, err.h[0], err.h[1]);
        release();
    }
    g_act_f16 = act0;
}
}  // namespace

/// 0: every check passed.  The current device.
int nano_moe_parity() {
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    router();
    inner_rows();
    CK(cudaStreamDestroy(st));
    return bad;
}
int nano_decsig_parity() {
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    doorbell();
    sum_norm();
    plan();
    layers();
    CK(cudaStreamDestroy(st));
    return bad;
}
