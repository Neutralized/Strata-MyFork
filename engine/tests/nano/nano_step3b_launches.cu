// tests/nano/nano_step3b_launches.cu - nano_bits_parity's part "step3launches": the launches src/nano/nano_joined.cu joined, against the
// sequence each stands for: the same inputs, every output and state compared bit for bit (a NaN equals a NaN), both timed.
// Inputs as in nano_step3_parity.cu: random; few distinct values (ties) with zeros of both signs; denormals, huge values, infinities, NaN.
#include "nano_kernels.cuh"
#include "nano_joined.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/nano/act16.hpp"
#include "strata/nano/f32_mid.hpp"
#include "strata/nano/state.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)
using namespace strata::nano;
using namespace strata::nano::nk;
namespace sk = strata::kernels;
using bf = __nv_bfloat16;

namespace {
cudaStream_t st;
std::mt19937 rng(23);
int bad = 0;
std::vector<void*> held;   // the case's buffers

void* alloc(size_t n) { void* d; CK(cudaMalloc(&d, n)); CK(cudaMemset(d, 0, n)); held.push_back(d); return d; }
template <class T> T* up(const std::vector<T>& v) { T* d = static_cast<T*>(alloc(std::max<size_t>(1, v.size()) * sizeof(T))); if (!v.empty()) CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
void release() { CK(cudaStreamSynchronize(st)); for (void* p : held) CK(cudaFree(p)); held.clear(); }

// kind 0: normal; 1: 13 distinct values, -0 and +0 among them; 2: one value in 97 a denormal (of F32 or fp16), a huge or a tiny one; 3: also
// infinities and NaN
std::vector<float> gen(size_t n, float s, int kind = 0) {
    std::normal_distribution<float> nd(0.0f, s);
    std::vector<float> v(n);
    const float inf = std::numeric_limits<float>::infinity(), odd[10] = {1e-40f, -3e-42f, 60000.0f * s, -60000.0f * s, 1e-30f, 3e-6f, -4e-7f, inf, -inf, std::nanf("")};
    for (auto& x : v) {
        if (kind == 1) { const int k = (int) (rng() % 13); x = k == 0 ? -0.0f : k == 1 ? 0.0f : (float) (k - 7) * 0.25f * s; }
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
bf* up16(const std::vector<float>& f, bool half) { return reinterpret_cast<bf*>(up(to16(f, half))); }

// ---- one comparison: what a launch writes, put back to the same content before each run
enum Kind { RAW, F32, HALF, BF16 };
struct Out { void* p; size_t bytes; Kind kind; std::vector<uint8_t> start; };   // start empty: 0xAB
Out out(void* p, size_t bytes, Kind k = RAW) { return {p, bytes, k, {}}; }
template <class T> Out state(T* p, const std::vector<T>& v, Kind k) { Out o{p, v.size() * sizeof(T), k, {}}; o.start.resize(o.bytes); std::memcpy(o.start.data(), v.data(), o.bytes); return o; }
void canon(std::vector<uint8_t>& b, Kind k) {
    if (k == F32) for (size_t i = 0; i + 4 <= b.size(); i += 4) { uint32_t u; std::memcpy(&u, &b[i], 4); if ((u & 0x7fffffffu) > 0x7f800000u) { u = 0x7fc00000u; std::memcpy(&b[i], &u, 4); } }
    if (k == HALF || k == BF16) for (size_t i = 0; i + 2 <= b.size(); i += 2) { uint16_t u; std::memcpy(&u, &b[i], 2); if ((u & 0x7fffu) > (k == HALF ? 0x7c00u : 0x7f80u)) { u = 0x7fff; std::memcpy(&b[i], &u, 2); } }
}
using Go = std::function<void()>;
struct Sum { size_t diff = 0, bytes = 0; int cases = 0; std::string times; };
std::map<std::string, Sum> sums;
std::vector<std::string> order;

void prepare(const std::vector<Out>& o) {
    for (const Out& x : o) {
        if (x.start.empty()) CK(cudaMemsetAsync(x.p, 0xAB, x.bytes, st));
        else CK(cudaMemcpyAsync(x.p, x.start.data(), x.bytes, cudaMemcpyHostToDevice, st));
    }
    CK(cudaStreamSynchronize(st));
}
std::vector<uint8_t> result(const std::vector<Out>& o) {
    std::vector<uint8_t> all;
    CK(cudaStreamSynchronize(st));
    for (const Out& x : o) {
        std::vector<uint8_t> h(x.bytes);
        CK(cudaMemcpy(h.data(), x.p, x.bytes, cudaMemcpyDeviceToHost));
        canon(h, x.kind);
        all.insert(all.end(), h.begin(), h.end());
    }
    return all;
}
double us(const Go& f) {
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
void add(const std::string& name, size_t diff, size_t bytes) {
    if (sums.find(name) == sums.end()) order.push_back(name);
    Sum& s = sums[name];
    s.diff += diff; s.bytes += bytes; ++s.cases;
    bad += diff != 0;
}
void timed(const std::string& name, const char* at, const Go& a, const Go& b) {
    char t[96];
    const double ta = us(a), tb = us(b);
    std::snprintf(t, sizeof t, "  %s %.1f -> %.1f", at, ta, tb);
    sums[name].times += t;
}
double again_until = 0; size_t again = 0;   // a part's end of repeats (s of `clock_s`), how many it made
double clock_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
/// both on the same start, the new one a few times more while the part has time for it (a race need not show the first time); `at` (not
/// null): timed under that label
void check(const std::string& name, const std::vector<Out>& o, const Go& a, const Go& b, const char* at = nullptr) {
    prepare(o); a(); const auto ra = result(o);
    size_t n = 0;
    for (int k = 0; k < 5; ++k) {
        const double t = clock_s();
        if (k > 0 && t > again_until) break;
        prepare(o); b(); const auto rb = result(o);
        const size_t was = n;
        if (std::memcmp(ra.data(), rb.data(), ra.size()) != 0) for (size_t i = 0; i < ra.size(); ++i) n += ra[i] != rb[i];
        if (k > 0) { ++again; if (n != was && was == 0) std::printf("step3launches %s: differs in run %d, not in the first\n", name.c_str(), k + 1); }
        if (clock_s() - t > 0.008) break;   // a long case: once
    }
    size_t live = 0;
    for (size_t i = 0; i < ra.size(); ++i) live += ra[i] != 0xAB;
    if (live == 0) { std::printf("step3launches %s: nothing was written\n", name.c_str()); ++n; }
    if (n) std::printf("step3launches %s, case %d: %zu bytes differ (of %zu a run)\n", name.c_str(), sums[name].cases + 1, n, ra.size());
    add(name, n, ra.size());
    if (at) timed(name, at, a, b);
}
void report() {
    for (const auto& n : order) { const Sum& s = sums[n]; std::printf("step3launches %-34s %3d cases, %zu differing bytes of %zu; us%s\n", n.c_str(), s.cases, s.diff, s.bytes, s.times.c_str()); }
    std::fflush(stdout);
    order.clear(); sums.clear();
}
std::string label(const char* k, int v) { return std::string(k) + std::to_string(v); }
const uint16_t* U(const bf* p) { return reinterpret_cast<const uint16_t*>(p); }
uint16_t* U(bf* p) { return reinterpret_cast<uint16_t*>(p); }
constexpr int H = kHidden;
constexpr float kEps = 1e-5f;
bool shown(int T) { return T == 1 || T == 3 || T == 8; }   // the lengths that are timed

// a block's last write of the streams and the next block's first read(s)
void streams() {
    for (int mid = 0; mid < 2; ++mid) for (int act = 0; act < 2; ++act) for (int kind = 0; kind < 4; ++kind) for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 40}) {
        g_f32_mid = mid; g_act_f16 = act != 0;
        const Kind o16 = act ? HALF : BF16;
        const std::string at = label("T", T); const char* tm = mid && act && kind == 0 && shown(T) ? at.c_str() : nullptr;
        const auto s0 = gen((size_t) T * 3 * H, 2.0f, kind);
        float *s = up(s0), *ra = up(std::vector<float>{0.9f, 0.4f, 0.7f}), *rb = up(std::vector<float>{0.2f, 1.1f, 0.5f}), *wr = up(std::vector<float>{0.8f, 1.3f, 0.6f}),
              *keep = up(std::vector<float>{0.97f, 0.99f, 0.95f});
        const bf *na = up16(gen(H, 1.0f), false), *nb = up16(gen(H, 1.0f), false);
        const size_t n = (size_t) T * H * 2;
        bf *oa = (bf*) alloc(n), *ob = (bf*) alloc(n);
        const auto fu = gen((size_t) T * H, 1.0f, kind), fe = gen((size_t) T * H, 0.5f, kind);
        const bf *u = mid ? (const bf*) up(fu) : up16(fu, false), *e2 = mid ? (const bf*) up(fe) : up16(fe, false);
        for (const bf* e : {(const bf*) nullptr, e2}) {
            const std::string what = e ? "two updates, " : "one update, ";
            check(what + "two reads", {state(s, s0, F32), out(oa, n, o16), out(ob, n, o16)},
                  [&] { nc_wide_write(s, u, e, wr, keep, kWideMaxForget, T, H, 3, st, true, mid != 0); nc_wide_read2_rmsnorm(s, ra, na, oa, rb, nb, ob, T, H, kEps, st, true); },
                  [&] { nano_wide_write_read2(s, u, e, mid != 0, wr, keep, ra, U(na), U(oa), rb, U(nb), U(ob), T, H, kEps, st); }, tm);
            check(what + "one read", {state(s, s0, F32), out(oa, n, o16)},   // the next block has no experts
                  [&] { nc_wide_write(s, u, e, wr, keep, kWideMaxForget, T, H, 3, st, true, mid != 0); nc_wide_read_rmsnorm(s, ra, na, oa, T, H, 3, kEps, st, true, nullptr); },
                  [&] { nc_wide_write_read(s, u, e, wr, keep, kWideMaxForget, ra, na, oa, T, H, kEps, st, true, mid != 0); }, tm);
        }
        release();
    }
    report();
}

// a window's replay rows with its convolution, a commit's convolution from them
void replay() {
    const int d[3] = {kGdpQ, kGdpK, kGdpV}, dd = kGdpVHeads, db = kGdpBeta;
    for (int g32 = 0; g32 < 2; ++g32) for (int act = 0; act < 2; ++act) for (int kind = 0; kind < 4; ++kind) for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 40}) {
        g_act_f16 = act != 0;
        const Kind o16 = act ? HALF : BF16;
        const std::string at = label("T", T); const char* tm = g32 && act && kind == 0 && shown(T) ? at.c_str() : nullptr;
        const int row0 = T % 3;
        const size_t rb = (size_t) kGdpReplay.bytes_per_row() + (kind == 1 ? 64 : 0);   // also rows further apart than their contents
        bf *in[3], *w[3], *o[3], *tmp[3], *s[3];
        std::vector<Out> win, com;
        for (int i = 0; i < 3; ++i) {
            in[i] = up16(gen((size_t) T * d[i], 1.0f, kind), act != 0);
            w[i] = up16(gen((size_t) d[i] * 4, 0.7f), false);
            o[i] = (bf*) alloc((size_t) T * d[i] * 2); tmp[i] = (bf*) alloc((size_t) T * d[i] * 2);
            const auto s0 = to16(gen((size_t) d[i] * 3, 1.0f, kind), act != 0);
            s[i] = (bf*) up(s0);
            win.push_back(out(o[i], (size_t) T * d[i] * 2, o16)); win.push_back(state((uint16_t*) s[i], s0, RAW));   // a window leaves the state alone
            if (i > 0) com.push_back(out(o[i], (size_t) T * d[i] * 2, o16));
            com.push_back(state((uint16_t*) s[i], s0, o16));
        }
        const auto fd = gen((size_t) T * dd, 1.0f, kind), fb = gen((size_t) T * db, 1.0f, kind);
        const bf *dec = g32 ? (const bf*) up(fd) : up16(fd, false), *bet = g32 ? (const bf*) up(fb) : up16(fb, false);
        const size_t rn = (size_t) (row0 + T + 1) * rb;
        uint8_t* rp = (uint8_t*) alloc(rn);
        win.push_back(out(rp, rn));
        const NanoConvPart a[3] = {{U(in[0]), U(o[0]), U(s[0]), U(w[0]), d[0]}, {U(in[1]), U(o[1]), U(s[1]), U(w[1]), d[1]}, {U(in[2]), U(o[2]), U(s[2]), U(w[2]), d[2]}};
        check("replay rows and convolution", win,
              [&] { nano_gdp_replay_pack(in[0], in[1], in[2], dec, bet, rp, row0, T, d[0], d[1], d[2], dd, db, rb, st, (unsigned) g32);
                    nc_gdp_conv1d_silu_qkv(in[0], o[0], s[0], w[0], d[0], in[1], o[1], s[1], w[1], d[1], in[2], o[2], s[2], w[2], d[2], T, st, nullptr, nullptr, nullptr, true); },
              [&] { nano_gdp_conv_pack(a, dec, bet, dd, db, g32 != 0, rp, row0, rb, T, st); }, tm);
        nano_gdp_replay_pack(in[0], in[1], in[2], dec, bet, rp, row0, T, d[0], d[1], d[2], dd, db, rb, st, (unsigned) g32);
        const size_t gb = g32 ? 4 : 2;
        bf *od = (bf*) alloc((size_t) T * dd * gb), *obt = (bf*) alloc((size_t) T * db * gb);
        com.push_back(out(od, (size_t) T * dd * gb, g32 ? F32 : BF16)); com.push_back(out(obt, (size_t) T * db * gb, g32 ? F32 : BF16));
        check("commit's rows and convolution", com,
              [&] { nano_gdp_replay_unpack(rp, row0, T, tmp[0], tmp[1], tmp[2], od, obt, d[0], d[1], d[2], dd, db, rb, st, (unsigned) g32);
                    nc_gdp_conv1d_silu_qkv(tmp[0], nullptr, s[0], w[0], d[0], tmp[1], o[1], s[1], w[1], d[1], tmp[2], o[2], s[2], w[2], d[2], T, st); },
              [&] { nano_gdp_conv_unpack(a, od, obt, dd, db, g32 != 0, rp, row0, rb, T, st); }, tm);
        release();
    }
    report();
}

// the drafter's norms and its embedding
void drafter() {
    for (int act = 0; act < 2; ++act) for (int kind = 0; kind < 4; ++kind) for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 40, 300}) {
        g_act_f16 = act != 0;
        const Kind o16 = act ? HALF : BF16;
        const std::string at = label("T", T); const char* tm = act && kind == 0 && shown(T) ? at.c_str() : nullptr;
        const bf *a = up16(gen((size_t) T * H, 1.0f, kind), act != 0), *b = up16(gen((size_t) T * H, 3.0f, kind), act != 0), *wa = up16(gen(H, 1.0f), false), *wb = up16(gen(H, 1.0f), false);
        const size_t n = (size_t) T * H * 2;
        bf *t0 = (bf*) alloc(n), *t1 = (bf*) alloc(n), *o = (bf*) alloc(2 * n), *o2 = (bf*) alloc(n), *res = (bf*) alloc(n);
        check("two inputs normed side by side", {out(o, 2 * n, o16)},
              [&] { nc_rmsnorm_bf16(a, wa, t0, T, H, kEps, st); nc_rmsnorm_bf16(b, wb, t1, T, H, kEps, st); nc_concat_bf16(t0, t1, o, T, H, st); },
              [&] { nano_rmsnorm_concat(U(a), U(wa), U(b), U(wb), U(o), T, H, kEps, st); }, tm);
        check("copy, one input normed twice", {out(o, n, o16), out(o2, n, o16)},
              [&] { CK(cudaMemcpyAsync(res, a, n, cudaMemcpyDeviceToDevice, st)); nc_rmsnorm_bf16(a, wa, o, T, H, kEps, st); nc_rmsnorm_bf16(res, wb, o2, T, H, kEps, st); },
              [&] { nano_rmsnorm_two(U(a), U(wa), U(o), U(wb), U(o2), T, H, kEps, st); }, tm);
        for (int row = 0; row < T; row += T > 8 ? 37 : 1) {
            const int32_t* rd = up(std::vector<int32_t>{row, 0});
            check("one row's norm", {out(o, (size_t) H * 2, o16)},   // the rows behind row 0 have no reader
                  [&] { nc_rmsnorm_bf16(a, wa, o, T, H, kEps, st); sk::copy_row_to_first(rd, (float*) o, H / 2, nullptr, 0, nullptr, 0, st); },
                  [&] { nano_rmsnorm_row(U(a), rd, U(wa), U(o), H, kEps, st); }, row == T - 1 ? tm : nullptr);
        }
        release();
    }
    const int R = 257; const size_t rb = (size_t) H / 32 * 34;
    std::vector<uint8_t> tab((size_t) R * rb);
    for (auto& x : tab) x = (uint8_t) rng();
    for (int r = 0; r < R; ++r) for (int b = 0; b < H / 32; ++b) {   // scales: usual, fp16 denormals, 0, so large that values pass fp16's range, inf / NaN
        uint16_t v = (uint16_t) (0x1000u + rng() % 0x1800u);
        if (r % 5 == 1) v = (uint16_t) (rng() % 0x400u);
        if (r % 5 == 2) v = b % 3 ? (uint16_t) (0x6000u + rng() % 0x1C00u) : (uint16_t) 0;
        if (r % 5 == 3 && b % 7 == 0) v = b % 2 ? 0x7C00 : 0x7E00;
        std::memcpy(&tab[(size_t) r * rb + (size_t) b * 34], &v, 2);
        if (r % 5 == 4) for (int i = 0; i < 32; ++i) tab[(size_t) r * rb + (size_t) b * 34 + 2 + i] = i % 3 == 0 ? 0x80 : i % 3 == 1 ? 0x7F : 0;
    }
    const uint8_t* dt = up(tab);
    for (int act = 0; act < 2; ++act) for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 40, 4096}) for (int k = 0; k < (T < 40 ? 40 : 2); ++k) {
        g_act_f16 = act != 0;
        const std::string at = label("T", T); const char* tm = act && k == 0 && (shown(T) || T == 4096) ? at.c_str() : nullptr;
        std::vector<int32_t> tok((size_t) T); for (auto& x : tok) x = (int32_t) (rng() % (unsigned) R);
        const int32_t* d = up(tok);
        float* f = (float*) alloc((size_t) T * H * 4); uint16_t* o = (uint16_t*) alloc((size_t) T * H * 2);
        check("embedding rows", {out(o, (size_t) T * H * 2, act ? HALF : BF16)},
              [&] { sk::iq_embed_rows(8, dt, rb, d, T, H, f, st); if (act) act16_rows(f, o, (int64_t) T * H, st); else sk::f32_to_bf16_bulk(f, o, (int64_t) T * H, st); },
              [&] { nano_embed_rows16(dt, rb, d, T, H, o, st); }, tm);
        CK(cudaStreamSynchronize(st)); CK(cudaFree(o)); CK(cudaFree(f)); CK(cudaFree((void*) d)); held.resize(held.size() - 3);
    }
    release();
    report();
}

// the greedy picks with the check for values that are not finite
void picks() {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::nanf("");
    for (int nv : {262144, 100003, 65536, 5000, 40}) for (int kind = 0; kind < 6; ++kind) {
        const int R = 16;
        auto lf = gen((size_t) R * nv, 2.0f, kind < 4 ? kind : 0);
        auto row = [&](int r) { return lf.begin() + (long) r * nv; };
        if (kind == 1) for (int r = 0; r < R; r += 2) for (int i = 0; i < nv; ++i) row(r)[i] = std::min(row(r)[i], 0.0f);   // the largest value a zero of either sign
        if (kind == 3) {
            std::fill(row(0), row(1), -inf); std::fill(row(1), row(2), nan);                                                // no candidate
            for (int i = 0; i < nv; ++i) row(2)[i] = i == nv / 2 ? -3e38f : i % 3 ? nan : -inf;                             // one
            std::fill(row(3), row(4), inf);
        }
        if (kind == 4) for (auto& x : lf) { const uint32_t u = (rng() & 0x80000000u) | (rng() % 5u); std::memcpy(&x, &u, 4); }   // the smallest denormals only: these must not count as 0
        if (kind == 5) for (int r = 0; r < R; ++r) row(r)[(long) (rng() % (unsigned) nv)] = r % 3 == 0 ? nan : r % 3 == 1 ? inf : -inf;   // one bad value in a row
        const float* l = up(lf);
        void* ws = alloc(sk::argmax_rows_scratch_bytes(R));
        int32_t* o = (int32_t*) alloc((size_t) R * 4); uint32_t* fl = (uint32_t*) alloc((size_t) R * sk::kNonfiniteBlocks * 4);
        for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 16}) {
            const std::string at = label("rows", T); const char* tm = nv == 262144 && kind == 0 && shown(T) ? at.c_str() : nullptr;
            // (both on one scratch, one after the other: each must leave the counters at 0)
            check("picks and finite check", {out(o, (size_t) T * 4), out(fl, (size_t) T * sk::kNonfiniteBlocks * 4)},
                  [&] { sk::logits_nonfinite_rows(l, T, nv, fl, st); sk::argmax_rows(l, T, nv, ws, o, st); }, [&] { nano_argmax_finite_rows(l, T, nv, fl, ws, o, st); }, tm);
        }
        release();
    }
    report();
}
}  // namespace

/// Differences found (0: all the same bits).  The current device.  A part repeats its short cases during its first 3 s.
int nano_step3b_launches() {
    const int mid = g_f32_mid; const bool act = g_act_f16;
    CK(cudaStreamCreate(&st));
    const std::pair<const char*, void (*)()> parts[] = {{"streams", streams}, {"replay", replay}, {"drafter", drafter}, {"picks", picks}};
    for (const auto& p : parts) {
        const double t = clock_s();
        again_until = t + 3.0;
        p.second();
        g_f32_mid = mid; g_act_f16 = act;
        std::printf("step3launches %s: %.1f s\n", p.first, clock_s() - t);
    }
    std::printf("step3launches: %s, %zu repeats\n", bad ? "DIFFERENCES" : "all the same bits", again);
    CK(cudaStreamDestroy(st));
    return bad;
}
