// tests/nano/nano_trunk_parity.cu - nano_bits_parity's part "trunk": the products of a trunk file's FP8 and BF16 matrices (nano_trunk.cu).
//   round:   the inputs of an FP8 matrix against a scalar copy of the reference's rule, value for value: the prompt's pass, and inside the decode
//            products (read out with a unit matrix), from fp16 and from F32 rows
//   product: F32 sums against the double product within what its F32 additions may lose; every other output against the F32 one's bits; each row
//            alone, among 1..8 rows and in every layout the same bits; the DSA inputs' joined launch
//   prompt:  the weights as fp16 (exact, or the largest error); products of more than 8 rows, whole, in slices of the weights and of the rows
//   times:   us and GB/s of the weights, every layout, beside the Q8_0 product
#include "nano_kernels.cuh"
#include "strata/nano/shape.hpp"
#include "strata/nano/trunk_format.hpp"
#include "nano_pass2.hpp"

using namespace strata::nano;
using namespace strata::nano::nk;

namespace {
using Rig = nano_pass2::Rig;
using bf = __nv_bfloat16;
constexpr float kAct = 16.0f;

double half_value(uint16_t h) { _Float16 x; std::memcpy(&x, &h, 2); return (double) x; }
double bf_value(uint16_t b) { const uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return (double) f; }
uint16_t to_half(float f) { const _Float16 h = (_Float16) std::max(-65504.0f, std::min(65504.0f, f)); uint16_t u; std::memcpy(&u, &h, 2); return u; }
uint16_t to_bf(float f) { uint32_t b; std::memcpy(&b, &f, 4); return (uint16_t) ((b + ((b >> 16) & 1u) + 0x7FFFu) >> 16); }

struct Matrix {   // rows as the card has them
    bool fp8 = false;
    int K = 0, N = 0;
    std::vector<uint8_t> b;
    size_t row() const { return fp8 ? trunk_fp8_row_bytes(K) : (size_t) K * 2; }
    double at(int r, int k) const {
        const uint8_t* p = b.data() + (size_t) r * row();
        if (!fp8) { uint16_t v; std::memcpy(&v, p + (size_t) k * 2, 2); return bf_value(v); }
        const int c = p[k], e = (c >> 3) & 15, m = c & 7;
        const double x = e == 0 ? std::ldexp((double) m, -9 - 8) : std::ldexp((double) (8 + m), e - 7 - 3 - 8);   // E4M3 / 2^8: the fp16 number of trunk_fp8_pair
        return std::ldexp(c & 128 ? -x : x, (int) (int8_t) p[K + k / 32]);
    }
};
Matrix matrix(Rig& g, bool fp8, int K, int N) {
    Matrix m;
    m.fp8 = fp8; m.K = K; m.N = N;
    if (fp8) {
        m.b.resize((size_t) N * m.row());
        for (int r = 0; r < N; ++r) {
            uint8_t* p = m.b.data() + (size_t) r * m.row();
            for (int k = 0; k < K; ++k) p[k] = (uint8_t) (g.rng() >> 7);            // every code, E4M3's denormals and both zeros among them
            const int low = r % 17 == 7 ? -63 : -13;                                // (rows of idle neurons have tiny weights)
            for (int i = 0; i < K / 32; ++i) p[K + i] = (uint8_t) (int8_t) ((int) (g.rng() % 9) + low);
        }
        return m;
    }
    std::vector<float> v = g.gen((size_t) N * K, 0.02f, 0);
    for (float& x : v) if (g.rng() % 61 == 0) x *= 1e-4f;                            // some that are fp16 denormals
    const std::vector<uint16_t> h = Rig::to16(v, false);
    m.b.resize(h.size() * 2);
    std::memcpy(m.b.data(), h.data(), m.b.size());
    return m;
}
Matrix unit(int K) {   // FP8: 1 on the diagonal
    Matrix m;
    m.fp8 = true; m.K = m.N = K;
    m.b.assign((size_t) K * m.row(), 0);
    for (int r = 0; r < K; ++r) { m.b[(size_t) r * m.row() + r] = 7 << 3; m.b[(size_t) r * m.row() + K + r / 32] = 8; }
    return m;
}

/// _mxfp8_e4m3_quantize_torch on 32 values the reference holds in bf16, by the definition
void reference_round(const float* in, double* out) {
    double v[32], top = 0;
    for (int i = 0; i < 32; ++i) { v[i] = bf_value(to_bf(in[i])); top = std::max(top, std::fabs(v[i])); }
    const int s = top > 0 ? (int) std::ceil(std::log2(top / 448.0)) : 0;
    for (int i = 0; i < 32; ++i) {
        const double x = std::ldexp(v[i], -s);
        int e = 0;
        (void) std::frexp(x, &e);                                                   // |x| in [2^(e-1), 2^e)
        const int step = std::max(e - 1, -6) - 3;                                    // E4M3: 3 bits behind the first, denormals below 2^-6
        out[i] = x == 0 ? 0 : std::ldexp(std::nearbyint(std::ldexp(x, -step)), step + s);
    }
}
std::vector<double> reference_rounds(const std::vector<float>& a) {
    std::vector<double> r(a.size());
    for (size_t i = 0; i < a.size(); i += 32) reference_round(&a[i], &r[i]);
    return r;
}
template <class T> std::vector<T> down(Rig& g, const void* p, size_t n) {
    std::vector<T> h(n);
    CK(cudaStreamSynchronize(g.st));
    CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
void say(Rig& g, const char* what, size_t bad, size_t of) {
    if (bad != 0) ++g.bad;
    std::printf("trunk %-62s %s (%zu of %zu)\n", what, bad ? "WRONG" : "ok", bad, of);
    std::fflush(stdout);
}
void must(Rig& g, bool ok, const char* what) { if (!ok) { ++g.bad; std::printf("trunk %s: refused\n", what); } }
const bf* B(const uint16_t* p) { return reinterpret_cast<const bf*>(p); }
bf* B(uint16_t* p) { return reinterpret_cast<bf*>(p); }

/// rows of activations: normal; a residual's few large ones; with fp16 denormals, zero blocks and blocks of small values
std::vector<float> activations(Rig& g, int T, int K, int kind) {
    std::vector<float> v = g.gen((size_t) T * K, kind == 0 ? 1.0f : 3.0f, kind == 1 ? 1 : 0);
    if (kind >= 1) for (float& x : v) if (g.rng() % 97 == 0) x *= 40.0f;
    if (kind == 2) for (size_t i = 0; i < v.size(); i += 32) { const float s = std::ldexp(1.0f, -(int) (g.rng() % 26)); for (int j = 0; j < 32; ++j) v[i + j] = g.rng() % 11 == 0 ? 0.0f : v[i + j] * (i / 32 % 13 == 5 ? 0.0f : s); }
    const std::vector<uint16_t> h = Rig::to16(v, true);
    for (size_t i = 0; i < v.size(); ++i) v[i] = (float) half_value(h[i]);
    return v;
}
NanoLinBufs bufs(Rig& g, size_t deq, size_t f32) { NanoLinBufs b; b.deq = B(static_cast<uint16_t*>(g.alloc(deq * 2))); b.deq_elems = deq; b.f32 = static_cast<float*>(g.alloc(f32 * 4)); b.f32_elems = f32; return b; }

void round(Rig& g) {
    size_t wrong = 0, wrong_in = 0, wrong_32 = 0, n = 0, n_in = 0;
    for (int kind = 0; kind < 3; ++kind) {
        const int K = 3072, T = 64;
        std::vector<float> a = activations(g, T, K, kind);
        if (kind == 0) for (int e = -20; e < 16; ++e) for (int m = 0; m < 32; ++m) {     // the borders: largest values around 1.75 * 2^e, ties of both roundings
            float* v = &a[(size_t) ((e + 20) * 32 + m) * 32];
            for (int j = 0; j < 32; ++j) v[j] = (float) half_value(to_half(std::ldexp(1.0f + (float) (g.rng() % 2048) / 2048.0f, e - (int) (g.rng() % 13)) * (g.rng() & 1 ? 1.0f : -1.0f)));
            v[m] = (float) half_value(to_half(std::ldexp(1.75f + (float) (m - 16) / 1024.0f, e)));
        }
        const std::vector<double> want = reference_rounds(a);
        const uint16_t* in = g.up(Rig::to16(a, true));
        uint16_t* out = static_cast<uint16_t*>(g.alloc(a.size() * 2));
        nano_trunk_round_inputs(in, out, (int64_t) a.size(), g.st);
        const auto h = down<uint16_t>(g, out, a.size());
        for (size_t i = 0; i < a.size(); ++i) wrong += half_value(h[i]) != std::max(-65504.0, std::min(65504.0, want[i]));
        nano_trunk_round_inputs(out, out, (int64_t) a.size(), g.st);                      // again, in place: nothing more happens
        const auto again = down<uint16_t>(g, out, a.size());
        for (size_t i = 0; i < a.size(); ++i) wrong += half_value(again[i]) != half_value(h[i]);
        n += 2 * a.size();
        const Matrix u = unit(K);
        const uint8_t* w = g.up(u.b);
        float* f = static_cast<float*>(g.alloc((size_t) 8 * K * 4));
        std::vector<float> a32 = g.gen((size_t) 8 * K, 2.0f, 0);                          // F32 rows with all their bits
        const std::vector<double> want32 = reference_rounds(a32);
        const float* in32 = g.up(a32);
        for (int M : {1, 3, 8}) {
            must(g, nano_trunk_linear(true, B(in), w, K, K, M, nullptr, f, nullptr, {}, g.st), "the unit matrix");
            const auto r = down<float>(g, f, (size_t) M * K);
            for (size_t i = 0; i < r.size(); ++i) wrong_in += (double) r[i] != want[i];
            must(g, nano_trunk_linear_from_f32(in32, w, K, K, M, f, g.st), "the unit matrix of F32 rows");
            const auto r32 = down<float>(g, f, (size_t) M * K);
            for (size_t i = 0; i < r32.size(); ++i) wrong_32 += (double) r32[i] != want32[i];
            n_in += r.size();
        }
        g.release();
    }
    say(g, "FP8 inputs, the prompt's pass", wrong, n);
    say(g, "FP8 inputs inside a decode product", wrong_in, n_in);
    say(g, "FP8 inputs inside a product of F32 rows", wrong_32, n_in);
}

/// values of `got` further from the double product than its additions may be (and errors of `each` in the weights); the largest error in units of 2^-24 sum |w x|
size_t outside(const Matrix& m, const std::vector<double>& x, const std::vector<float>& got, int T, int longest, double& worst, double each = 0) {
    size_t bad = 0;
    for (int t = 0; t < T; ++t) for (int r = 0; r < m.N; r += std::max(1, m.N / 61)) {
        double s = 0, a = 0, ax = 0;
        for (int k = 0; k < m.K; ++k) { const double p = m.at(r, k) * x[(size_t) t * m.K + k]; s += p; a += std::fabs(p); ax += std::fabs(x[(size_t) t * m.K + k]); }
        const double e = std::max(0.0, std::fabs((double) got[(size_t) t * m.N + r] - s) - each * ax), unit = a * 0x1p-24;
        if (unit > 0) worst = std::max(worst, e / unit);
        bad += !(e <= longest * unit + 1e-30);
    }
    return bad;
}
struct Shape { bool fp8; int K, N; const char* what; };
const Shape kShapes[] = {{true, 3072, 4608, "FP8 q | k | v"}, {true, 3072, 4096, "FP8 up"}, {true, 4096, 3072, "FP8 down"}, {true, 12288, 3072, "FP8 dense down"}};
void products(Rig& g) {
    for (const Shape& sh : kShapes) for (int cut = 0; cut < 2; ++cut) {
        const int N = cut ? 133 : std::min(sh.N, 1544), K = sh.K;                          // (133: the last block has rows that do not exist)
        const Matrix m = matrix(g, sh.fp8, K, N);
        const uint8_t* w = g.up(m.b);
        double worst = 0;
        size_t apart = 0, bits = 0, outs = 0, of = 0;
        for (int kind = 0; kind < 3; ++kind) {
            const std::vector<float> a = activations(g, 8, K, kind);
            const std::vector<double> x = reference_rounds(a);
            const uint16_t* in = g.up(Rig::to16(a, true));
            const float* in32 = g.up(a);
            float* f = static_cast<float*>(g.alloc((size_t) 8 * N * 4));
            uint16_t* h = static_cast<uint16_t*>(g.alloc((size_t) 8 * N * 2));
            std::vector<float> one((size_t) 8 * N);
            for (int t = 0; t < 8; ++t) {                                                  // every row alone
                must(g, nano_trunk_linear(sh.fp8, B(in + (size_t) t * K), w, K, N, 1, nullptr, f, nullptr, {}, g.st), sh.what);
                const auto r = down<float>(g, f, N);
                std::copy(r.begin(), r.end(), one.begin() + (size_t) t * N);
            }
            apart += outside(m, x, one, 8, K / 128 / 4 + 12, worst);
            const auto same32 = [&](int T) { const auto r = down<float>(g, f, (size_t) T * N); for (size_t i = 0; i < r.size(); ++i) bits += std::memcmp(&r[i], &one[i], 4) != 0; of += r.size(); };
            for (int T = 1; T <= 8; ++T) {
                for (int l = -1; l < kTrunkLayouts; ++l) {
                    nano_trunk_force_layout(l);
                    must(g, nano_trunk_linear(sh.fp8, B(in), w, K, N, T, nullptr, f, nullptr, {}, g.st), sh.what);
                    same32(T);
                    if (l >= 0 && T != 3) continue;                                        // the other outputs: the live kernels, and each layout once
                    CK(cudaMemsetAsync(h, 0xAB, (size_t) 8 * N * 2, g.st));
                    must(g, nano_trunk_linear(sh.fp8, B(in), w, K, N, T, B(h), nullptr, nullptr, {}, g.st), sh.what);
                    auto r = down<uint16_t>(g, h, (size_t) T * N);
                    for (size_t i = 0; i < r.size(); ++i) outs += r[i] != to_half(one[i]);
                    // split: fp16, F32, bf16, fp16
                    const int d[4] = {N / 2, 40, 9, N - N / 2 - 49};
                    uint16_t* p[4];
                    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint16_t*>(g.alloc((size_t) T * d[i] * 4 + 16));
                    const NanoSplit6 sp{{B(p[0]), B(p[1]), B(p[2]), B(p[3])}, {d[0], d[1], d[2], d[3]}, 9u, 2u};
                    must(g, nano_trunk_linear(sh.fp8, B(in), w, K, N, T, nullptr, nullptr, &sp, {}, g.st), sh.what);
                    for (int i = 0, c0 = 0; i < 4; c0 += d[i++]) {
                        const auto r2 = down<uint16_t>(g, p[i], (size_t) T * d[i] * (i == 1 ? 2 : 1));
                        for (int t = 0; t < T; ++t) for (int c = 0; c < d[i]; ++c) {
                            const float v = one[(size_t) t * N + c0 + c]; const size_t at = (size_t) t * d[i] + c;
                            if (i == 1) outs += std::memcmp(&r2[at * 2], &v, 4) != 0;
                            else outs += r2[at] != (i == 2 ? to_bf(v) : to_half(v));
                        }
                    }
                    // the clamped ReLU^2: F32 near the double one, and its 16-bit form
                    must(g, nano_trunk_linear(sh.fp8, B(in), w, K, N, T, nullptr, f, nullptr, {}, g.st, kAct), sh.what);
                    const auto y = down<float>(g, f, (size_t) T * N);
                    for (size_t i = 0; i < y.size(); ++i) { const double c = one[i] > 0 ? kAct * std::tanh((double) one[i] / kAct) : 0.0; outs += !(std::fabs(y[i] - c * c) <= 1e-6 * c * c + 1e-30); }
                    must(g, nano_trunk_linear(sh.fp8, B(in), w, K, N, T, B(h), nullptr, nullptr, {}, g.st, kAct), sh.what);
                    r = down<uint16_t>(g, h, (size_t) T * N);
                    for (size_t i = 0; i < r.size(); ++i) outs += r[i] != to_half(y[i]);
                }
                nano_trunk_force_layout(-1);
                must(g, nano_trunk_linear_from_f32(in32, w, K, N, T, f, g.st), sh.what);   // the same values as F32 rows
                same32(T);
            }
            CK(cudaStreamSynchronize(g.st));
            for (size_t i = g.held.size(); i-- > 1;) { if (g.held[i] == w) break; CK(cudaFree(g.held[i])); g.held.pop_back(); }
        }
        char t[128];
        std::snprintf(t, sizeof t, "%s [%d x %d]: error up to %.1f units", sh.what, N, K, worst);
        say(g, t, apart, 3 * 8 * 61);
        std::snprintf(t, sizeof t, "%s [%d x %d]: bits, all T and layouts", sh.what, N, K);
        say(g, t, bits, of);
        std::snprintf(t, sizeof t, "%s [%d x %d]: fp16, split and ReLU^2 outputs", sh.what, N, K);
        say(g, t, outs, of);
        g.release();
    }
}

void joined(Rig& g) {   // the DSA inputs: the FP8 columns against the single launch's bits, the BF16 ones against the double product
    const int K = 3072;
    size_t wrong = 0, of = 0, apart = 0, outs = 0;
    double worst = 0;
    const Matrix qkv = matrix(g, true, K, kDsaQ + 2 * kDsaHeadDim), idx = matrix(g, false, K, kIdxDim + kIdxHeads);
    const uint8_t *w8 = g.up(qkv.b), *wi = g.up(idx.b);
    const std::vector<float> a = activations(g, 8, K, 2);
    const std::vector<double> x(a.begin(), a.end());
    const uint16_t* in = g.up(Rig::to16(a, true));
    const int d[5] = {kDsaQ, kDsaHeadDim, kDsaHeadDim, kIdxDim, kIdxHeads};
    uint16_t* p[2][5];
    for (int s = 0; s < 2; ++s) for (int i = 0; i < 5; ++i) p[s][i] = static_cast<uint16_t*>(g.alloc((size_t) 8 * d[i] * 4));
    const auto same = [&](const void* u, const void* v, size_t n) { const auto y = down<uint8_t>(g, u, n), z = down<uint8_t>(g, v, n); for (size_t i = 0; i < n; ++i) wrong += y[i] != z[i]; of += n; };
    std::vector<float> all8;
    for (int T = 8; T >= 1; --T) for (unsigned half : {31u, 0u}) {
        const NanoSplit6 one{{B(p[0][0]), B(p[0][1]), B(p[0][2])}, {d[0], d[1], d[2]}, half & 7u};
        const NanoSplit6 five{{B(p[1][0]), B(p[1][1]), B(p[1][2]), B(p[1][3]), B(p[1][4])}, {d[0], d[1], d[2], d[3], d[4]}, half};
        must(g, nano_trunk_linear(true, B(in), w8, K, qkv.N, T, nullptr, nullptr, &one, {}, g.st) && nano_trunk_fp8_bf16(B(in), w8, qkv.N, wi, idx.N, five, K, T, g.st), "the DSA inputs");
        for (int i = 0; i < 3; ++i) same(p[0][i], p[1][i], (size_t) T * d[i] * 2);
        const NanoSplit6 wide{{B(p[1][0]), B(p[1][1]), B(p[1][2]), B(p[0][3]), B(p[0][4])}, {d[0], d[1], d[2], d[3], d[4]}, 7u, 24u};   // the BF16 columns in F32
        must(g, nano_trunk_fp8_bf16(B(in), w8, qkv.N, wi, idx.N, wide, K, T, g.st), "the DSA inputs, F32");
        const auto k = down<float>(g, p[0][3], (size_t) T * d[3]), h = down<float>(g, p[0][4], (size_t) T * d[4]);
        std::vector<float> r((size_t) T * idx.N);
        for (int t = 0; t < T; ++t) for (int c = 0; c < idx.N; ++c) r[(size_t) t * idx.N + c] = c < d[3] ? k[(size_t) t * d[3] + c] : h[(size_t) t * d[4] + c - d[3]];
        if (all8.empty()) { all8 = r; apart = outside(idx, x, r, 8, K / 32 + 5, worst); }
        outs += std::memcmp(r.data(), all8.data(), r.size() * 4) != 0;                       // a row's bits: the same among 1..8
        const auto kb = down<uint16_t>(g, p[1][3], (size_t) T * d[3]), hb = down<uint16_t>(g, p[1][4], (size_t) T * d[4]);
        for (size_t i = 0; i < k.size(); ++i) outs += kb[i] != (half ? to_half(k[i]) : to_bf(k[i]));
        for (size_t i = 0; i < h.size(); ++i) outs += hb[i] != (half ? to_half(h[i]) : to_bf(h[i]));
    }
    say(g, "the DSA inputs' FP8 columns against the single launch, bytes", wrong, of);
    say(g, "their BF16 columns against the double product", apart, 8 * 66);
    say(g, "their BF16 columns: every T, fp16 and bf16", outs, of);
    g.release();
}

void prompt(Rig& g) {
    // T 9..31 and more rows take different kernels; 132 rows of 128 + 4: the indexer's two matrices
    struct { int fp8, K, N, T; } const list[] = {{0, 3072, 1536, 200}, {0, 3072, 132, 9}, {0, 3072, 132, 40}, {1, 3072, 1536, 200}, {1, 3072, 4096, 9}, {1, 4096, 512, 9}, {1, 4096, 512, 40}, {1, 12288, 256, 9}, {1, 12288, 256, 40}};
    for (const auto& [fp8, K, N, T] : list) {
        const int d1 = N == 132 ? 4 : 128, d0 = N - d1;                                       // the split's two parts
        const Matrix m = matrix(g, fp8 != 0, K, N);
        const uint8_t* w = g.up(m.b);
        uint16_t* wide = static_cast<uint16_t*>(g.alloc((size_t) N * K * 2 + 2 * K * 2));
        size_t wrong = 0; double most = 0;
        for (int n0 : {0, 5}) {
            CK(cudaMemsetAsync(wide, 0xAB, (size_t) N * K * 2 + 2 * K * 2, g.st));
            nano_trunk_widen(fp8 != 0, w, n0, N - 2 * n0, K, wide, g.st);
            const auto h = down<uint16_t>(g, wide, (size_t) (N - 2 * n0 + 1) * K);
            for (int r = n0; r < N - n0; ++r) for (int k = 0; k < K; ++k) {
                const double v = m.at(r, k); const uint16_t x = h[(size_t) (r - n0) * K + k];
                wrong += x != to_half((float) v);
                most = std::max(most, std::fabs(half_value(x) - v));
            }
            for (int k = 0; k < K; ++k) wrong += h[(size_t) (N - 2 * n0) * K + k] != 0xABAB;   // nothing behind the last row
        }
        char t[128];
        std::snprintf(t, sizeof t, "%s [%d x %d] T %d: weights as fp16, largest error %.2g", fp8 ? "FP8" : "BF16", N, K, T, most);
        say(g, t, wrong, (size_t) N * K);
        if (!nano_prompt_wmma()) { std::printf("trunk: no matrix cores here, prompt products not run\n"); g.release(); continue; }
        const std::vector<float> a = activations(g, T, K, 0);
        const std::vector<double> x = fp8 ? reference_rounds(a) : std::vector<double>(a.begin(), a.end());
        const std::vector<uint16_t> a16 = Rig::to16(a, true);
        const uint16_t* in = g.up(a16);
        uint16_t* own = g.up(a16);
        const NanoLinBufs all = bufs(g, (size_t) N * K, (size_t) T * std::max(N, K / 2)), few = bufs(g, (size_t) 300 * K, (size_t) 40 * N);
        float* f[2] = {static_cast<float*>(g.alloc((size_t) T * N * 4)), static_cast<float*>(g.alloc((size_t) T * N * 4))};
        uint16_t* h[2] = {static_cast<uint16_t*>(g.alloc((size_t) T * N * 2)), static_cast<uint16_t*>(g.alloc((size_t) T * N * 2))};
        const auto run = [&](const uint16_t* i, uint16_t* c, float* cf, const NanoSplit6* sp, const NanoLinBufs& b, float act, TrunkIn how) {
            must(g, nano_trunk_linear(fp8 != 0, B(i), w, K, N, T, B(c), cf, sp, b, g.st, act, how), "a prompt's product");
        };
        run(in, nullptr, f[0], nullptr, all, 0.0f, TrunkIn::keep);
        const auto r = down<float>(g, f[0], (size_t) T * N);
        double worst = 0;
        const size_t apart = outside(m, x, r, T, 200, worst, 0x1p-25);   // (a small weight as fp16 is off by up to 2^-25)
        std::snprintf(t, sizeof t, "%s prompt product: error up to %.1f units", fp8 ? "FP8" : "BF16", worst);
        say(g, t, apart, (size_t) T * 61);
        size_t bits = 0;
        const auto same32 = [&](const float* q) { const auto y = down<float>(g, q, r.size()); for (size_t i = 0; i < r.size(); ++i) bits += std::memcmp(&y[i], &r[i], 4) != 0; };
        run(in, nullptr, f[1], nullptr, few, 0.0f, TrunkIn::keep); same32(f[1]);
        if (fp8) {
            run(own, nullptr, f[1], nullptr, few, 0.0f, TrunkIn::own); same32(f[1]);
            run(own, nullptr, f[1], nullptr, all, 0.0f, TrunkIn::done); same32(f[1]);      // rounded where it lies by the call before
        }
        for (const NanoLinBufs* b : {&all, &few}) {
            run(in, h[0], nullptr, nullptr, *b, 0.0f, TrunkIn::keep);
            const auto y = down<uint16_t>(g, h[0], r.size());
            for (size_t i = 0; i < r.size(); ++i) bits += y[i] != to_half(r[i]);
            const NanoSplit6 sp{{B(h[1]), reinterpret_cast<bf*>(f[1]), nullptr}, {d0, d1, 0}, 1u, 2u};
            run(in, nullptr, nullptr, &sp, *b, 0.0f, TrunkIn::keep);
            const auto y0 = down<uint16_t>(g, h[1], (size_t) T * d0); const auto y1 = down<float>(g, f[1], (size_t) T * d1);
            for (int q = 0; q < T; ++q) for (int c = 0; c < N; ++c) {
                const float v = r[(size_t) q * N + c];
                bits += c < d0 ? y0[(size_t) q * d0 + c] != to_half(v) : std::memcmp(&y1[(size_t) q * d1 + c - d0], &v, 4) != 0;
            }
        }
        say(g, fp8 ? "FP8 prompt product: slices, tiles, outputs" : "BF16 prompt product: slices, tiles, outputs", bits, r.size() * 8);
        if (fp8) {   // an up projection: ReLU^2 of the F32 sums, rounded as the next product's inputs
            size_t off = 0;
            std::vector<float> y(r.size());
            for (size_t i = 0; i < r.size(); ++i) { const float c = r[i] > 0 ? kAct * std::tanh(r[i] / kAct) : 0.0f; y[i] = c * c; }
            const std::vector<double> want = reference_rounds(y);
            for (const NanoLinBufs* b : {&all, &few}) {
                run(b == &all ? own : g.up(a16), h[0], nullptr, nullptr, *b, kAct, b == &all ? TrunkIn::done : TrunkIn::own);
                const auto z = down<uint16_t>(g, h[0], r.size());
                // the card's tanh and the host's differ in the last bits: a value beside a rounding border may take the next step
                for (size_t i = 0; i < z.size(); ++i) off += !(std::fabs(half_value(z[i]) - want[i]) <= 0x1p-25);
            }
            char u[96];
            std::snprintf(u, sizeof u, "FP8 up projection of a prompt: %zu values on the next step", off);
            say(g, u, off > 3 + r.size() / 5000 ? off : 0, 2 * r.size());
        }
        g.release();
    }
}

void times(Rig& g) {
    constexpr size_t kPool = (size_t) 512 << 20;                                           // several matrices in turn: the weights come from the card's memory
    std::vector<uint32_t> noise((size_t) 16 << 18);
    for (uint32_t& x : noise) x = (uint32_t) g.rng() & 0x3FFF3FFFu;                          // (neither type has a NaN or an infinity among them; as Q8_0 any block is fine)
    uint8_t* pool = static_cast<uint8_t*>(g.alloc(kPool));
    for (size_t at = 0; at < kPool; at += noise.size() * 4) CK(cudaMemcpy(pool + at, noise.data(), noise.size() * 4, cudaMemcpyHostToDevice));
    const int Tp = 1024;
    const uint16_t* in = g.up(Rig::to16(activations(g, Tp, 12288, 0), true));
    const float* in32 = reinterpret_cast<const float*>(in);
    float* f = static_cast<float*>(g.alloc((size_t) 8 * 65536 * 4));
    std::vector<Shape> list(std::begin(kShapes), std::end(kShapes));
    list.push_back({true, 3072, 12288, "FP8 dense up"});
    std::printf("trunk us (GB/s of the weights): Q8_0 product | live | layouts 0 ..\n");
    for (const Shape& s : list) for (int T : {1, 2, 3, 5, 8}) {
        const size_t rb = s.fp8 ? trunk_fp8_row_bytes(s.K) : (size_t) s.K * 2, bytes = rb * s.N, q8 = (size_t) s.K / 32 * 34 * s.N;
        const int copies = (int) std::max<size_t>(1, kPool / (std::max(bytes, q8) + 256)), n = std::max(24, std::min(copies, 64));
        const auto at = [&](int i, size_t b) { return pool + (size_t) (i % copies) * ((b + 255) & ~size_t(255)); };
        const auto show = [&](double us, size_t b) { std::printf(" %7.1f (%3.0f)", us, (double) b / us * 1e-3); };
        std::printf("trunk %-22s T%d", s.what, T);
        show(g.us([&](int i) { nano_q8x_linear(B(in), at(i, q8), s.K, s.N, T, nullptr, f, nullptr, g.st); }, n), q8);
        std::printf(" |");
        for (int l = -1; l < kTrunkLayouts; ++l) {
            nano_trunk_force_layout(l);
            show(g.us([&](int i) { nano_trunk_linear(s.fp8, B(in), at(i, bytes), s.K, s.N, T, nullptr, f, nullptr, {}, g.st); }, n), bytes);
            if (l < 0) std::printf(" |");
        }
        nano_trunk_force_layout(-1);
        std::printf("\n");
        std::fflush(stdout);
    }
    const auto line = [&](const char* what, int T, size_t bytes, const std::function<void(int)>& go) { const double us = g.us(go, 32); std::printf("trunk %-34s T%d %8.1f us (%3.0f GB/s)\n", what, T, us, (double) bytes / us * 1e-3); };
    const int K = 3072, n8 = kDsaQ + 2 * kDsaHeadDim, ni = kIdxDim + kIdxHeads;
    const size_t b8 = trunk_fp8_row_bytes(K) * n8, bi = (size_t) K * 2 * ni;
    uint16_t* h = static_cast<uint16_t*>(g.alloc((size_t) 8 * (n8 + ni) * 2));
    for (int T : {1, 2, 3}) {
        const NanoSplit6 sp{{B(h), B(h + 8 * kDsaQ), B(h + 8 * (kDsaQ + kDsaHeadDim)), B(h + 8 * n8), B(h + 8 * (n8 + kIdxDim))}, {kDsaQ, kDsaHeadDim, kDsaHeadDim, kIdxDim, kIdxHeads}, 31u};
        line("DSA inputs, one launch", T, b8 + bi, [&](int i) { const uint8_t* p = pool + (size_t) (i % 32) * (((b8 + bi) | 255) + 1); nano_trunk_fp8_bf16(B(in), p, n8, p + b8, ni, sp, K, T, g.st); });
        line("FP8 down from F32 rows", T, trunk_fp8_row_bytes(4096) * K, [&](int i) { nano_trunk_linear_from_f32(in32, pool + (size_t) (i % 32) * trunk_fp8_row_bytes(4096) * K, 4096, K, T, f, g.st); });
    }
    uint16_t* wide = static_cast<uint16_t*>(g.alloc((size_t) std::max(12288 * K, Tp * 12288) * 2));
    line("FP8 to fp16, 12288 rows", 0, (size_t) 12288 * K * 2 + trunk_fp8_row_bytes(K) * 12288, [&](int i) { nano_trunk_widen(true, pool + (size_t) (i % 8) * 12288 * trunk_fp8_row_bytes(K), 0, 12288, K, wide, g.st); });
    line("FP8 rounding of 4096 rows", 0, (size_t) Tp * 12288 * 4, [&](int) { nano_trunk_round_inputs(in, wide, (int64_t) Tp * 12288, g.st); });
    g.release();
}
}  // namespace

/// Checks that failed (0: none).  The current device.
int nano_trunk_parity() {
#ifdef _WIN32
    _putenv_s("STRATA_WMMA_GEMM", "1");   // the prompt's products on matrix cores, as the engine runs
#else
    setenv("STRATA_WMMA_GEMM", "1", 1);
#endif
    const bool act = g_act_f16;
    g_act_f16 = true;
    Rig g;
    round(g); products(g); joined(g); prompt(g); times(g);
    g_act_f16 = act;
    std::printf("trunk: %s\n", g.bad ? "FAILED" : "all right");
    return g.bad;
}
