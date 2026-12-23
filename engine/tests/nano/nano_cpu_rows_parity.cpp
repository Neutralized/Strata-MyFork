// tests/nano/nano_cpu_rows_parity.cpp - the CPU rows of NemoChonk-Nano's experts (native_gu_rows / native_down_rows and their
// invariant forms) against nano_cpu_rows_before.hpp, bit for bit: 1..8 tokens, both arithmetics, both rounding switches, every
// start and tail of a row range, real experts of a GGUF and synthetic extremes; then the activation on every float.
// The down rows by neuron (mxfp4_by_neuron.hpp) are held to the same rows wherever the weights are finite.
//   nano_cpu_rows_parity [model.gguf] [--quick]      (--quick: the activation on every 97th float)
// STRATA_NANO_CPU_FAST=0 in the environment checks the path without prefetch and with the scalar activation.
// CMake target nano_cpu_rows_parity links the engine's objects.  Alone, one thread, no engine library:
//   clang++ -O3 -std=c++20 -DNANO_ROWS_STANDALONE -I engine/include -I <build>/strata_geometry nano_cpu_rows_parity.cpp
#include "../../src/kernels/cpu/nano_mx_rows.hpp"
#include "nano_cpu_rows_before.hpp"
#if defined(NANO_ROWS_STANDALONE)
#include "nano_cpu_rows_standalone.hpp"
#endif
#include "nano_cpu_rows_data.hpp"

#include <chrono>
#include <random>

namespace cpu = strata::kernels::cpu;
using cpu::NativeArithmetic;
using cpu::MAXT;

namespace {
struct Count {
    long long n = 0, diff = 0, nan = 0, zero = 0;   // nan: both sides NaN with other payload bits (not a difference)
    bool signed_zero = false;                       // by neuron: 0 against -0 is counted apart (a sum that underflowed), not as a difference
    void add(const float* a, const float* b, size_t k) {
        n += (long long) k;
        if (std::memcmp(a, b, k * 4) == 0) return;
        for (size_t i = 0; i < k; ++i)
            if (std::memcmp(a + i, b + i, 4) != 0) ++(std::isnan(a[i]) && std::isnan(b[i]) ? nan : signed_zero && a[i] == b[i] ? zero : diff);
    }
};
bool g_ok = true;
void report(const char* what, const Count& c) {
    g_ok = g_ok && c.diff == 0 && c.n > 0;
    std::printf("%-46s %12lld values  differ %lld  (NaN payload %lld", what, c.n, c.diff, c.nan);
    if (c.signed_zero) std::printf(", sign of 0 %lld", c.zero);
    std::printf(")  %s\n", c.diff == 0 && c.n > 0 ? "OK" : "FAIL");
}

struct Rows {   // MAXT rows of n floats, filled with a mark so that a write outside the range shows
    std::vector<float> v;
    float* p[MAXT];
    size_t n;
    explicit Rows(size_t k) : v(MAXT * (k + 16)), n(k) { for (int t = 0; t < MAXT; ++t) p[t] = v.data() + (size_t) t * (k + 16); }
    void mark() { std::fill(v.begin(), v.end(), -77.25f); }
};
const cpu::NativeFmt g_fmt = nano_rows::fmt();

void old_up(bool inv, const uint8_t* b, const void* const* x, int nt, float* const* ff, int r0, int r1) {
    if (inv) before::nano_up_rows<NativeArithmetic::WindowInvariant>(g_fmt, b, x, nt, ff, r0, r1);
    else before::nano_up_rows<NativeArithmetic::Default>(g_fmt, b, x, nt, ff, r0, r1);
}
void old_down(bool inv, const uint8_t* b, const void* const* h, int nt, float* const* out, int r0, int r1) {
    if (inv) before::nano_down_rows<NativeArithmetic::WindowInvariant>(g_fmt, b, h, nt, out, r0, r1);
    else before::nano_down_rows<NativeArithmetic::Default>(g_fmt, b, h, nt, out, r0, r1);
}
void new_up(bool inv, const uint8_t* b, const void* const* x, int nt, float* const* ff, int r0, int r1) {
    inv ? cpu::native_gu_rows_invariant(g_fmt, b, x, nt, ff, r0, r1) : cpu::native_gu_rows(g_fmt, b, x, nt, ff, r0, r1);
}
void new_down(bool inv, const uint8_t* b, const void* const* h, int nt, float* const* out, int r0, int r1) {
    inv ? cpu::native_down_rows_invariant(g_fmt, b, h, nt, out, r0, r1) : cpu::native_down_rows(g_fmt, b, h, nt, out, r0, r1);
}

/// The down rows by neuron, cut into `cuts` ranges, against the old rows; h: nt rows of kI values.  Even nt: one list of active neurons for
/// all cuts, as the pool does it; odd: native_down_rows finds them itself.
void by_neuron(const uint8_t* rows_blob, const uint8_t* neuron_blob, const void* const* h, int nt, bool inv, int cuts, Count& c) {
    using namespace nano_rows;
    static Rows a(kH), b(kH);
    static cpu::NativeActive act;
    cpu::NativeFmt f = g_fmt;
    f.down_by_neuron = true;
    c.signed_zero = true;
    a.mark(); b.mark();
    const auto ar = inv ? NativeArithmetic::WindowInvariant : NativeArithmetic::Default;
    if (nt % 2 == 0) cpu::native_active(f, h, nt, act);
    for (int k = 0; k < cuts; ++k) {
        const int r0 = kH * k / cuts, r1 = kH * (k + 1) / cuts;
        old_down(inv, rows_blob, h, nt, a.p, r0, r1);
        if (nt % 2 == 0) cpu::native_down_rows_active(f, neuron_blob, h, nt, act, ar, b.p, r0, r1);
        else inv ? cpu::native_down_rows_invariant(f, neuron_blob, h, nt, b.p, r0, r1) : cpu::native_down_rows(f, neuron_blob, h, nt, b.p, r0, r1);
    }
    c.add(b.v.data(), a.v.data(), a.v.size());
}
std::vector<uint8_t> to_neuron(const std::vector<uint8_t>& rows) {
    std::vector<uint8_t> b = rows;
    strata::kernels::mxfp4_to_neuron(rows.data() + g_fmt.down_off, b.data() + g_fmt.down_off, nano_rows::kH, nano_rows::kI);
    return b;
}

/// One expert for nt tokens, old and new cut into `cuts` row ranges; the down rows read the old ff rows.
void expert(const uint8_t* blob, const float* const* x, int nt, bool inv, int cuts, Count& up, Count& down) {
    using namespace nano_rows;
    static Rows fa(kI), fb(kI), oa(kH), ob(kH);
    const void* xp[MAXT];
    const void* hp[MAXT];
    for (int t = 0; t < nt; ++t) { xp[t] = x[t]; hp[t] = fa.p[t]; }
    fa.mark(); fb.mark(); oa.mark(); ob.mark();
    for (int c = 0; c < cuts; ++c) {
        old_up(inv, blob, xp, nt, fa.p, kI * c / cuts, kI * (c + 1) / cuts);
        new_up(inv, blob, xp, nt, fb.p, kI * c / cuts, kI * (c + 1) / cuts);
    }
    up.add(fb.v.data(), fa.v.data(), fa.v.size());
    for (int c = 0; c < cuts; ++c) {
        old_down(inv, blob, hp, nt, oa.p, kH * c / cuts, kH * (c + 1) / cuts);
        new_down(inv, blob, hp, nt, ob.p, kH * c / cuts, kH * (c + 1) / cuts);
    }
    down.add(ob.v.data(), oa.v.data(), oa.v.size());
}
}  // namespace

int main(int argc, char** argv) {
    using namespace nano_rows;
    const char* gguf = nullptr;
    bool quick = false;
    for (int i = 1; i < argc; ++i) if (std::strcmp(argv[i], "--quick") == 0) quick = true; else gguf = argv[i];
    if (!cpu::cpu_avx2_ok()) { std::printf("nano_cpu_rows_parity: no AVX2/FMA on this CPU - skipped\n"); return 77; }
    const auto t0 = std::chrono::steady_clock::now();
        std::mt19937 g(20261222);
    auto each_mode = [](auto&& body) {
        for (int m = 0; m < 4; ++m) { strata::nano::g_f32_mid = m & 1; strata::nano::g_act_f16 = (m & 2) != 0; body(); }
    };

    // real experts: up to 8 tokens of four kinds of activations
    if (gguf != nullptr) {
        std::vector<std::vector<uint8_t>> blobs;
        std::string err;
        if (!read_experts(gguf, 6, 2, blobs, err)) { std::printf("%s: %s\n", gguf, err.c_str()); return 1; }
        Count up, down;
        std::vector<float> x((size_t) MAXT * kH);
        for (size_t e = 0; e < blobs.size(); ++e) {
            const float* xp[MAXT];
            for (int t = 0; t < MAXT; ++t) { xp[t] = &x[(size_t) t * kH]; fill_x(&x[(size_t) t * kH], (int) ((e + (size_t) t) % 4), g); }
            each_mode([&] { for (int nt = 1; nt <= MAXT; ++nt) for (int inv = 0; inv < 2; ++inv) expert(blobs[e].data(), xp, nt, inv != 0, 1 + (nt + inv) * 3, up, down); });
        }
        std::printf("%zu real experts\n", blobs.size());
        report("real experts, up rows + activation", up);
        report("real experts, down rows", down);
        // by neuron: the ff rows the experts really make
        Count byn;
        for (const auto& b : blobs) {
            const std::vector<uint8_t> bn = to_neuron(b);
            Rows ff(kI);
            const void* xp[MAXT];
            const void* hp[MAXT];
            for (int t = 0; t < MAXT; ++t) { fill_x(&x[(size_t) t * kH], t % 4, g); xp[t] = &x[(size_t) t * kH]; hp[t] = ff.p[t]; }
            old_up(true, b.data(), xp, MAXT, ff.p, 0, kI);
            for (int nt = 1; nt <= MAXT; ++nt) for (int inv = 0; inv < 2; ++inv) for (int cuts : {1, 3, 6, 7, 48}) by_neuron(b.data(), bn.data(), hp, nt, inv != 0, cuts, byn);
        }
        report("real experts, down rows by neuron", byn);
    } else std::printf("no GGUF named: real experts skipped\n");

    // random blocks: usual scales, every scale byte with extreme inputs, all blocks skipped, NaN / inf inputs
    static const uint8_t edge[5] = {0, 1, 2, 254, 255};
    std::vector<uint8_t> blob(g_fmt.bytes);
    for (int kind = 0; kind < 4; ++kind) {
        std::uniform_int_distribution<int> byte(0, 255), ex(118, 127), z(0, 9);
        for (size_t i = 0; i < blob.size(); ++i)
            blob[i] = (uint8_t) (i % kBlk != 0 ? byte(g) : kind == 2 ? 0 : kind == 0 ? (z(g) == 0 ? 0 : ex(g)) : byte(g) < 40 ? edge[byte(g) % 5] : byte(g));
        std::vector<float> x((size_t) MAXT * kH);
        const float* xp[MAXT];
        for (int t = 0; t < MAXT; ++t) {
            xp[t] = &x[(size_t) t * kH];
            fill_x(&x[(size_t) t * kH], kind == 1 ? 4 : kind == 3 ? 5 : t % 4, g);
        }
        Count up, down;
        each_mode([&] { for (int nt = 1; nt <= MAXT; ++nt) for (int inv = 0; inv < 2; ++inv) expert(blob.data(), xp, nt, inv != 0, 24, up, down); });
        const char* const name[4] = {"random blocks", "every scale byte, extreme inputs", "all scales 0", "every scale byte, NaN / inf inputs"};
        report((std::string(name[kind]) + ", up").c_str(), up);
        report((std::string(name[kind]) + ", down").c_str(), down);
    }

    // by neuron: finite weights (scales 0 .. 252), any activations
    for (int kind = 0; kind < 4; ++kind) {
        for (size_t i = 0; i < blob.size(); ++i)
            blob[i] = (uint8_t) (i % kBlk != 0 ? g() : kind == 0 ? 118 + g() % 10 : kind == 1 ? (g() % 4 ? g() % 253 : g() % 3) : g() % 5 ? 118 + g() % 10 : 0);
        const std::vector<uint8_t> bn = to_neuron(blob);
        Rows h(kI);
        const void* hp[MAXT];
        Count c;
        for (int fill = 0; fill < 6; ++fill) {   // how many neurons are not 0: none, few, a tenth, half, all but some, all
            static const unsigned keep[6] = {0, 5, 100, 500, 970, 1000};
            for (int t = 0; t < MAXT; ++t) {
                fill_x(h.p[t], kind == 1 ? 4 : kind == 3 ? 5 : t % 4, g, kI);
                for (int i = 0; i < kI; ++i) if (g() % 1000 >= keep[fill]) h.p[t][i] = g() % 8 ? 0.0f : -0.0f;
                hp[t] = h.p[t];
            }
            for (int nt = 1; nt <= MAXT; ++nt) for (int inv = 0; inv < 2; ++inv) for (int cuts : {1, 2, 3, 5, 6, 24}) by_neuron(blob.data(), bn.data(), hp, nt, inv != 0, cuts, c);
        }
        const char* const name[4] = {"by neuron, usual scales", "by neuron, every scale, any finite float", "by neuron, scales 0 between", "by neuron, scales 0, NaN / inf inputs"};
        report(name[kind], c);
        if (kind != 0) continue;
        // every start and length, and the portable rows
        Count r, s;
        r.signed_zero = s.signed_zero = true;
        cpu::NativeFmt f = g_fmt;
        f.down_by_neuron = true;
        Rows a(kH), b(kH);
        for (int nt = 1; nt <= MAXT; ++nt) for (int inv = 0; inv < 2; ++inv) for (int r0 = 0; r0 < 34; r0 += 3) for (int n = 0; n < 70; n += 1 + n / 8) for (int end = 0; end < 2; ++end) {
            const int d0 = end ? kH - r0 - n : r0;
            a.mark(); b.mark();
            old_down(inv != 0, blob.data(), hp, nt, a.p, d0, d0 + n);
            inv ? cpu::native_down_rows_invariant(f, bn.data(), hp, nt, b.p, d0, d0 + n) : cpu::native_down_rows(f, bn.data(), hp, nt, b.p, d0, d0 + n);
            r.add(b.v.data(), a.v.data(), a.v.size());
        }
        report("by neuron, row ranges", r);
        for (int t = 0; t < MAXT; ++t) for (int i = 0; i < kH; ++i) {
            const float* hh = (const float*) hp[t];
            a.p[t][i] = cpu::mx::mx_dot_scalar(blob.data() + kUp + (size_t) i * kDownRow, hh, kI);
            b.p[t][i] = cpu::mx::mx_neuron_dot_scalar(bn.data() + kUp, kH, i, hh, kI);
        }
        s.add(b.v.data(), a.v.data(), a.v.size());
        report("by neuron, portable rows against their own", s);
    }

    // every start and length of a range: rows [r0, r0 + n), the rest untouched
    {
        for (size_t i = 0; i < blob.size(); ++i) blob[i] = (uint8_t) (i % kBlk != 0 ? g() : 118 + g() % 10);
        Rows x(kH), h(kI), a(kI), b(kI);
        const void* xp[MAXT];
        const void* hp[MAXT];
        for (int t = 0; t < MAXT; ++t) {
            fill_x(x.p[t], 0, g); fill_x(h.p[t], 0, g);
            for (int i = 0; i < kI; ++i) h.p[t][i] = h.p[t][i] > 0 ? h.p[t][i] * h.p[t][i] : 0.0f;
            xp[t] = x.p[t]; hp[t] = h.p[t];
        }
        Count up, down;
        for (int m = 0; m < 4; ++m) {
            strata::nano::g_f32_mid = m & 1; strata::nano::g_act_f16 = (m & 2) != 0;
            for (int nt = 1; nt <= MAXT; ++nt) for (int inv = 0; inv < 2; ++inv) for (int r0 = 0; r0 < 9; ++r0) for (int n = 0; n < 20; ++n)
                for (int end = 0; end < 2; ++end) {   // at the first and at the last rows of the matrix
                    const int u0 = end ? kI - r0 - n : r0, d0 = end ? kH - r0 - n : r0;
                    std::fill_n(a.v.begin(), a.v.size(), -77.25f); std::fill_n(b.v.begin(), b.v.size(), -77.25f);
                    old_up(inv != 0, blob.data(), xp, nt, a.p, u0, u0 + n); new_up(inv != 0, blob.data(), xp, nt, b.p, u0, u0 + n);
                    up.add(b.v.data(), a.v.data(), a.v.size());
                    if (m != 0) continue;   // the down rows do not look at the switches
                    std::fill_n(a.v.begin(), a.v.size(), -77.25f); std::fill_n(b.v.begin(), b.v.size(), -77.25f);
                    old_down(inv != 0, blob.data(), hp, nt, a.p, d0, d0 + n); new_down(inv != 0, blob.data(), hp, nt, b.p, d0, d0 + n);
                    down.add(b.v.data(), a.v.data(), a.v.size());
                }
        }
        report("row ranges, up", up);
        report("row ranges, down", down);
    }

#if defined(STRATA_MX_AVX2)
    // the activation alone: every float (NaN, infinities and subnormals too) in each mode
    {
        const uint64_t step = quick ? 97 : 1;
        Count c[4];
        std::vector<float> a(4096), b(4096);
        for (uint64_t u = 0; u < (1ull << 32); u += 4096 * step) {
            for (uint64_t j = 0; j < 4096; ++j) { const uint32_t w = (uint32_t) (u + j * step); std::memcpy(&a[j], &w, 4); }
            const std::vector<float> in = a;
            for (int m = 0; m < 4; ++m) {
                strata::nano::g_f32_mid = m & 1; strata::nano::g_act_f16 = (m & 2) != 0;
                a = in; b = in;
                before::mx_clamped_relu2_avx2(a.data(), 4096); cpu::mx::mx_act_fn()(b.data(), 4096);
                c[m].add(b.data(), a.data(), 4096);
            }
        }
        for (int m = 0; m < 4; ++m) report((std::string("activation, f32_mid ") + (m & 1 ? "1" : "0") + ", act_f16 " + (m & 2 ? "1" : "0")).c_str(), c[m]);
    }
#endif
    (void) quick;
    std::printf("nano_cpu_rows_parity: %s  (%.0f s)\n", g_ok ? "PASS" : "FAIL", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return g_ok ? 0 : 1;
}
