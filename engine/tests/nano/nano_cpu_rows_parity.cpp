// tests/nano/nano_cpu_rows_parity.cpp - the CPU rows of NemoChonk-Nano's experts (native_gu_rows / native_down_rows and their
// invariant forms) against nano_cpu_rows_before.hpp, bit for bit: 1..8 tokens, both arithmetics, both rounding switches, every
// start and tail of a row range, real experts of a GGUF and synthetic extremes; then the activation on every float.
// The down rows by neuron (mxfp4_by_neuron.hpp) are held to the same rows wherever the weights are finite.
// The list of active neurons those rows read is held to the one before: the same neurons, order, marks and values.
//   nano_cpu_rows_parity [model.gguf] [--quick]      (--quick: the activation on every 97th float)
//   nano_cpu_rows_parity --time                      only the time to find an expert's active neurons, before and now, one thread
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

#if defined(STRATA_MX_AVX2)
cpu::NativeActive make_list(int nt) {   // behind the last neuron and value a mark, so that a write there shows
    cpu::NativeActive a;
    a.col.assign((size_t) nano_rows::kI + 8, 0xA5A5A5A5u);
    a.a.assign((size_t) nano_rows::kI * (size_t) nt + 8, -77.25f);
    return a;
}
/// The active neurons of nt rows of K values, before and now; the values are compared as bytes (NaN payloads and -0 too).
void active_list(const float* const* h, int nt, int K, Count& c) {
    cpu::NativeActive a = make_list(nt), b = make_list(nt);
    before::mx_active_avx2(h, nt, K, a);
    cpu::mx::mx_active_avx2(h, nt, K, b);
    c.n += 1 + (long long) a.n * (1 + nt);
    c.diff += a.n != b.n;
    c.diff += a.col != b.col;
    c.diff += std::memcmp(a.a.data(), b.a.data(), a.a.size() * 4) != 0;
}
void active_lists() {
    using namespace nano_rows;
    std::mt19937 g(20261229);
    Rows h(kI);
    const float* hp[MAXT];
    for (int t = 0; t < MAXT; ++t) hp[t] = h.p[t];
    // every set of active neurons of four lanes at once (16 bits), in the lower and in the upper lanes, beside a full and an empty block
    Count sets;
    std::fill(h.v.begin(), h.v.end(), 0.0f);
    for (uint32_t s = 0; s < 65536; ++s)
        for (int up = 0; up < 2; ++up) {
            for (int i = 0; i < 96; ++i) h.p[0][i] = 0.0f;
            for (int i = 0; i < 32; ++i) h.p[0][i] = 1.0f + (float) i;
            for (int p = 0; p < 16; ++p) if (s >> p & 1) h.p[0][32 + 4 * up + p % 4 + 8 * (p / 4)] = (float) (p + 1);
            active_list(hp, 1, 96, sets);
        }
    report("active neurons, every set of four lanes", sets);
    // any activity and any value, 1 .. 8 tokens, tokens alike or not, every length in blocks
    Count c;
    static const unsigned keep[] = {0, 1, 5, 50, 155, 218, 500, 970, 999, 1000};
    for (unsigned per : keep)
        for (int kind = 0; kind < 6; ++kind)
            for (int alike = 0; alike < 2; ++alike) {
                std::vector<uint8_t> on(kI);
                for (int i = 0; i < kI; ++i) on[(size_t) i] = g() % 1000 < per;
                for (int t = 0; t < MAXT; ++t) {
                    fill_x(h.p[t], kind, g, kI);
                    for (int i = 0; i < kI; ++i) {
                        if (!(alike ? on[(size_t) i] != 0 : g() % 1000 < per)) h.p[t][i] = g() % 4 ? 0.0f : -0.0f;
                        else if (g() % 64 == 0) h.p[t][i] = std::numeric_limits<float>::denorm_min() * (g() & 1 ? 1.0f : -1.0f);
                    }
                }
                for (int nt = 1; nt <= MAXT; ++nt) for (int K : {0, 32, 64, 1024, kI}) active_list(hp, nt, K, c);
            }
    report("active neurons, any activity and value", c);
}
void time_active() {
    using namespace nano_rows;
    constexpr int kSets = 32;   // so many experts in turn: the branches cannot be learned
    std::mt19937 g(1);
    std::printf("us to find an expert's active neurons, one thread, the fastest of 40 rounds over %d experts\n%8s %8s %10s %10s\n", kSets, "tokens", "active", "before", "now");
    for (int nt : {1, 2, 3, 8}) for (int per : {50, 155, 350, 1000}) {
        std::vector<float> x((size_t) kSets * (size_t) nt * kI);
        for (float& v : x) v = (int) (g() % 1000) < per ? 1.5f : 0.0f;
        cpu::NativeActive a = make_list(nt);
        double best[2] = {1e9, 1e9};
        for (int r = 0; r < 80; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int s = 0; s < kSets; ++s) {
                const float* hp[MAXT];
                for (int t = 0; t < nt; ++t) hp[t] = &x[((size_t) s * (size_t) nt + (size_t) t) * kI];
                r % 2 ? cpu::mx::mx_active_avx2(hp, nt, kI, a) : before::mx_active_avx2(hp, nt, kI, a);
            }
            best[r % 2] = std::min(best[r % 2], std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kSets);
        }
        std::printf("%8d %7.1f%% %10.2f %10.2f\n", nt, per / 10.0, best[0], best[1]);
    }
}
#endif
}  // namespace

int main(int argc, char** argv) {
    using namespace nano_rows;
    const char* gguf = nullptr;
    bool quick = false, timing = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
        else if (std::strcmp(argv[i], "--time") == 0) timing = true;
        else gguf = argv[i];
    if (!cpu::cpu_avx2_ok()) { std::printf("nano_cpu_rows_parity: no AVX2/FMA on this CPU - skipped\n"); return 77; }
#if defined(STRATA_MX_AVX2)
    if (timing) { time_active(); return 0; }
    active_lists();
#endif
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
    (void) timing;
    std::printf("nano_cpu_rows_parity: %s  (%.0f s)\n", g_ok ? "PASS" : "FAIL", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return g_ok ? 0 : 1;
}
