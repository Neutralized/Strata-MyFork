// dec_parity's check of the output head: q8_products and native_mmvq against doubles, a token at every window width, microseconds.
#include "dec_parity.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/q8_products.hpp"

namespace k = strata::kernels;
using namespace dt;

namespace {
float half(uint16_t h) {   // finite values only
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e ? std::ldexp((float) (m | 1024), e - 25) : std::ldexp((float) m, -24);
    return h & 0x8000 ? -v : v;
}
}  // namespace

void head_checks() {
    const int N = (int) strata::core::kCompiledGeometry.n_embd, B = N / 32, T = 8, OUT = 4099;   // the last block of rows is not full
    const size_t RB = (size_t) B * 34, XB = (size_t) B * 36;
    std::vector<uint8_t> w(OUT * RB);
    for (size_t b = 0; b < (size_t) OUT * B; ++b) {
        const uint16_t d = (uint16_t) (0x1000 + g_rng() % 0x0C00);   // scales of 0.0005 .. 0.004
        std::memcpy(&w[b * 34], &d, 2);
        for (int i = 0; i < 32; ++i) w[b * 34 + 2 + i] = (uint8_t) (int8_t) ((int) (g_rng() % 255) - 127);
    }
    Buf<uint8_t> dw(w), xq((size_t) T * XB);
    Buf<float> x(rows((size_t) T * N, 1.0f)), y((size_t) T * OUT);
    k::native_quantize_q8_1(x.p(), xq.p(), N, T, g_st); sync();
    const auto xf = x.get();
    std::vector<double> ref((size_t) T * OUT);
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < OUT; ++r) {
            double s = 0;
            for (int b = 0; b < B; ++b) {
                const uint8_t* wb = &w[r * RB + (size_t) b * 34];
                uint16_t d; std::memcpy(&d, wb, 2);
                for (int i = 0; i < 32; ++i) s += (double) half(d) * (double) (int8_t) wb[2 + i] * (double) xf[(size_t) t * N + (size_t) b * 32 + i];
            }
            ref[(size_t) t * OUT + r] = s;
        }
    auto head = [&](const uint8_t* weights, float* out, int rows, int n) {   // the verify window's call
        k::Q8Part p; p.w = weights; p.x = x.at(0, (size_t) n * N); p.ldx = N; p.y = out; p.ldy = rows; p.n_out = rows; p.T = n;
        k::q8_products(&p, 1, N, g_st);
    };
    auto run = [&](bool now, int n) {
        if (!now) k::native_mmvq(8, dw.at(0, OUT * RB), xq.at(0, n * XB), y.at(0, (size_t) n * OUT), N, OUT, n, g_st);
        else head(dw.at(0, OUT * RB), y.at(0, (size_t) n * OUT), OUT, n);
    };
    run(false, T); sync();
    const auto old = y.get();
    std::vector<float> all;
    size_t other = 0;
    for (int n = 1; n <= T; ++n) {
        y.fill();
        replay([&] { run(true, n); });
        const auto v = y.get();
        if (n > 1) other += differ(all, v, (size_t) (n - 1) * OUT);
        for (size_t i = (size_t) n * OUT; i < v.size(); ++i) { uint32_t u; std::memcpy(&u, &v[i], 4); if (u != 0xA5A5A5A5u) { fail("head: wrote past the window"); break; } }
        all = v;
    }
    const Err a = err(old, ref, ref.size()), b = err(all, ref, ref.size());
    std::printf("head                   error against doubles: old rms %.3e max %.2e | new rms %.3e max %.2e; values that differ between window widths: %zu\n", a.rms, a.max, b.rms, b.max, other);
    if (b.rms > a.rms * 1.01) fail("head: the error grew");
    if (other) fail("head: a token's result depends on the window");
    y.guards("head"); xq.guards("head");
    {   // the control: one weight of the last row
        auto w2 = w; w2[(OUT - 1) * RB + 2 + 5] ^= 1; dw.put(w2);
        run(true, T); sync();
        const size_t d = differ(all, y.get(), all.size());
        if (d < 1 || d > (size_t) T) fail("head: the control saw " + std::to_string(d));
    }
    // the live number of rows: more weights than any cache holds
    const int V = 248320;
    Buf<uint8_t> big((size_t) V * RB);
    for (size_t at = 0; at < big.n; at += w.size()) ck(cudaMemcpy(big.p() + at, dw.p(), std::min(w.size(), big.n - at), cudaMemcpyDeviceToDevice), "copy");
    Buf<float> yb((size_t) T * V);
    std::printf("%-22s %.0f MB, us old/new:", "head", (double) big.n / 1e6);
    for (int n : {1, 2, 3, 4, 5, 6, 8}) {
        double us[2];
        for (int v = 0; v < 2; ++v)
            us[v] = micros(4, [&](int) {
                if (v == 0) k::native_mmvq(8, big.p(), xq.at(0, n * XB), yb.at(0, (size_t) n * V), N, V, n, g_st);
                else head(big.p(), yb.at(0, (size_t) n * V), V, n);
            });
        std::printf("  T%d %.0f/%.0f", n, us[0], us[1]);
    }
    std::printf("\n");
}
