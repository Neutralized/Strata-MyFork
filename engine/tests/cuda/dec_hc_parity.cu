// dec_parity's checks of the hyper-connection read: dec_hc.cu, the read before it (staged) and rdna_gr.cu's against doubles, and each of them
// against itself at the other window widths.
#include "dec_parity.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/dec_hc.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"

namespace k = strata::kernels;
using namespace dt;
namespace strata::kernels {   // rdna_gr.cu
void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream, unsigned long long* sb, int si);
}

void hc_checks() {
    constexpr auto& G = strata::core::kCompiledGeometry;
    const int N = (int) G.n_embd, HC = 4, LR = (int) G.hc_lr, D = N * HC, T = 8, L = 4;   // L sets of weights: more than the caches hold
    const float EPS = 1e-6f;
    const auto wd = weights((size_t) L * LR * D, 0.02f), wu = weights((size_t) L * D * LR, 0.05f), wi = weights((size_t) L * HC * D, 0.02f);
    auto wn = rows((size_t) D, 0.1f);
    for (auto& v : wn) v = 1.0f + (std::fabs(v) < 0.5f ? v : 0.0f);
    const auto R = rows((size_t) T * D, 1.0f), bo = rows((size_t) T * N, 0.5f), ip = rows((size_t) T * HC, 1.0f);
    // doubles
    std::vector<double> mixed[2], inject[2];
    for (int apply = 0; apply < 2; ++apply) {
        mixed[apply].assign((size_t) T * N, 0.0); inject[apply].assign((size_t) T * HC, 0.0);
        for (int t = 0; t < T; ++t) {
            std::vector<double> x(D), lo(LR);
            for (int c = 0; c < HC; ++c) {
                const double gw = apply ? 2.0 / (1.0 + std::exp(-(double) ip[(size_t) t * HC + c] / HC)) : 0.0;
                double s = 0;
                for (int d = 0; d < N; ++d) { const double v = (double) R[(size_t) t * D + c * N + d] + gw * bo[(size_t) t * N + d]; x[(size_t) c * N + d] = v; s += v * v; }
                const double rs = 1.0 / std::sqrt(s / N + (double) EPS);
                for (int d = 0; d < N; ++d) x[(size_t) c * N + d] *= rs * wn[(size_t) c * N + d];
            }
            for (int r = 0; r < LR; ++r) { double a = 0; for (int i = 0; i < D; ++i) a += (double) f32(wd[(size_t) r * D + i]) * x[i]; a /= HC; lo[r] = a / (1.0 + std::exp(-a)); }
            for (int c = 0; c < HC; ++c) { double a = 0; for (int i = 0; i < D; ++i) a += (double) f32(wi[(size_t) c * D + i]) * x[i]; inject[apply][(size_t) t * HC + c] = a; }
            for (int d = 0; d < N; ++d) {
                double m = 0;
                for (int c = 0; c < HC; ++c) {
                    double a = 0;
                    for (int r = 0; r < LR; ++r) a += (double) f32(wu[((size_t) c * N + d) * LR + r]) * lo[r];
                    m += x[(size_t) c * N + d] / (1.0 + std::exp(-a));
                }
                mixed[apply][(size_t) t * N + d] = m / HC;
            }
        }
    }
    Buf<uint16_t> dd(wd), du(wu), di(wi);
    Buf<float> dn(wn), dR(R), dbo(bo), dip(ip), out((size_t) T * D), xn((size_t) T * D), lo((size_t) T * LR), rs((size_t) T * HC), inj((size_t) T * HC), mix((size_t) T * N);
    Buf<uint8_t> q8((size_t) T * (N / 32) * 36), q8w((size_t) T * (N / 32) * 36);
    auto args = [&](k::FusedGrArgs* a, int l, bool apply, bool image) {
        for (int t = 0; t < T; ++t) {
            k::FusedGrArgs& x = a[t] = {};
            x.R = dR.at((size_t) t * D, D); x.R_out = out.at((size_t) t * D, D); x.apply = apply; x.bo_prev = dbo.at((size_t) t * N, N); x.inj_prev = dip.at((size_t) t * HC, HC);
            x.w_norm = dn.at(0, D); x.w_down = dd.at((size_t) l * LR * D, (size_t) LR * D); x.w_up = du.at((size_t) l * D * LR, (size_t) D * LR); x.w_inject = di.at((size_t) l * HC * D, (size_t) HC * D);
            x.eps = EPS; x.lo = lo.at((size_t) t * LR, LR); x.rs = rs.at((size_t) t * HC, HC); x.inject_out = inj.at((size_t) t * HC, HC); x.mixed = mix.at((size_t) t * N, N);
            if (image) x.q8_mixed = q8.at((size_t) t * (N / 32) * 36, (size_t) (N / 32) * 36);
        }
    };
    const char* name[3] = {"staged (before)", "rdna_gr", "dec_hc"};
    auto read = [&](int which, const k::FusedGrArgs* a, int n) {
        if (which == 0) k::fused_gr_read_multi(a, n, xn.p(), g_st);   // STRATA_HC_SPLIT=2 is set: the staged read
        else if (which == 1) k::rdna_gr_read_multi(a, n, xn.p(), g_st, nullptr, 0);
        else if (!k::dec_hc_read(a, n, xn.p(), g_st)) fail("hc read: not launched");
    };
    Err e[3][2], ei[3][2];
    for (int which : {0, 2, 1})
        for (int apply = 0; apply < 2; ++apply) {
            k::FusedGrArgs a[T];
            args(a, 0, apply != 0, false);
            std::vector<float> all[3];   // the window of 8, the widths 1 .. 7 against it
            size_t other = 0;
            for (int n : {1, 2, 3, 4, 5, 6, 7, 8}) {
                out.fill(); mix.fill(); inj.fill();
                replay([&] { read(which, a, n); });
                std::vector<float> now[3] = {mix.get(), inj.get(), out.get()};
                const size_t len[3] = {(size_t) n * N, (size_t) n * HC, apply ? (size_t) n * D : 0};
                for (int i = 0; i < 3; ++i) {
                    if (n > 1) other += differ(all[i], now[i], (size_t) (len[i] / n) * (n - 1));
                    uint32_t u;
                    if (n < T) { std::memcpy(&u, &now[i][len[i]], 4); if (u != 0xA5A5A5A5u) fail(std::string(name[which]) + ": wrote past the window"); }
                    all[i] = now[i];
                }
            }
            e[which][apply] = err(all[0], mixed[apply], mixed[apply].size()); ei[which][apply] = err(all[1], inject[apply], inject[apply].size());
            std::printf("hc read %-15s %s  error against doubles: mixed rms %.3e max %.2e, injections rms %.3e; values that differ between window widths: %zu\n", name[which],
                        apply ? "with a write" : "no write    ", e[which][apply].rms, e[which][apply].max, ei[which][apply].rms, other);
            if (which == 2 && other) fail("hc read: a token's result depends on the window");
        }
    for (int apply = 0; apply < 2; ++apply)
        line(apply ? "hc read, with a write" : "hc read, no write", e[0][apply], e[2][apply]);
    {   // the q8_1 images are the quantizer's
        k::FusedGrArgs a[T];
        args(a, 1, true, true);
        q8.fill();
        read(2, a, T); k::native_quantize_q8_1(mix.p(), q8w.p(), N, T, g_st); sync();
        const size_t d = differ(q8.get(), q8w.get(), q8.n);
        std::printf("hc read, q8_1 images: %zu of %zu bytes differ from the quantizer's\n", d, q8.n);
        if (d) fail("hc read: the q8_1 images");
    }
    {   // in the window the written residual replaces the one that was read
        k::FusedGrArgs a[T];
        args(a, 0, true, false);
        read(2, a, T); sync();
        const auto m = mix.get(), j = inj.get(), r = out.get();
        Buf<float> own(R);
        for (int t = 0; t < T; ++t) { a[t].R = own.at((size_t) t * D, D); a[t].R_out = own.at((size_t) t * D, D); }
        mix.fill(); inj.fill();
        replay([&] { read(2, a, T); });
        if (differ(m, mix.get(), m.size()) || differ(j, inj.get(), j.size()) || differ(r, own.get(), r.size())) fail("hc read: in place differs");
        own.guards("hc read in place");
    }
    {   // the control: one weight's last bit
        k::FusedGrArgs a[T];
        args(a, 0, true, false);
        read(2, a, T); sync();
        const auto before = mix.get();
        auto w2 = wu; w2[(size_t) (N + 5) * LR + 7] ^= 1; du.put(w2);
        read(2, a, T); sync();
        const size_t d = differ(before, mix.get(), before.size());
        if (d < 1 || d > (size_t) T) fail("hc read: the control saw " + std::to_string(d));
        du.put(wu);
    }
    for (const Buf<float>* b : {&out, &xn, &inj, &mix}) b->guards("hc read");
    q8.guards("hc read's images");
    std::printf("%-22s us staged/rdna_gr/dec_hc:", "hc read");
    for (int n : {1, 2, 4, 5, 6, 8}) {
        double us[3];
        for (int which = 0; which < 3; ++which)
            us[which] = micros(48, [&](int i) { k::FusedGrArgs a[T]; args(a, i % L, true, false); read(which, a, n); });
        std::printf("  T%d %.1f/%.1f/%.1f", n, us[0], us[1], us[2]);
    }
    std::printf("\n");
}
