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

namespace {
constexpr auto& G = strata::core::kCompiledGeometry;
constexpr int N = (int) G.n_embd, HC = 4, LR = (int) G.hc_lr, D = N * HC, T = 8;
constexpr float EPS = 1e-6f;
struct In { std::vector<float> wn, R, bo, ip; };
In inputs() {
    In v;
    v.wn = rows((size_t) D, 0.1f);
    for (auto& x : v.wn) x = 1.0f + (std::fabs(x) < 0.5f ? x : 0.0f);
    v.R = rows((size_t) T * D, 1.0f); v.bo = rows((size_t) T * N, 0.5f); v.ip = rows((size_t) T * HC, 1.0f);
    return v;
}
/// the read in doubles, for the weights as floats
void reference(const std::vector<float>& wd, const std::vector<float>& wu, const std::vector<float>& wi, const In& in, bool apply, std::vector<double>& mixed, std::vector<double>& inject) {
    mixed.assign((size_t) T * N, 0.0); inject.assign((size_t) T * HC, 0.0);
    for (int t = 0; t < T; ++t) {
        std::vector<double> x(D), lo(LR);
        for (int c = 0; c < HC; ++c) {
            const double gw = apply ? 2.0 / (1.0 + std::exp(-(double) in.ip[(size_t) t * HC + c] / HC)) : 0.0;
            double s = 0;
            for (int d = 0; d < N; ++d) { const double v = (double) in.R[(size_t) t * D + c * N + d] + gw * in.bo[(size_t) t * N + d]; x[(size_t) c * N + d] = v; s += v * v; }
            const double rs = 1.0 / std::sqrt(s / N + (double) EPS);
            for (int d = 0; d < N; ++d) x[(size_t) c * N + d] *= rs * in.wn[(size_t) c * N + d];
        }
        for (int r = 0; r < LR; ++r) { double a = 0; for (int i = 0; i < D; ++i) a += (double) wd[(size_t) r * D + i] * x[i]; a /= HC; lo[r] = a / (1.0 + std::exp(-a)); }
        for (int c = 0; c < HC; ++c) { double a = 0; for (int i = 0; i < D; ++i) a += (double) wi[(size_t) c * D + i] * x[i]; inject[(size_t) t * HC + c] = a; }
        for (int d = 0; d < N; ++d) {
            double m = 0;
            for (int c = 0; c < HC; ++c) {
                double a = 0;
                for (int r = 0; r < LR; ++r) a += (double) wu[((size_t) c * N + d) * LR + r] * lo[r];
                m += x[(size_t) c * N + d] / (1.0 + std::exp(-a));
            }
            mixed[(size_t) t * N + d] = m / HC;
        }
    }
}
std::vector<float> values(const std::vector<uint8_t>& q) {   // exact: 11 bits of scale times 7 of code
    std::vector<float> v(q.size() / 34 * 32);
    for (size_t b = 0; b < q.size() / 34; ++b) {
        uint16_t d;
        std::memcpy(&d, &q[b * 34], 2);
        for (int i = 0; i < 32; ++i) v[b * 32 + i] = (float) half(d) * (float) (int8_t) q[b * 34 + 2 + i];
    }
    return v;
}
}  // namespace

/// the read of a window with Q8_0 weights: launch_q8's two launches against dec_hc.cu's
void hc_q8_checks() {
    const size_t RD = (size_t) D / 32 * 34, RU = (size_t) LR / 32 * 34;
    if (LR % 64) { std::printf("hc read, Q8_0          not for this shape\n"); return; }
    Buf<uint8_t> dd(LR * RD), du(D * RU), di(HC * RD), q8((size_t) T * (N / 32) * 36), q8w((size_t) T * (N / 32) * 36);
    Buf<float> dn(D), dR((size_t) T * D), dbo((size_t) T * N), dip((size_t) T * HC), out((size_t) T * D), xn((size_t) T * D), lo((size_t) T * LR), rs((size_t) T * HC), inj((size_t) T * HC), mix((size_t) T * N);
    const size_t L = 24;
    Buf<uint8_t> pd(L * LR * RD), pu(L * D * RU), pi(L * HC * RD);
    bool injections = true;
    auto args = [&](k::FusedGrArgs* a, bool apply, bool image) {
        for (int t = 0; t < T; ++t) {
            k::FusedGrArgs& x = a[t] = {};
            x.R = dR.at((size_t) t * D, D); x.R_out = out.at((size_t) t * D, D); x.apply = apply; x.bo_prev = dbo.at((size_t) t * N, N); x.inj_prev = dip.at((size_t) t * HC, HC);
            x.w_norm = dn.at(0, D); x.q8_down = dd.p(); x.q8_up = du.p(); x.q8_inject = injections ? di.p() : nullptr;
            x.eps = EPS; x.lo = lo.at((size_t) t * LR, LR); x.rs = rs.at((size_t) t * HC, HC); x.inject_out = inj.at((size_t) t * HC, HC); x.mixed = mix.at((size_t) t * N, N);
            x.w_inject = injections ? (const uint16_t*) di.p() : nullptr;   // the old read asks it whether there are injections, and reads the Q8_0 rows
            if (image) x.q8_mixed = q8.at((size_t) t * (N / 32) * 36, (size_t) (N / 32) * 36);
        }
    };
    auto read = [&](bool now, const k::FusedGrArgs* a, int n) {
        if (!now) k::fused_gr_read_multi(a, n, xn.p(), g_st);
        else if (!k::dec_hc_read(a, n, xn.p(), g_st)) fail("hc read, Q8_0: not launched");
    };
    k::FusedGrArgs a[T];
    In in;
    for (int set = 0; set < 32; ++set) {
        const auto wd = q8_weights(LR, D), wu = q8_weights(D, LR), wi = q8_weights(HC, D);
        const auto fd = values(wd), fu = values(wu), fi = values(wi);
        in = inputs();
        dd.put(wd); du.put(wu); di.put(wi); dn.put(in.wn); dR.put(in.R); dbo.put(in.bo); dip.put(in.ip);
        for (int apply = 0; apply < 2; ++apply) {
            std::vector<double> m, j;
            reference(fd, fu, fi, in, apply != 0, m, j);
            args(a, apply != 0, false);
            Err e[2], i[2];
            for (int now = 0; now < 2; ++now) {
                mix.fill(); inj.fill();
                read(now != 0, a, T); sync();
                e[now] = err(mix.get(), m, m.size()); i[now] = err(inj.get(), j, j.size());
            }
            line(apply ? "hc read, Q8_0, write" : "hc read, Q8_0", e[0], e[1]);
            line("  its injections", i[0], i[1], 1.1);   // 32 values a set
        }
    }
    for (int form = 0; form < 4; ++form) {   // a write or none; an image or none, and with the image no injections
        const bool apply = form & 1, image = form & 2;
        injections = !image || apply;
        args(a, apply, image);
        std::vector<float> all[3];
        std::vector<uint8_t> images;
        for (int n = T; n >= 1; --n) {
            out.fill(); mix.fill(); inj.fill(); q8.fill();
            replay([&] { read(true, a, n); });
            const std::vector<float> now[3] = {mix.get(), inj.get(), out.get()};
            const auto im = q8.get();
            if (n == T) { for (int i = 0; i < 3; ++i) all[i] = now[i]; images = im; }
            const size_t len[3] = {(size_t) n * N, injections ? (size_t) n * HC : 0, apply ? (size_t) n * D : 0};
            for (int i = 0; i < 3; ++i) {
                size_t past = 0;
                for (size_t v = len[i]; v < now[i].size(); ++v) { uint32_t u; std::memcpy(&u, &now[i][v], 4); past += u != 0xA5A5A5A5u; }
                if (differ(now[i], all[i], len[i])) fail("hc read, Q8_0: a token differs at T = " + std::to_string(n));
                if (past) fail("hc read, Q8_0: wrote past the window");
            }
            const size_t used = image ? (size_t) n * (N / 32) * 36 : 0;
            if (differ(im, images, used)) fail("hc read, Q8_0: an image differs at T = " + std::to_string(n));
            for (size_t v = used; v < im.size(); ++v) if (im[v] != 0xA5) { fail("hc read, Q8_0: an image was written past the window"); break; }
        }
        if (image) {
            mix.put(all[0]);
            k::native_quantize_q8_1(mix.p(), q8w.p(), N, T, g_st); sync();
            if (differ(images, q8w.get(), q8.n)) fail("hc read, Q8_0: the q8_1 images are not the quantizer's");
        }
    }
    injections = true;
    args(a, true, false);
    read(true, a, T); sync();
    const auto m = mix.get(), j = inj.get(), r = out.get();
    {   // in the window the written residual replaces the one that was read
        Buf<float> own(in.R);
        for (int t = 0; t < T; ++t) { a[t].R = own.at((size_t) t * D, D); a[t].R_out = own.at((size_t) t * D, D); }
        mix.fill(); inj.fill();
        replay([&] { read(true, a, T); });
        if (differ(m, mix.get(), m.size()) || differ(j, inj.get(), j.size()) || differ(r, own.get(), r.size())) fail("hc read, Q8_0: in place differs");
        own.guards("hc read in place");
    }
    {   // the control: one weight of w_up
        auto w = du.get();
        w[(size_t) (N + 5) * RU + 9] ^= 1;
        du.put(w); args(a, true, false);
        read(true, a, T); sync();
        const size_t d = differ(m, mix.get(), m.size());
        if (d < 1 || d > (size_t) T) fail("hc read, Q8_0: the control saw " + std::to_string(d));
    }
    for (const Buf<float>* b : {&out, &xn, &inj, &mix, &lo, &rs}) b->guards("hc read, Q8_0");
    q8.guards("hc read's images");
    repeat(pd, dd.get()); repeat(pu, du.get()); repeat(pi, di.get());
    for (const bool image : {true, false}) {
        std::printf("%-22s us old/new:", image ? "hc read, Q8_0, image" : "hc read, Q8_0, none");
        for (int n : {1, 2, 3, 4, 5, 6, 8}) {
            auto one = [&](int i, bool now) {
                k::FusedGrArgs b[T];
                args(b, true, image);
                for (auto& x : b) { x.q8_down = pd.at((i % L) * LR * RD, LR * RD); x.q8_up = pu.at((i % L) * D * RU, D * RU); x.q8_inject = pi.at((i % L) * HC * RD, HC * RD); }
                read(now, b, n);
            };
            const auto [a, b] = turns(96, [&](int i) { one(i, false); }, [&](int i) { one(i, true); });
            std::printf("  T%d %.1f/%.1f", n, a, b);
        }
        std::printf("\n");
    }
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
