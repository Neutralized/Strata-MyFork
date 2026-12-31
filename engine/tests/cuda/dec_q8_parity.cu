// dec_parity's checks of the decode window's joined launches with Q8_0 matrices: F32 activations (q8_products.hpp) against the launches with
// int8 activations that they replace.
#include "dec_parity.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dec_products.hpp"
#include "strata/kernels/dec_recurrent.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/q8_products.hpp"
#include "strata/kernels/verify_kernels.hpp"

namespace k = strata::kernels;
using namespace dt;

namespace {
constexpr auto& G = strata::core::kCompiledGeometry;
constexpr int N = (int) G.n_embd;

template <typename X>
void q8_ref(const std::vector<uint8_t>& w, const std::vector<X>& x, int n_in, int n_out, int T, std::vector<double>& y) {
    const size_t RB = (size_t) n_in / 32 * 34;
    y.assign((size_t) T * n_out, 0.0);
    for (int r = 0; r < n_out; ++r)
        for (int b = 0; b < n_in / 32; ++b) {
            const uint8_t* p = &w[r * RB + (size_t) b * 34];
            uint16_t d;
            std::memcpy(&d, p, 2);
            const double s = half(d);
            for (int t = 0; t < T; ++t) {
                double a = 0;
                const X* xb = &x[(size_t) t * n_in + (size_t) b * 32];
                for (int i = 0; i < 32; ++i) a += (double) (int8_t) p[2 + i] * (double) xb[i];
                y[(size_t) t * n_out + r] += s * a;
            }
        }
}
/// matrices of one input in one launch
void group(const char* what, int K, const std::vector<int>& outs) {
    const int T = 8;
    const size_t RB = (size_t) K / 32 * 34, XB = (size_t) K / 32 * 36;
    size_t rows_all = 0;
    for (int o : outs) rows_all += o;
    {   // errors, over parts of the matrices
        const int R = 509;
        Buf<uint8_t> dw(R * RB), xq((size_t) T * XB);
        Buf<float> dx((size_t) T * K), y0((size_t) T * R), y1((size_t) T * R);
        for (int set = 0; set < 32; ++set) {
            const auto w = q8_weights(R, K);
            const auto x = rows((size_t) T * K, 1.0f);
            std::vector<double> ref;
            q8_ref(w, x, K, R, T, ref);
            dw.put(w); dx.put(x);
            k::native_quantize_q8_1(dx.p(), xq.p(), K, T, g_st);
            k::native_mmvq(8, dw.p(), xq.p(), y0.p(), K, R, T, g_st);
            k::Q8Part p;
            p.w = dw.p(); p.x = dx.p(); p.ldx = K; p.y = y1.p(); p.ldy = R; p.n_out = R; p.T = T;
            k::q8_products(&p, 1, K, g_st);
            sync();
            line(what, err(y0.get(), ref, ref.size()), err(y1.get(), ref, ref.size()));
        }
        dw.guards(what); y1.guards(what); xq.guards(what);
    }
    const auto w = q8_weights(rows_all, K);
    Buf<uint8_t> dw(w), xq((size_t) T * XB);
    Buf<float> dx(rows((size_t) T * K, 1.0f)), y((size_t) T * rows_all);
    // part i of n tokens: its rows of the weights, its T rows of results behind the parts before it
    auto parts = [&](k::Q8Part* p, const Buf<uint8_t>& from, size_t base, int n) {
        size_t row = 0;
        for (size_t i = 0; i < outs.size(); ++i) {
            p[i] = {};
            p[i].w = from.at(base + row * RB, (size_t) outs[i] * RB); p[i].x = dx.at(0, (size_t) n * K); p[i].ldx = K;
            p[i].y = y.at((size_t) T * row, (size_t) n * outs[i]); p[i].ldy = outs[i]; p[i].n_out = outs[i]; p[i].T = n;
            row += outs[i];
        }
    };
    k::Q8Part p[k::kQ8Parts];
    parts(p, dw, 0, T);
    y.fill();
    k::q8_products(p, (int) outs.size(), K, g_st);
    sync();
    const auto all = y.get();
    for (int n = 1; n <= T; ++n) {
        y.fill();
        parts(p, dw, 0, n);
        replay([&] { k::q8_products(p, (int) outs.size(), K, g_st); });
        const auto v = y.get();
        size_t row = 0, bad = 0;
        for (int o : outs) {
            for (size_t i = 0; i < (size_t) T * o; ++i) {
                uint32_t u;
                std::memcpy(&u, &v[(size_t) T * row + i], 4);
                bad += i < (size_t) n * o ? std::memcmp(&v[(size_t) T * row + i], &all[(size_t) T * row + i], 4) != 0 : u != 0xA5A5A5A5u;
            }
            row += o;
        }
        if (bad) fail(std::string(what) + ": T = " + std::to_string(n) + ": " + std::to_string(bad) + " values are not the window of 8's");
    }
    y.fill();
    parts(p, dw, 0, T);
    for (size_t i = 0; i < outs.size(); ++i) k::q8_products(&p[i], 1, K, g_st);
    sync();
    if (differ(y.get(), all, all.size())) fail(std::string(what) + ": a part alone differs");
    {   // the control: one weight of the last row
        auto w2 = w;
        w2[w2.size() - 7] ^= 1;
        dw.put(w2);
        k::q8_products(p, (int) outs.size(), K, g_st);
        sync();
        const size_t d = differ(y.get(), all, all.size());
        if (d < 1 || d > (size_t) T) fail(std::string(what) + ": the control saw " + std::to_string(d));
    }
    y.guards(what); dw.guards(what); dx.guards(what);
    const size_t copies = std::max<size_t>(3, ((size_t) 200 << 20) / w.size());
    Buf<uint8_t> pool(w.size() * copies);
    repeat(pool, w);
    std::printf("%-22s us old/new (%.0f MB):", what, (double) w.size() / 1e6);
    for (int n : {1, 2, 3, 4, 5, 6, 8}) {
        k::native_quantize_q8_1(dx.p(), xq.p(), K, n, g_st);
        sync();
        const auto [a, b] = turns(48, [&](int i) {
            k::Q8Part q[k::kQ8Parts];
            parts(q, pool, (i % copies) * w.size(), n);
            for (size_t j = 0; j < outs.size(); ++j) k::native_mmvq(8, q[j].w, xq.p(), q[j].y, K, outs[j], n, g_st);
        }, [&](int i) {
            k::Q8Part q[k::kQ8Parts];
            parts(q, pool, (i % copies) * w.size(), n);
            k::q8_products(q, (int) outs.size(), K, g_st);
        });
        std::printf("  T%d %.1f/%.1f", n, a, b);
    }
    std::printf("\n");
}

/// the recurrent block with Q8_0 projections: 6 launches (7 above 5 tokens) with int8 activations against 4
void recurrent_q8_time() {
    const int S = 128, HK = (int) G.ssm_k_heads, HV = (int) G.ssm_v_heads, C = S * (2 * HK + HV), ZV = S * HV, L = 5;
    const size_t SF = (size_t) S * HV * S, RI = (size_t) N / 32 * 34, RO = (size_t) ZV / 32 * 34;
    const auto one = q8_weights((size_t) C + ZV, N), oneo = q8_weights(N, ZV);
    Buf<uint8_t> wi(one.size() * L), wo(oneo.size() * L), xq((size_t) 8 * std::max(N, ZV) / 32 * 36);
    repeat(wi, one); repeat(wo, oneo);
    Buf<uint16_t> wa(weights((size_t) HV * N, 0.02f)), wb(weights((size_t) HV * N, 0.02f));
    Buf<float> st(rows((size_t) L * (SF + (size_t) C * 3), 0.05f)), x(rows((size_t) 8 * N, 1.0f)), qkv((size_t) 8 * C), h((size_t) 8 * C), z((size_t) 8 * ZV), y((size_t) 8 * ZV), bo((size_t) 8 * N),
        gate((size_t) 8 * HV), beta((size_t) 8 * HV), conv(rows((size_t) C * 4, 0.4f)), dt(rows(HV, 1.0f)), sa(std::vector<float>(HV, -0.05f)), gm(std::vector<float>(S, 1.0f));
    std::printf("%-22s us old/new:", "recurrent block, Q8_0");
    for (int T : {1, 2, 3, 4, 5, 6, 8}) {
        k::native_quantize_q8_1(x.p(), xq.p(), N, T, g_st);   // in the window the read before the block writes it
        sync();
        const auto [o, b] = turns(40, [&](int i) {
            const int l = i % L;
            float* s = st.at((size_t) l * (SF + (size_t) C * 3), SF + (size_t) C * 3);
            const uint8_t *w = wi.at((size_t) l * one.size(), one.size()), *w1 = wo.at((size_t) l * oneo.size(), N * RO);
            k::native_mmvq(8, w, xq.p(), qkv.p(), N, C, T, g_st);
            k::gdn_conv_l2_multi(s + SF, qkv.p(), conv.p(), h.p(), C, 2 * HK, 1e-6f, T, g_st, 0, false);
            k::gdn_ab_multi(x.p(), wa.p(), wb.p(), dt.p(), sa.p(), gate.p(), beta.p(), N, HV, T, g_st);
            k::native_mmvq(8, w + (size_t) C * RI, xq.p(), z.p(), N, ZV, T, g_st);
            k::gdn_step_norm_multi(s, h.p(), C, gate.p(), beta.p(), z.p(), gm.p(), 1e-6f, y.p(), HK, HV, T, nullptr, g_st, 0, T <= 5 ? (void*) xq.p() : nullptr);
            if (T > 5) k::native_quantize_q8_1(y.p(), xq.p(), ZV, T, g_st);
            k::native_mmvq(8, w1, xq.p(), bo.p(), ZV, N, T, g_st);
        }, [&](int i) {
            const int l = i % L;
            const float* s = st.at((size_t) l * (SF + (size_t) C * 3), SF + (size_t) C * 3);
            const uint8_t *w = wi.at((size_t) l * one.size(), one.size()), *w1 = wo.at((size_t) l * oneo.size(), N * RO);
            k::Q8Part q[2], out;
            q[0].w = w; q[0].y = qkv.p(); q[0].ldy = C; q[0].n_out = C;
            q[1].w = w + (size_t) C * RI; q[1].y = z.p(); q[1].ldy = ZV; q[1].n_out = ZV;
            for (auto& p : q) { p.x = x.p(); p.ldx = N; p.T = T; }
            k::q8_products(q, 2, N, g_st);
            k::DecPart p[2];
            p[0].w = wa.p(); p[0].out = k::kDecSoftplus; p[0].a = dt.p(); p[0].b = sa.p(); p[0].y = gate.p(); p[0].ldy = HV; p[0].n_out = HV;
            p[1].w = wb.p(); p[1].out = k::kDecSigmoid; p[1].y = beta.p(); p[1].ldy = HV; p[1].n_out = HV;
            k::dec_products(p, 2, x.p(), N, N, T, g_st);
            k::DecRecurrentArgs a;
            a.qkv = qkv.p(); a.conv = conv.p(); a.h = h.p(); a.gate = gate.p(); a.beta = beta.p(); a.z = z.p(); a.gamma = gm.p(); a.y = y.p(); a.h_k = HK; a.h_v = HV; a.eps = 1e-6f;
            k::DecRecurrent r;
            r.state = s; r.history = s + SF; r.n = T;
            if (!k::dec_recurrent(&r, 1, a, g_st)) fail("recurrent block: not launched");
            out.w = w1; out.x = y.p(); out.ldx = ZV; out.y = bo.p(); out.ldy = N; out.n_out = N; out.T = T;
            k::q8_products(&out, 1, ZV, g_st);
        });
        std::printf("  T%d %.1f/%.1f", T, o, b);
    }
    std::printf("\n");
    for (const Buf<float>* b : {&qkv, &h, &z, &y, &bo, &gate, &beta}) b->guards("recurrent block");
    xq.guards("recurrent block");
}
}  // namespace

void q8_recurrent_checks() {
    group("Q8_0 q + k + v", N, {12288, 512, 512});
    const int S = 128, C = S * (2 * (int) G.ssm_k_heads + (int) G.ssm_v_heads), ZV = S * (int) G.ssm_v_heads;
    if (!k::q8_products_ok(N) || !k::q8_products_ok(ZV)) { fail("q8_products lacks a width of this shape"); return; }
    group("Q8_0 out", ZV, {N});
    group("Q8_0 qkv + gate", N, {C, ZV});
    recurrent_q8_time();
}
