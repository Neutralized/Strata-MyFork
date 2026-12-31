// dec_parity's checks of the joined shared expert and recurrent block: each runs the launches it replaces on the same data.
#include "dec_parity.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/dec_products.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dec_recurrent.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"

namespace k = strata::kernels;
using namespace dt;
namespace strata::kernels {   // dec_before.cu
void before_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in, int64_t n_out, int n_tok, void* stream);
void before_shared(int n_tok, const float* x, const uint16_t* wg, const uint16_t* wu, const uint16_t* wd, const uint16_t* wi, float* gate, float* up, float* g,
                   float* out, int n_embd, int n_ff, void* stream);
}

namespace {
constexpr auto& G = strata::core::kCompiledGeometry;
template <typename T>
std::vector<T> head(const std::vector<T>& v, size_t n) { return {v.begin(), v.begin() + n}; }
void product_ref(const std::vector<uint16_t>& w, const std::vector<double>& x, int K, int N, int T, std::vector<double>& y) {
    y.assign((size_t) T * N, 0.0);
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < N; ++r) {
            double a = 0;
            for (int i = 0; i < K; ++i) a += (double) f32(w[(size_t) r * K + i]) * x[(size_t) t * K + i];
            y[(size_t) t * N + r] = a;
        }
}
double sig(double v) { return 1.0 / (1.0 + std::exp(-v)); }
}  // namespace

void shared_expert_checks() {
    const int N = (int) G.n_embd, F = (int) G.n_ff;
    if (!k::dec_products_ok(F)) return;
    k::shared_expert_set_native_bf16(true);
    const auto wg = weights((size_t) F * N, 0.03f), wu = weights((size_t) F * N, 0.03f), wd = weights((size_t) N * F, 0.03f), wi = weights(N, 0.02f);
    const auto x = rows((size_t) 8 * N, 1.0f);
    std::vector<double> xd(x.begin(), x.end()), g, u, s, ref;
    product_ref(wg, xd, N, F, 8, g); product_ref(wu, xd, N, F, 8, u); product_ref(wi, xd, N, 1, 8, s);
    for (size_t i = 0; i < g.size(); ++i) g[i] = g[i] * sig(g[i]) * u[i];
    product_ref(wd, g, F, N, 8, ref);
    for (int t = 0; t < 8; ++t) for (int i = 0; i < N; ++i) ref[(size_t) t * N + i] *= sig(s[t]);
    Buf<uint16_t> dg(wg), du(wu), dd(wd), di(wi);
    Buf<float> dx(x), gate((size_t) 8 * F), up((size_t) 8 * F), sg(8), o0((size_t) 8 * N), o1((size_t) 8 * N);
    Buf<uint8_t> scratch((size_t) 8 * N * 2);
    k::NativeSharedWeights nw;
    nw.gate_type = nw.up_type = nw.down_type = 30;
    nw.gate_data = dg.p(); nw.up_data = du.p(); nw.down_data = dd.p(); nw.q8_1 = scratch.p();
    auto now = [&](int T) { k::shared_expert_multi(T, dx.p(), nullptr, nw, di.p(), gate.p(), up.p(), sg.p(), o1.p(), N, F, g_st, nullptr, 0); };
    auto old = [&](int T) { k::before_shared(T, dx.p(), dg.p(), du.p(), dd.p(), di.p(), gate.p(), up.p(), sg.p(), o0.p(), N, F, g_st); };
    old(8); now(8); sync();
    const auto all = o1.get();
    line("shared expert", err(o0.get(), ref, ref.size()), err(all, ref, ref.size()));
    for (int T = 1; T <= 8; ++T) {
        o1.fill();
        replay([&] { now(T); });
        const auto a = o1.get();
        if (differ(a, all, (size_t) T * N)) fail("shared expert: a token differs at T = " + std::to_string(T));
        uint32_t v = 0;
        if (T < 8) { std::memcpy(&v, &a[(size_t) T * N], 4); if (v != 0xA5A5A5A5u) fail("shared expert: a row past the window was written"); }
    }
    gate.guards("shared gate"); sg.guards("shared scalar"); o1.guards("shared result");
    std::printf("%-22s us old/new:", "");
    for (int T : {1, 2, 4, 5, 6, 8}) std::printf("  T%d %.1f/%.1f", T, micros(64, [&](int) { old(T); }), micros(64, [&](int) { now(T); }));
    std::printf("\n");
}

void recurrent_checks() {
    const int S = 128, HK = (int) G.ssm_k_heads, HV = (int) G.ssm_v_heads, C = S * (2 * HK + HV), ZV = S * HV, MT = 16;
    const float EPS = 1e-6f;
    const size_t SF = (size_t) S * HV * S;   // the state's values; the history follows it, as in the session
    // one more state for the groups
    auto make = [&](std::vector<float>& s) {
        s = rows(SF + (size_t) C * 3, 0.05f);
        std::normal_distribution<float> d(0.0f, 1.0f);
        for (size_t i = SF; i < s.size(); ++i) s[i] = d(g_rng);
    };
    std::vector<float> s0, s1;
    make(s0); make(s1);
    const auto qkv = rows((size_t) MT * C, 1.0f), conv = rows((size_t) C * 4, 0.4f), z = rows((size_t) MT * ZV, 1.0f);
    std::vector<float> gamma(S), gate((size_t) MT * HV), beta((size_t) MT * HV);
    std::uniform_real_distribution<float> un(0.0f, 1.0f);
    for (auto& v : gamma) v = 0.5f + un(g_rng);
    for (auto& v : gate) v = -0.2f * un(g_rng);
    for (auto& v : beta) v = un(g_rng);
    // the block in doubles: outputs of all rows from state s
    auto reference = [&](const std::vector<float>& s, int first, int n) {
        std::vector<double> y((size_t) n * ZV), h((size_t) n * C), st(SF);
        for (int c = 0; c < C; ++c)
            for (int t = 0; t < n; ++t) {
                double a = 0;
                for (int j = 0; j < 4; ++j) {
                    const int src = t + j;
                    a += (double) conv[(size_t) c * 4 + j] * (src < 3 ? s[SF + (size_t) c * 3 + src] : qkv[(size_t) (first + src - 3) * C + c]);
                }
                h[(size_t) t * C + c] = a * sig(a);
            }
        for (int t = 0; t < n; ++t)
            for (int b = 0; b < 2 * HK; ++b) {
                double ss = 0;
                for (int j = 0; j < S; ++j) ss += h[(size_t) t * C + b * S + j] * h[(size_t) t * C + b * S + j];
                for (int j = 0; j < S; ++j) h[(size_t) t * C + b * S + j] /= std::sqrt(ss + (double) EPS);
            }
        for (size_t i = 0; i < SF; ++i) st[i] = s[i];
        for (int hd = 0; hd < HV; ++hd) {
            const int qh = STRATA_GDN_QH(hd, HK, HV);
            for (int t = 0; t < n; ++t) {
                const double *q = &h[(size_t) t * C + qh * S], *kk = &h[(size_t) t * C + (HK + qh) * S], *v = &h[(size_t) t * C + (2 * HK + hd) * S];
                const double g = std::exp((double) gate[(size_t) (first + t) * HV + hd]), be = beta[(size_t) (first + t) * HV + hd];
                double ss = 0;
                std::vector<double> o(S);
                for (int j = 0; j < S; ++j) {
                    double kv = 0;
                    for (int r = 0; r < S; ++r) kv += st[((size_t) r * HV + hd) * S + j] * kk[r];
                    const double d = (v[j] - g * kv) * be;
                    double a = 0;
                    for (int r = 0; r < S; ++r) { double& x = st[((size_t) r * HV + hd) * S + j]; x = g * x + kk[r] * d; a += x * q[r]; }
                    o[j] = a / std::sqrt((double) S);
                    ss += o[j] * o[j];
                }
                for (int j = 0; j < S; ++j)
                    y[(size_t) t * ZV + hd * S + j] = o[j] / std::sqrt(ss / S + (double) EPS) * gamma[j] * sig(z[(size_t) (first + t) * ZV + hd * S + j]);
            }
        }
        return y;
    };
    Buf<float> d0(s0), d1(s1), dq(qkv), dc(conv), dz(z), dg(gate), db(beta), dm(gamma), h0((size_t) MT * C), h1((size_t) MT * C), y0((size_t) MT * ZV), y1((size_t) MT * ZV);
    Buf<int32_t> keep(1);
    k::DecRecurrentArgs a;
    a.qkv = dq.p(); a.conv = dc.p(); a.h = h1.p(); a.gate = dg.p(); a.beta = db.p(); a.z = dz.p(); a.gamma = dm.p(); a.y = y1.p(); a.h_k = HK; a.h_v = HV; a.eps = EPS;
    auto group = [&](const Buf<float>& s, int first, int n) {
        k::DecRecurrent r;
        // the rows a launch reads and writes: [first, first + n) of every buffer, the whole state and history
        dq.at((size_t) (first + n - 1) * C, C); h1.at((size_t) (first + n - 1) * C, C); dz.at((size_t) (first + n - 1) * ZV, ZV); y1.at((size_t) (first + n - 1) * ZV, ZV);
        dg.at((size_t) (first + n - 1) * HV, HV); s.at(0, SF + (size_t) C * 3);
        r.state = s.p(); r.history = s.p() + SF; r.first = first; r.n = n;
        return r;
    };
    auto old = [&](const Buf<float>& s, int n, int begin) {
        k::gdn_conv_l2_multi(s.p() + SF, dq.p(), dc.p(), h0.p(), C, 2 * HK, EPS, n - begin, g_st, begin, false);
        k::gdn_step_norm_multi(s.p(), h0.p(), C, dg.p(), db.p(), dz.p(), dm.p(), EPS, y0.p(), HK, HV, n, nullptr, g_st, begin, nullptr);
    };
    auto now = [&](const std::vector<k::DecRecurrent>& r, int begin) {
        a.out_begin = begin;
        if (!k::dec_recurrent(r.data(), (int) r.size(), a, g_st)) fail("recurrence: not launched");
    };
    y1.fill(); h1.fill();
    now({group(d0, 0, 1)}, 0);   // the smallest first
    sync();
    old(d0, 8, 0); now({group(d0, 0, 8)}, 0);
    sync();
    const std::vector<double> ref = reference(s0, 0, 16);
    const auto all = y1.get(), hall = h1.get();
    std::vector<double> r8(ref.begin(), ref.begin() + (size_t) 8 * ZV);
    line("recurrence", err(y0.get(), r8, r8.size()), err(all, r8, r8.size()));
    {   // k and v of the commit
        const auto ho = h0.get();
        size_t d = 0;
        float m = 0;
        for (int t = 0; t < 8; ++t) for (int c = HK * S; c < C; ++c) { const size_t i = (size_t) t * C + c; d += std::memcmp(&ho[i], &hall[i], 4) != 0; m = std::max(m, std::fabs(ho[i] - hall[i])); }
        std::printf("%-22s k and v for the commit: %zu of %d differ from the old launch, at most %.1e\n", "", d, 8 * (C - HK * S), m);
        if (m > 1e-6f * 40) fail("recurrence: k / v");
    }
    for (int T = 1; T <= 8; ++T) {
        y1.fill(); h1.fill();
        replay([&] { now({group(d0, 0, T)}, 0); });
        const auto y = y1.get(), h = h1.get();
        if (differ(y, all, (size_t) T * ZV)) fail("recurrence: a token differs at T = " + std::to_string(T));
        for (int t = 0; t < T; ++t) if (std::memcmp(&h[(size_t) t * C + HK * S], &hall[(size_t) t * C + HK * S], (size_t) (C - HK * S) * 4)) fail("recurrence: k / v differ at T = " + std::to_string(T));
        uint32_t v; std::memcpy(&v, &y[(size_t) T * ZV], 4);
        if (v != 0xA5A5A5A5u) fail("recurrence: a row past the window was written");
    }
    // a window's second token group: rows [begin, n) behind the replayed ones, up to 16 rows
    y1.fill(); h1.fill();
    now({group(d0, 0, 8)}, 0); sync();
    now({group(d0, 0, 16)}, 8); sync();
    const auto y16 = y1.get(), h16 = h1.get();
    if (differ(y16, all, (size_t) 8 * ZV)) fail("recurrence: the second group changed the first one's rows");
    old(d0, 16, 8); sync();
    { const auto o = y0.get(); const std::vector<float> oo(o.begin() + (size_t) 8 * ZV, o.end()), nn(y16.begin() + (size_t) 8 * ZV, y16.end());
      const std::vector<double> rr(ref.begin() + (size_t) 8 * ZV, ref.end());
      line("recurrence, rows 8-15", err(oo, rr, rr.size()), err(nn, rr, rr.size())); }
    for (int b : {1, 3, 7}) {
        y1.fill();
        now({group(d0, 0, b)}, 0); now({group(d0, 0, 8)}, b); sync();
        if (differ(y1.get(), all, (size_t) 8 * ZV)) fail("recurrence: groups split at " + std::to_string(b) + " differ");
    }
    {   // several states, uneven rows
        std::vector<float> want((size_t) 8 * ZV), wh((size_t) 8 * C);
        const int f[4] = {0, 1, 4, 6}, c[4] = {1, 3, 2, 2};
        y1.fill(); h1.fill();
        for (int i = 0; i < 4; ++i) now({group(i & 1 ? d1 : d0, f[i], c[i])}, 0);
        sync();
        want = head(y1.get(), want.size()); wh = head(h1.get(), wh.size());
        y1.fill(); h1.fill();
        now({group(d0, f[0], c[0]), group(d1, f[1], c[1]), group(d0, f[2], c[2]), group(d1, f[3], c[3])}, 0);
        sync();
        if (differ(y1.get(), want, want.size()) || differ(h1.get(), wh, wh.size())) fail("recurrence: states in one launch differ from their own launches");
    }
    {   // a token after another in one window, against two windows with the commit between them
        Buf<float> live(s0);
        std::vector<float> chain;
        keep.put({1});
        for (int t = 0; t < 8; ++t) {
            k::DecRecurrent r;
            r.state = live.p(); r.history = live.p() + SF; r.first = t; r.n = 1;
            now({r}, 0);
            k::gdn_commit_layers(live.p(), 0, (int64_t) SF, dq.p() + (size_t) t * C, 0, h1.p() + (size_t) t * C, 0, dg.p() + (size_t) t * HV, db.p() + (size_t) t * HV, 0, C, HK, HV, 8, 1, keep.p(), g_st);
            sync();
        }
        const size_t d = differ(y1.get(), all, (size_t) 8 * ZV);
        std::printf("%-22s one window of 8 against 8 windows with commits: %zu of %d values differ\n", "", d, 8 * ZV);
        if (d) fail("recurrence: the commit's state is not the window's");
    }
    {   // the control: one state value changed
        auto s2 = s0;
        s2[(size_t) 5 * ZV + 7 * S + 11] *= 1.001f;
        Buf<float> d2(s2);
        now({group(d2, 0, 8)}, 0); sync();
        const size_t d = differ(y1.get(), all, (size_t) 8 * ZV);
        if (d == 0 || d > (size_t) 8 * S) fail("recurrence: the control saw " + std::to_string(d));
    }
    d0.guards("state"); h1.guards("h"); y1.guards("y"); dq.guards("qkv"); dz.guards("z");
    std::printf("%-22s us old/new:", "");
    for (int T : {1, 2, 4, 5, 6, 8}) {
        Buf<float>* s[2] = {&d0, &d1};
        const double o = micros(64, [&](int i) { old(*s[i & 1], T, 0); }), b = micros(64, [&](int i) { now({group(*s[i & 1], 0, T)}, 0); });
        std::printf("  T%d %.1f/%.1f", T, o, b);
    }
    std::printf("\n");
}

/// the router with its top 10 of 512: one launch against two, bit for bit
void route_checks() {
    const int N = (int) G.n_embd, NE = 512, K = 10, T = k::kDecRouteMaxT, L = 64;
    if (!k::dec_route_ok(N, G.n_expert, G.n_expert_used)) { std::printf("route                  not for this shape\n"); return; }
    Buf<uint32_t> count(1);
    count.fill(0);
    Buf<uint16_t> dw((size_t) L * NE * N);
    Buf<float> dx((size_t) L * T * N), l0((size_t) L * T * NE), l1((size_t) L * T * NE), w0((size_t) L * T * K), w1((size_t) L * T * K);
    Buf<int32_t> i0((size_t) L * T * K), i1((size_t) L * T * K);
    auto old = [&](int c, int n) {   // one token: moe_route's two launches
        if (n == 1) {
            k::bf16_gemv_fp32_mmvf(dx.at((size_t) c * T * N, N), dw.at((size_t) c * NE * N, (size_t) NE * N), l0.at((size_t) c * T * NE, NE), N, NE, g_st);
            k::native_router_top10(l0.p() + (size_t) c * T * NE, i0.at((size_t) c * T * K, K), w0.at((size_t) c * T * K, K), g_st);
            return;
        }
        k::bf16_gemv_fp32_mmvf_multi(dx.at((size_t) c * T * N, (size_t) n * N), N, dw.at((size_t) c * NE * N, (size_t) NE * N), l0.at((size_t) c * T * NE, (size_t) n * NE), NE, N, NE, n, g_st);
        k::native_router_top10_multi(l0.p() + (size_t) c * T * NE, i0.at((size_t) c * T * K, (size_t) n * K), w0.at((size_t) c * T * K, (size_t) n * K), n, g_st);
    };
    auto now = [&](int c, int n) {
        k::DecRoute a;
        a.w = dw.at((size_t) c * NE * N, (size_t) NE * N); a.x = dx.at((size_t) c * T * N, (size_t) n * N); a.ldx = N; a.logits = l1.at((size_t) c * T * NE, (size_t) n * NE);
        a.ids = i1.at((size_t) c * T * K, (size_t) n * K); a.weights = w1.at((size_t) c * T * K, (size_t) n * K); a.count = count.p();
        k::dec_route(a, N, n, g_st);
    };
    auto same = [&](const char* what, int n) {
        const size_t a = differ(l0.get(), l1.get(), l0.n), b = differ(i0.get(), i1.get(), i0.n), c = differ(w0.get(), w1.get(), w0.n);
        if (a || b || c) fail(std::string("route, ") + what + ", T = " + std::to_string(n) + ": " + std::to_string(a) + " logits, " + std::to_string(b) + " ids, " + std::to_string(c) + " weights differ");
        if (count.get()[0] != 0) fail("route: the counter is not 0 behind the launch");
    };
    auto clear = [&] { for (Buf<float>* b : {&l0, &l1, &w0, &w1}) b->fill(); i0.fill(); i1.fill(); };
    auto w = weights(dw.n, 0.02f);
    auto x = rows(dx.n, 1.0f);
    dw.put(w); dx.put(x);
    clear(); now(0, 1); sync(); old(0, 1); sync(); same("first launch", 1);
    size_t launches = 0;
    for (int round = 0; round < 3; ++round)
        for (int n = 1; n <= T; ++n) {   // L routers in a recorded graph, one behind the other: a block that counts too early would read rows not yet there
            clear();
            for (int c = 0; c < L; ++c) old(c, n);
            replay([&] { for (int c = 0; c < L; ++c) now(c, n); });
            same("random rows", n);
            launches += L;
        }
    // logits made by hand: x[t] picks column t of the weights
    std::fill(w.begin(), w.end(), (uint16_t) 0); std::fill(x.begin(), x.end(), 0.0f);
    for (int c = 0; c < L; ++c)
        for (int t = 0; t < T; ++t) {
            const int kind = (c + t) % 8;
            x[((size_t) c * T + t) * N + t] = kind == 6 ? INFINITY : kind == 7 ? NAN : 1.0f;
            for (int r = 0; r < NE; ++r) {
                const uint32_t q = g_rng();
                const float v = kind == 0 ? 0.0f : kind == 1 ? (float) (q % 5) : kind == 2 ? (float) (q % 3) * 40.0f - 40.0f : kind == 3 ? -(float) (q % 200) : kind == 4 ? (r == 300 ? 200.0f : -(float) (q % 7))
                              : kind == 5 ? 1.0f + (float) (q % 3) * 0.0078125f : (float) (q % 3) - 1.0f;
                w[((size_t) c * NE + r) * N + t] = bf16(v);
            }
        }
    dw.put(w); dx.put(x);
    for (int n : {1, T}) {
        clear();
        for (int c = 0; c < L; ++c) old(c, n);
        replay([&] { for (int c = 0; c < L; ++c) now(c, n); });
        same("ties, infinities and NaN", n);
        launches += L;
    }
    {   // the control: the expert of the first pick loses its logit
        const int e = i1.get()[1 * K];   // token 1 of router 0: kind 1
        w[(size_t) e * N + 1] = bf16(-1.0f);
        dw.put(w); now(0, T); sync();
        if (!differ(i0.get(), i1.get(), i0.n)) fail("route: the control saw nothing");
    }
    for (const Buf<float>* b : {&l1, &w1}) b->guards("route");
    i1.guards("route's ids"); count.guards("route's counter");
    std::printf("route                  %zu launches: the same logits, ids and weights as the two before%s\n", launches, g_fail ? "  (FAILED)" : "");
    std::printf("%-22s us old/new:", "");
    for (int n = 1; n <= T; ++n) {
        const auto [a, b] = turns(L, [&](int c) { old(c, n); }, [&](int c) { now(c, n); });
        std::printf("  T%d %.1f/%.1f", n, a, b);
    }
    std::printf("\n");
}

/// the whole block: 6 launches against 3
void recurrent_block_time() {
    const int S = 128, N = (int) G.n_embd, HK = (int) G.ssm_k_heads, HV = (int) G.ssm_v_heads, C = S * (2 * HK + HV), ZV = S * HV;
    const size_t SF = (size_t) S * HV * S;
    if (!k::dec_products_ok(ZV)) return;
    const int L = 6;   // layers: more weights than the caches hold
    Buf<uint16_t> wq(weights((size_t) L * C * N, 0.02f)), wz(weights((size_t) L * ZV * N, 0.02f)), wo(weights((size_t) L * N * ZV, 0.02f)), wa(weights((size_t) HV * N, 0.02f)), wb(weights((size_t) HV * N, 0.02f));
    Buf<float> st(rows((size_t) L * (SF + (size_t) C * 3), 0.05f)), x(rows((size_t) 8 * N, 1.0f)), qkv((size_t) 8 * C), h((size_t) 8 * C), z((size_t) 8 * ZV), y((size_t) 8 * ZV), bo((size_t) 8 * N),
        gate((size_t) 8 * HV), beta((size_t) 8 * HV), conv(rows((size_t) C * 4, 0.4f)), dt(rows(HV, 1.0f)), sa(std::vector<float>(HV, -0.05f)), gm(std::vector<float>(S, 1.0f));
    std::printf("%-22s us old/new:", "recurrent block");
    for (int T : {1, 2, 4, 5, 6, 8}) {
        const double o = micros(48, [&](int i) {
            const int l = i % L;
            const float* s = st.p() + (size_t) l * (SF + (size_t) C * 3);
            k::before_mmvf_multi(x.p(), N, wq.p() + (size_t) l * C * N, qkv.p(), C, N, C, T, g_st);
            k::gdn_conv_l2_multi(s + SF, qkv.p(), conv.p(), h.p(), C, 2 * HK, 1e-6f, T, g_st, 0, false);
            k::gdn_ab_multi(x.p(), wa.p(), wb.p(), dt.p(), sa.p(), gate.p(), beta.p(), N, HV, T, g_st);
            k::before_mmvf_multi(x.p(), N, wz.p() + (size_t) l * ZV * N, z.p(), ZV, N, ZV, T, g_st);
            k::gdn_step_norm_multi(const_cast<float*>(s), h.p(), C, gate.p(), beta.p(), z.p(), gm.p(), 1e-6f, y.p(), HK, HV, T, nullptr, g_st, 0, nullptr);
            k::before_mmvf_multi(y.p(), ZV, wo.p() + (size_t) l * N * ZV, bo.p(), N, ZV, N, T, g_st);
        });
        const double b = micros(48, [&](int i) {
            const int l = i % L;
            const float* s = st.p() + (size_t) l * (SF + (size_t) C * 3);
            k::DecPart p[4];
            p[0].w = wq.p() + (size_t) l * C * N; p[0].y = qkv.p(); p[0].ldy = C; p[0].n_out = C;
            p[1].w = wz.p() + (size_t) l * ZV * N; p[1].y = z.p(); p[1].ldy = ZV; p[1].n_out = ZV;
            p[2].w = wa.p(); p[2].out = k::kDecSoftplus; p[2].a = dt.p(); p[2].b = sa.p(); p[2].y = gate.p(); p[2].ldy = HV; p[2].n_out = HV;
            p[3].w = wb.p(); p[3].out = k::kDecSigmoid; p[3].y = beta.p(); p[3].ldy = HV; p[3].n_out = HV;
            k::dec_products(p, 4, x.p(), N, N, T, g_st);
            k::DecRecurrentArgs a;
            a.qkv = qkv.p(); a.conv = conv.p(); a.h = h.p(); a.gate = gate.p(); a.beta = beta.p(); a.z = z.p(); a.gamma = gm.p(); a.y = y.p(); a.h_k = HK; a.h_v = HV; a.eps = 1e-6f;
            k::DecRecurrent r;
            r.state = s; r.history = s + SF; r.n = T;
            k::dec_recurrent(&r, 1, a, g_st);
            k::DecPart out;
            out.w = wo.p() + (size_t) l * N * ZV; out.y = bo.p(); out.ldy = N; out.n_out = N;
            k::dec_products(&out, 1, y.p(), ZV, ZV, T, g_st);
        });
        std::printf("  T%d %.1f/%.1f", T, o, b);
    }
    std::printf("\n");
    // the gates of the joined launch against their own: errors against doubles
    {
        const auto xv = x.get(); const auto a = wa.get(), b = wb.get(); const auto dv = dt.get(), sv = sa.get();
        std::vector<double> xd(xv.begin(), xv.end()), ra, rb;
        product_ref(a, xd, N, HV, 8, ra); product_ref(b, xd, N, HV, 8, rb);
        for (int t = 0; t < 8; ++t) for (int r = 0; r < HV; ++r) { double& v = ra[(size_t) t * HV + r]; v = std::log1p(std::exp(v + dv[r])) * sv[r]; rb[(size_t) t * HV + r] = sig(rb[(size_t) t * HV + r]); }
        k::gdn_ab_multi(x.p(), wa.p(), wb.p(), dt.p(), sa.p(), gate.p(), beta.p(), N, HV, 8, g_st); sync();
        const Err a0 = err(gate.get(), ra, ra.size()), b0 = err(beta.get(), rb, rb.size());
        k::DecPart p[2];
        p[0].w = wa.p(); p[0].out = k::kDecSoftplus; p[0].a = dt.p(); p[0].b = sa.p(); p[0].y = gate.p(); p[0].ldy = HV; p[0].n_out = HV;
        p[1].w = wb.p(); p[1].out = k::kDecSigmoid; p[1].y = beta.p(); p[1].ldy = HV; p[1].n_out = HV;
        k::dec_products(p, 2, x.p(), N, N, 8, g_st); sync();
        line("gate", a0, err(gate.get(), ra, ra.size()), 1.1);   // 256 values: the comparison is that coarse
        line("beta", b0, err(beta.get(), rb, rb.size()), 1.1);
    }
}
