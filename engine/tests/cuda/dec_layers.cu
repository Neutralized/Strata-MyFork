// dec_parity's checks of the joined shared expert and recurrent block: each runs the launches it replaces on the same data.
#include "dec_parity.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/dec_products.hpp"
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
void line(const char* what, const Err& a, const Err& b, double slack = 1.01) {
    std::printf("%-22s error against doubles: old rms %.3e max %.2e | new rms %.3e max %.2e\n", what, a.rms, a.max, b.rms, b.max);
    if (b.rms > a.rms * slack) fail(std::string(what) + ": the error grew");
}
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
