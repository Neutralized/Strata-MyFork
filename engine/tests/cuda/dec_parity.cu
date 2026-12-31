// dec_parity - the decode window's joined kernels (dec_*.cu) against the ones they replace: errors against a double reference, a token's
// bits at every window width and from a recorded graph, guards around every buffer, microseconds a launch.  Synthetic data, no model.
// dec_parity [part]: all parts without an argument.
#include "dec_parity.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dec_products.hpp"

namespace strata::kernels {   // dec_before.cu
void before_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in, int64_t n_out, int n_tok, void* stream);
}
namespace k = strata::kernels;
using namespace dt;
void shared_expert_checks();   // dec_layers.cu
void recurrent_checks();
void recurrent_block_time();
void route_checks();
void prepare_checks();   // dec_attention_parity.cu
void selection_checks();
void attend_checks();
void hc_checks();   // dec_hc_parity.cu
void hc_q8_checks();
void head_checks();   // dec_head_parity.cu
void q8_recurrent_checks();   // dec_q8_parity.cu
void q8_shared_checks();

namespace {
constexpr auto& G = strata::core::kCompiledGeometry;

struct Shape { int k, n; const char* what; };

/// rms errors of both kernels over enough rows for the comparison to be more than noise (a small matrix: several sets of weights)
void product_error(const Shape& s) {
    const int K = s.k, N = s.n, sets = std::max(1, 4096 / N);
    double e0 = 0, e1 = 0, m0 = 0, m1 = 0;
    Buf<uint16_t> dw((size_t) N * K);
    Buf<float> dx((size_t) 8 * K), y0((size_t) 8 * N), y1((size_t) 8 * N);
    for (int c = 0; c < sets; ++c) {
        const auto w = weights((size_t) N * K, 0.02f);
        const auto x = rows((size_t) 8 * K, 1.0f);
        std::vector<double> ref((size_t) 8 * N);
        for (int t = 0; t < 8; ++t)
            for (int r = 0; r < N; ++r) {
                double a = 0;
                for (int i = 0; i < K; ++i) a += (double) f32(w[(size_t) r * K + i]) * x[(size_t) t * K + i];
                ref[(size_t) t * N + r] = a;
            }
        dw.put(w); dx.put(x);
        k::before_mmvf_multi(dx.p(), K, dw.p(), y0.p(), N, K, N, 8, g_st);
        k::bf16_gemv_fp32_mmvf_multi(dx.p(), K, dw.p(), y1.p(), N, K, N, 8, g_st);
        sync();
        const Err a = err(y0.get(), ref, ref.size()), b = err(y1.get(), ref, ref.size());
        e0 += a.rms * a.rms; e1 += b.rms * b.rms; m0 = std::max(m0, a.max); m1 = std::max(m1, b.max);
    }
    e0 = std::sqrt(e0 / sets); e1 = std::sqrt(e1 / sets);
    std::printf("%-22s %5d x %4d  error against doubles: old rms %.3e max %.2e | new rms %.3e max %.2e\n", s.what, N, K, e0, m0, e1, m1);
    if (e1 > e0 * 1.01) fail(std::string(s.what) + ": the error grew");
}

void product(const Shape& s) {
    product_error(s);
    const int K = s.k, N = s.n, ldx = K + 32, ldy = N + 3;
    const auto w = weights((size_t) N * K, 0.02f);
    const auto x = rows((size_t) 8 * ldx, 1.0f);
    Buf<uint16_t> dw(w);
    Buf<float> dx(x), y0((size_t) 8 * ldy), y1((size_t) 8 * ldy);
    auto packed = [&](const std::vector<float>& v, int T) {
        std::vector<float> o;
        for (int t = 0; t < T; ++t) o.insert(o.end(), v.begin() + (size_t) t * ldy, v.begin() + (size_t) t * ldy + N);
        return o;
    };
    std::vector<float> all;   // the window of 8
    for (int T = 1; T <= 8; ++T) {
        y1.fill();
        // what the launch touches: N rows of K weights, T rows of K values ldx apart, T rows of N results ldy apart
        dw.at(0, (size_t) N * K); dx.at((size_t) (T - 1) * ldx, K); y1.at((size_t) (T - 1) * ldy, N);
        k::bf16_gemv_fp32_mmvf_multi(dx.p(), ldx, dw.p(), y1.p(), ldy, K, N, T, g_st);
        sync();
        const auto full = y1.get(), g = packed(full, T);
        for (int t = 0; t < T; ++t)   // the space between two result rows stays as it was
            for (int j = N; j < ldy; ++j) { uint32_t u; std::memcpy(&u, &full[(size_t) t * ldy + j], 4); if (u != 0xA5A5A5A5u) fail("a gap was written"); }
        y1.fill();
        replay([&] { k::bf16_gemv_fp32_mmvf_multi(dx.p(), ldx, dw.p(), y1.p(), ldy, K, N, T, g_st); });
        if (differ(packed(y1.get(), T), g, g.size())) fail(std::string(s.what) + ": the recorded graph differs");
        if (T == 1) all = g;
        else if (differ(all, g, all.size())) fail(std::string(s.what) + ": a token differs at T = " + std::to_string(T));
        if (T > 1) all = g;
    }
    {   // the control: one weight changed by its last bit is seen in its row
        auto w2 = w;
        w2[(size_t) (N - 1) * K + K / 3] ^= 1;
        dw.put(w2); y1.fill();
        k::bf16_gemv_fp32_mmvf_multi(dx.p(), ldx, dw.p(), y1.p(), ldy, K, N, 8, g_st);
        sync();
        const size_t d = differ(packed(y1.get(), 8), all, all.size());
        if (d < 1 || d > 8) fail(std::string(s.what) + ": the control saw " + std::to_string(d) + " values");
    }
    dw.guards("weights"); dx.guards("activations"); y0.guards("old results"); y1.guards("results");
    // time, on weights the caches do not hold
    const size_t one = (size_t) N * K, copies = std::max<size_t>(2, std::min<size_t>(64, ((size_t) 128 << 20) / one));
    const auto wb = weights(one, 0.02f);
    Buf<uint16_t> pool(one * copies);
    for (size_t c = 0; c < copies; ++c) ck(cudaMemcpy(pool.at(c * one, one), wb.data(), one * 2, cudaMemcpyHostToDevice), "upload");
    std::printf("%-22s us old/new:", "");
    for (int T : {1, 2, 4, 5, 6, 8}) {
        const double a = micros(64, [&](int i) { k::before_mmvf_multi(dx.p(), ldx, pool.at((i % copies) * one, one), y0.p(), ldy, K, N, T, g_st); });
        const double b = micros(64, [&](int i) { k::bf16_gemv_fp32_mmvf_multi(dx.p(), ldx, pool.at((i % copies) * one, one), y1.p(), ldy, K, N, T, g_st); });
        std::printf("  T%d %.1f/%.1f", T, a, b);
    }
    std::printf("\n");
}

void products() {
    const int N = (int) G.n_embd;
    std::vector<Shape> s = {{N, 1, "one row"}, {N, 13, "a part of a block"}, {N, 64, "alpha + beta"}, {N, 256, "router"}, {N, 512, "shared gate"}};
    s.push_back({(int) G.n_ff, N, "shared down"});
    s.push_back({N, 2 * N, "z"});
    s.push_back({N == 2048 ? 4096 : 6144, N, "output projection"});
    s.push_back({N, 4 * N, "qkv"});
    for (const Shape& x : s) product(x);
}
}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32   // what the engine sets on these cards (arch_defaults.cpp): the kernels before the change read it
    _putenv_s("STRATA_MMVF_ROWS", "1"); _putenv_s("STRATA_TSUM", "1"); _putenv_s("STRATA_SMALL_UNR", "3");
    _putenv_s("STRATA_ATTN_LANECELL", "1"); _putenv_s("STRATA_ATTN_MERGE_V2", "1");
    _putenv_s("STRATA_HC_SPLIT", "2"); _putenv_s("STRATA_GR_Q32_G", "2"); _putenv_s("STRATA_GR_Q8_PFS", "1");
#else
    setenv("STRATA_MMVF_ROWS", "1", 1); setenv("STRATA_TSUM", "1", 1); setenv("STRATA_SMALL_UNR", "3", 1);
#endif
    if (!k::dec_products_ok(G.n_embd)) { std::printf("dec_parity: these kernels are not in this build\n"); return 77; }
    const std::string part = argc > 1 ? argv[1] : "";
    ck(cudaStreamCreateWithFlags(&g_st, cudaStreamNonBlocking), "stream");
    if (part.empty() || part == "products") products();
    constexpr int kSets = 64;
    for (int set = 0; set < kSets; ++set) {
        g_times = set == 0;
        if (part.empty() || part == "shared") shared_expert_checks();
        if (part.empty() || part == "recurrent") recurrent_checks();
    }
    g_times = true;
    if (part.empty() || part == "recurrent") recurrent_block_time();
    line_verdicts();
    if (part.empty() || part == "prepare") prepare_checks();
    if (part.empty() || part == "selection") selection_checks();
    if (part.empty() || part == "attend") attend_checks();
    if (part.empty() || part == "hc")
        for (int set = 0; set < 32; ++set) { g_times = set == 0; hc_checks(); }
    g_times = true;
    if (part.empty() || part == "head") head_checks();
    if (part.empty() || part == "hcq8") hc_q8_checks();
    if (part.empty() || part == "route") route_checks();
    if (part.empty() || part == "q8recurrent") q8_recurrent_checks();
    if (part.empty() || part == "q8shared") q8_shared_checks();
    line_verdicts();
    ck(cudaStreamDestroy(g_st), "destroy");
    std::printf("dec_parity: %s\n", g_fail == 0 ? "all passed" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
