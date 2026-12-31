// dec_parity's checks of the decode window's attention: the prepare launch, the block scores, the top-k and the gated merge, each against
// the launches it replaces, bit for bit.
#include "dec_parity.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/dec_products.hpp"
#include "strata/kernels/dec_select.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/verify_kernels.hpp"

namespace k = strata::kernels;
using namespace dt;
namespace strata::kernels {   // dec_before.cu, dec_before_select.cu
void before_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in, int64_t n_out, int n_tok, void* stream);
void before_select_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                          void* stream, int64_t active_blocks);
void before_select_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks);
}

namespace {
constexpr int HD = 256, ID = 128, PAGE = 4;
constexpr float EPS = 1e-6f;
template <typename T>
void same(const Buf<T>& a, const Buf<T>& b, size_t n, const std::string& what) {
    const auto x = a.get(), y = b.get();
    const size_t d = differ(x, y, n);
    if (d) {
        size_t i = 0;
        while (std::memcmp(&x[i], &y[i], sizeof(T)) == 0) ++i;
        fail(what + ": " + std::to_string(d) + " of " + std::to_string(n) + " values differ, the first at " + std::to_string(i));
    }
}
/// a layer's state: both sides start from the same one
struct Setup {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int NH = (int) s.n_head, NKV = (int) s.n_head_kv, IQ = (int) s.idx_n_head;
    Buf<float> qn{norms(HD)}, kn{norms(HD)}, qin{norms(ID)}, kin{norms(ID)};
    static std::vector<float> norms(int n) { std::vector<float> v(n); for (auto& x : v) x = 0.6f + (g_rng() % 1000) * 0.001f; return v; }
};

std::vector<int32_t> select_host(const float* sc, int n_kv, int width) {
    std::vector<int> cell(n_kv);
    for (int i = 0; i < n_kv; ++i) cell[i] = i;
    auto key = [&](int c) { const float v = sc[c / 4] + 0.0f; return v == v ? (double) v : -1e300; };
    if (n_kv > width) {
        std::stable_sort(cell.begin(), cell.end(), [&](int a, int b) { return key(a) > key(b); });   // ties: the lowest cell first
        cell.resize(width);
        std::sort(cell.begin(), cell.end());
    }
    return {cell.begin(), cell.end()};
}

void selection(const Setup& u) {
    const int64_t max_cells = 262144, max_blocks = max_cells / 4 + 2, cap = k::qsa_selection_width(k::kTopkMaxCells, u.s);
    const int T = 8;
    Buf<float> pooled(rows((size_t) (max_blocks + 1) * ID, 0.7f)), dead(rows(ID, 0.7f)), qi(rows((size_t) T * u.IQ * ID, 0.7f)), s0((size_t) T * max_blocks), s1((size_t) T * max_blocks);
    Buf<int32_t> i0((size_t) T * cap), i1((size_t) T * cap), steps((size_t) T * k::kStepCount);
    auto fill = [&](int n_kv) {   // query t sees n_kv + t cells
        std::vector<int32_t> st(steps.n);
        for (int t = 0; t < T; ++t) k::qsa_step_fill(st.data() + t * k::kStepCount, n_kv + t - 1, u.s);
        // the last block any query scores: its key and its score lie in the buffers
        pooled.at((size_t) st[(T - 1) * k::kStepCount + k::kStepNBid] * ID, ID);
        if (st[(T - 1) * k::kStepCount + k::kStepNBid] >= max_blocks) std::_Exit(3);
        steps.put(st);
        return st;
    };
    for (int n_kv : {1, 4, 7, 2040, 2049, 2052, 4095, 8192, 27001, 110000, 135165, 200001, 262137}) {
        const auto st = fill(n_kv);
        for (int n = 1; n <= T; ++n) {
            s0.fill(); s1.fill(); i0.fill(); i1.fill();
            k::before_select_scores(pooled.p(), dead.p(), qi.p(), steps.p(), n, max_blocks, u.s, s0.p(), g_st, -1);
            k::before_select_topk(s0.p(), steps.p(), n, max_blocks, cap, u.s, i0.p(), g_st, -1);
            replay([&] {
                if (!k::dec_block_scores(pooled.p(), dead.p(), qi.p(), steps.p(), n, max_blocks, s1.p(), g_st) || !k::dec_block_topk(s1.p(), steps.p(), n, max_blocks, cap, i1.p(), g_st)) fail("selection: not launched");
            });
            const std::string at = "selection, " + std::to_string(n_kv) + " cells, " + std::to_string(n) + " queries, ";
            same(s0, s1, s0.n, at + "scores");
            same(i0, i1, i0.n, at + "ids");
            if (g_fail > 8) return;
        }
    }
    // the top-k alone, on scores made to be difficult
    for (int kind = 0; kind < 6; ++kind)
        for (int n_kv : {2052, 9001, 110002, 262137}) {
            const auto st = fill(n_kv);
            std::vector<float> sc((size_t) T * max_blocks);
            for (size_t i = 0; i < sc.size(); ++i) {
                const uint32_t r = g_rng();
                sc[i] = kind == 0 ? 0.0f : kind == 1 ? (float) (r % 5) : kind == 2 ? (r % 50 ? 0.0f : (float) (r % 977) * 0.01f) : kind == 3 ? std::ldexp(1.0f + (r & 0xffff) / 65536.0f, (int) (r >> 16) % 60 - 30)
                      : kind == 4 ? 1.0f + (r % 300) * 1.1920929e-7f : (r % 3 == 0 ? -0.0f : r % 3 == 1 ? -(float) (r % 100) : (r % 4001 == 2 ? NAN : 0.0f));
            }
            for (int t = 0; t < T; ++t) if (kind != 5 && (n_kv + t) % 4) sc[(size_t) t * max_blocks + st[t * k::kStepCount + k::kStepNBid]] += 1e9f;
            s1.put(sc); i1.fill(); sync();
            k::dec_block_topk(s1.p(), steps.p(), T, max_blocks, cap, i1.p(), g_st); sync();
            const auto got = i1.get();
            for (int t = 0; t < T; ++t) {
                const auto want = select_host(sc.data() + (size_t) t * max_blocks, n_kv + t, st[t * k::kStepCount + k::kStepWidth]);
                if (std::memcmp(want.data(), got.data() + (size_t) t * cap, want.size() * 4)) fail("top-k, kind " + std::to_string(kind) + ", " + std::to_string(n_kv + t) + " cells: other ids than the host's sort");
            }
        }
    {   // the control: one more score above the others is seen
        const auto st = fill(110000);
        auto sc = s1.get();
        for (size_t i = 0; i < sc.size(); ++i) sc[i] = (float) (g_rng() % 1000);
        const auto a = select_host(sc.data(), 110000, st[k::kStepWidth]);
        sc[a[0] / 4 + 1 == a[4] / 4 ? 27000 : a[0] / 4 + 1] = 5000.0f;
        s1.put(sc); k::dec_block_topk(s1.p(), steps.p(), 1, max_blocks, cap, i1.p(), g_st); sync();
        if (!std::memcmp(a.data(), i1.get().data(), a.size() * 4)) fail("top-k: the control saw nothing");
    }
    s1.guards("scores"); i1.guards("ids");
    std::printf("selection              scores the same bits, ids the same%s\n", g_fail ? "  (FAILED)" : "");
    for (int n_kv : {8192, 110000, 262137}) {
        fill(n_kv);
        std::printf("  %6d cells  us old/new:", n_kv);
        for (int n : {1, 2, 4, 6, 8}) {
            const double a = micros(16, [&](int) { k::before_select_scores(pooled.p(), dead.p(), qi.p(), steps.p(), n, max_blocks, u.s, s0.p(), g_st, -1); });
            const double b = micros(16, [&](int) { k::dec_block_scores(pooled.p(), dead.p(), qi.p(), steps.p(), n, max_blocks, s1.p(), g_st); });
            const double c = micros(16, [&](int) { k::before_select_topk(s0.p(), steps.p(), n, max_blocks, cap, u.s, i0.p(), g_st, -1); });
            const double d = micros(16, [&](int) { k::dec_block_topk(s1.p(), steps.p(), n, max_blocks, cap, i1.p(), g_st); });
            std::printf("  T%d scores %.1f/%.1f ids %.1f/%.1f", n, a, b, c, d);
        }
        std::printf("\n");
    }
}
}  // namespace

void selection_checks() { const Setup u; selection(u); }
