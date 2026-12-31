// dec_parity's checks of the decode window's attention: the prepare launch, the block scores, the top-k and the gated merge, each against
// the launches it replaces, bit for bit.
#include "dec_parity.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/dec_attention.hpp"
#include "strata/kernels/dec_products.hpp"
#include "strata/kernels/dec_select.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/q8_products.hpp"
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
struct Side {
    Buf<float> qfull, q, qi, kc, vc, raw, tail, dead, pooled, snap;
    Buf<int32_t> block_pos;
    Buf<uint16_t> kp, vp;
    uint16_t *hk = nullptr, *hv = nullptr, *dk = nullptr, *dv = nullptr;   // the host's copy: its addresses for the CPU and for the card
    // an int8 K/V in the same memory: the codes, one byte a value, then the scales
    k::KvHostPools host_copy(bool int8) const {
        k::KvHostPools h;
        if (!host) return h;
        if (!int8) { h.k_pool = dk; h.v_pool = dv; return h; }
        h.k_q = (int8_t*) dk; h.v_q = (int8_t*) dv; h.k_scale = dk + host / 2; h.v_scale = dv + host / 2;
        return h;
    }
    size_t host = 0;
    Side(int T, int NH, int NKV, int IQ, size_t rows, size_t pool, size_t host_values)
        : qfull((size_t) T * NH * 2 * HD), q((size_t) T * NH * HD), qi((size_t) T * IQ * ID), kc((size_t) T * NKV * HD), vc((size_t) T * NKV * HD), raw((size_t) T * ID), tail(3 * ID), dead(ID),
          pooled(rows * ID), snap(3 * ID), block_pos(1), kp(pool), vp(pool), host(host_values) {
        if (host) {
            ck(cudaHostAlloc((void**) &hk, host * 2, cudaHostAllocMapped), "host"); ck(cudaHostAlloc((void**) &hv, host * 2, cudaHostAllocMapped), "host");
            ck(cudaHostGetDevicePointer((void**) &dk, hk, 0), "host address"); ck(cudaHostGetDevicePointer((void**) &dv, hv, 0), "host address");
            std::memset(hk, 0x5A, host * 2); std::memset(hv, 0x5A, host * 2);
        }
    }
    ~Side() { if (hk) cudaFreeHost(hk); if (hv) cudaFreeHost(hv); }
};

struct Setup {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int NH = (int) s.n_head, NKV = (int) s.n_head_kv, IQ = (int) s.idx_n_head;
    Buf<float> qn{norms(HD)}, kn{norms(HD)}, qin{norms(ID)}, kin{norms(ID)};
    static std::vector<float> norms(int n) { std::vector<float> v(n); for (auto& x : v) x = 0.6f + (g_rng() % 1000) * 0.001f; return v; }
};

void prepare(const Setup& u, int64_t max_cells, bool host, const std::vector<int>& starts, bool int8 = false) {
    const int T = 8;
    const int64_t pages = max_cells / PAGE;
    const size_t rows_n = (size_t) (max_cells / 4 + 2), slots = 16, page_values = (size_t) u.NKV * PAGE * HD;
    Side a(T, u.NH, u.NKV, u.IQ, rows_n, slots * page_values, host ? (size_t) pages * page_values : 0), b(T, u.NH, u.NKV, u.IQ, rows_n, slots * page_values, host ? (size_t) pages * page_values : 0);
    const auto qf = rows((size_t) T * u.NH * 2 * HD, 2.0f), qi = rows((size_t) T * u.IQ * ID, 2.0f), kc = rows((size_t) T * u.NKV * HD, 2.0f), vc = rows((size_t) T * u.NKV * HD, 1.0f),
               raw = rows((size_t) T * ID, 3.0f), tl = rows(3 * ID, 3.0f), dd = rows(ID, 1.0f);
    Buf<int32_t> table((size_t) pages), steps((size_t) T * k::kStepCount), pos_q((size_t) T * u.NH), pos_k((size_t) T * u.NKV), pos_i((size_t) T * u.IQ);
    size_t launches = 0;
    for (const int p0 : starts)
        for (int n = 1; n <= T; ++n) {
            if ((int64_t) p0 + n > max_cells) continue;
            std::vector<int32_t> tb((size_t) pages, -1), st((size_t) T * k::kStepCount), pq(pos_q.n), pk(pos_k.n), pi(pos_i.n);
            // the pages of these cells: some in the pool, in another order, one not resident
            for (int t = 0; t < n; ++t) {
                const int page = (p0 + t) / PAGE;
                if (page % 3 != 2) tb[page] = (page * 7 + 3) % (int) slots;
            }
            for (int t = 0; t < T; ++t) {
                k::qsa_step_fill(st.data() + t * k::kStepCount, p0 + t, u.s);
                for (int h = 0; h < u.NH; ++h) pq[t * u.NH + h] = p0 + t;
                for (int h = 0; h < u.NKV; ++h) pk[t * u.NKV + h] = p0 + t;
                for (int h = 0; h < u.IQ; ++h) pi[t * u.IQ + h] = p0 + t;
            }
            // the last cell's block and the spare behind it lie in the pooled keys; its page in the table and in the host's copy
            a.pooled.at((size_t) ((p0 + n - 1) / 4 + 1) * ID, ID); table.at((p0 + n - 1) / PAGE, 1);
            if (host && ((size_t) (p0 + n - 1) / PAGE + 1) * page_values > a.host) std::_Exit(3);
            table.put(tb); steps.put(st); pos_q.put(pq); pos_k.put(pk); pos_i.put(pi);
            for (Side* x : {&a, &b}) {
                x->q.fill(); x->pooled.fill(0); x->snap.fill(); x->block_pos.fill(0); x->kp.fill(); x->vp.fill();
                x->qfull.put(qf); x->qi.put(qi); x->kc.put(kc); x->vc.put(vc); x->raw.put(raw); x->tail.put(tl); x->dead.put(dd);
            }
            const k::KvHostPools ha = a.host_copy(int8), hb = b.host_copy(int8);
            const auto scaling = k::rope_scaling();
            {   // the launches before
                k::native_qsa_rms_norm_weighted(a.kc.p(), u.kn.p(), a.kc.p(), HD, n * u.NKV, EPS, g_st);
                k::native_rope_apply(a.kc.p(), a.kc.p(), n * u.NKV, HD, 64, scaling, pos_k.p(), g_st);
                k::copy_from_mapped(a.snap.p(), a.tail.p(), 3 * ID, g_st);
                if (int8)
                    k::kv_append_q8_steps((int8_t*) a.kp.p(), (int8_t*) a.vp.p(), a.kp.p() + a.kp.n / 2, a.vp.p() + a.vp.n / 2, table.p(), steps.p(), k::kStepCount, a.kc.p(), a.vc.p(),
                                          u.NKV * HD, n, u.s, g_st, &ha);
                else k::kv_append_steps(a.kp.p(), a.vp.p(), table.p(), steps.p(), k::kStepCount, a.kc.p(), a.vc.p(), u.NKV * HD, n, u.s, g_st, &ha);
                const k::QsaIndexerBuffers ib{a.tail.p(), a.dead.p(), a.pooled.p(), a.block_pos.p()};
                k::native_qsa_indexer_append_steps(a.raw.p(), steps.p() + k::kStepPos, k::kStepCount, n, 0, u.kin.p(), EPS, ib, u.s, max_cells, scaling, g_st);
                k::copy_rows_strided(a.q.p(), a.qfull.p(), (int64_t) n * u.NH, HD, 2 * HD, g_st);
                k::native_qsa_rms_norm_weighted(a.q.p(), u.qn.p(), a.q.p(), HD, n * u.NH, EPS, g_st);
                k::native_rope_apply(a.q.p(), a.q.p(), n * u.NH, HD, 64, scaling, pos_q.p(), g_st);
                k::native_qsa_rms_norm_weighted(a.qi.p(), u.qin.p(), a.qi.p(), ID, n * u.IQ, EPS, g_st);
                k::native_rope_apply(a.qi.p(), a.qi.p(), n * u.IQ, ID, 64, scaling, pos_i.p(), g_st);
            }
            k::DecAttnPrepare p;
            p.q_full = b.qfull.p(); p.q_norm = u.qn.p(); p.q = b.q.p(); p.qi = b.qi.p(); p.qi_norm = u.qin.p(); p.k = b.kc.p(); p.k_norm = u.kn.p(); p.v = b.vc.p();
            if (int8) { p.k_q = (int8_t*) b.kp.p(); p.v_q = (int8_t*) b.vp.p(); p.k_scale = b.kp.p() + b.kp.n / 2; p.v_scale = b.vp.p() + b.vp.n / 2; }
            else { p.k_pool = b.kp.p(); p.v_pool = b.vp.p(); }
            p.page_table = table.p(); p.host = hb; p.key = b.raw.p(); p.key_norm = u.kin.p();
            p.indexer = {b.tail.p(), b.dead.p(), b.pooled.p(), b.block_pos.p()}; p.tail_copy = b.snap.p(); p.steps = steps.p(); p.max_cells = max_cells;
            replay([&] { if (!k::dec_attn_prepare(p, n, EPS, u.s, scaling, g_st)) fail("prepare: not launched"); });
            const std::string at = std::string(int8 ? "int8 " : "") + "prepare, cell " + std::to_string(p0) + ", " + std::to_string(n) + " rows, ";
            same(a.q, b.q, a.q.n, at + "queries"); same(a.qi, b.qi, a.qi.n, at + "indexer queries"); same(a.tail, b.tail, a.tail.n, at + "tail"); same(a.dead, b.dead, a.dead.n, at + "spare");
            same(a.pooled, b.pooled, a.pooled.n, at + "pooled keys"); same(a.snap, b.snap, a.snap.n, at + "tail's copy"); same(a.block_pos, b.block_pos, 1, at + "block position");
            same(a.kp, b.kp, a.kp.n, at + "K"); same(a.vp, b.vp, a.vp.n, at + "V");
            if (host && (std::memcmp(a.hk, b.hk, a.host * 2) || std::memcmp(a.hv, b.hv, a.host * 2))) fail(at + "the host's copy");
            if (++launches == 1) {   // the control: one value of V with the other sign is seen in V alone, in the card's pool and in the host's copy
                auto v = vc;
                size_t i = 0;
                for (size_t d = 1; d < 64; ++d) if (std::fabs(v[d]) > std::fabs(v[i])) i = d;   // the largest of its scale's 64: the scale stays
                v[i] = -v[i];
                b.vc.put(v);
                if (!k::dec_attn_prepare(p, n, EPS, u.s, scaling, g_st)) fail("prepare: not launched");
                sync();
                const size_t dv = differ(a.vp.get(), b.vp.get(), b.vp.n), dk = differ(a.kp.get(), b.kp.get(), b.kp.n);
                size_t hv = 0, hk = 0;
                for (size_t c = 0; host && c < a.host; ++c) { hv += a.hv[c] != b.hv[c]; hk += a.hk[c] != b.hk[c]; }
                if (dv != 1 || dk != 0 || hv != (host ? 1u : 0u) || hk != 0) fail(at + "the control saw " + std::to_string(dv) + " V, " + std::to_string(dk) + " K, host " + std::to_string(hv) + ", " + std::to_string(hk));
            }
            if (g_fail > 8) return;
        }
    for (const Buf<float>* x : {&b.q, &b.qi, &b.tail, &b.dead, &b.pooled, &b.snap}) x->guards("prepare");
    b.kp.guards("K pool"); b.vp.guards("V pool"); b.block_pos.guards("block position");
    std::printf("prepare%s %zu windows up to cell %lld%s: the same bits as the 11 launches before%s\n", int8 ? ", int8 K/V " : "               ", launches, (long long) max_cells,
                host ? " with a host copy" : "", g_fail ? "  (FAILED)" : "");
}

/// scores with many equal values, against the oldest selection's rule on the host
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

/// the block with Q8_0 projections and an int8 K/V at 8K cells, without the resolve of a streamed one: 21 launches against 8
void block_q8(const Setup& u, const k::QsaAttnPools& p, const Buf<int32_t>& table, const Buf<int32_t>& ids, const Buf<float>& scratch, int64_t cap, int64_t max_cells, int64_t max_blocks) {
    const int T = 8, N = (int) strata::core::kCompiledGeometry.n_embd, L = 5, QO = u.NH * 2 * HD, KO = u.NKV * HD, IO = u.IQ * ID, AO = u.NH * HD;
    if (!k::q8_products_ok(N) || !k::q8_products_ok(AO)) return;
    const size_t RI = (size_t) N / 32 * 34, RO = (size_t) AO / 32 * 34;
    const auto in = q8_weights((size_t) QO + 2 * KO, N), out = q8_weights(N, AO);
    Buf<uint8_t> wi(in.size() * L), wo(out.size() * L), xq((size_t) T * std::max(N, AO) / 32 * 36);
    repeat(wi, in); repeat(wo, out);
    Buf<uint16_t> wiq(weights((size_t) IO * N, 0.02f)), wik(weights((size_t) ID * N, 0.02f));
    Buf<float> x(rows((size_t) T * N, 1.0f)), qfull((size_t) T * QO), q((size_t) T * AO), attn((size_t) T * AO), gated((size_t) T * AO), kc((size_t) T * KO), vc((size_t) T * KO), qi((size_t) T * IO),
        key((size_t) T * ID), tail(rows(3 * ID, 1.0f)), snap(3 * ID), dead(rows(ID, 1.0f)), pooled(rows((size_t) (max_cells / 4 + 2) * ID, 1.0f)), scores((size_t) T * max_blocks), bo((size_t) T * N);
    Buf<int32_t> bp(1), pq((size_t) T * u.NH), steps((size_t) T * k::kStepCount);
    std::vector<int32_t> pos(pq.n), st(steps.n);
    const int p0 = 8192;
    for (int t = 0; t < T; ++t) { k::qsa_step_fill(st.data() + t * k::kStepCount, p0 + t, u.s); for (int h = 0; h < u.NH; ++h) pos[(size_t) t * u.NH + h] = p0 + t; }
    steps.put(st); pq.put(pos);
    const auto scaling = k::rope_scaling();
    const k::QsaIndexerBuffers ib{tail.p(), dead.p(), pooled.p(), bp.p()};
    int8_t *kq = const_cast<int8_t*>(p.k_q), *vq = const_cast<int8_t*>(p.v_q);
    uint16_t *ks = const_cast<uint16_t*>(p.k_scale), *vs = const_cast<uint16_t*>(p.v_scale);
    std::printf("attention block, Q8_0  8K cells, us old/new:");
    for (int n : {1, 2, 3, 4, 5, 6, 8}) {
        k::native_quantize_q8_1(x.p(), xq.p(), N, n, g_st);   // in the window the read before the block writes it
        sync();
        const auto [a, b] = turns(24, [&](int i) {
            const uint8_t *w = wi.at((size_t) (i % L) * in.size(), in.size()), *w1 = wo.at((size_t) (i % L) * out.size(), N * RO);
            k::bf16_gemv_fp32_mmvf_multi(x.p(), N, wik.p(), key.p(), ID, N, ID, n, g_st);
            k::native_mmvq(8, w + (size_t) QO * RI, xq.p(), kc.p(), N, KO, n, g_st);
            k::native_mmvq(8, w + (size_t) (QO + KO) * RI, xq.p(), vc.p(), N, KO, n, g_st);
            k::native_qsa_rms_norm_weighted(kc.p(), u.kn.p(), kc.p(), HD, n * u.NKV, EPS, g_st);
            k::native_rope_apply(kc.p(), kc.p(), n * u.NKV, HD, 64, scaling, pq.p(), g_st);
            k::copy_from_mapped(snap.p(), tail.p(), 3 * ID, g_st);
            k::kv_append_q8_steps(kq, vq, ks, vs, table.p(), steps.p(), k::kStepCount, kc.p(), vc.p(), KO, n, u.s, g_st, nullptr);
            k::native_qsa_indexer_append_steps(key.p(), steps.p() + k::kStepPos, k::kStepCount, n, 0, u.kin.p(), EPS, ib, u.s, max_cells, scaling, g_st);
            k::native_mmvq(8, w, xq.p(), qfull.p(), N, QO, n, g_st);
            k::copy_rows_strided(q.p(), qfull.p(), (int64_t) n * u.NH, HD, 2 * HD, g_st);
            k::native_qsa_rms_norm_weighted(q.p(), u.qn.p(), q.p(), HD, n * u.NH, EPS, g_st);
            k::native_rope_apply(q.p(), q.p(), n * u.NH, HD, 64, scaling, pq.p(), g_st);
            k::bf16_gemv_fp32_mmvf_multi(x.p(), N, wiq.p(), qi.p(), IO, N, IO, n, g_st);
            k::native_qsa_rms_norm_weighted(qi.p(), u.qin.p(), qi.p(), ID, n * u.IQ, EPS, g_st);
            k::native_rope_apply(qi.p(), qi.p(), n * u.IQ, ID, 64, scaling, pq.p(), g_st);
            k::dec_block_scores(pooled.p(), dead.p(), qi.p(), steps.p(), n, max_blocks, scores.p(), g_st);
            k::dec_block_topk(scores.p(), steps.p(), n, max_blocks, cap, ids.p(), g_st);
            k::qsa_decode_attn_batch(q.p(), p, ids.p(), steps.p(), cap, u.s, scratch.p(), attn.p(), n, g_st);
            k::native_qsa_gate_apply(attn.p(), qfull.p(), gated.p(), n * u.NH, HD, g_st);
            k::native_quantize_q8_1(gated.p(), xq.p(), AO, n, g_st);
            k::native_mmvq(8, w1, xq.p(), bo.p(), AO, N, n, g_st);
        }, [&](int i) {
            const uint8_t *w = wi.at((size_t) (i % L) * in.size(), in.size()), *w1 = wo.at((size_t) (i % L) * out.size(), N * RO);
            k::Q8Part qp[3], o;
            auto part = [&](k::Q8Part& d, const uint8_t* wt, const float* xx, int ldx, float* y, int rows) { d.w = wt; d.x = xx; d.ldx = ldx; d.y = y; d.ldy = rows; d.n_out = rows; d.T = n; };
            part(qp[0], w, x.p(), N, qfull.p(), QO); part(qp[1], w + (size_t) QO * RI, x.p(), N, kc.p(), KO); part(qp[2], w + (size_t) (QO + KO) * RI, x.p(), N, vc.p(), KO);
            k::q8_products(qp, 3, N, g_st);
            k::DecPart ip[2];
            ip[0].w = wiq.p(); ip[0].y = qi.p(); ip[0].ldy = IO; ip[0].n_out = IO; ip[1].w = wik.p(); ip[1].y = key.p(); ip[1].ldy = ID; ip[1].n_out = ID;
            k::dec_products(ip, 2, x.p(), N, N, n, g_st);
            k::DecAttnPrepare d;
            d.q_full = qfull.p(); d.q_norm = u.qn.p(); d.q = q.p(); d.qi = qi.p(); d.qi_norm = u.qin.p(); d.k = kc.p(); d.k_norm = u.kn.p(); d.v = vc.p(); d.k_q = kq; d.v_q = vq; d.k_scale = ks;
            d.v_scale = vs; d.page_table = table.p(); d.key = key.p(); d.key_norm = u.kin.p(); d.indexer = ib; d.tail_copy = snap.p(); d.steps = steps.p(); d.max_cells = max_cells;
            if (!k::dec_attn_prepare(d, n, EPS, u.s, scaling, g_st)) fail("attention block: not launched");
            k::dec_block_scores(pooled.p(), dead.p(), qi.p(), steps.p(), n, max_blocks, scores.p(), g_st);
            k::dec_block_topk(scores.p(), steps.p(), n, max_blocks, cap, ids.p(), g_st);
            if (!k::qsa_decode_attn_gated(q.p(), p, ids.p(), steps.p(), cap, u.s, scratch.p(), qfull.p(), gated.p(), n, g_st)) fail("attention block: not launched");
            part(o, w1, gated.p(), AO, bo.p(), N);
            k::q8_products(&o, 1, AO, g_st);
        });
        std::printf("  T%d %.1f/%.1f", n, a, b);
    }
    std::printf("\n");
    for (const Buf<float>* g : {&qfull, &q, &attn, &gated, &kc, &vc, &qi, &key, &tail, &snap, &pooled, &scores, &bo}) g->guards("attention block, Q8_0");
}

/// the attention with its gate, and the whole block's launches old against new
void attend(const Setup& u, bool int8) {
    const int T = 8, N = (int) strata::core::kCompiledGeometry.n_embd;
    const int64_t max_cells = 16384, pages = max_cells / PAGE, max_blocks = 262144 / 4 + 2, cap = k::qsa_selection_width(k::kTopkMaxCells, u.s);
    const size_t page_values = (size_t) u.NKV * PAGE * HD, per = (size_t) k::qsa_decode_attn_scratch_floats(cap, u.s);
    std::vector<uint16_t> pool((size_t) pages * page_values);
    for (auto& v : pool) v = (uint16_t) ((g_rng() & 0x83ff) | ((12 + g_rng() % 4) << 10));   // fp16 of 0.125 .. 2, both signs
    if (int8)   // the codes, one byte a value, then the scales, one for 64 values
        for (size_t i = 0; i < pool.size(); ++i) pool[i] = i < pool.size() / 2 ? (uint16_t) g_rng() : (uint16_t) (0x1800 + g_rng() % 0x0800);
    Buf<uint16_t> kp(pool), vp(pool);
    std::vector<int32_t> tb((size_t) pages), st((size_t) T * k::kStepCount), id((size_t) T * cap, 0);
    for (int64_t i = 0; i < pages; ++i) tb[i] = (int32_t) ((i * 5 + 1) % pages);   // pages is a power of two: a permutation
    tb[17] = -1;   // a block that is not resident is left out
    Buf<int32_t> table(tb), steps((size_t) T * k::kStepCount), ids((size_t) T * cap);
    Buf<float> q(rows((size_t) T * u.NH * HD, 0.6f)), qfull(rows((size_t) T * u.NH * 2 * HD, 2.0f)), scratch((size_t) T * per), attn((size_t) T * u.NH * HD), o0((size_t) T * u.NH * HD), o1((size_t) T * u.NH * HD);
    k::QsaAttnPools p;
    if (int8) { p.k_q = (const int8_t*) kp.p(); p.v_q = (const int8_t*) vp.p(); p.k_scale = kp.p() + kp.n / 2; p.v_scale = vp.p() + vp.n / 2; }
    else { p.k_pool = kp.p(); p.v_pool = vp.p(); }
    p.page_table = table.p();
    for (int n_kv : {1, 60, 64, 65, 1500, 16370}) {
        for (int t = 0; t < T; ++t) {
            k::qsa_step_fill(st.data() + t * k::kStepCount, n_kv + t - 1, u.s);
            const int w = st[t * k::kStepCount + k::kStepWidth], step = std::max(1, (n_kv + t) / std::max(1, w));
            for (int i = 0; i < w; ++i) id[(size_t) t * cap + i] = std::min(i * step, n_kv + t - 1);   // every cell lies in the pool
        }
        steps.put(st); ids.put(id);
        for (int n = 1; n <= T; ++n) {
            o0.fill(); o1.fill();
            k::qsa_decode_attn_batch(q.p(), p, ids.p(), steps.p(), cap, u.s, scratch.p(), attn.p(), n, g_st);
            k::native_qsa_gate_apply(attn.p(), qfull.p(), o0.p(), n * u.NH, HD, g_st);
            replay([&] { if (!k::qsa_decode_attn_gated(q.p(), p, ids.p(), steps.p(), cap, u.s, scratch.p(), qfull.p(), o1.p(), n, g_st)) fail("attention: not launched"); });
            same(o0, o1, o0.n, "attention, " + std::to_string(n_kv) + " cells, " + std::to_string(n) + " queries");
        }
    }
    {   // the control: one gate value of the last token with the other sign
        const auto full = qfull.get();
        auto g = full;
        size_t i = g.size() - HD;
        for (size_t d = i; d < g.size(); ++d) if (std::fabs(g[d]) > std::fabs(g[i])) i = d;
        g[i] = -g[i];
        qfull.put(g);
        if (!k::qsa_decode_attn_gated(q.p(), p, ids.p(), steps.p(), cap, u.s, scratch.p(), qfull.p(), o1.p(), T, g_st)) fail("attention: not launched");
        sync();
        const size_t d = differ(o0.get(), o1.get(), o0.n);
        if (d != 1) fail("attention: the control saw " + std::to_string(d));
        qfull.put(full);
    }
    o1.guards("attention"); scratch.guards("attention scratch");
    std::printf("attention with gate, %s K/V: the same bits%s\n  us old/new:", int8 ? "int8" : "fp16", g_fail ? "  (FAILED)" : "");
    for (int n : {1, 2, 3, 4, 5, 6, 8}) {
        const auto [a, b] = turns(16, [&](int) { k::qsa_decode_attn_batch(q.p(), p, ids.p(), steps.p(), cap, u.s, scratch.p(), attn.p(), n, g_st);
                                                 k::native_qsa_gate_apply(attn.p(), qfull.p(), o0.p(), n * u.NH, HD, g_st); },
                                  [&](int) { k::qsa_decode_attn_gated(q.p(), p, ids.p(), steps.p(), cap, u.s, scratch.p(), qfull.p(), o1.p(), n, g_st); });
        std::printf("  T%d %.1f/%.1f", n, a, b);
    }
    std::printf("\n");
    // the block without the resolve of a streamed K/V: 20 launches against 7
    if (int8) { block_q8(u, p, table, ids, scratch, cap, max_cells, max_blocks); return; }
    if (!k::dec_products_ok(N) || !k::dec_products_ok((int64_t) u.NH * HD)) return;
    const int L = 6, QO = u.NH * 2 * HD, KO = u.NKV * HD, IO = u.IQ * ID, AO = u.NH * HD;
    Buf<uint16_t> wq(weights((size_t) L * QO * N, 0.02f)), wk(weights((size_t) L * KO * N, 0.02f)), wv(weights((size_t) L * KO * N, 0.02f)), wo(weights((size_t) L * N * AO, 0.02f)),
        wiq(weights((size_t) L * IO * N, 0.02f)), wik(weights((size_t) L * ID * N, 0.02f));
    Buf<float> x(rows((size_t) T * N, 1.0f)), kc((size_t) T * KO), vc((size_t) T * KO), qi((size_t) T * IO), key((size_t) T * ID), tail(rows(3 * ID, 1.0f)), snap(3 * ID), dead(rows(ID, 1.0f)),
        pooled(rows((size_t) (max_cells / 4 + 2) * ID, 1.0f)), scores((size_t) T * max_blocks), bo((size_t) T * N);
    Buf<int32_t> bp(1), pq((size_t) T * u.NH);
    std::vector<int32_t> pos(pq.n);
    const int p0 = 8192;
    for (int t = 0; t < T; ++t) { k::qsa_step_fill(st.data() + t * k::kStepCount, p0 + t, u.s); for (int h = 0; h < u.NH; ++h) pos[(size_t) t * u.NH + h] = p0 + t; }
    steps.put(st); pq.put(pos);
    const auto scaling = k::rope_scaling();
    const k::QsaIndexerBuffers ib{tail.p(), dead.p(), pooled.p(), bp.p()};
    std::printf("attention block        8K cells, us old/new:");
    for (int n : {1, 2, 4, 5, 6, 8}) {
        const double a = micros(24, [&](int i) {
            const size_t l = i % L;
            k::before_mmvf_multi(x.p(), N, wik.p() + l * ID * N, key.p(), ID, N, ID, n, g_st);
            k::before_mmvf_multi(x.p(), N, wk.p() + l * KO * N, kc.p(), KO, N, KO, n, g_st);
            k::before_mmvf_multi(x.p(), N, wv.p() + l * KO * N, vc.p(), KO, N, KO, n, g_st);
            k::native_qsa_rms_norm_weighted(kc.p(), u.kn.p(), kc.p(), HD, n * u.NKV, EPS, g_st);
            k::native_rope_apply(kc.p(), kc.p(), n * u.NKV, HD, 64, scaling, pq.p(), g_st);
            k::copy_from_mapped(snap.p(), tail.p(), 3 * ID, g_st);
            k::kv_append_steps(kp.p(), vp.p(), table.p(), steps.p(), k::kStepCount, kc.p(), vc.p(), KO, n, u.s, g_st, nullptr);
            k::native_qsa_indexer_append_steps(key.p(), steps.p() + k::kStepPos, k::kStepCount, n, 0, u.kin.p(), EPS, ib, u.s, max_cells, scaling, g_st);
            k::before_mmvf_multi(x.p(), N, wq.p() + l * QO * N, qfull.p(), QO, N, QO, n, g_st);
            k::copy_rows_strided(q.p(), qfull.p(), (int64_t) n * u.NH, HD, 2 * HD, g_st);
            k::native_qsa_rms_norm_weighted(q.p(), u.qn.p(), q.p(), HD, n * u.NH, EPS, g_st);
            k::native_rope_apply(q.p(), q.p(), n * u.NH, HD, 64, scaling, pq.p(), g_st);
            k::before_mmvf_multi(x.p(), N, wiq.p() + l * IO * N, qi.p(), IO, N, IO, n, g_st);
            k::native_qsa_rms_norm_weighted(qi.p(), u.qin.p(), qi.p(), ID, n * u.IQ, EPS, g_st);
            k::native_rope_apply(qi.p(), qi.p(), n * u.IQ, ID, 64, scaling, pq.p(), g_st);
            k::before_select_scores(pooled.p(), dead.p(), qi.p(), steps.p(), n, max_blocks, u.s, scores.p(), g_st, -1);
            k::before_select_topk(scores.p(), steps.p(), n, max_blocks, cap, u.s, ids.p(), g_st, -1);
            k::qsa_decode_attn_batch(q.p(), p, ids.p(), steps.p(), cap, u.s, scratch.p(), attn.p(), n, g_st);
            k::native_qsa_gate_apply(attn.p(), qfull.p(), o0.p(), n * u.NH, HD, g_st);
            k::before_mmvf_multi(o0.p(), AO, wo.p() + l * N * AO, bo.p(), N, AO, N, n, g_st);
        });
        const double b = micros(24, [&](int i) {
            const size_t l = i % L;
            k::DecPart w[5];
            auto part = [&](k::DecPart& d, const uint16_t* wt, float* y, int o) { d.w = wt; d.y = y; d.ldy = o; d.n_out = o; };
            part(w[0], wq.p() + l * QO * N, qfull.p(), QO); part(w[1], wk.p() + l * KO * N, kc.p(), KO); part(w[2], wv.p() + l * KO * N, vc.p(), KO);
            part(w[3], wiq.p() + l * IO * N, qi.p(), IO); part(w[4], wik.p() + l * ID * N, key.p(), ID);
            k::dec_products(w, 5, x.p(), N, N, n, g_st);
            k::DecAttnPrepare d;
            d.q_full = qfull.p(); d.q_norm = u.qn.p(); d.q = q.p(); d.qi = qi.p(); d.qi_norm = u.qin.p(); d.k = kc.p(); d.k_norm = u.kn.p(); d.v = vc.p(); d.k_pool = kp.p(); d.v_pool = vp.p();
            d.page_table = table.p(); d.key = key.p(); d.key_norm = u.kin.p(); d.indexer = ib; d.tail_copy = snap.p(); d.steps = steps.p(); d.max_cells = max_cells;
            k::dec_attn_prepare(d, n, EPS, u.s, scaling, g_st);
            k::dec_block_scores(pooled.p(), dead.p(), qi.p(), steps.p(), n, max_blocks, scores.p(), g_st);
            k::dec_block_topk(scores.p(), steps.p(), n, max_blocks, cap, ids.p(), g_st);
            k::qsa_decode_attn_gated(q.p(), p, ids.p(), steps.p(), cap, u.s, scratch.p(), qfull.p(), o1.p(), n, g_st);
            k::DecPart o;
            part(o, wo.p() + l * N * AO, bo.p(), N);
            k::dec_products(&o, 1, o1.p(), AO, AO, n, g_st);
        });
        std::printf("  T%d %.1f/%.1f", n, a, b);
    }
    std::printf("\n");
}
}  // namespace

void prepare_checks() {
    k::native_qsa_set_enabled(true); k::native_rope_set_enabled(true); k::native_qsa_indexer_set_enabled(true);
    const Setup u;
    prepare(u, 4096, true, {0, 1, 2, 3, 5, 8, 1022, 4091});
    if (!g_fail) prepare(u, 262144, false, {0, 40000, 131069, 262136});
    if (!g_fail) prepare(u, 4096, true, {0, 1, 2, 3, 5, 8, 1022, 4091}, true);
    if (!g_fail) prepare(u, 262144, false, {0, 40000, 131069, 262136}, true);
}
void selection_checks() { const Setup u; selection(u); }
void attend_checks() {
    k::native_qsa_set_enabled(true); k::native_rope_set_enabled(true); k::native_qsa_indexer_set_enabled(true);
    const Setup u;
    attend(u, false);
    if (!g_fail) attend(u, true);
}
