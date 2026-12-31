// tests/nano/nano_deckern_parity.cu - nano_bits_parity's part "deckern": kernels of a decode window, a commit and a draft (nano_joined.cu,
// nano_planes.cu, nano_kernels.cu, kv_stream.cu) against the ones before (nano_deckern_before.cu): every output bit for bit (a NaN equals a
// NaN), then the time of both for 1, 2 and 3 rows.  The sampler's lists are compared by the part step3kernels.
#include "nano_kernels.cuh"
#include "nano_joined.hpp"
#include "nano_planes.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/nano/f32_mid.hpp"
#include "strata/nano/state.hpp"
#include "nano_pass2.hpp"

using namespace strata::nano;
using namespace strata::nano::nk;
using strata::kernels::KvStreamMap;
namespace nano_deckern_before {
void nano_wide_write_read2(float* streams, const void* u, const void* extra, bool u32, const float* write, const float* mix, const float*
    read_a, const uint16_t* norm_a, uint16_t* out_a, const float* read_b, const uint16_t* norm_b, uint16_t* out_b, int T, int H, float eps,
    void* stream);
void nano_hand_read2(const float* rows_in, float* streams, const float* read_a, const uint16_t* norm_a, uint16_t* out_a, const float*
    read_b, const uint16_t* norm_b, uint16_t* out_b, int T, int H, float eps, void* stream);
void nano_gdp_conv_pack(const NanoConvPart (&p)[3], const void* decay, const void* beta, int dd, int db, bool gates32, void* replay, int
    row0, size_t row_bytes, int T, void* stream);
void nano_gdp_conv_unpack(const NanoConvPart (&p)[3], void* decay, void* beta, int dd, int db, bool gates32, const void* replay, int row0,
    size_t row_bytes, int T, void* stream);
void nano_rmsnorm_concat(const uint16_t* a, const uint16_t* wa, const uint16_t* b, const uint16_t* wb, uint16_t* out, int T, int H, float
    eps, void* stream);
void nano_token_rmsnorm_concat(const void* table, const int32_t* tokens, const uint16_t* a, const uint16_t* wa, const uint16_t* b, const
    uint16_t* wb, uint16_t* out, int T, int H, float eps, void* stream);
void nano_rmsnorm_two(const uint16_t* in, const uint16_t* wa, uint16_t* out_a, const uint16_t* wb, uint16_t* out_b, int T, int H, float eps,
    void* stream);
void nano_rmsnorm_row(const uint16_t* in, const int32_t* row, const uint16_t* w, uint16_t* out, int H, float eps, void* stream);
void nano_add_rmsnorm(uint16_t* x, const uint16_t* y, const uint16_t* w, uint16_t* out, int T, int H, float eps, void* stream);
void nano_add2_rmsnorm(const uint16_t* x, const uint16_t* y, const uint16_t* z, const int32_t* row, const uint16_t* w, uint16_t* out, int T,
    int H, float eps, void* stream, void* act);
void nano_finite_rows16(const uint16_t* h, int T, int H, uint32_t* flags, void* stream);
bool nano_planes_full(const void* W, const uint16_t* A, float* out, int K, int N, int T, cudaStream_t st);
bool nano_planes_upper(const void* W, const uint16_t* A, float* out, int K, int N, int T, void* act, cudaStream_t st, bool act_ready);
bool nano_planes_upper_short(const void* W, const uint16_t* A, float* out, int K, int N, int first, const int32_t* list, const int32_t*
    count, int max_list, void* act, cudaStream_t st, bool act_ready);
bool nano_planes_short_pick(const float* logits, int first, const int32_t* list, const int32_t* count, int max_list, int32_t* id, float*
    prob, cudaStream_t st);
void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w, __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream);
void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w, __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
    uint8_t* out_act_q8);
void nc_moe_router_topk(const float* router_logits, const float* router_biases, int32_t* topk_ids, float* topk_weights, int T, int E, int K,
    float routed_scale, bool bias_in_score_space, cudaStream_t stream);
void kv_stream_resolve_nano(const KvStreamMap& m, uint16_t* slot_k, uint16_t* slot_v, const uint16_t* host_k, const uint16_t* host_v, int
    row_bf16, const int32_t* ids, int topk, const int32_t* pos_d, int pos, int T, void* stream);
}  // namespace nano_deckern_before

namespace {
namespace was = nano_deckern_before;
namespace now = strata::nano::nk;
using Rig = nano_pass2::Rig;
using Outs = std::vector<Rig::Out>;
using bf = __nv_bfloat16;
constexpr int H = kHidden;
constexpr float kEps = 1e-5f;
constexpr int kKinds = 4, kSmall = 4;   // Rig::gen's kinds, and one more for rows (row_values)
Rig::Kind k16() { return g_act_f16 ? Rig::HALF : Rig::BF16; }
uint16_t* row16(Rig& g, size_t n, float s, int kind) { return g.up(Rig::to16(g.gen(n, s, kind), g_act_f16)); }   // rows in the activations' format
// T rows of h values that a kernel sums over.  A sum hides what a kernel does with one value when the row also holds a huge one or a NaN, so
// here kind 3 spoils one row only, with one value, and kSmall has rows of about s * 1e-4 without outliers: half of the values are denormal in
// fp16, and a kernel that takes those as 0 gives other bits.
std::vector<float> row_values(Rig& g, int T, size_t h, float s, int kind) {
    std::vector<float> v = g.gen((size_t) T * h, kind == kSmall ? s * 1e-4f : s, kind >= 3 ? 0 : kind);
    const float inf = std::numeric_limits<float>::infinity(), bad[3] = {std::nanf(""), inf, -inf};
    if (kind == 3) v[(size_t) (T / 2) * h + g.rng() % h] = bad[g.rng() % 3];
    return v;
}
uint16_t* sum_rows16(Rig& g, int T, size_t h, float s, int kind) { return g.up(Rig::to16(row_values(g, T, h, s, kind), g_act_f16)); }
uint16_t* weights(Rig& g, size_t n, float s, int kind = 0) { return g.up(Rig::to16(g.gen(n, s, kind), false)); }
uint16_t* rows(Rig& g, size_t n) { return static_cast<uint16_t*>(g.alloc(n * 2)); }
void both(Rig& g, const char* what, int T, const Rig::Go& a, const Rig::Go& b) {
    const double ta = g.us([&](int) { a(); }), tb = g.us([&](int) { b(); });
    std::printf("deckern us, %-34s T %d: %.2f -> %.2f\n", what, T, ta, tb);
}
bool timed(int kind, int T) { return g_act_f16 && kind == 0 && T <= 3; }

// the streams' last write and two reads, and the hand-off's reads
void streams(Rig& g) {
    for (int mid = 0; mid < 2; ++mid) for (int act = 0; act < 2; ++act) for (int kind = 0; kind < kKinds; ++kind) for (int T : {1, 2, 3, 5, 8, 40}) {
        g_f32_mid = mid; g_act_f16 = act != 0;
        const size_t n = (size_t) T * H;
        const float *s0 = g.up(row_values(g, T, 3 * H, 2.0f, kind)), *ra = g.up(std::vector<float>{0.9f, 0.4f, 0.7f}), *rb = g.up(std::vector<float>{0.2f, 1.1f, 0.5f}),
                    *wr = g.up(std::vector<float>{0.8f, 1.3f, 0.6f}), *keep = g.up(std::vector<float>{0.97f, 0.99f, 0.95f}), *in = g.up(row_values(g, T, 3 * H, 2.0f, kind));
        const uint16_t *na = weights(g, H, 1.0f), *nb = weights(g, H, 1.0f);
        float* s = (float*) g.alloc(3 * n * 4);
        uint16_t *oa = rows(g, n), *ob = rows(g, n);
        const Outs o = {{s, 3 * n * 4, g.F32, s0}, {oa, n * 2, k16(), nullptr}, {ob, n * 2, k16(), nullptr}};
        for (int u32 = 0; u32 < 2; ++u32) {
            const auto update = [&](float scale) { const auto v = row_values(g, T, H, scale, kind); return u32 ? (const void*) g.up(v) : (const void*) g.up(Rig::to16(v, false)); };
            const void *u = update(1.0f), *more = update(0.5f);
            for (const void* e : {(const void*) nullptr, more}) {
                const auto a = [&] { was::nano_wide_write_read2(s, u, e, u32 != 0, wr, keep, ra, na, oa, rb, nb, ob, T, H, kEps, g.st); };
                const auto b = [&] { now::nano_wide_write_read2(s, u, e, u32 != 0, wr, keep, ra, na, oa, rb, nb, ob, T, H, kEps, g.st); };
                g.same("write and two reads", o, a, b);
                if (timed(kind, T) && mid && u32) both(g, e ? "write of two, two reads" : "write of one, two reads", T, a, b);
            }
        }
        const auto a = [&] { was::nano_hand_read2(in, s, ra, na, oa, rb, nb, ob, T, H, kEps, g.st); };
        const auto b = [&] { now::nano_hand_read2(in, s, ra, na, oa, rb, nb, ob, T, H, kEps, g.st); };
        g.same("hand-off, two reads", o, a, b);
        if (timed(kind, T) && mid) both(g, "hand-off (from the card), two reads", T, a, b);
        g.release();
    }
    g.report("streams");
}

// a window's replay rows and convolution, a commit's convolution
void replay(Rig& g) {
    const int d[3] = {kGdpQ, kGdpK, kGdpV}, dd = kGdpVHeads, db = kGdpBeta;
    for (int g32 = 0; g32 < 2; ++g32) for (int act = 0; act < 2; ++act) for (int kind = 0; kind < kKinds; ++kind) for (int T = 1; T <= 9; ++T) {
        g_act_f16 = act != 0;
        const size_t rb = (size_t) kGdpReplay.bytes_per_row() + (kind == 1 ? 64 : 0), gb = g32 ? 4 : 2;
        const int row0 = T % 3;
        NanoConvPart p[3];
        Outs win, com;
        for (int i = 0; i < 3; ++i) {
            const size_t n = (size_t) T * d[i] * 2, ns = (size_t) d[i] * 6;
            uint16_t *s = rows(g, (size_t) d[i] * 3), *o = rows(g, n / 2);
            const uint16_t* s0 = row16(g, (size_t) d[i] * 3, 1.0f, kind);
            p[i] = {row16(g, (size_t) T * d[i], 1.0f, kind), o, s, weights(g, (size_t) d[i] * 4, 0.7f, kind), d[i]};
            win.push_back({o, n, k16(), nullptr}); win.push_back({s, ns, g.RAW, s0});   // a window leaves the state alone
            com.push_back({o, n, i == 0 ? g.RAW : k16(), nullptr}); com.push_back({s, ns, k16(), s0});   // a commit has no filtered q: not written
        }
        const void *dec = g32 ? (const void*) g.up(g.gen((size_t) T * dd, 1.0f, kind)) : weights(g, (size_t) T * dd, 1.0f, kind),
                   *bet = g32 ? (const void*) g.up(g.gen((size_t) T * db, 1.0f, kind)) : weights(g, (size_t) T * db, 1.0f, kind);
        const size_t rn = (size_t) (row0 + T + 1) * rb;   // a row behind the last: untouched
        void *rp = g.alloc(rn), *od = g.alloc((size_t) T * dd * gb), *ob = g.alloc((size_t) T * db * gb);
        win.push_back({rp, rn, g.RAW, nullptr});
        com.push_back({od, (size_t) T * dd * gb, g32 ? g.F32 : g.BF16, nullptr}); com.push_back({ob, (size_t) T * db * gb, g32 ? g.F32 : g.BF16, nullptr});
        const auto wa = [&] { was::nano_gdp_conv_pack(p, dec, bet, dd, db, g32 != 0, rp, row0, rb, T, g.st); };
        const auto wb = [&] { now::nano_gdp_conv_pack(p, dec, bet, dd, db, g32 != 0, rp, row0, rb, T, g.st); };
        const auto ca = [&] { was::nano_gdp_conv_unpack(p, od, ob, dd, db, g32 != 0, rp, row0, rb, T, g.st); };
        const auto cb = [&] { now::nano_gdp_conv_unpack(p, od, ob, dd, db, g32 != 0, rp, row0, rb, T, g.st); };
        g.same("window's convolution", win, wa, wb);
        g.same("commit's convolution", com, ca, cb);   // (from the rows the window wrote)
        if (timed(kind, T) && g32) { both(g, "window's convolution", T, wa, wb); both(g, "commit's convolution", T, ca, cb); }
        g.release();
    }
    g.report("replay");
}

// the drafter's joined norms: h 3,072 the constant instance, 2,560 the general one
void norms(Rig& g) {
    for (int act = 0; act < 2; ++act) for (int h : {H, 2560}) for (int kind = 0; kind <= kSmall; ++kind) for (int T : {1, 2, 3, 5, 8}) {
        g_act_f16 = act != 0;
        const size_t n = (size_t) T * h;
        const uint16_t *a = sum_rows16(g, T, h, 1.0f, kind), *b = sum_rows16(g, T, h, 3.0f, kind), *c = sum_rows16(g, T, h, 0.5f, kind),
                       *wa = weights(g, h, 1.0f, kind % kKinds), *wb = weights(g, h, 1.0f);
        uint16_t *o = rows(g, 2 * n), *o2 = rows(g, n), *x = rows(g, n);
        const Outs two = {{o, 4 * n, k16(), nullptr}}, one = {{o, 2 * n, k16(), nullptr}}, first = {{o, (size_t) h * 2, k16(), nullptr}};
        const auto run = [&](const char* what, const Outs& out, const Rig::Go& ga, const Rig::Go& gb) { g.same(what, out, ga, gb); if (timed(kind, T) && h == H) both(g, what, T, ga, gb); };
        run("two rows' norms", two, [&] { was::nano_rmsnorm_concat(a, wa, b, wb, o, T, h, kEps, g.st); }, [&] { now::nano_rmsnorm_concat(a, wa, b, wb, o, T, h, kEps, g.st); });
        run("one row, two norms", {one[0], {o2, 2 * n, k16(), nullptr}}, [&] { was::nano_rmsnorm_two(a, wa, o, wb, o2, T, h, kEps, g.st); }, [&] { now::nano_rmsnorm_two(a, wa, o, wb, o2, T, h, kEps, g.st); });
        run("sum and norm", {{x, 2 * n, k16(), a}, one[0]}, [&] { was::nano_add_rmsnorm(x, b, wa, o, T, h, kEps, g.st); }, [&] { now::nano_add_rmsnorm(x, b, wa, o, T, h, kEps, g.st); });
        run("sum of three and norm", one, [&] { was::nano_add2_rmsnorm(a, b, c, nullptr, wa, o, T, h, kEps, g.st, nullptr); }, [&] { now::nano_add2_rmsnorm(a, b, c, nullptr, wa, o, T, h, kEps, g.st, nullptr); });
        const int32_t* row = g.up(std::vector<int32_t>{T - 1, 0});
        run("one row's norm", first, [&] { was::nano_rmsnorm_row(a, row, wa, o, h, kEps, g.st); }, [&] { now::nano_rmsnorm_row(a, row, wa, o, h, kEps, g.st); });
        if (h == H) {
            uint8_t* z = (uint8_t*) g.alloc(nano_planes_act_bytes(1));
            run("sum of three, norm, activations", {first[0], {z, (size_t) H, g.RAW, nullptr}, {z + H, (size_t) H / 32 * 4, g.F32, nullptr}},
                [&] { was::nano_add2_rmsnorm(a, b, c, row, wa, o, T, h, kEps, g.st, z); }, [&] { now::nano_add2_rmsnorm(a, b, c, row, wa, o, T, h, kEps, g.st, z); });
        }
        {   // the tokens' own rows; one below 0: the row of `a`
            const int R = 64;
            std::vector<uint8_t> q((size_t) R * h / 32 * 34);
            for (auto& v : q) v = (uint8_t) g.rng();
            for (size_t i = 0; i < q.size(); i += 34) { const _Float16 s = (_Float16) ((kind == kSmall ? 1e-6f : 0.001f) * (float) (1 + g.rng() % 50)); std::memcpy(&q[i], &s, 2); }
            const uint8_t* table = g.up(q);
            std::vector<int32_t> ids((size_t) T); for (auto& i : ids) i = (int32_t) (g.rng() % (R + 8)) - 8;
            const int32_t* id = g.up(ids);
            run("tokens' and rows' norms", two, [&] { was::nano_token_rmsnorm_concat(table, id, a, wa, b, wb, o, T, h, kEps, g.st); }, [&] { now::nano_token_rmsnorm_concat(table, id, a, wa, b, wb, o, T, h, kEps, g.st); });
        }
        {   // a window without logits
            constexpr size_t F = strata::kernels::kNonfiniteBlocks;
            uint32_t* fl = (uint32_t*) g.alloc((size_t) T * F * 4);
            run("finite check", {{fl, (size_t) T * F * 4, g.RAW, nullptr}}, [&] { was::nano_finite_rows16(a, T, h, fl, g.st); }, [&] { now::nano_finite_rows16(a, T, h, fl, g.st); });
        }
        g.release();
    }
    g.report("drafter's norms");
    for (int act = 0; act < 2; ++act) for (int h : {kLatent, H, 500}) for (int kind = 0; kind <= kSmall; ++kind) for (int T : {1, 2, 3, 6, 8, 100}) {
        g_act_f16 = act != 0;
        const size_t n = (size_t) T * h;
        const float* f = g.up(row_values(g, T, h, 1.0f, kind));
        const bf *a = (const bf*) sum_rows16(g, T, h, 1.0f, kind), *w = (const bf*) weights(g, h, 1.0f, kind % kKinds);
        bf* o = (bf*) rows(g, n);
        const Outs out = {{o, n * 2, k16(), nullptr}};
        const Rig::Go fa = [&] { was::nc_rmsnorm_f32_to_bf16(f, w, o, T, h, kEps, g.st, nullptr); }, fb = [&] { now::nc_rmsnorm_f32_to_bf16(f, w, o, T, h, kEps, g.st); };
        const Rig::Go ba = [&] { was::nc_rmsnorm_bf16(a, w, o, T, h, kEps, g.st); }, bb = [&] { now::nc_rmsnorm_bf16(a, w, o, T, h, kEps, g.st); };
        g.same("norm of F32 rows", out, fa, fb);
        g.same("norm of 16-bit rows", out, ba, bb);
        if (timed(kind, T) && h == kLatent) both(g, "norm of F32 rows of 768", T, fa, fb);
        g.release();
    }
    g.report("norms");
}

// the router's selection: ties, zeros of both signs, values that are not finite, fewer experts than places
void router(Rig& g) {
    for (const auto& s : std::vector<std::pair<int, int>>{{512, 10}, {512, 16}, {500, 10}, {301, 7}, {64, 1}, {9, 10}}) for (int kind = 0; kind < kKinds + 1; ++kind) for (int T : {1, 2, 3, 8, 64}) for (int in = 0; in < 2; ++in) {
        const int E = s.first, K = s.second;
        auto lf = g.gen((size_t) T * E, 4.0f, kind % kKinds), bv = g.gen((size_t) E, 0.1f, kind % kKinds);
        if (kind == kKinds) { std::fill(lf.begin(), lf.end(), 0.5f); std::fill(bv.begin(), bv.end(), 0.0f); if (T > 1) std::fill(lf.begin(), lf.begin() + E, std::nanf("")); }   // all equal
        const float *l = g.up(lf), *b = g.up(bv);
        int32_t* id = (int32_t*) g.alloc((size_t) T * K * 4); float* w = (float*) g.alloc((size_t) T * K * 4);
        const Outs o = {{id, (size_t) T * K * 4, g.RAW, nullptr}, {w, (size_t) T * K * 4, g.F32, nullptr}};
        for (const float* bias : {b, (const float*) nullptr}) {
            const Rig::Go a = [&] { was::nc_moe_router_topk(l, bias, id, w, T, E, K, 2.5f, in != 0, g.st); }, c = [&] { now::nc_moe_router_topk(l, bias, id, w, T, E, K, 2.5f, in != 0, g.st); };
            g.same("router's selection", o, a, c);
            if (kind == 0 && T <= 3 && E == 512 && K == 10 && in && bias) both(g, "router's selection", T, a, c);
        }
        g.release();
    }
    g.report("router");
}

// the output head and the drafter's
void head(Rig& g) {
    for (const int N : {1001, 65536}) for (int act = 0; act < 2; ++act) {
        g_act_f16 = act != 0;
        std::vector<uint8_t> q((size_t) N * 3264);
        for (size_t i = 0; i + 4 <= q.size(); i += 4) { const uint32_t v = g.rng(); std::memcpy(&q[i], &v, 4); }
        for (size_t i = 0; i < q.size(); i += 34) { const uint32_t r = g.rng(); const _Float16 s = (_Float16) (r % 101 == 0 ? 4e-6f : r % 103 == 0 ? 0.0f : 1e-4f * (float) (1 + r % 97)); std::memcpy(&q[i], &s, 2); }
        const uint8_t* raw = g.up(q); void* W = g.alloc(q.size());
        if (!nano_planes_make(raw, W, H, N, 0, N, g.st)) ++g.bad;
        for (int kind = 0; kind <= kSmall; ++kind) for (int T = 1; T <= 8; ++T) {
            if (N > 1001 && (kind != 0 || T > 3 || !act)) continue;
            const uint16_t* a = sum_rows16(g, T, H, 1.0f, kind);
            float* o = (float*) g.alloc((size_t) T * N * 4); uint8_t* z = (uint8_t*) g.alloc(nano_planes_act_bytes(T));
            const Outs all = {{o, (size_t) T * N * 4, g.F32, nullptr}};
            Outs up = all;
            for (int t = 0; t < T; ++t) { uint8_t* p = z + nano_planes_act_bytes(t); up.push_back({p, (size_t) H, g.RAW, nullptr}); up.push_back({p + H, (size_t) H / 32 * 4, g.F32, nullptr}); }
            const Rig::Go fa = [&] { if (!was::nano_planes_full(W, a, o, H, N, T, g.st)) ++g.bad; }, fb = [&] { if (!now::nano_planes_full(W, a, o, H, N, T, g.st)) ++g.bad; };
            const Rig::Go ua = [&] { if (!was::nano_planes_upper(W, a, o, H, N, T, z, g.st, false)) ++g.bad; }, ub = [&] { if (!now::nano_planes_upper(W, a, o, H, N, T, z, g.st)) ++g.bad; };
            g.same("output head", all, fa, fb);
            g.same("drafter's head", up, ua, ub);
            if (N > 1001) { both(g, "output head, a quarter of it", T, fa, fb); both(g, "drafter's head, a quarter of it", T, ua, ub); }
        }
        const int first = N / 3, room = 400;
        std::vector<int32_t> ids((size_t) room); for (int i = 0; i < room; ++i) ids[(size_t) i] = i == 7 ? N + 5 : i == 9 ? -1 : first + (i * 37) % (N - first);
        const int32_t* list = g.up(ids);
        for (int n : {0, 1, 333, 400}) for (int kind = 0; kind <= kSmall; ++kind) {
            const int32_t* count = g.up(std::vector<int32_t>{n, 0});
            const uint16_t* a = sum_rows16(g, 1, H, 1.0f, kind);
            const size_t slots = (size_t) nano_planes_short_slots(first, room);
            float *o = (float*) g.alloc(slots * 4), *p = (float*) g.alloc(16); uint8_t* z = (uint8_t*) g.alloc(nano_planes_act_bytes(1)); int32_t* id = (int32_t*) g.alloc(16);
            const Outs out = {{o, slots * 4, g.F32, nullptr}, {id, 4, g.RAW, nullptr}, {p, 4, g.F32, nullptr}};
            const auto a1 = [&] { if (!was::nano_planes_upper_short(W, a, o, H, N, first, list, count, room, z, g.st, false) || !was::nano_planes_short_pick(o, first, list, count, room, id, p, g.st)) ++g.bad; };
            const auto b1 = [&] { if (!now::nano_planes_upper_short(W, a, o, H, N, first, list, count, room, z, g.st) || !now::nano_planes_short_pick(o, first, list, count, room, id, p, g.st)) ++g.bad; };
            g.same("short head and pick", out, a1, b1);
            const float* few = g.up(g.gen(slots, 2.0f, kind == 0 ? 1 : kind % kKinds));   // the pick alone: ties, NaN
            g.same("short head's pick", {out[1], out[2]}, [&] { (void) was::nano_planes_short_pick(few, first, list, count, room, id, p, g.st); }, [&] { (void) now::nano_planes_short_pick(few, first, list, count, room, id, p, g.st); });
            if (N > 1001 && act && kind == 0 && n == 333) both(g, "short head and pick", 1, a1, b1);
        }
        g.release();
    }
    g.report("heads");
}

// the resolve of one-page K/V cells.  Which slot a missed cell gets depends on the order its threads arrive in, so not the slots are compared
// but what the attention reads through the table: every cell a window names, against the host's rows
void cells(Rig& g) {
    const int B = 30000, S = 8192, V = 256, topk = 2048;
    uint16_t *hk, *hv, *dk, *dv;
    CK(cudaHostAlloc((void**) &hk, (size_t) B * V * 2, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void**) &dk, hk, 0));
    CK(cudaHostAlloc((void**) &hv, (size_t) B * V * 2, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void**) &dv, hv, 0));
    for (size_t i = 0; i < (size_t) B * V; ++i) { hk[i] = (uint16_t) g.rng(); hv[i] = (uint16_t) g.rng(); }
    for (int which = 0; which < 2; ++which) {
        KvStreamMap m;
        m.page_table = (int32_t*) g.alloc((size_t) B * 4); m.slot_block = (int32_t*) g.alloc((size_t) S * 4); m.slot_stamp = (int32_t*) g.alloc((size_t) S * 4); m.slot_ref = (int32_t*) g.alloc((size_t) S * 4);
        m.ctl = (int32_t*) g.alloc(strata::kernels::kKvCtlInts * 4); m.miss_block = (int32_t*) g.alloc((size_t) S * 4); m.miss_slot = (int32_t*) g.alloc((size_t) S * 4);
        m.n_blocks = B; m.n_slots = S;
        uint16_t *sk = rows(g, (size_t) S * V), *sv = rows(g, (size_t) S * V);
        CK(cudaStreamSynchronize(g.st));
        strata::kernels::kv_stream_reset(m, g.st);
        const auto call = [&](const int32_t* ids, int pos, int T) {
            if (which) strata::kernels::kv_stream_resolve_nano(m, sk, sv, dk, dv, V, ids, topk, nullptr, pos, T, g.st);
            else was::kv_stream_resolve_nano(m, sk, sv, dk, dv, V, ids, topk, nullptr, pos, T, g.st);
        };
        size_t wrong = 0, seen = 0;
        for (int step = 0; step < 24; ++step) {
            const int T = 1 + step % 3, pos = step == 0 ? 700 : 20000 + step;   // step 0: the dense prefix
            std::vector<int32_t> ids((size_t) T * topk);
            for (auto& x : ids) { const uint32_t r = g.rng(); x = r % 50 == 0 ? -1 : (int32_t) (r / 50 % 4 != 0 ? r % 3000 : r % (uint32_t) pos); }   // most cells again and again
            call(g.up(ids), pos, T);
            if (step == 0) { ids.resize((size_t) (pos + T)); for (int i = 0; i < pos + T; ++i) ids[(size_t) i] = i; }
            CK(cudaStreamSynchronize(g.st));
            std::vector<int32_t> table((size_t) B); std::vector<uint16_t> k((size_t) S * V), v((size_t) S * V);
            CK(cudaMemcpy(table.data(), m.page_table, table.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(k.data(), sk, k.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(v.data(), sv, v.size() * 2, cudaMemcpyDeviceToHost));
            for (const int32_t b : ids) if (b >= 0) {
                const int s = table[(size_t) b]; ++seen;
                wrong += s < 0 || s >= S || std::memcmp(&k[(size_t) s * V], hk + (size_t) b * V, V * 2) != 0 || std::memcmp(&v[(size_t) s * V], hv + (size_t) b * V, V * 2) != 0;
            }
        }
        if (wrong) ++g.bad;
        std::printf("deckern %-34s %zu cells read, %zu wrong\n", which ? "K/V cells" : "K/V cells, the copy before", seen, wrong);
        for (const int n : {0, 8, 64, 2048}) {   // us: a window of 3 rows with n cells that are not resident
            double best = 1e12;
            strata::kernels::kv_stream_reset(m, g.st);
            for (int r = 0; r < 8; ++r) {
                std::vector<int32_t> ids((size_t) 3 * topk);
                for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i % topk);
                call(g.up(ids), 25000, 3);
                for (int i = 0; i < n; ++i) ids[(size_t) i] = 3000 + (r * n + i) % 26000;
                const int32_t* next = g.up(ids);
                CK(cudaStreamSynchronize(g.st));
                const auto t = std::chrono::steady_clock::now();
                call(next, 25000, 3);
                CK(cudaStreamSynchronize(g.st));
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count());
            }
            std::printf("deckern us, %-34s %4d missed cells: %.1f\n", which ? "K/V cells" : "K/V cells, the copy before", n, best);
        }
        g.release();
    }
    CK(cudaFreeHost(hk)); CK(cudaFreeHost(hv));
}
void (*const kParts[])(Rig&) = {streams, replay, norms, router, head, cells};
}  // namespace

/// Differences found (0: all the same bits).  The current device.
int nano_deckern_parity() {
    const int mid = g_f32_mid; const bool act = g_act_f16;
    Rig g;
    for (const auto part : kParts) { part(g); g_f32_mid = mid; g_act_f16 = act; }
    std::printf("deckern: %s\n", g.bad ? "DIFFERENCES" : "all the same bits");
    return g.bad;
}
