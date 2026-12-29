// tests/nano/nano_drafter_parity.cu - nano_bits_parity's part "drafter": the MTP block (nano::mtp_block) and its kernels against the ones
// before (nano_drafter_before.cu) on made-up weights of the real shapes, fp16 rows and K/V as the engine runs: the drafter's K, V and
// indexer keys over the whole cache, the h it hands on, bit for bit (a NaN equals a NaN).  The old block works in a scratch of a prompt
// piece's rows, the new one in the drafter's sizes: a window's rows, a piece's for the K/V-only pass.  Needs about 2 GiB on the card (the experts).
#include "nano_joined.hpp"
#include "nano_kernels.cuh"
#include "nano_planes.hpp"
#include "strata/nano/expert_runner_gpu.hpp"
#include "strata/nano/f32_mid.hpp"
#include "strata/nano/layer_api.hpp"
#include "strata/nano/scratch.hpp"
#include "strata/nano/state.hpp"
#include "strata/nano/weights.hpp"
#include "strata/kernels/nano_experts.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)
namespace nano_drafter_before { bool mtp_block(strata::nano::MtpCtx& ctx, int T, int64_t pos0, const int32_t* pos_d, std::string& err); }
namespace strata::nano { bool mtp_block(MtpCtx& ctx, int T, int64_t pos0, const int32_t* pos_d, std::string& err); }
using namespace strata::nano;

namespace {
cudaStream_t st;
std::mt19937 rng(41);
int bad = 0;
constexpr int H = kHidden, kCells = 12288, kPromptRows = 256;   // the cache of the test; rows of a prompt piece (mtp.cpp nano_pf_t)
std::vector<void*> held;

void* alloc(size_t n) { void* d; CK(cudaMalloc(&d, n)); CK(cudaMemset(d, 0, n)); CK(cudaDeviceSynchronize()); held.push_back(d); return d; }
template <class T> T* up(const std::vector<T>& v) { T* d = static_cast<T*>(alloc(v.size() * sizeof(T))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
void release(size_t keep) { CK(cudaStreamSynchronize(st)); for (; held.size() > keep; held.pop_back()) CK(cudaFree(held.back())); }

// kind 0: normal; 1: few distinct values with zeros of both signs; 2: some fp16 denormals and values near its end; 3: also infinities and NaN
std::vector<float> gen(size_t n, float s, int kind = 0) {
    std::normal_distribution<float> nd(0.0f, s);
    std::vector<float> v(n);
    const float inf = std::numeric_limits<float>::infinity(), odd[8] = {5.96e-8f, -3e-5f, 65504.0f, -65504.0f, 3e-6f, inf, -inf, std::nanf("")};
    for (auto& x : v) {
        if (kind == 1) { const int k = (int) (rng() % 13); x = k == 0 ? -0.0f : k == 1 ? 0.0f : (float) (k - 7) * 0.25f * s; }
        else { x = nd(rng); if (kind >= 2 && rng() % 197 == 0) x = odd[rng() % (kind == 3 ? 8 : 5)]; }
    }
    return v;
}
std::vector<uint16_t> half(const std::vector<float>& f) { std::vector<uint16_t> r(f.size()); for (size_t i = 0; i < f.size(); ++i) { const _Float16 h = (_Float16) f[i]; std::memcpy(&r[i], &h, 2); } return r; }
std::vector<uint16_t> bf16(const std::vector<float>& f) {
    std::vector<uint16_t> r(f.size());
    for (size_t i = 0; i < f.size(); ++i) { uint32_t b; std::memcpy(&b, &f[i], 4); r[i] = (b & 0x7fffffffu) > 0x7f800000u ? 0x7fc0 : (uint16_t) ((b + ((b >> 16) & 1u) + 0x7FFFu) >> 16); }
    return r;
}

// ---- the block's weights
QMat q8(int rows, int cols) {   // Q8_0 rows whose values are about 1 / sqrt(cols)
    QMat m;
    m.type = kGgufQ8_0; m.rows = rows; m.cols = cols; m.row_bytes = (size_t) cols / 32 * 34;
    std::vector<uint8_t> b(m.bytes());
    for (size_t i = 0; i + 4 <= b.size(); i += 4) { const uint32_t r = rng(); std::memcpy(&b[i], &r, 4); }
    const _Float16 d0 = (_Float16) (1.0f / (74.0f * std::sqrt((float) cols)));
    uint16_t u; std::memcpy(&u, &d0, 2);
    for (size_t i = 0; i < b.size(); i += 34) { const uint16_t d = (uint16_t) (u + rng() % 0x80u); std::memcpy(&b[i], &d, 2); }
    m.d = up(b);
    return m;
}
constexpr int kWindows[2] = {4, 8};   // the rows of a decode window: --spec 2 with its lookup rows, the most the drafter takes
struct Model { LayerWeights w; GpuExpertTable table; GpuExpertRunner *runner = nullptr, *live_runner[2] = {}; Scratch s{}, live[2]{}; DsaStateRef dsa; uint16_t* start = nullptr; size_t cache = 0; };
void model(Model& m) {
    LayerWeights& w = m.w;
    std::string err;
    w.layer = kLayers;
    w.eh_proj = q8(H, kMtpEhIn);
    w.dsa.in_four = q8(kDsaQ + 2 * kDsaKvHeads * kDsaHeadDim + kIdxDim, H);
    { QMat& p = w.dsa.idx_proj; p.type = kGgufF32; p.rows = kIdxHeads; p.cols = H; p.row_bytes = (size_t) H * 4; p.d = reinterpret_cast<const uint8_t*>(up(gen((size_t) kIdxHeads * H, 0.02f))); }
    w.dsa.wo = q8(H, kDsaQ);
    w.dsa.idx_wq_b = q8(kIdxHeads * kIdxDim, H);
    auto norm = [&](int n, float mean, float s) { auto v = gen((size_t) n, s); for (auto& x : v) x += mean; return (const uint16_t*) up(bf16(v)); };
    w.enorm = norm(H, 1.0f, 0.2f); w.hnorm = norm(H, 1.0f, 0.2f); w.attn_norm = norm(H, 1.0f, 0.2f); w.ffn_norm = norm(H, 1.0f, 0.2f); w.shared_head_norm = norm(H, 1.0f, 0.2f);
    w.dsa.idx_q_norm_w = norm(H, 1.0f, 0.2f); w.dsa.idx_q_norm_b = norm(H, 0.0f, 0.1f); w.dsa.idx_k_norm_w = norm(kIdxDim, 1.0f, 0.2f); w.dsa.idx_k_norm_b = norm(kIdxDim, 0.0f, 0.1f);
    w.moe.pre_exp_norm = norm(H, 1.0f, 0.2f); w.moe.routed_norm = norm(kLatent, 1.0f, 0.2f);
    { QMat& p = w.moe.router; p.type = kGgufBF16; p.rows = kExperts; p.cols = H; p.row_bytes = (size_t) H * 2; p.d = reinterpret_cast<const uint8_t*>(up(bf16(gen((size_t) kExperts * H, 0.03f)))); }
    w.moe.exp_probs_b = up(gen(kExperts, 0.01f));
    w.moe.latent_down = q8(kLatent, H); w.moe.latent_up = q8(H, kLatent); w.moe.shared_up = q8(kSharedFF, H); w.moe.shared_down = q8(H, kSharedFF);
    // the experts: one random piece of whole MXFP4 blocks (17 bytes, a scale first), again and again: 21 experts and a third, so no two are alike
    namespace sk = strata::kernels;
    const size_t ub = (size_t) kExperts * kExpertFF * sk::mxfp4_row_bytes(kLatent), all = ub + (size_t) kExperts * kLatent * sk::mxfp4_row_bytes(kExpertFF), piece = (size_t) 17 << 21;
    std::vector<uint8_t> b(piece);
    for (size_t i = 0; i < piece; ++i) b[i] = i % 17 == 0 ? (uint8_t) (i % 1700 == 0 ? 0 : 114 + rng() % 8) : (uint8_t) rng();
    uint8_t* e = static_cast<uint8_t*>(alloc(all));
    for (size_t at = 0; at < all; at += piece) CK(cudaMemcpy(e + at, b.data(), std::min(piece, all - at), cudaMemcpyHostToDevice));
    m.table.up[kMoeLayers] = e; m.table.down[kMoeLayers] = e + ub;
    m.runner = gpu_expert_runner_create(m.table, kPromptRows, err);
    if (m.runner == nullptr || !scratch_create(m.s, kPromptRows, kCells, err, nullptr, widest_q8_weight(w))) { std::fprintf(stderr, "%s\n", err.c_str()); std::exit(2); }
    for (int i = 0; i < 2; ++i) {
        m.live_runner[i] = gpu_expert_runner_create(m.table, kWindows[i], err);
        if (m.live_runner[i] == nullptr || !scratch_create(m.live[i], kWindows[i], kCells, err, nullptr, widest_q8_weight(w), kPromptRows)) { std::fprintf(stderr, "%s\n", err.c_str()); std::exit(2); }
        bad += m.live[i].bytes >= m.s.bytes;
    }
    m.cache = (size_t) kCells * (2 * kDsaKvHeads * kDsaHeadDim + kIdxDim);
    uint16_t* c = static_cast<uint16_t*>(alloc(m.cache * 2));
    m.dsa.k = c; m.dsa.v = c + (size_t) kCells * kDsaHeadDim; m.dsa.idx_k = m.dsa.v + (size_t) kCells * kDsaHeadDim; m.dsa.capacity = kCells;
    m.start = up(half(gen(m.cache, 1.0f)));
}

std::vector<uint16_t> read(const void* p, size_t n) {
    std::vector<uint16_t> h(n);
    CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(h.data(), p, n * 2, cudaMemcpyDeviceToHost));
    return h;
}
size_t differ(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, uint16_t inf = 0x7c00) {   // fp16 values (bf16: inf 0x7f80), every NaN the same
    if (a.size() != b.size()) return 1;
    if (std::memcmp(a.data(), b.data(), a.size() * 2) == 0) return 0;
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i] && !((a[i] & 0x7fffu) > inf && (b[i] & 0x7fffu) > inf);
    return n;
}
size_t f32_differ(const void* a, const void* b, size_t n) {
    std::vector<float> x(n), y(n);
    CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(x.data(), a, n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(y.data(), b, n * 4, cudaMemcpyDeviceToHost));
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += std::memcmp(&x[i], &y[i], 4) != 0 && !(std::isnan(x[i]) && std::isnan(y[i]));
    return d;
}
size_t act_differ(const void* a, const void* b) {   // PlanesAct: int8 [H], F32 scales [H / 32]
    std::vector<int8_t> x(H), y(H);
    CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(x.data(), a, H, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(y.data(), b, H, cudaMemcpyDeviceToHost));
    size_t d = f32_differ(static_cast<const char*>(a) + H, static_cast<const char*>(b) + H, H / 32);
    for (int i = 0; i < H; ++i) d += x[i] != y[i];
    return d;
}
template <class F> double us(F&& f) {
    double best = 1e12;
    for (int r = 0; r < 4; ++r) {
        CK(cudaStreamSynchronize(st)); const auto t = std::chrono::steady_clock::now();
        for (int i = 0; i < 4; ++i) f();
        CK(cudaStreamSynchronize(st)); best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 4);
    }
    return best;
}
MtpCtx context(Model& m, const uint16_t* emb, const uint16_t* h) {
    MtpCtx c;
    c.stream = st; c.w = &m.w; c.scratch = &m.s; c.emb = emb; c.h_in = h; c.dsa = m.dsa; c.experts = gpu_expert_runner(m.runner);
    return c;
}
// the same call in the drafter's own buffers for windows of kWindows[i] rows
MtpCtx live(Model& m, const MtpCtx& c, int i) { MtpCtx l = c; l.scratch = &m.live[i]; l.experts = gpu_expert_runner(m.live_runner[i]); return l; }
void must(bool ok, const std::string& err) { if (!ok) { std::fprintf(stderr, "drafter: %s\n", err.c_str()); std::exit(2); } }

// the block's tail kernels alone: the sums as nc_add_bf16 stores them, then the norm.  Rows of nothing but fp16 denormals are compared with
// nano_rmsnorm_row only: nc_rmsnorm_bf16 squares with v_fma_mix, which takes them as 0.
void tail() {
    using namespace strata::nano::nk;
    using bf = __nv_bfloat16;
    auto B = [](const uint16_t* p) { return const_cast<bf*>(reinterpret_cast<const bf*>(p)); };
    size_t n = 0; int cases = 0;
    std::string times;
    const float eps = 1e-6f;
    const size_t all = held.size(), ab = nano_planes_act_bytes(1);
    constexpr int kRows = 512;   // of a made-up head in two halves
    void *planes = alloc((size_t) kRows * (H / 32) * 34), *act[2] = {alloc(ab), alloc(ab)};
    float* lg[2] = {static_cast<float*>(alloc((size_t) kRows * 4)), static_cast<float*>(alloc((size_t) kRows * 4))};
    bad += !nano_planes_make(q8(kRows, H).d, planes, H, kRows, 0, kRows, st);
    CK(cudaStreamSynchronize(st));
    for (int f16 = 0; f16 < 2; ++f16) for (int kind = 0; kind < 5; ++kind) for (int T : {1, 2, 3, 5, 8, 64, 256}) {   // kind 4: whole rows about the fp16 denormals
        g_act_f16 = f16 != 0;
        const size_t keep = held.size(), N = (size_t) T * H;
        auto rows = [&](float s) { const auto v = gen(N, kind == 4 ? 2e-5f : s, kind == 4 ? 0 : kind); return up(f16 ? half(v) : bf16(v)); };
        const uint16_t *x = rows(3.0f), *a = rows(1.0f), *b = rows(0.5f);
        auto wv = gen(H, 0.2f); for (auto& v : wv) v += 1.0f;
        const uint16_t* w = up(bf16(wv));
        uint16_t* o[7]; for (auto& p : o) p = static_cast<uint16_t*>(alloc(N * 2));   // x, norm, x + (a + b), its norm: old in 0, 1, 4, 5 (3: the inner sum), new in 2, 6
        const uint16_t inf = f16 ? 0x7c00 : 0x7f80;
        auto same = [&](const char* what, const uint16_t* p, const uint16_t* q, size_t m) {
            const size_t d = differ(read(p, m), read(q, m), inf);
            if (d) std::printf("drafter tail %s, %s, kind %d, T %d: %zu values differ\n", what, f16 ? "fp16" : "bf16", kind, T, d);
            n += d; bad += d != 0; ++cases;
        };
        CK(cudaMemcpyAsync(o[2], x, N * 2, cudaMemcpyDeviceToDevice, st));
        nc_add_bf16(B(x), B(a), B(o[0]), (int64_t) N, st);
        nc_rmsnorm_bf16(B(o[0]), B(w), B(o[1]), T, H, eps, st);
        nano_add_rmsnorm(o[2], a, w, o[6], T, H, eps, st);
        same("sum", o[0], o[2], N); if (kind != 4) same("sum's norm", o[1], o[6], N);
        nc_add_bf16(B(a), B(b), B(o[3]), (int64_t) N, st);
        nc_add_bf16(B(x), B(o[3]), B(o[4]), (int64_t) N, st);
        nc_rmsnorm_bf16(B(o[4]), B(w), B(o[5]), T, H, eps, st);
        nano_add2_rmsnorm(x, a, b, nullptr, w, o[6], T, H, eps, st);
        if (kind != 4) same("two sums' norm", o[5], o[6], N);
        CK(cudaMemcpyAsync(o[2], x, N * 2, cudaMemcpyDeviceToDevice, st));
        nano_add_rmsnorm(o[2], a, w, o[3], T, H, eps, st);
        for (int row = 0; row < T; row += T > 8 ? 37 : 1) {
            const int32_t* rd = up(std::vector<int32_t>{row});
            nano_rmsnorm_row(o[4], rd, w, o[5], H, eps, st);
            nano_add2_rmsnorm(x, a, b, rd, w, o[6], T, H, eps, st);
            same("one row", o[5], o[6], H);
            // the row's activations for the drafter's head: nano_planes_upper makes the old ones from the stored row
            bad += !nano_planes_upper(planes, o[6], lg[0], H, kRows, 1, act[0], st);
            CK(cudaMemsetAsync(act[1], 0xAB, ab, st));
            nano_add2_rmsnorm(x, a, b, rd, w, o[5], T, H, eps, st, act[1]);
            same("one row beside its activations", o[6], o[5], H);
            bad += !nano_planes_upper(planes, nullptr, lg[1], H, kRows, 1, act[1], st, true);
            const size_t d = act_differ(act[0], act[1]) + f32_differ(lg[0], lg[1], kRows);
            if (d) std::printf("drafter tail activations, %s, kind %d, T %d, row %d: %zu differ\n", f16 ? "fp16" : "bf16", kind, T, row, d);
            n += d; bad += d != 0; ++cases;
            nano_rmsnorm_row(o[0], rd, w, o[5], H, eps, st);
            same("sum's norm, one row", o[5], o[3] + (size_t) row * H, H);
        }
        if (f16 && kind == 0 && T == 1) {
            char t[64];
            const double p = us([&] { nc_add_bf16(B(a), B(b), B(o[3]), (int64_t) N, st); nc_add_bf16(B(x), B(o[3]), B(o[4]), (int64_t) N, st); nc_rmsnorm_bf16(B(o[4]), B(w), B(o[5]), T, H, eps, st); });
            const double q = us([&] { nano_add2_rmsnorm(x, a, b, nullptr, w, o[6], T, H, eps, st); });
            std::snprintf(t, sizeof t, "  T1 %.1f -> %.1f", p, q); times += t;
        }
        release(keep);
    }
    g_act_f16 = true;
    release(all);
    std::printf("drafter tail (sums and norms)              %4d cases, %zu differing values; us%s\n", cases, n, times.c_str());
}

// a draft step's end: the token, the draft and its probability in mapped words, forced or not
void select() {
    namespace sk = strata::kernels;
    size_t n = 0; int cases = 0;
    void* hp = nullptr; void* dp = nullptr;
    CK(cudaHostAlloc(&hp, 256, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&dp, hp, 0));
    int32_t *h = static_cast<int32_t*>(hp), *d = static_cast<int32_t*>(dp);   // words 0-15 force, 16-31 out, 32-47 out_p
    const size_t keep = held.size();
    int32_t* tok = static_cast<int32_t*>(alloc(16));
    const int32_t* row0 = up(std::vector<int32_t>{0});
    const uint32_t odd[6] = {0x3f800000u, 0u, 0x80000000u, 0x7fc00000u, 0x7f800000u, 1u};
    for (int c = 0; c < 200; ++c) {
        const int j = c % 16;
        float pv; const uint32_t pb = c % 3 ? odd[rng() % 6] : (rng() & 0x3f7fffffu); std::memcpy(&pv, &pb, 4);
        const int32_t *id = up(std::vector<int32_t>{(int32_t) (rng() % 262144)}); const float* prob = up(std::vector<float>{pv});
        int32_t got[2][49];
        for (int k = 0; k < 2; ++k) {
            for (int i = 0; i < 48; ++i) h[i] = i < 16 ? (i == j ? (c % 4 == 0 ? 0 : c % 4 == 1 ? -1 : c % 4 == 2 ? 262143 : -7) : 1000 + i) : -1;
            CK(cudaMemsetAsync(tok, 0xAB, 4, st));
            if (k) nk::nano_select_force(id, prob, tok, reinterpret_cast<float*>(d + 32), d + 16, d, j, st);
            else { sk::mtp_select(nullptr, 0, id, row0, nullptr, tok, d + 16, j, st, prob, reinterpret_cast<float*>(d + 32)); sk::force_token(tok, d, j, st); }
            CK(cudaStreamSynchronize(st));
            std::memcpy(got[k], h, 48 * 4); CK(cudaMemcpy(&got[k][48], tok, 4, cudaMemcpyDeviceToHost));
        }
        const bool off = std::memcmp(got[0], got[1], sizeof got[0]) != 0 || got[1][16 + j] < 0;
        if (off) std::printf("drafter select case %d: differs\n", c);
        n += off; bad += off; ++cases;
        release(keep + 2);
    }
    const int32_t* id = up(std::vector<int32_t>{5}); const float* prob = up(std::vector<float>{0.5f});
    const double a = us([&] { sk::mtp_select(nullptr, 0, id, row0, nullptr, tok, d + 16, 0, st, prob, reinterpret_cast<float*>(d + 32)); sk::force_token(tok, d, 0, st); });
    const double b = us([&] { nk::nano_select_force(id, prob, tok, reinterpret_cast<float*>(d + 32), d + 16, d, 0, st); });
    release(keep);
    CK(cudaFreeHost(hp));
    std::printf("drafter select and force                   %4d cases, %zu differ; us %.1f -> %.1f\n", cases, n, a, b);
}

// a prompt piece: only the rows' K, V and indexer keys are kept
void prompt_rows(Model& m) {
    size_t n = 0, wrote = 0; int cases = 0;
    const auto start = read(m.start, m.cache);
    std::string err, times;
    for (int kind = 0; kind < 4; ++kind) for (int T : {1, 2, 3, 7, 8, 9, 16, 17, 31, 32, 33, 63, 64, 65, 100, 128, 129, 255, 256}) for (int pos : {0, 1, 2040, 9000, kCells - T}) {
        if (kind > 0 && pos == 1) continue;
        const size_t keep = held.size();
        MtpCtx c = context(m, up(half(gen((size_t) T * H, 1.0f, kind))), up(half(gen((size_t) T * H, 2.0f, kind))));
        std::vector<uint16_t> r[2];
        for (int k = 0; k < 2; ++k) {
            CK(cudaMemcpyAsync(m.dsa.k, m.start, m.cache * 2, cudaMemcpyDeviceToDevice, st));
            MtpCtx l = live(m, c, cases % 2);
            must(k ? mtp_block(l, T, pos, nullptr, err) : nano_drafter_before::mtp_block(c, T, pos, nullptr, err), err);
            r[k] = read(m.dsa.k, m.cache);
        }
        const size_t d = differ(r[0], r[1]);
        if (d) std::printf("drafter prompt kind %d T %d at %d: %zu values differ\n", kind, T, pos, d);
        n += d; bad += d != 0; ++cases;
        wrote += differ(r[0], start) > 0;
        if (kind == 0 && pos == 9000 && (T == 8 || T == 64 || T == 256)) {
            char t[64];
            MtpCtx l = live(m, c, 0);
            const double a = us([&] { nano_drafter_before::mtp_block(c, T, pos, nullptr, err); }), b = us([&] { mtp_block(l, T, pos, nullptr, err); });
            std::snprintf(t, sizeof t, "  T%d %.1f -> %.1f", T, a, b); times += t;
        }
        release(keep);
    }
    {   // a piece longer than the scratch holds, and a call with an output longer than a window, are refused
        MtpCtx c = context(m, m.start, m.start), l = live(m, c, 0);
        const bool wide = mtp_block(l, kPromptRows + 1, 0, nullptr, err);
        l.h_out = m.start;
        if (wide || mtp_block(l, kWindows[0] + 1, 0, nullptr, err)) { std::printf("drafter prompt: rows past the scratch were taken\n"); ++bad; }
    }
    if (wrote != (size_t) cases) { std::printf("drafter prompt: %zu of %d cases wrote cells\n", wrote, cases); ++bad; }
    std::printf("drafter prompt pass (K, V, indexer keys)   %4d cases, %zu differing values; us%s\n", cases, n, times.c_str());
}

// a round over T rows, the position on the device: the rows' cells, and row a's h
void rounds(Model& m) {
    size_t n = 0; int cases = 0;
    std::string err, times;
    uint16_t* out = static_cast<uint16_t*>(alloc((size_t) 8 * H * 2));
    for (int kind = 0; kind < 4; ++kind) for (int T = 1; T <= 8; ++T) for (int pos : {0, 5, 2039, 2046, 2047, 2048, 6000, 9000, kCells - T}) for (int a = T - 1; a >= 0; a -= 3) {
        const size_t keep = held.size();
        MtpCtx c = context(m, up(half(gen((size_t) T * H, 1.0f, kind))), up(half(gen((size_t) T * H, 2.0f, kind))));
        const int32_t *pd = up(std::vector<int32_t>{pos, 0, 0, 0}), *rd = up(std::vector<int32_t>{a, 0, pos + a, 0});
        c.h_out = out;
        std::vector<uint16_t> r[2];
        for (int k = 0; k < 2; ++k) {
            CK(cudaMemcpyAsync(m.dsa.k, m.start, m.cache * 2, cudaMemcpyDeviceToDevice, st)); CK(cudaMemsetAsync(out, 0xAB, (size_t) 8 * H * 2, st));
            const bool last = k == 1 && T > 1 && T <= c.kRowwise && a == T - 1;
            c.h_row = T > 1 && !last ? rd : nullptr;
            c.last_pos = last ? rd + 2 : nullptr;   // as the engine: the last row is all the new round runs
            MtpCtx l = live(m, c, T > kWindows[0] ? 1 : cases % 2);
            must(k ? mtp_block(l, T, 0, pd, err) : nano_drafter_before::mtp_block(c, T, 0, pd, err), err);
            r[k] = read(m.dsa.k, m.cache);
            const auto h = read(out, H);
            r[k].insert(r[k].end(), h.begin(), h.end());
        }
        const size_t d = differ(r[0], r[1]);
        if (d) std::printf("drafter round kind %d T %d row %d at %d: %zu values differ\n", kind, T, a, pos, d);
        n += d; bad += d != 0; ++cases;
        if (kind == 0 && pos == 9000 && a == T - 1 && T <= 4) {
            char t[64];
            MtpCtx o = c, l = live(m, c, 0);
            o.h_row = T > 1 ? rd : nullptr; o.last_pos = nullptr;
            const double x = us([&] { nano_drafter_before::mtp_block(o, T, 0, pd, err); }), y = us([&] { mtp_block(l, T, 0, pd, err); });
            std::snprintf(t, sizeof t, "  T%d %.1f -> %.1f", T, x, y); times += t;
        }
        release(keep);
    }
    std::printf("drafter round (cells and h)                %4d cases, %zu differing values; us%s\n", cases, n, times.c_str());
}
}  // namespace

/// Differences found (0: all the same bits).  The current device; in a process of its own (the switches are read once).
int nano_drafter_parity() {
#if defined(_WIN32)
    _putenv_s("STRATA_WMMA_GEMM", "1");   // the prompt's products on matrix cores, as the engine runs
#else
    setenv("STRATA_WMMA_GEMM", "1", 1);
#endif
    g_act_f16 = true; g_kv_f16 = true;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    tail();
    select();
    {
        Model m;
        model(m);
        prompt_rows(m);
        rounds(m);
        CK(cudaStreamSynchronize(st));
        gpu_expert_runner_destroy(m.runner);
        scratch_destroy(m.s);
        for (int i = 0; i < 2; ++i) { gpu_expert_runner_destroy(m.live_runner[i]); scratch_destroy(m.live[i]); }
    }
    release(0);
    CK(cudaStreamDestroy(st));
    g_act_f16 = false; g_kv_f16 = false;
    return bad;
}
