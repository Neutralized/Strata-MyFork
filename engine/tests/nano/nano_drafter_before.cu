// tests/nano/nano_drafter_before.cu - the drafter's block (nano::mtp_block with its DSA mixer) as src/nano/nano_block.cu had it before a
// prompt pass kept K, V and indexer keys only and a round ran its last row only: those functions word for word.  Compared by nano_drafter_parity.cu.
#include "strata/nano/embed_head.hpp"
#include "strata/nano/expert_runner_ref.hpp"
#include "strata/nano/layer_api.hpp"
#include "strata/nano/scratch.hpp"
#include "strata/nano/weights.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "nano_kernels.cuh"
#include "nano_select_before.hpp"
#include "nano_joined.hpp"
#include "strata/nano/f32_mid.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#pragma clang fp contract(fast) reciprocal(on)

namespace nano_drafter_before {
using namespace strata::nano;
using namespace strata::nano::nk;
namespace {

using bf = __nv_bfloat16;
inline bf* B(uint16_t* p) { return reinterpret_cast<bf*>(p); }
inline const bf* B(const uint16_t* p) { return reinterpret_cast<const bf*>(p); }
inline const uint16_t* U(const bf* p) { return reinterpret_cast<const uint16_t*>(p); }
inline const uint16_t* U(const uint16_t* p) { return p; }

constexpr int H = kHidden, R = kStreams;
static_assert(3 * 2 * H <= kGdpFusedRows && 2 * kGdpO <= kGdpQ && 2 * (kGdpVHeads + kGdpBeta) <= kMtpEhIn, "nano: a prompt's F32 rows");
constexpr int kIdxTile = 32;   // UP GpuCtx::IDX_TILE

NcLinearWeight lin(const QMat& m) {
    NcLinearWeight w;
    w.qtype = (m.type == kGgufF32) ? NcQuantType::F32 : (m.type == kGgufBF16) ? NcQuantType::F32_IN_BF16 : NcQuantType::Q8_0;
    w.raw = const_cast<uint8_t*>(m.d);
    w.N = m.rows;
    w.K = m.cols;
    return w;
}

NanoLinBufs lin_bufs(Scratch& s) {
    NanoLinBufs b;
    b.deq = B(s.deq);
    b.deq_elems = s.deq_elems;
    b.f32 = s.lin_f32;
    b.f32_elems = s.lin_f32_elems;
    b.xq = s.lin_xq;
    b.xq_bytes = s.lin_xq_bytes;
    return b;
}

/// One block call's stream, scratch and BLAS handle (UP GpuCtx g).
/// NANO: the Q8_0 linears run on the Qwen4 kernels (nano_q8_linear); the F32 ones (router, the MTP indexer.proj) and
/// anything those do not take stay on UP's nc_linear.  `q_src`: the input whose q8_1 blocks lin_xq holds (T <= 8), so
/// several projections of one input quantize it once.  Valid because within one block call no buffer is rewritten
/// after a linear has read it (each stage writes its input, then only reads it); a new Run starts empty.
struct Run {
    cudaStream_t st;
    Scratch& s;
    cublasHandle_t h;
    int T;
    const bf* q_src = nullptr;
    int q_K = 0;
    void linear(const bf* A, const QMat& W, bf* C, float act = 0.0f) {   // C in the activations' format
        const NcLinearWeight lw = lin(W);
        const bool ready = T <= kNanoNarrowT && A == q_src && q_K == lw.K;
        if (nano_q8_linear(A, lw, C, nullptr, T, lin_bufs(s), st, ready, nullptr, act)) {
            if (T <= kNanoNarrowT) { q_src = A; q_K = lw.K; }
            return;
        }
        if (act > 0.0f || nano_act_f16()) no_path(lw);
        nc_linear(h, A, lw, C, T, B(s.deq), st, nullptr, s.act_q8, s.deq_elems);
    }
    [[noreturn]] void no_path(const NcLinearWeight& w) {
        std::fprintf(stderr, "[nano] FATAL: a product of the F32 / fp16 path was refused (type %d, N %d K %d, %d rows, last error %d)\n", (int) w.qtype, w.N, w.K, T, (int) cudaPeekAtLastError());
        std::abort();
    }
    /// the product in one 16-bit format of the caller's choice (the attention's q, K, V, the indexer's rows): f16, else bf16
    void linear_as(const bf* A, const QMat& W, bf* C, bool f16) {
        const NcLinearWeight lw = lin(W);
        if (!nano_act_f16() && !f16) { linear(A, W, C); return; }
        if (lw.qtype != NcQuantType::Q8_0 && nano_act_f16()) {
            nano_linear_h16(A, lw, C, nullptr, T, st);
            if (f16) nano_bf16_to_f16(C, (int64_t) T * lw.N, st);
            return;
        }
        linear_split6(A, W, nano_act_f16() ? nullptr : C, NanoSplit6{{C}, {lw.N}, f16 ? 1u : 0u});
    }
    /// f32_mid: this call keeps its layers' updates in F32 (windows of up to 8 rows on nano_q8x's F32 sums, prompts on the matrix cores')
    bool mid() const {
        return f32_mid() && nano_linear_mode() != 0 && (T <= kNanoNarrowT ? s.w_mix != nullptr && nano_q8x_on() : nano_prompt_wmma());
    }
    // where a call's F32 rows live.  A prompt has no buffers of its own for them: the three updates lie in the fused GDP product (18528
    // bf16 a row, 9216 F32 needed), which a call that splits its products never writes and the DSA scores leave before the mixer's last
    // product; the SSM's output takes the q rows once the convolution has read them; the gates the drafter's input, idle in the trunk.
    float* u_mix() const { return T <= kNanoNarrowT ? s.w_mix : reinterpret_cast<float*>(s.gdp_fused); }
    float* u_shared() const { return T <= kNanoNarrowT ? s.w_shared : reinterpret_cast<float*>(s.gdp_fused) + (size_t) T * H; }
    float* u_routed() const { return T <= kNanoNarrowT ? s.w_routed : reinterpret_cast<float*>(s.gdp_fused) + (size_t) 2 * T * H; }
    float* gdp_o32() const { return T <= kNanoNarrowT ? s.w_gdp_o : reinterpret_cast<float*>(s.gdp_q); }
    float* gates() const { return T <= kNanoNarrowT ? s.w_decay : reinterpret_cast<float*>(s.mtp_concat); }
    float* gates_b() const { return T <= kNanoNarrowT ? s.w_beta : reinterpret_cast<float*>(s.mtp_concat) + (size_t) T * kGdpVHeads; }
    /// a layer's last projection: into C32 as F32 when given, else into C as bf16
    void linear_out(const bf* A, const QMat& W, bf* C, float* C32) {
        if (C32) linear_f32(A, W, C32);
        else linear(A, W, C);
    }
    /// an up projection and its clamped ReLU^2: in one launch rounded once (f32_mid), else the product in bf16, then the activation
    void linear_act(const bf* A, const QMat& W, bf* C, int n) {
        const NcLinearWeight lw = lin(W);
        if (mid() && lw.qtype == NcQuantType::Q8_0) { linear(A, W, C, kClamp); return; }
        linear(A, W, C);
        nc_clamped_relu2_inplace(C, (int64_t) T * n, kClamp, st, nullptr, n);
    }
    // FIX E1 (STRATA_NANO_SPLIT_EPI): the product's columns straight into the split buffers; where nano_q8_linear declines, UP's
    // linear into `fused` and nc_split_6_bf16 as before.  The same bits either way.
    void linear_split6(const bf* A, const QMat& W, bf* fused, const NanoSplit6& sp) {
        const NcLinearWeight lw = lin(W);
        const bool ready = T <= kNanoNarrowT && A == q_src && q_K == lw.K;
        if (nano_q8_linear(A, lw, fused, nullptr, T, lin_bufs(s), st, ready, &sp)) {
            if (T <= kNanoNarrowT) { q_src = A; q_K = lw.K; }
            return;
        }
        if (sp.wide || nano_act_f16() || fused == nullptr) no_path(lw);
        nc_linear(h, A, lw, fused, T, B(s.deq), st, nullptr, s.act_q8, s.deq_elems);
        if (fused != sp.o[0]) nc_split_6_bf16(fused, sp.o[0], sp.d[0], sp.o[1], sp.d[1], sp.o[2], sp.d[2], sp.o[3], sp.d[3], sp.o[4], sp.d[4], sp.o[5], sp.d[5], T, st);
        for (int i = 0; i < 6; ++i)
            if ((sp.half >> i) & 1u) nano_bf16_to_f16(sp.o[i], (int64_t) T * sp.d[i], st);   // rounded twice: the fallback only
    }
    void linear_f32(const bf* A, const QMat& W, float* C) {
        const NcLinearWeight lw = lin(W);
        if (nano_q8_linear(A, lw, nullptr, C, T, lin_bufs(s), st, T <= kNanoNarrowT && A == q_src && q_K == lw.K)) {
            if (T <= kNanoNarrowT) { q_src = A; q_K = lw.K; }
            return;
        }
        if (nano_act_f16() && lw.qtype != NcQuantType::F32_IN_BF16) { nano_linear_h16(A, lw, nullptr, C, T, st); return; }
        nc_linear_f32(h, A, lw, C, T, B(s.deq), st, nullptr, s.act_q8, s.deq_elems);
    }
};

// STRATA_NANO_DSA_CHECK=1 (test only, slow): the 32-row kernels select the same prompt rows again (into the idle dense_inter) and the
// differing keys go to stderr: how many, how far their scores are from the row's threshold, those scores' own rounding error
// (both relative to the threshold), and in how many of the rows the exact scores are for the new choice.
bool dsa_check_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_NANO_DSA_CHECK"); return e != nullptr && e[0] == '1'; }();
    return on;
}
void dsa_check(Run& r, const DsaStateRef& c, const bf* p_iw, int pos_start) {
    Scratch& s = r.s;
    int32_t* old = reinterpret_cast<int32_t*>(s.dense_inter);   // [32][2048]: dense_inter holds it from T = 32 on
    float* res = reinterpret_cast<float*>(old + (size_t) kIdxTile * kIdxTopK);
    double keys = 0, diff = 0;
    for (int t0 = 0; t0 + kIdxTile <= r.T; t0 += kIdxTile) {
        const bf *q = B(s.idx_q) + (size_t) t0 * kIdxHeads * kIdxDim, *w = p_iw + (size_t) t0 * kIdxHeads;
        nc_dsa_indexer_topk(q, w, B(c.idx_k), s.idx_scores, old, pos_start + t0, kIdxTile, kIdxHeads, kIdxDim, kIdxTopK, r.st,
                            s.idx_topk_scratch, false);
        nano_dsa_topk_diff(q, w, B(c.idx_k), s.idx_scores, pos_start + t0 + kIdxTile, old, s.idx_topk + (size_t) t0 * kIdxTopK, pos_start + t0,
                           kIdxTile, kIdxTopK, res, r.st);
        float h[4 * kIdxTile] = {};
        cudaStreamSynchronize(r.st);
        cudaMemcpy(h, res, sizeof h, cudaMemcpyDeviceToHost);
        for (int i = 0; i < kIdxTile; ++i) {
            if (h[4 * i] == 0) continue;
            diff += h[4 * i];
            std::fprintf(stderr, "nano dsa check: row %d: %.0f keys, gap %.2g, old scores' error %.2g, exact order for the %s\n", pos_start + t0 + i,
                         h[4 * i], h[4 * i + 1], h[4 * i + 2], h[4 * i + 3] > 0 ? "new" : "old");
        }
        keys += (double) kIdxTile * kIdxTopK;
    }
    std::fprintf(stderr, "nano dsa check: pos %d rows %d: %.0f of %.0f keys differ\n", pos_start, r.T, diff, keys);
}

// STRATA_NANO_KV_RANGE=1 (test only, slow): per prompt call the largest |q|, |K|, |V|, |indexer key| and the share of nonzero values under
// 2^-14, where fp16 starts to lose bits (bf16 runs: the values as they are)
void kv_range(Run& r, const char* what, const bf* x, int64_t n, bool f16) {
    static const bool on = [] { const char* e = std::getenv("STRATA_NANO_KV_RANGE"); return e != nullptr && e[0] == '1'; }();
    if (!on || f16) return;
    std::vector<uint16_t> h((size_t) n);
    cudaStreamSynchronize(r.st);
    cudaMemcpy(h.data(), x, (size_t) n * 2, cudaMemcpyDeviceToHost);
    float mx = 0; int64_t small = 0, nz = 0;
    for (const uint16_t v : h) {
        const uint32_t b = (uint32_t) (v & 0x7FFF) << 16; float f; std::memcpy(&f, &b, 4);
        mx = std::max(mx, f); nz += f != 0; small += f != 0 && f < 6.103515625e-05f;
    }
    std::fprintf(stderr, "nano kv range: %s rows %d largest %.4g under 2^-14 %.6f %%\n", what, r.T, mx, nz ? 100.0 * (double) small / (double) nz : 0.0);
}
[[noreturn]] void kv_f16_unread(const char* what) {   // a bf16 kernel must never read fp16 cells
    std::fprintf(stderr, "[nano] FATAL: %s has no fp16 K/V path\n", what);
    std::abort();
}
bool dsa_pre_on() {   // STRATA_NANO_DSA_PRE=0: a window's K/V append, key LayerNorm, key append and query LayerNorm as four launches again
    static const bool on = [] { const char* e = std::getenv("STRATA_NANO_DSA_PRE"); return e == nullptr || e[0] != '0'; }();
    return on;
}

// ---- UP run_dsa_mixer (nc_engine.cu:2044-2132), bf16 KV; HIP: no tensor-core paths
// NANO pos_d (captured windows): the position comes from pos_d[0] on the device.  Then the indexer always runs (scores
// and ordered top-k over the capacity, nano_dsa_indexer_topk_dev) and the MQA kernel picks sparse vs dense on the device
// (pos + T > 2048), so one graph serves every position; the outputs equal the host-pos0 path's bit for bit with
// STRATA_NANO_MQA_WIN=0 (else the window's attention sums in another order: tests/nano/nano_parity test_pos_d needs that switch).
void dsa_mixer(Run& r, const DsaWeights& d, const DsaStateRef& c, const bf* x_in, bf* x_out, int pos_start,
               const int32_t* pos_d, float* x32 = nullptr) {   // x32: the output as F32 there instead
    Scratch& s = r.s;
    const int T = r.T;
    const int q_dim = kDsaQ, kv_dim = kDsaKvHeads * kDsaHeadDim, idx_k_dim = kIdxDim, idx_w_dim = kIdxHeads;
    const bf* p_q = B(s.dsa_q);
    const bf* p_k = B(s.dsa_k);
    const bf* p_v = B(s.dsa_v);
    const bf* p_ik = B(s.idx_k);
    const bf* p_iw = B(s.idx_w);

    const bool fused = (bool) d.in_fused;   // UP fused_in_mode 5, else 0
    const bool f16 = nano_kv_f16();   // --kv fp16: q, K, V, the indexer's keys, queries and head weights; only nano_dsa.cu's kernels read them
    const bool wmma = pos_d == nullptr && (T > strata::kernels::kVerifyNarrowT || f16 || nano_act_f16()) && nano_dsa_wmma_on();   // prompt rows (nano_dsa.cu)
    const bool a16 = nano_act_f16();
    if ((f16 || a16) && !wmma && pos_d == nullptr) kv_f16_unread("a prompt call without matrix cores");
    static const bool split_in = [] { const char* e = std::getenv("STRATA_NANO_SPLIT_EPI"); return e == nullptr || e[0] != '0'; }();
    if (fused || (bool) d.in_four) {
        const QMat& in = fused ? d.in_fused : d.in_four;
        const int w_dim = fused ? idx_w_dim : 0;   // in_four: the weights' projection runs below
        if (T == 1 && !f16 && !a16) {
            r.linear(x_in, in, B(s.dsa_fused));
            p_q = B(s.dsa_fused);
            p_k = p_q + q_dim;
            p_v = p_k + kv_dim;
            p_ik = p_v + kv_dim;
            if (fused) p_iw = p_ik + idx_k_dim;
        } else if (split_in || !fused || f16 || a16) {   // the product's columns straight into the five buffers
            const NanoSplit6 sp{{B(s.dsa_q), B(s.dsa_k), B(s.dsa_v), B(s.idx_k), B(s.idx_w), nullptr}, {q_dim, kv_dim, kv_dim, idx_k_dim, w_dim, 0}, f16 ? 31u : 0u};
            r.linear_split6(x_in, in, B(s.dsa_fused), sp);
        } else {
            r.linear(x_in, d.in_fused, B(s.dsa_fused));
            nc_split_5_bf16(B(s.dsa_fused), B(s.dsa_q), q_dim, B(s.dsa_k), kv_dim, B(s.dsa_v), kv_dim, B(s.idx_k), idx_k_dim,
                            B(s.idx_w), idx_w_dim, T, r.st);
        }
    } else {
        r.linear_as(x_in, d.wq, B(s.dsa_q), f16);
        r.linear_as(x_in, d.wk, B(s.dsa_k), f16);
        r.linear_as(x_in, d.wv, B(s.dsa_v), f16);
        r.linear_as(x_in, d.idx_wk, B(s.idx_k), f16);
    }
    if (pos_d == nullptr) {
        kv_range(r, "q", p_q, (int64_t) T * q_dim, f16);
        kv_range(r, "k", p_k, (int64_t) T * kv_dim, f16);
        kv_range(r, "v", p_v, (int64_t) T * kv_dim, f16);
        kv_range(r, "idx_k", p_ik, (int64_t) T * idx_k_dim, f16);
    }

    // NANO KV streaming (DsaStreamRef): the K/V cells live in the host copy; the readers below read the prompt's staging
    // pool (`staged`, identity layout) or the VRAM slots through the residency map after kv_stream_resolve_nano.
    const bool streamed = c.stream.on();
    const bool staged = streamed && c.stage_k != nullptr;
    uint16_t* kc = staged ? c.stage_k : c.k;
    uint16_t* vc = staged ? c.stage_v : c.v;
    const bool pre = pos_d != nullptr && !staged && T <= strata::kernels::kVerifyNarrowT && dsa_pre_on();
    if (pre)   // the four launches below and the query's LayerNorm in one
        nano_dsa_window_pre(p_k, p_v, streamed ? c.stream.host_k : nullptr, streamed ? c.stream.host_v : nullptr, c.k, c.v,
                            streamed ? c.stream.page_table : nullptr, p_ik, B(d.idx_k_norm_w), B(d.idx_k_norm_b), B(c.idx_k), x_in,
                            B(d.idx_q_norm_w), B(d.idx_q_norm_b), B(s.idx_qin), pos_d, T, H, kDsaNormEps, f16, r.st);
    else if (pos_d == nullptr) {   // a prompt: the three launches below in one
        static_assert(kIdxDim == 128 && kDsaHeadDim == 256, "nano_dsa_prompt_pre's row sizes");
        const bool host = streamed && !(staged && c.stage_host_by_dma);
        nano_dsa_prompt_pre(p_k, p_v, host ? c.stream.host_k : nullptr, host ? c.stream.host_v : nullptr, staged ? c.stage_k : nullptr,
                            staged ? c.stage_v : nullptr, c.k, c.v, streamed ? c.stream.page_table : nullptr, p_ik, B(d.idx_k_norm_w),
                            B(d.idx_k_norm_b), B(c.idx_k), pos_start, T, kDsaNormEps, f16, r.st);
        kv_range(r, "idx_k normed", B(c.idx_k) + (int64_t) pos_start * idx_k_dim, (int64_t) T * idx_k_dim, f16);
    } else if (streamed)
        nano_kv_append_stream(p_k, p_v, staged && c.stage_host_by_dma ? nullptr : c.stream.host_k,
                              staged && c.stage_host_by_dma ? nullptr : c.stream.host_v, staged ? c.stage_k : nullptr,
                              staged ? c.stage_v : nullptr, c.k, c.v, c.stream.page_table, pos_start, T, kDsaHeadDim, r.st, pos_d);
    else nc_kv_cache_append(p_k, p_v, c.k, c.v, pos_start, T, kDsaHeadDim, r.st, NcKvType::BF16, pos_d);
    if (!pre && pos_d != nullptr) {
        nc_layernorm_bf16(p_ik, B(d.idx_k_norm_w), B(d.idx_k_norm_b), B(s.idx_kn), T, idx_k_dim, kDsaNormEps, r.st, nullptr, f16);
        nc_idx_k_cache_append(B(s.idx_kn), B(c.idx_k), pos_start, T, idx_k_dim, r.st, pos_d);
    }
    auto idx_query = [&] {   // the indexer's queries from idx_qin, in the format of its keys
        r.linear_as(B(s.idx_qin), d.idx_wq_b, B(s.idx_q), f16);
    };

    const int32_t* sparse_ptr = nullptr;
    if (pos_d) {   // NANO
        if (!fused) r.linear_as(x_in, d.idx_proj, B(s.idx_w), f16);
        if (!pre) nc_layernorm_bf16(x_in, B(d.idx_q_norm_w), B(d.idx_q_norm_b), B(s.idx_qin), T, H, kDsaNormEps, r.st, nullptr, a16);
        idx_query();
        const bool sel = nano_dsa_window(B(s.idx_q), p_iw, B(c.idx_k), s.idx_scores, s.idx_topk, pos_d, T, (int) c.capacity, kIdxTopK, r.st);
        if (!sel && f16) kv_f16_unread("this window's selection");
        if (!sel)
            nano_dsa_indexer_topk_dev(B(s.idx_q), p_iw, B(c.idx_k), s.idx_scores, s.idx_topk, pos_d, T, (int) c.capacity, kIdxHeads,
                                      kIdxDim, kIdxTopK, r.st);
        sparse_ptr = s.idx_topk;
    } else if (pos_start + T > kIdxTopK) {
        if (!fused) r.linear_as(x_in, d.idx_proj, B(s.idx_w), f16);
        nc_layernorm_bf16(x_in, B(d.idx_q_norm_w), B(d.idx_q_norm_b), B(s.idx_qin), T, H, kDsaNormEps, r.st, nullptr, a16);
        idx_query();
        const int idx_q_stride = kIdxHeads * kIdxDim;
        // prompt rows on matrix cores: as many rows a launch as the score buffer holds.  A DSA block leaves the scratch's GDP part
        // idle (gdp_fused .. gdp_onorm, 114 KB a row), so the scores go there: no memory of their own, and a few long launches
        // instead of one score / select pair per 32 rows
        const int stride = (pos_start + T + 63) & ~63;
        const size_t score_floats = (size_t) (reinterpret_cast<uint8_t*>(s.dsa_fused) - reinterpret_cast<uint8_t*>(s.gdp_fused)) / 4;
        const int rows = wmma ? (int) std::min<size_t>((size_t) T, score_floats / (size_t) stride / 16 * 16) : 0;
        if (rows >= std::min(T, 16)) {
            float* scores = reinterpret_cast<float*>(s.gdp_fused);
            for (int t0 = 0; t0 < T; t0 += rows) {
                const int tc = std::min(rows, T - t0);
                nano_dsa_scores_wmma(B(s.idx_q) + (size_t) t0 * idx_q_stride, p_iw + (size_t) t0 * idx_w_dim, B(c.idx_k), scores, stride,
                                     pos_start + t0, tc, r.st);
                nano_dsa_topk_rows(scores, stride, s.idx_topk + (size_t) t0 * kIdxTopK, pos_start + t0, tc, kIdxTopK, r.st);
            }
            if (dsa_check_on() && !f16) dsa_check(r, c, p_iw, pos_start);
        } else for (int t0 = 0; t0 < T; t0 += kIdxTile) {
            const int tc = std::min(kIdxTile, T - t0);
            if (f16) {   // a small scratch: the score buffer of the 32-row kernels, the matrix-core kernels on it
                const int cap = (int) c.capacity;
                nano_dsa_scores_wmma(B(s.idx_q) + (size_t) t0 * idx_q_stride, p_iw + (size_t) t0 * idx_w_dim, B(c.idx_k), s.idx_scores, cap,
                                     pos_start + t0, tc, r.st);
                nano_dsa_topk_rows(s.idx_scores, cap, s.idx_topk + (size_t) t0 * kIdxTopK, pos_start + t0, tc, kIdxTopK, r.st);
                continue;
            }
            nc_dsa_indexer_topk(B(s.idx_q) + (size_t) t0 * idx_q_stride, p_iw + (size_t) t0 * idx_w_dim, B(c.idx_k),
                                s.idx_scores, s.idx_topk + (size_t) t0 * kIdxTopK, pos_start + t0, tc, kIdxHeads, kIdxDim,
                                kIdxTopK, r.st, s.idx_topk_scratch, false);
        }
        sparse_ptr = s.idx_topk;
    }

    if (wmma && streamed && !staged) {
        // NANO KV streaming, a prompt call that does not stage (Prefill's nano_kv_resolve_rows, or a history that fits the slots):
        // the rows in groups whose cells fit the slots at once (n_slots / topk rows - the worst case is every row selecting cells
        // no other row selects - or all rows when pos + T <= n_slots),
        // each group resolved, then attended through the page table.  k_nano_mqa_wmma is one block a row and a row's value does
        // not depend on the others, so the groups give the bits the whole call gives.  (No QSA counterpart: Qwen stages every
        // prompt chunk; Nano's per-row attention kernel can read through the map, which makes a short agent turn cost its own
        // selected cells instead of the whole history over PCIe.)
        strata::kernels::KvStreamMap m;
        m.page_table = c.stream.page_table;
        m.slot_block = c.stream.slot_block;
        m.slot_stamp = c.stream.slot_stamp;
        m.slot_ref = c.stream.slot_ref;
        m.ctl = c.stream.ctl;
        m.miss_block = c.stream.miss_block;
        m.miss_slot = c.stream.miss_slot;
        m.n_blocks = c.capacity;
        m.n_slots = c.stream.n_slots;
        // one group when every cell the call can read fits the slots (pos + T <= n_slots), else n_slots / topk rows a group
        const int G = pos_start + T <= c.stream.n_slots ? T : (int) std::max<int64_t>(1, c.stream.n_slots / kIdxTopK);
        for (int t0 = 0; t0 < T; t0 += G) {
            const int g = std::min(G, T - t0);
            const int32_t* ids = sparse_ptr ? sparse_ptr + (size_t) t0 * kIdxTopK : nullptr;
            strata::kernels::kv_stream_resolve_nano(m, c.k, c.v, c.stream.host_k, c.stream.host_v, kDsaHeadDim, ids, kIdxTopK, nullptr,
                                                    pos_start + t0, g, r.st);
            nano_mqa_wmma(p_q + (size_t) t0 * q_dim, B(c.k), B(c.v), ids, kIdxTopK, B(s.dsa_o) + (size_t) t0 * q_dim, pos_start + t0, g,
                          r.st, c.stream.page_table);
        }
        r.linear_out(B(s.dsa_o), d.wo, x_out, x32);
        return;
    }
    if (wmma) {
        nano_mqa_wmma(p_q, B(kc), B(vc), sparse_ptr, kIdxTopK, B(s.dsa_o), pos_start, T, r.st);
        r.linear_out(B(s.dsa_o), d.wo, x_out, x32);
        return;
    }
    const int mqa_max_kv = sparse_ptr ? kIdxTopK : (pos_start + T);
    const bool mqa_uses_merge = (T == 1 && mqa_max_kv >= 512);   // head_dim 256, 16 heads
    (void) mqa_uses_merge;
    const int32_t* page_table = nullptr;
    if (streamed && !staged) {   // QSA's order: after the selection, before the attention, on the same stream (capturable)
        strata::kernels::KvStreamMap m;
        m.page_table = c.stream.page_table;
        m.slot_block = c.stream.slot_block;
        m.slot_stamp = c.stream.slot_stamp;
        m.slot_ref = c.stream.slot_ref;
        m.ctl = c.stream.ctl;
        m.miss_block = c.stream.miss_block;
        m.miss_slot = c.stream.miss_slot;
        m.n_blocks = c.capacity;
        m.n_slots = c.stream.n_slots;
        strata::kernels::kv_stream_resolve_nano(m, c.k, c.v, c.stream.host_k, c.stream.host_v, kDsaHeadDim, sparse_ptr, kIdxTopK,
                                                pos_d, pos_start, T, r.st);
        page_table = c.stream.page_table;
    }
    if (nano_mqa_window(p_q, kc, vc, sparse_ptr, kIdxTopK, B(s.dsa_o), s.attn_split_o, s.attn_split_ml, pos_d, T, r.st, page_table)) {
        r.linear_out(B(s.dsa_o), d.wo, x_out, x32);
        return;
    }
    if (f16 || a16) kv_f16_unread("this window's attention");
    nc_mqa_attention(p_q, kc, vc, sparse_ptr, kIdxTopK, B(s.dsa_o), s.attn_split_o, s.attn_split_ml, pos_start, T,
                     kDsaHeads, kDsaHeadDim, r.st, nullptr, NcKvType::BF16, false, pos_d, page_table);
    r.linear_out(B(s.dsa_o), d.wo, x_out, x32);
}

// ---- UP queue_moe_router (nc_engine.cu:2281-2332): router + bias top-10 + latent_down (the host copies are the runner's)
void moe_router(Run& r, const MoeWeights& m, const bf* shortcut_in, int32_t* ids, float* wts, uint16_t* latent) {
    Scratch& s = r.s;
    r.linear_f32(shortcut_in, m.router, s.router_logits);
    nc_moe_router_topk(s.router_logits, m.exp_probs_b, ids, wts, r.T, kExperts, kTopK, kRoutedScale, true, r.st);
    r.linear(shortcut_in, m.latent_down, B(latent));
}
void moe_router(Run& r, const MoeWeights& m, const bf* shortcut_in) { moe_router(r, m, shortcut_in, r.s.topk_ids, r.s.topk_wts, r.s.latent_in); }

// ---- UP queue_moe_shared (nc_engine.cu:2334-2342)
void moe_shared(Run& r, const MoeWeights& m, const bf* ffn_in, bf* shared_out, float* x32 = nullptr) {
    Scratch& s = r.s;
    r.linear_act(ffn_in, m.shared_up, B(s.shared_inter), kSharedFF);
    r.linear_out(B(s.shared_inter), m.shared_down, shared_out, x32);
}

// ---- UP finish_moe_routed tail (nc_engine.cu:2974-2976): latent RMSNorm -> latent_up
void moe_routed_up(Run& r, const MoeWeights& m, bf* routed_out, float* x32 = nullptr) {
    Scratch& s = r.s;
    nc_rmsnorm_f32_to_bf16(s.latent_accum, B(m.routed_norm), B(s.latent_normed), r.T, kLatent, kRmsEps, r.st, nullptr);
    r.linear_out(B(s.latent_normed), m.latent_up, routed_out, x32);
}

ExpertCall expert_call(Run& r, int layer, int moe_ord) {
    ExpertCall c;
    c.layer = layer;
    c.moe_ord = moe_ord;
    c.T = r.T;
    c.latent_in = r.s.latent_in;
    c.ids = r.s.topk_ids;
    c.weights = r.s.topk_wts;
    c.latent_out = r.s.latent_accum;
    c.stream = r.st;
    return c;
}

bool check_common(Scratch* s, const LayerWeights* w, int T, std::string& err) {
    if (s == nullptr || w == nullptr) { err = "nano::block: no scratch or weights"; return false; }
    if (T < 1 || T > s->max_T) { err = "nano::block: T=" + std::to_string(T) + " outside 1.." + std::to_string(s->max_T); return false; }
    return true;
}

}  // namespace

bool mtp_block(MtpCtx& ctx, int T, int64_t pos0, const int32_t* pos_d, std::string& err) {
    if (!check_common(ctx.scratch, ctx.w, T, err)) return false;
    if (!pos_d && pos0 + T > ctx.dsa.capacity) { err = "nano::mtp_block: DSA cache too small"; return false; }
    if (pos_d && (T > strata::kernels::kVerifyNarrowT || ctx.dsa.capacity > ctx.scratch->max_ctx)) {
        err = "nano::mtp_block: device positions need T <= 8 and a DSA capacity within the scratch's max_ctx";
        return false;
    }
    const LayerWeights& m = *ctx.w;
    Scratch& s = *ctx.scratch;
    Run r{static_cast<cudaStream_t>(ctx.stream), s, static_cast<cublasHandle_t>(s.blas), T};
    const float eps = kRmsEps;

    nano_rmsnorm_concat(ctx.emb, U(m.enorm), ctx.h_in, U(m.hnorm), s.mtp_concat, T, H, eps, r.st);
    r.linear(B(s.mtp_concat), m.eh_proj, B(s.mtp_res));   // the residual from the start: x itself has no reader after the norms

    const bool has_sc = (m.moe.pre_exp_norm != nullptr);
    if (has_sc) nano_rmsnorm_two(s.mtp_res, U(m.attn_norm), s.normed, U(m.moe.pre_exp_norm), s.shortcut, T, H, eps, r.st);
    else nc_rmsnorm_bf16(B(s.mtp_res), B(m.attn_norm), B(s.normed), T, H, eps, r.st);
    ExpertCall call{};
    if (has_sc) {
        moe_router(r, m.moe, B(s.shortcut));
        call = expert_call(r, kLayers, kMoeLayers);
        if (ctx.experts.begin && !ctx.experts.begin(ctx.experts.user, call, err)) return false;
    }

    dsa_mixer(r, m.dsa, ctx.dsa, B(s.normed), B(s.mixer_out), (int) pos0, pos_d);

    nc_add_bf16(B(s.mtp_res), B(s.mixer_out), B(s.mtp_res), (int64_t) T * H, r.st);
    nc_rmsnorm_bf16(B(s.mtp_res), B(m.ffn_norm), B(s.ffn_in), T, H, eps, r.st);
    if (!has_sc) {
        moe_router(r, m.moe, B(s.ffn_in));
        call = expert_call(r, kLayers, kMoeLayers);
        if (ctx.experts.begin && !ctx.experts.begin(ctx.experts.user, call, err)) return false;
    }
    moe_shared(r, m.moe, B(s.ffn_in), B(s.shared_out));
    if (ctx.experts.finish && !ctx.experts.finish(ctx.experts.user, call, err)) return false;
    moe_routed_up(r, m.moe, B(s.routed_out));

    nc_add_bf16(B(s.routed_out), B(s.shared_out), B(s.ffn_out), (int64_t) T * H, r.st);
    nc_add_bf16(B(s.mtp_res), B(s.ffn_out), B(s.mtp_res), (int64_t) T * H, r.st);
    if (ctx.h_out != nullptr && ctx.h_row != nullptr) nano_rmsnorm_row(s.mtp_res, ctx.h_row, U(m.shared_head_norm), ctx.h_out, H, eps, r.st);
    else if (ctx.h_out != nullptr) nc_rmsnorm_bf16(B(s.mtp_res), B(m.shared_head_norm), B(ctx.h_out), T, H, eps, r.st);
    return true;
}
}  // namespace nano_drafter_before
