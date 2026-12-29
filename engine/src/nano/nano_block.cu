// src/nano/nano_block.cu - NemoChonk-Nano's block (`nano::block`), MTP block (`nano::mtp_block`), embedding / head
// read, scratch and the reference ExpertRunner.  The block body is UP's per-block sequence (src-nemochonk-base
// nc_engine.cu forward 4590-4660: pre_dispatch + sync_and_dispatch_moe + finish_moe_routed) with UP's mixers
// run_gdp_mixer (2134-2264) / run_dsa_mixer (2044-2132), queue_moe_router (2281-2332 minus the host copies),
// queue_moe_shared (2334-2342), the routed tail of finish_moe_routed (2974-2976) and run_mtp_batch (3009-3051), on the
// kernels of nano_kernels.cu.  What is not UP's: the StateMode handling (window_ro_save / commit_replay, marked NANO).
#include "strata/nano/embed_head.hpp"
#include "strata/nano/expert_runner_ref.hpp"
#include "strata/nano/layer_api.hpp"
#include "strata/nano/prompt_layout.hpp"
#include "strata/nano/scratch.hpp"
#include "strata/nano/trunk_format.hpp"
#include "strata/nano/weight_slice.hpp"
#include "strata/nano/weights.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "nano_kernels.cuh"
#include "nano_planes.hpp"
#include "nano_joined.hpp"
#include "strata/nano/f32_mid.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <new>
#include <memory>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#pragma clang fp contract(fast) reciprocal(on)

namespace strata::nano {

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
    w.qtype = (m.type == kGgufF32) ? NcQuantType::F32 : (m.type == kGgufBF16) ? NcQuantType::F32_IN_BF16 : m.type == kTrunkFp8 ? NcQuantType::TRUNK_FP8 : NcQuantType::Q8_0;
    if (w.qtype == NcQuantType::Q8_0 && m && m.type != kGgufQ8_0) {
        std::fprintf(stderr, "[nano] FATAL: no product for a matrix of type %u (%d x %d)\n", m.type, m.rows, m.cols);
        std::abort();
    }
    w.raw = const_cast<uint8_t*>(m.d);
    w.N = m.rows;
    w.K = m.cols;
    return w;
}

/// a trunk file's FP8 matrix (trunk_format.hpp): nano_trunk.cu's products and nothing else
bool trunk(const QMat& m) { return m.type == kTrunkFp8; }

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
/// after a linear has read it (each stage writes its input, then only reads it); a new Run starts empty.  In a prompt's region
/// (prompt_layout.hpp) a later input may lie where an earlier one was; only the last one is remembered, and inputs of one width that follow
/// each other hold data together, so their places differ (the layout's test checks those pairs).
struct Run {
    cudaStream_t st;
    Scratch& s;
    cublasHandle_t h;
    int T;
    const bf* q_src = nullptr;
    int q_K = 0;
    /// a trunk file's product; `in`: what may happen to A's rows, which an FP8 matrix takes rounded (more than 8 rows)
    void trunk_linear(const bf* A, const QMat& W, bf* C, float* C32, const NanoSplit6* sp = nullptr, float act = 0.0f, TrunkIn in = TrunkIn::keep) {
        if (!nano_trunk_linear(W.type == kTrunkFp8, A, W.d, W.cols, W.rows, T, C, C32, sp, lin_bufs(s), st, act, in)) no_path(lin(W));
    }
    /// the products of A with `a` (FP8) and `b` (BF16), whose columns follow each other in `sp`
    void trunk_split(const bf* A, const QMat& a, const QMat& b, const NanoSplit6& sp) {
        if (a.type != kTrunkFp8 || b.type != kGgufBF16 || a.cols != b.cols) no_path(lin(a));
        if (T <= kNanoNarrowT) {
            if (!nano_trunk_fp8_bf16(A, a.d, a.rows, b.d, b.rows, sp, a.cols, T, st)) no_path(lin(a));
            return;
        }
        NanoSplit6 pa{}, pb{};
        int i = 0, k = 0, at = 0;
        for (; i < 6 && at < a.rows; at += sp.d[i++]) { pa.o[i] = sp.o[i]; pa.d[i] = sp.d[i]; }
        if (at != a.rows) no_path(lin(a));
        pa.half = sp.half & ((1u << i) - 1u); pa.wide = sp.wide & ((1u << i) - 1u);
        pb.half = sp.half >> i; pb.wide = sp.wide >> i;
        for (; i < 6; ++i, ++k) { pb.o[k] = sp.o[i]; pb.d[k] = sp.d[i]; }
        trunk_linear(A, a, nullptr, nullptr, &pa);
        trunk_linear(A, b, nullptr, nullptr, &pb);
    }
    void linear(const bf* A, const QMat& W, bf* C, float act = 0.0f, TrunkIn in = TrunkIn::keep) {   // C in the activations' format
        if (trunk(W)) { trunk_linear(A, W, C, nullptr, nullptr, act, in); return; }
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
    void linear_as(const bf* A, const QMat& W, bf* C, bool f16, TrunkIn in = TrunkIn::keep) {
        if (trunk(W)) {
            const NanoSplit6 sp{{C}, {W.rows}, f16 ? 1u : 0u};
            trunk_linear(A, W, nullptr, nullptr, &sp, 0.0f, in);
            return;
        }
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
    // where a call's F32 rows live (a prompt's: carve)
    float* u_mix() const { return T <= kNanoNarrowT ? s.w_mix : s.p_mix; }
    float* u_shared() const { return T <= kNanoNarrowT ? s.w_shared : s.p_shared; }
    float* u_routed() const { return T <= kNanoNarrowT ? s.w_routed : s.p_routed; }
    float* gdp_o32() const { return T <= kNanoNarrowT ? s.w_gdp_o : s.p_gdp_o; }
    float* gates() const { return T <= kNanoNarrowT ? s.w_decay : s.p_decay; }
    float* gates_b() const { return T <= kNanoNarrowT ? s.w_beta : s.p_beta; }
    /// a layer's last projection: into C32 as F32 when given, else into C as bf16
    void linear_out(const bf* A, const QMat& W, bf* C, float* C32, TrunkIn in = TrunkIn::keep) {
        if (C32) linear_f32(A, W, C32, in);
        else linear(A, W, C, 0.0f, in);
    }
    /// an up projection and its clamped ReLU^2: in one launch rounded once (f32_mid), else the product in bf16, then the activation
    void linear_act(const bf* A, const QMat& W, bf* C, int n) {
        const NcLinearWeight lw = lin(W);
        if (mid() && lw.qtype == NcQuantType::Q8_0) { linear(A, W, C, kClamp); return; }
        linear(A, W, C);
        nc_clamped_relu2_inplace(C, (int64_t) T * n, kClamp, st, nullptr, n);
    }
    /// up projection, its clamped ReLU^2, down projection.  A window with F32 updates (C32) and fp16 activations keeps the inner rows F32 too, in
    /// lin_f32: only a product nano_q8x does not take writes that
    /// A trunk file's rows may be rounded in place (prompts): nothing reads an FFN's input after it
    void ffn(const bf* A, const QMat& up, const QMat& down, bf* inner, bf* C, float* C32) {
        if (trunk(up) || trunk(down)) {
            if (up.type != kTrunkFp8 || down.type != kTrunkFp8 || C32 == nullptr) no_path(lin(up));
            if (T > kNanoNarrowT) {
                trunk_linear(A, up, inner, nullptr, nullptr, kClamp, TrunkIn::own);   // (stored as the FP8 values the next one takes)
                trunk_linear(inner, down, nullptr, C32, nullptr, 0.0f, TrunkIn::done);
            } else {
                if ((size_t) T * (size_t) up.rows > s.lin_f32_elems) no_path(lin(up));
                trunk_linear(A, up, nullptr, s.lin_f32, nullptr, kClamp);
                if (!nano_trunk_linear_from_f32(s.lin_f32, down.d, down.cols, down.rows, T, C32, st)) no_path(lin(down));
            }
            return;
        }
        const NcLinearWeight u = lin(up), d = lin(down);
        if (C32 != nullptr && T <= kNanoNarrowT && mid() && nano_act_f16() && u.qtype == NcQuantType::Q8_0 && d.qtype == NcQuantType::Q8_0 && d.K % 128 == 0 &&
            (size_t) T * (size_t) u.N <= s.lin_f32_elems && nano_q8x_linear(A, u.raw, u.K, u.N, T, nullptr, s.lin_f32, nullptr, st, kClamp)) {
            if (!nano_q8x_linear_from_f32(s.lin_f32, d.raw, d.K, d.N, T, C32, st)) no_path(d);
            return;
        }
        linear_act(A, up, inner, u.N);
        linear_out(inner, down, C, C32);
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
    void linear_f32(const bf* A, const QMat& W, float* C, TrunkIn in = TrunkIn::keep) {
        if (trunk(W)) { trunk_linear(A, W, nullptr, C, nullptr, 0.0f, in); return; }
        const NcLinearWeight lw = lin(W);
        if (nano_q8_linear(A, lw, nullptr, C, T, lin_bufs(s), st, T <= kNanoNarrowT && A == q_src && q_K == lw.K)) {
            if (T <= kNanoNarrowT) { q_src = A; q_K = lw.K; }
            return;
        }
        if (nano_act_f16() && lw.qtype != NcQuantType::F32_IN_BF16) { nano_linear_h16(A, lw, nullptr, C, T, st); return; }
        // (0: no limit.  A matrix kept as bf16 is read where it lies, so the scratch's size says nothing about it)
        nc_linear_f32(h, A, lw, C, T, B(s.deq), st, nullptr, s.act_q8, lw.qtype == NcQuantType::F32_IN_BF16 ? 0 : s.deq_elems);
    }
};

bool wy_never() {   // gfx12: the recurrence row after row is faster at every length (prompts of 600 to 40,000 tokens, gfx1200 and gfx1201)
#if defined(STRATA_USE_HIP)
    static std::atomic<int> cache[64];   // 0 not asked yet, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceProp p;
        v = cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 1 : 2;
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
#else
    return false;
#endif
}
int wy_env() {   // STRATA_NC_GDP_WY_MIN_T, -1: not set
    static const int env = []() {
        const char* e = std::getenv("STRATA_NC_GDP_WY_MIN_T");
        return (e && *e) ? std::atoi(e) : -1;
    }();
    return env;
}
int wy_min_t() {   // UP run_gdp_mixer: the variable, else never on gfx12, 512 on sm >= 90, 2048 below
    if (wy_env() >= 0) return wy_env();
    if (wy_never()) return INT_MAX;
    int dev = 0;
    cudaGetDevice(&dev);
    return nc_device_sm_version(dev) >= 90 ? 512 : 2048;
}

// ---- UP run_gdp_mixer (nc_engine.cu:2134-2264), GGUF: neg_exp_a prebaked, householder-outer layout
void gdp_mixer(Run& r, const GdpWeights& w, const GdpStateRef& st, const bf* x_in, bf* x_out, StateMode mode, float* x32) {   // x32: the output as F32 there instead
    Scratch& s = r.s;
    const int T = r.T;
    const int dq = kGdpQ, dk = kGdpK, dv = kGdpV, dg = kGdpO, dd = kGdpVHeads, db = kGdpBeta;
    const bf* p_q = B(s.gdp_q);
    const bf* p_k = B(s.gdp_k);
    const bf* p_v = B(s.gdp_v);
    const bf* p_g = B(s.gdp_gate);
    const bf* p_d = B(s.gdp_decay);
    const bf* p_b = B(s.gdp_beta);

    const bool fused = (bool) w.in_fused;
    nc_stamp(60, r.st);
    static const bool split_epi = [] { const char* e = std::getenv("STRATA_NANO_SPLIT_EPI"); return e == nullptr || e[0] != '0'; }();
    const bool mid = r.mid() && (!fused || w.in_fused.type == kGgufQ8_0);   // decay, beta and the recurrence's output as F32
    if (mid) { p_d = reinterpret_cast<const bf*>(r.gates()); p_b = reinterpret_cast<const bf*>(r.gates_b()); }
    const unsigned h4 = nano_act_f16() ? 15u : 0u;   // q, k, v, gate
    if (h4 && fused && !mid) r.no_path(lin(w.in_fused));
    if (fused && ((T > 1 && split_epi) || mid)) {   // FIX E1: no split pass (the bits nc_split_6_bf16 copies)
        const NanoSplit6 sp{{B(s.gdp_q), B(s.gdp_k), B(s.gdp_v), B(s.gdp_gate), const_cast<bf*>(p_d), const_cast<bf*>(p_b)}, {dq, dk, dv, dg, dd, db}, h4, mid ? 48u : 0u};
        r.linear_split6(x_in, w.in_fused, B(s.gdp_fused), sp);
        nc_stamp(61, r.st);
    } else if (fused) {   // UP fused_in_mode 6
        r.linear(x_in, w.in_fused, B(s.gdp_fused));
        nc_stamp(61, r.st);
        if (T == 1) {
            p_q = B(s.gdp_fused);
            p_k = p_q + dq;
            p_v = p_k + dk;
            p_g = p_v + dv;
            p_d = p_g + dg;
            p_b = p_d + dd;
        } else {
            nc_split_6_bf16(B(s.gdp_fused), B(s.gdp_q), dq, B(s.gdp_k), dk, B(s.gdp_v), dv, B(s.gdp_gate), dg,
                            B(s.gdp_decay), dd, B(s.gdp_beta), db, T, r.st);
        }
    } else {       // UP fused_in_mode 0
        r.linear(x_in, w.wq, B(s.gdp_q));
        r.linear(x_in, w.wk, B(s.gdp_k));
        r.linear(x_in, w.wv, B(s.gdp_v));
        r.linear(x_in, w.wgate, B(s.gdp_gate));
        r.linear_out(x_in, w.walpha, B(s.gdp_decay), mid ? r.gates() : nullptr);
        r.linear_out(x_in, w.wbeta, B(s.gdp_beta), mid ? r.gates_b() : nullptr);
    }

    const bool ro = (mode == StateMode::window_ro_save);
    const bool conv_pack = ro && T <= kNanoNarrowT;   // the replay rows and the convolution in one launch
    if (ro && !conv_pack)   // NANO: the commit's replay inputs
        nano_gdp_replay_pack(p_q, p_k, p_v, p_d, p_b, st.replay, st.replay_row0, T, dq, dk, dv, dd, db,
                             (size_t) kGdpReplay.bytes_per_row(), r.st, mid ? 1u : 0u);

    nc_stamp(62, r.st);
    if (conv_pack) {
        const NanoConvPart parts[3] = {{U(p_q), s.gdp_q_c, st.conv_q, U(w.conv_q), dq}, {U(p_k), s.gdp_k_c, st.conv_k, U(w.conv_k), dk}, {U(p_v), s.gdp_v_c, st.conv_v, U(w.conv_v), dv}};
        nano_gdp_conv_pack(parts, p_d, p_b, dd, db, mid, st.replay, st.replay_row0, (size_t) kGdpReplay.bytes_per_row(), T, r.st);
    } else
    nc_gdp_conv1d_silu_qkv(p_q, B(s.gdp_q_c), B(st.conv_q), B(w.conv_q), dq, p_k, B(s.gdp_k_c), B(st.conv_k), B(w.conv_k), dk,
                           p_v, B(s.gdp_v_c), B(st.conv_v), B(w.conv_v), dv, T, r.st, nullptr, nullptr, nullptr, ro);

    const float lb = -1e30f;   // Nano: ssm.decay_lower_bound absent (UP cfg default)
    const bool use_wy = !ro && (!mid || T > kNanoNarrowT) && T >= wy_min_t() && s.wy != nullptr;
    nc_stamp(63, r.st);
    bf* gdp_o = mid ? reinterpret_cast<bf*>(r.gdp_o32()) : B(s.gdp_o);
    if (ro && mid && T <= kNanoNarrowT &&   // a window: the recurrence and the gated norm in one launch
        nano_gdp_recurrence_norm(B(s.gdp_q_c), B(s.gdp_k_c), B(s.gdp_v_c), r.gates(), r.gates_b(), w.ssm_a, w.dt_bias, st.ssm, r.gdp_o32(), p_g,
                                 B(w.ssm_norm), B(s.gdp_onorm), s.gdp_arrived, T, kGdpVHeads, kGdpKDim, kGdpVDim, kGdpHouseholder, lb, kRmsEps, r.st)) {
        nc_stamp(64, r.st);
        nc_stamp(65, r.st);
        r.linear_out(B(s.gdp_onorm), w.wo, x_out, x32);
        nc_stamp(66, r.st);
        return;
    }
    if (!use_wy ||
        !nc_gdp_wy_prefill(r.h, s.wy, s.wy_bytes, B(s.gdp_q_c), B(s.gdp_k_c), B(s.gdp_v_c), p_d, p_b,
                           w.ssm_a, w.dt_bias, st.ssm, gdp_o, T, kGdpVHeads, lb, r.st, true, true, mid ? 3u : 0u)) {
        nc_gdp_recurrence(B(s.gdp_q_c), B(s.gdp_k_c), B(s.gdp_v_c), p_d, p_b, w.ssm_a, w.dt_bias, st.ssm, gdp_o, T,
                          kGdpVHeads, kGdpKDim, kGdpVDim, kGdpHouseholder, lb, r.st, nullptr, true, true, ro, mid ? 3u : 0u);
    }

    nc_stamp(64, r.st);
    nc_gdp_o_norm_gated(gdp_o, p_g, B(w.ssm_norm), B(s.gdp_onorm), T, kGdpVHeads, kGdpVDim, kRmsEps, r.st, nullptr, mid);
    nc_stamp(65, r.st);
    r.linear_out(B(s.gdp_onorm), w.wo, x_out, x32);
    nc_stamp(66, r.st);
}

// NANO: commit_replay - advance the GDP state over the first `keep` window rows from the saved replay inputs, with the
// same conv + recurrence the update path runs (no projections, no output).
void gdp_commit(Run& r, const GdpWeights& w, const GdpStateRef& st, int keep) {
    Scratch& s = r.s;
    const int dq = kGdpQ, dk = kGdpK, dv = kGdpV, dd = kGdpVHeads, db = kGdpBeta;
    // the replay's gates are F32 whatever the window computed in (bf16 values widened exactly), so with f32_mid they are used as they are
    const bool wide = s.w_decay != nullptr;
    bf *dec = wide ? reinterpret_cast<bf*>(s.w_decay) : B(s.gdp_decay), *bet = wide ? reinterpret_cast<bf*>(s.w_beta) : B(s.gdp_beta);
    const NanoConvPart parts[3] = {{nullptr, nullptr, st.conv_q, U(w.conv_q), dq}, {nullptr, s.gdp_k_c, st.conv_k, U(w.conv_k), dk}, {nullptr, s.gdp_v_c, st.conv_v, U(w.conv_v), dv}};
    nano_gdp_conv_unpack(parts, dec, bet, dd, db, wide, st.replay, st.replay_row0, (size_t) kGdpReplay.bytes_per_row(), keep, r.st);
    nc_gdp_recurrence(nullptr, B(s.gdp_k_c), B(s.gdp_v_c), dec, bet, w.ssm_a, w.dt_bias, st.ssm,
                      nullptr, keep, kGdpVHeads, kGdpKDim, kGdpVDim, kGdpHouseholder, -1e30f, r.st, nullptr, true, true,
                      false, wide ? 1u : 0u);
}

// FIX D1: STRATA_NANO_HC_FUSE=0 runs the wide-stream reads and writes as separate passes again (default on; same bits either way)
bool hc_fuse_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_NANO_HC_FUSE"); return e == nullptr || e[0] != '0'; }();
    return on;
}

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
// kv_only: the rows' K, V and indexer keys go into the cache and nothing else is computed (x_out may be null).
// pos_last (device positions only): behind the cache only the last row goes on; *pos_last is its position, x_out gets one row, r.T is 1 then.
void dsa_mixer(Run& r, const DsaWeights& d, const DsaStateRef& c, const bf* x_in, bf* x_out, int pos_start,
               const int32_t* pos_d, float* x32 = nullptr, bool kv_only = false,
               const int32_t* pos_last = nullptr) {   // x32: the output as F32 there instead
    Scratch& s = r.s;
    int T = r.T;
    const int q_dim = kDsaQ, kv_dim = kDsaKvHeads * kDsaHeadDim, idx_k_dim = kIdxDim, idx_w_dim = kIdxHeads;
    const bf* p_q = B(s.dsa_q);
    const bf* p_k = B(s.dsa_k);
    const bf* p_v = B(s.dsa_v);
    const bf* p_ik = B(s.idx_k);
    const bf* p_iw = B(s.idx_w);

    const bool two = (bool) d.in_fp8;   // a trunk file's: q, K, V in FP8, the indexer's two in BF16, one launch in a window
    const bool fused = (bool) d.in_fused || two;   // UP fused_in_mode 5, else 0
    const bool f16 = nano_kv_f16();   // --kv fp16: q, K, V, the indexer's keys, queries and head weights; only nano_dsa.cu's kernels read them
    const bool wmma = pos_d == nullptr && (T > strata::kernels::kVerifyNarrowT || f16 || nano_act_f16()) && nano_dsa_wmma_on();   // prompt rows (nano_dsa.cu)
    const bool a16 = nano_act_f16();
    if ((f16 || a16) && !wmma && pos_d == nullptr) kv_f16_unread("a prompt call without matrix cores");
    static const bool split_in = [] { const char* e = std::getenv("STRATA_NANO_SPLIT_EPI"); return e == nullptr || e[0] != '0'; }();
    if (two) {
        if (kv_only) r.no_path(lin(d.in_fp8));   // (the drafter's block only, whose weights are the MTP file's)
        r.trunk_split(x_in, d.in_fp8, d.in_bf16, NanoSplit6{{B(s.dsa_q), B(s.dsa_k), B(s.dsa_v), B(s.idx_k), B(s.idx_w), nullptr}, {q_dim, kv_dim, kv_dim, idx_k_dim, idx_w_dim, 0}, f16 ? 31u : 0u});
    } else if (kv_only && (fused || (bool) d.in_four)) {   // k, v and the indexer's k lie behind q in the stack: one range of its rows
        QMat in = fused ? d.in_fused : d.in_four;
        in.d += (size_t) q_dim * in.row_bytes;
        in.rows = 2 * kv_dim + idx_k_dim;
        r.linear_split6(x_in, in, B(s.dsa_fused), NanoSplit6{{B(s.dsa_k), B(s.dsa_v), B(s.idx_k), nullptr, nullptr, nullptr}, {kv_dim, kv_dim, idx_k_dim, 0, 0, 0}, f16 ? 7u : 0u});
    } else if (fused || (bool) d.in_four) {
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
        if (!kv_only) r.linear_as(x_in, d.wq, B(s.dsa_q), f16);
        r.linear_as(x_in, d.wk, B(s.dsa_k), f16);
        r.linear_as(x_in, d.wv, B(s.dsa_v), f16);
        r.linear_as(x_in, d.idx_wk, B(s.idx_k), f16);
    }
    if (pos_d == nullptr) {
        if (!kv_only) kv_range(r, "q", p_q, (int64_t) T * q_dim, f16);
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
                            streamed ? c.stream.page_table : nullptr, p_ik, B(d.idx_k_norm_w), B(d.idx_k_norm_b), B(c.idx_k), pos_last ? x_in + (size_t) (T - 1) * H : x_in,
                            B(d.idx_q_norm_w), B(d.idx_q_norm_b), B(s.idx_qin), pos_d, T, H, kDsaNormEps, f16, r.st, kv_only ? 0 : pos_last ? 1 : T);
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
    if (kv_only) return;
    if (pos_last) {
        x_in += (size_t) (T - 1) * H;
        p_q += (size_t) (T - 1) * q_dim;
        if (fused) p_iw += (size_t) (T - 1) * idx_w_dim;   // (else projected below)
        pos_d = pos_last;
        r.T = T = 1;
    }
    auto idx_query = [&] {   // the indexer's queries from idx_qin, in the format of its keys
        r.linear_as(B(s.idx_qin), d.idx_wq_b, B(s.idx_q), f16, TrunkIn::own);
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
        // prompt rows on matrix cores: as many rows a launch as the score area holds (memory that is idle here: carve), so a few long
        // launches instead of one score / select pair per 32 rows
        const int stride = (pos_start + T + 63) & ~63;
        const int rows = wmma ? (int) std::min<size_t>((size_t) T, s.p_scores_floats / (size_t) stride / 16 * 16) : 0;
        if (rows >= std::min(T, 16)) {
            float* scores = s.p_scores;
            for (int t0 = 0; t0 < T; t0 += rows) {
                const int tc = std::min(rows, T - t0);
                nano_dsa_scores_wmma(B(s.idx_q) + (size_t) t0 * idx_q_stride, p_iw + (size_t) t0 * idx_w_dim, B(c.idx_k), scores, stride,
                                     pos_start + t0, tc, r.st);
                nano_dsa_topk_rows(scores, stride, s.idx_topk + (size_t) t0 * kIdxTopK, pos_start + t0, tc, kIdxTopK, r.st);
            }
            if (dsa_check_on() && !f16) dsa_check(r, c, p_iw, pos_start);
        } else if (s.idx_scores == nullptr) {
            std::fprintf(stderr, "[nano] FATAL: the prompt scratch holds no 16 rows of indexer scores (%d positions, %zu floats)\n", stride, s.p_scores_floats);
            std::abort();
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
        r.linear_out(B(s.dsa_o), d.wo, x_out, x32, TrunkIn::own);
        return;
    }
    if (wmma) {
        nano_mqa_wmma(p_q, B(kc), B(vc), sparse_ptr, kIdxTopK, B(s.dsa_o), pos_start, T, r.st);
        r.linear_out(B(s.dsa_o), d.wo, x_out, x32, TrunkIn::own);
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
        r.linear_out(B(s.dsa_o), d.wo, x_out, x32, TrunkIn::own);
        return;
    }
    if (f16 || a16) kv_f16_unread("this window's attention");
    nc_mqa_attention(p_q, kc, vc, sparse_ptr, kIdxTopK, B(s.dsa_o), s.attn_split_o, s.attn_split_ml, pos_start, T,
                     kDsaHeads, kDsaHeadDim, r.st, nullptr, NcKvType::BF16, false, pos_d, page_table);
    r.linear_out(B(s.dsa_o), d.wo, x_out, x32, TrunkIn::own);
}

// ---- UP queue_moe_router (nc_engine.cu:2281-2332): router + bias top-10 + latent_down (the host copies are the runner's)
void moe_router(Run& r, const MoeWeights& m, const bf* shortcut_in, int32_t* ids, float* wts, uint16_t* latent) {
    Scratch& s = r.s;
    const NcLinearWeight ro = lin(m.router), ld = lin(m.latent_down);
    const bool both = r.T <= kNanoNarrowT && nano_linear_mode() != 0 && nano_q8x_on() && ro.qtype == NcQuantType::F32_IN_BF16 && ld.qtype == NcQuantType::Q8_0 &&
                      ro.K == ld.K && nano_bf16_q8x_linear(shortcut_in, ro.raw, ro.N, s.router_logits, ld.raw, ld.N, B(latent), ld.K, r.T, r.st);
    if (!both) r.linear_f32(shortcut_in, m.router, s.router_logits);
    nc_moe_router_topk(s.router_logits, m.exp_probs_b, ids, wts, r.T, kExperts, kTopK, kRoutedScale, true, r.st);
    if (!both) r.linear(shortcut_in, m.latent_down, B(latent));
}
void moe_router(Run& r, const MoeWeights& m, const bf* shortcut_in) { moe_router(r, m, shortcut_in, r.s.topk_ids, r.s.topk_wts, r.s.latent_in); }

// ---- UP queue_moe_shared (nc_engine.cu:2334-2342)
void moe_shared(Run& r, const MoeWeights& m, const bf* ffn_in, bf* shared_out, float* x32 = nullptr) {
    r.ffn(ffn_in, m.shared_up, m.shared_down, B(r.s.shared_inter), shared_out, x32);
}

// ---- UP finish_moe_routed tail (nc_engine.cu:2974-2976): latent RMSNorm -> latent_up
void moe_routed_up(Run& r, const MoeWeights& m, bf* routed_out, float* x32 = nullptr, bool normed = false) {   // normed: the runner did the norm
    Scratch& s = r.s;
    if (!normed) nc_rmsnorm_f32_to_bf16(s.latent_accum, B(m.routed_norm), B(s.latent_normed), r.T, kLatent, kRmsEps, r.st, nullptr);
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

/// offers the runner the norm behind the experts' sum.  latent_normed has a place of its own in a window's and the drafter's scratch, so
/// the runner may write it before the mixer has run; not for a prompt's region (prompt_layout.hpp)
void offer_norm(ExpertCall& c, const Run& r, const MoeWeights& m, bool* done) {
    c.norm_w = U(m.routed_norm);
    c.normed = r.s.latent_normed;
    c.norm_eps = kRmsEps;
    c.normed_done = done;
}

bool check_common(Scratch* s, const LayerWeights* w, int T, std::string& err, bool kv_only = false) {
    if (s == nullptr || w == nullptr) { err = "nano::block: no scratch or weights"; return false; }
    const int most = kv_only ? s->kv_T : s->max_T;
    if (T < 1 || T > most) { err = "nano::block: T=" + std::to_string(T) + " outside 1.." + std::to_string(most); return false; }
    return true;
}

}  // namespace

bool block(BlockCtx& ctx, const NanoLayer& row, int T, int64_t pos0, StateMode mode, std::string& err) {
    if (!check_common(ctx.scratch, ctx.w, T, err)) return false;
    if (ctx.pos_d != nullptr && row.mixer == Mixer::DSA &&
        (T > strata::kernels::kVerifyNarrowT || ctx.dsa.capacity > ctx.scratch->max_ctx)) {
        err = "nano::block: device positions need T <= 8 and a DSA capacity within the scratch's max_ctx";
        return false;
    }
    if (ctx.streams.row_stride != kStreamFloatsPerToken) { err = "nano::block: streams must be contiguous [T][3][3072]"; return false; }
    if (mode != StateMode::update && T > strata::kernels::kWindowMaxT) { err = "nano::block: window of " + std::to_string(T) + " rows"; return false; }
    if (row.mixer == Mixer::DSA && mode != StateMode::commit_replay && !ctx.pos_d && pos0 + T > ctx.dsa.capacity) {
        err = "nano::block: DSA cache too small";
        return false;
    }
    if (row.mixer == Mixer::DSA && mode != StateMode::commit_replay && ctx.dsa.stream.on() && ctx.dsa.stage_k == nullptr &&
        T > strata::kernels::kVerifyNarrowT && (ctx.pos_d != nullptr || !nano_dsa_wmma_on())) {
        err = "nano::block: a streamed DSA layer reads more than 8 rows only from a staging pool or through the matrix-core attention";
        return false;
    }
    const LayerWeights& w = *ctx.w;
    Scratch& s = *ctx.scratch;
    Run r{static_cast<cudaStream_t>(ctx.stream), s, static_cast<cublasHandle_t>(s.blas), T};

    if (mode == StateMode::commit_replay) {   // NANO
        if (row.mixer == Mixer::GDP) {
            if (ctx.keep < 1 || ctx.keep > T) { err = "nano::block: commit keep out of range"; return false; }
            gdp_commit(r, w.gdp, ctx.gdp, ctx.keep);
        }
        return true;
    }
    if (row.mixer == Mixer::GDP && mode == StateMode::window_ro_save && ctx.gdp.replay == nullptr) {
        err = "nano::block: window_ro_save without a replay buffer";
        return false;
    }

    float* streams = ctx.streams.d;
    const bool pb = true;            // GGUF: read / write / mix vectors are prebaked
    const float eps = kRmsEps;
    ExpertCall call{};
    bool normed = false;   // the runner did the norm of the experts' sum

    // FIX D1 (STRATA_NANO_HC_FUSE): the MoE read and the mixer's read in one pass, the mixer's write and the FFN read in one
    const bool fuse = hc_fuse_on() && nc_wide_fuse_ok(H, R);
    // the write the block before left (ctx.carry): taken by this block's first read
    StreamWrite left{};
    if (ctx.carry != nullptr) { left = *ctx.carry; ctx.carry->update = nullptr; }
    if (left.update != nullptr && !fuse) { err = "nano::block: a carried write needs the joined read"; return false; }
    if (ctx.rows_in != nullptr && left.update != nullptr) { err = "nano::block: streams from a hand-off and a carried write"; return false; }
    const bool hand2 = ctx.rows_in != nullptr && fuse && row.ffn == Ffn::MoE;   // the hand-off's rows in one launch with the first reads
    if (ctx.rows_in != nullptr && !hand2) strata::kernels::copy_from_mapped(streams, ctx.rows_in, T * kStreamFloatsPerToken, r.st);
    auto last_write = [&](const bf* u, const bf* extra, const float* wr, const float* mix, bool f32) {
        if (ctx.rows_out != nullptr) nano_wide_write_out(streams, u, extra, f32, wr, mix, ctx.rows_out, T, H, r.st);
        else if (ctx.carry != nullptr && ctx.carry_out && fuse) *ctx.carry = StreamWrite{u, extra, wr, mix, f32};
        else nc_wide_write(streams, u, extra, wr, mix, kWideMaxForget, T, H, R, r.st, pb, f32);
    };
    // 1. MoE: router + latent_down on the PRE-mixer streams; the experts start
    if (row.ffn == Ffn::MoE) {
        if (ctx.mark) ctx.mark(ctx.mark_user, kKindHc, r.st);
        if (left.update != nullptr) nano_wide_write_read2(streams, left.update, left.extra, left.f32, left.write, left.mix, w.moe.hc_moe_read, U(w.moe.pre_exp_norm),
                                                          s.shortcut, w.attn.read, U(w.attn_norm), s.normed, T, H, eps, r.st);
        else if (hand2) nano_hand_read2(ctx.rows_in, streams, w.moe.hc_moe_read, U(w.moe.pre_exp_norm), s.shortcut, w.attn.read, U(w.attn_norm), s.normed, T, H, eps, r.st);
        else if (fuse) nc_wide_read2_rmsnorm(streams, w.moe.hc_moe_read, B(w.moe.pre_exp_norm), B(s.shortcut), w.attn.read, B(w.attn_norm),
                                        B(s.normed), T, H, eps, r.st, pb);
        else nc_wide_read_rmsnorm(streams, w.moe.hc_moe_read, B(w.moe.pre_exp_norm), B(s.shortcut), T, H, R, eps, r.st, pb, nullptr);
        if (ctx.mark) ctx.mark(ctx.mark_user, kKindRouter, r.st); moe_router(r, w.moe, B(s.shortcut));
        call = expert_call(r, row.layer, row.moe_ord);
        offer_norm(call, r, w.moe, &normed);
        if (ctx.mark) ctx.mark(ctx.mark_user, kKindExpBegin, r.st); if (ctx.experts.begin && !ctx.experts.begin(ctx.experts.user, call, err)) return false;
    }

    // f32_mid: the updates of the streams stay F32 in a window
    const bool mid = r.mid();
    const bf *u_mix = mid ? reinterpret_cast<const bf*>(r.u_mix()) : B(s.mixer_out), *u_ffn = mid ? reinterpret_cast<const bf*>(r.u_shared()) : B(s.ffn_out),
             *u_sh = mid ? reinterpret_cast<const bf*>(r.u_shared()) : B(s.shared_out), *u_ro = mid ? reinterpret_cast<const bf*>(r.u_routed()) : B(s.routed_out);
    float *o_mix = mid ? r.u_mix() : nullptr, *o_sh = mid ? r.u_shared() : nullptr, *o_ro = mid ? r.u_routed() : nullptr;

    // 2. mixer
    if (!(fuse && row.ffn == Ffn::MoE)) {
        if (ctx.mark) ctx.mark(ctx.mark_user, kKindHc, r.st);
        if (left.update != nullptr) nc_wide_write_read(streams, static_cast<const bf*>(left.update), static_cast<const bf*>(left.extra), left.write, left.mix, kWideMaxForget,
                                                       w.attn.read, B(w.attn_norm), B(s.normed), T, H, eps, r.st, pb, left.f32);
        else nc_wide_read_rmsnorm(streams, w.attn.read, B(w.attn_norm), B(s.normed), T, H, R, eps, r.st, pb, nullptr);
    }
    if (ctx.mark) ctx.mark(ctx.mark_user, row.mixer == Mixer::GDP ? kKindGdp : kKindDsa, r.st); if (row.mixer == Mixer::GDP) gdp_mixer(r, w.gdp, ctx.gdp, B(s.normed), B(s.mixer_out), mode, o_mix);
    else dsa_mixer(r, w.dsa, ctx.dsa, B(s.normed), B(s.mixer_out), (int) pos0, ctx.pos_d, o_mix);
    if (ctx.mark) ctx.mark(ctx.mark_user, kKindHc, r.st);
    const bool fuse_ffn = fuse && row.ffn != Ffn::None;   // the write, then the FFN read of the streams it wrote
    if (fuse_ffn) nc_wide_write_read(streams, u_mix, nullptr, w.attn.write, w.attn.mix_diag, kWideMaxForget, w.ffn.read, B(w.ffn_norm),
                                     B(s.ffn_in), T, H, eps, r.st, pb, mid);
    else if (row.ffn == Ffn::None) last_write(u_mix, nullptr, w.attn.write, w.attn.mix_diag, mid);
    else nc_wide_write(streams, u_mix, nullptr, w.attn.write, w.attn.mix_diag, kWideMaxForget, T, H, R, r.st, pb, mid);

    // 3. FFN
    if (row.ffn == Ffn::Dense) {
        if (!fuse_ffn) nc_wide_read_rmsnorm(streams, w.ffn.read, B(w.ffn_norm), B(s.ffn_in), T, H, R, eps, r.st, pb, nullptr);
        if (ctx.mark) ctx.mark(ctx.mark_user, kKindDense, r.st); r.ffn(B(s.ffn_in), w.dense.up, w.dense.down, B(s.dense_inter), B(s.ffn_out), o_sh);
        if (ctx.mark) ctx.mark(ctx.mark_user, kKindHc, r.st); last_write(u_ffn, nullptr, w.ffn.write, w.ffn.mix_diag, mid);
    } else if (row.ffn == Ffn::MoE) {
        if (!fuse_ffn) nc_wide_read_rmsnorm(streams, w.ffn.read, B(w.ffn_norm), B(s.ffn_in), T, H, R, eps, r.st, pb, nullptr);
        if (ctx.mark) ctx.mark(ctx.mark_user, kKindShared, r.st); moe_shared(r, w.moe, B(s.ffn_in), B(s.shared_out), o_sh);
        if (ctx.mark) ctx.mark(ctx.mark_user, kKindExpFinish, r.st); if (ctx.experts.finish && !ctx.experts.finish(ctx.experts.user, call, err)) return false;
        if (ctx.mark) ctx.mark(ctx.mark_user, kKindRoutedUp, r.st); moe_routed_up(r, w.moe, B(s.routed_out), o_ro, normed);
        if (ctx.mark) ctx.mark(ctx.mark_user, kKindHc, r.st); last_write(u_ro, u_sh, w.ffn.write, w.ffn.mix_diag, mid);
    }
    if (ctx.mark) ctx.mark(ctx.mark_user, kKindOut, r.st); return true;
}

bool block_mix(BlockCtx& ctx, const NanoLayer& row, int T, int64_t pos0, const MoeSave& save, std::string& err) {
    if (!check_common(ctx.scratch, ctx.w, T, err)) return false;
    if (row.ffn != Ffn::MoE || ctx.pos_d != nullptr || ctx.streams.row_stride != kStreamFloatsPerToken) { err = "nano::block_mix: a MoE block over contiguous rows only"; return false; }
    if (row.mixer == Mixer::DSA && pos0 + T > ctx.dsa.capacity) { err = "nano::block_mix: DSA cache too small"; return false; }
    if (row.mixer == Mixer::DSA && ctx.dsa.stream.on() && ctx.dsa.stage_k == nullptr && T > strata::kernels::kVerifyNarrowT &&
        !nano_dsa_wmma_on()) {
        err = "nano::block_mix: a streamed DSA layer reads more than 8 rows only from a staging pool or through the matrix-core attention";
        return false;
    }
    const LayerWeights& w = *ctx.w;
    Scratch& s = *ctx.scratch;
    Run r{static_cast<cudaStream_t>(ctx.stream), s, static_cast<cublasHandle_t>(s.blas), T};
    float* streams = ctx.streams.d;
    // as block(): 1. router + latent_down on the pre-mixer streams (FIX D1: with the mixer's read in one pass)
    const bool fuse = hc_fuse_on() && nc_wide_fuse_ok(H, R);
    if (ctx.mark) ctx.mark(ctx.mark_user, kKindHc, r.st);
    if (fuse) nc_wide_read2_rmsnorm(streams, w.moe.hc_moe_read, B(w.moe.pre_exp_norm), B(s.shortcut), w.attn.read, B(w.attn_norm),
                                    B(s.normed), T, H, kRmsEps, r.st, true);
    else nc_wide_read_rmsnorm(streams, w.moe.hc_moe_read, B(w.moe.pre_exp_norm), B(s.shortcut), T, H, R, kRmsEps, r.st, true, nullptr);
    if (ctx.mark) ctx.mark(ctx.mark_user, kKindRouter, r.st); moe_router(r, w.moe, B(s.shortcut), save.ids, save.weights, save.latent_in);   // straight into what block_experts reads
    // 2. mixer (f32_mid: the updates of the streams in F32, as block())
    const bool mid = r.mid();
    float* o_mix = mid ? r.u_mix() : nullptr;
    const bf* u_mix = mid ? reinterpret_cast<const bf*>(o_mix) : B(s.mixer_out);
    if (!fuse) {
        if (ctx.mark) ctx.mark(ctx.mark_user, kKindHc, r.st); nc_wide_read_rmsnorm(streams, w.attn.read, B(w.attn_norm), B(s.normed), T, H, R, kRmsEps, r.st, true, nullptr);
    }
    if (ctx.mark) ctx.mark(ctx.mark_user, row.mixer == Mixer::GDP ? kKindGdp : kKindDsa, r.st); if (row.mixer == Mixer::GDP) gdp_mixer(r, w.gdp, ctx.gdp, B(s.normed), B(s.mixer_out), StateMode::update, o_mix);
    else dsa_mixer(r, w.dsa, ctx.dsa, B(s.normed), B(s.mixer_out), (int) pos0, nullptr, o_mix);
    if (ctx.mark) ctx.mark(ctx.mark_user, kKindHc, r.st);
    // 3. the shared expert (its read in one pass with the mixer's write under FIX D1)
    if (fuse) nc_wide_write_read(streams, u_mix, nullptr, w.attn.write, w.attn.mix_diag, kWideMaxForget, w.ffn.read, B(w.ffn_norm),
                                 B(s.ffn_in), T, H, kRmsEps, r.st, true, mid);
    else {
        nc_wide_write(streams, u_mix, nullptr, w.attn.write, w.attn.mix_diag, kWideMaxForget, T, H, R, r.st, true, mid);
        nc_wide_read_rmsnorm(streams, w.ffn.read, B(w.ffn_norm), B(s.ffn_in), T, H, R, kRmsEps, r.st, true, nullptr);
    }
    if (ctx.mark) ctx.mark(ctx.mark_user, kKindShared, r.st); moe_shared(r, w.moe, B(s.ffn_in), B(save.shared_out), mid ? r.u_shared() : nullptr);
    // F32: the shared expert's update goes into the streams now, with the block's mix (nothing reads them before block_experts), so it is
    // never stored in 16 bits; block_experts adds the routed one
    if (mid) nc_wide_write(streams, reinterpret_cast<const bf*>(r.u_shared()), nullptr, w.ffn.write, w.ffn.mix_diag, kWideMaxForget, T, H, R, r.st, true, true);
    if (ctx.mark) ctx.mark(ctx.mark_user, kKindOut, r.st); return true;
}

bool block_experts(BlockCtx& ctx, const NanoLayer& row, int T, const MoeSave& save, std::string& err) {
    if (!check_common(ctx.scratch, ctx.w, T, err)) return false;
    const LayerWeights& w = *ctx.w;
    Scratch& s = *ctx.scratch;
    Run r{static_cast<cudaStream_t>(ctx.stream), s, static_cast<cublasHandle_t>(s.blas), T};
    ExpertCall call = expert_call(r, row.layer, row.moe_ord);
    call.latent_in = save.latent_in;
    call.ids = save.ids;
    call.weights = save.weights;
    if (ctx.experts.begin == nullptr || ctx.experts.finish == nullptr) { err = "nano::block_experts: no expert runner"; return false; }
    if (ctx.mark) ctx.mark(ctx.mark_user, kKindExpBegin, r.st); if (!ctx.experts.begin(ctx.experts.user, call, err)) return false;
    if (ctx.mark) ctx.mark(ctx.mark_user, kKindExpFinish, r.st); if (!ctx.experts.finish(ctx.experts.user, call, err)) return false;
    if (ctx.mark) ctx.mark(ctx.mark_user, kKindRoutedUp, r.st); const bool mid = r.mid();   // block_mix's: the same rows, the same card
    moe_routed_up(r, w.moe, B(s.routed_out), mid ? r.u_routed() : nullptr);
    if (ctx.mark) ctx.mark(ctx.mark_user, kKindHc, r.st); if (mid) nc_wide_write(ctx.streams.d, reinterpret_cast<const bf*>(r.u_routed()), nullptr, w.ffn.write, nullptr, kWideMaxForget, T, H, R, r.st, true, true);
    else nc_wide_write(ctx.streams.d, B(s.routed_out), B(save.shared_out), w.ffn.write, w.ffn.mix_diag, kWideMaxForget, T, H, R, r.st, true);
    if (ctx.mark) ctx.mark(ctx.mark_user, kKindOut, r.st); return true;
}

// ---- UP run_mtp_batch (nc_engine.cu:3009-3051)
bool mtp_block(MtpCtx& ctx, int T, int64_t pos0, std::string& err) { return mtp_block(ctx, T, pos0, nullptr, err); }

bool mtp_block(MtpCtx& ctx, int T, int64_t pos0, const int32_t* pos_d, std::string& err) {
    if (!check_common(ctx.scratch, ctx.w, T, err, ctx.h_out == nullptr && pos_d == nullptr)) return false;
    if (!pos_d && pos0 + T > ctx.dsa.capacity) { err = "nano::mtp_block: DSA cache too small"; return false; }
    if (pos_d && (T > strata::kernels::kVerifyNarrowT || ctx.dsa.capacity > ctx.scratch->max_ctx)) {
        err = "nano::mtp_block: device positions need T <= 8 and a DSA capacity within the scratch's max_ctx";
        return false;
    }
    const LayerWeights& m = *ctx.w;
    Scratch& s = *ctx.scratch;
    Run r{static_cast<cudaStream_t>(ctx.stream), s, static_cast<cublasHandle_t>(s.blas), T};
    const float eps = kRmsEps;

    if (ctx.tok_table != nullptr) nano_token_rmsnorm_concat(ctx.tok_table, ctx.tok, ctx.emb, U(m.enorm), ctx.h_in, U(m.hnorm), s.mtp_concat, T, H, eps, r.st);
    else nano_rmsnorm_concat(ctx.emb, U(m.enorm), ctx.h_in, U(m.hnorm), s.mtp_concat, T, H, eps, r.st);
    r.linear(B(s.mtp_concat), m.eh_proj, B(s.mtp_res));   // the residual from the start: x itself has no reader after the norms

    const int A = ctx.last_pos != nullptr ? 1 : T;   // the rows that go past their cells, the last ones
    if (ctx.last_pos != nullptr && (pos_d == nullptr || ctx.h_row != nullptr)) { err = "nano::mtp_block: last_pos needs device positions and no h_row"; return false; }
    if (ctx.h_act != nullptr && ctx.h_row == nullptr && A != 1) { err = "nano::mtp_block: head activations are one row's"; return false; }
    if (ctx.h_out == nullptr) {   // nobody reads the rows' h: their K, V and indexer keys are all they leave
        nc_rmsnorm_bf16(B(s.mtp_res), B(m.attn_norm), B(s.normed), T, H, eps, r.st);
        dsa_mixer(r, m.dsa, ctx.dsa, B(s.normed), nullptr, (int) pos0, pos_d, nullptr, true);
        return true;
    }

    const bool has_sc = (m.moe.pre_exp_norm != nullptr);
    if (has_sc) nano_rmsnorm_two(s.mtp_res, U(m.attn_norm), s.normed, U(m.moe.pre_exp_norm), s.shortcut, T, H, eps, r.st);
    else nc_rmsnorm_bf16(B(s.mtp_res), B(m.attn_norm), B(s.normed), T, H, eps, r.st);
    ExpertCall call{};
    bool normed = false;
    uint16_t* res = s.mtp_res + (size_t) (T - A) * H;
    if (has_sc) {
        r.T = A;
        moe_router(r, m.moe, B(s.shortcut) + (size_t) (T - A) * H);
        call = expert_call(r, kLayers, kMoeLayers);
        offer_norm(call, r, m.moe, &normed);
        if (ctx.experts.begin && !ctx.experts.begin(ctx.experts.user, call, err)) return false;
        r.T = T;
    }

    dsa_mixer(r, m.dsa, ctx.dsa, B(s.normed), B(s.mixer_out), (int) pos0, pos_d, nullptr, false, ctx.last_pos);

    nano_add_rmsnorm(res, s.mixer_out, U(m.ffn_norm), s.ffn_in, A, H, eps, r.st);
    if (!has_sc) {
        moe_router(r, m.moe, B(s.ffn_in));
        call = expert_call(r, kLayers, kMoeLayers);
        offer_norm(call, r, m.moe, &normed);
        if (ctx.experts.begin && !ctx.experts.begin(ctx.experts.user, call, err)) return false;
    }
    moe_shared(r, m.moe, B(s.ffn_in), B(s.shared_out));
    if (ctx.experts.finish && !ctx.experts.finish(ctx.experts.user, call, err)) return false;
    moe_routed_up(r, m.moe, B(s.routed_out), nullptr, normed);

    nano_add2_rmsnorm(res, s.routed_out, s.shared_out, ctx.h_row, U(m.shared_head_norm), ctx.h_out, A, H, eps, r.st, ctx.h_act);
    return true;
}

// ---- UP nc_engine.cu:4545 (embedding -> 3 streams) and 4658-4661 (head read -> output_norm)
void token_rows_to_streams(void* stream, const uint8_t* rows, float* streams, int T, const int32_t* pos, int32_t* pos_d) {
    static_assert(R == 3, "nano_token_streams writes three streams");
    nano_token_streams(rows, streams, T, H, pos, pos_d, stream);
}
void embed_to_streams(void* stream, const uint16_t* emb, float* streams, int T) {
    nc_embed_to_wide_streams(B(emb), streams, T, H, R, static_cast<cudaStream_t>(stream));
}

void head_read(void* stream, const HeadWeights& hw, const float* streams, int T, uint16_t* out_h, uint8_t* out_act_q8) {
    nc_wide_read_rmsnorm(streams, hw.hc_head_read, B(hw.output_norm), B(out_h), T, H, R, kRmsEps,
                         static_cast<cudaStream_t>(stream), true, out_act_q8);
}

// ---- The head in two halves (nano_planes.cu)
static bool head_read_planes(const HeadWeights& hw, const uint16_t* h, int T, float* logits, cudaStream_t st, std::string& err) {
    const int K = hw.output.cols, N = hw.output.rows;
    for (int m = 0; m < T; m += kNanoNarrowT)
        if (!nano_planes_full(hw.output.d, h + (size_t) m * K, logits + (size_t) m * N, K, N, std::min(kNanoNarrowT, T - m), st)) {
            err = "nano: reading the head's halves failed";
            return false;
        }
    return true;
}
bool head_planes_wanted() { return nano_q8x_on() && nano_linear_mode() != 0; }
bool head_planes_make(void* stream, HeadWeights& hw, std::string& err) {
    QMat& q = hw.output;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    constexpr int kRows = 8192;   // a step: 26 MiB on the card (a copy of the whole head there, once freed, came back as a smaller buffer's memory)
    std::unique_ptr<uint8_t[]> host;
    void* c = nullptr;
    const bool room = q && q.type == kGgufQ8_0 && q.row_bytes == (size_t) (q.cols / 32) * 34 && nano_planes_shape(q.cols, q.rows) &&
                      (host.reset(new (std::nothrow) uint8_t[q.bytes()]), host != nullptr) && cudaMalloc(&c, kRows * q.row_bytes) == cudaSuccess &&
                      cudaMemcpy(host.get(), q.d, q.bytes(), cudaMemcpyDeviceToHost) == cudaSuccess;
    if (!room) {
        (void) cudaGetLastError();
        if (c != nullptr) cudaFree(c);
        std::fprintf(stderr, "strata nano: the output head stays in Q8_0 rows (another shape, or no memory to rearrange it): the drafter makes its own copy\n");
        return true;
    }
    bool ok = true;
    for (int r = 0; ok && r < q.rows; r += kRows) {
        const int n = std::min(kRows, q.rows - r);
        ok = cudaMemcpyAsync(c, host.get() + (size_t) r * q.row_bytes, (size_t) n * q.row_bytes, cudaMemcpyHostToDevice, st) == cudaSuccess &&
             nano_planes_make(c, const_cast<uint8_t*>(q.d), q.cols, q.rows, r, n, st) && cudaStreamSynchronize(st) == cudaSuccess;
    }
    cudaFree(c);
    if (!ok) { err = "the output head could not be split into two halves"; return false; }
    q.type = kHeadPlanes;
    return true;
}

// ---- UP head matmul (nc_engine.cu:4713, 4870): nc_linear_f32 on the Q8_0 output, <= 6 rows per call
bool head_logits(void* stream, Scratch& s, const HeadWeights& hw, const uint16_t* h, const uint8_t* h_act_q8, int T,
                 float* logits, std::string& err) {
    if (!hw.output || T < 1) { err = "nano::head_logits: no output weight or T < 1"; return false; }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (hw.output.type == kHeadPlanes) return head_read_planes(hw, h, T, logits, st, err);
    // NANO: the Qwen4 head path - native_mmvq on the Q8_0 output, up to 8 rows a call, FP32 logits straight from the
    // kernel (h's q8_1 blocks quantized here; `h_act_q8`, UP's image, is not read)
    bool done = true;
    for (int m = 0; m < T && done; m += kNanoNarrowT) {
        const int mc = std::min(kNanoNarrowT, T - m);
        done = nano_q8_linear(B(h) + (size_t) m * H, lin(hw.output), nullptr, logits + (size_t) m * hw.output.rows, mc, lin_bufs(s), st);
        if (!done && m > 0) { err = "nano::head_logits: the q8_1 path refused a later chunk"; return false; }
    }
    if (done) return true;
    if (nano_act_f16()) { err = "nano::head_logits: no fp16 path for this head"; return false; }
    const size_t cb = nc_act_img_col_bytes(H);
    for (int m = 0; m < T; m += 6) {
        const int mc = std::min(6, T - m);
        nc_linear_f32(static_cast<cublasHandle_t>(s.blas), B(h) + (size_t) m * H, lin(hw.output), logits + (size_t) m * hw.output.rows, mc,
                      B(s.deq), st, h_act_q8 ? h_act_q8 + (size_t) m * cb : nullptr, s.act_q8, s.deq_elems);
    }
    return true;
}

// ---- HQ: the drafter's own lower-bit copy of the output head (STRATA_NANO_DRAFT_HEAD), made on the device from the
// trunk's Q8_0 rows.  One thread per 32-value block: dequantize the Q8_0 block (d * q) and requantize it with ggml's
// quantize_row_q4_0_ref / quantize_row_q5_0_ref arithmetic.  Only the drafts read it; the trunk's head is untouched.
namespace {
__device__ inline void hq_q8_block(const uint8_t* src, float* x) {
    const uint16_t dbits = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
    const float d = __half2float(__ushort_as_half(dbits));
    const int8_t* q = reinterpret_cast<const int8_t*>(src + 2);
#pragma unroll
    for (int j = 0; j < 32; ++j) x[j] = d * (float) q[j];
}
__device__ inline void hq_put_half(uint8_t* p, float v) {
    const uint16_t b = __half_as_ushort(__float2half_rn(v));
    p[0] = (uint8_t) (b & 0xFF);
    p[1] = (uint8_t) (b >> 8);
}
__global__ void k_hq_q8_0_to_q4_0(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t nblocks) {
#pragma clang fp contract(off) reciprocal(off)
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nblocks) return;
    float x[32];
    hq_q8_block(src + i * 34, x);
    float amax = 0.0f, mx = 0.0f;
    for (int j = 0; j < 32; ++j)
        if (amax < fabsf(x[j])) { amax = fabsf(x[j]); mx = x[j]; }
    const float d = mx / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t* y = dst + i * 18;
    hq_put_half(y, d);
    for (int j = 0; j < 16; ++j) {
        const int xi0 = min(15, (int) (int8_t) (x[j] * id + 8.5f));
        const int xi1 = min(15, (int) (int8_t) (x[16 + j] * id + 8.5f));
        y[2 + j] = (uint8_t) (xi0 | (xi1 << 4));
    }
}
__global__ void k_hq_q8_0_to_q5_0(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t nblocks) {
#pragma clang fp contract(off) reciprocal(off)
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nblocks) return;
    float x[32];
    hq_q8_block(src + i * 34, x);
    float amax = 0.0f, mx = 0.0f;
    for (int j = 0; j < 32; ++j)
        if (amax < fabsf(x[j])) { amax = fabsf(x[j]); mx = x[j]; }
    const float d = mx / -16.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t* y = dst + i * 22;
    hq_put_half(y, d);
    uint32_t qh = 0;
    for (int j = 0; j < 16; ++j) {
        const int xi0 = min(31, (int) (int8_t) (x[j] * id + 16.5f));
        const int xi1 = min(31, (int) (int8_t) (x[16 + j] * id + 16.5f));
        y[6 + j] = (uint8_t) ((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));
        qh |= (uint32_t) ((xi0 & 0x10) >> 4) << j;
        qh |= (uint32_t) ((xi1 & 0x10) >> 4) << (j + 16);
    }
    y[2] = (uint8_t) (qh & 0xFF);
    y[3] = (uint8_t) ((qh >> 8) & 0xFF);
    y[4] = (uint8_t) ((qh >> 16) & 0xFF);
    y[5] = (uint8_t) (qh >> 24);
}
int hq_block_bytes(int type) { return type == 2 ? 18 : type == 6 ? 22 : 0; }
}  // namespace

size_t draft_head_bytes(const HeadWeights& hw, int type) {
    const int bb = hq_block_bytes(type);
    if (bb == 0 || hw.output.cols % 32 != 0) return 0;
    return (size_t) hw.output.rows * (size_t) (hw.output.cols / 32) * (size_t) bb;
}

bool draft_head_make(void* stream, const HeadWeights& hw, int type, void* dst, std::string& err) {
    if (!hw.output || hw.output.type != kGgufQ8_0 || hw.output.row_bytes != (size_t) (hw.output.cols / 32) * 34) {
        err = "nano::draft_head_make: the output head is not Q8_0";
        return false;
    }
    const int64_t nb = (int64_t) hw.output.rows * (hw.output.cols / 32);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned grid = (unsigned) ((nb + 255) / 256);
    if (type == 2) k_hq_q8_0_to_q4_0<<<grid, 256, 0, st>>>(hw.output.d, static_cast<uint8_t*>(dst), nb);
    else if (type == 6) k_hq_q8_0_to_q5_0<<<grid, 256, 0, st>>>(hw.output.d, static_cast<uint8_t*>(dst), nb);
    else { err = "nano::draft_head_make: type " + std::to_string(type) + " not supported (Q4_0 = 2, Q5_0 = 6)"; return false; }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { err = std::string("nano::draft_head_make: ") + cudaGetErrorString(e); return false; }
    return true;
}

bool draft_head_logits(void* stream, Scratch& s, const HeadWeights& hw, const void* w, int type, const uint16_t* h, int T,
                       float* logits, std::string& err, bool act_ready) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int K = hw.output.cols, N = hw.output.rows;
    if (act_ready && (T != 1 || draft_head_act(s, hw) == nullptr)) { err = "nano::draft_head_logits: no activations of this head"; return false; }
    if (hw.output.type == kHeadPlanes) {
        for (int m = 0; m < T; m += kNanoNarrowT) {
            const int mc = std::min(kNanoNarrowT, T - m);
            if (s.lin_xq == nullptr || nano_planes_act_bytes(mc) > s.lin_xq_bytes ||
                !nano_planes_upper(hw.output.d, h + (size_t) m * K, logits + (size_t) m * N, K, N, mc, s.lin_xq, st, act_ready)) {
                err = "nano::draft_head_logits: reading the head's upper half failed";
                return false;
            }
        }
        return true;
    }
    for (int m = 0; m < T; m += kNanoNarrowT) {
        const int mc = std::min(kNanoNarrowT, T - m);
        if (s.lin_xq == nullptr || (size_t) mc * (size_t) (K / 32) * 36 > s.lin_xq_bytes) {
            err = "nano::draft_head_logits: no q8_1 scratch";
            return false;
        }
        nano_quant_q8_1(B(h) + (size_t) m * K, s.lin_xq, mc, K, st);
        try {
            strata::kernels::native_mmvq(type, w, s.lin_xq, logits + (size_t) m * N, K, N, mc, st);
        } catch (const std::exception& e) {
            err = std::string("nano::draft_head_logits: ") + e.what();
            return false;
        }
    }
    return true;
}

void* draft_head_act(const Scratch& s, const HeadWeights& hw) {
    return hw.output.type == kHeadPlanes && nano_planes_shape(hw.output.cols, hw.output.rows) && s.lin_xq != nullptr && nano_planes_act_bytes(1) <= s.lin_xq_bytes ? s.lin_xq : nullptr;
}

bool draft_head_short(void* stream, Scratch& s, const HeadWeights& hw, const uint16_t* h, int first, const int32_t* list, const int32_t* count, int room,
                      float* logits, int32_t* id, float* prob, std::string& err, bool act_ready) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    void* act = draft_head_act(s, hw);
    if (act == nullptr || !nano_planes_upper_short(hw.output.d, h, logits, hw.output.cols, hw.output.rows, first, list, count, room, act, st, act_ready) ||
        !nano_planes_short_pick(logits, first, list, count, room, id, prob, st)) {
        err = "nano::draft_head_short: reading some of the head's rows failed";
        return false;
    }
    return true;
}

// ---- Scratch (UP GpuCtx buffers, nc_engine.cu:3460-3540)
namespace {
struct Carve {
    uint8_t* p;
    size_t off = 0;
    template <typename T> T* take(size_t n) {
        off = (off + 255) & ~size_t(255);
        T* r = p ? reinterpret_cast<T*>(p + off) : nullptr;
        off += n * sizeof(T);
        return r;
    }
};

// kv: the rows of the MTP block's K/V-only pass where they are more than the block's, for the buffers that pass writes: the token and h
// norms, eh_proj's product, its norm, K, V and the indexer's keys, and what their products need (deq, lin_f32, lin_xq)
void carve(Scratch& s, uint8_t* base, int Tm, int64_t ctx, size_t widest, int kv) {
    Carve c{base};
    const size_t T = (size_t) Tm, Tkv = (size_t) std::max(kv, Tm);
    auto bf_ = [&](size_t n) { return c.take<uint16_t>(n); };
    s.normed = bf_(Tkv * H); s.shortcut = bf_(T * H); s.ffn_in = bf_(T * H); s.mixer_out = bf_(T * H);
    s.ffn_out = bf_(T * H); s.routed_out = bf_(T * H); s.shared_out = bf_(T * H);
    s.act_q8 = c.take<uint8_t>(6 * nc_act_img_col_bytes(kDenseFF));
    // UP: max(largest dequantized Q8_0 linear, 2 * Tmax * largest N + K); also the GDP WY workspace.  Windows of up to 8 rows
    // dequantize nothing, and a scratch for given blocks only needs their largest weight (scratch.hpp)
    // the drafter's prompt pass on matrix cores multiplies slices of its widest weight: the values do not depend on the slices
    if (Tm <= kNanoNarrowT && Tkv > (size_t) kNanoNarrowT && nano_linear_mode() != 0 && nano_prompt_wmma()) widest = std::min(widest, (size_t) (kKvSliceRows * kMtpEhIn));
    const size_t max_q = !tight_buffers() ? (size_t) kGdpFusedRows * H
                         : Tkv <= (size_t) kNanoNarrowT ? 0
                         : widest > 0 ? std::min(widest, (size_t) kGdpFusedRows * H) : (size_t) kGdpFusedRows * H;
    const size_t f32_io = std::max(2 * T * (size_t) (kDenseFF + H), 2 * Tkv * (size_t) (kMtpEhIn + H));
    s.deq_elems = std::max(max_q, f32_io);
    s.deq = bf_(s.deq_elems);
    s.wy = s.deq;
    s.wy_bytes = s.deq_elems * sizeof(uint16_t);
    // the F32 rows of a product before their 16-bit form.  gfx12 (fp16 rows): only an up projection's, whose ReLU^2 is taken from them,
    // and the 8 rows of a window's fallback; the other products are written in their final form
    s.lin_f32_elems = std::max(std::min<size_t>(T, 1024) * (size_t) (tight_buffers() && nano_act_f16() ? kDenseFF : kGdpFusedRows),
                               std::max(std::min<size_t>(T, (size_t) kNanoNarrowT) * (size_t) kGdpFusedRows, std::min<size_t>(Tkv, (size_t) kNanoNarrowT) * (size_t) H));
    s.lin_f32 = c.take<float>(s.lin_f32_elems);
    s.lin_xq_bytes = std::min<size_t>(Tkv, (size_t) kNanoNarrowT) * (size_t) (kDenseFF / 32) * 36;
    s.lin_xq = c.take<uint8_t>(s.lin_xq_bytes);
    s.gdp_fused = bf_(T * kGdpFusedRows);
    s.gdp_q = bf_(T * kGdpQ); s.gdp_k = bf_(T * kGdpK); s.gdp_v = bf_(T * kGdpV); s.gdp_gate = bf_(T * kGdpO);
    s.gdp_decay = bf_(T * kGdpVHeads); s.gdp_beta = bf_(T * kGdpBeta);
    s.gdp_q_c = bf_(T * kGdpQ); s.gdp_k_c = bf_(T * kGdpK); s.gdp_v_c = bf_(T * kGdpV);
    s.gdp_o = bf_(T * kGdpO); s.gdp_onorm = bf_(T * kGdpO);
    // a prompt's F32 rows and scores have no buffers of their own here.  The three updates lie in the fused GDP product (18528 bf16 a row, 9216
    // F32 needed), which a call that splits its products never writes; the SSM's output takes the q rows once the convolution has read
    // them, the gates the drafter's input, idle in the trunk.  A DSA block leaves all of the GDP part idle until its last product: the scores
    s.p_mix = reinterpret_cast<float*>(s.gdp_fused); s.p_shared = s.p_mix + T * H; s.p_routed = s.p_shared + T * H;
    s.p_gdp_o = reinterpret_cast<float*>(s.gdp_q);
    s.p_scores = s.p_mix;
    s.p_scores_floats = (size_t) (reinterpret_cast<uint8_t*>(s.gdp_onorm + T * kGdpO) - reinterpret_cast<uint8_t*>(s.gdp_fused)) / 4;
    s.dsa_fused = bf_(std::max(T * kDsaFusedRows, Tkv * (2 * kDsaHeadDim + kIdxDim)));
    s.dsa_q = bf_(T * kDsaQ); s.dsa_k = bf_(Tkv * kDsaHeadDim); s.dsa_v = bf_(Tkv * kDsaHeadDim);
    s.idx_k = bf_(Tkv * kIdxDim); s.idx_w = bf_(T * kIdxHeads); s.idx_kn = bf_(T * kIdxDim); s.idx_qin = bf_(T * H);
    s.idx_q = bf_(T * kIdxHeads * kIdxDim); s.dsa_o = bf_(T * kDsaQ);
    s.idx_scores = c.take<float>((size_t) std::min(Tm, kIdxTile) * (size_t) ctx);
    s.idx_topk_scratch = c.take<uint32_t>(2052 + 2 * (size_t) ctx + 64);   // UP 2052 + ctx, + the ordered emission's block counts
    s.idx_topk = c.take<int32_t>(T * kIdxTopK);
    // split-KV partials: rows * heads * splits slots (32 splits for windows of <= 8 rows, 4 up to 16 rows)
    const size_t split_slots = std::max<size_t>({(size_t) std::min(Tm, 8) * kDsaHeads * 32, (size_t) std::min(Tm, 16) * kDsaHeads * 4,
                                                 (size_t) 64 * kDsaHeads});
    s.attn_split_o = c.take<float>(split_slots * kDsaHeadDim);
    s.attn_split_ml = c.take<float>(split_slots * 2);
    s.dense_inter = bf_(T * kDenseFF); s.shared_inter = bf_(T * kSharedFF);
    s.router_logits = c.take<float>(T * kExperts);
    s.topk_ids = c.take<int32_t>(T * kTopK); s.topk_wts = c.take<float>(T * kTopK);
    s.latent_in = bf_(T * kLatent); s.latent_accum = c.take<float>(T * kLatent); s.latent_normed = bf_(T * kLatent);
    s.w_mix = s.w_shared = s.w_routed = s.w_gdp_o = s.w_decay = s.w_beta = nullptr;
    s.gdp_arrived = nullptr;
    if (f32_mid()) {
        const size_t Tn = std::min<size_t>(T, (size_t) kNanoNarrowT), Tw = std::min<size_t>(T, (size_t) strata::kernels::kWindowMaxT);
        s.w_mix = c.take<float>(Tn * H); s.w_shared = c.take<float>(Tn * H); s.w_routed = c.take<float>(Tn * H); s.w_gdp_o = c.take<float>(Tn * kGdpO);
        s.w_decay = c.take<float>(Tw * kGdpVHeads); s.w_beta = c.take<float>(Tw * kGdpBeta);
        s.gdp_arrived = c.take<uint32_t>(kGdpVHeads);
    }
    s.mtp_normed_h = bf_(T * H); s.mtp_concat = bf_(Tkv * kMtpEhIn); s.mtp_res = bf_(Tkv * H);
    s.p_decay = reinterpret_cast<float*>(s.mtp_concat); s.p_beta = s.p_decay + T * kGdpVHeads;
    s.bytes = c.off;
}
}  // namespace

bool tight_buffers() {
    static const bool on = [] { const char* e = std::getenv("STRATA_NANO_TIGHT_BUFFERS"); return e == nullptr || e[0] != '0'; }();
    return on;
}

bool scratch_makes_blas() { return nano_blas_wanted(); }

size_t widest_q8_weight(const LayerWeights& w) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (!nc_device_has_bf16_tc(dev)) return 0;
    size_t m = 0;
    for (const QMat* q : {&w.eh_proj, &w.dsa.in_fused, &w.dsa.in_four, &w.dsa.in_fp8, &w.dsa.in_bf16, &w.dsa.wq, &w.dsa.wk, &w.dsa.wv, &w.dsa.idx_wk, &w.dsa.idx_proj, &w.dsa.wo,
                          &w.dsa.idx_wq_b, &w.moe.latent_down, &w.moe.latent_up, &w.moe.shared_up, &w.moe.shared_down})
        if (*q && (q->type == kGgufQ8_0 || q == &w.dsa.in_bf16 || trunk(*q))) m = std::max(m, (size_t) q->rows * (size_t) q->cols);
    return m;
}

size_t scratch_bytes(int max_T, int64_t max_ctx, size_t widest_weight, int kv_T) {
    Scratch s{};
    carve(s, nullptr, max_T, max_ctx, widest_weight, kv_T);
    return s.bytes;
}

bool scratch_create(Scratch& s, int max_T, int64_t max_ctx, std::string& err, void* blas, size_t widest_weight, int kv_T) {
    s = Scratch{};
    s.max_T = max_T;
    s.kv_T = std::max(max_T, kv_T);
    s.max_ctx = max_ctx;
    const size_t bytes = scratch_bytes(max_T, max_ctx, widest_weight, kv_T);
    void* base = nullptr;
    if (cudaMalloc(&base, bytes) != cudaSuccess) {
        err = "nano scratch: cudaMalloc of " + std::to_string(bytes >> 20) + " MiB failed";
        return false;
    }
    if (cudaMemset(base, 0, bytes) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        cudaFree(base);
        err = "nano scratch: zeroing it failed";
        return false;
    }
    s.base = base;
    carve(s, static_cast<uint8_t*>(base), max_T, max_ctx, widest_weight, kv_T);
    if (blas != nullptr || !nano_blas_wanted()) {
        s.blas = blas;
    } else {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { err = "nano scratch: BLAS handle"; scratch_destroy(s); return false; }
        s.blas = h;
        s.owns_blas = true;
    }
    return true;
}

bool scratch_create_in(Scratch& s, void* base, size_t bytes, int max_T, int64_t max_ctx, std::string& err, void* blas) {
    const size_t need = scratch_bytes(max_T, max_ctx);
    if (base == nullptr || bytes < need) { err = "nano scratch: the given region is too small"; return false; }
    s = Scratch{};
    s.max_T = s.kv_T = max_T;
    s.max_ctx = max_ctx;
    // done before this returns: the owner may write the region again through another stream (the cache's experts, at start)
    if (cudaMemset(base, 0, need) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        err = "nano scratch: zeroing the given region failed";
        return false;
    }
    carve(s, static_cast<uint8_t*>(base), max_T, max_ctx, 0, 0);
    s.base = nullptr;   // not ours: scratch_destroy leaves the region to its owner
    if (blas != nullptr || !nano_blas_wanted()) {
        s.blas = blas;
    } else {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { err = "nano scratch: BLAS handle"; scratch_destroy(s); return false; }
        s.blas = h;
        s.owns_blas = true;
    }
    return true;
}

bool trunk_file_ready(std::string& err) {
    const char* miss = !g_act_f16 ? "fp16 activations" : !nano_kv_f16() ? "fp16 K/V" : !f32_mid() ? "F32 updates of the streams" :
                       nano_linear_mode() == 0 ? "the own linear kernels" : !nano_q8x_on() ? "STRATA_NANO_Q8X" : !nano_prompt_wmma() ? "a prompt on matrix cores (STRATA_WMMA_GEMM)" : nullptr;
    if (miss != nullptr) err = std::string("a trunk file needs ") + miss;
    return miss == nullptr;
}
bool prompt_lean() { return g_act_f16 && nano_kv_f16() && f32_mid() && nano_linear_mode() != 0 && nano_q8x_on() && nano_prompt_wmma(); }

bool prompt_scratch_create(Scratch& gdp, Scratch& dsa, void* base, const prompt::PromptLayout& l, int max_T, int64_t max_ctx, std::string& err, void* blas) {
    using namespace prompt;
    gdp = dsa = Scratch{};
    if (base == nullptr) { err = "nano prompt scratch: no region"; return false; }
    // done before this returns, as scratch_create_in
    if (cudaMemset(base, 0, l.total) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        err = "nano prompt scratch: zeroing the region failed";
        return false;
    }
    auto at = [&](PromptItem i) { return static_cast<uint8_t*>(base) + l.at[(size_t) i]; };
    auto h16 = [&](PromptItem i) { return reinterpret_cast<uint16_t*>(at(i)); };
    auto f32 = [&](PromptItem i) { return reinterpret_cast<float*>(at(i)); };
    // both kinds: a tail's rows, the updates of the streams, the experts' sum
    Scratch c{};
    c.max_T = c.kv_T = max_T;
    c.max_ctx = max_ctx;
    Carve n{at(kIAlways)};
    c.w_mix = n.take<float>((size_t) kNanoNarrowT * H); c.w_shared = n.take<float>((size_t) kNanoNarrowT * H); c.w_routed = n.take<float>((size_t) kNanoNarrowT * H);
    c.w_gdp_o = n.take<float>((size_t) kNanoNarrowT * kGdpO);
    c.w_decay = n.take<float>((size_t) strata::kernels::kWindowMaxT * kGdpVHeads); c.w_beta = n.take<float>((size_t) strata::kernels::kWindowMaxT * kGdpBeta);
    c.gdp_arrived = n.take<uint32_t>(kGdpVHeads);
    c.lin_xq_bytes = kPromptXqBytes;
    c.lin_xq = n.take<uint8_t>(c.lin_xq_bytes);
    if (n.off > l.bytes[kIAlways]) { err = "nano prompt scratch: a tail's rows do not fit their place"; return false; }
    c.p_mix = f32(kIMix); c.p_shared = f32(kIShared); c.p_routed = f32(kIRouted);
    c.latent_accum = f32(kIAccum); c.latent_normed = h16(kILatentNorm);
    c.lin_f32_elems = prompt_f32_floats(max_T);
    if (blas != nullptr || !nano_blas_wanted()) {
        c.blas = blas;
    } else {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { err = "nano prompt scratch: BLAS handle"; return false; }
        c.blas = h;
    }
    gdp = dsa = c;
    gdp.owns_blas = c.blas != blas;
    // a GDP block (its FFN dense, MoE or none)
    gdp.normed = h16(kGNormed); gdp.shortcut = h16(kGShortcut); gdp.ffn_in = h16(kGFfnIn); gdp.router_logits = f32(kGRouterLogits);
    gdp.deq = h16(kGDeq); gdp.deq_elems = kPromptGdpWeight; gdp.lin_f32 = f32(kGF32);
    gdp.wy = h16(kGWy); gdp.wy_bytes = prompt_wy_bytes(max_T);
    gdp.gdp_q = h16(kGQ); gdp.gdp_k = h16(kGK); gdp.gdp_v = h16(kGV); gdp.gdp_gate = h16(kGGate);
    gdp.p_decay = f32(kGGates); gdp.p_beta = gdp.p_decay + (size_t) max_T * kGdpVHeads;
    gdp.gdp_q_c = h16(kGQc); gdp.gdp_k_c = h16(kGKc); gdp.gdp_v_c = h16(kGVc);
    gdp.p_gdp_o = f32(kGO32); gdp.gdp_onorm = h16(kGONorm);
    gdp.dense_inter = gdp.shared_inter = h16(kGInner);   // a block has one of the two
    // a DSA block (its FFN is MoE)
    dsa.normed = h16(kSNormed); dsa.shortcut = h16(kSShortcut); dsa.ffn_in = h16(kSFfnIn); dsa.router_logits = f32(kSRouterLogits);
    dsa.deq = h16(kSDeq); dsa.deq_elems = kPromptDsaWeight; dsa.lin_f32 = f32(kSF32);
    dsa.dsa_q = h16(kSQ); dsa.dsa_k = h16(kSK); dsa.dsa_v = h16(kSV); dsa.idx_k = h16(kSIdxK); dsa.idx_w = h16(kSIdxW);
    dsa.idx_qin = h16(kSQinRows); dsa.idx_q = h16(kSIdxQ); dsa.p_scores = f32(kSScores); dsa.p_scores_floats = l.bytes[kSScores] / 4;
    dsa.idx_topk = reinterpret_cast<int32_t*>(at(kSTopk)); dsa.dsa_o = h16(kSO);
    dsa.shared_inter = h16(kSInner);
    return true;
}

void scratch_destroy(Scratch& s) {
    if (s.owns_blas && s.blas) cublasDestroy(static_cast<cublasHandle_t>(s.blas));
    if (s.base) cudaFree(s.base);
    s = Scratch{};
}

// ---- The reference ExpertRunner: UP's grouped MXFP4 kernels (nc_kernels.cu:3954-4140, 4621-4653) on UP's split
// layout.  `begin` zeroes latent_out; `finish` reads the picks to the host (stream sync: not graph-capturable), groups
// them per expert (<= 8 tokens a group, UP sync_and_dispatch_moe) and runs the grouped kernels.  WP3a replaces it.
struct RefExpertRunner {
    RefExpertTable table;
    int max_T = 0;
    GpuExpertGroup* d_groups = nullptr;
    int32_t* d_tok = nullptr;
    float* d_wt = nullptr;
    uint16_t* d_inter = nullptr;
    std::vector<int32_t> h_ids;
    std::vector<float> h_wts;
};

namespace {
bool ref_begin(void* user, const ExpertCall& c, std::string& err) {
    (void) user;
    (void) err;
    cudaMemsetAsync(c.latent_out, 0, (size_t) c.T * kLatent * sizeof(float), static_cast<cudaStream_t>(c.stream));
    return true;
}

bool ref_finish(void* user, const ExpertCall& c, std::string& err) {
    auto* r = static_cast<RefExpertRunner*>(user);
    cudaStream_t st = static_cast<cudaStream_t>(c.stream);
    const int n = c.T * kTopK;
    if (c.T > r->max_T) { err = "ref expert runner: T too large"; return false; }
    const RefExpertSlab& sl = r->table.rows[c.moe_ord];
    if (!sl.w1_packed) { err = "ref expert runner: row " + std::to_string(c.moe_ord) + " not loaded"; return false; }
    cudaMemcpyAsync(r->h_ids.data(), c.ids, (size_t) n * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(r->h_wts.data(), c.weights, (size_t) n * 4, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    std::vector<std::vector<std::pair<int32_t, float>>> per(kExperts);
    for (int t = 0; t < c.T; ++t)
        for (int k = 0; k < kTopK; ++k) {
            const int e = r->h_ids[(size_t) t * kTopK + k];
            if (e >= 0 && e < kExperts) per[(size_t) e].push_back({t, r->h_wts[(size_t) t * kTopK + k]});
        }
    std::vector<GpuExpertGroup> groups;
    std::vector<int32_t> toks;
    std::vector<float> wts;
    for (int e = 0; e < kExperts; ++e) {
        const auto& v = per[(size_t) e];
        for (size_t i = 0; i < v.size(); i += 8) {
            const int cnt = (int) std::min<size_t>(8, v.size() - i);
            GpuExpertGroup g;
            g.w1_packed = sl.w1_packed + (size_t) e * kRefW1Packed;
            g.w1_scale = sl.w1_scale + (size_t) e * kRefW1Scale;
            g.w2_packed = sl.w2_packed + (size_t) e * kRefW2Packed;
            g.w2_scale = sl.w2_scale + (size_t) e * kRefW2Scale;
            g.tok_offset = (int32_t) toks.size();
            g.count = cnt;
            groups.push_back(g);
            for (int j = 0; j < cnt; ++j) { toks.push_back(v[i + j].first); wts.push_back(v[i + j].second); }
        }
    }
    if (groups.empty()) return true;
    cudaMemcpyAsync(r->d_groups, groups.data(), groups.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(r->d_tok, toks.data(), toks.size() * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(r->d_wt, wts.data(), wts.size() * 4, cudaMemcpyHostToDevice, st);
    nc_mxfp4_experts_gpu_grouped(B(c.latent_in), r->d_groups, (int) groups.size(), r->d_tok, r->d_wt, B(r->d_inter), c.latent_out,
                                 kLatent, kExpertFF, kClamp, st, false);
    cudaStreamSynchronize(st);   // the host vectors above are freed on return
    return true;
}
}  // namespace

RefExpertRunner* ref_expert_runner_create(const RefExpertTable& table, int max_T, std::string& err) {
    auto* r = new RefExpertRunner{};
    r->table = table;
    r->max_T = max_T;
    const size_t n = (size_t) max_T * kTopK;
    r->h_ids.resize(n);
    r->h_wts.resize(n);
    if (cudaMalloc(&r->d_groups, n * sizeof(GpuExpertGroup)) != cudaSuccess || cudaMalloc(&r->d_tok, n * 4) != cudaSuccess ||
        cudaMalloc(&r->d_wt, n * 4) != cudaSuccess || cudaMalloc(&r->d_inter, n * kExpertFF * 2) != cudaSuccess) {
        err = "ref expert runner: cudaMalloc";
        ref_expert_runner_destroy(r);
        return nullptr;
    }
    return r;
}

void ref_expert_runner_destroy(RefExpertRunner* r) {
    if (!r) return;
    cudaFree(r->d_groups);
    cudaFree(r->d_tok);
    cudaFree(r->d_wt);
    cudaFree(r->d_inter);
    delete r;
}

ExpertRunner ref_expert_runner(RefExpertRunner* r) {
    ExpertRunner x;
    x.user = r;
    x.begin = ref_begin;
    x.finish = ref_finish;
    return x;
}

}  // namespace strata::nano
