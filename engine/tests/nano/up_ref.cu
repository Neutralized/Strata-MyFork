// tests/nano/up_ref.cu - the UP reference for the WP1 parity harness: NemoChonk-Nano's block sequence as UP's engine
// runs it (src-nemochonk-base nc_engine.cu forward 4590-4660, run_gdp_mixer, run_dsa_mixer, queue_moe_router,
// queue_moe_shared, finish_moe_routed, run_mtp_batch), on UP's own kernels (nc_kernels.cuh, linked from
// build-nemochonk-hip-base/nemochonk_core.lib).  GGUF settings: prebaked wide vectors, neg_exp_a prebaked, hh_outer, bf16 KV,
// HIP (no tensor-core paths).  The routed experts run UP's grouped MXFP4 kernels after a host grouping (<= 8 tokens).
#include "nc_kernels.cuh"
#include "ref_api.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::nemochonk;
using bf = __nv_bfloat16;

namespace {
inline bf* B(uint16_t* p) { return reinterpret_cast<bf*>(p); }
inline const bf* B(const uint16_t* p) { return reinterpret_cast<const bf*>(p); }
constexpr int H = 3072, R = 3, E = 512, K = 10, L = 768, I = 4096, FF = 12288, TOPK = 2048;
constexpr float EPS = 1e-5f, DSA_EPS = 1e-6f, CLAMP = 16.0f, SCALE = 3.16f, FORGET = 0.1f;

struct G {   // UP GpuCtx, the buffers a block uses
    cublasHandle_t cublas = nullptr;
    bf *d_normed, *d_shortcut, *d_ffn_in, *d_mixer_out, *d_ffn_out, *d_routed_out, *d_shared_out;
    uint8_t* d_act_q8;
    bf* d_fp8_deq;
    size_t fp8_deq_elems;
    bf *d_gdp_fused, *d_gdp_q, *d_gdp_k, *d_gdp_v, *d_gdp_gate, *d_gdp_decay, *d_gdp_beta, *d_gdp_q_c, *d_gdp_k_c, *d_gdp_v_c, *d_gdp_o, *d_gdp_onorm;
    bf *d_dsa_fused, *d_dsa_q, *d_dsa_k, *d_dsa_v, *d_idx_k, *d_idx_w, *d_idx_kn, *d_idx_qin, *d_idx_q, *d_dsa_o;
    float* d_idx_scores;
    uint32_t* d_idx_topk_scratch;
    int32_t* d_idx_topk;
    float *d_attn_split_o, *d_attn_split_ml;
    bf *d_dense_inter, *d_shared_inter;
    float* d_router_logits;
    int32_t* d_topk_ids;
    float* d_topk_wts;
    bf* d_latent_in;
    float* d_latent_accum;
    bf* d_latent_normed;
    bf *d_mtp_concat, *d_mtp_x, *d_mtp_res;
    GpuExpertGroup* d_groups;
    int32_t* d_tok;
    float* d_wt;
    bf* d_moe_inter;
    int max_T = 0;
} g;

template <typename T> T* al(size_t n) {
    void* p = nullptr;
    cudaMalloc(&p, n * sizeof(T) + 256);
    cudaMemset(p, 0, n * sizeof(T) + 256);
    return static_cast<T*>(p);
}

NcLinearWeight lw(upref::Lin l) {
    NcLinearWeight w;
    w.qtype = l.type == 0 ? NcQuantType::F32 : NcQuantType::Q8_0;
    w.raw = const_cast<uint8_t*>(static_cast<const uint8_t*>(l.d));
    w.N = l.N;
    w.K = l.K;
    return w;
}
void lin(const bf* A, upref::Lin W, bf* C, int T, cudaStream_t st, const uint8_t* q8) {
    nc_linear(g.cublas, A, lw(W), C, T, g.d_fp8_deq, st, q8, g.d_act_q8, g.fp8_deq_elems);
}

void run_gdp(const upref::Layer& w, upref::Gdp s, const bf* x_in, bf* x_out, int T, const uint8_t* x_q8_pre, cudaStream_t st) {
    const int dq = 3072, dk = 9216, dv = 4608, dg = 1536, dd = 24, db = 72;
    const bf *p_q = g.d_gdp_q, *p_k = g.d_gdp_k, *p_v = g.d_gdp_v, *p_g = g.d_gdp_gate, *p_d = g.d_gdp_decay, *p_b = g.d_gdp_beta;
    const uint8_t* x_q8 = x_q8_pre;
    if (!x_q8 && T <= 6) { nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, H, st); x_q8 = g.d_act_q8; }
    if (w.gdp_fused.d) {
        lin(x_in, w.gdp_fused, g.d_gdp_fused, T, st, x_q8);
        if (T == 1) { p_q = g.d_gdp_fused; p_k = p_q + dq; p_v = p_k + dk; p_g = p_v + dv; p_d = p_g + dg; p_b = p_d + dd; }
        else nc_split_6_bf16(g.d_gdp_fused, g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv, g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, st);
    } else {
        lin(x_in, w.gq, g.d_gdp_q, T, st, x_q8); lin(x_in, w.gk, g.d_gdp_k, T, st, x_q8); lin(x_in, w.gv, g.d_gdp_v, T, st, x_q8);
        lin(x_in, w.ggate, g.d_gdp_gate, T, st, x_q8); lin(x_in, w.galpha, g.d_gdp_decay, T, st, x_q8); lin(x_in, w.gbeta, g.d_gdp_beta, T, st, x_q8);
    }
    nc_gdp_conv1d_silu_qkv(p_q, g.d_gdp_q_c, B(s.cq), B(w.conv_q), dq, p_k, g.d_gdp_k_c, B(s.ck), B(w.conv_k), dk, p_v, g.d_gdp_v_c,
                           B(s.cv), B(w.conv_v), dv, T, st, nullptr, nullptr, nullptr);
    int dev = 0;
    cudaGetDevice(&dev);
    const bool use_wy = T >= (nc_device_sm_version(dev) >= 90 ? 512 : 2048);
    if (!use_wy || !nc_gdp_wy_prefill(g.cublas, g.d_fp8_deq, g.fp8_deq_elems * 2, g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c, p_d, p_b, w.ssm_a,
                                      w.dt_bias, s.ssm, g.d_gdp_o, T, 24, -1e30f, st, true, true))
        nc_gdp_recurrence(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c, p_d, p_b, w.ssm_a, w.dt_bias, s.ssm, g.d_gdp_o, T, 24, 128, 64, 3, -1e30f, st,
                          nullptr, true, true);
    uint8_t* onorm_q8 = (T <= 6) ? g.d_act_q8 : nullptr;
    nc_gdp_o_norm_gated(g.d_gdp_o, p_g, B(w.ssm_norm), g.d_gdp_onorm, T, 24, 64, EPS, st, onorm_q8);
    lin(g.d_gdp_onorm, w.gwo, x_out, T, st, onorm_q8);
}

upref::SelectFn g_select = nullptr;

void run_dsa(const upref::Layer& d, upref::Dsa c, const bf* x_in, bf* x_out, int pos_start, int T, const uint8_t* x_q8_pre, cudaStream_t st) {
    const int q_dim = 4096, kv_dim = 256, ikd = 128, iwd = 4;
    const bf *p_q = g.d_dsa_q, *p_k = g.d_dsa_k, *p_v = g.d_dsa_v, *p_ik = g.d_idx_k, *p_iw = g.d_idx_w;
    const bool fused = d.dsa_fused.d != nullptr;
    const uint8_t* x_q8 = x_q8_pre;
    if (!x_q8 && T <= 6 && !fused) { nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, H, st); x_q8 = g.d_act_q8; }
    if (fused) {
        lin(x_in, d.dsa_fused, g.d_dsa_fused, T, st, x_q8);
        if (T == 1) { p_q = g.d_dsa_fused; p_k = p_q + q_dim; p_v = p_k + kv_dim; p_ik = p_v + kv_dim; p_iw = p_ik + ikd; }
        else nc_split_5_bf16(g.d_dsa_fused, g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim, g.d_idx_k, ikd, g.d_idx_w, iwd, T, st);
    } else {
        lin(x_in, d.dq, g.d_dsa_q, T, st, x_q8); lin(x_in, d.dk, g.d_dsa_k, T, st, x_q8); lin(x_in, d.dv, g.d_dsa_v, T, st, x_q8);
        lin(x_in, d.didx_k, g.d_idx_k, T, st, x_q8);
    }
    nc_kv_cache_append(p_k, p_v, c.k, c.v, pos_start, T, 256, st, NcKvType::BF16);
    nc_layernorm_bf16(p_ik, B(d.idx_k_norm_w), B(d.idx_k_norm_b), g.d_idx_kn, T, ikd, DSA_EPS, st);
    nc_idx_k_cache_append(g.d_idx_kn, B(c.idx_k), pos_start, T, ikd, st);
    const int32_t* sparse = nullptr;
    if (pos_start + T > TOPK) {
        if (!fused) lin(x_in, d.didx_proj, g.d_idx_w, T, st, x_q8);
        uint8_t* idxq_q8 = (T <= 6) ? g.d_act_q8 : nullptr;
        nc_layernorm_bf16(x_in, B(d.idx_q_norm_w), B(d.idx_q_norm_b), g.d_idx_qin, T, H, DSA_EPS, st, idxq_q8);
        lin(g.d_idx_qin, d.didx_q_b, g.d_idx_q, T, st, idxq_q8);
        for (int t0 = 0; t0 < T; t0 += 32) {
            const int tc = std::min(32, T - t0);
            nc_dsa_indexer_topk(g.d_idx_q + (size_t) t0 * 512, p_iw + (size_t) t0 * iwd, B(c.idx_k), g.d_idx_scores,
                                g.d_idx_topk + (size_t) t0 * TOPK, pos_start + t0, tc, 4, 128, TOPK, st, g.d_idx_topk_scratch, false,
                                g_select != nullptr);
            if (g_select) g_select(g.d_idx_scores, g.d_idx_topk + (size_t) t0 * TOPK, pos_start + t0, tc, st, g.d_idx_topk_scratch);
        }
        sparse = g.d_idx_topk;
    }
    const int mqa_max_kv = sparse ? TOPK : (pos_start + T);
    const bool merge = (T == 1 && mqa_max_kv >= 512);
    uint8_t* wo_q8 = (T == 1 && merge) ? g.d_act_q8 : nullptr;
    nc_mqa_attention(p_q, c.k, c.v, sparse, TOPK, g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml, pos_start, T, 16, 256, st, wo_q8,
                     NcKvType::BF16, false);
    lin(g.d_dsa_o, d.dwo, x_out, T, st, wo_q8);
}

void router(const upref::Layer& m, const bf* sc, int T, const uint8_t* sc_q8, cudaStream_t st) {
    nc_linear_f32(g.cublas, sc, lw(m.router), g.d_router_logits, T, g.d_fp8_deq, st, sc_q8, g.d_act_q8, g.fp8_deq_elems);
    nc_moe_router_topk(g.d_router_logits, m.router_bias, g.d_topk_ids, g.d_topk_wts, T, E, K, SCALE, true, st);
    lin(sc, m.latent_down, g.d_latent_in, T, st, sc_q8);
    cudaMemsetAsync(g.d_latent_accum, 0, (size_t) T * L * 4, st);
}

void experts(const upref::Layer& m, int T, cudaStream_t st) {
    std::vector<int32_t> ids((size_t) T * K);
    std::vector<float> wts((size_t) T * K);
    cudaMemcpyAsync(ids.data(), g.d_topk_ids, ids.size() * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(wts.data(), g.d_topk_wts, wts.size() * 4, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    std::vector<std::vector<std::pair<int32_t, float>>> per(E);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            const int e = ids[(size_t) t * K + k];
            if (e >= 0 && e < E) per[(size_t) e].push_back({t, wts[(size_t) t * K + k]});
        }
    std::vector<GpuExpertGroup> grps;
    std::vector<int32_t> toks;
    std::vector<float> tw;
    const size_t w1p = (size_t) I * (L / 2), w1s = (size_t) I * (L / 32), w2p = (size_t) L * (I / 2), w2s = (size_t) L * (I / 32);
    for (int e = 0; e < E; ++e)
        for (size_t i = 0; i < per[(size_t) e].size(); i += 8) {
            const int cnt = (int) std::min<size_t>(8, per[(size_t) e].size() - i);
            GpuExpertGroup gr{m.w1p + e * w1p, m.w1s + e * w1s, m.w2p + e * w2p, m.w2s + e * w2s, (int32_t) toks.size(), cnt};
            grps.push_back(gr);
            for (int j = 0; j < cnt; ++j) { toks.push_back(per[(size_t) e][i + j].first); tw.push_back(per[(size_t) e][i + j].second); }
        }
    if (grps.empty()) return;
    cudaMemcpyAsync(g.d_groups, grps.data(), grps.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(g.d_tok, toks.data(), toks.size() * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(g.d_wt, tw.data(), tw.size() * 4, cudaMemcpyHostToDevice, st);
    nc_mxfp4_experts_gpu_grouped(g.d_latent_in, g.d_groups, (int) grps.size(), g.d_tok, g.d_wt, g.d_moe_inter, g.d_latent_accum, L, I, CLAMP, st,
                                 false);
    cudaStreamSynchronize(st);
}

void shared(const upref::Layer& m, const bf* ffn_in, bf* out, int T, const uint8_t* ffn_q8, cudaStream_t st) {
    lin(ffn_in, m.shared_up, g.d_shared_inter, T, st, ffn_q8);
    uint8_t* sh_q8 = (T <= 6) ? g.d_act_q8 : nullptr;
    nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t) T * I, CLAMP, st, sh_q8, I);
    lin(g.d_shared_inter, m.shared_down, out, T, st, sh_q8);
}

void routed_up(const upref::Layer& m, int T, cudaStream_t st) {
    uint8_t* lat_q8 = (T <= 6) ? g.d_act_q8 : nullptr;
    nc_rmsnorm_f32_to_bf16(g.d_latent_accum, B(m.routed_norm), g.d_latent_normed, T, L, EPS, st, lat_q8);
    lin(g.d_latent_normed, m.latent_up, g.d_routed_out, T, st, lat_q8);
}
}  // namespace

namespace upref {

void set_select(SelectFn f) { g_select = f; }
void indexer_scores(const uint16_t* q_idx, const uint16_t* w_idx, const uint16_t* idx_k_cache, float* scores, int pos0, int T, void* st) {
    nc_dsa_indexer_topk(B(q_idx), B(w_idx), B(idx_k_cache), scores, nullptr, pos0, T, 4, 128, TOPK, static_cast<cudaStream_t>(st), nullptr,
                        false, true);
}

const int32_t* last_topk_ids() { return g.d_topk_ids; }
const float* last_router_logits() { return g.d_router_logits; }

bool init(int max_T, int max_ctx, size_t deq_elems) {
    const size_t T = (size_t) max_T;
    g.max_T = max_T;
    if (cublasCreate(&g.cublas) != CUBLAS_STATUS_SUCCESS) return false;
    g.d_normed = al<bf>(T * H); g.d_shortcut = al<bf>(T * H); g.d_ffn_in = al<bf>(T * H); g.d_mixer_out = al<bf>(T * H);
    g.d_ffn_out = al<bf>(T * H); g.d_routed_out = al<bf>(T * H); g.d_shared_out = al<bf>(T * H);
    g.d_act_q8 = al<uint8_t>(6 * nc_act_img_col_bytes(FF));
    g.fp8_deq_elems = deq_elems;
    g.d_fp8_deq = al<bf>(deq_elems);
    g.d_gdp_fused = al<bf>(T * 18528);
    g.d_gdp_q = al<bf>(T * 3072); g.d_gdp_k = al<bf>(T * 9216); g.d_gdp_v = al<bf>(T * 4608); g.d_gdp_gate = al<bf>(T * 1536);
    g.d_gdp_decay = al<bf>(T * 24); g.d_gdp_beta = al<bf>(T * 72);
    g.d_gdp_q_c = al<bf>(T * 3072); g.d_gdp_k_c = al<bf>(T * 9216); g.d_gdp_v_c = al<bf>(T * 4608);
    g.d_gdp_o = al<bf>(T * 1536); g.d_gdp_onorm = al<bf>(T * 1536);
    g.d_dsa_fused = al<bf>(T * 4740);
    g.d_dsa_q = al<bf>(T * 4096); g.d_dsa_k = al<bf>(T * 256); g.d_dsa_v = al<bf>(T * 256); g.d_idx_k = al<bf>(T * 128);
    g.d_idx_w = al<bf>(T * 4); g.d_idx_kn = al<bf>(T * 128); g.d_idx_qin = al<bf>(T * H); g.d_idx_q = al<bf>(T * 512);
    g.d_dsa_o = al<bf>(T * 4096);
    g.d_idx_scores = al<float>((size_t) std::min(max_T, 32) * (size_t) max_ctx);
    g.d_idx_topk_scratch = al<uint32_t>(2052 + 2 * (size_t) max_ctx + 64);
    g.d_idx_topk = al<int32_t>(T * TOPK);
    g.d_attn_split_o = al<float>((size_t) 4096 * 256);
    g.d_attn_split_ml = al<float>((size_t) 4096 * 2);
    g.d_dense_inter = al<bf>(T * FF); g.d_shared_inter = al<bf>(T * I);
    g.d_router_logits = al<float>(T * E); g.d_topk_ids = al<int32_t>(T * K); g.d_topk_wts = al<float>(T * K);
    g.d_latent_in = al<bf>(T * L); g.d_latent_accum = al<float>(T * L); g.d_latent_normed = al<bf>(T * L);
    g.d_mtp_concat = al<bf>(T * 2 * H); g.d_mtp_x = al<bf>(T * H); g.d_mtp_res = al<bf>(T * H);
    g.d_groups = al<GpuExpertGroup>(T * K); g.d_tok = al<int32_t>(T * K); g.d_wt = al<float>(T * K);
    g.d_moe_inter = al<bf>(T * K * I);
    return cudaGetLastError() == cudaSuccess;
}

void block(const Layer& w, float* streams, int T, int pos0, Gdp gdp, Dsa dsa, void* stream) {
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool pb = true, dec_q8 = (T <= 6);
    if (w.ffn == 2) {
        uint8_t* sc_q8 = dec_q8 ? g.d_act_q8 : nullptr;
        nc_wide_read_rmsnorm(streams, w.hc_moe_read, B(w.pre_norm), g.d_shortcut, T, H, R, EPS, st, pb, sc_q8);
        router(w, g.d_shortcut, T, sc_q8, st);
    }
    uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
    nc_wide_read_rmsnorm(streams, w.attn.read, B(w.attn_norm), g.d_normed, T, H, R, EPS, st, pb, attn_q8);
    if (w.mixer == 0) run_gdp(w, gdp, g.d_normed, g.d_mixer_out, T, attn_q8, st);
    else run_dsa(w, dsa, g.d_normed, g.d_mixer_out, pos0, T, attn_q8, st);
    nc_wide_write(streams, g.d_mixer_out, nullptr, w.attn.write, w.attn.mix, FORGET, T, H, R, st, pb);
    if (w.ffn == 1) {
        uint8_t* ffn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
        nc_wide_read_rmsnorm(streams, w.ffnc.read, B(w.ffn_norm), g.d_ffn_in, T, H, R, EPS, st, pb, ffn_q8);
        lin(g.d_ffn_in, w.dense_up, g.d_dense_inter, T, st, ffn_q8);
        uint8_t* dq8 = dec_q8 ? g.d_act_q8 : nullptr;
        nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t) T * FF, CLAMP, st, dq8, FF);
        lin(g.d_dense_inter, w.dense_down, g.d_ffn_out, T, st, dq8);
        nc_wide_write(streams, g.d_ffn_out, nullptr, w.ffnc.write, w.ffnc.mix, FORGET, T, H, R, st, pb);
    } else if (w.ffn == 2) {
        uint8_t* ffn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
        nc_wide_read_rmsnorm(streams, w.ffnc.read, B(w.ffn_norm), g.d_ffn_in, T, H, R, EPS, st, pb, ffn_q8);
        shared(w, g.d_ffn_in, g.d_shared_out, T, ffn_q8, st);
        experts(w, T, st);
        routed_up(w, T, st);
        nc_wide_write(streams, g.d_routed_out, g.d_shared_out, w.ffnc.write, w.ffnc.mix, FORGET, T, H, R, st, pb);
    }
}

void mtp_block(const Layer& m, const uint16_t* emb, const uint16_t* h_in, uint16_t* h_out, int T, int pos0, Dsa dsa, void* stream) {
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    nc_rmsnorm_bf16(B(emb), B(m.enorm), g.d_normed, T, H, EPS, st);
    nc_rmsnorm_bf16(B(h_in), B(m.hnorm), g.d_ffn_in, T, H, EPS, st);
    nc_concat_bf16(g.d_normed, g.d_ffn_in, g.d_mtp_concat, T, H, st);
    lin(g.d_mtp_concat, m.eh_proj, g.d_mtp_x, T, st, nullptr);
    cudaMemcpyAsync(g.d_mtp_res, g.d_mtp_x, (size_t) T * H * 2, cudaMemcpyDeviceToDevice, st);
    nc_rmsnorm_bf16(g.d_mtp_x, B(m.attn_norm), g.d_normed, T, H, EPS, st);
    const bool has_sc = m.pre_norm != nullptr;
    if (has_sc) {
        nc_rmsnorm_bf16(g.d_mtp_res, B(m.pre_norm), g.d_shortcut, T, H, EPS, st);
        router(m, g.d_shortcut, T, nullptr, st);
    }
    run_dsa(m, dsa, g.d_normed, g.d_mixer_out, pos0, T, nullptr, st);
    nc_add_bf16(g.d_mtp_res, g.d_mixer_out, g.d_mtp_res, (int64_t) T * H, st);
    nc_rmsnorm_bf16(g.d_mtp_res, B(m.ffn_norm), g.d_ffn_in, T, H, EPS, st);
    if (!has_sc) router(m, g.d_ffn_in, T, nullptr, st);
    shared(m, g.d_ffn_in, g.d_shared_out, T, nullptr, st);
    experts(m, T, st);
    routed_up(m, T, st);
    nc_add_bf16(g.d_routed_out, g.d_shared_out, g.d_ffn_out, (int64_t) T * H, st);
    nc_add_bf16(g.d_mtp_res, g.d_ffn_out, g.d_mtp_res, (int64_t) T * H, st);
    nc_rmsnorm_bf16(g.d_mtp_res, B(m.final_norm), B(h_out), T, H, EPS, st);
}

void wide_read(const float* streams, const float* read, const uint16_t* norm, uint16_t* out, int T, uint8_t* q8, void* st) {
    nc_wide_read_rmsnorm(streams, read, B(norm), B(out), T, H, R, EPS, static_cast<cudaStream_t>(st), true, q8);
}
void wide_write(float* streams, const uint16_t* upd, const uint16_t* extra, const float* write, const float* mix, int T, void* st) {
    nc_wide_write(streams, B(upd), B(extra), write, mix, FORGET, T, H, R, static_cast<cudaStream_t>(st), true);
}
void conv_qkv(const uint16_t* q_in, uint16_t* q_out, uint16_t* q_st, const uint16_t* q_w, const uint16_t* k_in, uint16_t* k_out,
              uint16_t* k_st, const uint16_t* k_w, const uint16_t* v_in, uint16_t* v_out, uint16_t* v_st, const uint16_t* v_w, int T,
              void* st) {
    nc_gdp_conv1d_silu_qkv(B(q_in), B(q_out), B(q_st), B(q_w), 3072, B(k_in), B(k_out), B(k_st), B(k_w), 9216, B(v_in), B(v_out), B(v_st),
                           B(v_w), 4608, T, static_cast<cudaStream_t>(st));
}
void gdp_recurrence(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* decay, const uint16_t* beta, const float* a,
                    const float* dt, float* ssm, uint16_t* out, int T, void* st) {
    nc_gdp_recurrence(B(q), B(k), B(v), B(decay), B(beta), a, dt, ssm, B(out), T, 24, 128, 64, 3, -1e30f, static_cast<cudaStream_t>(st),
                      nullptr, true, true);
}
bool gdp_wy(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* decay, const uint16_t* beta, const float* a,
            const float* dt, float* ssm, uint16_t* out, int T, void* st) {
    return nc_gdp_wy_prefill(g.cublas, g.d_fp8_deq, g.fp8_deq_elems * 2, B(q), B(k), B(v), B(decay), B(beta), a, dt, ssm, B(out), T, 24,
                             -1e30f, static_cast<cudaStream_t>(st), true, true);
}
void router_topk(const float* logits, const float* bias, int32_t* ids, float* wts, int T, void* st) {
    nc_moe_router_topk(logits, bias, ids, wts, T, E, K, SCALE, true, static_cast<cudaStream_t>(st));
}
void indexer_topk(const uint16_t* q_idx, const uint16_t* w_idx, const uint16_t* idx_k_cache, int32_t* topk, int pos0, int T, void* st) {
    for (int t0 = 0; t0 < T; t0 += 32) {
        const int tc = std::min(32, T - t0);
        nc_dsa_indexer_topk(B(q_idx) + (size_t) t0 * 512, B(w_idx) + (size_t) t0 * 4, B(idx_k_cache), g.d_idx_scores, topk + (size_t) t0 * TOPK,
                            pos0 + t0, tc, 4, 128, TOPK, static_cast<cudaStream_t>(st), g.d_idx_topk_scratch, false);
    }
}
void mqa(const uint16_t* q, const uint16_t* k, const uint16_t* v, const int32_t* sparse, uint16_t* out, int pos0, int T, void* st) {
    nc_mqa_attention(B(q), k, v, sparse, TOPK, B(out), g.d_attn_split_o, g.d_attn_split_ml, pos0, T, 16, 256, static_cast<cudaStream_t>(st),
                     nullptr, NcKvType::BF16, false);
}
void head(const uint16_t* h, Lin W, float* logits, int T, void* st) {
    for (int m = 0; m < T; m += 6) {
        const int mc = std::min(6, T - m);
        nc_linear_f32(g.cublas, B(h) + (size_t) m * H, lw(W), logits + (size_t) m * W.N, mc, g.d_fp8_deq, static_cast<cudaStream_t>(st), nullptr,
                      g.d_act_q8, g.fp8_deq_elems);
    }
}
void linear(const uint16_t* A, Lin W, uint16_t* C, int M, void* st) {
    nc_linear(g.cublas, B(A), lw(W), B(C), M, g.d_fp8_deq, static_cast<cudaStream_t>(st), nullptr, g.d_act_q8, g.fp8_deq_elems);
}

}  // namespace upref
