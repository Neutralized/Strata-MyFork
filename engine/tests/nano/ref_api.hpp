// tests/nano/ref_api.hpp - the plain-C boundary between the parity harness (nano_parity.cu, compiled against the
// src-nano tree) and the UP reference (up_ref.cu, compiled against src-nemochonk-base).  Only device pointers and ints
// cross it, so neither side sees the other's headers.
#pragma once

#include <cstddef>
#include <cstdint>

namespace upref {

struct Lin { int type = 8; const void* d = nullptr; int N = 0, K = 0; };   // GGUF type: 8 = Q8_0, 0 = F32
struct Conn { const float *read = nullptr, *write = nullptr, *mix = nullptr; };

struct Layer {
    int mixer = 0;   // 0 GDP, 1 DSA
    int ffn = 0;     // 0 none, 1 dense, 2 MoE
    const uint16_t* attn_norm = nullptr;
    Conn attn, ffnc;
    // GDP
    Lin gdp_fused, gq, gk, gv, ggate, galpha, gbeta, gwo;
    const uint16_t *conv_q = nullptr, *conv_k = nullptr, *conv_v = nullptr, *ssm_norm = nullptr;
    const float *ssm_a = nullptr, *dt_bias = nullptr;
    // DSA
    Lin dsa_fused, dq, dk, dv, didx_k, didx_proj, dwo, didx_q_b;
    const uint16_t *idx_q_norm_w = nullptr, *idx_q_norm_b = nullptr, *idx_k_norm_w = nullptr, *idx_k_norm_b = nullptr;
    // FFN
    const uint16_t* ffn_norm = nullptr;
    Lin dense_up, dense_down;
    const float* hc_moe_read = nullptr;
    const uint16_t *pre_norm = nullptr, *routed_norm = nullptr;
    Lin router, latent_down, latent_up, shared_up, shared_down;
    const float* router_bias = nullptr;
    // experts, UP split layout, expert-major (sizes as expert_runner_ref.hpp)
    const uint8_t *w1p = nullptr, *w1s = nullptr, *w2p = nullptr, *w2s = nullptr;
    // MTP
    const uint16_t *enorm = nullptr, *hnorm = nullptr, *final_norm = nullptr;
    Lin eh_proj;
};

struct Gdp { float* ssm; uint16_t *cq, *ck, *cv; };
struct Dsa { uint16_t *k, *v, *idx_k; };

/// Optional: replace UP's top-k selection (atomic emission: order and tie set change run to run) by this one, run on
/// UP's own scores.  Used to check the block orchestration bit for bit; the selection itself is checked separately.
using SelectFn = void (*)(float* scores, int32_t* topk, int pos0, int T, void* stream, uint32_t* scratch);
void set_select(SelectFn f);
/// UP's scores only (nc_dsa_indexer_topk scores_only) into `scores` [T][pos0 + T]
void indexer_scores(const uint16_t* q_idx, const uint16_t* w_idx, const uint16_t* idx_k_cache, float* scores, int pos0, int T, void* st);

/// Allocates UP's scratch (GpuCtx buffers) for `max_T` rows / `max_ctx` positions; deq_elems = the dequant / WY scratch.
bool init(int max_T, int max_ctx, size_t deq_elems);

/// The top-10 ids [T][10] and router logits [T][512] of the last block / MTP block UP ran.
const int32_t* last_topk_ids();
const float* last_router_logits();

/// One trunk block, UP's sequence (nc_engine.cu forward) on UP's kernels: streams F32 [T][3][3072] in place.
void block(const Layer& L, float* streams, int T, int pos0, Gdp gdp, Dsa dsa, void* stream);
/// The MTP block (run_mtp_batch), emb / h_in / h_out bf16 [T][3072].
void mtp_block(const Layer& L, const uint16_t* emb, const uint16_t* h_in, uint16_t* h_out, int T, int pos0, Dsa dsa, void* stream);

// Kernel-level entries (UP host API, nc_kernels.cuh)
void wide_read(const float* streams, const float* read, const uint16_t* norm, uint16_t* out, int T, uint8_t* q8, void* st);
void wide_write(float* streams, const uint16_t* upd, const uint16_t* extra, const float* write, const float* mix, int T, void* st);
void conv_qkv(const uint16_t* q_in, uint16_t* q_out, uint16_t* q_st, const uint16_t* q_w, const uint16_t* k_in, uint16_t* k_out,
              uint16_t* k_st, const uint16_t* k_w, const uint16_t* v_in, uint16_t* v_out, uint16_t* v_st, const uint16_t* v_w, int T,
              void* st);
void gdp_recurrence(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* decay, const uint16_t* beta,
                    const float* a, const float* dt, float* ssm, uint16_t* out, int T, void* st);
bool gdp_wy(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* decay, const uint16_t* beta, const float* a,
            const float* dt, float* ssm, uint16_t* out, int T, void* st);
void router_topk(const float* logits, const float* bias, int32_t* ids, float* wts, int T, void* st);
void indexer_topk(const uint16_t* q_idx, const uint16_t* w_idx, const uint16_t* idx_k_cache, int32_t* topk, int pos0, int T, void* st);
void mqa(const uint16_t* q, const uint16_t* k, const uint16_t* v, const int32_t* sparse, uint16_t* out, int pos0, int T, void* st);
void linear(const uint16_t* A, Lin W, uint16_t* C, int M, void* st);
/// UP head: nc_linear_f32 on the output weight, <= 6 rows per call (UP's verify / last-row use)
void head(const uint16_t* h, Lin W, float* logits, int T, void* st);

}  // namespace upref
