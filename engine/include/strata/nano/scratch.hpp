// include/strata/nano/scratch.hpp - the per-device activation scratch `nano::block` / `nano::mtp_block` work in (WP1).
// layer_api.hpp declares `Scratch` opaque; this header defines it.  Buffers and sizes are UP's GpuCtx scratch
// (src-nemochonk-base nc_engine.cu ~3460-3540 and 3767-3800) for `max_T` rows and `max_ctx` positions.
//
// One Scratch per device and stream chain: a block call uses it in stream order and keeps nothing in it between calls,
// so every block of a stage (and the MTP block) can share one.  GPU-free header: device pointers are raw (bf16 =
// uint16_t bits); `blas` holds the hipblasHandle_t / cublasHandle_t the prompt GEMMs run on, null where none does.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::nano {

struct LayerWeights;
namespace prompt { struct PromptLayout; }

struct Scratch {
    int max_T = 0;
    int kv_T = 0;                         ///< rows of an mtp_block call at a host position that keeps only K, V and the indexer's keys (h_out null): at least max_T
    int64_t max_ctx = 0;
    void* blas = nullptr;                 ///< hipblasHandle_t (created by scratch_create, or the caller's); null when no product uses it
    bool owns_blas = false;
    void* base = nullptr;                 ///< the one device allocation everything below points into
    size_t bytes = 0;

    // block-level rows (bf16 [T][3072] unless noted)
    uint16_t *normed, *shortcut, *ffn_in, *mixer_out, *ffn_out, *routed_out, *shared_out;
    uint8_t* act_q8;                      ///< Q8_1 activation image, 6 rows of the widest K (12288)
    uint16_t* deq;                        ///< bf16 dequant scratch for T > 8 GEMMs (also the GDP WY workspace, off gfx12); its size: scratch_bytes
    size_t deq_elems;
    // the dense linears on the Qwen4 kernels (nano_q8_linear): FP32 product rows before the bf16 rounding
    // (min(max_T, 1024) rows of the widest N, 18528; with fp16 rows of the widest up projection, 12288) and the q8_1 blocks of up to 8 activation rows of the widest K (12288)
    // (lin_f32 also holds a short window's F32 inner rows of the shared expert and the dense layer)
    float* lin_f32;
    size_t lin_f32_elems;
    uint8_t* lin_xq;
    size_t lin_xq_bytes;
    // GDP
    uint16_t *gdp_fused, *gdp_q, *gdp_k, *gdp_v, *gdp_gate, *gdp_decay, *gdp_beta, *gdp_q_c, *gdp_k_c, *gdp_v_c, *gdp_o, *gdp_onorm;
    // DSA
    uint16_t *dsa_fused, *dsa_q, *dsa_k, *dsa_v, *idx_k, *idx_w, *idx_kn, *idx_qin, *idx_q, *dsa_o;
    float* idx_scores;                    ///< F32 [min(T, 32)][max_ctx]
    uint32_t* idx_topk_scratch;           ///< [2052 + 2 * max_ctx + 64]
    int32_t* idx_topk;                    ///< [T][2048]
    float *attn_split_o, *attn_split_ml;
    /// f32_mid.hpp, null when it is off.  Windows of up to 8 rows: the updates of the streams [T][3072] (mixer; shared or dense; routed) and
    /// the SSM's output [T][1536]; up to kWindowMaxT rows (the commit's replay): the SSM's decay [T][24] and beta [T][72]
    float *w_mix, *w_shared, *w_routed, *w_gdp_o, *w_decay, *w_beta;
    uint32_t* gdp_arrived;                ///< [24] nano_gdp_recurrence_norm's counters, null with them
    // FFN
    uint16_t *dense_inter, *shared_inter; ///< [T][12288], [T][4096]
    float* router_logits;                 ///< [T][512]
    int32_t* topk_ids;                    ///< [T][10]
    float* topk_wts;                      ///< [T][10]
    uint16_t* latent_in;                  ///< [T][768]
    float* latent_accum;                  ///< [T][768] the ExpertRunner's output (ExpertCall::latent_out)
    uint16_t* latent_normed;              ///< [T][768]
    /// Calls of more than 8 rows with F32 updates (a prompt): the three updates [T][3072], the SSM's output [T][1536], decay [T][24], beta [T][72]
    float *p_mix, *p_shared, *p_routed, *p_gdp_o, *p_decay, *p_beta;
    void* p_select;                       ///< the prompt selection's lists (nano_dsa_select); idle memory while a DSA block selects
    size_t p_select_bytes;
    uint16_t* wy;                         ///< the GDP's WY workspace; gfx12 computes row after row and leaves it alone (unless STRATA_NC_GDP_WY_MIN_T is set)
    size_t wy_bytes;
    // MTP
    uint16_t *mtp_normed_h, *mtp_concat, *mtp_res;   ///< [T][3072], [T][6144], [T][3072]
};

/// Device bytes of a Scratch for `max_T` rows and `max_ctx` positions.
/// `deq`, the largest buffer, holds a whole weight dequantized to bf16 for the GEMMs of calls with more than 8 rows.  Its size:
///   * max_T <= 8 (a decode window): no Q8_0 weight is dequantized (native_mmvq reads the GGUF rows), so it holds only the
///     activation rows of the F32 weights' products;
///   * widest_weight > 0: the elements of the largest weight the blocks run in this scratch multiply (widest_q8_weight);
///   * else the largest of the trunk's blocks, 18528 x 3072 elements (109 MiB).
/// A weight that does not fit `deq` is still multiplied, in slices or 6 rows at a time: slower, and the 6-row way quantizes the
/// activations to Q8_1 as a window of up to 6 rows does, so its low bits differ from the wide product.
/// STRATA_NANO_TIGHT_BUFFERS=0: always the largest.
/// kv_T > max_T: the MTP block's K/V-only calls hold that many rows, everything else max_T.  On matrix cores `deq` then holds a slice of
/// the widest weight (weight_slice.hpp): the same bits.
size_t scratch_bytes(int max_T, int64_t max_ctx, size_t widest_weight = 0, int kv_T = 0);
/// The elements of the largest Q8_0 weight the MTP block `w` multiplies, for scratch_bytes / scratch_create on the current
/// device; 0 (the trunk's largest) on a GPU whose GEMM needs converted activations beside the weight.
size_t widest_q8_weight(const LayerWeights& w);
bool tight_buffers();   ///< STRATA_NANO_TIGHT_BUFFERS (default on)
bool scratch_makes_blas();   ///< scratch_create makes a BLAS handle of its own when it is given none (nk::nano_blas_wanted)
/// Allocates the scratch on the current device (and a BLAS handle where a product may use one, unless `blas` is given).  False with `err`.
bool scratch_create(Scratch& s, int max_T, int64_t max_ctx, std::string& err, void* blas = nullptr, size_t widest_weight = 0, int kv_T = 0);
/// Every row of a prompt call goes through the fp16 / F32 path (STRATA_NANO_ACT_F16, _KV_F16, _F32_MID on matrix cores).  Its bf16 updates,
/// the fused products, the 32-row selection, the window attention's partials and the MTP block's rows then have no writer and no reader.
bool prompt_lean();
/// Whether a prompt's GDP recurrence may run in blocks of 32 rows: a card that is not gfx12, or STRATA_NC_GDP_WY_MIN_T is set.  One answer for all cards
bool prompt_wy();
/// Whether this start computes with a trunk file's matrices (--trunk-gguf) on the current card; else `err` says what is missing.  Asked before the
/// blocks run: they stop the program at such a matrix otherwise
bool trunk_file_ready(std::string& err);
/// The same scratch carved from caller-owned device memory (the prompt path's loan from the expert cache): `bytes` must
/// hold scratch_bytes(max_T, max_ctx); the memory is not freed by scratch_destroy.
bool scratch_create_in(Scratch& s, void* base, size_t bytes, int max_T, int64_t max_ctx, std::string& err, void* blas = nullptr);
/// A prompt's scratch with prompt_lean(), in caller-owned device memory of l.total bytes: `gdp` for the GDP blocks, `dsa` for the DSA ones, one
/// region whose buffers take turns (prompt_layout.hpp).  What a prompt never touches is null; so are latent_in, topk_ids and topk_wts,
/// which the caller sets.  Both use one BLAS handle, gdp's.
bool prompt_scratch_create(Scratch& gdp, Scratch& dsa, void* base, const prompt::PromptLayout& l, int max_T, int64_t max_ctx, std::string& err,
                           void* blas = nullptr);
void scratch_destroy(Scratch& s);

}  // namespace strata::nano
