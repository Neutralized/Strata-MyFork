// include/strata/nano/weights.hpp - NemoChonk-Nano's device weights (WP2): what `nano::block` / `nano::mtp_block`
// read, in the form UP loads them (src-nemochonk-base engine/src/nemochonk/nc_engine.cu, the native-GGUF loaders
// gguf_upload_* / gguf_load_gdp / gguf_load_dsa / gguf_load_moe_dense_only, trunk upload ~3600-3700, MTP 3723+).
//
// Loaded forms (UP's), per GGUF dtype:
//   * matrices (Q8_0, and the F32 router / MTP indexer.proj): the GGUF bytes unchanged ("raw"), row-major, one row per
//     output feature, `cols` = GGUF dim 0 = the input width.  UP gguf_upload_linear's raw path.  The router stays F32
//     (no BF16 rounding, unlike tools/iq_pack.py).
//   * fused input projections: UP gguf_try_upload_linear_stacked - the same-type matrices' rows one after another in
//     one buffer (GDP: q|k|v|gate|alpha|beta, UP fused_in_mode 6; DSA: q|k|v|idx_k|idx_proj, fused_in_mode 5).  The
//     single matrices are views into it.  Where the types differ (the MTP DSA: indexer.proj is F32) nothing is fused
//     and each matrix has its own buffer (fused_in_mode 0); `in_fused.d` is then nullptr.
//   * RMSNorm / LayerNorm weights and biases (GGUF F32): bf16, round-to-nearest-even (UP gguf_upload_bf16 /
//     nc_dq::f32_to_bf16_rn).
//   * GDP conv (ssm_conv1d F32 [4, 16896]): bf16 RNE, split into q / k / v by channel, each [channels][4] (tap fastest).
//   * F32 vectors kept F32: ssm_a (already -exp(A)), ssm_dt.bias, exp_probs_b, hc_*_read / hc_*_write, hc_head_read.
//   * hc_*_mix (F16 [3, 3]): only the diagonal, F32 [3] (UP gguf_upload_hc_mix_diag: mat[r * 3 + r]),
//     the official F32 value where the GGUF's fp16 is its rounding (retention.hpp).
//   * token_embd (Q8_0): raw.  UP keeps it on the host and dequantizes the picked rows to bf16 (stage_token_embeddings);
//     here the host rows are the mapped GGUF (`ModelWeights::embd.host`) and a raw device copy is on device 0.
//   * routed experts (MXFP4 type 39): NOT here.  They stay in the GGUF; the expert table
//     (strata/kernels/cpu/expert_layout.hpp, expert_layout_load_nano) says where each one is.
//
// Placement: blocks 0 .. kSplitLayer-1 on device 0, the rest on device 1; head (hc_head_read, output_norm, output)
// and the MTP block on the last device (UP: the last GPU).
//
// GPU-free header: device pointers are raw (bf16 = uint16_t bits).
#pragma once

#include "strata/nano/layer_table.hpp"
#include "strata/nano/shape.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata {
class GgufModel;
class GgufFile;
}

namespace strata::nano {

inline constexpr int kSplitLayer = 14;            ///< blocks [0, 14) on device 0, [14, 40) on device 1
inline constexpr uint32_t kGgufF32 = 0, kGgufF16 = 1, kGgufQ8_0 = 8, kGgufBF16 = 30;
inline constexpr uint32_t kHeadPlanes = 0x5038;   ///< not a GGUF type: Q8_0 rows in two halves (src/nano/nano_planes.cu); raw readers refuse it
inline constexpr int kGdpFusedRows = kGdpQ + kGdpK + kGdpV + kGdpO + kGdpVHeads + kGdpBeta;   ///< 18528
inline constexpr int kDsaFusedRows = kDsaQ + 2 * kDsaHeadDim + kIdxDim + kIdxHeads;           ///< 4740

/// One matrix on the device in its GGUF block form: `rows` output features of `cols` inputs, `row_bytes` apart.
struct QMat {
    const uint8_t* d = nullptr;   ///< device; row r at d + r * row_bytes
    uint32_t type = 0;            ///< GGUF type: kGgufQ8_0 (34 B / 32 values), kGgufF32 or kGgufBF16; or kTrunkFp8 (trunk_format.hpp)
    int rows = 0;                 ///< N (GGUF dim 1)
    int cols = 0;                 ///< K (GGUF dim 0)
    size_t row_bytes = 0;
    size_t bytes() const { return (size_t) rows * row_bytes; }
    explicit operator bool() const { return d != nullptr; }
};

/// One wide-residual connection (hc_attn_* / hc_ffn_*): read / write vectors and the mix diagonal, F32 [3] each.
struct WideConn {
    const float* read = nullptr;      ///< hc_<k>_read.weight   F32 [3]   (UP WideConnWeights::d_read_logit)
    const float* write = nullptr;     ///< hc_<k>_write.weight  F32 [3]   (d_write_logit)
    const float* mix_diag = nullptr;  ///< hc_<k>_mix.weight    F16 [3,3] -> F32 [3] diagonal (d_ret_logit)
};

/// GDP (Gated Delta Product) mixer.  UP GdpWeights.
struct GdpWeights {
    QMat in_fused;                    ///< Q8_0 [18528 x 3072]: attn_q | attn_k | attn_v | attn_gate | ssm_alpha | ssm_beta
    QMat wq;                          ///< attn_q.weight    [3072 x 3072]  view
    QMat wk;                          ///< attn_k.weight    [9216 x 3072]  view
    QMat wv;                          ///< attn_v.weight    [4608 x 3072]  view
    QMat wgate;                       ///< attn_gate.weight [1536 x 3072]  view (UP wo_gate)
    QMat walpha;                      ///< ssm_alpha.weight [24 x 3072]    view (UP w_decay)
    QMat wbeta;                       ///< ssm_beta.weight  [72 x 3072]    view (UP w_beta)
    const uint16_t* conv_q = nullptr; ///< ssm_conv1d channels [0, 3072)      bf16 [3072][4]
    const uint16_t* conv_k = nullptr; ///< channels [3072, 12288)             bf16 [9216][4]
    const uint16_t* conv_v = nullptr; ///< channels [12288, 16896)            bf16 [4608][4]
    const float* ssm_a = nullptr;     ///< ssm_a.weight F32 [24] (= -exp(A); UP A_log)
    const float* dt_bias = nullptr;   ///< ssm_dt.bias  F32 [24]
    const uint16_t* ssm_norm = nullptr; ///< ssm_norm.weight bf16 [1536] (UP o_norm)
    QMat wo;                          ///< attn_output.weight Q8_0 [3072 x 1536]
};

/// DSA (MQA, NoPE) mixer with its indexer.  UP DsaWeights.
struct DsaWeights {
    QMat in_fused;                    ///< trunk: Q8_0 [4740 x 3072] attn_q | attn_k | attn_v | indexer.attn_k | indexer.proj; MTP: none
    QMat in_four;                          ///< q, k, v, indexer k stacked where proj is of another type (the MTP block), else empty
    QMat in_fp8;                      ///< a trunk file's (--trunk-gguf): FP8 [4608 x 3072] attn_q | attn_k | attn_v; in_fused is empty then
    QMat in_bf16;                     ///< and BF16 [132 x 3072] indexer.attn_k | indexer.proj
    QMat wq;                          ///< attn_q.weight          [4096 x 3072]
    QMat wk;                          ///< attn_k.weight          [256 x 3072]
    QMat wv;                          ///< attn_v.weight          [256 x 3072]
    QMat idx_wk;                      ///< indexer.attn_k.weight  [128 x 3072]
    QMat idx_proj;                    ///< indexer.proj.weight    [4 x 3072]  (Q8_0 in the trunk, F32 in the MTP file)
    QMat wo;                          ///< attn_output.weight     Q8_0 [3072 x 4096]
    const uint16_t* idx_q_norm_w = nullptr; ///< indexer.q_norm.weight bf16 [3072] (LayerNorm)
    const uint16_t* idx_q_norm_b = nullptr; ///< indexer.q_norm.bias   bf16 [3072]
    QMat idx_wq_b;                    ///< indexer.attn_q_b.weight Q8_0 [512 x 3072]
    const uint16_t* idx_k_norm_w = nullptr; ///< indexer.k_norm.weight bf16 [128] (LayerNorm)
    const uint16_t* idx_k_norm_b = nullptr; ///< indexer.k_norm.bias   bf16 [128]
};

/// Dense FFN (layers 0, 1, 38, 39): up -> ClampedReLU2 -> down, no gate.
struct DenseWeights {
    QMat up;                          ///< ffn_up.weight   Q8_0 [12288 x 3072]
    QMat down;                        ///< ffn_down.weight Q8_0 [3072 x 12288]
};

/// The latent MoE's dense part (UP MoeLayerWeights without the routed experts).
struct MoeWeights {
    const float* hc_moe_read = nullptr;     ///< hc_moe_read.weight F32 [3] (trunk; the MTP block has none)
    const uint16_t* pre_exp_norm = nullptr; ///< ffn_pre_exp_norm.weight bf16 [3072]
    QMat router;                            ///< ffn_gate_inp.weight F32 [512 x 3072]: as bf16 when every value is one (kGgufBF16), else raw F32
    const float* exp_probs_b = nullptr;     ///< exp_probs_b.bias F32 [512] (selection only)
    QMat latent_down;                       ///< ffn_latent_down.weight Q8_0 [768 x 3072]
    const uint16_t* routed_norm = nullptr;  ///< ffn_routed_norm.weight bf16 [768]
    QMat latent_up;                         ///< ffn_latent_up.weight Q8_0 [3072 x 768]
    QMat shared_up;                         ///< ffn_up_shexp.weight Q8_0 [4096 x 3072]
    QMat shared_down;                       ///< ffn_down_shexp.weight Q8_0 [3072 x 4096]
    int expert_row = -1;                    ///< the expert table row (= the layer, 40 for the MTP block)
};

/// One block's device weights.  Only the parts its NanoLayer row names are set.
struct LayerWeights {
    int layer = 0;                          ///< 0..39, 40 = the MTP block
    int device = 0;                         ///< the GPU slot it lives on (0 or 1)
    NanoLayer row{};
    const uint16_t* attn_norm = nullptr;    ///< attn_norm.weight bf16 [3072]
    WideConn attn;                          ///< hc_attn_* (trunk)
    GdpWeights gdp;                         ///< row.mixer == GDP
    DsaWeights dsa;                         ///< row.mixer == DSA (and the MTP block)
    const uint16_t* ffn_norm = nullptr;     ///< ffn_norm.weight bf16 [3072] (Dense, MoE, MTP)
    WideConn ffn;                           ///< hc_ffn_* (trunk Dense / MoE)
    DenseWeights dense;                     ///< row.ffn == Dense
    MoeWeights moe;                         ///< row.ffn == MoE (and the MTP block)
    // MTP block only (blk.40 of the MTP GGUF)
    const uint16_t* enorm = nullptr;        ///< nextn.enorm.weight bf16 [3072]
    const uint16_t* hnorm = nullptr;        ///< nextn.hnorm.weight bf16 [3072]
    const uint16_t* shared_head_norm = nullptr; ///< nextn.shared_head_norm.weight bf16 [3072] (UP mtp final_norm)
    QMat eh_proj;                           ///< nextn.eh_proj.weight Q8_0 [3072 x 6144]
};

/// The LM head (last device).
struct HeadWeights {
    int device = 0;
    const float* hc_head_read = nullptr;    ///< hc_head_read.weight F32 [3] (UP d_readout_logit)
    const uint16_t* output_norm = nullptr;  ///< output_norm.weight bf16 [3072] (UP d_final_norm_w)
    QMat output;                            ///< output.weight Q8_0 [262144 x 3072]; type kHeadPlanes: the same rows in two halves
};

/// token_embd.weight Q8_0 [262144 x 3072].
struct EmbedTable {
    const uint8_t* host = nullptr;          ///< the mapped GGUF rows (valid while ModelWeights lives)
    QMat dev;                               ///< raw device copy on device `device`
    int device = 0;
    size_t row_bytes = 0;                   ///< 3264
};

struct LoadOptions {
    int devices[2] = {0, 1};                ///< GPU ids for slot 0 and slot 1
    int split_layer = kSplitLayer;
    std::string mtp_path;                   ///< the MTP GGUF ("" = no MTP block)
    std::string trunk_path;                 ///< a trunk file ("" = none): its matrices replace the GGUF's of the same names (trunk_format.hpp)
    bool embd_on_device = true;
    bool head_planes = false;               ///< output.weight in two halves (head_planes_make)
};

/// Every device weight of the model, plus the open GGUF files (the mappings the host rows and experts point into).
struct ModelWeights {
    std::array<LayerWeights, kLayers> layers{};
    HeadWeights head;
    EmbedTable embd;
    bool has_mtp = false;
    LayerWeights mtp;                       ///< the MTP block (layer 40), on the head's device
    int ret_exact = 0, ret_file = 0;        ///< retention constants taken from retention.hpp / as the GGUF has them
    int split_layer = kSplitLayer;
    int devices[2] = {0, 1};
    uint64_t device_bytes[2] = {0, 0};      ///< bytes allocated per slot
    std::shared_ptr<strata::GgufModel> trunk;
    std::shared_ptr<strata::GgufModel> mtp_file;
    std::vector<std::pair<int, void*>> allocs;   ///< (slot, device pointer), freed by free_weights
    const LayerWeights& operator[](int l) const { return layers[(size_t) l]; }
};

/// Checks the trunk (all shards; and the MTP file when given) against the Nano tensor tables
/// (core::check_gguf_layout), then uploads every dense weight to its device.  False with `err` on failure; what
/// was allocated stays in `w.allocs` (free_weights releases it).
bool load_weights(const std::string& trunk_shard, const LoadOptions& opt, ModelWeights& w, std::string& err);
void free_weights(ModelWeights& w);

/// Writes `dir/index.txt` and one .bin per sample: the device bytes of one sample of every loaded form (stacked
/// Q8_0, single Q8_0 rows, the F32 router, bf16 norms / biases / conv, F32 vectors, the mix diagonal, the MTP block's
/// unfused and F32 matrices) and `dir/experts.txt` (the expert table's offsets).  ~/pi-eval/nano/wp2_compare.cpp
/// rebuilds each sample with UP's own loader code (nc_gguf.hpp) and compares.
bool dump_weight_samples(const ModelWeights& w, const std::string& dir, std::string& err);

/// A neutral expert profile (`STRP` v1, 40 x 512): every MoE layer's 512 experts ranked round-robin across the MoE
/// layers (expert 0 of each MoE layer, then expert 1, ...), the no-FFN / dense layers absent.  With `mtp` the MTP
/// block's row 40 is added the same way (41 x 512).
bool write_neutral_profile(const std::string& path, bool mtp, std::string& err);

}  // namespace strata::nano
