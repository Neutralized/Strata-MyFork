// include/strata/nano/shape.hpp - NemoChonk-Nano-95B-A7B: every dimension the Nano code is written for, and the
// check that a GGUF (`general.architecture = nemochonk`) has exactly that shape.
//
// The Nano build (branch nano-on-qwen4, -DSTRATA_ARCH_NANO=ON) runs this one model, so the dimensions are compile-time
// constants (kernels may use them as template / constexpr sizes).  `read_nano_shape` reads the GGUF keys and refuses a
// file whose value differs from the constant, naming the key.  Source of truth for the math: the unmodified upstream
// engine src-nemochonk-base/engine/src/nemochonk (nc_config.hpp parse_nc_config_from_gguf), cited as UP below.
//
// Header-only and GPU-free (the GGUF reader only): the program, the tools and the tests share it.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_family.hpp"

#include <cmath>
#include <cstdint>
#include <string>

namespace strata::nano {

// ---- trunk
inline constexpr int kHidden = 3072;          ///< embedding_length (H)
inline constexpr int kLayers = 40;            ///< block_count of the trunk file (the MTP file says 41 = 40 + nextn 1)
inline constexpr int kVocab = 262144;         ///< vocab_size (Tekken)
inline constexpr int kStreams = 3;            ///< hyper_connection.count: wide residual, 3 F32 streams [T][3][H]
inline constexpr float kRmsEps = 1e-5f;       ///< attention.layer_norm_rms_epsilon (every RMSNorm)
inline constexpr float kWideMaxForget = 0.1f; ///< UP cfg.wide_max_forget (retention clamp of the wide write; not in GGUF)

// ---- GDP (Gated Delta Product) mixer, 32 layers.  UP: q [24 x 128], k [3 x 24 x 128], v [3 x 24 x 64]
inline constexpr int kGdpQkHeads = 24;        ///< ssm.group_count
inline constexpr int kGdpVHeads = 24;         ///< ssm.time_step_rank
inline constexpr int kGdpKDim = 128;          ///< ssm.state_size: q/k head width
inline constexpr int kGdpVDim = 64;           ///< ssm.inner_size / ssm.time_step_rank: v head width
inline constexpr int kGdpHouseholder = 3;     ///< blk.N.attn_k rows / (24 * 128)
inline constexpr int kGdpConvK = 4;           ///< ssm.conv_kernel (3 history taps)
inline constexpr int kGdpQ = kGdpQkHeads * kGdpKDim;                     ///< 3072  attn_q out
inline constexpr int kGdpK = kGdpHouseholder * kGdpQkHeads * kGdpKDim;   ///< 9216  attn_k out
inline constexpr int kGdpV = kGdpHouseholder * kGdpVHeads * kGdpVDim;    ///< 4608  attn_v out
inline constexpr int kGdpO = kGdpVHeads * kGdpVDim;                      ///< 1536  ssm.inner_size: attn_gate out, attn_output in
inline constexpr int kGdpConvCh = kGdpQ + kGdpK + kGdpV;                 ///< 16896 conv channels (ssm_conv1d [4, 16896] F32)
inline constexpr int kGdpBeta = kGdpHouseholder * kGdpVHeads;            ///< 72    ssm_beta out
// ssm_a is stored as -exp(A) already; the output gate is norm(o * silu(z)) * ssm_norm (UP).

// ---- DSA (full / sparse MQA, NoPE, no q/k norm, no output gate) mixer, 8 layers
inline constexpr int kDsaHeads = 16;          ///< attention.head_count
inline constexpr int kDsaKvHeads = 1;         ///< attention.head_count_kv (non-zero entries)
inline constexpr int kDsaHeadDim = 256;       ///< attention.key_length = value_length
inline constexpr int kDsaQ = kDsaHeads * kDsaHeadDim;   ///< 4096 attn_q out, attn_output in
inline constexpr int kIdxHeads = 4;           ///< attention.indexer.head_count (q_b 3072 -> 4 x 128, proj 3072 -> 4)
inline constexpr int kIdxDim = 128;           ///< attention.indexer.key_length (indexer k 3072 -> 128, LayerNorm with bias)
inline constexpr int kIdxTopK = 2048;         ///< attention.indexer.top_k; the indexer runs only when pos0 + T > kIdxTopK
inline constexpr float kDsaNormEps = 1e-6f;   ///< attention.layer_norm_epsilon (indexer LayerNorm)

// ---- FFN: latent shortcut MoE (28 layers), dense (4 layers), none (8 layers)
inline constexpr int kExperts = 512;          ///< expert_count
inline constexpr int kTopK = 10;              ///< expert_used_count
inline constexpr int kLatent = 768;           ///< moe_latent_size: the routed experts' input and output width
inline constexpr int kExpertFF = 4096;        ///< expert_feed_forward_length: routed experts 768 -> 4096 -> 768, MXFP4, no gate
inline constexpr int kSharedFF = 4096;        ///< shared expert 3072 -> 4096 -> 3072 (Q8_0, no gate); expert_shared_count = 1
inline constexpr int kDenseFF = 12288;        ///< feed_forward_length of layers 0, 1, 38, 39 (Q8_0, no gate)
inline constexpr float kRoutedScale = 3.16f;  ///< expert_weights_scale (weights normalized first: expert_weights_norm)
inline constexpr float kClamp = 16.0f;        ///< ClampedReLU2: (tanh(x / 16) * 16)^2 for x > 0 (UP nc_clamped_relu2), every FFN
// Router: ffn_gate_inp F32 [3072, 512] + exp_probs_b; sigmoid (expert_gating_func 2), the bias only for selection
// (router_bias_space = score), top-10, weights normalized then * 3.16.  Router and routed path read the PRE-mixer
// streams through hc_moe_read + ffn_pre_exp_norm (UP nc_engine.cu:4574-4582).

// ---- MTP head (its own GGUF, mtp-*.gguf): one DSA block with its own indexer + latent MoE, eh_proj 6144 -> 3072,
// a single bf16 residual (no wide streams); input = the trunk's FINAL NORMED h and the next token's embedding.
inline constexpr int kMtpEhIn = 2 * kHidden;  ///< 6144
inline constexpr float kSamplingTemp = 1.0f, kSamplingTopP = 1.0f, kSamplingMinP = 0.005f;   ///< general.sampling.* of the MTP file

/// The shape read from one Nano GGUF.  The dimensions are checked equal to the constants above, so code may use either;
/// the fields here are what the constants cannot say: the file's own layout and the optional keys.
struct NanoShape {
    int block_count = kLayers;          ///< in this file (41 in the MTP file)
    int nextn_layers = 0;               ///< nextn_predict_layers (1 in the MTP file, absent in the trunk)
    int64_t context_length = 0;         ///< context_length (1048576)
    bool has_decay_lower_bound = false; ///< ssm.decay_lower_bound present (Nano: absent)
    float decay_lower_bound = -1e30f;
    bool is_trunk() const { return nextn_layers == 0; }
};

namespace detail {
inline bool shape_int(const strata::GgufFile& g, const char* key, int64_t want, std::string& err) {
    const strata::MetaValue* v = g.get(std::string("nemochonk.") + key);
    if (v == nullptr || !v->is_num()) { err = std::string("missing nemochonk.") + key; return false; }
    if ((int64_t) v->u != want) {
        err = std::string("nemochonk.") + key + " is " + std::to_string((int64_t) v->u) + ", the Nano build is compiled for " + std::to_string(want);
        return false;
    }
    return true;
}
inline bool shape_float(const strata::GgufFile& g, const char* key, float want, std::string& err) {
    const strata::MetaValue* v = g.get(std::string("nemochonk.") + key);
    if (v == nullptr || !v->is_num()) { err = std::string("missing nemochonk.") + key; return false; }
    if (std::fabs(v->num() - (double) want) > 1e-6 * std::fabs((double) want) + 1e-12) {
        err = std::string("nemochonk.") + key + " is " + std::to_string(v->num()) + ", the Nano build is compiled for " + std::to_string(want);
        return false;
    }
    return true;
}
}  // namespace detail

/// Reads and checks the metadata shard `g` (shard 1 of a split trunk, or the MTP file).  False with `err` naming the
/// first key that is missing or differs.  Reads metadata only (the tensor directory is not needed).
inline bool read_nano_shape(const strata::GgufFile& g, NanoShape& s, std::string& err) {
    s = NanoShape{};
    if (strata::model_family(g) != strata::ModelFamily::Nano) {
        const strata::MetaValue* a = g.get("general.architecture");
        err = "general.architecture is '" + (a ? a->s : std::string("<missing>")) + "', the Nano build runs 'nemochonk'";
        return false;
    }
    if (const strata::MetaValue* v = g.get("nemochonk.nextn_predict_layers")) s.nextn_layers = (int) v->u;
    if (s.nextn_layers < 0 || s.nextn_layers > 1) { err = "nemochonk.nextn_predict_layers must be 0 or 1"; return false; }
    using detail::shape_int;
    using detail::shape_float;
    if (!shape_int(g, "block_count", kLayers + s.nextn_layers, err)) return false;
    s.block_count = kLayers + s.nextn_layers;
    if (const strata::MetaValue* v = g.get("nemochonk.context_length")) s.context_length = (int64_t) v->u;
    if (!shape_int(g, "embedding_length", kHidden, err) || !shape_int(g, "vocab_size", kVocab, err) ||
        !shape_int(g, "hyper_connection.count", kStreams, err) ||
        !shape_float(g, "attention.layer_norm_rms_epsilon", kRmsEps, err) ||
        !shape_int(g, "ssm.group_count", kGdpQkHeads, err) || !shape_int(g, "ssm.time_step_rank", kGdpVHeads, err) ||
        !shape_int(g, "ssm.state_size", kGdpKDim, err) || !shape_int(g, "ssm.inner_size", kGdpO, err) ||
        !shape_int(g, "ssm.conv_kernel", kGdpConvK, err) ||
        !shape_int(g, "attention.head_count", kDsaHeads, err) || !shape_int(g, "attention.key_length", kDsaHeadDim, err) ||
        !shape_int(g, "attention.value_length", kDsaHeadDim, err) ||
        !shape_int(g, "attention.indexer.head_count", kIdxHeads, err) ||
        !shape_int(g, "attention.indexer.key_length", kIdxDim, err) ||
        !shape_int(g, "attention.indexer.top_k", kIdxTopK, err) ||
        !shape_float(g, "attention.layer_norm_epsilon", kDsaNormEps, err) ||
        !shape_int(g, "expert_count", kExperts, err) || !shape_int(g, "expert_used_count", kTopK, err) ||
        !shape_int(g, "expert_shared_count", 1, err) || !shape_int(g, "moe_latent_size", kLatent, err) ||
        !shape_float(g, "expert_weights_scale", kRoutedScale, err) || !shape_int(g, "expert_weights_norm", 1, err) ||
        !shape_int(g, "expert_gating_func", 2, err))
        return false;
    if (const strata::MetaValue* v = g.get("nemochonk.router_bias_space"))
        if (v->s != "score") { err = "nemochonk.router_bias_space is '" + v->s + "', the Nano build is written for 'score'"; return false; }
    if (const strata::MetaValue* v = g.get("nemochonk.squared_relu_clamp_scale"))
        if (std::fabs(v->num() - (double) kClamp) > 1e-6) { err = "nemochonk.squared_relu_clamp_scale is not 16"; return false; }
    if (const strata::MetaValue* v = g.get("nemochonk.ssm.decay_lower_bound")) {
        s.has_decay_lower_bound = true;
        s.decay_lower_bound = (float) v->num();
    }
    // GDP householder count from the first GDP block's attn_k in this shard, as UP does (absent from the MTP file)
    for (int b = 0; b < kLayers; ++b) {
        const strata::TensorInfo* tk = g.find("blk." + std::to_string(b) + ".attn_k.weight");
        if (tk == nullptr || g.find("blk." + std::to_string(b) + ".ssm_conv1d.weight") == nullptr || tk->shape.size() < 2) continue;
        if (tk->shape[1] != (uint64_t) kGdpK) {
            err = "blk." + std::to_string(b) + ".attn_k.weight has " + std::to_string(tk->shape[1]) + " rows, the Nano build is compiled for " +
                  std::to_string(kGdpK) + " (3 householder x 24 x 128)";
            return false;
        }
        break;
    }
    return true;
}

}  // namespace strata::nano
