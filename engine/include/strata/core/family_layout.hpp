// include/strata/core/family_layout.hpp - per model family: the geometry read from a GGUF's metadata, and the
// tensor layout table (every tensor of a layer, by name and GGUF shape) checked against a model file's directory.
//
// Header-only and GPU-free: the engine, the tools and the unit tests (tests/core/model_family_test.cpp) share it.
//
//   * geometry_from_gguf: fills core::ModelGeometry from "<arch>.*" keys.  For qwen4exp the keys a file does not
//     carry keep Flash-Next's values (the struct defaults, which every published qwen4exp file matches); for
//     qwen35moe every key is required (check_architecture_qwen35moe).
//   * compiled_geometry_mismatch: the first field where a geometry differs from the shapes this engine's kernels
//     are built for (the expert count and top-k are run-time values and are not compared).
//   * layer_tensors / global_tensors: the layout tables, NemoChonk-Nano's only (branch nano-on-qwen4).  Names are
//     GGUF names (blk.N.<suffix>), with the GGUF type and shape (dim 0 contiguous), as tools/gguf_reader.py prints them.
//   * check_gguf_layout: every table entry present (in any shard) with its type and shape, inside its file; and no
//     tensor the table does not name.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_family.hpp"
#include "strata/core/geometry.hpp"
#if defined(STRATA_NANO)
#include "strata/nano/layer_table.hpp"
#include "strata/nano/shape.hpp"
#endif

#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace strata::core {

#if defined(STRATA_NANO)
/// NemoChonk-Nano (`nemochonk`): the shape and the layer pattern are checked against the compiled Nano constants
/// (strata/nano/shape.hpp, layer_table.hpp), then `g` gets the machinery fields (geometries/nano.hpp's set: hidden,
/// layers, vocab, eps, experts, top-k, expert / shared FF).  The Qwen-only fields keep ModelGeometry's defaults, as in
/// geometries/nano.hpp, so compiled_geometry_mismatch has nothing to report for them.  Nano's own dimensions are read
/// from strata::nano, never from `g`.
inline bool nano_geometry_from_gguf(const strata::GgufFile& meta, ModelGeometry& g, int64_t& top_k, std::string& err) {
    err = strata::check_architecture(meta);   // gguf_reader.hpp's Nano branch (read_geometry_nano)
    if (!err.empty()) { err = meta.path() + ": " + err; return false; }
    strata::nano::NanoShape shape;
    if (!strata::nano::read_nano_shape(meta, shape, err)) { err = meta.path() + ": " + err; return false; }
    if (shape.is_trunk()) {
        strata::nano::NanoLayerTable table;
        if (!strata::nano::read_layer_table(meta, table, err)) { err = meta.path() + ": " + err; return false; }
    }
    g = ModelGeometry{};
    g.family = strata::ModelFamily::Nano;
    g.n_embd = strata::nano::kHidden;
    g.n_layers = strata::nano::kLayers;
    g.n_mtp_layers = shape.nextn_layers;
    g.n_vocab = strata::nano::kVocab;
    g.rms_eps = strata::nano::kRmsEps;
    g.n_expert = strata::nano::kExperts;
    g.n_expert_used = top_k = strata::nano::kTopK;
    g.n_ff = strata::nano::kExpertFF;
    g.n_ff_shexp = strata::nano::kSharedFF;
    return true;
}

#endif
/// Fills `g` (and `top_k`, the experts per token) from the metadata shard `meta`.  False with `err` when the
/// architecture guard refuses the file or a key has an impossible value.
inline bool geometry_from_gguf(const strata::GgufFile& meta, ModelGeometry& g, int64_t& top_k, std::string& err) {
#if defined(STRATA_NANO)
    if (strata::model_family(meta) == strata::ModelFamily::Nano) return nano_geometry_from_gguf(meta, g, top_k, err);
#endif
    err = strata::check_architecture(meta);
    if (!err.empty()) return false;
    const strata::ModelFamily family = strata::model_family(meta);
    const std::string p = std::string(strata::model_family_arch(family)) + ".";
    g = ModelGeometry{};
    g.family = family;
    // a key the file carries replaces the default; `required` keys were checked present by the guard
    auto num = [&](const char* key, int64_t& dst) {
        if (const strata::MetaValue* v = meta.get(p + key))
            if (v->is_num()) dst = (int64_t) v->u;
    };
    int64_t block_count = g.n_layers, key_length = g.head_dim, value_length = -1;
    num("block_count", block_count);
    num("embedding_length", g.n_embd);
    num("attention.head_count", g.n_head);
    num("attention.head_count_kv", g.n_head_kv);
    num("attention.key_length", key_length);
    num("attention.value_length", value_length);
    num("expert_count", g.n_expert);
    top_k = 10;
    num("expert_used_count", top_k);
    g.n_expert_used = top_k;
    num("expert_feed_forward_length", g.n_ff);
    num("expert_shared_feed_forward_length", g.n_ff_shexp);
    num("ssm.conv_kernel", g.ssm_d_conv);
    num("ssm.state_size", g.ssm_state_size);
    num("ssm.group_count", g.ssm_k_heads);
    num("ssm.time_step_rank", g.ssm_v_heads);
    num("ssm.inner_size", g.ssm_value_dim);
    num("full_attention_interval", g.qsa_interval);
    g.head_dim = key_length;
    // An in-file MTP block is not a Qwen3.6-only thing: Qwen4-35B-A3B (`qwen4exp`, released 2026-12-03) carries
    // its single MTP layer as blk.<block_count-1>, announced by the same key.  Flash-Next files do not carry the
    // key, so n_mtp_layers stays 0 there.  Only a build whose compiled shape has an in-file MTP block (q4_lite) reads
    // it for qwen4exp; every other shape keeps the code it had.
    if (family == strata::ModelFamily::Qwen35Moe || kCompiledGeometry.n_mtp_layers > 0)
        num("nextn_predict_layers", g.n_mtp_layers);
    if (family == strata::ModelFamily::Qwen35Moe) {
        // #6522: Ollama/llama.cpp GGUFs may encode attention.head_count_kv (and head_count) as a per-layer array
        // (e.g. [0,0,0,2] x 10); resolve via the shared helper so we never fall back to entry 0 or defaults.
        std::string per_err = strata::read_qwen35moe_layer_int(meta, "qwen35moe.attention.head_count", block_count,
                                                               g.n_mtp_layers, g.qsa_interval, g.n_head);
        if (!per_err.empty()) { err = per_err; return false; }
        per_err = strata::read_qwen35moe_layer_int(meta, "qwen35moe.attention.head_count_kv", block_count,
                                                  g.n_mtp_layers, g.qsa_interval, g.n_head_kv);
        if (!per_err.empty()) { err = per_err; return false; }
        g.hc = g.hc_lr = 0;                 // a plain pre-norm residual
        g.idx_q_heads = g.idx_key_dim = 0;  // dense attention, no sparse indexer
    } else {
        num("hyper_connection.count", g.hc);
        num("hyper_connection.low_rank", g.hc_lr);
        num("attention.indexer.head_count", g.idx_q_heads);
        num("attention.indexer.key_length", g.idx_key_dim);
    }
    g.n_layers = block_count - g.n_mtp_layers;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
    if (const strata::MetaValue* v = meta.get("tokenizer.ggml.tokens"))
        if (v->type == strata::MetaType::ARRAY && v->count > 0) g.n_vocab = (int64_t) v->count;

    char buf[256];
    auto bad = [&](const char* what) {
        std::snprintf(buf, sizeof buf, "%s: %s", meta.path().c_str(), what);
        err = buf;
        return false;
    };
    if (g.n_layers <= 0 || g.n_embd <= 0 || g.n_head <= 0 || g.n_head_kv <= 0 || g.head_dim <= 0 || g.n_expert <= 0 ||
        top_k <= 0 || top_k > g.n_expert || g.n_ff <= 0 || g.ssm_state_size <= 0 || g.ssm_k_heads <= 0 ||
        g.ssm_v_heads <= 0 || g.ssm_d_conv <= 0 || g.qsa_interval < 2)
        return bad("a geometry key is zero or out of range");
    if (value_length >= 0 && value_length != key_length) return bad("attention.key_length != attention.value_length");
    if (g.ssm_value_dim != g.ssm_state_size * g.ssm_v_heads) return bad("ssm.inner_size != ssm.state_size * ssm.time_step_rank");
    if (g.ssm_v_heads % g.ssm_k_heads) return bad("ssm.time_step_rank is not a multiple of ssm.group_count");
    if (g.n_head % g.n_head_kv) return bad("attention.head_count is not a multiple of attention.head_count_kv");
    if (g.n_layers % g.qsa_interval) return bad("the layer count is not a multiple of full_attention_interval");
    return true;
}

/// The first geometry field that differs from the shapes this engine's kernels are built for (ModelGeometry's
/// defaults, Flash-Next's), as "<what> is <got>, this engine's kernels are built for <want>"; empty when none.
/// n_expert and top-k are run-time sizes (the Coder ships 256 experts) and n_vocab is the embedding's business.
inline std::string compiled_geometry_mismatch(const ModelGeometry& g) {
    const ModelGeometry& c = kCompiledGeometry;
    if (g.family != c.family)
        return std::string("the model is ") + strata::model_family_title(g.family) + ", this engine's kernels are built "
               "for " + strata::model_family_title(c.family);
#if defined(STRATA_NANO)
    if (g.family == strata::ModelFamily::Nano) {
        // Nano: only the machinery fields of geometries/nano.hpp; the shape itself was checked by read_nano_shape.  The
        // MTP head is its own file (n_mtp_layers 1 there), so it is not compared.
        if (g.n_embd != c.n_embd || g.n_layers != c.n_layers || g.n_vocab != c.n_vocab || g.n_ff != c.n_ff ||
            g.n_ff_shexp != c.n_ff_shexp)
            return "the NemoChonk-Nano machinery fields differ from geometries/nano.hpp";
        return {};
    }
#endif
    struct F {
        const char* what;
        int64_t got, want;
    };
    const F fields[] = {
        {"embedding_length", g.n_embd, c.n_embd},
        {"the layer count", g.n_layers, c.n_layers},
        {"full_attention_interval", g.qsa_interval, c.qsa_interval},
        {"ssm.state_size", g.ssm_state_size, c.ssm_state_size},
        {"ssm.group_count", g.ssm_k_heads, c.ssm_k_heads},
        {"ssm.time_step_rank", g.ssm_v_heads, c.ssm_v_heads},
        {"ssm.conv_kernel", g.ssm_d_conv, c.ssm_d_conv},
        {"the GDN conv channels", g.ssm_conv_channels, c.ssm_conv_channels},
        {"ssm.inner_size", g.ssm_value_dim, c.ssm_value_dim},
        {"attention.head_count", g.n_head, c.n_head},
        {"attention.head_count_kv", g.n_head_kv, c.n_head_kv},
        {"attention.key_length", g.head_dim, c.head_dim},
        {"attention.indexer.head_count", g.idx_q_heads, c.idx_q_heads},
        {"attention.indexer.key_length", g.idx_key_dim, c.idx_key_dim},
        {"hyper_connection.count", g.hc, c.hc},
        {"hyper_connection.low_rank", g.hc_lr, c.hc_lr},
        {"expert_feed_forward_length", g.n_ff, c.n_ff},
        {"expert_shared_feed_forward_length", g.n_ff_shexp, c.n_ff_shexp},
    };
    for (const F& f : fields)
        if (f.got != f.want) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "%s is %lld, this engine's kernels are built for %lld", f.what,
                          (long long) f.got, (long long) f.want);
            return buf;
        }
    // n_mtp_layers is file layout, not a kernel shape, where the compiled shape has an in-file MTP block (q4_lite): a
    // trunk view (no MTP block) and the published file (blk.40) are the same 40-layer model and both run there.
    // Every other shape still compares it, as before.
    if constexpr (kCompiledGeometry.n_mtp_layers == 0) {
        if (g.n_mtp_layers != c.n_mtp_layers) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "%s is %lld, this engine's kernels are built for %lld", "the in-file MTP layers",
                          (long long) g.n_mtp_layers, (long long) c.n_mtp_layers);
            return buf;
        }
    }
    return {};
}

#if defined(STRATA_NANO)
// ---- the NemoChonk-Nano layout tables (the Nano build runs no other family; the Qwen tables are gone)
//
// Every tensor of the trunk (1048 over its shards) and of the MTP file (29), by name, GGUF type and GGUF shape
// (dim 0 contiguous, trailing 1s dropped: the Nano files write 4 dims for every tensor).  check_gguf_layout also
// refuses a tensor the table does not name, so the tables are complete.
#else
enum class LayerKind { Gdn, Attention, Mtp };

inline LayerKind layer_kind(const ModelGeometry& g, int64_t layer) {
    if (layer >= g.n_layers) return LayerKind::Mtp;
    return is_qsa_layer(g, layer) ? LayerKind::Attention : LayerKind::Gdn;
}
#endif

/// One tensor of the layout table: its name (a blk.N. suffix for a layer's, the full name for a global one), its
/// GGUF type id and its GGUF shape.
struct TensorWant {
    std::string name;
#if defined(STRATA_NANO)
    uint32_t type = 0;
#endif
    std::vector<int64_t> shape;
};

#if defined(STRATA_NANO)
inline constexpr uint32_t kNanoF32 = 0, kNanoF16 = 1, kNanoQ8_0 = 8, kNanoMxfp4 = 39, kNanoQ2_0 = 42;

/// Every tensor of block `layer` (0..39 the trunk; 40 the MTP file's block).  `g` is unused (the Nano shape is
/// compiled); it stays in the signature the callers know.
#else
/// Every tensor of layer `layer` (kind from `layer_kind`), by family.
#endif
inline std::vector<TensorWant> layer_tensors(const ModelGeometry& g, int64_t layer) {
#if defined(STRATA_NANO)
    (void) g;
    namespace n = strata::nano;
    const bool mtp = layer >= n::kLayers;
    const bool dsa = mtp || n::is_dsa((int) layer);
    const n::Ffn ffn = mtp ? n::Ffn::MoE : n::ffn_of((int) layer);
    const int64_t H = n::kHidden;
#else
    const LayerKind kind = layer_kind(g, layer);
    const int64_t N = g.n_embd, NE = g.n_expert, FF = g.n_ff, FS = g.n_ff_shexp;
#endif
    std::vector<TensorWant> t;
#if defined(STRATA_NANO)
    auto add = [&](const char* s, uint32_t type, std::vector<int64_t> shape) { t.push_back({s, type, std::move(shape)}); };
    add("attn_norm.weight", kNanoF32, {H});
    if (!mtp) {
        add("hc_attn_read.weight", kNanoF32, {n::kStreams});
        add("hc_attn_write.weight", kNanoF32, {n::kStreams});
        add("hc_attn_mix.weight", kNanoF16, {n::kStreams, n::kStreams});
#else
    auto add = [&](const char* s, std::vector<int64_t> shape) { t.push_back({s, std::move(shape)}); };
    // MoE, every layer (the MTP block's too)
    add("ffn_gate_inp.weight", {N, NE});
    add("ffn_gate_inp_shexp.weight", {N});
    add("ffn_gate_shexp.weight", {N, FS});
    add("ffn_up_shexp.weight", {N, FS});
    add("ffn_down_shexp.weight", {FS, N});
    add("ffn_gate_exps.weight", {N, FF, NE});
    add("ffn_up_exps.weight", {N, FF, NE});
    add("ffn_down_exps.weight", {FF, N, NE});
    if (g.has_hyper_connections()) {
        // gated residual (Flash-Next): `gr_read` transposes, so the file's orientation is [hc_dim, hc_lr] / [hc_lr, hc_dim]
        const int64_t H = g.hc_dim();
        add("hc_attn_down.weight", {H, g.hc_lr});
        add("hc_attn_up.weight", {g.hc_lr, H});
        add("hc_attn_inject.weight", {H, g.hc});
        add("hc_attn_norm.weight", {H});
        add("hc_ffn_down.weight", {H, g.hc_lr});
        add("hc_ffn_up.weight", {g.hc_lr, H});
        add("hc_ffn_inject.weight", {H, g.hc});
        add("hc_ffn_norm.weight", {H});
    } else {
        // plain pre-norm residual (qwen35moe): x += mixer(rms(x)); x += moe(rms(x))
        add("attn_norm.weight", {N});
        add("post_attention_norm.weight", {N});
#endif
    }
#if defined(STRATA_NANO)
    if (!dsa) {
        add("attn_q.weight", kNanoQ8_0, {H, n::kGdpQ});
        add("attn_k.weight", kNanoQ8_0, {H, n::kGdpK});
        add("attn_v.weight", kNanoQ8_0, {H, n::kGdpV});
        add("attn_gate.weight", kNanoQ8_0, {H, n::kGdpO});
        add("attn_output.weight", kNanoQ8_0, {n::kGdpO, H});
        add("ssm_a.weight", kNanoF32, {n::kGdpVHeads});
        add("ssm_alpha.weight", kNanoQ8_0, {H, n::kGdpVHeads});
        add("ssm_beta.weight", kNanoQ8_0, {H, n::kGdpBeta});
        add("ssm_conv1d.weight", kNanoF32, {n::kGdpConvK, n::kGdpConvCh});
        add("ssm_dt.bias", kNanoF32, {n::kGdpVHeads});
        add("ssm_norm.weight", kNanoF32, {n::kGdpO});
#else
    if (kind == LayerKind::Gdn) {
        add("attn_qkv.weight", {N, g.ssm_conv_channels});
        add("attn_gate.weight", {N, g.ssm_value_dim});
        add("ssm_out.weight", {g.ssm_value_dim, N});
        add("ssm_conv1d.weight", {g.ssm_d_conv, g.ssm_conv_channels});
        add("ssm_alpha.weight", {N, g.ssm_v_heads});
        add("ssm_beta.weight", {N, g.ssm_v_heads});
        add("ssm_a", {g.ssm_v_heads});
        add("ssm_dt.bias", {g.ssm_v_heads});
        add("ssm_norm.weight", {g.ssm_state_size});
#endif
    } else {
#if defined(STRATA_NANO)
        add("attn_q.weight", kNanoQ8_0, {H, n::kDsaQ});
        add("attn_k.weight", kNanoQ8_0, {H, n::kDsaHeadDim});
        add("attn_v.weight", kNanoQ8_0, {H, n::kDsaHeadDim});
        add("attn_output.weight", kNanoQ8_0, {n::kDsaQ, H});
        add("indexer.attn_k.weight", kNanoQ8_0, {H, n::kIdxDim});
        add("indexer.attn_q_b.weight", kNanoQ8_0, {H, n::kIdxHeads * n::kIdxDim});
        add("indexer.k_norm.weight", kNanoF32, {n::kIdxDim});
        add("indexer.k_norm.bias", kNanoF32, {n::kIdxDim});
        add("indexer.proj.weight", mtp ? kNanoF32 : kNanoQ8_0, {H, n::kIdxHeads});   // the MTP file keeps it F32
        add("indexer.q_norm.weight", kNanoF32, {H});
        add("indexer.q_norm.bias", kNanoF32, {H});
#else
        // attention (query + output gate in attn_q), also the MTP block's
        add("attn_q.weight", {N, 2 * g.n_head * g.head_dim});
        add("attn_k.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_v.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_output.weight", {g.n_head * g.head_dim, N});
        add("attn_q_norm.weight", {g.head_dim});
        add("attn_k_norm.weight", {g.head_dim});
        if (g.has_indexer() && (kind == LayerKind::Attention || kind == LayerKind::Mtp)) {
            // `q_proj` is the QUERY count, `k_proj` the KEY width (round 194: they are different numbers)
            add("indexer.q_proj.weight", {N, g.idx_q_heads * g.idx_key_dim});
            add("indexer.k_proj.weight", {N, g.idx_key_dim});
            add("indexer.q_norm.weight", {g.idx_key_dim});
            add("indexer.k_norm.weight", {g.idx_key_dim});
        }
#endif
    }
#if defined(STRATA_NANO)
    if (ffn != n::Ffn::None) {
        add("ffn_norm.weight", kNanoF32, {H});
        if (!mtp) {
            add("hc_ffn_read.weight", kNanoF32, {n::kStreams});
            add("hc_ffn_write.weight", kNanoF32, {n::kStreams});
            add("hc_ffn_mix.weight", kNanoF16, {n::kStreams, n::kStreams});
#else
    if (kind == LayerKind::Mtp) {
        // the GGUF-native MTP block: eh_proj over concat(enorm(embedding), hnorm(hidden))
        add("nextn.eh_proj.weight", {2 * N, N});
        add("nextn.enorm.weight", {N});
        if (g.has_hyper_connections()) {
            const int64_t H = g.hc_dim();
            add("nextn.hnorm.weight", {H});
            add("nextn.hc_head_norm.weight", {H});
            add("nextn.hc_head_down.weight", {H, g.hc_lr});
            add("nextn.hc_head_up.weight", {g.hc_lr, H});
        } else {
            add("nextn.hnorm.weight", {N});
            add("nextn.shared_head_norm.weight", {N});
#endif
        }
    }
#if defined(STRATA_NANO)
    if (ffn == n::Ffn::Dense) {
        add("ffn_up.weight", kNanoQ8_0, {H, n::kDenseFF});
        add("ffn_down.weight", kNanoQ8_0, {n::kDenseFF, H});
    } else if (ffn == n::Ffn::MoE) {
        if (!mtp) add("hc_moe_read.weight", kNanoF32, {n::kStreams});
        add("ffn_pre_exp_norm.weight", kNanoF32, {H});
        add("ffn_gate_inp.weight", kNanoF32, {H, n::kExperts});
        add("exp_probs_b.bias", kNanoF32, {n::kExperts});
        add("ffn_latent_down.weight", kNanoQ8_0, {H, n::kLatent});
        add("ffn_routed_norm.weight", kNanoF32, {n::kLatent});
        add("ffn_latent_up.weight", kNanoQ8_0, {n::kLatent, H});
        add("ffn_up_shexp.weight", kNanoQ8_0, {H, n::kSharedFF});
        add("ffn_down_shexp.weight", kNanoQ8_0, {n::kSharedFF, H});
        add("ffn_up_exps.weight", kNanoMxfp4, {n::kLatent, n::kExpertFF, n::kExperts});
        add("ffn_down_exps.weight", kNanoMxfp4, {n::kExpertFF, n::kLatent, n::kExperts});
    }
    if (mtp) {
        add("nextn.eh_proj.weight", kNanoQ8_0, {n::kMtpEhIn, H});
        add("nextn.enorm.weight", kNanoF32, {H});
        add("nextn.hnorm.weight", kNanoF32, {H});
        add("nextn.shared_head_norm.weight", kNanoF32, {H});
    }
#endif
    return t;
}

/// The tensors outside the blocks: the trunk's (`g.n_mtp_layers == 0`) or the MTP file's.
inline std::vector<TensorWant> global_tensors(const ModelGeometry& g) {
#if defined(STRATA_NANO)
    namespace n = strata::nano;
#endif
    std::vector<TensorWant> t;
#if defined(STRATA_NANO)
    t.push_back({"token_embd.weight", kNanoQ8_0, {n::kHidden, n::kVocab}});
    t.push_back({"output.weight", kNanoQ8_0, {n::kHidden, n::kVocab}});
    if (g.n_mtp_layers == 0) {
        t.push_back({"hc_head_read.weight", kNanoF32, {n::kStreams}});
        t.push_back({"output_norm.weight", kNanoF32, {n::kHidden}});
#else
    t.push_back({"token_embd.weight", {g.n_embd, g.n_vocab}});
    t.push_back({"output.weight", {g.n_embd, g.n_vocab}});
    if (g.has_hyper_connections()) {
        t.push_back({"output_hc_down.weight", {g.hc_dim(), g.hc_lr}});
        t.push_back({"output_hc_up.weight", {g.hc_lr, g.hc_dim()}});
        t.push_back({"output_hc_norm.weight", {g.hc_dim()}});
    } else {
        t.push_back({"output_norm.weight", {g.n_embd}});
#endif
    }
    return t;
}

#if defined(STRATA_NANO)
/// Whether the family's table names every tensor its files carry (then an unnamed one is an error): Nano's does.
inline bool layout_table_complete(const ModelGeometry&) { return true; }
#else
/// Whether the family's table names every blk.* tensor its files carry (then an unnamed one is an error).
inline bool layout_table_complete(const ModelGeometry& g) { return g.family == strata::ModelFamily::Qwen35Moe; }
#endif

/// Checks the model `m` (all shards) against the Nano layout: every table entry present in some shard with its type
/// and shape, inside its file, and no tensor the table does not name.  `g.n_mtp_layers` 0 = the trunk (blocks
/// 0..39), 1 = the MTP file (block 40 only).  `checked` counts the tensors found.
inline bool check_gguf_layout(const strata::GgufModel& m, const ModelGeometry& g, std::string& err,
                              size_t* checked = nullptr) {
    std::set<std::string> named;
    size_t n = 0;
#if defined(STRATA_NANO)
    auto dims = [](std::vector<int64_t> d) {
        while (d.size() > 1 && d.back() == 1) d.pop_back();
        return d;
    };
    auto text = [](const std::vector<int64_t>& d) {
        std::string s;
        for (int64_t x : d) s += (s.empty() ? "" : ", ") + std::to_string(x);
        return "[" + s + "]";
    };
    auto check = [&](const std::string& name, uint32_t type, const std::vector<int64_t>& shape) {
#else
    auto check = [&](const std::string& name, const std::vector<int64_t>& shape) {
#endif
        named.insert(name);
        size_t s = 0;
        const strata::TensorInfo* t = m.find(name, &s);
        if (!t) {
            err = "missing " + name;
            return false;
        }
#if defined(STRATA_NANO)
        const std::vector<int64_t> got = dims(std::vector<int64_t>(t->shape.begin(), t->shape.end()));
        if (got != dims(shape)) {
            err = name + " is " + text(got) + ", the NemoChonk-Nano layout wants " + text(dims(shape));
            return false;
        }
        // the drafter's experts may be Q2_0
        const bool q2_draft = g.n_mtp_layers > 0 && type == kNanoMxfp4 && t->type == kNanoQ2_0;
        if (t->type != type && !q2_draft) {
            err = name + " is " + t->type_name() + " (type " + std::to_string(t->type) + "), the NemoChonk-Nano layout wants type " +
                  std::to_string(type);
#else
        bool same = t->shape.size() == shape.size();
        for (size_t i = 0; same && i < shape.size(); ++i) same = t->shape[i] == (uint64_t) shape[i];
        if (!same) {
            std::string got, want;
            for (uint64_t d : t->shape) got += (got.empty() ? "" : ", ") + std::to_string(d);
            for (int64_t d : shape) want += (want.empty() ? "" : ", ") + std::to_string(d);
            err = name + " is [" + got + "], the " + strata::model_family_title(g.family) + " layout wants [" + want + "]";
#endif
            return false;
        }
        if (!m.in_bounds(*t, s)) {
            err = name + " (" + t->type_name() + ") has no known size inside " + m.shard(s).path();
            return false;
        }
        ++n;
        return true;
    };
    for (const TensorWant& w : global_tensors(g))
#if defined(STRATA_NANO)
        if (!check(w.name, w.type, w.shape)) return false;
    const int64_t first = g.n_mtp_layers > 0 ? strata::nano::kLayers : 0;
    const int64_t end = g.n_mtp_layers > 0 ? strata::nano::kLayers + 1 : strata::nano::kLayers;
    for (int64_t l = first; l < end; ++l)
#else
        if (!check(w.name, w.shape)) return false;
    for (int64_t l = 0; l < g.n_layers + g.n_mtp_layers; ++l)
#endif
        for (const TensorWant& w : layer_tensors(g, l))
#if defined(STRATA_NANO)
            if (!check("blk." + std::to_string(l) + "." + w.name, w.type, w.shape)) return false;
#else
            if (!check("blk." + std::to_string(l) + "." + w.name, w.shape)) return false;
#endif
    if (layout_table_complete(g)) {
        for (size_t s = 0; s < m.size(); ++s)
            for (const strata::TensorInfo& t : m.shard(s).tensors())
                if (!named.count(t.name)) {
#if defined(STRATA_NANO)
                    err = t.name + " is not in the NemoChonk-Nano layout";
#else
                    err = t.name + " is not in the " + std::string(strata::model_family_title(g.family)) + " layout";
#endif
                    return false;
                }
    }
    if (checked) *checked = n;
    return true;
}

}  // namespace strata::core
