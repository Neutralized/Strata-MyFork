// include/strata/core/geometries/nano.hpp - NemoChonk-Nano-95B-A7B (GGUF architecture `nemochonk`), the only shape of
// the Nano build (-DSTRATA_ARCH_NANO=ON selects it; branch nano-on-qwen4 runs this model and no other).
//
// Only the fields the shared machinery sizes things by are Nano's: the hidden width, the layer count, the experts
// (count, top-k, routed / shared FFN width) and the vocabulary.  The Nano-specific dimensions (GDP, DSA, the latent
// MoE, the 3 wide-residual streams) live in strata/nano/shape.hpp, which Nano code reads instead of this struct.
// The Qwen-only fields (gated residual hc / hc_lr, GDN, QSA, rope, pooled indexer) keep the Flash-Next values so the
// Qwen kernels that are still in the build compile; nothing on the Nano path reads them.
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "nano";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g;
    g.family = ModelFamily::Nano;
    g.n_embd = 3072;          // nemochonk.embedding_length
    g.n_layers = 40;          // nemochonk.block_count (no in-file MTP block; the MTP head is its own GGUF)
    g.n_vocab = 262144;       // nemochonk.vocab_size (Tekken)
    g.rms_eps = 1e-5;         // nemochonk.attention.layer_norm_rms_epsilon
    g.n_expert = 512;         // nemochonk.expert_count
    g.n_expert_used = 10;     // nemochonk.expert_used_count
    g.n_ff = 4096;            // nemochonk.expert_feed_forward_length (routed experts work in the 768-wide latent)
    g.n_ff_shexp = 4096;      // the shared expert (ffn_up_shexp [3072, 4096])
    g.n_mtp_layers = 0;
    return g;
}();

}  // namespace strata::core
