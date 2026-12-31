// include/strata/program/draft_kv_plan.hpp - which code computes the draft layer's prompt K/V for a chunk.
//
// The prompt path's batched pass (E-9, `Prefill::draft_kv`) tries first and the drafter's own pass in groups of a few
// rows (`MtpDrafter::prefill`) takes what it declines.  On a layer split the batched pass runs on the last stage, so
// the drafter has to be there.  The batched K/V come from FP16 activations instead of Q8_1 ones: closer to the exact
// layer, so drafts can differ a little; the target's tokens are decided by the verify window and do not.
//
// Pure (no GPU, no environment read): generate.cpp passes in what it knows.
#pragma once

namespace strata::program::draft_kv {

struct Plan {
    bool try_batched = false;      ///< call Prefill::draft_kv for this chunk
    const char* why = nullptr;     ///< when `try_batched` is false only because of a missing prerequisite: what is missing
};

/// `use_mtp`: the engine runs a draft layer. `multi_gpu`: a layer split. `split_batches`: the split's last stage holds
/// the drafter and may run the pass. `has_native_embed`: the GGUF-form token embedding table exists (a --native pack):
/// the split's last stage reads it, a single GPU's path can also gather from its own weights.
inline Plan plan(bool use_mtp, bool multi_gpu, bool split_batches, bool has_native_embed) {
    Plan p;
    if (!use_mtp) return p;
    if (!multi_gpu) {
        p.try_batched = true;
        return p;
    }
    if (!split_batches) return p;   // the drafter's own pass, nothing to say
    if (!has_native_embed) {
        p.why = "the split's last stage has no GGUF-form token embedding table (not --native)";
        return p;
    }
    p.try_batched = true;
    return p;
}

}  // namespace strata::program::draft_kv
