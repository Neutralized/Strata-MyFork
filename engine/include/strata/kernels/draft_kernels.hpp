// draft_kernels.hpp - the MTP drafter's own steps in joined launches: its two inputs, the end of its experts and the choice of its token.
// Its products are F32 rows times Q8_0 matrices (q8_products.hpp, q8_experts.hpp).
//
// For the drafter layers of the Qwen shapes: 4 residual streams of the compiled width.  Not in the Nano shape (nano_joined.hpp).
#pragma once

#include <cstdint>

#include "strata/kernels/elementwise.hpp"   // MappedCopy

namespace strata::kernels {

bool draft_kernels_ok(int64_t n_embd, int64_t hc, int64_t k) noexcept;

/// x * gamma / rms(x) for the T token embeddings and the T hidden rows of 4 streams (one rms for the four, or `per_stream`).
struct DraftInputs {
    const uint16_t* table = nullptr;   ///< the BF16 token table (the card's or mapped host memory); null: `emb` has the rows
    const int32_t* tok = nullptr;
    const float* emb = nullptr;        ///< [T][n_embd]
    const float* emb_gamma = nullptr;
    float* emb_out = nullptr;          ///< [T][n_embd]
    const float* hidden = nullptr;     ///< [T][4][n_embd]
    const float* hidden_gamma = nullptr;
    float* hidden_out = nullptr;
    bool per_stream = false;
    MappedCopy copies[2];              ///< small copies out of mapped memory the later launches need
    int n_copies = 0;
};
void draft_inputs(const DraftInputs& a, int T, float eps, void* stream);

/// R[t][s] = w_hidden hidden[t][s] + w_emb emb[t], both matrices [n_embd][n_embd] Q8_0.
void draft_input_products(const void* w_hidden, const void* w_emb, const float* hidden, const float* emb, float* R, int T, void* stream);

/// One token: out = sum of weights[i] * parts[i] over the k routed experts, + sigmoid(*gate) * parts[k] (the shared expert's row).
void draft_combine(const float* parts, const float* weights, const float* gate, float* out, void* stream);

/// The most probable token of one row of logits (the lower index of equals), its softmax probability, and what the next step starts from.
/// The probability is 0 where a logit is NaN or +inf or none is above -inf.
struct DraftPick {
    const float* logits = nullptr;
    int n = 0;
    const int32_t* table = nullptr;    ///< logit index -> token, or null
    const float* R = nullptr;          ///< R_words floats, copied to R_next
    float* R_next = nullptr;
    int64_t R_words = 0;
    int32_t* tok = nullptr;            ///< the next step's token (force[j] in its place when that is not negative)
    const int32_t* force = nullptr;    ///< mapped, or null
    int32_t* out = nullptr;            ///< mapped: out[j] the token, written after prob[j]
    float* prob = nullptr;             ///< mapped
    int j = 0;
    void* scratch = nullptr;           ///< draft_pick_scratch_bytes(), zeroed once
};
uint64_t draft_pick_scratch_bytes();
void draft_pick(const DraftPick& a, void* stream);

}  // namespace strata::kernels
