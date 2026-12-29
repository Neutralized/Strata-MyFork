// include/strata/nano/expert_runner_gpu.hpp - WP3a: the GPU-resident ExpertRunner for `nano::block` / `mtp_block`.
//
// Every routed expert of a row lives in VRAM as the GGUF tensors ffn_up_exps (MXFP4 [512][4096][768]) and
// ffn_down_exps (MXFP4 [512][768][4096]).  `begin` enqueues, on call.stream: the grouping of the T x 10 picks by expert
// (strata/kernels/nano_experts.hpp nano_expert_plan), the grouped up -> ClampedReLU2 -> down kernels (UP's grouped
// arithmetic, bf16 latent_in) and the weighted rank-order combine into call.latent_out, or its norm where the call offers it; `finish` has
// nothing left to do.
// No host sync, no allocation per call: graph-capturable.  One runner per device and stream chain (its scratch is reused
// call after call in stream order).  The cache / split-pin / CPU tiers (WP3b/WP3c) wrap or replace this runner.
#pragma once

#include "strata/nano/layer_api.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::nano {

/// Rows of the expert table: the 28 trunk MoE layers (moe_ord) and the MTP block (moe_ord = kMoeLayers).
inline constexpr int kExpertTableRows = kMoeLayers + 1;

/// Device bases of each row's ffn_up_exps / ffn_down_exps (raw GGUF MXFP4 blocks, expert-major); nullptr = not resident.
struct GpuExpertTable {
    const uint8_t* up[kExpertTableRows] = {};
    const uint8_t* down[kExpertTableRows] = {};
    bool q2[kExpertTableRows] = {};   ///< the row's tensors are Q2_0 (GGUF type 42) instead
};

struct GpuExpertRunner;
/// Allocates the scratch for calls of up to `max_T` tokens on the current device (gpu_expert_runner_scratch_bytes).
GpuExpertRunner* gpu_expert_runner_create(const GpuExpertTable& table, int max_T, std::string& err);
void gpu_expert_runner_destroy(GpuExpertRunner* r);
size_t gpu_expert_runner_scratch_bytes(int max_T);
/// The ExpertRunner to put in BlockCtx::experts / MtpCtx::experts.
ExpertRunner gpu_expert_runner(GpuExpertRunner* r);

}  // namespace strata::nano
