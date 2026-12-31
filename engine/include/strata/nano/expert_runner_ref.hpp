// include/strata/nano/expert_runner_ref.hpp - WP1's reference ExpertRunner: UP's grouped MXFP4 expert kernels
// (src-nemochonk-base nc_kernels.cu k_mxfp4_w1_act_grouped / k_mxfp4_w2_accum_grouped) on UP's split expert layout.
// For parity tests and bring-up only: `finish` syncs the stream (not graph-capturable).  The GPU tiers of WP3a
// (expert_runner_gpu.hpp) replace it in the engine.
//
// Split layout (UP ExpertFmt::MXFP4 slabs), expert-major, per table row:
//   w1_packed [512][4096][384]  E2M1 nibbles of ffn_up_exps, row = hidden unit, 2 values per byte (lo, hi interleaved)
//   w1_scale  [512][4096][24]   UE8M0 scale per 32 inputs
//   w2_packed [512][768][2048]  ffn_down_exps
//   w2_scale  [512][768][128]
#pragma once

#include "strata/nano/layer_api.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::nano {

inline constexpr size_t kRefW1Packed = (size_t) kExpertFF * (kLatent / 2);
inline constexpr size_t kRefW1Scale = (size_t) kExpertFF * (kLatent / 32);
inline constexpr size_t kRefW2Packed = (size_t) kLatent * (kExpertFF / 2);
inline constexpr size_t kRefW2Scale = (size_t) kLatent * (kExpertFF / 32);

struct RefExpertSlab {
    const uint8_t* w1_packed = nullptr;
    const uint8_t* w1_scale = nullptr;
    const uint8_t* w2_packed = nullptr;
    const uint8_t* w2_scale = nullptr;
};
/// Rows: the 28 trunk MoE layers (moe_ord) and the MTP block (kMoeLayers).
struct RefExpertTable {
    RefExpertSlab rows[kMoeLayers + 1];
};

struct RefExpertRunner;
RefExpertRunner* ref_expert_runner_create(const RefExpertTable& table, int max_T, std::string& err);
void ref_expert_runner_destroy(RefExpertRunner* r);
ExpertRunner ref_expert_runner(RefExpertRunner* r);

}  // namespace strata::nano
