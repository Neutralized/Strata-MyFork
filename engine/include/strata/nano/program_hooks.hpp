// include/strata/nano/program_hooks.hpp - what the program (src/program/generate.cpp, WP7) publishes to the Nano
// sites that WP4 (verify.cpp / session.cpp / conversation_state.cpp), WP5 (prefill.cpp) and WP6 (mtp.cpp) own.
//
// generate.cpp loads NemoChonk-Nano once at the engine start - the shape, the layer table, the expert table
// (expert_layout_load_nano) and every dense weight (nano::load_weights, blocks [0, split) on device slot 0, the rest +
// head + MTP on slot 1) - and publishes them here before it builds the session, the verifier, the prompt path and the
// MTP drafter.  Those sites read them through these accessors instead of the Qwen WeightTable / NativeDense /
// NativeEmbed / NativeHead, which the Nano start does not load.
//
// Implemented in generate.cpp.  GPU-free header.
#pragma once

#include "strata/nano/layer_table.hpp"
#include "strata/nano/shape.hpp"

#include <cstdint>

namespace strata::nano {

struct ModelWeights;   // strata/nano/weights.hpp

/// The model's weights, loaded by the engine start; nullptr before that (and in a --meta-only start).
const ModelWeights* program_weights();
/// The model's shape and layer table, read from the metadata shard at the engine start (valid once program_weights is).
const NanoShape& program_shape();
const NanoLayerTable& program_layer_table();
/// The layer split: blocks [0, program_split_layer()) run on device slot 0, the rest (and the head and the MTP block) on
/// slot 1.  kLayers when the whole trunk is on one card.
int program_split_layer();

}  // namespace strata::nano
