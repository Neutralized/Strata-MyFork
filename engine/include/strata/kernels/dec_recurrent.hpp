// dec_recurrent.hpp - a recurrent (GatedDeltaNet) layer's convolution, recurrence, output norm and output gate in one launch over a decode
// window's rows.  Family code: any head counts with a state of 128 (kCompiledGeometry.ssm_state_size).
#pragma once

#include <cstdint>

#include "strata/kernels/verify_kernels.hpp"

namespace strata::kernels {

struct DecRecurrent {
    const float* state = nullptr;    ///< [128][h_v][128], read only: the commit advances it
    const float* history = nullptr;  ///< [channels][3], read only
    int first = 0, n = 0;            ///< the rows of this state in the buffers below
};
struct DecRecurrentArgs {
    const float* qkv = nullptr;      ///< [rows][channels], channels = 128 (2 h_k + h_v)
    const float* conv = nullptr;     ///< [channels][4]
    float* h = nullptr;              ///< [rows][channels]: k and v are written for the commit, q stays in the launch
    const float* gate = nullptr;     ///< [rows][h_v]
    const float* beta = nullptr;
    const float* z = nullptr;        ///< [rows][h_v * 128]
    const float* gamma = nullptr;    ///< [128]
    float* y = nullptr;              ///< [rows][h_v * 128]
    int h_k = 0, h_v = 0;
    float eps = 0.0f;
    int out_begin = 0;               ///< one state only: its rows before this one are replayed, h and y are written from it on
};
inline constexpr int kDecRecurrentGroups = 8;

/// false (nothing launched): not in this build, or a shape / row count it does not have; the caller then runs gdn_conv_l2_multi and
/// gdn_step_norm_multi.  Groups: up to 8 states, each at most 8 rows from out_begin on and kWindowMaxT in all.
bool dec_recurrent(const DecRecurrent* groups, int n_groups, const DecRecurrentArgs& a, void* stream);

}  // namespace strata::kernels
