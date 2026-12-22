// nano_joined.hpp - steps of a window, a commit or a draft that run back to back, in one launch each (nano_joined.cu).  Every output has
// the bits of the launches it stands for.  GPU-free: device pointers raw (16-bit rows: fp16 under nano_act_f16, else bf16), `stream` a
// cudaStream_t.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::nano::nk {

/// nc_wide_write (u + extra; null: u alone; F32 when u32, else bf16), then nc_wide_read2_rmsnorm of the streams it wrote.  Prebaked
/// vectors, three streams, H as nc_wide_fuse_ok.
void nano_wide_write_read2(float* streams, const void* u, const void* extra, bool u32, const float* write, const float* mix,
                           const float* read_a, const uint16_t* norm_a, uint16_t* out_a, const float* read_b, const uint16_t* norm_b,
                           uint16_t* out_b, int T, int H, float eps, void* stream);

/// The GDP convolution's parts q, k, v: input rows, output rows, state [d][3], weights [d][4], channels
struct NanoConvPart { const uint16_t* in; uint16_t* out; uint16_t* state; const uint16_t* w; int d; };
/// A window: nano_gdp_replay_pack, then nc_gdp_conv1d_silu_qkv that leaves the state alone.  gates32: decay / beta are F32
void nano_gdp_conv_pack(const NanoConvPart (&p)[3], const void* decay, const void* beta, int dd, int db, bool gates32, void* replay,
                        int row0, size_t row_bytes, int T, void* stream);
/// Its commit: nano_gdp_replay_unpack, then nc_gdp_conv1d_silu_qkv without a filtered q, its inputs read from the replay rows (p[].in
/// and p[0].out are not used)
void nano_gdp_conv_unpack(const NanoConvPart (&p)[3], void* decay, void* beta, int dd, int db, bool gates32, const void* replay, int row0,
                          size_t row_bytes, int T, void* stream);

/// Two nc_rmsnorm_bf16 of different rows, side by side: out [T][2 H] = normed a, normed b (nc_concat_bf16's order)
void nano_rmsnorm_concat(const uint16_t* a, const uint16_t* wa, const uint16_t* b, const uint16_t* wb, uint16_t* out, int T, int H, float eps,
                         void* stream);
/// Two nc_rmsnorm_bf16 of the same rows with different weights
void nano_rmsnorm_two(const uint16_t* in, const uint16_t* wa, uint16_t* out_a, const uint16_t* wb, uint16_t* out_b, int T, int H, float eps,
                      void* stream);
/// nc_rmsnorm_bf16 of the one row *row (read when the kernel runs), into out [H]
void nano_rmsnorm_row(const uint16_t* in, const int32_t* row, const uint16_t* w, uint16_t* out, int H, float eps, void* stream);

/// iq_embed_rows of a Q8_0 table, then act16_rows / f32_to_bf16_bulk: out [T][H]
void nano_embed_rows16(const void* table, size_t row_bytes, const int32_t* tokens, int T, int H, uint16_t* out, void* stream);

/// logits_nonfinite_rows and argmax_rows in one read of the logits.  scratch: argmax_rows' own (zero at first)
void nano_argmax_finite_rows(const float* logits, int T, int n, uint32_t* flags, void* scratch, int32_t* out, void* stream);

}  // namespace strata::nano::nk
