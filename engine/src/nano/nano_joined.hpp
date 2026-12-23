// nano_joined.hpp - steps of a window, a commit or a draft that run back to back, in one launch each (nano_joined.cu).  Every output has
// the bits of the launches it stands for.  GPU-free: device pointers raw (16-bit rows: fp16 under nano_act_f16, else bf16), `stream` a
// cudaStream_t.
#pragma once

#include <cstddef>
#include <cstdint>

#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/sampler.hpp"

namespace strata::nano::nk {

/// nc_wide_write (u + extra; null: u alone; F32 when u32, else bf16), then nc_wide_read2_rmsnorm of the streams it wrote.  Prebaked
/// vectors, three streams, H as nc_wide_fuse_ok.
void nano_wide_write_read2(float* streams, const void* u, const void* extra, bool u32, const float* write, const float* mix,
                           const float* read_a, const uint16_t* norm_a, uint16_t* out_a, const float* read_b, const uint16_t* norm_b,
                           uint16_t* out_b, int T, int H, float eps, void* stream);
/// copy_from_mapped of the hand-off's rows into the streams, then nc_wide_read2_rmsnorm of them; rows_in: mapped (16-byte aligned), uncached
void nano_hand_read2(const float* rows_in, float* streams, const float* read_a, const uint16_t* norm_a, uint16_t* out_a, const float* read_b,
                     const uint16_t* norm_b, uint16_t* out_b, int T, int H, float eps, void* stream);
/// nc_wide_write, then the copy of the streams to the mapped rows_out (16-byte aligned); the streams on the card keep their old values
void nano_wide_write_out(const float* streams, const void* u, const void* extra, bool u32, const float* write, const float* mix, float* rows_out,
                         int T, int H, void* stream);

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
/// nano_rmsnorm_concat with a = the tokens' own rows, exact (as nano_token_streams): row t is row tokens[t] of the Q8_0 `table`, whose rows lie
/// one after the other (16-byte aligned, on the card or mapped); where tokens[t] is below 0, row t of `a` (null: no such token)
void nano_token_rmsnorm_concat(const void* table, const int32_t* tokens, const uint16_t* a, const uint16_t* wa, const uint16_t* b, const uint16_t* wb,
                               uint16_t* out, int T, int H, float eps, void* stream);
/// Two nc_rmsnorm_bf16 of the same rows with different weights
void nano_rmsnorm_two(const uint16_t* in, const uint16_t* wa, uint16_t* out_a, const uint16_t* wb, uint16_t* out_b, int T, int H, float eps,
                      void* stream);
/// nc_rmsnorm_bf16 of the one row *row (read when the kernel runs), into out [H]
void nano_rmsnorm_row(const uint16_t* in, const int32_t* row, const uint16_t* w, uint16_t* out, int H, float eps, void* stream);
/// x = x + y (nc_add_bf16), then nc_rmsnorm_bf16 of x into out.  Rows [T][H]
void nano_add_rmsnorm(uint16_t* x, const uint16_t* y, const uint16_t* w, uint16_t* out, int T, int H, float eps, void* stream);
/// nc_rmsnorm_bf16 of x + (y + z), each sum rounded as nc_add_bf16 stores it (none is stored).  row null: T rows; else the one row *row, read
/// when the kernel runs, as row 0 of out.  act (one row out, nano_planes_shape's K): also that row's int8 activations for nano_planes_upper
void nano_add2_rmsnorm(const uint16_t* x, const uint16_t* y, const uint16_t* z, const int32_t* row, const uint16_t* w, uint16_t* out, int T, int H,
                       float eps, void* stream, void* act = nullptr);

/// A draft step's end, one thread: verify_kernels' mtp_select with no h row to copy (tok = id, out_p[j] = prob, then out[j] = id behind a
/// fence), then its force_token (tok = force[j] when that is >= 0).  out_p, out, force: mapped host memory; force[j] is read first, so
/// after out[j] nothing of the step touches host memory.
void nano_select_force(const int32_t* id, const float* prob, int32_t* tok, float* out_p, int32_t* out, const int32_t* force, int j, void* stream);

/// copy_from_mapped_multi of n <= 3 copies, and a round's new ids for the short head: message (mapped, `words` long) = {start, n, 0, 0, ids}
/// (core/draft_ids.hpp) -> list[start + i] = id i, *count = start + n, nothing past `room`.  All in all at most 128 words
void nano_round_inputs(const strata::kernels::MappedCopy* copies, int n, const int32_t* message, int words, int32_t* list, int32_t* count, int room,
                       void* stream);

/// Q8_0 rows (the tokens' own, H / 32 blocks of an fp16 scale and 32 int8, one after the other; 16-byte aligned) into the three streams:
/// streams [T][3][H] = scale * value, which F32 holds exactly.  The rows may lie in mapped memory.  `pos_d` (or null) gets the T words of
/// `pos` in the same launch.  H a multiple of 256, at most 3840.
void nano_token_streams(const void* rows, float* streams, int T, int H, const int32_t* pos, int32_t* pos_d, void* stream);

/// logits_nonfinite_rows and argmax_rows in one read of the logits.  scratch: argmax_rows' own (zero at first)
void nano_argmax_finite_rows(const float* logits, int T, int n, uint32_t* flags, void* scratch, int32_t* out, void* stream);
/// where that launch leaves the maxima of its blocks in `scratch` (until the next one on it); no keys where it takes the two launches
strata::kernels::RowBlockMaxima nano_argmax_finite_maxima(const void* scratch, int n);
/// The same flags for a window without logits, from the rows its head would read: h [T][H] in the activations' format; a row's first
/// flag says that it holds a NaN or an infinity, its others are cleared
void nano_finite_rows16(const uint16_t* h, int T, int H, uint32_t* flags, void* stream);

}  // namespace strata::nano::nk
