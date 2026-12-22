// include/strata/nano/embed_head.hpp - the trunk's ends around `nano::block` (WP1, src/nano/nano_block.cu):
// token embeddings into the 3 wide streams, and the head read (hc_head_read + output_norm) that gives the final normed
// h the LM head and the MTP block read.  UP src-nemochonk-base nc_engine.cu:4545 and 4658-4661.
#pragma once

#include "strata/nano/layer_api.hpp"
#include "strata/nano/scratch.hpp"
#include "strata/nano/weights.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::nano {

/// streams[t][r][:] = emb[t][:] for every stream r (F32).  emb: bf16 [T][3072] (Q8_0 token_embd rows dequantized).
void embed_to_streams(void* stream, const uint16_t* emb, float* streams, int T);

/// out_h = rmsnorm(wide_read(streams, hc_head_read), output_norm), bf16 [T][3072].  `out_act_q8` (optional, T <= 6):
/// also the Q8_1 activation image of out_h for a Q8_0 LM head (UP head_q8).
void head_read(void* stream, const HeadWeights& hw, const float* streams, int T, uint16_t* out_h,
               uint8_t* out_act_q8 = nullptr);

/// mtp_block with the position on the device (pos_d[0] = position of row 0, rows consecutive; pos0 ignored), for a
/// captured draft step.  T <= 8, ctx.dsa.capacity <= the scratch's max_ctx.  (MtpCtx has no pos_d field; layer_api.hpp
/// is WP0's.)
bool mtp_block(MtpCtx& ctx, int T, int64_t pos0, const int32_t* pos_d, std::string& err);

/// logits[t][:] = output.weight (Q8_0 [262144][3072]) . h[t], F32 [T][262144].  UP's head arithmetic (nc_engine.cu:4713 /
/// 4870 nc_linear_f32 on output_w): the Q8_1 x Q8_0 DP4A GEMV, in chunks of <= 6 rows (UP never dequantizes the head;
/// every row gives the bits it gives alone).  `h_act_q8` (optional): the Q8_1 image of h ([T][col_bytes(3072)], e.g.
/// head_read's out_act_q8 for T <= 6); else h is quantized into s.act_q8.  Enqueue-only, no allocation, graph-capturable.
bool head_logits(void* stream, Scratch& s, const HeadWeights& hw, const uint16_t* h, const uint8_t* h_act_q8, int T,
                 float* logits, std::string& err);

/// The head in two halves (src/nano/nano_planes.cu): the same bytes in another order, so the drafts read the upper 4 bits of the
/// trunk's rows and need no copy.  head_logits reads both halves: the Q8_0 head's own bits.
bool head_planes_wanted();                      ///< the decode's Q8_0 linears are nano_q8x's (whose arithmetic the halves repeat)
/// Rearranges hw.output (through host memory); hw.output.type becomes kHeadPlanes.  Once, at load.  Without room for that
/// the rows stay Q8_0 and the drafter makes its own copy.  false: the rows are damaged.
bool head_planes_make(void* stream, HeadWeights& hw, std::string& err);

/// HQ (STRATA_NANO_DRAFT_HEAD): the drafter's own lower-bit copy of output.weight, made on the device from the Q8_0
/// rows (ggml's Q4_0 / Q5_0 reference rounding of the dequantized values).  type: GGML 2 (Q4_0) or 6 (Q5_0).
/// draft_head_bytes: 0 when the type is not supported.  Only the drafts read the copy; the trunk's head is unchanged.
size_t draft_head_bytes(const HeadWeights& hw, int type);
bool draft_head_make(void* stream, const HeadWeights& hw, int type, void* dst, std::string& err);
/// head_logits on the copy: h's q8_1 blocks into s.lin_xq, native_mmvq(type).  Enqueue-only, graph-capturable.  A head in two
/// halves needs no copy: `w` is not read, the activations go to s.lin_xq.
bool draft_head_logits(void* stream, Scratch& s, const HeadWeights& hw, const void* w, int type, const uint16_t* h, int T,
                       float* logits, std::string& err);

}  // namespace strata::nano
