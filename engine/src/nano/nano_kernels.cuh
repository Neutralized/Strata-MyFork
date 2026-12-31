// src/nano/nano_kernels.cuh - the layer kernels of NemoChonk-Nano (src/nano/nano_kernels.cu), ported from the unmodified
// upstream engine src-nemochonk-base/engine/src/nemochonk (UP) nc_kernels.cuh / nc_gguf.hpp.  Declarations and types are
// UP's (namespace strata::nano::nk instead of strata::nemochonk), trimmed to what Nano's blocks call.
#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include "strata/nano/f32_mid.hpp"
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

// ---- bf16 type names (UP include/strata/hip_compat/cuda_bf16.h; the main engine's hip_compat has no cuda_bf16.h)
#if defined(STRATA_USE_HIP)
#pragma push_macro("__shfl_xor_sync")
#pragma push_macro("__shfl_down_sync")
#pragma push_macro("__shfl_up_sync")
#pragma push_macro("__shfl_sync")
#undef __shfl_xor_sync
#undef __shfl_down_sync
#undef __shfl_up_sync
#undef __shfl_sync
#include <hip/hip_bf16.h>
#pragma pop_macro("__shfl_sync")
#pragma pop_macro("__shfl_up_sync")
#pragma pop_macro("__shfl_down_sync")
#pragma pop_macro("__shfl_xor_sync")
typedef __hip_bfloat16 __nv_bfloat16;
typedef __hip_bfloat162 __nv_bfloat162;
#ifndef CUBLAS_GEMM_DEFAULT_TENSOR_OP
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP CUBLAS_GEMM_DEFAULT   // UP hip_compat: no separate tensor-op algo on AMD
#endif
#else
#include <cuda_bf16.h>
#endif

namespace strata::nano::nk {

// ---- UP nc_gguf.hpp:26-47 (the dense types Nano's GGUF uses: Q8_0, F32 router, BF16 caches)
enum class NcQuantType : uint8_t {
    BF16 = 0,
    F32 = 2,
    Q8_0 = 4,   // 32 elems, 34 B
    F32_IN_BF16 = 5,   // NANO: F32 values that are all exact bf16, stored as bf16 (raw); the F32 kernels' arithmetic and bits
    TRUNK_FP8 = 6,     // NANO: trunk_format.hpp; nano_trunk_linear only
    UNKNOWN = 255
};
inline bool nc_qtype_is_kquant(NcQuantType qt) noexcept { return qt == NcQuantType::Q8_0; }

bool nc_device_has_bf16_tc(int dev_id);
bool nc_use_fp32_prefill(int dev_id);
int nc_device_sm_version(int dev_id);

inline void nc_check_cublas(cublasStatus_t st, const char* where) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "[nano] FATAL cuBLAS error %d in %s\n", (int) st, where);
        std::fflush(stderr);
        std::abort();
    }
}

// Decode Q8_1 activation image geometry (16-byte aligned: int8 q[K], float d[K/32], float s[K/32])
inline size_t nc_act_img_dsz(int K) noexcept { return ((((size_t) (K >> 5)) * 4u) + 15u) & ~size_t(15); }
inline size_t nc_act_img_col_bytes(int K) noexcept { return (size_t) K + 2u * nc_act_img_dsz(K); }

// ---- Wide residual (3 FP32 streams)
void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams, int T, int H, int R, cudaStream_t stream);
void nc_wide_read_rmsnorm(const float* streams, const float* d_read_param, const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                          int T, int H, int R, float eps, cudaStream_t stream, bool prebaked = false,
                          uint8_t* out_act_q8 = nullptr);
void nc_wide_write(float* streams, const __nv_bfloat16* update, const __nv_bfloat16* extra_update, const float* d_write_param,
                   const float* d_ret_param, float max_forget, int T, int H, int R, cudaStream_t stream,
                   bool prebaked = false, bool u32 = false);
// FIX D1 (STRATA_NANO_HC_FUSE): the same bits as two nc_wide_read_rmsnorm calls on the same streams (read2), or as
// nc_wide_write followed by nc_wide_read_rmsnorm of the streams it wrote (write_read), with one pass over the streams.
// Only where nc_wide_fuse_ok(H, R) (the v4 kernels' shape) and without the q8_1 image.
bool nc_wide_fuse_ok(int H, int R);
void nc_wide_read2_rmsnorm(const float* streams, const float* read_a, const __nv_bfloat16* norm_a, __nv_bfloat16* out_a,
                           const float* read_b, const __nv_bfloat16* norm_b, __nv_bfloat16* out_b,
                           int T, int H, float eps, cudaStream_t stream, bool prebaked);
void nc_wide_write_read(float* streams, const __nv_bfloat16* update, const __nv_bfloat16* extra_update, const float* d_write_param,
                        const float* d_ret_param, float max_forget, const float* d_read_param, const __nv_bfloat16* norm_w,
                        __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream, bool prebaked, bool u32 = false);

// Measurement only (STRATA_NANO_PF_STAMPS / STRATA_NANO_WIN_STAMPS): a hook that stamps the GPU clock on `st` before a step
// (tags 60.. GDP mixer, 70.. its WY steps); null: nothing happens.
using NcStampFn = void (*)(int tag, cudaStream_t st);
extern NcStampFn g_nc_stamp;                 ///< the prompt path's (checks its own per-card switch)
extern thread_local NcStampFn g_nc_stamp_tl;  ///< a decode window's recording on this thread (set around nano_record)
inline void nc_stamp(int tag, cudaStream_t st) {
    if (g_nc_stamp_tl != nullptr) g_nc_stamp_tl(tag, st);
    else if (g_nc_stamp != nullptr) g_nc_stamp(tag, st);
}

// ---- Norms, activations, elementwise, splitters
void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w, __nv_bfloat16* out, int T, int H, float eps,
                     cudaStream_t stream);
void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w, __nv_bfloat16* out, int T, int H, float eps,
                            cudaStream_t stream, uint8_t* out_act_q8 = nullptr);
void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w, const __nv_bfloat16* b, __nv_bfloat16* out, int T,
                       int H, float eps, cudaStream_t stream, uint8_t* out_act_q8 = nullptr, bool f16 = false);
void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream,
                              uint8_t* out_act_q8 = nullptr, int K_per_tok = 0);
void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n, cudaStream_t stream);
void nc_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream);
void nc_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t stream, uint8_t* out_act_q8 = nullptr,
                    int K_per_tok = 0);
void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int T, int H, cudaStream_t stream);
void nc_split_6_bf16(const __nv_bfloat16* fused, __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1, __nv_bfloat16* o2,
                     int d2, __nv_bfloat16* o3, int d3, __nv_bfloat16* o4, int d4, __nv_bfloat16* o5, int d5, int T,
                     cudaStream_t stream);
void nc_split_5_bf16(const __nv_bfloat16* fused, __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1, __nv_bfloat16* o2,
                     int d2, __nv_bfloat16* o3, int d3, __nv_bfloat16* o4, int d4, int T, cudaStream_t stream);
void nc_split_4_bf16(const __nv_bfloat16* fused, __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1, __nv_bfloat16* o2,
                     int d2, __nv_bfloat16* o3, int d3, int T, cudaStream_t stream);
void nc_split_2_bf16(const __nv_bfloat16* fused, __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1, int T,
                     cudaStream_t stream);

// ---- Dense linears (UP NcLinearWeight: Q8_0 raw rows, F32 rows, or BF16; `bf16` = an optional dequantized prompt cache)
void nc_bf16_linear(cublasHandle_t handle, const __nv_bfloat16* A, const __nv_bfloat16* W, __nv_bfloat16* C, int M, int N,
                    int K, cudaStream_t stream, __nv_bfloat16* sm75_scratch = nullptr);
void nc_bf16_linear_f32(cublasHandle_t handle, const __nv_bfloat16* A, const __nv_bfloat16* W, float* C, int M, int N, int K,
                        cudaStream_t stream, __nv_bfloat16* sm75_scratch = nullptr);

struct NcLinearWeight {
    NcQuantType qtype = NcQuantType::BF16;
    __nv_bfloat16* bf16 = nullptr;   // [N, K] BF16 when qtype == BF16, or the dequantized cache of a Q8_0 weight
    uint8_t* raw = nullptr;          // [N, row_bytes] for F32 / Q8_0
    int N = 0;
    int K = 0;
};

void nc_linear(cublasHandle_t handle, const __nv_bfloat16* A, const NcLinearWeight& W, __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream, const uint8_t* A_act_img = nullptr,
               uint8_t* act_scratch = nullptr, size_t scratch_elems = 0);
void nc_linear_f32(cublasHandle_t handle, const __nv_bfloat16* A, const NcLinearWeight& W, float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream, const uint8_t* A_act_img = nullptr,
                   uint8_t* act_scratch = nullptr, size_t scratch_elems = 0);
bool nc_can_cache_linear_bf16(const NcLinearWeight& W);
void nc_cache_linear_bf16(const NcLinearWeight& W, __nv_bfloat16* dst_bf16, cudaStream_t stream);
void nc_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img, int M, int K, cudaStream_t stream);
void nc_dequant_to_bf16(NcQuantType qt, const uint8_t* src, __nv_bfloat16* dst, int64_t total_elems, cudaStream_t stream);
void nc_dequant_to_f16(NcQuantType qt, const uint8_t* src, __half* dst, int64_t total_elems, cudaStream_t stream);
void nc_dequant_to_f32(NcQuantType qt, const uint8_t* src, float* dst, int64_t total_elems, cudaStream_t stream);
void nc_kquant_linear(cublasHandle_t handle, const __nv_bfloat16* A, const uint8_t* A_act_img, const NcLinearWeight& W,
                      __nv_bfloat16* C, int M, __nv_bfloat16* deq_scratch, uint8_t* act_scratch, cudaStream_t stream,
                      size_t scratch_elems = 0);
void nc_kquant_linear_f32(cublasHandle_t handle, const __nv_bfloat16* A, const uint8_t* A_act_img, const NcLinearWeight& W,
                          float* C, int M, __nv_bfloat16* deq_scratch, uint8_t* act_scratch, cudaStream_t stream,
                          size_t scratch_elems = 0);

// ---- NANO: dense Q8_0 linears on the Qwen4 engine's kernels (nano_kernels.cu, end): native_mmvq for T <= 8, dequant_bf16 +
// strata_wmma_gemm_bf16 (STRATA_WMMA_GEMM) above.  false = not taken (F32 weight, no WMMA, too small a scratch): run nc_linear.
inline constexpr int kNanoNarrowT = 8;            ///< strata::kernels::kVerifyNarrowT, native_mmvq's column limit
struct NanoLinBufs {
    __nv_bfloat16* deq = nullptr;   ///< bf16 weight scratch (row slices when N * K is larger)
    size_t deq_elems = 0;
    float* f32 = nullptr;           ///< FP32 product rows before the bf16 rounding (row tiles when T * N is larger)
    size_t f32_elems = 0;
    void* xq = nullptr;             ///< q8_1 blocks of up to 8 activation rows
    size_t xq_bytes = 0;
};
/// `C` (bf16 [T][N]) or, when `Cf` is given, FP32 [T][N] straight from the kernels.  `xq_ready`: b.xq already holds A's
/// q8_1 blocks (T <= 8, the same input as the previous call).
/// FIX E1 (STRATA_NANO_SPLIT_EPI): the bf16 output's columns scattered into up to 6 row-major buffers (column ranges of
/// widths d[i] in order, sum = N), the bits nc_split_6_bf16 would copy out of C.
struct NanoSplit6 { __nv_bfloat16* o[6]; int d[6]; unsigned half = 0, wide = 0; };   // half: bit i = part i is stored as fp16 (nano_kv_f16), of wide: as F32
bool nano_q8_linear(const __nv_bfloat16* A, const NcLinearWeight& W, __nv_bfloat16* C, float* Cf, int T, const NanoLinBufs& b,
                    cudaStream_t stream, bool xq_ready = false, const NanoSplit6* split = nullptr, float act_clamp = 0.0f);   // act_clamp > 0: C takes the clamped ReLU^2 of the product
void nano_quant_q8_1(const __nv_bfloat16* x, void* xq, int T, int K, cudaStream_t stream);
/// The router of a prompt chunk on matrix cores (A, W exact bf16, F32 out); false: not taken.  STRATA_NANO_ROUTER_WMMA=0: never
bool nano_router_wmma(const __nv_bfloat16* A, const __nv_bfloat16* W, float* C, int M, int N, int K, cudaStream_t stream);
/// STRATA_NANO_KV_F16: the attention's q, K, V and the indexer's keys and queries as fp16 instead of bf16: the same bytes, 11 bits of
/// mantissa instead of 8, each rounded once from the F32 product.  Every reader must know the format, so it is on only where the matrix-core
/// kernels of nano_dsa.cu read them all (per device).
bool nano_kv_f16();
/// f32_mid.hpp g_act_f16: the activation rows are fp16.  The kernels' host functions here ask it themselves.
inline bool nano_act_f16() { return strata::nano::g_act_f16; }
bool nano_blas_wanted();   ///< a product of this start may go through the BLAS library: a scratch then makes a handle, which costs device memory
bool nano_prompt_wmma();   ///< this card runs a prompt's Q8_0 products on matrix cores
/// fp16 rows times an F32 / exact bf16 matrix; out: Cf (F32), else C (bf16)
void nano_linear_h16(const __nv_bfloat16* A, const NcLinearWeight& W, __nv_bfloat16* C, float* Cf, int M, cudaStream_t stream);
/// bf16 rows to fp16 in place (a product the fallback paths left in bf16).
void nano_bf16_to_f16(__nv_bfloat16* x, int64_t n, cudaStream_t stream);
/// A decode window's attention (T <= 8, the position on the device) on matrix cores: 16 splits of the row's cells, then a merge.  false: not taken
bool nano_mqa_window(const __nv_bfloat16* q, const void* k_cache, const void* v_cache, const int32_t* sparse, int topk, __nv_bfloat16* out,
                     float* split_o, float* split_ml, const int32_t* pos_d, int T, cudaStream_t stream, const int32_t* page_table);
bool nano_mqa_window_on();
void nano_mqa_window_set(int on);   ///< tests: -1 the switch, 0 / 1
/// The four small steps before a window's selection in one launch: K/V rows into the cache (host copy, resident slot), the indexer key's
/// LayerNorm into its cache, the indexer query's LayerNorm.  T <= 8.  queries: only so many rows go on to the selection, x's first (-1: all T).
void nano_dsa_window_pre(const __nv_bfloat16* k, const __nv_bfloat16* v, void* host_k, void* host_v, void* slot_k, void* slot_v,
                         const int32_t* page_table, const __nv_bfloat16* ik, const __nv_bfloat16* ikw, const __nv_bfloat16* ikb,
                         __nv_bfloat16* idx_k_cache, const __nv_bfloat16* x, const __nv_bfloat16* xw, const __nv_bfloat16* xb,
                         __nv_bfloat16* qin, const int32_t* pos_d, int T, int H, float eps, bool f16, cudaStream_t stream, int queries = -1);
/// The same for a prompt, all T rows in one launch: the K/V rows into the host copy, the staging pool and the cache (a null pointer: none;
/// page_table null: the cache holds every cell), the indexer key's LayerNorm (128 values a row) into its cache.
void nano_dsa_prompt_pre(const __nv_bfloat16* k, const __nv_bfloat16* v, void* host_k, void* host_v, void* stage_k, void* stage_v, void* slot_k,
                         void* slot_v, const int32_t* page_table, const __nv_bfloat16* ik, const __nv_bfloat16* ikw, const __nv_bfloat16* ikb,
                         __nv_bfloat16* idx_k_cache, int pos_start, int T, float eps, bool f16, cudaStream_t stream);
void nano_dsa_v2_set(int bits);     ///< tests: STRATA_NANO_DSA_V2
void nano_conv_rows_set(int on);   ///< tests: the prompt convolution in slices of T (1) or row after row (0)
/// nano_q8x.cu: Q8_0 W [N][K] times bf16 A [T][K] in one launch (T <= 8, K a multiple of 128), activations not quantised.  The
/// output is Cf (F32) when given, else `split`'s buffers, else C (bf16).  false: not taken.
bool nano_q8x_linear(const __nv_bfloat16* A, const void* W, int K, int N, int T, __nv_bfloat16* C, float* Cf, const NanoSplit6* split,
                     cudaStream_t stream, float act_clamp = 0.0f);
/// nano_q8x_linear on F32 rows A [T][K], F32 out.  false: not taken.
bool nano_q8x_linear_from_f32(const float* A, const void* W, int K, int N, int T, float* C, cudaStream_t stream);
/// Two products of the same fp16 rows A [T][K] in one launch, T <= 6 (more rows: nc_linear_f32 has the more exact matrix cores): the bits of
/// nc_linear_f32 (WB bf16 [NB][K] -> CB F32) and of nano_q8x_linear (W Q8_0 [N][K] -> C fp16).  false: not taken.
bool nano_bf16_q8x_linear(const __nv_bfloat16* A, const void* WB, int NB, float* CB, const void* W, int N, __nv_bfloat16* C, int K, int T,
                          cudaStream_t stream);
bool nano_q8x_on();
int nano_q8x_layout(int K, int N, int M);     ///< the kernel layout for a shape (gfx12, measured by nano_q8x_bench)
void nano_q8x_force_layout(int layout);       ///< tests: -1 = by shape
/// nano_trunk.cu: products of a trunk file's matrices, FP8 (kTrunkFp8) or, for more than 8 rows, BF16, with fp16 rows A [T][K], K a multiple of 128.  The output is Cf
/// (F32) when given, else `split`'s buffers, else C (fp16).  An FP8 matrix's inputs are rounded as the model's reference does it; `in`: how, for
/// more than 8 rows (up to 8 are rounded inside the product).  act_clamp > 0: C takes the clamped ReLU^2 of the product; with more than 8 rows it
/// has these already rounded, as the down projection's inputs (TrunkIn::done).  false: not taken, and nothing else takes these matrices.
enum class TrunkIn { keep, own, done };       ///< a rounded copy in b.f32; in place (nobody reads A after this); they are FP8 values already
bool nano_trunk_linear(bool fp8, const __nv_bfloat16* A, const void* W, int K, int N, int T, __nv_bfloat16* C, float* Cf, const NanoSplit6* split,
                       const NanoLinBufs& b, cudaStream_t stream, float act_clamp = 0.0f, TrunkIn in = TrunkIn::keep);
/// An FP8 matrix, F32 rows A [T][K], T <= 8, F32 out
bool nano_trunk_linear_from_f32(const float* A, const void* W, int K, int N, int T, float* C, cudaStream_t stream);
/// One product, T <= 8, of an FP8 matrix's rows (columns 0 .. N8 - 1) and a BF16 one's (the next NB), into split buffers
bool nano_trunk_fp8_bf16(const __nv_bfloat16* A, const void* W8, int N8, const void* WB, int NB, const NanoSplit6& split, int K, int T, cudaStream_t stream);
/// rows n0 .. n0 + n - 1 of a matrix as fp16; n values of whole rows rounded as an FP8 matrix's inputs (in == out: in place)
void nano_trunk_widen(bool fp8, const void* W, int n0, int n, int K, uint16_t* out, cudaStream_t stream);
void nano_trunk_round_inputs(const uint16_t* in, uint16_t* out, int64_t n, cudaStream_t stream);
inline constexpr int kTrunkLayouts = 6;
void nano_trunk_force_layout(int layout);     ///< tests: -1 = the products' own
/// -1 (default): T <= 8 native_mmvq, larger T the WMMA GEMM when STRATA_WMMA_GEMM is on; 0: UP's path everywhere (tests);
/// 1: the Qwen4 kernels everywhere (tests).
void nano_linear_set_mode(int mode);
/// FIX E1: -1 (default) STRATA_NANO_WY_RT decides, 0 / 1 the WY steps' products on the 16x16 / the register-tiled kernel (tests)
void nano_wy_rt_set(int mode);
int nano_linear_mode();

// ---- GDP.  NANO: `ro` (StateMode::window_ro_save) reads the conv / ssm state and never writes it.
void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out, __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream, __nv_bfloat16* conv_hist = nullptr);
void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w,
                            int dq, const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st,
                            const __nv_bfloat16* k_w, int dk, const __nv_bfloat16* v_in, __nv_bfloat16* v_out,
                            __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv, int T, cudaStream_t stream,
                            __nv_bfloat16* q_hist = nullptr, __nv_bfloat16* k_hist = nullptr,
                            __nv_bfloat16* v_hist = nullptr, bool ro = false);
void nano_gdp_rows_set(int rows);   ///< tests: the recurrence's value rows a warp, 2 or 4 (0: the default)
void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw, const float* A_log,
                       const float* dt_bias, float* ssm_state, __nv_bfloat16* out, int T, int n_heads, int dk, int dv,
                       int n_hh, float decay_lower_bound, cudaStream_t stream, float* ssm_hist = nullptr,
                       bool neg_exp_a_prebaked = false, bool hh_outer = false, bool ro = false, unsigned f32 = 0);
/// A window's nc_gdp_recurrence (state not written, F32 gates and output, fp16 q / k / v, -exp(a) stored, heads x reflectors inside) and
/// nc_gdp_o_norm_gated of its output in one launch.  o [T][H][dv]: F32, written as before.  arrived [H]: the launch's own, 0 at first,
/// kept from call to call.  False: nothing launched, take the two.
bool nano_gdp_recurrence_norm(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, const float* decay, const float* beta,
                              const float* neg_exp_a, const float* dt_bias, float* ssm_state, float* o, const __nv_bfloat16* z,
                              const __nv_bfloat16* w, __nv_bfloat16* out, uint32_t* arrived, int T, int n_heads, int dk, int dv, int n_hh,
                              float decay_lower_bound, float eps, cudaStream_t stream);
size_t nc_gdp_wy_workspace_bytes(int max_sub_T, int n_heads);
bool nc_gdp_wy_prefill(cublasHandle_t cublas, void* workspace, size_t workspace_bytes, const __nv_bfloat16* q,
                       const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* decay_raw,
                       const __nv_bfloat16* beta_raw, const float* A_log, const float* dt_bias, float* ssm_state,
                       __nv_bfloat16* out, int T, int n_heads, float decay_lower_bound, cudaStream_t stream,
                       bool neg_exp_a_prebaked = false, bool hh_outer = false, unsigned f32 = 0);
void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z, const __nv_bfloat16* w, __nv_bfloat16* out, int T,
                         int n_heads, int head_v_dim, float eps, cudaStream_t stream, uint8_t* out_act_q8 = nullptr, bool x32 = false);
void nano_gdp_replay_pack(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                          const __nv_bfloat16* decay, const __nv_bfloat16* beta, void* replay, int row0, int T, int dq,
                          int dk, int dv, int dd, int db, size_t row_bytes, cudaStream_t stream, unsigned f32 = 0);
void nano_gdp_replay_unpack(const void* replay, int row0, int T, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
                            __nv_bfloat16* decay, __nv_bfloat16* beta, int dq, int dk, int dv, int dd, int db,
                            size_t row_bytes, cudaStream_t stream, unsigned f32 = 0);

// ---- DSA
enum class NcKvType : uint8_t { BF16 = 0, Q8_0 = 1, Q4_0 = 2 };
void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v, void* k_cache, void* v_cache, int pos_start, int T,
                        int head_dim, cudaStream_t stream, NcKvType kv_type = NcKvType::BF16,
                        const int32_t* pos_d = nullptr);
/// NANO KV streaming: a streamed DSA layer's append (nano_kernels.cu, k_kv_cache_append_stream): host copy (unless null),
/// staging pool (if given), and the VRAM slot of each resident cell.  bf16 rows of head_dim values.
void nano_kv_append_stream(const __nv_bfloat16* k, const __nv_bfloat16* v, void* host_k, void* host_v, void* stage_k,
                           void* stage_v, void* slot_k, void* slot_v, const int32_t* page_table, int pos_start, int T,
                           int head_dim, cudaStream_t stream, const int32_t* pos_d = nullptr);
void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, __nv_bfloat16* idx_k_cache, int pos_start, int T, int idx_dim,
                           cudaStream_t stream, const int32_t* pos_d = nullptr);
void nc_dsa_indexer_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k_cache,
                         float* score_scratch, int32_t* topk_out, int pos_start, int T, int idx_heads, int idx_dim, int topk,
                         cudaStream_t stream, uint32_t* topk_scratch = nullptr, bool use_tc = false,
                         bool scores_only = false);
/// NANO: the top-k selection over scores already in `score_scratch` ([T][pos_start + T], row t causal to pos_start + t),
/// index-ordered and deterministic (ties at the threshold: lowest positions first).
/// NANO: scores + ordered top-k with the position read from pos_d[0] (rows pos_d[0] + t); grid sizes from `capacity`
/// (score row stride = capacity).  For captured windows.
void nano_dsa_indexer_topk_dev(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k_cache,
                               float* score_scratch, int32_t* topk_out, const int32_t* pos_d, int T, int capacity, int idx_heads,
                               int idx_dim, int topk, cudaStream_t stream);
void nano_dsa_select_dev(const float* scores, int32_t* topk_out, const int32_t* pos_d, int T, int capacity, int topk, cudaStream_t stream);
void nano_dsa_topk_select(float* score_scratch, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t stream,
                          uint32_t* topk_scratch);
void nc_mqa_attention(const __nv_bfloat16* q, const void* k_cache, const void* v_cache, const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out, float* split_out_scratch, float* split_ml_scratch, int pos_start, int T,
                      int n_heads, int head_dim, cudaStream_t stream, uint8_t* out_act_q8 = nullptr,
                      NcKvType kv_type = NcKvType::BF16, bool use_tc = false,
                      const int32_t* pos_d = nullptr, const int32_t* page_table = nullptr);

// ---- The DSA mixer's prompt kernels on gfx12 matrix cores (nano_dsa.cu).  STRATA_NANO_DSA_WMMA=0: off
bool nano_dsa_wmma_on();
void nano_dsa_wmma_set(int on);   ///< tests: 0 = nano_kernels.cu's kernels, -1 = as above
/// The indexer's selection for the rows pos_start + t, t < T: out[t][topk] = the positions j <= pos_start + t with the largest scores (4 heads x
/// 128; of equal ones the lowest), ascending, then -1 where there are fewer: k_dsa_radix_topk's output.  `work`: memory the rows' lists lie in,
/// at best prompt::kPromptListRow bytes a row, at least 16 rows' (or T's); less than all rows' takes several rounds.  `aim` (tests): how many keys a list
/// is meant to get; too few or too many send rows through the exact search, with the same output.  0: between topk and what a list holds
void nano_dsa_select(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k, int32_t* out, int pos_start, int T,
                     int topk, void* work, size_t work_bytes, cudaStream_t st, int aim = 0);
/// Decode window: scores (as nano_dsa_select's, bit for bit) and ordered top-k of rows pos_d[0] + t, t < T <= 8; the launch is
/// the same for every position (captured graphs).  `parts`: 1 scores | 2 selection.  False: not taken.  STRATA_NANO_DSA_DECODE=0: off
bool nano_dsa_window(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k, float* scores, int32_t* out,
                     const int32_t* pos_d, int T, int capacity, int topk, cudaStream_t st, int parts = 3);
/// attention, 16 heads x 256, bf16 K/V, over `sparse` (the ordered top-k), or null: every key, pos_start + T <= topk
void nano_mqa_wmma(const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const int32_t* sparse, int topk,
                   __nv_bfloat16* out, int pos_start, int T, cudaStream_t st, const int32_t* page_table = nullptr);
/// test only (STRATA_NANO_DSA_CHECK): 4 floats a row, see nano_dsa.cu
void nano_dsa_topk_diff(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k, const float* scores, int stride,
                        const int32_t* a, const int32_t* b, int pos_start, int T, int topk, float* res, cudaStream_t st);

// ---- Router and the reference MXFP4 experts (split OCP layout: packed [rows][K/2] + UE8M0 scales [rows][K/32])
void nc_moe_router_topk(const float* router_logits, const float* router_biases, int32_t* topk_ids, float* topk_weights, int T,
                        int E, int K, float routed_scale, bool bias_in_score_space, cudaStream_t stream);

struct GpuExpertGroup {
    const uint8_t* w1_packed;
    const uint8_t* w1_scale;
    const uint8_t* w2_packed;
    const uint8_t* w2_scale;
    int32_t tok_offset;
    int32_t count;   // 1..8 tokens in this group
};
void nc_mxfp4_experts_gpu_batched(const __nv_bfloat16* latent_in, const uint8_t* const* d_w1_ptrs,
                                  const uint8_t* const* d_s1_ptrs, const uint8_t* const* d_w2_ptrs,
                                  const uint8_t* const* d_s2_ptrs, const int32_t* d_tok_idx, const float* d_weights,
                                  __nv_bfloat16* inter_scratch, float* latent_accum, int n_tasks, int latent_dim,
                                  int inter_dim, float clamp_scale, cudaStream_t stream);
void nc_mxfp4_w1_act_grouped(const __nv_bfloat16* latent_in, const GpuExpertGroup* d_groups, int n_groups,
                             const int32_t* d_group_tok_ids, __nv_bfloat16* inter_out, int latent_dim, int inter_dim,
                             float clamp_scale, cudaStream_t stream);
void nc_mxfp4_experts_gpu_grouped(const __nv_bfloat16* latent_in, const GpuExpertGroup* d_groups, int n_groups,
                                  const int32_t* d_group_tok_ids, const float* d_group_weights, __nv_bfloat16* inter_scratch,
                                  float* latent_accum, int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream,
                                  bool use_tc = false);

}  // namespace strata::nano::nk
