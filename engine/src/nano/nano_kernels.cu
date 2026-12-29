// src/nano/nano_kernels.cu - NemoChonk-Nano's layer kernels, ported (copied) from the UNMODIFIED upstream engine
// src-nemochonk-base/engine/src/nemochonk (UP).  Each section below is marked with its UP file and line range; the code is
// UP's, unchanged except: namespace strata::nano::nk, FP8 / K-quant types other than Q8_0 dropped from the linear
// dispatch, and three additions marked "NANO:" (read-only GDP conv / recurrence for StateMode::window_ro_save, and the
// replay-row pack / unpack for commit_replay).
//
// Numerics: UP's HIP build compiles with -freciprocal-math -ffp-contract=fast -fno-math-errno
// -fgpu-flush-denormals-to-zero (hip/CMakeLists.txt).  The pragma below reproduces the first two for this file; the engine
// should compile src/nano/*.cu with -fgpu-flush-denormals-to-zero too (only denormal inputs differ without it).
#include "nano_kernels.cuh"
#include "strata/nano/f32_mid.hpp"
#include "strata/nano/weight_slice.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "../prefill/wmma_gemm.h"
#include "../kernels/cuda/lane_ops.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <type_traits>
#include <vector>
#include <float.h>

#pragma clang fp contract(fast) reciprocal(on)

namespace ncpdl {   // UP nc_pdl.cuh, HIP branch: plain launches
__device__ __forceinline__ void wait() {}
__device__ __forceinline__ void trigger() {}
template <typename... KArgs, typename... Args>
inline void launch(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
    kern<<<grid, block, smem, st>>>(static_cast<KArgs>(args)...);
}
}  // namespace ncpdl

namespace strata::nano::nk {
namespace lanes = strata::kernels::lanes;

// ---- UP nc_kernels.cu:19-48
// ---- Runtime per-device SM capability cache ----
static int g_dev_sm_cache[32] = {};
NcStampFn g_nc_stamp = nullptr;
thread_local NcStampFn g_nc_stamp_tl = nullptr;

int nc_device_sm_version(int dev_id) {
    if (dev_id >= 0 && dev_id < 32 && g_dev_sm_cache[dev_id] != 0) {
        return g_dev_sm_cache[dev_id];
    }
    int major = 8, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_id) != cudaSuccess) {
        return 80;
    }
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev_id);
    int sm = major * 10 + minor;
    if (dev_id >= 0 && dev_id < 32) g_dev_sm_cache[dev_id] = sm;
    return sm;
}

bool nc_device_has_bf16_tc(int dev_id) {
    return nc_device_sm_version(dev_id) >= 80;
}

bool nc_use_fp32_prefill(int dev_id) {
    return nc_device_sm_version(dev_id) < 70;
}

static int current_device_sm() {
    int dev = 0;
    cudaGetDevice(&dev);
    return nc_device_sm_version(dev);
}

// ---- UP nc_kernels.cu:50-206
// ---- Cross-SM (sm_75..sm_120) bit-exact BF16 device helpers ----
__device__ __forceinline__ float nc_bf16_to_f32_dev(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    uint16_t raw;
    memcpy(&raw, &x, 2);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
#endif
}

__device__ __forceinline__ __nv_bfloat16 nc_f32_to_bf16_dev(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16(x);
#else
    uint32_t i = __float_as_uint(x);
    uint16_t raw = ((i & 0x7FFFFFFFu) > 0x7F800000u)
        ? static_cast<uint16_t>((i >> 16) | 64u)
        : static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, 2);
    return out;
#endif
}

__device__ __forceinline__ float2 nc_bf162_to_f32x2_dev(uint32_t pair_bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 b2;
    memcpy(&b2, &pair_bits, 4);
    return __bfloat1622float2(b2);
#else
    float2 r;
    r.x = __uint_as_float((pair_bits & 0xFFFFu) << 16);
    r.y = __uint_as_float(pair_bits & 0xFFFF0000u);
    return r;
#endif
}

__device__ __forceinline__ uint32_t nc_f32x2_to_bf162_bits(float a, float b) {
    __nv_bfloat16 ba = nc_f32_to_bf16_dev(a);
    __nv_bfloat16 bb = nc_f32_to_bf16_dev(b);
    uint16_t ra, rb;
    memcpy(&ra, &ba, 2);
    memcpy(&rb, &bb, 2);
    return static_cast<uint32_t>(ra) | (static_cast<uint32_t>(rb) << 16);
}

// NANO: the 16-bit formats of the rows between the kernels: bf16, or fp16 (nano_kv_f16 for the attention's K/V side, nano_act_f16 for the
// activations): nearest even, the largest finite value instead of an infinity, a NaN stays one
__device__ __forceinline__ __half nano_f32_to_half(float x) { return __float2half(lanes::clamp_half(x)); }
__device__ __forceinline__ float nano_ld16(const __nv_bfloat16* p, bool f16) {
    return f16 ? __half2float(*reinterpret_cast<const __half*>(p)) : nc_bf16_to_f32_dev(*p);
}
__device__ __forceinline__ void nano_st16(__nv_bfloat16* p, float v, bool f16) {
    if (f16) *reinterpret_cast<__half*>(p) = nano_f32_to_half(v);
    else *p = nc_f32_to_bf16_dev(v);
}
__device__ __forceinline__ float nano_bits_half(uint32_t b) {
    const uint16_t r = (uint16_t) b;
    __half h;
    memcpy(&h, &r, 2);
    return __half2float(h);
}
__device__ __forceinline__ float2 nano_ld162(uint32_t pair, bool f16) {
    return f16 ? make_float2(nano_bits_half(pair & 0xFFFFu), nano_bits_half(pair >> 16)) : nc_bf162_to_f32x2_dev(pair);
}
__device__ __forceinline__ uint32_t nano_st162(float a, float b, bool f16) {
    if (!f16) return nc_f32x2_to_bf162_bits(a, b);
    const __half ha = nano_f32_to_half(a), hb = nano_f32_to_half(b);
    uint16_t ra, rb;
    memcpy(&ra, &ha, 2);
    memcpy(&rb, &hb, 2);
    return (uint32_t) ra | ((uint32_t) rb << 16);
}

// ---- The live shapes: a kernel's LIVE instance has the model's sizes and the running configuration's switches as constants
constexpr int kLiveH = 3072, kLiveLatent = 768;
/// total / H (HC: H as a constant, 0: any); a NaN, an infinity and what `+ eps` leaves of a tiny total come out as from the division
template <int HC>
__device__ __forceinline__ float d_mean_sq_of(float total, int H) {
#pragma clang fp reciprocal(off)
    if constexpr (HC != 0) return lanes::div_const<HC>(total);
    else return total / (float)H;
}
template <bool LIVE>
__device__ __forceinline__ float d_mean_sq(float total, int H) { return d_mean_sq_of<LIVE ? kLiveH : 0>(total, H); }
template <typename... P>
bool nano_al16(const P*... p) { return ((reinterpret_cast<uintptr_t>(p) | ...) & 15u) == 0; }   // 16-byte loads and stores of the rows
__device__ __forceinline__ uint4 nano_st168(const float (&v)[8], bool f16) {
    return make_uint4(nano_st162(v[0], v[1], f16), nano_st162(v[2], v[3], f16), nano_st162(v[4], v[5], f16), nano_st162(v[6], v[7], f16));
}
__device__ __forceinline__ void nano_ld168(uint4 u, bool f16, float (&v)[8]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    #pragma unroll
    for (int k = 0; k < 4; ++k) { const float2 p = nano_ld162(w[k], f16); v[2 * k] = p.x; v[2 * k + 1] = p.y; }
}

// ---- Device math helpers ----
__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

__device__ __forceinline__ float d_bf16_round(float x) {
    return nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(x));
}

__device__ __forceinline__ float d_clamped_relu2(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    c = d_bf16_round(c);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float d_clamped_relu2_fp32(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float d_e8m0_to_f32(uint8_t e) {
    if (e == 0) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Zero-memory, branchless, 3-instruction register-only 2x OCP MXFP4 E2M1 decode (0 constant-memory serialization!).
// Packing 2*|E2M1(0..7)| = {0,1,2,3,4,6,8,12} into one 32-bit literal 0xC8643210u (scale by 0.5f once per 32-weight block!).
__device__ __forceinline__ float d_e2m1_2x_reg(uint32_t nib) {
    uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    float v = __uint2float_rn(mag);
    uint32_t bits = __float_as_uint(v) | ((nib & 8u) << 28);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_sum(float v) { return lanes::lane_sum(v); }

__device__ __forceinline__ float warp_reduce_max(float v) { return lanes::lane_fmax(v); }

// ============================================================================
// 1. Wide Residual (3 FP32 streams) - Single-Pass float4 Vectorized Roofline
// ============================================================================

// Fused Q8_1 block epilogue helpers (100% bit-exact match with k_quant_bf16_to_act_img!)
// Group of 8 contiguous threads (sub8 = 0..7), each holding 4 consecutive BF16-rounded floats -> 1 Q8_1 block (32 elems)
__device__ __forceinline__ void d_store_q8_block_8x4(
    float y0, float y1, float y2, float y3,
    int blk, int sub8, uint8_t* __restrict__ act_q8, int K, size_t dsz) {
    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    amax = lanes::lane_fmax<4>(amax);
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(y0 * id)));
    const int q1 = max(-127, min(127, __float2int_rn(y1 * id)));
    const int q2 = max(-127, min(127, __float2int_rn(y2 * id)));
    const int q3 = max(-127, min(127, __float2int_rn(y3 * id)));
    const uint32_t packed = ((uint32_t)(uint8_t)(int8_t)q0)
                          | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                          | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                          | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    reinterpret_cast<uint32_t*>(act_q8)[blk * 8 + sub8] = packed;
    int sq = q0 + q1 + q2 + q3;
    sq = lanes::lane_sum<4>(sq);
    if (sub8 == 0) {
        reinterpret_cast<float*>(act_q8 + K)[blk] = d;
        reinterpret_cast<float*>(act_q8 + K + dsz)[blk] = d * (float)sq;
    }
}

// Full warp (32 lanes), each holding 1 BF16-rounded float -> 1 Q8_1 block (32 elems)
__device__ __forceinline__ void d_store_q8_block_32x1(
    float y, int blk, int lane, uint8_t* __restrict__ act_q8, int K, size_t dsz) {
    const float amax = lanes::lane_fmax(fabsf(y));
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(y * id)));
    reinterpret_cast<int8_t*>(act_q8)[blk * 32 + lane] = (int8_t)q;
    const int sq = lanes::lane_sum(q);
    if (lane == 0) {
        reinterpret_cast<float*>(act_q8 + K)[blk] = d;
        reinterpret_cast<float*>(act_q8 + K + dsz)[blk] = d * (float)sq;
    }
}

// ---- UP nc_kernels.cu:208-473
__global__ void k_embed_to_wide_streams(const __nv_bfloat16* __restrict__ emb_rows,
                                        float* __restrict__ streams,
                                        int T, int H, int R, bool h16) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * R * H;
    if (idx >= total) return;
    int h = (int)(idx % H);
    int t = (int)(idx / ((int64_t)R * H));
    streams[idx] = nano_ld16(emb_rows + (int64_t)t * H + h, h16);
}

// the same for 3 streams of a multiple of 8 values, 16-byte aligned: a block row per token, 8 values a thread
__global__ void __launch_bounds__(256) k_embed_to_wide_streams8(const uint4* __restrict__ emb_rows, float4* __restrict__ streams, int H8, bool h16) {
    const int i = (int)(blockIdx.x * 256u + threadIdx.x), t = blockIdx.y;
    if (i >= H8) return;
    float v[8];
    nano_ld168(emb_rows[(int64_t)t * H8 + i], h16, v);
    const float4 a = make_float4(v[0], v[1], v[2], v[3]), b = make_float4(v[4], v[5], v[6], v[7]);
    float4* s = streams + (int64_t)t * 6 * H8 + 2 * i;
    #pragma unroll
    for (int r = 0; r < 3; ++r) { s[2 * H8 * r] = a; s[2 * H8 * r + 1] = b; }
}

void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams,
                              int T, int H, int R, cudaStream_t stream) {
    int64_t total = (int64_t)T * R * H;
    if (R == 3 && (H & 7) == 0 && T <= 65535 && nano_al16(emb_rows, streams)) {
        k_embed_to_wide_streams8<<<dim3((unsigned)((H / 8 + 255) / 256), (unsigned)T), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(emb_rows), reinterpret_cast<float4*>(streams), H / 8, nano_act_f16());
        return;
    }
    k_embed_to_wide_streams<<<(int)((total + 255) / 256), 256, 0, stream>>>(emb_rows, streams, T, H, R, nano_act_f16());
}

// Fast single-pass float4 WideResidual read+RMSNorm for H%4==0 && H<=6144 && R==3 (Nano H=3072, Flash H=5632)
// Reads the 3 FP32 streams ONCE (2x less memory traffic!), caches up to 6 float4s in registers (0 spills!).
__device__ __forceinline__ float hc_round(unsigned mid, float x) { return (mid & 1u) ? x : d_bf16_round(x); }
inline unsigned hc_flags() { return (strata::nano::f32_mid() ? 1u : 0u) | (nano_act_f16() ? 2u : 0u); }   // the kernels' `mid`: 1 the mix is not rounded, 2 the rows go out as fp16
// a layer's update of the streams: bf16, or F32 (u32)
__device__ __forceinline__ void hc_update4(const __nv_bfloat16* u, int64_t i, bool u32, float2& a, float2& b) {
    if (u32) {
        const float4 x = reinterpret_cast<const float4*>(u)[i];
        a = make_float2(x.x, x.y); b = make_float2(x.z, x.w);
    } else {
        const uint2 x = reinterpret_cast<const uint2*>(u)[i];
        a = nc_bf162_to_f32x2_dev(x.x); b = nc_bf162_to_f32x2_dev(x.y);
    }
}
template <bool LIVE>
constexpr int kHcParts = LIVE ? kLiveH / 4 / 256 : 6;   // the float4s of a stream a thread has
template <bool LIVE>
__global__ void __launch_bounds__(256) k_wide_read_rmsnorm_v4(const float* __restrict__ streams,
                                       const float* __restrict__ read_param,
                                       const __nv_bfloat16* __restrict__ norm_w,
                                       __nv_bfloat16* __restrict__ out,
                                       int H, float eps, bool prebaked,
                                       uint8_t* __restrict__ out_act_q8,
                                       size_t col_bytes, size_t dsz, unsigned mid) {
    if constexpr (LIVE) { H = kLiveH; prebaked = true; mid = 3u; out_act_q8 = nullptr; }
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int H4 = H >> 2;       // 768 for Nano, 1408 for Flash
    __shared__ float s_warp[8];

    const float f0 = prebaked ? read_param[0] : d_sigmoid(read_param[0]);
    const float f1 = prebaked ? read_param[1] : d_sigmoid(read_param[1]);
    const float f2 = prebaked ? read_param[2] : d_sigmoid(read_param[2]);
    // sp-micro: the norm weight does not depend on an earlier kernel, so it is requested before the PDL wait (it used to be a third
    // dependent global round trip after the block reduction)
    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    uint2 wreg[6];
    #pragma unroll
    for (int k = 0; k < kHcParts<LIVE>; ++k) {
        const int i = tid + k * 256;
        wreg[k] = (LIVE || i < H4) ? nw4[i] : make_uint2(0u, 0u);
    }
    ncpdl::trigger();
    ncpdl::wait();  // PDL: the streams are written by earlier kernels

    const float4* st0 = reinterpret_cast<const float4*>(streams + (int64_t)t * 3 * H);
    const float4* st1 = st0 + H4;
    const float4* st2 = st1 + H4;

    float4 xr[6];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < kHcParts<LIVE>; ++k) {
        int i = tid + k * 256;
        if (LIVE || i < H4) {
            float4 a = st0[i];
            float4 b = st1[i];
            float4 c = st2[i];
            float4 m;
            m.x = hc_round(mid, fmaf(a.x, f0, fmaf(b.x, f1, c.x * f2)));
            m.y = hc_round(mid, fmaf(a.y, f0, fmaf(b.y, f1, c.y * f2)));
            m.z = hc_round(mid, fmaf(a.z, f0, fmaf(b.z, f1, c.z * f2)));
            m.w = hc_round(mid, fmaf(a.w, f0, fmaf(b.w, f1, c.w * f2)));
            xr[k] = m;
            sumsq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq))));
        }
    }

    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    lanes::lds_barrier();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(d_mean_sq<LIVE>(total, H) + eps);
    lanes::lds_barrier();
    const float inv_rms = s_warp[0];

    uint2* out4 = reinterpret_cast<uint2*>(out + (int64_t)t * H);
    #pragma unroll
    for (int k = 0; k < kHcParts<LIVE>; ++k) {
        int i = tid + k * 256;
        if (LIVE || i < H4) {
            uint2 wbits = wreg[k];
            float2 w01 = nc_bf162_to_f32x2_dev(wbits.x);
            float2 w23 = nc_bf162_to_f32x2_dev(wbits.y);
            float4 m = xr[k];
            uint2 ob;
            ob.x = nano_st162(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y, (mid & 2u) != 0);
            ob.y = nano_st162(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y, (mid & 2u) != 0);
            out4[i] = ob;
            if (out_act_q8 != nullptr) {
                float2 y01 = nano_ld162(ob.x, (mid & 2u) != 0);
                float2 y23 = nano_ld162(ob.y, (mid & 2u) != 0);
                d_store_q8_block_8x4(y01.x, y01.y, y23.x, y23.y, i >> 3, i & 7,
                                     out_act_q8 + (size_t)t * col_bytes, H, dsz);
            }
        }
    }
}

__global__ void k_wide_read_rmsnorm(const float* __restrict__ streams,
                                    const float* __restrict__ read_param,
                                    const __nv_bfloat16* __restrict__ norm_w,
                                    __nv_bfloat16* __restrict__ out,
                                    int H, int R, float eps, bool prebaked, unsigned mid) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_factors[8];
    __shared__ float s_warp[8];
    if (tid < R) s_factors[tid] = prebaked ? read_param[tid] : d_sigmoid(read_param[tid]);
    __syncthreads();

    const float* st = streams + (int64_t)t * R * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float mix = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r < R) mix = fmaf(st[(int64_t)r * H + h], s_factors[r], mix);
        }
        float x = hc_round(mid, mix);
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    float inv_rms = s_warp[0];

    __nv_bfloat16* out_row = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float mix = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r < R) mix = fmaf(st[(int64_t)r * H + h], s_factors[r], mix);
        }
        float x = hc_round(mid, mix);
        nano_st16(out_row + h, x * inv_rms * nc_bf16_to_f32_dev(norm_w[h]), (mid & 2u) != 0);
    }
}

void nc_wide_read_rmsnorm(const float* streams, const float* d_read_param,
                          const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                          int T, int H, int R, float eps, cudaStream_t stream, bool prebaked,
                          uint8_t* out_act_q8) {
    if (R == 3 && (H & 3) == 0 && H <= 6144) {
        const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (H & 127) == 0);
        const bool live = H == kLiveH && prebaked && !fuse_q8 && hc_flags() == 3u;
        ncpdl::launch(live ? k_wide_read_rmsnorm_v4<true> : k_wide_read_rmsnorm_v4<false>, dim3(T), dim3(256), 0, stream,
            streams, d_read_param, norm_w, out, H, eps, prebaked,
            fuse_q8 ? out_act_q8 : nullptr,
            fuse_q8 ? nc_act_img_col_bytes(H) : 0,
            fuse_q8 ? nc_act_img_dsz(H) : 0, hc_flags());
    } else {
        k_wide_read_rmsnorm<<<T, 256, 0, stream>>>(streams, d_read_param, norm_w, out, H, R, eps, prebaked, hc_flags());
        if (out_act_q8 != nullptr && T <= 6) nc_quant_bf16_to_act_img(out, out_act_q8, T, H, stream);
    }
}

template <bool LIVE>
__global__ void __launch_bounds__(256) k_wide_write_v4(float* __restrict__ streams,
                                const __nv_bfloat16* __restrict__ update,
                                const __nv_bfloat16* __restrict__ extra_update,
                                const float* __restrict__ write_param,
                                const float* __restrict__ ret_param,
                                float max_forget, int H, bool prebaked, bool u32) {   // a block row per token, a float4 of each stream a thread
    if constexpr (LIVE) { H = kLiveH; prebaked = true; u32 = true; }
    const int H4 = H >> 2;
    const int t = blockIdx.y, i = (int)(blockIdx.x * 256u + threadIdx.x);
    ncpdl::trigger();
    if (i >= H4) return;
    const int64_t idx = (int64_t)t * H4 + i;

    const float w0 = prebaked ? write_param[0] : (2.0f * d_sigmoid(write_param[0]));
    const float w1 = prebaked ? write_param[1] : (2.0f * d_sigmoid(write_param[1]));
    const float w2 = prebaked ? write_param[2] : (2.0f * d_sigmoid(write_param[2]));
    const float r0 = ret_param == nullptr ? 1.0f : prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[0]));
    const float r1 = ret_param == nullptr ? 1.0f : prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[1]));
    const float r2 = ret_param == nullptr ? 1.0f : prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[2]));

    ncpdl::wait();  // PDL: update / streams come from earlier kernels

    float2 u01, u23;
    hc_update4(update, idx, u32, u01, u23);
    if (extra_update != nullptr) {
        float2 e01, e23;
        hc_update4(extra_update, idx, u32, e01, e23);
        u01.x += e01.x; u01.y += e01.y;
        u23.x += e23.x; u23.y += e23.y;
    }

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H) + i;
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    auto upd = [&](float4* ptr, float rf, float wf) {
        float4 s = *ptr;
        s.x = fmaf(s.x, rf, wf * u01.x);
        s.y = fmaf(s.y, rf, wf * u01.y);
        s.z = fmaf(s.z, rf, wf * u23.x);
        s.w = fmaf(s.w, rf, wf * u23.y);
        *ptr = s;
    };
    upd(st0, r0, w0);
    upd(st1, r1, w1);
    upd(st2, r2, w2);
}

// FIX D1 (STRATA_NANO_HC_FUSE): two passes over the same 36 KiB of streams per token made one.  Every value is computed with
// k_wide_read_rmsnorm_v4's / k_wide_write_v4's own operations in their order (one block of 256 threads per token, thread i the
// float4s i + 256 k, the same sum of squares and block reduction), so the outputs are those kernels' bits; only the streams
// are read once instead of twice.  tests/nano/nano_parity.cu mode `hc` checks both bit for bit against the two-kernel order.
// - read2: the MoE side's read (router input) and the mixer's read of the same pre-mixer streams
// - write_read: a block's write (update [+ extra]) and the next read of the streams it wrote
template <bool LIVE>
__device__ __forceinline__ void hc_scale_store(const float4 (&xr)[6], float inv_rms, const uint2 (&wreg)[6], __nv_bfloat16* out,
                                               int t, int H, int H4, int tid, unsigned mid) {
    uint2* out4 = reinterpret_cast<uint2*>(out + (int64_t)t * H);
    #pragma unroll
    for (int k = 0; k < kHcParts<LIVE>; ++k) {
        int i = tid + k * 256;
        if (LIVE || i < H4) {
            uint2 wbits = wreg[k];
            float2 w01 = nc_bf162_to_f32x2_dev(wbits.x);
            float2 w23 = nc_bf162_to_f32x2_dev(wbits.y);
            float4 m = xr[k];
            uint2 ob;
            ob.x = nano_st162(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y, (mid & 2u) != 0);
            ob.y = nano_st162(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y, (mid & 2u) != 0);
            out4[i] = ob;
        }
    }
}
template <bool LIVE>
__device__ __forceinline__ void hc_norm_store(const float4 (&xr)[6], float sumsq, const uint2 (&wreg)[6], __nv_bfloat16* out,
                                              int t, int H, int H4, float eps, float* s_warp, int tid, unsigned mid) {
    sumsq = warp_reduce_sum(sumsq);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    lanes::lds_barrier();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[8] = rsqrtf(d_mean_sq<LIVE>(total, H) + eps);
    lanes::lds_barrier();
    hc_scale_store<LIVE>(xr, s_warp[8], wreg, out, t, H, H4, tid, mid);
}

// NANO f32_mid: `mid` - the mix goes on as F32, not rounded to bf16 first
__device__ __forceinline__ float4 hc_mix(float4 a, float4 b, float4 c, float f0, float f1, float f2, float& sumsq, unsigned mid) {
    float4 m;
    m.x = hc_round(mid, fmaf(a.x, f0, fmaf(b.x, f1, c.x * f2)));
    m.y = hc_round(mid, fmaf(a.y, f0, fmaf(b.y, f1, c.y * f2)));
    m.z = hc_round(mid, fmaf(a.z, f0, fmaf(b.z, f1, c.z * f2)));
    m.w = hc_round(mid, fmaf(a.w, f0, fmaf(b.w, f1, c.w * f2)));
    sumsq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq))));
    return m;
}

template <bool LIVE>
__global__ void __launch_bounds__(256) k_wide_read2_rmsnorm_v4(const float* __restrict__ streams,
                                        const float* __restrict__ read_a, const __nv_bfloat16* __restrict__ norm_a,
                                        __nv_bfloat16* __restrict__ out_a,
                                        const float* __restrict__ read_b, const __nv_bfloat16* __restrict__ norm_b,
                                        __nv_bfloat16* __restrict__ out_b, int H, float eps, bool prebaked, unsigned mid) {
    if constexpr (LIVE) { H = kLiveH; prebaked = true; mid = 3u; }
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;
    __shared__ float s_warp[2][9];
    const float a0 = prebaked ? read_a[0] : d_sigmoid(read_a[0]);
    const float a1 = prebaked ? read_a[1] : d_sigmoid(read_a[1]);
    const float a2 = prebaked ? read_a[2] : d_sigmoid(read_a[2]);
    const float b0 = prebaked ? read_b[0] : d_sigmoid(read_b[0]);
    const float b1 = prebaked ? read_b[1] : d_sigmoid(read_b[1]);
    const float b2 = prebaked ? read_b[2] : d_sigmoid(read_b[2]);
    const uint2* nwa = reinterpret_cast<const uint2*>(norm_a);
    const uint2* nwb = reinterpret_cast<const uint2*>(norm_b);
    uint2 wa[6], wb[6];
    #pragma unroll
    for (int k = 0; k < kHcParts<LIVE>; ++k) {
        const int i = tid + k * 256;
        wa[k] = (LIVE || i < H4) ? nwa[i] : make_uint2(0u, 0u);
        wb[k] = (LIVE || i < H4) ? nwb[i] : make_uint2(0u, 0u);
    }
    const float4* st0 = reinterpret_cast<const float4*>(streams + (int64_t)t * 3 * H);
    const float4* st1 = st0 + H4;
    const float4* st2 = st1 + H4;
    float4 xa[6], xb[6];
    float sa = 0.0f, sb = 0.0f;
    #pragma unroll
    for (int k = 0; k < kHcParts<LIVE>; ++k) {
        int i = tid + k * 256;
        if (LIVE || i < H4) {
            const float4 a = st0[i], b = st1[i], c = st2[i];
            xa[k] = hc_mix(a, b, c, a0, a1, a2, sa, mid);
            xb[k] = hc_mix(a, b, c, b0, b1, b2, sb, mid);
        }
    }
    // hc_norm_store's steps for the two sums together
    const int lane = tid & 31, wid = tid >> 5;
    float two[2] = {sa, sb};
    const float part = lanes::tsum<2>(two, lane);
    if ((lane & 15) == 0) s_warp[lane >> 4][wid] = part;
    lanes::lds_barrier();
    if (wid == 0) {
        float v[2] = {(tid < 8) ? s_warp[0][tid] : 0.0f, (tid < 8) ? s_warp[1][tid] : 0.0f};
        const float total = lanes::tsum<2>(v, lane);
        if ((lane & 15) == 0) s_warp[lane >> 4][8] = rsqrtf(d_mean_sq<LIVE>(total, H) + eps);
    }
    lanes::lds_barrier();
    hc_scale_store<LIVE>(xa, s_warp[0][8], wa, out_a, t, H, H4, tid, mid);
    hc_scale_store<LIVE>(xb, s_warp[1][8], wb, out_b, t, H, H4, tid, mid);
}

template <bool LIVE>
__global__ void __launch_bounds__(256) k_wide_write_read_v4(float* __restrict__ streams,
                                     const __nv_bfloat16* __restrict__ update,
                                     const __nv_bfloat16* __restrict__ extra_update,
                                     const float* __restrict__ write_param,
                                     const float* __restrict__ ret_param, float max_forget,
                                     const float* __restrict__ read_param, const __nv_bfloat16* __restrict__ norm_w,
                                     __nv_bfloat16* __restrict__ out, int H, float eps, bool prebaked, bool u32, unsigned mid) {
    if constexpr (LIVE) { H = kLiveH; prebaked = true; mid = 3u; u32 = true; }
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;
    __shared__ float s_warp[9];
    const float w0 = prebaked ? write_param[0] : (2.0f * d_sigmoid(write_param[0]));
    const float w1 = prebaked ? write_param[1] : (2.0f * d_sigmoid(write_param[1]));
    const float w2 = prebaked ? write_param[2] : (2.0f * d_sigmoid(write_param[2]));
    const float r0 = prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[0]));
    const float r1 = prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[1]));
    const float r2 = prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[2]));
    const float f0 = prebaked ? read_param[0] : d_sigmoid(read_param[0]);
    const float f1 = prebaked ? read_param[1] : d_sigmoid(read_param[1]);
    const float f2 = prebaked ? read_param[2] : d_sigmoid(read_param[2]);
    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    uint2 wreg[6];
    #pragma unroll
    for (int k = 0; k < kHcParts<LIVE>; ++k) {
        const int i = tid + k * 256;
        wreg[k] = (LIVE || i < H4) ? nw4[i] : make_uint2(0u, 0u);
    }
    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H);
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    float4 xr[6];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < kHcParts<LIVE>; ++k) {
        int i = tid + k * 256;
        if (LIVE || i < H4) {
            const int64_t idx = (int64_t)t * H4 + i;
            float2 u01, u23;
            hc_update4(update, idx, u32, u01, u23);
            if (extra_update != nullptr) {
                float2 e01, e23;
                hc_update4(extra_update, idx, u32, e01, e23);
                u01.x += e01.x; u01.y += e01.y;
                u23.x += e23.x; u23.y += e23.y;
            }
            auto upd = [&](float4* ptr, float rf, float wf) {
                float4 s = ptr[i];
                s.x = fmaf(s.x, rf, wf * u01.x);
                s.y = fmaf(s.y, rf, wf * u01.y);
                s.z = fmaf(s.z, rf, wf * u23.x);
                s.w = fmaf(s.w, rf, wf * u23.y);
                ptr[i] = s;
                return s;
            };
            const float4 a = upd(st0, r0, w0);
            const float4 b = upd(st1, r1, w1);
            const float4 c = upd(st2, r2, w2);
            xr[k] = hc_mix(a, b, c, f0, f1, f2, sumsq, mid);
        }
    }
    hc_norm_store<LIVE>(xr, sumsq, wreg, out, t, H, H4, eps, s_warp, tid, mid);
}

bool nc_wide_fuse_ok(int H, int R) { return R == 3 && (H & 3) == 0 && H <= 6144; }

void nc_wide_read2_rmsnorm(const float* streams, const float* read_a, const __nv_bfloat16* norm_a, __nv_bfloat16* out_a,
                           const float* read_b, const __nv_bfloat16* norm_b, __nv_bfloat16* out_b,
                           int T, int H, float eps, cudaStream_t stream, bool prebaked) {
    const auto k = H == kLiveH && prebaked && hc_flags() == 3u ? k_wide_read2_rmsnorm_v4<true> : k_wide_read2_rmsnorm_v4<false>;
    k<<<T, 256, 0, stream>>>(streams, read_a, norm_a, out_a, read_b, norm_b, out_b, H, eps, prebaked, hc_flags());
}

void nc_wide_write_read(float* streams, const __nv_bfloat16* update, const __nv_bfloat16* extra_update, const float* d_write_param,
                        const float* d_ret_param, float max_forget, const float* d_read_param, const __nv_bfloat16* norm_w,
                        __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream, bool prebaked, bool u32) {
    const auto k = H == kLiveH && prebaked && u32 && hc_flags() == 3u ? k_wide_write_read_v4<true> : k_wide_write_read_v4<false>;
    k<<<T, 256, 0, stream>>>(streams, update, extra_update, d_write_param, d_ret_param, max_forget, d_read_param, norm_w,
                             out, H, eps, prebaked, u32, hc_flags());
}

__global__ void k_wide_write(float* __restrict__ streams,
                             const __nv_bfloat16* __restrict__ update,
                             const __nv_bfloat16* __restrict__ extra_update,
                             const float* __restrict__ write_param,
                             const float* __restrict__ ret_param,
                             float max_forget, int T, int H, int R, bool prebaked) {
    __shared__ float s_wf[8];
    __shared__ float s_rf[8];
    if (threadIdx.x < R) {
        s_wf[threadIdx.x] = prebaked ? write_param[threadIdx.x] : (2.0f * d_sigmoid(write_param[threadIdx.x]));
        s_rf[threadIdx.x] = prebaked ? ret_param[threadIdx.x] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[threadIdx.x]));
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * H;
    if (idx >= total) return;
    int t = (int)(idx / H);
    int h = (int)(idx % H);

    float u = nc_bf16_to_f32_dev(update[idx]);
    if (extra_update != nullptr) u += nc_bf16_to_f32_dev(extra_update[idx]);

    float* st = streams + (int64_t)t * R * H + h;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (r < R) {
            int64_t off = (int64_t)r * H;
            st[off] = fmaf(st[off], s_rf[r], s_wf[r] * u);
        }
    }
}

void nc_wide_write(float* streams, const __nv_bfloat16* update,
                   const __nv_bfloat16* extra_update,
                   const float* d_write_param, const float* d_ret_param,
                   float max_forget, int T, int H, int R, cudaStream_t stream, bool prebaked, bool u32) {
    if (R == 3 && (H & 3) == 0) {
        ncpdl::launch(H == kLiveH && prebaked && u32 ? k_wide_write_v4<true> : k_wide_write_v4<false>, dim3((H / 4 + 255) / 256, T), dim3(256), 0,
            stream, streams, update, extra_update, d_write_param, d_ret_param, max_forget, H, prebaked, u32);
    } else {
        if (u32 || d_ret_param == nullptr) { std::fprintf(stderr, "[nano] FATAL: F32 updates need the 3-stream write\n"); std::abort(); }
        int64_t total = (int64_t)T * H;
        k_wide_write<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            streams, update, extra_update, d_write_param, d_ret_param, max_forget, T, H, R, prebaked);
    }
}

// ============================================================================
// 2. RMSNorm, LayerNorm, ClampedReLU2, Elementwise & Fused Projection Splitters

// ---- UP nc_kernels.cu:475-672
template <typename InT, int HC>   // HC: H as a constant (0: any), then fp16 out and no q8_1 image
__global__ void __launch_bounds__(256) k_rmsnorm_tmpl(const InT* __restrict__ in,
                               const __nv_bfloat16* __restrict__ w,
                               __nv_bfloat16* __restrict__ out,
                               int H, float eps,
                               uint8_t* __restrict__ out_act_q8, size_t cs, size_t dsz, bool h16) {
    constexpr bool LIVE = HC != 0;
    static_assert(HC % 256 == 0);
    if constexpr (LIVE) { H = HC; out_act_q8 = nullptr; h16 = true; }
    ncpdl::trigger();
    ncpdl::wait();
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_warp[8];
    const InT* row = in + (int64_t)t * H;
    const auto load = [&](int h) {
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) return nano_ld16(row + h, h16);
        else return row[h];
    };
    float held[LIVE ? HC / 256 : 1];   // LIVE: the thread's values of the row stay in registers for the second pass
    float sumsq = 0.0f;
    if constexpr (LIVE) {
        #pragma unroll
        for (int k = 0; k < HC / 256; ++k) { held[k] = load(tid + 256 * k); sumsq = fmaf(held[k], held[k], sumsq); }
    } else for (int h = tid; h < H; h += 256) { const float x = load(h); sumsq = fmaf(x, x, sumsq); }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    lanes::lds_barrier();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(d_mean_sq_of<HC>(tot, H) + eps);
    lanes::lds_barrier();
    float inv_rms = s_warp[0];

    __nv_bfloat16* dst = out + (int64_t)t * H;
    if constexpr (LIVE) {
        #pragma unroll
        for (int k = 0; k < HC / 256; ++k) nano_st16(dst + tid + 256 * k, held[k] * inv_rms * nc_bf16_to_f32_dev(w[tid + 256 * k]), true);
    } else for (int h = tid; h < H; h += 256) {
        nano_st16(dst + h, load(h) * inv_rms * nc_bf16_to_f32_dev(w[h]), h16);
        if (out_act_q8 != nullptr) {
            d_store_q8_block_32x1(nano_ld16(dst + h, h16), h >> 5, h & 31,
                                  out_act_q8 + (size_t)t * cs, H, dsz);
        }
    }
}

void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream) {
    ncpdl::launch(H == kLiveH && nano_act_f16() ? k_rmsnorm_tmpl<__nv_bfloat16, kLiveH> : k_rmsnorm_tmpl<__nv_bfloat16, 0>, dim3(T), dim3(256), 0, stream, in, w, out, H, eps, (uint8_t*)nullptr, (size_t)0, (size_t)0, nano_act_f16());
}

void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                            uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (H & 31) == 0);
    const bool live = !fuse_q8 && nano_act_f16();
    const auto k = live && H == kLiveH ? k_rmsnorm_tmpl<float, kLiveH> : live && H == kLiveLatent ? k_rmsnorm_tmpl<float, kLiveLatent> : k_rmsnorm_tmpl<float, 0>;
    k<<<T, 256, 0, stream>>>(
        in, w, out, H, eps, fuse_q8 ? out_act_q8 : nullptr,
        fuse_q8 ? nc_act_img_col_bytes(H) : 0, fuse_q8 ? nc_act_img_dsz(H) : 0, nano_act_f16());
}

// One row's LayerNorm by a block of NT threads (256; 128 for a row of 128: the upper waves would add zeros).  HC: H as a constant (0: any),
// then `out_act_q8` is null and the row stays in registers for the second pass.  s: 16 floats of the block's local memory.
template <int HC, int NT = 256>
__device__ __forceinline__ void d_layernorm_row(const __nv_bfloat16* __restrict__ row, const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b,
                                                __nv_bfloat16* __restrict__ dst, int H, float eps, bool in16, bool out16, float* s,
                                                uint8_t* __restrict__ act_q8 = nullptr, size_t dsz = 0) {
    static_assert(NT == 256 || (NT == 128 && HC == 128), "a row of 128 values only");
    if constexpr (HC != 0) H = HC;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    constexpr int NK = HC != 0 ? (HC + NT - 1) / NT : 1;
    constexpr bool full = HC != 0 && HC % NT == 0;
    float held[NK];
    float sum = 0.0f, sumsq = 0.0f;
    if constexpr (HC != 0) {
        #pragma unroll
        for (int k = 0; k < NK; ++k) if (full || tid + NT * k < HC) { held[k] = nano_ld16(row + tid + NT * k, in16); sum += held[k]; sumsq = fmaf(held[k], held[k], sumsq); }
    } else for (int h = tid; h < H; h += NT) {
        const float x = nano_ld16(row + h, in16);
        sum += x;
        sumsq = fmaf(x, x, sumsq);
    }
    float two[2] = {sum, sumsq};
    const float part = lanes::tsum<2>(two, lane);
    if ((lane & 15) == 0) s[(lane >> 1) + wid] = part;
    lanes::lds_barrier();
    float ts = 0.0f, tq = 0.0f;
    if (wid == 0) {
        float v[2] = {(tid < NT / 32) ? s[tid] : 0.0f, (tid < NT / 32) ? s[8 + tid] : 0.0f};
        ts = lanes::tsum<2>(v, lane);
        tq = lanes::lane_read(ts, 16);
    }
    if (tid == 0) {
        const float rh = 1.0f / (float)H, mean = ts * rh;   // one reciprocal, two products
        const float var = fmaxf(0.0f, fmaf(-mean, mean, tq * rh));
        s[0] = mean;
        s[8] = rsqrtf(var + eps);
    }
    lanes::lds_barrier();
    const float mean = s[0], inv_std = s[8];
    if constexpr (HC != 0) {
        #pragma unroll
        for (int k = 0; k < NK; ++k) if (const int h = tid + NT * k; full || h < HC)
            nano_st16(dst + h, fmaf((held[k] - mean) * inv_std, nc_bf16_to_f32_dev(w[h]), nc_bf16_to_f32_dev(b[h])), out16);
    } else for (int h = tid; h < H; h += NT) {
        const float x = (nano_ld16(row + h, in16) - mean) * inv_std;
        nano_st16(dst + h, fmaf(x, nc_bf16_to_f32_dev(w[h]), nc_bf16_to_f32_dev(b[h])), out16);
        if (act_q8 != nullptr) d_store_q8_block_32x1(nano_ld16(dst + h, out16), h >> 5, h & 31, act_q8, H, dsz);
    }
}
template <int HC, bool F16>   // F16: in and out are fp16 (w, b stay bf16)
__global__ void __launch_bounds__(256) k_layernorm_bf16(const __nv_bfloat16* __restrict__ in,
                                 const __nv_bfloat16* __restrict__ w,
                                 const __nv_bfloat16* __restrict__ b,
                                 __nv_bfloat16* __restrict__ out,
                                 int H, float eps,
                                 uint8_t* __restrict__ out_act_q8, size_t cs, size_t dsz) {
    __shared__ float s[16];
    if constexpr (HC != 0) { H = HC; out_act_q8 = nullptr; }
    const int64_t at = (int64_t)blockIdx.x * H;
    d_layernorm_row<HC, HC == 128 ? 128 : 256>(in + at, w, b, out + at, H, eps, F16, F16, s,
                                               out_act_q8 != nullptr ? out_act_q8 + (size_t)blockIdx.x * cs : nullptr, dsz);
}

void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                       const __nv_bfloat16* b, __nv_bfloat16* out,
                       int T, int H, float eps, cudaStream_t stream,
                       uint8_t* out_act_q8, bool f16) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (H & 31) == 0);
    const bool row128 = H == 128 && !fuse_q8;
    const auto k = H == kLiveH && !fuse_q8 ? (f16 ? k_layernorm_bf16<kLiveH, true> : k_layernorm_bf16<kLiveH, false>)
                 : row128                  ? (f16 ? k_layernorm_bf16<128, true> : k_layernorm_bf16<128, false>)
                                           : (f16 ? k_layernorm_bf16<0, true> : k_layernorm_bf16<0, false>);
    k<<<T, row128 ? 128 : 256, 0, stream>>>(
        in, w, b, out, H, eps, fuse_q8 ? out_act_q8 : nullptr,
        fuse_q8 ? nc_act_img_col_bytes(H) : 0, fuse_q8 ? nc_act_img_dsz(H) : 0);
}

__global__ void k_clamped_relu2_inplace(__nv_bfloat16* __restrict__ x, int64_t n,
                                        float clamp_scale, float inv_clamp,
                                        uint8_t* __restrict__ out_act_q8,
                                        int K_per_tok, size_t cs, size_t dsz, bool h16) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = nano_ld16(x + i, h16);
    nano_st16(x + i, d_clamped_relu2_fp32(v, clamp_scale, inv_clamp), h16);
    if (out_act_q8 != nullptr) {
        const int row = (int)(i / K_per_tok);
        const int col = (int)(i % K_per_tok);
        d_store_q8_block_32x1(nano_ld16(x + i, h16), col >> 5, col & 31,
                              out_act_q8 + (size_t)row * cs, K_per_tok, dsz);
    }
}

__global__ void __launch_bounds__(256) k_clamped_relu2_inplace8(uint4* x, int64_t n8, float clamp_scale, float inv_clamp, bool h16) {   // 8 values a thread
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n8) return;
    float v[8];
    nano_ld168(x[i], h16, v);
    #pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = d_clamped_relu2_fp32(v[k], clamp_scale, inv_clamp);
    x[i] = nano_st168(v, h16);
}

void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream,
                              uint8_t* out_act_q8, int K_per_tok) {
    const int K = (K_per_tok > 0) ? K_per_tok : (int)n;
    const bool fuse_q8 = (out_act_q8 != nullptr && K > 0 && (K & 31) == 0 && (n % K) == 0 && (n / K) <= 6);
    if (!fuse_q8 && (n & 7) == 0 && nano_al16(x)) {
        k_clamped_relu2_inplace8<<<(int)((n / 8 + 255) / 256), 256, 0, stream>>>(reinterpret_cast<uint4*>(x), n / 8, clamp_scale, 1.0f / clamp_scale, nano_act_f16());
        return;
    }
    k_clamped_relu2_inplace<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        x, n, clamp_scale, 1.0f / clamp_scale,
        fuse_q8 ? out_act_q8 : nullptr, K,
        fuse_q8 ? nc_act_img_col_bytes(K) : 0, fuse_q8 ? nc_act_img_dsz(K) : 0, nano_act_f16());
}

__global__ void k_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n, bool h16) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) nano_st16(out + i, nano_ld16(a + i, h16) + nano_ld16(b + i, h16), h16);
}

__global__ void __launch_bounds__(256) k_add_bf16_8(const uint4* a, const uint4* b, uint4* out, int64_t n8, bool h16) {   // 8 values a thread
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n8) return;
    float x[8], y[8];
    nano_ld168(a[i], h16, x);
    nano_ld168(b[i], h16, y);
    #pragma unroll
    for (int k = 0; k < 8; ++k) x[k] += y[k];
    out[i] = nano_st168(x, h16);
}

void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n, cudaStream_t stream) {
    if ((n & 7) == 0 && nano_al16(a, b, out)) {
        k_add_bf16_8<<<(int)((n / 8 + 255) / 256), 256, 0, stream>>>(reinterpret_cast<const uint4*>(a), reinterpret_cast<const uint4*>(b), reinterpret_cast<uint4*>(out), n / 8, nano_act_f16());
        return;
    }
    k_add_bf16<<<(int)((n + 255) / 256), 256, 0, stream>>>(a, b, out, n, nano_act_f16());
}

__global__ void k_add_f32(float* dst, const float* src, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

void nc_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream) {
    k_add_f32<<<(int)((n + 255) / 256), 256, 0, stream>>>(dst, src, n);
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out,
                              int64_t n, uint8_t* __restrict__ out_act_q8,
                              int K_per_tok, size_t col_bytes, size_t dsz) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = nc_bf16_to_f32_dev(in[i]);
    out[i] = v;
    if (out_act_q8 != nullptr) {
        int t = (int)(i / K_per_tok);
        int c = (int)(i - (int64_t)t * K_per_tok);
        d_store_q8_block_32x1(v, c >> 5, c & 31, out_act_q8 + (size_t)t * col_bytes, K_per_tok, dsz);
    }
}

void nc_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t stream,
                    uint8_t* out_act_q8, int K_per_tok) {
    const int K = (K_per_tok > 0) ? K_per_tok : (int)n;
    const bool fuse_q8 = (out_act_q8 != nullptr && K > 0 && (K & 31) == 0 && (n % K) == 0 && (n / K) <= 6);
    k_bf16_to_f32<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        in, out, n, fuse_q8 ? out_act_q8 : nullptr, K,
        fuse_q8 ? nc_act_img_col_bytes(K) : 0, fuse_q8 ? nc_act_img_dsz(K) : 0);
}

__global__ void k_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                              __nv_bfloat16* out, int T, int H) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * 2 * H;
    if (idx >= total) return;
    int t = (int)(idx / (2 * H));
    int c = (int)(idx % (2 * H));
    out[idx] = (c < H) ? a[(int64_t)t * H + c] : b[(int64_t)t * H + (c - H)];
}

__global__ void __launch_bounds__(256) k_concat_bf16_8(const uint4* a, const uint4* b, uint4* out, int H8) {   // a block row per token, 8 values a thread
    const int c = (int)(blockIdx.x * 256u + threadIdx.x), t = blockIdx.y;
    if (c >= 2 * H8) return;
    out[(int64_t)t * 2 * H8 + c] = (c < H8 ? a : b - H8)[(int64_t)t * H8 + c];
}

void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                    __nv_bfloat16* out, int T, int H, cudaStream_t stream) {
    int64_t total = (int64_t)T * 2 * H;
    if ((H & 7) == 0 && T <= 65535 && nano_al16(a, b, out)) {
        k_concat_bf16_8<<<dim3((unsigned)((H / 4 + 255) / 256), (unsigned)T), 256, 0, stream>>>(reinterpret_cast<const uint4*>(a), reinterpret_cast<const uint4*>(b), reinterpret_cast<uint4*>(out), H / 8);
        return;
    }
    k_concat_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(a, b, out, T, H);
}

// ---- UP nc_kernels.cu:674-796
__global__ void k_split_6_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3,
                               __nv_bfloat16* __restrict__ o4, int d4,
                               __nv_bfloat16* __restrict__ o5, int d5,
                               int T, int total_d) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * total_d;
    if (idx >= total) return;
    int t = (int)(idx / total_d);
    int c = (int)(idx % total_d);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    if (c < d3) { o3[(int64_t)t * d3 + c] = v; return; }
    c -= d3;
    if (c < d4) { o4[(int64_t)t * d4 + c] = v; return; }
    c -= d4;
    o5[(int64_t)t * d5 + c] = v;
}

void nc_split_6_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2, __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4, __nv_bfloat16* o5, int d5,
                     int T, cudaStream_t stream) {
    int total_d = d0 + d1 + d2 + d3 + d4 + d5;
    int64_t total = (int64_t)T * total_d;
    k_split_6_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, o4, d4, o5, d5, T, total_d);
}

__global__ void k_split_5_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3,
                               __nv_bfloat16* __restrict__ o4, int d4,
                               int T, int total_d) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * total_d;
    if (idx >= total) return;
    int t = (int)(idx / total_d);
    int c = (int)(idx % total_d);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    if (c < d3) { o3[(int64_t)t * d3 + c] = v; return; }
    c -= d3;
    o4[(int64_t)t * d4 + c] = v;
}

void nc_split_5_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2, __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4, int T, cudaStream_t stream) {
    int total_d = d0 + d1 + d2 + d3 + d4;
    int64_t total = (int64_t)T * total_d;
    k_split_5_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, o4, d4, T, total_d);
}

__global__ void k_split_4_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3, int T) {
    const int tot = d0 + d1 + d2 + d3;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)T * tot) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    o3[(int64_t)t * d3 + c] = v;
}

void nc_split_4_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     int T, cudaStream_t stream) {
    int64_t total = (int64_t)T * (d0 + d1 + d2 + d3);
    k_split_4_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, T);
}

__global__ void k_split_2_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1, int T) {
    const int tot = d0 + d1;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)T * tot) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) o0[(int64_t)t * d0 + c] = v;
    else        o1[(int64_t)t * d1 + (c - d0)] = v;
}

void nc_split_2_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     int T, cudaStream_t stream) {
    int64_t total = (int64_t)T * (d0 + d1);
    k_split_2_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(fused, o0, d0, o1, d1, T);
}

// ---- UP nc_kernels.cu:798-935
// ---- Turing sm_75 (FP16-TC) and Pascal sm_61 (FP32-SIMT) conversion helpers ----
__global__ void k_bf16_to_f16(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(nc_bf16_to_f32_dev(in[i]));
}

__global__ void k_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_f32_to_bf16_dev(__half2float(in[i]));
}

__global__ void k_bf16_to_f32_cvt(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_bf16_to_f32_dev(in[i]);
}

__global__ void k_f32_to_bf16_cvt(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_f32_to_bf16_dev(in[i]);
}

// ============================================================================
// 3. Vectorized BF16 GEMV (M=1 streaming fast path + templated M=2..6) + Multi-SM cuBLAS TC GEMM
// ============================================================================
__device__ __forceinline__ uint4 nc_ld_cs_u4(const uint4* src) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    uint4 z;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];"
        : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w)
        : "l"(src));
    return z;
#else
    return __ldg(src);
#endif
}

template <typename OutT>
__global__ void __launch_bounds__(128, 4)
k_bf16_gemv_m1(const __nv_bfloat16* __restrict__ A,
               const __nv_bfloat16* __restrict__ W,
               OutT* __restrict__ C,
               int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    ncpdl::trigger();
    uint4 wv_first = make_uint4(0, 0, 0, 0);
    if (lane < K8) wv_first = nc_ld_cs_u4(w_row + lane);  // PDL: the first weight word is requested before the activation is available
    ncpdl::wait();
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j = lane; j < K8; j += 32) {
        uint4 wv = (j == lane) ? wv_first : nc_ld_cs_u4(w_row + j);
        uint4 av = __ldg(a_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x), a0 = nc_bf162_to_f32x2_dev(av.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y), a1 = nc_bf162_to_f32x2_dev(av.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z), a2 = nc_bf162_to_f32x2_dev(av.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w), a3 = nc_bf162_to_f32x2_dev(av.w);
        acc0 = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, acc0))));
        acc1 = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, acc1))));
    }
    float s = warp_reduce_sum(acc0 + acc1);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[row] = nc_f32_to_bf16_dev(s);
        else C[row] = s;
    }
}

template <typename OutT, int M_CONST>
__global__ void __launch_bounds__(128, 4)
k_bf16_gemv_m(const __nv_bfloat16* __restrict__ A,
              const __nv_bfloat16* __restrict__ W,
              OutT* __restrict__ C,
              int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);

    // nc-fastmtp: the SAME accumulation as k_bf16_gemv_m1 (two chains of four products per 8 values, summed at the end), so a row's
    // result does not depend on how many rows share the launch: a verify window gives the bits a plain step gives.
    float acc[M_CONST], accb[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) { acc[m] = 0.0f; accb[m] = 0.0f; }

    for (int j = lane; j < K8; j += 32) {
        uint4 wv = nc_ld_cs_u4(w_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w);

        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + j);
            float2 a0 = nc_bf162_to_f32x2_dev(av.x);
            float2 a1 = nc_bf162_to_f32x2_dev(av.y);
            float2 a2 = nc_bf162_to_f32x2_dev(av.z);
            float2 a3 = nc_bf162_to_f32x2_dev(av.w);
            acc[m]  = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, acc[m]))));
            accb[m] = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, accb[m]))));
        }
    }
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float s = warp_reduce_sum(acc[m] + accb[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

template <typename OutT>
static void launch_bf16_gemv_small(const __nv_bfloat16* A, const __nv_bfloat16* W,
                                   OutT* C, int M, int N, int K, cudaStream_t stream) {
    const int blocks = (N + 3) / 4;
    switch (M) {
        case 1: ncpdl::launch(k_bf16_gemv_m1<OutT>, dim3(blocks), dim3(128), 0, stream, A, W, C, N, K); break;
        case 2: k_bf16_gemv_m<OutT, 2><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
        case 3: k_bf16_gemv_m<OutT, 3><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
        case 4: k_bf16_gemv_m<OutT, 4><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
        case 5: k_bf16_gemv_m<OutT, 5><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
        case 6: k_bf16_gemv_m<OutT, 6><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
        case 7: k_bf16_gemv_m<OutT, 7><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
        default: k_bf16_gemv_m<OutT, 8><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
    }
}

// ---- UP nc_kernels.cu:1018-1148
void nc_bf16_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const __nv_bfloat16* W,
                    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream,
                    __nv_bfloat16* sm75_scratch) {
    if (M <= 8 && (K & 7) == 0) {  // nc-fastmtp: up to 8 rows (a verify window) stay on the row-invariant GEMV
        launch_bf16_gemv_small<__nv_bfloat16>(A, W, C, M, N, K, stream);
        return;
    }
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    const int sm = current_device_sm();
    if (sm >= 80) {
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     W, CUDA_R_16BF, K,
                     A, CUDA_R_16BF, K,
                     &beta,
                     C, CUDA_R_16BF, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (sm75_scratch != nullptr && sm < 70) {
        float* w_f32 = reinterpret_cast<float*>(sm75_scratch);
        float* a_f32 = w_f32 + (int64_t)N * K;
        float* c_f32 = a_f32 + (int64_t)M * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K, nc = (int64_t)M * N;
        k_bf16_to_f32_cvt<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f32, nw);
        k_bf16_to_f32_cvt<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f32, na);
        nc_check_cublas(cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f32, CUDA_R_32F, K,
                     a_f32, CUDA_R_32F, K,
                     &beta,
                     c_f32, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_bf16_linear f32");
        k_f32_to_bf16_cvt<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f32, C, nc);
    } else if (sm75_scratch != nullptr) {
        // Turing sm_75: FP16 Tensor Cores with FP32 accumulation (avoids CUBLAS_STATUS_ARCH_MISMATCH on BF16)
        __half* w_f16 = reinterpret_cast<__half*>(sm75_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        __half* c_f16 = a_f16 + (int64_t)M * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K, nc = (int64_t)M * N;
        k_bf16_to_f16<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f16, nw);
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f16, CUDA_R_16F, K,
                     a_f16, CUDA_R_16F, K,
                     &beta,
                     c_f16, CUDA_R_16F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_f16_to_bf16<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f16, C, nc);
#if !defined(STRATA_USE_HIP)
    } else if (sm >= 70 && (K & 31) == 0 && (reinterpret_cast<uintptr_t>(A) & 15) == 0 && (reinterpret_cast<uintptr_t>(W) & 15) == 0) {
        launch_bf16_gemm_wmma<__nv_bfloat16>(A, W, C, M, N, K, stream);  // sp-pp-old
#endif
    } else {
        // Safe fallback if no sm_75 scratch supplied
        for (int m = 0; m < M; m += 4) {
            int mc = (M - m < 4) ? (M - m) : 4;
            launch_bf16_gemv_small<__nv_bfloat16>(A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K, stream);
        }
    }
}

void nc_bf16_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const __nv_bfloat16* W,
                        float* C, int M, int N, int K, cudaStream_t stream,
                        __nv_bfloat16* sm75_scratch) {
    if (M <= 8 && (K & 7) == 0) {  // nc-fastmtp: up to 8 rows (a verify window) stay on the row-invariant GEMV
        launch_bf16_gemv_small<float>(A, W, C, M, N, K, stream);
        return;
    }
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    const int sm = current_device_sm();
    if (sm >= 80) {
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     W, CUDA_R_16BF, K,
                     A, CUDA_R_16BF, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (sm75_scratch != nullptr && sm < 70) {
        float* w_f32 = reinterpret_cast<float*>(sm75_scratch);
        float* a_f32 = w_f32 + (int64_t)N * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K;
        k_bf16_to_f32_cvt<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f32, nw);
        k_bf16_to_f32_cvt<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f32, na);
        nc_check_cublas(cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f32, CUDA_R_32F, K,
                     a_f32, CUDA_R_32F, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_bf16_linear_f32 f32");
    } else if (sm75_scratch != nullptr) {
        __half* w_f16 = reinterpret_cast<__half*>(sm75_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K;
        k_bf16_to_f16<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f16, nw);
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f16, CUDA_R_16F, K,
                     a_f16, CUDA_R_16F, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#if !defined(STRATA_USE_HIP)
    } else if (sm >= 70 && (K & 31) == 0 && (reinterpret_cast<uintptr_t>(A) & 15) == 0 && (reinterpret_cast<uintptr_t>(W) & 15) == 0) {
        launch_bf16_gemm_wmma<float>(A, W, C, M, N, K, stream);  // sp-pp-old
#endif
    } else {
        for (int m = 0; m < M; m += 4) {
            int mc = (M - m < 4) ? (M - m) : 4;
            launch_bf16_gemv_small<float>(A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K, stream);
        }
    }
}

namespace {   // UP nc_kquant_kernels.cu anonymous namespace (Q8_0 / F32 parts)
// ---- UP nc_kquant_kernels.cu:14-145
__device__ __forceinline__ float kq_bf16_to_f32(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    unsigned short raw;
    memcpy(&raw, &x, sizeof(raw));
    unsigned int bits = ((unsigned int)raw) << 16;
    return __uint_as_float(bits);
#endif
}

__device__ __forceinline__ __nv_bfloat16 kq_f32_to_bf16(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16(x);
#else
    unsigned int bits = __float_as_uint(x);
    unsigned int lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    unsigned short raw = (unsigned short)(bits >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, sizeof(out));
    return out;
#endif
}

__device__ __forceinline__ float kq_clamped_relu2(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x / clamp_scale);
    c = kq_bf16_to_f32(kq_f32_to_bf16(c));
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float kq_warp_sum(float v) { return lanes::lane_sum(v); }

__device__ __forceinline__ int kq_warp_sum_i32(int v) { return lanes::lane_sum(v); }

__device__ __forceinline__ float kq_warp_max(float v) { return lanes::lane_fmax(v); }

__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ float ld_f16_f32(const uint8_t* p) {
    return __half2float(__ushort_as_half(ld_u16(p)));
}

// 2-byte aligned uint32 load (safe for 210B Q6_K, 110B Q3_K, 34B Q8_0 odd blocks)
__device__ __forceinline__ uint32_t ld_u32_a2(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)__ldg(h) | ((uint32_t)__ldg(h + 1) << 16);
}

// Signed (x - 32) across all 4 bytes where each input byte is in 0..63
__device__ __forceinline__ int bias32_bytes(uint32_t x) {
    const uint32_t mk = (~x) & 0x20202020u;
    return (int)((x & 0x1F1F1F1Fu) | (mk * 7u));
}

// ============================================================================
// 1. Warp-cooperative BF16 -> Decode Activation Image (Q8_1: q[K], d[K/32], s[K/32])
//    1 warp per 32-element block -> 0 local arrays, 0 spills, 100% coalesced!
// ============================================================================
__global__ void __launch_bounds__(128, 8)
k_quant_bf16_to_act_img(const __nv_bfloat16* __restrict__ x,
                        uint8_t* __restrict__ act_img,
                        int M, int K, size_t col_bytes, size_t dsz) {
    const int nb = K >> 5;
    const int blk_idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk_idx >= M * nb) return;

    const int t = blk_idx / nb;
    const int b = blk_idx - t * nb;
    const float v = kq_bf16_to_f32(x[(int64_t)t * K + (b << 5) + lane]);
    const float amax = kq_warp_max(fabsf(v));
    const bool live = amax >= 1e-30f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const float r = fminf(127.0f, fmaxf(-127.0f, v * id));
    const int q = __float2int_rn(r);
    const int sum_q = kq_warp_sum_i32(q);

    uint8_t* xc = act_img + (size_t)t * col_bytes;
    reinterpret_cast<int8_t*>(xc)[(b << 5) + lane] = (int8_t)q;
    if (lane == 0) {
        const float d = live ? (amax / 127.0f) : 0.0f;
        reinterpret_cast<float*>(xc + K)[b] = d;
        reinterpret_cast<float*>(xc + K + dsz)[b] = d * (float)sum_q;
    }
}

// ============================================================================
template <bool Smem, typename T>
__device__ __forceinline__ T kq_ld_act(const T* p) {
    if constexpr (Smem) return *p;
    else return __ldg(p);
}

template <bool Stream>
__device__ __forceinline__ uint4 kq_ld_w_u4(const uint4* src) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    if constexpr (Stream) {
        uint4 z;
        asm("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];"
            : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w)
            : "l"(src));
        return z;
    }
#endif
    return __ldg(src);
}


// ---- UP nc_kquant_kernels.cu:396-437
// Q8_0 (34 B / 32w, 2-byte aligned): 16 blocks/warp-iter!
template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q8_0(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int bl = lane >> 1;
    const int hf = lane & 1;
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            uint32_t w0[R], w1[R], w2[R], w3[R];
            float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)34 * b;
                dw[r] = ld_f16_f32(p);
                const uint8_t* q = p + 2 + 16 * hf;
                w0[r] = ld_u32_a2(q + 0);
                w1[r] = ld_u32_a2(q + 4);
                w2[r] = ld_u32_a2(q + 8);
                w3[r] = ld_u32_a2(q + 12);
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xc + K + 4 * b));
                    const int4 a4 = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * b + 16 * hf));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = STRATA_DP4A((int)w0[r], a4.x, 0);
                        isum = STRATA_DP4A((int)w1[r], a4.y, isum);
                        isum = STRATA_DP4A((int)w2[r], a4.z, isum);
                        isum = STRATA_DP4A((int)w3[r], a4.w, isum);
                        acc[r][j] = fmaf((float)isum, dw[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

// UP nc_kquant_kernels.cu:698-730 warp_dot_dispatch / kq_row_bytes_ct, Q8_0 only (the only K-quant Nano's dense weights use)
template <NcQuantType QT, int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_dispatch(const uint8_t* const (&wr)[R], int K, size_t dsz,
                                                  const uint8_t* xb, size_t cs, int nc, int lane,
                                                  float (&acc)[R][NC]) {
    static_assert(QT == NcQuantType::Q8_0, "nano: Q8_0 only");
    warp_dot_q8_0<NC, R, Smem>(wr, K >> 5, xb, cs, K, nc, lane, acc);
}

template <NcQuantType QT>
__host__ __device__ constexpr size_t kq_row_bytes_ct(int K) {
    return (size_t)(K >> 5) * 34u;
}

// ---- UP nc_kquant_kernels.cu:731-786
template <NcQuantType QT, int NC, int R, typename OutT, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 4)
k_kquant_gemv(const uint8_t* __restrict__ W,
              const uint8_t* __restrict__ act_img,
              OutT* __restrict__ C,
              int M, int N, int K, size_t col_bytes, size_t dsz) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * WPB + warp_id) * R;
    if (row0 >= N) return;

    const size_t rb = kq_row_bytes_ct<QT>(K);
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        wr[r] = W + (size_t)rr * rb;
    }

    float acc[R][NC];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    warp_dot_dispatch<QT, NC, R>(wr, K, dsz, act_img, col_bytes, M, lane, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < M) acc[r][j] = kq_warp_sum(acc[r][j]);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < M) {
                        if constexpr (sizeof(OutT) == 4) {
                            C[(int64_t)j * N + row] = acc[r][j];
                        } else {
                            C[(int64_t)j * N + row] = kq_f32_to_bf16(acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

// Vectorized F16 / F32 GEMV for M <= 4 (e.g. ffn_gate_inp F32 [512, 3072] or F16 weights)

// ---- UP nc_kquant_kernels.cu:830-880
template <typename OutT>
__global__ void __launch_bounds__(128, 4)
k_f32_gemv_vec(const __nv_bfloat16* __restrict__ A,
               const float* __restrict__ W,
               OutT* __restrict__ C, int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;
    const int K4 = K >> 2;
    const float4* wr = reinterpret_cast<const float4*>(W + (int64_t)row * K);
    float acc[6] = {0, 0, 0, 0, 0, 0};
    for (int i = lane; i < K4; i += 32) {
        float4 wv = __ldg(wr + i);
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m < M) {
                uint2 av = __ldg(reinterpret_cast<const uint2*>(A + (int64_t)m * K) + i);
                const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
                float s = acc[m];
                s = fmaf(kq_bf16_to_f32(ab[0]), wv.x, s);
                s = fmaf(kq_bf16_to_f32(ab[1]), wv.y, s);
                s = fmaf(kq_bf16_to_f32(ab[2]), wv.z, s);
                s = fmaf(kq_bf16_to_f32(ab[3]), wv.w, s);
                acc[m] = s;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m < M) {
            float s = kq_warp_sum(acc[m]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
            }
        }
    }
}

// NANO: k_f32_gemv_vec for a F32 matrix stored as bf16, M fixed: the same order of the same FMAs per lane (the same bits), with 8 chunks
// of the row in flight and the rows' loads of one step issued together.  One row a warp, 4 warps.
template <int M, bool H16>
__global__ void __launch_bounds__(128) k_nano_f32_gemv_b16(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ W,
                                                           float* __restrict__ C, int N, int K) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= N) return;
    constexpr int U = 8;
    const int K4 = K >> 2;
    const uint2* wr = reinterpret_cast<const uint2*>(W + (int64_t) row * K);
    float acc[M] = {};
    int i = threadIdx.x & 31;
    for (; i < K4; i += 32 * U) {
        uint2 wv[U], av[U][M];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int j = i + 32 * u;
            if (j < K4) {
                wv[u] = wr[j];
#pragma unroll
                for (int m = 0; m < M; ++m) av[u][m] = reinterpret_cast<const uint2*>(A + (int64_t) m * K)[j];
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (i + 32 * u < K4) {
                const float w0 = __uint_as_float(wv[u].x << 16), w1 = __uint_as_float(wv[u].x & 0xFFFF0000u), w2 = __uint_as_float(wv[u].y << 16),
                            w3 = __uint_as_float(wv[u].y & 0xFFFF0000u);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    float s = fmaf((H16 ? nano_bits_half(av[u][m].x) : __uint_as_float(av[u][m].x << 16)), w0, acc[m]);
                    s = fmaf((H16 ? nano_bits_half(av[u][m].x >> 16) : __uint_as_float(av[u][m].x & 0xFFFF0000u)), w1, s);
                    s = fmaf((H16 ? nano_bits_half(av[u][m].y) : __uint_as_float(av[u][m].y << 16)), w2, s);
                    acc[m] = fmaf((H16 ? nano_bits_half(av[u][m].y >> 16) : __uint_as_float(av[u][m].y & 0xFFFF0000u)), w3, s);
                }
            }
        }
    }
    constexpr int P = lanes::pow2_ceil(M), SH = lanes::tshift<P>();
    float v[P] = {};
#pragma unroll
    for (int m = 0; m < M; ++m) v[m] = acc[m];
    const int lane = i & 31;   // (from i, which is there anyway: one register less in the loop)
    const float s = lanes::tsum<P>(v, lane);
    const int m = lane >> SH;
    if ((lane & ((1 << SH) - 1)) == 0 && m < M) C[(int64_t) m * N + row] = s;
}
template <bool H16>
static void f32_gemv_b16(const __nv_bfloat16* A, const __nv_bfloat16* W, float* C, int M, int N, int K, cudaStream_t st) {
    const int g = (N + 3) / 4;
    switch (M) {
    case 1: k_nano_f32_gemv_b16<1, H16><<<g, 128, 0, st>>>(A, W, C, N, K); break;
    case 2: k_nano_f32_gemv_b16<2, H16><<<g, 128, 0, st>>>(A, W, C, N, K); break;
    case 3: k_nano_f32_gemv_b16<3, H16><<<g, 128, 0, st>>>(A, W, C, N, K); break;
    case 4: k_nano_f32_gemv_b16<4, H16><<<g, 128, 0, st>>>(A, W, C, N, K); break;
    case 5: k_nano_f32_gemv_b16<5, H16><<<g, 128, 0, st>>>(A, W, C, N, K); break;
    default: k_nano_f32_gemv_b16<6, H16><<<g, 128, 0, st>>>(A, W, C, N, K); break;
    }
}

void nano_f32_gemv_b16(const __nv_bfloat16* A, const __nv_bfloat16* W, float* C, int M, int N, int K, cudaStream_t st) {
    if (nano_act_f16()) f32_gemv_b16<true>(A, W, C, M, N, K, st);
    else f32_gemv_b16<false>(A, W, C, M, N, K, st);
}
// fp16 rows times an F32 (or exact bf16) matrix, F32 sums, a warp a product value: for what the kernels above read as bf16 only
template <bool WB>
__global__ void __launch_bounds__(128) k_nano_f32_h16(const __half* __restrict__ A, const void* __restrict__ W, float* __restrict__ Cf, __nv_bfloat16* __restrict__ C, int M, int N, int K) {
    const int lane = threadIdx.x & 31, m = blockIdx.y, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= N) return;
    float s = 0.0f;
    using WT = std::conditional_t<WB, __nv_bfloat16, float>;
    const __half* a = A + (int64_t) m * K;
    const WT* wr = static_cast<const WT*>(W) + (int64_t) row * K;
    for (int k = lane; k < K; k += 32) {
        float wv;
        if constexpr (WB) wv = nc_bf16_to_f32_dev(wr[k]);
        else wv = wr[k];
        s = fmaf(__half2float(a[k]), wv, s);
    }
    s = warp_reduce_sum(s);
    if (lane != 0) return;
    if (Cf != nullptr) Cf[(int64_t) m * N + row] = s;
    else C[(int64_t) m * N + row] = nc_f32_to_bf16_dev(s);
}
}  // namespace
void nano_linear_h16(const __nv_bfloat16* A, const NcLinearWeight& W, __nv_bfloat16* C, float* Cf, int M, cudaStream_t st) {
    const __half* a = reinterpret_cast<const __half*>(A);
    for (int m = 0; m < M; m += 65535) {
        const dim3 g((unsigned) ((W.N + 3) / 4), (unsigned) std::min(65535, M - m));
        const __half* am = a + (int64_t) m * W.K;
        float* cf = Cf ? Cf + (int64_t) m * W.N : nullptr;
        __nv_bfloat16* c = C ? C + (int64_t) m * W.N : nullptr;
        if (W.qtype == NcQuantType::F32_IN_BF16) k_nano_f32_h16<true><<<g, 128, 0, st>>>(am, W.raw, cf, c, M, W.N, W.K);
        else if (W.qtype == NcQuantType::F32) k_nano_f32_h16<false><<<g, 128, 0, st>>>(am, W.raw, cf, c, M, W.N, W.K);
        else { std::fprintf(stderr, "[nano] FATAL: no fp16 path for a product (type %d, N %d K %d, %d rows)\n", (int) W.qtype, W.N, W.K, M); std::abort(); }
    }
}

namespace {
// ============================================================================
// 4. Fast Prefill Dequant Kernels (K-Quant -> BF16 on sm_80+ / FP16 on sm_75)
//    1 warp per superblock (256w) -> 8 outputs/lane, 0 spills, ~700+ GB/s!
// ============================================================================
template <typename DstT>
__device__ __forceinline__ DstT cvt_f32_dst(float v) {
    if constexpr (std::is_same<DstT, __nv_bfloat16>::value) return kq_f32_to_bf16(v);
    else if constexpr (std::is_same<DstT, float>::value) return v;
    else return __float2half(v);
}


// ---- UP nc_kquant_kernels.cu:996-1032
template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q8_0(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb) {
    const int64_t b = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = src + b * 34;
    const float d = ld_f16_f32(p);
    const int8_t q = (int8_t)__ldg(p + 2 + lane);
    dst[b * 32 + lane] = cvt_f32_dst<DstT>(d * (float)q);
}

__global__ void k_kq_bf16_to_f16(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(kq_bf16_to_f32(in[i]));
}

__global__ void k_kq_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_bf16_to_f32(in[i]);
}

__global__ void k_kq_f32_to_bf16(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_f32_to_bf16(in[i]);
}

__global__ void k_kq_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_f32_to_bf16(__half2float(in[i]));
}

__global__ void k_kq_f16_to_f32(const __half* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]);
}


// ---- UP nc_kquant_kernels.cu:1376-1397
template <NcQuantType QT, typename OutT>
void launch_kquant_gemv_t(const uint8_t* W, const uint8_t* act_img, OutT* C,
                          int M, int N, int K, cudaStream_t stream) {
    const size_t dsz = nc_act_img_dsz(K);
    const size_t cs  = nc_act_img_col_bytes(K);
    if (M == 1) {
        if (N >= 1024) {
            const int blocks = (N + 7) / 8;
            k_kquant_gemv<QT, 1, 2, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, 1, N, K, cs, dsz);
        } else {
            const int blocks = (N + 1) / 2;
            k_kquant_gemv<QT, 1, 1, OutT, 2><<<blocks, 64, 0, stream>>>(W, act_img, C, 1, N, K, cs, dsz);
        }
    } else if (M <= 4) {
        const int blocks = (N + 3) / 4;
        k_kquant_gemv<QT, 4, 1, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, M, N, K, cs, dsz);
    } else {
        const int blocks = (N + 3) / 4;
        k_kquant_gemv<QT, 6, 1, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, M, N, K, cs, dsz);
    }
}


template <typename DstT>
void launch_dequant_t(NcQuantType qt, const uint8_t* src, DstT* dst, int64_t total_elems, cudaStream_t stream) {
    if (qt == NcQuantType::Q8_0) {
        int64_t nb = total_elems / 32;
        k_dequant_q8_0<DstT><<<(int)((nb + 3) / 4), 128, 0, stream>>>(src, dst, nb);
    }
}

}  // namespace

// ---- UP nc_kquant_kernels.cu:1419-1442
void nc_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img,
                              int M, int K, cudaStream_t stream) {
    const int nb = K >> 5;
    const int total_blks = M * nb;
    const int grid = (total_blks + 3) / 4;
    const size_t dsz = nc_act_img_dsz(K);
    const size_t cs  = nc_act_img_col_bytes(K);
    k_quant_bf16_to_act_img<<<grid, 128, 0, stream>>>(x, act_img, M, K, cs, dsz);
}

void nc_dequant_to_bf16(NcQuantType qt, const uint8_t* src, __nv_bfloat16* dst,
                        int64_t total_elems, cudaStream_t stream) {
    launch_dequant_t<__nv_bfloat16>(qt, src, dst, total_elems, stream);
}

void nc_dequant_to_f16(NcQuantType qt, const uint8_t* src, __half* dst,
                       int64_t total_elems, cudaStream_t stream) {
    launch_dequant_t<__half>(qt, src, dst, total_elems, stream);
}

void nc_dequant_to_f32(NcQuantType qt, const uint8_t* src, float* dst,
                       int64_t total_elems, cudaStream_t stream) {
    launch_dequant_t<float>(qt, src, dst, total_elems, stream);
}

// ---- WP11: FP32 GEMM without hipBLAS (the mixed-arch pair loads rocBLAS' fallback library for gfx1200 on first use:
// ~7.7 s of the first prompt, #3204).  C[m][n] (+)= sum_k A[m][k] * B(k, n), B(k, n) = trB ? B[n*ldb + k] : B[k*ldb + n],
// batched by blockIdx.z with element strides.  FP32 FMAs in ascending k per output (deterministic, any M: a row's value
// does not depend on the other rows).  16x16 tiles through LDS.
template <typename TA>
__device__ __forceinline__ float nx_ld(const TA* p) { return (float) *p; }
template <>
__device__ __forceinline__ float nx_ld<__nv_bfloat16>(const __nv_bfloat16* p) { return __bfloat162float(*p); }

template <typename TA>
__global__ void __launch_bounds__(256) k_nano_f32_gemm(const TA* __restrict__ A, int lda, long long sA, const float* __restrict__ B, int ldb,
                                                       long long sB, bool trB, float* __restrict__ C, int ldc, long long sC, int M, int N,
                                                       int K, bool add) {
    __shared__ float As[16][17], Bs[16][17];
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const int n0 = blockIdx.x * 16, m0 = blockIdx.y * 16;
    const long long z = blockIdx.z;
    A += z * sA;
    B += z * sB;
    C += z * sC;
    const int m = m0 + ty, n = n0 + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        const int ka = k0 + tx;   // A tile: row m0 + ty, column k0 + tx
        As[ty][tx] = (m < M && ka < K) ? nx_ld(A + (long long) m * lda + ka) : 0.0f;
        const int kb = k0 + ty, nb = n0 + tx;   // B tile: k0 + ty, n0 + tx
        Bs[ty][tx] = (kb < K && nb < N) ? (trB ? B[(long long) nb * ldb + kb] : B[(long long) kb * ldb + nb]) : 0.0f;
        __syncthreads();
        const int kk_end = min(16, K - k0);
        float part = 0.0f;   // summed per 16 k, then the parts: the rounding error grows with 16 + K/16 terms, not with K
        for (int kk = 0; kk < kk_end; ++kk) part = fmaf(As[ty][kk], Bs[kk][tx], part);
        acc += part;
        __syncthreads();
    }
    if (m < M && n < N) {
        float* c = C + (long long) m * ldc + n;
        *c = add ? *c + acc : acc;
    }
}

// The same product for a large M (the router over a prompt: 16K x 512 x 3072): 64x64 tiles, 4x4 outputs a thread, the
// same ascending-k FMA order per output (bitwise the 16x16 kernel's values).
template <typename TC>
__device__ __forceinline__ void nx_st(TC* p, float v) { *p = v; }
template <>
__device__ __forceinline__ void nx_st<__nv_bfloat16>(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }

template <typename TA, typename TC = float, typename TB = float>
__global__ void __launch_bounds__(256) k_nano_f32_gemm64(const TA* __restrict__ A, int lda, const TB* __restrict__ B, int ldb,
                                                         bool trB, TC* __restrict__ C, int ldc, int M, int N, int K) {
    __shared__ float As[16][64 + 4], Bs[16][64 + 4];   // [k][m], [k][n]
    const int tid = threadIdx.x;
    const int tn = tid & 15, tm = tid >> 4;            // 16 x 16 threads, each 4 x 4
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = tid; i < 16 * 64; i += 256) {   // A tile: 64 rows x 16 k
            const int r = i >> 4, kk = i & 15, m = m0 + r, k = k0 + kk;
            As[kk][r] = (m < M && k < K) ? nx_ld(A + (long long) m * lda + k) : 0.0f;
        }
        for (int i = tid; i < 16 * 64; i += 256) {   // B tile: 16 k x 64 n
            int kk, c;
            if (trB) { c = i >> 4; kk = i & 15; } else { kk = i >> 6; c = i & 63; }
            const int n = n0 + c, k = k0 + kk;
            Bs[kk][c] = (n < N && k < K) ? nx_ld(trB ? B + (long long) n * ldb + k : B + (long long) k * ldb + n) : 0.0f;
        }
        __syncthreads();
        const int kk_end = min(16, K - k0);
        float part[4][4] = {};   // summed per 16 k, then the parts (as k_nano_f32_gemm)
        for (int kk = 0; kk < kk_end; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { a[i] = As[kk][tm * 4 + i]; b[i] = Bs[kk][tn * 4 + i]; }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) part[i][j] = fmaf(a[i], b[j], part[i][j]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] += part[i][j];
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + tm * 4 + i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tn * 4 + j;
            if (n < N) nx_st(C + (long long) m * ldc + n, acc[i][j]);
        }
    }
}

// Test only (STRATA_NANO_F32_BLAS=d): the router's product summed in double, the reference for its rounding error.
__global__ void __launch_bounds__(256) k_nano_f32_gemm_f64(const __nv_bfloat16* __restrict__ A, const float* __restrict__ W, float* __restrict__ C,
                                                           int M, int N, int K) {
    const int m = blockIdx.y;
    for (int n = blockIdx.x * 256 + threadIdx.x; n < N; n = N) {
        double acc = 0.0;
        const __nv_bfloat16* a = A + (long long) m * K;
        const float* w = W + (long long) n * K;
        for (int k = 0; k < K; ++k) acc += (double) nx_ld(a + k) * (double) w[k];
        C[(long long) m * N + n] = (float) acc;
    }
}

// FIX E1 (STRATA_NANO_WY_RT, default on): the batched FP32 product of the GDP WY steps with a register tile, (16 TM) x (16 TN)
// outputs a block, TM x TN a thread.  Every output is k_nano_f32_gemm's: the products of a 16-wide k slice summed by fmaf in
// ascending k from 0, the slices' sums added to the output in ascending order, then C (+)= it.  Whole tiles, K a multiple of 16,
// rows and strides of whole 16 bytes.  A thread has the rows tm + 16 i and the columns tn + 16 j (TRB) or TN tn + j.
// lower: A is lower triangular, the slices right of a tile's diagonal are left out (exact zeros: the same sums for a finite B, up to the sign of a zero).
template <int TM, int TN, bool TRB, bool ADD>
__global__ void __launch_bounds__(256) k_nano_f32_gemm_rt(const float* __restrict__ A, int lda, long long sA, const float* __restrict__ B,
                                                          int ldb, long long sB, float* __restrict__ C, int ldc, long long sC, int K, bool lower) {
    constexpr int BM = 16 * TM, BN = 16 * TN, LD = 20;   // LD: a row of 16 and 4 to spread the banks
    __shared__ __align__(16) float As[BM][LD];                          // [m][k]
    __shared__ __align__(16) float Bs[TRB ? BN : 16][TRB ? LD : BN];    // [n][k], or [k][n]
    const int z = blockIdx.z;
    const int tid = threadIdx.x, tn = tid & 15, tm = tid >> 4;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    A += (long long) z * sA + (long long) m0 * lda;
    B += (long long) z * sB + (TRB ? (long long) n0 * ldb : (long long) n0);
    C += (long long) z * sC + (long long) (m0 + tm) * ldc + n0;
    if (lower) K = min(K, m0 + BM);
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        if (tid < BM * 4) *reinterpret_cast<float4*>(&As[tid >> 2][(tid & 3) * 4]) = *reinterpret_cast<const float4*>(A + (long long) (tid >> 2) * lda + k0 + (tid & 3) * 4);
        if constexpr (TRB) {
            if (tid < BN * 4) *reinterpret_cast<float4*>(&Bs[tid >> 2][(tid & 3) * 4]) = *reinterpret_cast<const float4*>(B + (long long) (tid >> 2) * ldb + k0 + (tid & 3) * 4);
        } else {
            const int kk = tid / (BN / 4), c = tid % (BN / 4) * 4;
            if (kk < 16) *reinterpret_cast<float4*>(&Bs[kk][c]) = *reinterpret_cast<const float4*>(B + (long long) (k0 + kk) * ldb + c);
        }
        lanes::lds_barrier();
        float part[TM][TN];
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) part[i][j] = 0.0f;
#pragma unroll 1
        for (int k4 = 0; k4 < 16; k4 += 4) {
            float a[TM][4], b[4][TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) *reinterpret_cast<float4*>(a[i]) = *reinterpret_cast<const float4*>(&As[tm + 16 * i][k4]);
            if constexpr (TRB) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const float4 v = *reinterpret_cast<const float4*>(&Bs[tn + 16 * j][k4]);
                    b[0][j] = v.x; b[1][j] = v.y; b[2][j] = v.z; b[3][j] = v.w;
                }
            } else {
                using V = std::conditional_t<TN == 4, float4, float2>;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const V v = *reinterpret_cast<const V*>(&Bs[k4 + q][TN * tn]);
                    b[q][0] = v.x; b[q][1] = v.y;
                    if constexpr (TN == 4) { b[q][2] = v.z; b[q][3] = v.w; }
                }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
                for (int i = 0; i < TM; ++i)
#pragma unroll
                    for (int j = 0; j < TN; ++j) part[i][j] = fmaf(a[i][q], b[q][j], part[i][j]);
        }
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) acc[i][j] += part[i][j];
        lanes::lds_barrier();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        float* c = C + (long long) (16 * i) * ldc + (TRB ? tn : TN * tn);
        if constexpr (TRB || TN != 4) {
#pragma unroll
            for (int j = 0; j < TN; ++j) { float* o = c + (TRB ? 16 * j : j); *o = ADD ? *o + acc[i][j] : acc[i][j]; }
        } else {
            float4 o = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            if constexpr (ADD) { const float4 v = *reinterpret_cast<const float4*>(c); o = make_float4(v.x + o.x, v.y + o.y, v.z + o.z, v.w + o.w); }
            *reinterpret_cast<float4*>(c) = o;
        }
    }
}

static int g_wy_rt_force = -1;   // nano_wy_rt_set (tests)
void nano_wy_rt_set(int mode) { g_wy_rt_force = mode; }
static bool nano_wy_rt_env() {
    static const bool on = [] { const char* e = std::getenv("STRATA_NANO_WY_RT"); return e == nullptr || e[0] != '0'; }();
    return g_wy_rt_force >= 0 ? g_wy_rt_force != 0 : on;
}

// FIX E1: the register-tiled product where the shape fits whole tiles (the WY steps' 128 x 96 x 128 and 96 x 192 x 96); false: not taken
static bool nano_f32_gemm_rt(const float* A, int lda, long long sA, const float* B, int ldb, long long sB, bool trB, float* C, int ldc,
                             long long sC, int M, int N, int K, bool add, bool lower, int batch, cudaStream_t st) {
    if (!nano_wy_rt_env()) return false;
    const int tm = M % 64 == 0 ? 4 : M % 32 == 0 ? 2 : 0, tn = N % 64 == 0 ? 4 : N % 32 == 0 ? 2 : 0;
    if (tm == 0 || tn == 0 || K % 16 != 0 || ((lda | ldb | ldc | sA | sB | sC) & 3) != 0 || !nano_al16(A, B, C)) return false;
    for (int b0 = 0; b0 < batch; b0 += 65535) {
        const int nb = std::min(65535, batch - b0);
        const dim3 g((unsigned) (N / (16 * tn)), (unsigned) (M / (16 * tm)), (unsigned) nb);
        const float* a = A + (long long) b0 * sA; const float* b = B + (long long) b0 * sB; float* c = C + (long long) b0 * sC;
        auto go = [&](auto TM, auto TN) {
            constexpr int tM = decltype(TM)::value, tN = decltype(TN)::value;
            const auto k = trB ? (add ? k_nano_f32_gemm_rt<tM, tN, true, true> : k_nano_f32_gemm_rt<tM, tN, true, false>)
                               : (add ? k_nano_f32_gemm_rt<tM, tN, false, true> : k_nano_f32_gemm_rt<tM, tN, false, false>);
            k<<<g, 256, 0, st>>>(a, lda, sA, b, ldb, sB, c, ldc, sC, K, lower);
        };
        using I2 = std::integral_constant<int, 2>; using I4 = std::integral_constant<int, 4>;
        if (tm == 4) { if (tn == 4) go(I4{}, I4{}); else go(I4{}, I2{}); }
        else { if (tn == 4) go(I2{}, I4{}); else go(I2{}, I2{}); }
    }
    return true;
}

template <typename TA>
static void nano_f32_gemm(const TA* A, int lda, long long sA, const float* B, int ldb, long long sB, bool trB, float* C, int ldc,
                          long long sC, int M, int N, int K, bool add, int batch, cudaStream_t st) {
    for (int b0 = 0; b0 < batch; b0 += 65535) {
        const int nb = std::min(65535, batch - b0);
        const dim3 g((unsigned) ((N + 15) / 16), (unsigned) ((M + 15) / 16), (unsigned) nb);
        k_nano_f32_gemm<TA><<<g, 256, 0, st>>>(A + (long long) b0 * sA, lda, sA, B + (long long) b0 * sB, ldb, sB, trB,
                                               C + (long long) b0 * sC, ldc, sC, M, N, K, add);
    }
}

static bool nano_f32_blas_env(char use = 0) {   // STRATA_NANO_F32_BLAS=1: the F32 GEMMs on hipBLAS again (UP's path); r: the router only, w: GDP's WY only
    static const char v = [] { const char* e = std::getenv("STRATA_NANO_F32_BLAS"); return e != nullptr ? e[0] : '0'; }();
    return use == 'd' ? v == 'd' : v == '1' || (use != 0 && v == use);
}
static bool nano_wy_check() {   // STRATA_NANO_WY_CHECK=1: the first products of GDP's WY on hipBLAS beside the own ones
    static const bool on = [] { const char* e = std::getenv("STRATA_NANO_WY_CHECK"); return e != nullptr && e[0] == '1'; }();
    return on;
}
// fp16 rows: the linears never fall back to UP's (Run::no_path), which leaves GDP's WY and its two switches
bool nano_blas_wanted() { return !nano_act_f16() || nano_f32_blas_env('w') || nano_wy_check(); }

// ---- UP nc_kquant_kernels.cu:1444-1573 nc_kquant_linear (F16 branch and non-Q8_0 cases dropped)
void nc_kquant_linear(cublasHandle_t handle,
                      const __nv_bfloat16* A, const uint8_t* A_act_img,
                      const NcLinearWeight& W, __nv_bfloat16* C, int M,
                      __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                      cudaStream_t stream, size_t scratch_elems) {
    const int N = W.N, K = W.K;
    if (W.qtype == NcQuantType::F32) {
        const size_t need_f32 = (size_t)2 * (size_t)M * ((size_t)K + (size_t)N);
        if (M > 6 && !nano_f32_blas_env()) {   // WP11: F32 weight, bf16 rows in and out, no hipBLAS
            const dim3 g((unsigned) ((N + 63) / 64), (unsigned) ((M + 63) / 64));
            k_nano_f32_gemm64<__nv_bfloat16, __nv_bfloat16><<<g, 256, 0, stream>>>(A, K, reinterpret_cast<const float*>(W.raw), K, true, C, N, M, N, K);
            return;
        }
        if (M <= 6 || deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need_f32)) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_f32_gemv_vec<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * K, reinterpret_cast<const float*>(W.raw), C + (int64_t)m * N, mc, N, K);
            }
            return;
        }
        float* a_f32 = reinterpret_cast<float*>(deq_scratch);
        float* c_f32 = a_f32 + (int64_t)M * K;
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     c_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        k_kq_f32_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f32, C, (int64_t)M * N);
        return;
    }

    if (M <= 6) {
        const uint8_t* img = A_act_img;
        if (img == nullptr) {
            nc_quant_bf16_to_act_img(A, act_scratch, M, K, stream);
            img = act_scratch;
        }
        switch (W.qtype) {
            case NcQuantType::Q8_0: launch_kquant_gemv_t<NcQuantType::Q8_0, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            default: break;
        }
        return;
    }

    int dev = 0;
    cudaGetDevice(&dev);
    const bool has_bf16_tc = nc_device_has_bf16_tc(dev);
    const bool fp32_pf = nc_use_fp32_prefill(dev);
    const size_t need = has_bf16_tc
        ? (size_t)N * (size_t)K
        : (fp32_pf ? (size_t)2 * ((size_t)N * (size_t)K + (size_t)M * ((size_t)K + (size_t)N))
                   : ((size_t)N * (size_t)K + (size_t)M * ((size_t)K + (size_t)N)));
    if (deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        if (act_scratch != nullptr) {   // a decode window's scratch holds no dequantized weight (scratch.hpp): 6 rows at a time as above
            for (int m = 0; m < M; m += 6)
                nc_kquant_linear(handle, A + (int64_t) m * K, nullptr, W, C + (int64_t) m * N, std::min(6, M - m), deq_scratch,
                                 act_scratch, stream, scratch_elems);
            return;
        }
        std::fprintf(stderr, "[nc] ERROR: nc_kquant_linear scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)deq_scratch);
        return;
    }
    float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    if (has_bf16_tc) {
        nc_dequant_to_bf16(W.qtype, W.raw, deq_scratch, (int64_t)N * K, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     deq_scratch, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta,
                     C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (fp32_pf) {
        float* w_f32 = reinterpret_cast<float*>(deq_scratch);
        float* a_f32 = w_f32 + (int64_t)N * K;
        float* c_f32 = a_f32 + (int64_t)M * K;
        nc_dequant_to_f32(W.qtype, W.raw, w_f32, (int64_t)N * K, stream);
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_f32, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     c_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_kquant_linear f32");
        k_kq_f32_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f32, C, (int64_t)M * N);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        __half* c_f16 = a_f16 + (int64_t)M * K;
        nc_dequant_to_f16(W.qtype, W.raw, w_f16, (int64_t)N * K, stream);
        k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                     c_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_kq_f16_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f16, C, (int64_t)M * N);
    }
}

// ---- UP nc_kquant_kernels.cu:1575-1694 nc_kquant_linear_f32 (F16 branch and non-Q8_0 cases dropped)
void nc_kquant_linear_f32(cublasHandle_t handle,
                          const __nv_bfloat16* A, const uint8_t* A_act_img,
                          const NcLinearWeight& W, float* C, int M,
                          __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                          cudaStream_t stream, size_t scratch_elems) {
    const int N = W.N, K = W.K;
    if (W.qtype == NcQuantType::F32_IN_BF16) {   // the F32 branch below on a bf16 copy of the matrix: the same bits up to 6 rows; more rows on matrix cores
        const __nv_bfloat16* w = reinterpret_cast<const __nv_bfloat16*>(W.raw);
        if (M <= 6 || deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < (size_t) 2 * (size_t) M * (size_t) K)) {
            for (int m = 0; m < M; m += 6)
                nano_f32_gemv_b16(A + (int64_t) m * K, w, C + (int64_t) m * N, std::min(6, M - m), N, K, stream);
            return;
        }
        if (nano_router_wmma(A, w, C, M, N, K, stream)) return;
        if (nano_act_f16()) { nano_linear_h16(A, W, nullptr, C, M, stream); return; }
        const dim3 g((unsigned) ((N + 63) / 64), (unsigned) ((M + 63) / 64));
        k_nano_f32_gemm64<__nv_bfloat16, float, __nv_bfloat16><<<g, 256, 0, stream>>>(A, K, w, K, true, C, N, M, N, K);
        return;
    }
    if (W.qtype == NcQuantType::F32) {
        const size_t need_f32 = (size_t)2 * (size_t)M * (size_t)K;
        if (M <= 6 || deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need_f32)) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_f32_gemv_vec<float><<<(N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * K, reinterpret_cast<const float*>(W.raw), C + (int64_t)m * N, mc, N, K);
            }
            return;
        }
        if (nano_f32_blas_env('d')) {
            for (int m0 = 0; m0 < M; m0 += 32768) {
                const int mc = std::min(32768, M - m0);
                k_nano_f32_gemm_f64<<<dim3((unsigned) ((N + 255) / 256), (unsigned) mc), 256, 0, stream>>>(A + (int64_t) m0 * K, reinterpret_cast<const float*>(W.raw), C + (int64_t) m0 * N, mc, N, K);
            }
            return;
        }
        if (!nano_f32_blas_env('r')) {   // WP11: the F32 weight [N][K] against the bf16 rows, no hipBLAS
            const dim3 g((unsigned) ((N + 63) / 64), (unsigned) ((M + 63) / 64));
            k_nano_f32_gemm64<__nv_bfloat16><<<g, 256, 0, stream>>>(A, K, reinterpret_cast<const float*>(W.raw), K, true, C, N, M, N, K);
            return;
        }
        float* a_f32 = reinterpret_cast<float*>(deq_scratch);
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        return;
    }

    if (M <= 6) {
        const uint8_t* img = A_act_img;
        if (img == nullptr) {
            nc_quant_bf16_to_act_img(A, act_scratch, M, K, stream);
            img = act_scratch;
        }
        switch (W.qtype) {
            case NcQuantType::Q8_0: launch_kquant_gemv_t<NcQuantType::Q8_0, float>(W.raw, img, C, M, N, K, stream); break;
            default: break;
        }
        return;
    }

    int dev = 0;
    cudaGetDevice(&dev);
    const bool has_bf16_tc = nc_device_has_bf16_tc(dev);
    const bool fp32_pf = nc_use_fp32_prefill(dev);
    const size_t need = has_bf16_tc
        ? (size_t)N * (size_t)K
        : (fp32_pf ? (size_t)2 * ((size_t)N * (size_t)K + (size_t)M * (size_t)K)
                   : ((size_t)N * (size_t)K + (size_t)M * (size_t)K));
    if (deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        if (act_scratch != nullptr) {   // a decode window's scratch holds no dequantized weight (scratch.hpp): 6 rows at a time as above
            for (int m = 0; m < M; m += 6)
                nc_kquant_linear_f32(handle, A + (int64_t) m * K, nullptr, W, C + (int64_t) m * N, std::min(6, M - m), deq_scratch,
                                 act_scratch, stream, scratch_elems);
            return;
        }
        std::fprintf(stderr, "[nc] ERROR: nc_kquant_linear_f32 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)deq_scratch);
        return;
    }
    float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    if (has_bf16_tc) {
        nc_dequant_to_bf16(W.qtype, W.raw, deq_scratch, (int64_t)N * K, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     deq_scratch, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (fp32_pf) {
        float* w_f32 = reinterpret_cast<float*>(deq_scratch);
        float* a_f32 = w_f32 + (int64_t)N * K;
        nc_dequant_to_f32(W.qtype, W.raw, w_f32, (int64_t)N * K, stream);
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_f32, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_kquant_linear_f32 f32");
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        nc_dequant_to_f16(W.qtype, W.raw, w_f16, (int64_t)N * K, stream);
        k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

// WP11: a BF16 weight over a prompt (M > 8) on Qwen4's WMMA GEMM instead of hipBLAS (STRATA_WMMA_GEMM=1; exact bf16
// products, f32 sums - the Q8_0 linears' prompt path).  bf16 out: through `scratch` (f32 rows), tiled.  False: not taken.
static bool nano_bf16_wmma(const __nv_bfloat16* A, const __nv_bfloat16* W, __nv_bfloat16* C, float* Cf, int M, int N, int K,
                           __nv_bfloat16* scratch, size_t scratch_elems, cudaStream_t stream) {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_WMMA_GEMM");
        const char* b = std::getenv("STRATA_WMMA_BF16");
        return v && v[0] != 0 && v[0] != '0' && (!b || (b[0] != 0 && b[0] != '0'));
    }();
    if (!on || M <= 8 || K % 64 != 0 || stream == nullptr) return false;
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    const uint16_t* X = reinterpret_cast<const uint16_t*>(A);
    const uint16_t* Wb = reinterpret_cast<const uint16_t*>(W);
    if (Cf != nullptr) return strata_wmma_gemm_bf16(X, Wb, Cf, M, N, K, N, 0.0f, stream);
    if (scratch == nullptr || scratch_elems / 2 < (size_t) N) return false;
    float* y = reinterpret_cast<float*>(scratch);
    const int tile = (int) std::max<size_t>(1, std::min<size_t>((size_t) M, (scratch_elems / 2) / (size_t) N));
    for (int t0 = 0; t0 < M; t0 += tile) {
        const int tt = std::min(tile, M - t0);
        if (!strata_wmma_gemm_bf16(X + (int64_t) t0 * K, Wb, y, tt, N, K, N, 0.0f, stream)) {
            if (t0 == 0) { (void) cudaGetLastError(); return false; }
            std::fprintf(stderr, "[nano] FATAL: the WMMA GEMM refused a tile of a bf16 product it had started (N %d K %d)\n", N, K);
            std::abort();
        }
        const int64_t nc = (int64_t) tt * N;   // rows contiguous (ldy = ldc = N)
        k_f32_to_bf16_cvt<<<(int) ((nc + 255) / 256), 256, 0, stream>>>(y, C + (int64_t) t0 * N, nc);
    }
    return true;
}

// ---- UP nc_kernels.cu:1313-1330 nc_linear / 1411-1428 nc_linear_f32: the BF16 and K-quant (Q8_0, F32) branches; the
// FP8_B32 branches are dropped (Nano's GGUF has no FP8 weights)
void nc_linear(cublasHandle_t handle,
               const __nv_bfloat16* A, const NcLinearWeight& W,
               __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream,
               const uint8_t* A_act_img, uint8_t* act_scratch,
               size_t scratch_elems) {
    if (M > 6 && W.bf16 != nullptr) {
        if (nano_bf16_wmma(A, W.bf16, C, nullptr, M, W.N, W.K, scratch, scratch_elems, stream)) return;
        nc_bf16_linear(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (W.qtype != NcQuantType::BF16) {
        nc_kquant_linear(handle, A, A_act_img, W, C, M, scratch, act_scratch, stream, scratch_elems);
        return;
    }
    if (nano_bf16_wmma(A, W.bf16, C, nullptr, M, W.N, W.K, scratch, scratch_elems, stream)) return;
    nc_bf16_linear(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
}

void nc_linear_f32(cublasHandle_t handle,
                   const __nv_bfloat16* A, const NcLinearWeight& W,
                   float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream,
                   const uint8_t* A_act_img, uint8_t* act_scratch,
                   size_t scratch_elems) {
    if (M > 6 && W.bf16 != nullptr) {
        if (nano_bf16_wmma(A, W.bf16, nullptr, C, M, W.N, W.K, scratch, scratch_elems, stream)) return;
        nc_bf16_linear_f32(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (W.qtype != NcQuantType::BF16) {
        nc_kquant_linear_f32(handle, A, A_act_img, W, C, M, scratch, act_scratch, stream, scratch_elems);
        return;
    }
    if (nano_bf16_wmma(A, W.bf16, nullptr, C, M, W.N, W.K, scratch, scratch_elems, stream)) return;
    nc_bf16_linear_f32(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
}

// ---- UP nc_kernels.cu:1392-1409 (bf16 cache of a Q8_0 linear for prompt GEMMs)
bool nc_can_cache_linear_bf16(const NcLinearWeight& W) {
    if (W.bf16 != nullptr || W.N <= 0 || W.K <= 0) return false;
    return W.raw != nullptr && W.qtype == NcQuantType::Q8_0;
}

void nc_cache_linear_bf16(const NcLinearWeight& W, __nv_bfloat16* dst_bf16, cudaStream_t stream) {
    if (!dst_bf16 || !nc_can_cache_linear_bf16(W)) return;
    const int64_t total = (int64_t)W.N * W.K;
    nc_dequant_to_bf16(W.qtype, W.raw, dst_bf16, total, stream);
}

// ---- UP nc_kernels.cu:1486-1803
// ============================================================================
// 4. GDP (Gated Delta Product, Householder-3, 192-block high-occupancy 128x8)
// ============================================================================
__global__ void k_gdp_conv1d_silu(const __nv_bfloat16* __restrict__ in,
                                  __nv_bfloat16* __restrict__ out,
                                  __nv_bfloat16* __restrict__ conv_state,
                                  const __nv_bfloat16* __restrict__ conv_w,
                                  int T, int C,
                                  __nv_bfloat16* __restrict__ conv_hist) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = nc_bf16_to_f32_dev(in[(int64_t)t * C + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (conv_hist != nullptr) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)t * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out,
                        __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream,
                        __nv_bfloat16* conv_hist) {
    k_gdp_conv1d_silu<<<(C + 255) / 256, 256, 0, stream>>>(in, out, conv_state, conv_w, T, C, conv_hist);
}
template <bool QOUT>   // false (a commit): q moves its state on, nobody reads the filtered q
__global__ void k_gdp_conv1d_silu_qkv(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w, int dq,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w, int dk,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w, int dv,
    int T, __nv_bfloat16* __restrict__ q_hist, __nv_bfloat16* __restrict__ k_hist, __nv_bfloat16* __restrict__ v_hist,
    bool ro, bool h16) {   // NANO: ro = StateMode::window_ro_save, the conv state is read, never written
    ncpdl::trigger();
    ncpdl::wait();
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    const __nv_bfloat16* in;
    __nv_bfloat16* out;
    __nv_bfloat16* conv_state;
    const __nv_bfloat16* conv_w;
    __nv_bfloat16* conv_hist;
    int c, C;
    if (g < dq) {
        in = q_in; out = q_out; conv_state = q_st; conv_w = q_w; conv_hist = q_hist; c = g; C = dq;
    } else if (g < dq + dk) {
        in = k_in; out = k_out; conv_state = k_st; conv_w = k_w; conv_hist = k_hist; c = g - dq; C = dk;
    } else if (g < dq + dk + dv) {
        in = v_in; out = v_out; conv_state = v_st; conv_w = v_w; conv_hist = v_hist; c = g - dq - dk; C = dv;
    } else {
        return;
    }

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nano_ld16(st + 0, h16);
    float s1 = nano_ld16(st + 1, h16);
    float s2 = nano_ld16(st + 2, h16);

    for (int t = 0; t < T; ++t) {
        float x = nano_ld16(in + (int64_t)t * C + c, h16);
        if (QOUT || g >= dq) {
            float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
            nano_st16(out + (int64_t)t * C + c, d_silu(y), h16);
        }
        s0 = s1; s1 = s2; s2 = x;
        if (conv_hist != nullptr) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)t * C + c) * 3;
            nano_st16(ht + 0, s0, h16);
            nano_st16(ht + 1, s1, h16);
            nano_st16(ht + 2, s2, h16);
        }
    }
    if (ro) return;   // NANO
    nano_st16(st + 0, s0, h16);
    nano_st16(st + 1, s1, h16);
    nano_st16(st + 2, s2, h16);
}

// NANO: the same convolution for a prompt chunk, kConvRows rows a block.  A row needs its three predecessors only, and those are the
// input rows themselves (the state for the first three), so the slices of T run side by side, each with 8 rows in flight, where the
// kernel above walks 4096 rows one load after another.  The same expression per value: the same bits.  Only the first slice touches
// the state: it reads it, then stores the chunk's last three rows.  Needs T >= 3 and in != out.
constexpr int kConvRows = 64;
__global__ void __launch_bounds__(256) k_nano_conv1d_silu_qkv_rows(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w, int dq,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w, int dk,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w, int dv,
    int T, bool ro, bool h16) {
    const int g = blockIdx.x * 256 + threadIdx.x;
    const __nv_bfloat16 *in, *conv_w;
    __nv_bfloat16 *out, *conv_state;
    int c, C;
    if (g < dq) {
        in = q_in; out = q_out; conv_state = q_st; conv_w = q_w; c = g; C = dq;
    } else if (g < dq + dk) {
        in = k_in; out = k_out; conv_state = k_st; conv_w = k_w; c = g - dq; C = dk;
    } else if (g < dq + dk + dv) {
        in = v_in; out = v_out; conv_state = v_st; conv_w = v_w; c = g - dq - dk; C = dv;
    } else {
        return;
    }
    const __nv_bfloat16* w = conv_w + (int64_t) c * 4;
    const float w0 = nc_bf16_to_f32_dev(w[0]), w1 = nc_bf16_to_f32_dev(w[1]), w2 = nc_bf16_to_f32_dev(w[2]), w3 = nc_bf16_to_f32_dev(w[3]);
    const int t0 = blockIdx.y * kConvRows, t1 = min(T, t0 + kConvRows);
    __nv_bfloat16* st = conv_state + (int64_t) c * 3;
    const __nv_bfloat16* col = in + c;
    float s0, s1, s2;
    if (t0 == 0) {
        s0 = nano_ld16(st + 0, h16); s1 = nano_ld16(st + 1, h16); s2 = nano_ld16(st + 2, h16);
    } else {
        s0 = nano_ld16(col + (int64_t) (t0 - 3) * C, h16);
        s1 = nano_ld16(col + (int64_t) (t0 - 2) * C, h16);
        s2 = nano_ld16(col + (int64_t) (t0 - 1) * C, h16);
    }
    for (int t = t0; t < t1; t += 8) {
        __nv_bfloat16 xb[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) xb[i] = col[(int64_t) (t + i < t1 ? t + i : t1 - 1) * C];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (t + i < t1) {
                const float x = nano_ld16(&xb[i], h16);
                const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
                nano_st16(out + (int64_t) (t + i) * C + c, d_silu(y), h16);
                s0 = s1; s1 = s2; s2 = x;
            }
        }
    }
    if (ro || t0 != 0) return;
#pragma unroll
    for (int i = 0; i < 3; ++i) nano_st16(st + i, nano_ld16(col + (int64_t) (T - 3 + i) * C, h16), h16);
}
// The two kernels above where every part has a multiple of 512 channels and nothing keeps a history: 2 neighbouring channels a thread
// (their weights and states in one load each), 512 a block, so a block belongs to one part.  ROWS: a block per kConvRows rows of T, else one
// block walks them all.  The same expression per value.
struct ConvPart { const __nv_bfloat16* in; __nv_bfloat16* out; __nv_bfloat16* st; const __nv_bfloat16* w; int C; };
template <bool ROWS, bool RO, bool H16>
__global__ void __launch_bounds__(256) k_nano_conv_pairs(ConvPart q, ConvPart k, ConvPart v, int T) {
    int c = (int)(blockIdx.x * 512u);
    ConvPart p = q;
    if (c >= q.C) { c -= q.C; p = k; if (c >= k.C) { c -= k.C; p = v; } }
    c += 2 * (int)threadIdx.x;
    const uint32_t* col = reinterpret_cast<const uint32_t*>(p.in + c);
    uint32_t* dst = p.out != nullptr ? reinterpret_cast<uint32_t*>(p.out + c) : nullptr;
    uint3* stp = reinterpret_cast<uint3*>(p.st + 3 * c);   // s0 s1 s2 of one channel, then of the next
    const uint4 wv = reinterpret_cast<const uint4*>(p.w)[c >> 1];
    const float2 a01 = nc_bf162_to_f32x2_dev(wv.x), a23 = nc_bf162_to_f32x2_dev(wv.y), b01 = nc_bf162_to_f32x2_dev(wv.z), b23 = nc_bf162_to_f32x2_dev(wv.w);
    const int row = p.C / 2;   // in pairs
    const int t0 = ROWS ? (int)blockIdx.y * kConvRows : 0, t1 = ROWS ? min(T, t0 + kConvRows) : T;
    float2 s0, s1, s2;
    if (t0 == 0) {
        const uint3 s = *stp;
        const float2 x = nano_ld162(s.x, H16), y = nano_ld162(s.y, H16), z = nano_ld162(s.z, H16);
        s0 = make_float2(x.x, y.y); s1 = make_float2(x.y, z.x); s2 = make_float2(y.x, z.y);
    } else {
        s0 = nano_ld162(col[(int64_t)(t0 - 3) * row], H16);
        s1 = nano_ld162(col[(int64_t)(t0 - 2) * row], H16);
        s2 = nano_ld162(col[(int64_t)(t0 - 1) * row], H16);
    }
    for (int t = t0; t < t1; t += 8) {
        uint32_t xb[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) if (ROWS || t + i < t1) xb[i] = col[(int64_t)(t + i < t1 ? t + i : t1 - 1) * row];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (t + i < t1) {
                const float2 x = nano_ld162(xb[i], H16);
                if (dst != nullptr) {
                    const float y0 = fmaf(s0.x, a01.x, fmaf(s1.x, a01.y, fmaf(s2.x, a23.x, x.x * a23.y)));
                    const float y1 = fmaf(s0.y, b01.x, fmaf(s1.y, b01.y, fmaf(s2.y, b23.x, x.y * b23.y)));
                    dst[(int64_t)(t + i) * row] = nano_st162(d_silu(y0), d_silu(y1), H16);
                }
                s0 = s1; s1 = s2; s2 = x;
            }
        }
    }
    if (RO || (ROWS && t0 != 0)) return;
    if (ROWS) {   // the chunk's last three rows
        s0 = nano_ld162(col[(int64_t)(T - 3) * row], H16);
        s1 = nano_ld162(col[(int64_t)(T - 2) * row], H16);
        s2 = nano_ld162(col[(int64_t)(T - 1) * row], H16);
    }
    *stp = make_uint3(nano_st162(s0.x, s1.x, H16), nano_st162(s2.x, s0.y, H16), nano_st162(s1.y, s2.y, H16));
}

int g_nano_conv_rows = [] {   // STRATA_NANO_CONV_ROWS=0: the row after row kernel for every length
    const char* e = std::getenv("STRATA_NANO_CONV_ROWS");
    return e == nullptr || e[0] != '0' ? 1 : 0;
}();
void nano_conv_rows_set(int on) { g_nano_conv_rows = on; }

void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                            const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                            const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                            int T, cudaStream_t stream,
                            __nv_bfloat16* q_hist, __nv_bfloat16* k_hist, __nv_bfloat16* v_hist, bool ro) {
    int tot = dq + dk + dv;
    const bool no_hist = q_hist == nullptr && k_hist == nullptr && v_hist == nullptr;
    const bool rows = g_nano_conv_rows && T >= 16 && q_out != nullptr && no_hist && q_in != q_out && k_in != k_out && v_in != v_out;
    if (no_hist && ((dq | dk | dv) & 511) == 0 && nano_al16(q_w, k_w, v_w) && nano_al16(q_in, q_out, q_st, k_in, k_out, k_st, v_in, v_out, v_st)) {
        const bool h = nano_act_f16();
        const auto kern = rows ? (ro ? (h ? k_nano_conv_pairs<true, true, true> : k_nano_conv_pairs<true, true, false>)
                                     : (h ? k_nano_conv_pairs<true, false, true> : k_nano_conv_pairs<true, false, false>))
                               : (ro ? (h ? k_nano_conv_pairs<false, true, true> : k_nano_conv_pairs<false, true, false>)
                                     : (h ? k_nano_conv_pairs<false, false, true> : k_nano_conv_pairs<false, false, false>));
        kern<<<dim3((unsigned) (tot / 512), rows ? (unsigned) ((T + kConvRows - 1) / kConvRows) : 1u), 256, 0, stream>>>(
            ConvPart{q_in, q_out, q_st, q_w, dq}, ConvPart{k_in, k_out, k_st, k_w, dk}, ConvPart{v_in, v_out, v_st, v_w, dv}, T);
        return;
    }
    if (rows) {
        k_nano_conv1d_silu_qkv_rows<<<dim3((unsigned) ((tot + 255) / 256), (unsigned) ((T + kConvRows - 1) / kConvRows)), 256, 0, stream>>>(
            q_in, q_out, q_st, q_w, dq, k_in, k_out, k_st, k_w, dk, v_in, v_out, v_st, v_w, dv, T, ro, nano_act_f16());
        return;
    }
    ncpdl::launch(q_out != nullptr ? k_gdp_conv1d_silu_qkv<true> : k_gdp_conv1d_silu_qkv<false>, dim3((tot + 255) / 256), dim3(256), 0, stream,
        q_in, q_out, q_st, q_w, dq,
        k_in, k_out, k_st, k_w, dk,
        v_in, v_out, v_st, v_w, dv,
        T, q_hist, k_hist, v_hist, ro, nano_act_f16());
}


// High-occupancy register-resident GDP recurrence (dv_tile=8 -> 192 blocks Nano / 320 Flash, 2x SM wave balance, ~36 regs, 0 spills!)
__global__ void k_gdp_recurrence_128x8(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, n_hh, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, n_hh, 64]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, n_hh]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, 64, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, 64]
    int T, int H, int n_hh, float decay_lower_bound,
    float* __restrict__ ssm_hist, bool neg_exp_a_prebaked, bool hh_outer, bool ro) {   // NANO: ro = state not written

    const int h       = blockIdx.x;
    const int dv_base = blockIdx.y * 8;
    const int dk      = threadIdx.x; // 0..127
    const int lane    = dk & 31;
    const int wid     = dk >> 5;     // 0..3

    __shared__ float s_red[8][4];
    __shared__ float s_norm[4];
    __shared__ float s_v[8];

    float* head_state = ssm_state + (int64_t)h * 64 * 128;
    float s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s[r] = head_state[(int64_t)(dv_base + r) * 128 + dk];
    }

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + bias_h;
        float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
        float decay_f = expf(g_log);
        #pragma unroll
        for (int r = 0; r < 8; ++r) s[r] *= decay_f;

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * n_hh + hh) * H + h)
                : ((((int64_t)t * H + h) * n_hh) + hh);
            float kv_val = nc_bf16_to_f32_dev(k[kh_idx * 128 + dk]);
            float ksq = warp_reduce_sum(kv_val * kv_val);
            if (lane == 0) s_norm[wid] = ksq;
            if (dk < 8) {
                s_v[dk] = nc_bf16_to_f32_dev(v[kh_idx * 64 + dv_base + dk]);
            }
            __syncthreads();
            float k_hat = kv_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f);

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float p = warp_reduce_sum(s[r] * k_hat);
                if (lane == 0) s_red[r][wid] = p;
            }
            __syncthreads();

            float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float kv_mem = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3];
                float delta  = (s_v[r] - kv_mem) * beta_f;
                s[r] = fmaf(delta, k_hat, s[r]);
            }
            __syncthreads();
        }

        float q_val = nc_bf16_to_f32_dev(q[((int64_t)t * H + h) * 128 + dk]);
        float qsq = warp_reduce_sum(q_val * q_val);
        if (lane == 0) s_norm[wid] = qsq;
        __syncthreads();
        float q_hat = q_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f) * q_scale;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float p = warp_reduce_sum(s[r] * q_hat);
            if (lane == 0) s_red[r][wid] = p;
        }
        __syncthreads();
        if (dk < 8) {
            float o_val = s_red[dk][0] + s_red[dk][1] + s_red[dk][2] + s_red[dk][3];
            out[((int64_t)t * H + h) * 64 + dv_base + dk] = nc_f32_to_bf16_dev(o_val);
        }
        if (ssm_hist != nullptr) {
            float* hist_h = ssm_hist + ((int64_t)t * H + h) * 64 * 128;
            #pragma unroll
            for (int r = 0; r < 8; ++r) hist_h[(int64_t)(dv_base + r) * 128 + dk] = s[r];
        }
        __syncthreads();
    }

    if (ro) return;   // NANO
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        head_state[(int64_t)(dv_base + r) * 128 + dk] = s[r];
    }
}

__device__ __forceinline__ float gdp_gate(const __nv_bfloat16* p, int64_t i, unsigned f32) {
    return (f32 & 1u) ? reinterpret_cast<const float*>(p)[i] : nc_bf16_to_f32_dev(p[i]);
}
// The GDP recurrence without a barrier or local memory: a warp owns R (2 or 4: a block has 8) of a head's dv value rows, a lane 4 consecutive
// dk elements of each.  A step's norms (three reflectors, q) and a reflector's R products are summed over the warp together, and all of a
// step's inputs are requested before the first is waited for, by the step before: its arithmetic covers their way.  FMT: the format flags as a constant, without ssm_hist; -1: f32 and ssm_hist.
constexpr int kGdpRows = 4;
/// k_gdp_o_norm_gated_warp64 of the output (FMT 7, dv 64, fewer than 16 steps) by the head's last warp.  arrived [H]: the warps that have
/// written their part, counted on from launch to launch (a head has a power of two of them), 0 at first.
struct GdpNorm { const __nv_bfloat16 *z, *w; __nv_bfloat16* out; uint32_t* arrived; float eps; };
template <bool PROMPT> __device__ uint32_t d_o_norm_pair(float2 xv, float2 zv, float2 wv, int lane, float eps, bool h16);
template <int R, int FMT, bool OUT, bool NORM = false>   // OUT false (a commit): the state only, neither q nor out is touched
__global__ void __launch_bounds__(256 / R) k_gdp_recurrence_warp128x8(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, 3, 128] or [T, 3, H, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, 3, dv] or [T, 3, H, dv]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, 3] or [T, 3, H]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, dv, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, dv]
    int T, int H, int dv, float decay_lower_bound,
    float* __restrict__ ssm_hist, bool neg_exp_a_prebaked, bool hh_outer, bool ro, unsigned f32, GdpNorm nm) {   // NANO: ro = state not written; f32: 1 = decay / beta are F32, 2 = out is F32, 4 = q / k / v are fp16
    constexpr int HH = 3, SH = lanes::tshift<4>(), SR = lanes::tshift<R>();
    const unsigned fmt = FMT >= 0 ? (unsigned) FMT : f32;
    const bool h16 = (fmt & 4u) != 0;
    const int h    = blockIdx.x;
    const int lane = threadIdx.x & 31;   // 0..31: each lane owns 4 consecutive dk elems
    const int dv0  = blockIdx.y * 8 + (threadIdx.x >> 5) * R;

    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (int64_t)h * dv * 128);
    float4 s[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) s[r] = head_state4[(int64_t)(dv0 + r) * 32 + lane];

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);
    const int64_t kh0 = hh_outer ? h : (int64_t)h * HH, kh_step = hh_outer ? H : 1;   // k, v, beta: a step's reflectors

    float d_next;
    uint2 xb[HH + 1];   // a step's vectors: reflectors 0 .. 2, then q
    uint32_t vb_next[HH][R / 2];
    float b_next[HH];
    auto request = [&](int t) {   // step t's inputs
        d_next = gdp_gate(decay_raw, (int64_t)t * H + h, fmt);
        #pragma unroll
        for (int hh = 0; hh < HH; ++hh) {
            const int64_t kh_idx = (int64_t)t * HH * H + kh0 + hh * kh_step;
            xb[hh] = reinterpret_cast<const uint2*>(k + kh_idx * 128)[lane];
            b_next[hh] = gdp_gate(beta_raw, kh_idx, fmt);
            const uint32_t* vp = reinterpret_cast<const uint32_t*>(v + kh_idx * dv + dv0);
            #pragma unroll
            for (int r = 0; r < R / 2; ++r) vb_next[hh][r] = vp[r];
        }
        if constexpr (OUT) xb[HH] = reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128)[lane];
    };
    if (T > 0) request(0);
    for (int t = 0; t < T; ++t) {
        const float d_raw = d_next;
        uint32_t vb[HH][R / 2];
        float b_raw[HH];
        float4 x[HH + 1];
        #pragma unroll
        for (int hh = 0; hh < HH; ++hh) {
            b_raw[hh] = b_next[hh];
            #pragma unroll
            for (int r = 0; r < R / 2; ++r) vb[hh][r] = vb_next[hh][r];
        }
        #pragma unroll
        for (int hh = 0; hh < HH + (OUT ? 1 : 0); ++hh) {
            const float2 x01 = nano_ld162(xb[hh].x, h16), x23 = nano_ld162(xb[hh].y, h16);
            x[hh] = make_float4(x01.x, x01.y, x23.x, x23.y);
        }
        if (t + 1 < T) request(t + 1);

        const float d_in = d_raw + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
        #pragma unroll
        for (int r = 0; r < R; ++r) { s[r].x *= decay_f; s[r].y *= decay_f; s[r].z *= decay_f; s[r].w *= decay_f; }

        float nsq[HH + 1];
        nsq[HH] = 0.0f;
        #pragma unroll
        for (int hh = 0; hh < HH + (OUT ? 1 : 0); ++hh)
            nsq[hh] = x[hh].x * x[hh].x + x[hh].y * x[hh].y + x[hh].z * x[hh].z + x[hh].w * x[hh].w;
        const float inv = rsqrtf(lanes::tsum<4>(nsq, lane) + 1e-6f);   // vector lane >> SH's

        #pragma unroll
        for (int hh = 0; hh < HH; ++hh) {
            const float kinv = lanes::lane_read(inv, hh << SH);
            const float kx = x[hh].x * kinv, ky = x[hh].y * kinv, kz = x[hh].z * kinv, kw = x[hh].w * kinv;
            float kv[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) kv[r] = s[r].x * kx + s[r].y * ky + s[r].z * kz + s[r].w * kw;
            const float kvs = lanes::tsum<R>(kv, lane);
            const float beta_f = d_sigmoid(b_raw[hh]);
            #pragma unroll
            for (int r = 0; r < R; r += 2) {
                const float2 vf = nano_ld162(vb[hh][r >> 1], h16);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float d = ((i ? vf.y : vf.x) - lanes::lane_read(kvs, (r + i) << SR)) * beta_f;
                    float4& y = s[r + i];
                    y.x = fmaf(d, kx, y.x); y.y = fmaf(d, ky, y.y); y.z = fmaf(d, kz, y.z); y.w = fmaf(d, kw, y.w);
                }
            }
        }

        if constexpr (OUT) {
            const float qinv = lanes::lane_read(inv, HH << SH) * q_scale;
            const float qx = x[HH].x * qinv, qy = x[HH].y * qinv, qz = x[HH].z * qinv, qw = x[HH].w * qinv;
            float o[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) o[r] = s[r].x * qx + s[r].y * qy + s[r].z * qz + s[r].w * qw;
            const float ov = lanes::tsum<R>(o, lane);
            if ((lane & ((1 << SR) - 1)) == 0) {
                const int64_t at = ((int64_t)t * H + h) * dv + dv0 + (lane >> SR);
                if (fmt & 2u) reinterpret_cast<float*>(out)[at] = ov;
                else out[at] = nc_f32_to_bf16_dev(ov);
            }
        }
        if (FMT < 0 && ssm_hist != nullptr) {
            float4* hist4 = reinterpret_cast<float4*>(ssm_hist + ((int64_t)t * H + h) * dv * 128);
            #pragma unroll
            for (int r = 0; r < R; ++r) hist4[(int64_t)(dv0 + r) * 32 + lane] = s[r];
        }
    }

    if constexpr (NORM) {   // a window: the state is not written
        constexpr int DV = 64, WARPS = DV / R, AHEAD = 4;
        const float2 wv = nc_bf162_to_f32x2_dev(reinterpret_cast<const uint32_t*>(nm.w + (int64_t)h * DV)[lane]);   // on its way with the last outputs
        __threadfence();   // this warp's outputs, then its arrival
        uint32_t before = 0;
        if (lane == 0) before = atomicAdd(&nm.arrived[h], 1u);
        if ((lanes::lane_read(before, 0) & (WARPS - 1)) != WARPS - 1) return;
        __threadfence();   // the others' outputs
        for (int t0 = 0; t0 < T; t0 += AHEAD) {
            float2 xv[AHEAD];
            uint32_t zb[AHEAD];
            #pragma unroll
            for (int u = 0; u < AHEAD; ++u) {
                if (t0 + u >= T) break;
                const int64_t base = ((int64_t)(t0 + u) * H + h) * DV;
                xv[u] = reinterpret_cast<const float2*>(reinterpret_cast<const float*>(out) + base)[lane];
                zb[u] = reinterpret_cast<const uint32_t*>(nm.z + base)[lane];
            }
            #pragma unroll
            for (int u = 0; u < AHEAD; ++u) {
                if (t0 + u >= T) break;
                const int64_t base = ((int64_t)(t0 + u) * H + h) * DV;
                reinterpret_cast<uint32_t*>(nm.out + base)[lane] = d_o_norm_pair<false>(xv[u], nano_ld162(zb[u], h16), wv, lane, nm.eps, h16);
            }
        }
        return;
    }
    if (ro) return;   // NANO
    #pragma unroll
    for (int r = 0; r < R; ++r) head_state4[(int64_t)(dv0 + r) * 32 + lane] = s[r];
}
int g_nano_gdp_rows = kGdpRows;
void nano_gdp_rows_set(int rows) { g_nano_gdp_rows = rows == 2 || rows == 4 ? rows : kGdpRows; }

void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, cudaStream_t stream,
                       float* ssm_hist, bool neg_exp_a_prebaked, bool hh_outer, bool ro, unsigned f32) {
    if (nano_act_f16()) f32 |= 4u;   // q, k, v
    dim3 grid(n_heads, dv / 8);
    const bool aligned =
        ((((uintptr_t)ssm_state | (ssm_hist ? (uintptr_t)ssm_hist : 0u)) & 15u) == 0u) &&
        ((((uintptr_t)q | (uintptr_t)k) & 7u) == 0u) &&
        ((((uintptr_t)v | (uintptr_t)out) & 3u) == 0u);
    if (dk == 128 && (dv & 7) == 0 && n_hh == 3 && aligned) {
        auto go = [&]<int R>(std::integral_constant<int, R>) {   // the formats of a window and of its commit (f32_mid.hpp) as constants
            ncpdl::launch(out == nullptr ? (ssm_hist == nullptr && (f32 & 5u) == 5u ? k_gdp_recurrence_warp128x8<R, 5, false> : k_gdp_recurrence_warp128x8<R, -1, false>)
                                         : (ssm_hist == nullptr && f32 == 7u ? k_gdp_recurrence_warp128x8<R, 7, true> : k_gdp_recurrence_warp128x8<R, -1, true>),
                grid, dim3(256 / R), 0, stream, q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, dv,
                decay_lower_bound, ssm_hist, neg_exp_a_prebaked, hh_outer, ro, f32, GdpNorm{});
        };
        if (g_nano_gdp_rows == 2) go(std::integral_constant<int, 2>{});
        else go(std::integral_constant<int, 4>{});
        return;
    }
    if (f32 || out == nullptr || dk != 128 || dv != 64) { std::fprintf(stderr, "[nano] FATAL: this GDP shape, F32 gates and a commit need the aligned kernel\n"); std::abort(); }
    k_gdp_recurrence_128x8<<<grid, 128, 0, stream>>>(
        q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, n_hh,
        decay_lower_bound, ssm_hist, neg_exp_a_prebaked, hh_outer, ro);
}

bool nano_gdp_recurrence_norm(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, const float* decay, const float* beta,
                              const float* neg_exp_a, const float* dt_bias, float* ssm_state, float* o, const __nv_bfloat16* z, const __nv_bfloat16* w,
                              __nv_bfloat16* out, uint32_t* arrived, int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, float eps,
                              cudaStream_t stream) {
    if (!nano_act_f16() || T < 1 || T >= 16 || dk != 128 || dv != 64 || n_hh != 3 || arrived == nullptr || ((uintptr_t)ssm_state & 15u) != 0u ||
        (((uintptr_t)q | (uintptr_t)k | (uintptr_t)o) & 7u) != 0u || (((uintptr_t)v | (uintptr_t)z | (uintptr_t)w | (uintptr_t)out) & 3u) != 0u)
        return false;
    ncpdl::launch(k_gdp_recurrence_warp128x8<kGdpRows, 7, true, true>, dim3(n_heads, dv / 8), dim3(256 / kGdpRows), 0, stream, q, k, v,
        reinterpret_cast<const __nv_bfloat16*>(decay), reinterpret_cast<const __nv_bfloat16*>(beta), neg_exp_a, dt_bias, ssm_state,
        reinterpret_cast<__nv_bfloat16*>(o), T, n_heads, dv, decay_lower_bound, (float*) nullptr, true, true, true, 7u, GdpNorm{z, w, out, arrived, eps});
    return true;
}

// ---- UP nc_kernels.cu:1804-2371

// ============================================================================
// Exact FP32 WY Chunked Prefill for Householder-3 Gated Delta Product (C=32)
// Exact algebraic identity in FP32 across all SMs (sm_75..sm_120a), zero divergence.
// ============================================================================
struct alignas(128) GdpWyBlock {
    float qk[128][128];
    float gram[128][96];
    float rhs[96][192];
    float wu[128][192];
    float r[160][96];
    float y[160][64];
    float beta[96];
    float g[32];
    float total;
};

__device__ __forceinline__ float4 d_gdp_wy_norm4(const __nv_bfloat16* x, int lane, bool h16) {
    const uint2 p = reinterpret_cast<const uint2*>(x)[lane];
    const float2 lo = nano_ld162(p.x, h16), hi = nano_ld162(p.y, h16);
    float4 a = make_float4(lo.x, lo.y, hi.x, hi.y);
    float sq = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    sq = warp_reduce_sum(sq);
    float inv = rsqrtf(sq + 1e-6f);
    return make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
}

// LIVE: the block's call: heads x reflectors inside, -exp(a) stored, F32 gates, fp16 q / k / v.
template <bool LIVE>
__global__ void __launch_bounds__(128) k_gdp_wy_prepare(const __nv_bfloat16* __restrict__ q,
                                 const __nv_bfloat16* __restrict__ k,
                                 const __nv_bfloat16* __restrict__ v,
                                 const __nv_bfloat16* __restrict__ decay_raw,
                                 const __nv_bfloat16* __restrict__ beta_raw,
                                 const float* __restrict__ A_log,
                                 const float* __restrict__ dt_bias,
                                 GdpWyBlock* __restrict__ blocks,
                                 int T, int H, float decay_lower_bound,
                                 bool neg_exp_a_prebaked, bool hh_outer, unsigned f32, bool h16) {
    if constexpr (LIVE) { neg_exp_a_prebaked = hh_outer = h16 = true; f32 = 1u; }
    const int b = blockIdx.y;
    const int h = b % H;
    const int t0 = (b / H) * 32;
    const int i = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int l = threadIdx.x & 31;
    const int t = t0 + (i < 96 ? (i / 3) : (i - 96));
    const int th = t * H + h;
    GdpWyBlock& z = blocks[b];

    float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < T) {
        if (i < 96) {
            const int u = i % 3;
            const int64_t kh_idx = hh_outer ? (((int64_t)t * 3 + u) * H + h)
                                            : ((((int64_t)t * H + h) * 3) + u);
            x = d_gdp_wy_norm4(k + kh_idx * 128, l, h16);
        } else {
            float4 qn = d_gdp_wy_norm4(q + (int64_t)th * 128, l, h16);
            const float qs = rsqrtf(128.0f);
            x = make_float4(qn.x * qs, qn.y * qs, qn.z * qs, qn.w * qs);
        }
    }
    reinterpret_cast<float4*>(z.qk[i])[l] = x;

    if (i < 96) {
        const int u = i % 3;
        const int64_t kh_idx = hh_outer ? (((int64_t)t * 3 + u) * H + h)
                                        : ((((int64_t)t * H + h) * 3) + u);
        if (l == 0) {
            z.beta[i] = (t < T) ? d_sigmoid(gdp_gate(beta_raw, kh_idx, f32)) : 0.0f;
            if (u == 0) {
                if (t < T) {
                    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
                    const float d_in = gdp_gate(decay_raw, (int64_t)t * H + h, f32) + dt_bias[h];
                    z.g[i / 3] = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
                } else {
                    z.g[i / 3] = 1.0f;
                }
            }
        }
        reinterpret_cast<float2*>(&z.rhs[i][128])[l] =
            (t < T) ? nano_ld162(reinterpret_cast<const uint32_t*>(v + kh_idx * 64)[l], h16) : make_float2(0.0f, 0.0f);
    }
}

// Both factors are lower triangular.  M >= 8: the products that are exact zeros for a whole wave are left out (the same sums for a
// finite L, up to the sign of a zero), a row's 4 values in one load.
template <int M>
__device__ __forceinline__ void d_gdp_wy_invert(float (&L)[96][100]) {
    constexpr int bottom = (M == 64) ? 32 : M;
    constexpr int items = ((96 + 2 * M - 1) / (2 * M)) * M * bottom;
    constexpr int count = (items + 255) / 256;
    float v[count];
    #pragma unroll
    for (int phase = 0; phase < 2; ++phase) {
        #pragma unroll
        for (int j = 0; j < count; ++j) {
            const int id = j * 256 + threadIdx.x;
            const int base = (id / (M * bottom)) * (2 * M);
            const int row = base + M + (id / M) % bottom;
            const int col = base + (id % M);
            float x = 0.0f;
            if (row < 96) {
                if constexpr (M >= 8) {
                    const int k0 = phase ? 0 : (id % M) & ~31;                         // columns below a wave's first: zeros
                    const int k1 = phase ? ((id / M) % bottom | 3) + 1 : M;            // rows above its last: zeros
                    const int p0 = base + (phase ? M : 0);
                    #pragma unroll 1
                    for (int kk = k0; kk < k1; kk += 4) {
                        const float4 l = *reinterpret_cast<const float4*>(&L[row][p0 + kk]);
                        x = fmaf(l.x, L[p0 + kk][col], x);
                        x = fmaf(l.y, L[p0 + kk + 1][col], x);
                        x = fmaf(l.z, L[p0 + kk + 2][col], x);
                        x = fmaf(l.w, L[p0 + kk + 3][col], x);
                    }
                } else {
                    #pragma unroll
                    for (int kk = 0; kk < (phase ? bottom : M); ++kk) {
                        const int p = base + (phase ? M : 0) + kk;
                        x = fmaf(L[row][p], L[p][col], x);
                    }
                }
            }
            v[j] = phase ? -x : x;
        }
        lanes::lds_barrier();
        #pragma unroll
        for (int j = 0; j < count; ++j) {
            const int id = j * 256 + threadIdx.x;
            const int base = (id / (M * bottom)) * (2 * M);
            const int row = base + M + (id / M) % bottom;
            const int col = base + (id % M);
            if (row < 96) L[row][col] = v[j];
        }
        lanes::lds_barrier();
    }
}

__global__ void k_gdp_wy_factor(GdpWyBlock* __restrict__ blocks) {
    GdpWyBlock& z = blocks[blockIdx.x];
    __shared__ __align__(16) float L[96][100];
    __shared__ float g[32][33];
    const int id = threadIdx.x;
    if (id < 32) {
        float f = 1.0f;
        for (int j = id; j >= 0; --j) {
            g[id][j + 1] = f;
            f *= z.g[j];
        }
        g[id][0] = f;
    }
    lanes::lds_barrier();
    for (int p = id; p < 96 * 24; p += 256) {
        const int i = p / 24, j0 = p % 24 * 4;
        const float bi = z.beta[i];
        float v[4];
        *reinterpret_cast<float4*>(v) = *reinterpret_cast<const float4*>(&z.gram[i][j0]);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int j = j0 + q;
            v[q] = (j == i) ? 1.0f : ((j < i) ? (bi * v[q] * g[i / 3][j / 3 + 1]) : 0.0f);
        }
        *reinterpret_cast<float4*>(&L[i][j0]) = *reinterpret_cast<const float4*>(v);
    }
    lanes::lds_barrier();
    d_gdp_wy_invert<1>(L);
    d_gdp_wy_invert<2>(L);
    d_gdp_wy_invert<4>(L);
    d_gdp_wy_invert<8>(L);
    d_gdp_wy_invert<16>(L);
    d_gdp_wy_invert<32>(L);
    d_gdp_wy_invert<64>(L);
    for (int p = id; p < 96 * 24; p += 256) {
        const int i = p / 24, j = p % 24 * 4;
        const float4 l = *reinterpret_cast<const float4*>(&L[i][j]), be = *reinterpret_cast<const float4*>(&z.beta[j]);
        *reinterpret_cast<float4*>(&z.gram[i][j]) = make_float4(l.x * be.x, l.y * be.y, l.z * be.z, l.w * be.w);
    }
    for (int p = id; p < 96 * 32; p += 256) {
        const int i = p / 32, j = p % 32 * 4;
        const float4 kk = *reinterpret_cast<const float4*>(&z.qk[i][j]);
        const float g0 = -g[i / 3][0], g1 = g[31][i / 3 + 1];
        *reinterpret_cast<float4*>(&z.rhs[i][j]) = make_float4(g0 * kk.x, g0 * kk.y, g0 * kk.z, g0 * kk.w);
        z.r[32 + j][i] = g1 * kk.x;
        z.r[33 + j][i] = g1 * kk.y;
        z.r[34 + j][i] = g1 * kk.z;
        z.r[35 + j][i] = g1 * kk.w;
    }
    for (int p = id; p < 32 * 24; p += 256) {
        const int i = p / 24, j0 = p % 24 * 4;
        float v[4];
        *reinterpret_cast<float4*>(v) = *reinterpret_cast<const float4*>(&z.gram[96 + i][j0]);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int j3 = (j0 + q) / 3;
            v[q] = j3 <= i ? g[i][j3 + 1] * v[q] : 0.0f;
        }
        *reinterpret_cast<float4*>(&z.r[i][j0]) = *reinterpret_cast<const float4*>(v);
    }
    if (id == 0) z.total = g[31][0];
    for (int p = id; p < 32 * 48; p += 256) {
        const int i = p / 48, j = p % 48 * 4;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (j < 128) {
            const float4 kk = *reinterpret_cast<const float4*>(&z.qk[96 + i][j]);
            const float g0 = g[i][0];
            v = make_float4(g0 * kk.x, g0 * kk.y, g0 * kk.z, g0 * kk.w);
        }
        *reinterpret_cast<float4*>(&z.wu[96 + i][j]) = v;
    }
}

// the prompt's SSM output: bf16, or F32 (o32)
__device__ __forceinline__ void wy_put(__nv_bfloat16* out, int64_t i, float v, bool o32) {
    if (o32) reinterpret_cast<float*>(out)[i] = v;
    else out[i] = nc_f32_to_bf16_dev(v);
}
__global__ void k_gdp_wy_store(float* __restrict__ ssm_state,
                               __nv_bfloat16* __restrict__ out,
                               const GdpWyBlock* __restrict__ blocks,
                               int T, int H, int start, bool o32) {
    const int h = blockIdx.y;
    const GdpWyBlock& z = blocks[h];
    for (int p = blockIdx.x * 256 + threadIdx.x; p < 160 * 64; p += gridDim.x * 256) {
        const int i = p / 64, j = p % 64;
        const float y = z.y[i][j];
        if (i < 32) {
            if (start + i < T) {
                wy_put(out, ((int64_t)(start + i) * H + h) * 64 + j, y + z.wu[96 + i][128 + j], o32);
            }
        } else {
            const int64_t idx = ((int64_t)h * 64 + j) * 128 + (i - 32);
            ssm_state[idx] = fmaf(z.total, ssm_state[idx], y);
        }
    }
}

// sp-pp-trunk: the sequential part of the WY prefill for all chunks of a call in ONE kernel (it was 2 batched cuBLAS SGEMMs + k_gdp_wy_store per 32-token chunk:
// 3 launches x 64 chunks per layer, 2.3 of 3.8 ms per GDP layer on a 4090). The value columns j of one head are independent in both products, so a block
// owns JW of the 64 columns of one head and keeps its state slice S[JW][128] in shared memory for the whole call. Per chunk (same algebra as the GEMM pair):
//   U[m][j] = wu[m][128 + j] + sum_i wu[m][i] * S[j][i]                (m < 128; rows >= 96 start from 0: the query rows' old-state part)
//   y[i][j] = sum_{k<96} r[i][k] * U[k][j]                             (i < 160)
//   out[start + i][h][j] = bf16(y[i][j] + U[96 + i][j])   (i < 32);    S[j][i - 32] = total * S[j][i - 32] + y[i][j]   (i >= 32)
// FP32 throughout; only the order of the sums differs from the cuBLAS path.
__device__ __forceinline__ void wy_reduce8(float (&v)[8], int lane) {
    // 8 values per lane, summed over the 32 lanes; afterwards lane l (any l with the same bits 4..2) holds value index ((l>>4)&1)*4 + ((l>>3)&1)*2 + ((l>>2)&1)
    v[0] = lanes::tsum<8>(v, lane);
}

template <int JW, int NW>
__global__ void __launch_bounds__(NW * 32) k_gdp_wy_seq(float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
                                                        const GdpWyBlock* __restrict__ blocks, int nchunks, int T, int H, bool o32) {
    static_assert(JW % 8 == 0, "JW");
    constexpr int NG = JW / 8, NT = NW * 32, RA = 128 / NW, RB = 160 / NW, BTA = RA < 8 ? RA : 8, BTB = 5;
    static_assert(RA % BTA == 0 && RB % BTB == 0, "batch");
    __shared__ __align__(16) float S_s[JW][128];
    __shared__ __align__(16) float U_s[JW][128];
    const int h = blockIdx.y, jb = blockIdx.x * JW;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int jj_l = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);  // the value index this lane holds after wy_reduce8
    const bool writer = (lane & 3) == 0;
    for (int p = threadIdx.x; p < JW * 128; p += NT) S_s[p / 128][p % 128] = ssm_state[((int64_t)h * 64 + jb + p / 128) * 128 + (p % 128)];
    __syncthreads();
    for (int c = 0; c < nchunks; ++c) {
        const GdpWyBlock& z = blocks[(int64_t)c * H + h];
        // ---- U ---- (rows in batches so the row loads are in flight together)
        #pragma unroll 1
        for (int mb = 0; mb < RA / BTA; ++mb) {
            float4 wv[BTA];
            float base[BTA][NG];
            #pragma unroll
            for (int u = 0; u < BTA; ++u) {
                const int m = warp + NW * (mb * BTA + u);
                wv[u] = *reinterpret_cast<const float4*>(&z.wu[m][lane * 4]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) base[u][g] = z.wu[m][128 + jb + g * 8 + jj_l];
            }
            #pragma unroll
            for (int u = 0; u < BTA; ++u) {
                const int m = warp + NW * (mb * BTA + u);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    float a[8];
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const float4 s4 = *reinterpret_cast<const float4*>(&S_s[g * 8 + q][lane * 4]);
                        a[q] = fmaf(wv[u].w, s4.w, fmaf(wv[u].z, s4.z, fmaf(wv[u].y, s4.y, wv[u].x * s4.x)));
                    }
                    wy_reduce8(a, lane);
                    if (writer) U_s[g * 8 + jj_l][m] = a[0] + base[u][g];
                }
            }
        }
        __syncthreads();
        // ---- y, outputs, state ----
        const float total = z.total;
        #pragma unroll 1
        for (int ib = 0; ib < RB / BTB; ++ib) {
            float rr[BTB][3];
            #pragma unroll
            for (int u = 0; u < BTB; ++u) {
                const int i = warp + NW * (ib * BTB + u);
                rr[u][0] = z.r[i][lane];
                rr[u][1] = z.r[i][lane + 32];
                rr[u][2] = z.r[i][lane + 64];
            }
            #pragma unroll
            for (int u = 0; u < BTB; ++u) {
                const int i = warp + NW * (ib * BTB + u);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    float a[8];
                    #pragma unroll
                    for (int q = 0; q < 8; ++q)
                        a[q] = fmaf(rr[u][2], U_s[g * 8 + q][lane + 64], fmaf(rr[u][1], U_s[g * 8 + q][lane + 32], rr[u][0] * U_s[g * 8 + q][lane]));
                    wy_reduce8(a, lane);
                    if (writer) {
                        const int jl = g * 8 + jj_l;
                        if (i < 32) {
                            const int t = c * 32 + i;
                            if (t < T) wy_put(out, ((int64_t)t * H + h) * 64 + jb + jl, a[0] + U_s[jl][96 + i], o32);
                        } else {
                            S_s[jl][i - 32] = fmaf(total, S_s[jl][i - 32], a[0]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    for (int p = threadIdx.x; p < JW * 128; p += NT) ssm_state[((int64_t)h * 64 + jb + p / 128) * 128 + (p % 128)] = S_s[p / 128][p % 128];
}

// v2 of the above: no cross-lane reductions. A thread owns (row, 4 columns j) and walks the K dimension with float4 loads of the row (the 4 state / U
// vectors come from shared memory): 16 FMA per 1 global + 4 shared float4 loads, no shuffles. 8 columns per block, 320 threads.
template <bool o32>
__global__ void __launch_bounds__(320) k_gdp_wy_seq2(float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
                                                     const GdpWyBlock* __restrict__ blocks, int nchunks, int T, int H) {
    constexpr int JW = 8, LD = 132;
    __shared__ __align__(16) float S_s[JW][LD];
    __shared__ __align__(16) float U_s[JW][LD];
    const int h = blockIdx.y, jb = blockIdx.x * JW;
    const int tid = threadIdx.x;
    const int row = tid >> 1, jg = tid & 1;
    float4* state = reinterpret_cast<float4*>(ssm_state + ((int64_t)h * 64 + jb) * 128);
    if (tid < JW * 32) *reinterpret_cast<float4*>(&S_s[tid >> 5][(tid & 31) * 4]) = state[tid];
    lanes::lds_barrier();
    for (int c = 0; c < nchunks; ++c) {
        const GdpWyBlock& z = blocks[(int64_t)c * H + h];
        if (tid < 256) {  // U[m][4jg..4jg+3], m = row
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            const float4* wr = reinterpret_cast<const float4*>(&z.wu[row][0]);
            #pragma unroll 8
            for (int i4 = 0; i4 < 32; ++i4) {
                const float4 w = wr[i4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 s4 = *reinterpret_cast<const float4*>(&S_s[4 * jg + q][i4 * 4]);
                    acc[q] = fmaf(w.w, s4.w, fmaf(w.z, s4.z, fmaf(w.y, s4.y, fmaf(w.x, s4.x, acc[q]))));
                }
            }
            const float4 bs = *reinterpret_cast<const float4*>(&z.wu[row][128 + jb + 4 * jg]);
            U_s[4 * jg + 0][row] = acc[0] + bs.x;
            U_s[4 * jg + 1][row] = acc[1] + bs.y;
            U_s[4 * jg + 2][row] = acc[2] + bs.z;
            U_s[4 * jg + 3][row] = acc[3] + bs.w;
        }
        lanes::lds_barrier();
        {  // y[row][4jg..4jg+3], row < 160
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            const float4* rr = reinterpret_cast<const float4*>(&z.r[row][0]);
            const int k4_end = row < 16 ? 16 : 24;   // r[row][k] is zero from k = 3 row + 3 on
            #pragma unroll 8
            for (int k4 = 0; k4 < k4_end; ++k4) {
                const float4 r = rr[k4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 u4 = *reinterpret_cast<const float4*>(&U_s[4 * jg + q][k4 * 4]);
                    acc[q] = fmaf(r.w, u4.w, fmaf(r.z, u4.z, fmaf(r.y, u4.y, fmaf(r.x, u4.x, acc[q]))));
                }
            }
            if (row < 32) {
                const int t = c * 32 + row;
                if (t < T) {
                    if (o32) {
                        *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + ((int64_t)t * H + h) * 64 + jb + 4 * jg) =
                            make_float4(acc[0] + U_s[4 * jg + 0][96 + row], acc[1] + U_s[4 * jg + 1][96 + row], acc[2] + U_s[4 * jg + 2][96 + row], acc[3] + U_s[4 * jg + 3][96 + row]);
                    } else {
                    __nv_bfloat16* op = out + ((int64_t)t * H + h) * 64 + jb + 4 * jg;
                    __nv_bfloat162 o0, o1;
                    o0.x = nc_f32_to_bf16_dev(acc[0] + U_s[4 * jg + 0][96 + row]);
                    o0.y = nc_f32_to_bf16_dev(acc[1] + U_s[4 * jg + 1][96 + row]);
                    o1.x = nc_f32_to_bf16_dev(acc[2] + U_s[4 * jg + 2][96 + row]);
                    o1.y = nc_f32_to_bf16_dev(acc[3] + U_s[4 * jg + 3][96 + row]);
                    reinterpret_cast<__nv_bfloat162*>(op)[0] = o0;
                    reinterpret_cast<__nv_bfloat162*>(op)[1] = o1;
                    }
                }
            } else {
                const float total = z.total;
                #pragma unroll
                for (int q = 0; q < 4; ++q) S_s[4 * jg + q][row - 32] = fmaf(total, S_s[4 * jg + q][row - 32], acc[q]);
            }
        }
        lanes::lds_barrier();
    }
    if (tid < JW * 32) state[tid] = *reinterpret_cast<const float4*>(&S_s[tid >> 5][(tid & 31) * 4]);
}

size_t nc_gdp_wy_workspace_bytes(int max_sub_T, int n_heads) {
    const int chunks = (max_sub_T + 31) / 32;
    return (size_t)chunks * (size_t)n_heads * sizeof(GdpWyBlock);
}

bool nc_gdp_wy_prefill(cublasHandle_t cublas, void* workspace, size_t workspace_bytes,
                       const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, float decay_lower_bound, cudaStream_t stream,
                       bool neg_exp_a_prebaked, bool hh_outer, unsigned f32) {
    if (!workspace || T <= 0 || n_heads <= 0) return false;
    const size_t per_chunk_bytes = (size_t)n_heads * sizeof(GdpWyBlock);
    const int max_chunks = (int)(workspace_bytes / per_chunk_bytes);
    if (max_chunks < 1) return false;
    const int max_sub_T = max_chunks * 32;

    if (cublas != nullptr) cublasSetStream(cublas, stream);   // null: nothing below uses it (nano_blas_wanted)
    constexpr long long stride = (long long)(sizeof(GdpWyBlock) / sizeof(float));
    const float one = 1.0f, zero = 0.0f;
    auto mm_blas = [&](int M, int N, int K, const float* A, int lda, const float* Bp, int ldb,
                       float* C, int ldc, int batch, bool tr, bool add, bool state) -> cublasStatus_t {
        return cublasSgemmStridedBatched(
            cublas, tr ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
            N, M, K, &one,
            Bp, ldb, state ? 8192LL : stride,
            A, lda, stride,
            add ? &one : &zero,
            C, ldc, stride, batch);
    };
    // WP11: C[m][n] (+)= sum_k A[m][k] * op(B)(k, n) per block (the column-major call above, read row-major), no hipBLAS.
    // STRATA_NANO_F32_BLAS=1 keeps hipBLAS; STRATA_NANO_WY_CHECK=1 runs both on the first calls and prints the difference.
    auto mm = [&](int M, int N, int K, const float* A, int lda, const float* Bp, int ldb,
                  float* C, int ldc, int batch, bool tr, bool add, bool state, bool lower = false) -> cublasStatus_t {
        if (nano_f32_blas_env('w')) return mm_blas(M, N, K, A, lda, Bp, ldb, C, ldc, batch, tr, add, state);
        static int nchk = 0;
        if (nano_wy_check() && !add && nchk < 12) {
            ++nchk;
            const size_t n_el = (size_t) (batch - 1) * (size_t) stride + (size_t) M * ldc;
            float* ref = nullptr;
            cudaMalloc(&ref, n_el * 4);
            cudaMemcpyAsync(ref, C, n_el * 4, cudaMemcpyDeviceToDevice, stream);
            const cublasStatus_t bs = mm_blas(M, N, K, A, lda, Bp, ldb, ref, ldc, batch, tr, add, state);
            nano_f32_gemm<float>(A, lda, stride, Bp, ldb, state ? 8192LL : stride, tr, C, ldc, stride, M, N, K, add, batch, stream);
            cudaStreamSynchronize(stream);
            std::vector<float> a(n_el), b(n_el);
            cudaMemcpy(a.data(), C, n_el * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), ref, n_el * 4, cudaMemcpyDeviceToHost);
            double md = 0, mx = 0;
            for (int z = 0; z < batch; ++z)
                for (int m = 0; m < M; ++m)
                    for (int n = 0; n < N; ++n) {
                        const size_t i = (size_t) z * stride + (size_t) m * ldc + n;
                        md = std::max(md, (double) std::fabs(a[i] - b[i]));
                        mx = std::max(mx, (double) std::fabs(b[i]));
                    }
            std::fprintf(stderr, "[nano wy-check] M%d N%d K%d batch %d: max|own - hipBLAS| %.3e (max|C| %.3e) blas %d\n", M, N, K, batch, md, mx, (int) bs);
            cudaFree(ref);
            return CUBLAS_STATUS_SUCCESS;
        }
        if (!nano_f32_gemm_rt(A, lda, stride, Bp, ldb, state ? 8192LL : stride, tr, C, ldc, stride, M, N, K, add, lower, batch, stream))
            nano_f32_gemm<float>(A, lda, stride, Bp, ldb, state ? 8192LL : stride, tr, C, ldc, stride, M, N, K, add, batch, stream);
        return cudaPeekAtLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS : (cublasStatus_t) 1;
    };

    GdpWyBlock* blocks = static_cast<GdpWyBlock*>(workspace);
    for (int t_off = 0; t_off < T; t_off += max_sub_T) {
        const int sub_T = (T - t_off < max_sub_T) ? (T - t_off) : max_sub_T;
        const int count = ((sub_T + 31) / 32) * n_heads;
        const __nv_bfloat16* q_sub = q + (int64_t)t_off * n_heads * 128;
        const __nv_bfloat16* k_sub = k + (int64_t)t_off * 3 * n_heads * 128;
        const __nv_bfloat16* v_sub = v + (int64_t)t_off * 3 * n_heads * 64;
        const __nv_bfloat16* d_sub = decay_raw + (int64_t)t_off * n_heads * ((f32 & 1u) ? 2 : 1);   // f32: 1 the gates are F32, 2 the output is
        const __nv_bfloat16* b_sub = beta_raw + (int64_t)t_off * 3 * n_heads * ((f32 & 1u) ? 2 : 1);
        __nv_bfloat16* o_sub = out + (int64_t)t_off * n_heads * 64 * ((f32 & 2u) ? 2 : 1);
        const bool o32 = (f32 & 2u) != 0;

        static const bool wyprof = std::getenv("NCX_WY_PROF") != nullptr;
        static cudaEvent_t pe[6];
        static double pacc[5] = {0, 0, 0, 0, 0};
        static int pcalls = 0;
        if (wyprof) { if (!pe[0]) for (auto& e : pe) cudaEventCreate(&e); cudaEventRecord(pe[0], stream); }
        nc_stamp(70, stream);
        const bool live = neg_exp_a_prebaked && hh_outer && (f32 & 1u) != 0 && nano_act_f16();
        const auto prepare = live ? k_gdp_wy_prepare<true> : k_gdp_wy_prepare<false>;
        prepare<<<dim3(32, count), 128, 0, stream>>>(
            q_sub, k_sub, v_sub, d_sub, b_sub, A_log, dt_bias, blocks,
            sub_T, n_heads, decay_lower_bound, neg_exp_a_prebaked, hh_outer, f32, nano_act_f16());
        if (wyprof) cudaEventRecord(pe[1], stream);

        nc_stamp(71, stream);
        GdpWyBlock* z = blocks;
        if (mm(128, 96, 128, &z->qk[0][0], 128, &z->qk[0][0], 128, &z->gram[0][0], 96, count, true, false, false) != CUBLAS_STATUS_SUCCESS)
            return false;
        if (wyprof) cudaEventRecord(pe[2], stream);
        nc_stamp(72, stream);
        k_gdp_wy_factor<<<count, 256, 0, stream>>>(z);
        nc_stamp(73, stream);
        if (wyprof) cudaEventRecord(pe[3], stream);
        if (mm(96, 192, 96, &z->gram[0][0], 96, &z->rhs[0][0], 192, &z->wu[0][0], 192, count, false, false, false, true) != CUBLAS_STATUS_SUCCESS)
            return false;

        if (wyprof) cudaEventRecord(pe[4], stream);
        // sp-pp-trunk: NCX_WY_SEQ=0 = the per-chunk cuBLAS pair + store; default = one persistent kernel (k_gdp_wy_seq). NCX_WY_CHECK=1 runs both and prints the difference.
        static const int seq_mode = std::getenv("NCX_WY_SEQ") ? std::atoi(std::getenv("NCX_WY_SEQ")) : 1;
        static const int seq_jw = std::getenv("NCX_WY_JW") ? std::atoi(std::getenv("NCX_WY_JW")) : 8;
        static const int seq_nw = std::getenv("NCX_WY_NW") ? std::atoi(std::getenv("NCX_WY_NW")) : 16;
        static const int seq_v2 = std::getenv("NCX_WY_V2") ? std::atoi(std::getenv("NCX_WY_V2")) : 1;
        static const bool seq_check_env = std::getenv("NCX_WY_CHECK") != nullptr;
        const bool seq_check = seq_check_env && !o32;
        const int nch = (sub_T + 31) / 32;
        auto launch_seq = [&](float* st_ptr, __nv_bfloat16* o_ptr) {
            if (seq_v2) { (o32 ? k_gdp_wy_seq2<true> : k_gdp_wy_seq2<false>)<<<dim3(8, n_heads), 320, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads); return; }
            if (seq_jw == 16) {
                if (seq_nw == 16) k_gdp_wy_seq<16, 16><<<dim3(4, n_heads), 512, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads, o32);
                else k_gdp_wy_seq<16, 8><<<dim3(4, n_heads), 256, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads, o32);
            } else {
                if (seq_nw == 16) k_gdp_wy_seq<8, 16><<<dim3(8, n_heads), 512, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads, o32);
                else k_gdp_wy_seq<8, 8><<<dim3(8, n_heads), 256, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads, o32);
            }
        };
        float* chk_state = nullptr;
        __nv_bfloat16* chk_out = nullptr;
        const size_t st_elems = (size_t)n_heads * 64 * 128, out_elems = (size_t)sub_T * n_heads * 64;
        if (seq_check) {
            cudaMalloc(&chk_state, st_elems * 4);
            cudaMalloc(&chk_out, out_elems * 2);
            cudaMemcpyAsync(chk_state, ssm_state, st_elems * 4, cudaMemcpyDeviceToDevice, stream);
            launch_seq(chk_state, chk_out);
        }
        nc_stamp(74, stream);
        if (seq_mode && !seq_check) {
            launch_seq(ssm_state, o_sub);
            nc_stamp(75, stream);
        } else
        for (int start = 0; start < sub_T; start += 32, z += n_heads) {
            if (mm(128, 64, 128, &z->wu[0][0], 192, ssm_state, 128, &z->wu[0][0] + 128, 192, n_heads, true, true, true) != CUBLAS_STATUS_SUCCESS)
                return false;
            if (mm(160, 64, 96, &z->r[0][0], 96, &z->wu[0][0] + 128, 192, &z->y[0][0], 64, n_heads, false, false, false) != CUBLAS_STATUS_SUCCESS)
                return false;
            k_gdp_wy_store<<<dim3(40, n_heads), 256, 0, stream>>>(ssm_state, o_sub, z, sub_T, n_heads, start, o32);
        }
        if (seq_check) {
            cudaStreamSynchronize(stream);
            std::vector<float> a(st_elems), b(st_elems);
            std::vector<__nv_bfloat16> oa(out_elems), ob(out_elems);
            cudaMemcpy(a.data(), chk_state, st_elems * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), ssm_state, st_elems * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(oa.data(), chk_out, out_elems * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(ob.data(), o_sub, out_elems * 2, cudaMemcpyDeviceToHost);
            double ds = 0, ss = 0, d_o = 0, so = 0;
            for (size_t i = 0; i < st_elems; ++i) { ds = std::max(ds, (double)std::fabs(a[i] - b[i])); ss = std::max(ss, (double)std::fabs(b[i])); }
            for (size_t i = 0; i < out_elems; ++i) {
                const float x = __bfloat162float(oa[i]), y2 = __bfloat162float(ob[i]);
                d_o = std::max(d_o, (double)std::fabs(x - y2));
                so = std::max(so, (double)std::fabs(y2));
            }
            static int ncheck = 0;
            if (ncheck++ < 40) std::fprintf(stderr, "[wycheck] T=%d state maxdiff %.3e (max|S| %.3e) out maxdiff %.3e (max|o| %.3e)\n", sub_T, ds, ss, d_o, so);
            cudaFree(chk_state);
            cudaFree(chk_out);
        }
        if (wyprof) {
            cudaEventRecord(pe[5], stream);
            cudaEventSynchronize(pe[5]);
            float t[5];
            cudaEventElapsedTime(&t[0], pe[0], pe[1]);   // prepare
            cudaEventElapsedTime(&t[1], pe[1], pe[2]);   // gram gemm
            cudaEventElapsedTime(&t[2], pe[2], pe[3]);   // factor
            cudaEventElapsedTime(&t[3], pe[3], pe[4]);   // wu gemm
            cudaEventElapsedTime(&t[4], pe[4], pe[5]);   // sequential loop
            for (int i = 0; i < 5; ++i) pacc[i] += t[i];
            if (++pcalls % 28 == 0) {
                std::fprintf(stderr, "[wyprof] T=%d calls=%d ms/call: prepare %.3f gram %.3f factor %.3f wu %.3f loop %.3f\n", sub_T, pcalls, pacc[0] / 28, pacc[1] / 28, pacc[2] / 28, pacc[3] / 28, pacc[4] / 28);
                for (double& x : pacc) x = 0;
            }
        }
    }
    return true;
}

__global__ void k_gdp_o_norm_gated(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ z,
                                   const __nv_bfloat16* __restrict__ w,
                                   __nv_bfloat16* __restrict__ out,
                                   int n_heads, int dv, float eps,
                                   uint8_t* __restrict__ out_act_q8, int K_tot, size_t cs, size_t dsz, bool x32, bool h16) {
    ncpdl::trigger();
    ncpdl::wait();
    int th  = blockIdx.x;
    int t   = th / n_heads;
    int h   = th % n_heads;
    int tid = threadIdx.x; // 0..63

    __shared__ float s_w[2];
    int64_t idx = (int64_t)th * dv + tid;
    float g = (x32 ? reinterpret_cast<const float*>(x)[idx] : nc_bf16_to_f32_dev(x[idx])) * d_silu(nano_ld16(z + idx, h16));
    float sq = warp_reduce_sum(g * g);
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    lanes::lds_barrier();
    float inv_rms = rsqrtf((s_w[0] + s_w[1]) / (float)dv + eps);
    float wt = nc_bf16_to_f32_dev(w[(int64_t)h * dv + tid]);
    nano_st16(out + idx, g * inv_rms * wt, h16);
    if (out_act_q8 != nullptr) {
        const int col = h * dv + tid;
        d_store_q8_block_32x1(nano_ld16(out + idx, h16), col >> 5, tid & 31,
                              out_act_q8 + (size_t)t * cs, K_tot, dsz);
    }
}

// k_gdp_o_norm_gated's order of the sum of 64 squares (wave w adds the values 32 w ..: first each to the one 16 on, then 8, 4, 2, 1) from
// one wave a head, lane l holding the values 2 l and 2 l + 1: the lanes 0 .. 15 add the first 32, the others the rest.
__device__ __forceinline__ float d_o_norm_sum(float g0, float g1, int lane) {
#pragma clang fp contract(off)
    const float p0 = lanes::lane_xor<8>(g0), p1 = lanes::lane_xor<8>(g1);
    const bool lo = (lane & 8) == 0;   // the sum's first operand is the lower value: a fused square onto the upper one's rounded square
    const float a0 = lo ? g0 : p0, b0 = lo ? p0 : g0, a1 = lo ? g1 : p1, b1 = lo ? p1 : g1;
    const float v0 = lanes::lane_sum<4>(fmaf(a0, a0, b0 * b0)), v1 = lanes::lane_sum<4>(fmaf(a1, a1, b1 * b1));
    const float half = v0 + v1;
    return half + lanes::lane_xor<16>(half);
}
// one lane's two gated and normed values
template <bool PROMPT>
__device__ __forceinline__ uint32_t d_o_norm_pair(float2 xv, float2 zv, float2 wv, int lane, float eps, bool h16) {
    const float g0 = xv.x * d_silu(zv.x);
    const float g1 = xv.y * d_silu(zv.y);
    const float sq = PROMPT ? warp_reduce_sum(g0 * g0 + g1 * g1) : d_o_norm_sum(g0, g1, lane);
    const float inv_rms = rsqrtf(sq * (1.0f / 64.0f) + eps);
    return nano_st162(g0 * inv_rms * wv.x, g1 * inv_rms * wv.y, h16);
}
// One wave a head, no barrier, no local memory (dv == 64).  PROMPT: the sum in the order of the pairs (T >= 16), else d_o_norm_sum's.
// LIVE: F32 x, fp16 z and out, kLiveOHeads heads as constants.
constexpr int kLiveOHeads = 24;
template <bool PROMPT, bool LIVE>
__global__ void __launch_bounds__(128) k_gdp_o_norm_gated_warp64(const __nv_bfloat16* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ z,
                                          const __nv_bfloat16* __restrict__ w,
                                          __nv_bfloat16* __restrict__ out,
                                          int total_heads, int n_heads, float eps, bool x32, bool h16) {
    if constexpr (LIVE) { n_heads = kLiveOHeads; x32 = h16 = true; }
    const int th = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (th >= total_heads) return;
    const int h = th % n_heads;
    const int lane = threadIdx.x & 31;
    const int64_t base = (int64_t)th * 64;
    const int64_t wbase = (int64_t)h * 64;
    const float2 xv = x32 ? reinterpret_cast<const float2*>(reinterpret_cast<const float*>(x) + base)[lane] : nc_bf162_to_f32x2_dev(reinterpret_cast<const uint32_t*>(x + base)[lane]);
    const float2 zv = nano_ld162(reinterpret_cast<const uint32_t*>(z + base)[lane], h16);
    const float2 wv = nc_bf162_to_f32x2_dev(reinterpret_cast<const uint32_t*>(w + wbase)[lane]);
    reinterpret_cast<uint32_t*>(out + base)[lane] = d_o_norm_pair<PROMPT>(xv, zv, wv, lane, eps, h16);
}

void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream,
                         uint8_t* out_act_q8, bool x32) {
    const int K_tot = n_heads * head_v_dim;
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (head_v_dim & 31) == 0);
    if (!fuse_q8 && head_v_dim == 64 &&
        ((((uintptr_t)x | (uintptr_t)z | (uintptr_t)w | (uintptr_t)out) & 3u) == 0u)) {
        const int total_heads = T * n_heads;
        const bool live = n_heads == kLiveOHeads && x32 && nano_act_f16();
        const auto k = T >= 16 ? (live ? k_gdp_o_norm_gated_warp64<true, true> : k_gdp_o_norm_gated_warp64<true, false>)
                               : (live ? k_gdp_o_norm_gated_warp64<false, true> : k_gdp_o_norm_gated_warp64<false, false>);
        k<<<(total_heads + 3) / 4, 128, 0, stream>>>(
            x, z, w, out, total_heads, n_heads, eps, x32, nano_act_f16());
        return;
    }
    ncpdl::launch(k_gdp_o_norm_gated, dim3(T * n_heads), dim3(head_v_dim), 0, stream,
        x, z, w, out, n_heads, head_v_dim, eps,
        fuse_q8 ? out_act_q8 : nullptr, K_tot,
        fuse_q8 ? nc_act_img_col_bytes(K_tot) : 0, fuse_q8 ? nc_act_img_dsz(K_tot) : 0, x32, nano_act_f16());
}

// ---- UP nc_kernels.cu:2531-3598
// ============================================================================
// 5. DSA Lightning Indexer + Sparse/Full MQA Attention (NoPE, KV=1, D=256)
// ============================================================================
__global__ void k_kv_cache_append(const __nv_bfloat16* __restrict__ k,
                                  const __nv_bfloat16* __restrict__ v,
                                  __nv_bfloat16* __restrict__ k_cache,
                                  __nv_bfloat16* __restrict__ v_cache,
                                  int pos_start, int T, int D, const int32_t* __restrict__ pos_d) {
    if (pos_d) pos_start = pos_d[0];   // NANO: device position (captured windows)
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    int64_t dst = (int64_t)(pos_start + t) * D + d;
    k_cache[dst] = k[idx];
    v_cache[dst] = v[idx];
}

__global__ void k_kv_cache_append_q8_0(const __nv_bfloat16* __restrict__ k,
                                        const __nv_bfloat16* __restrict__ v,
                                        uint8_t* __restrict__ k_cache,
                                        uint8_t* __restrict__ v_cache,
                                        int pos_start, int T, int D) {
    const int64_t b = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_tok = D >> 5;
    const int64_t total_blocks = (int64_t)T * blocks_per_tok;
    if (b >= total_blocks) return;

    const int lane = threadIdx.x & 31;
    const int t    = (int)(b / blocks_per_tok);
    const int blk  = (int)(b % blocks_per_tok);
    const int64_t src_idx = (int64_t)t * D + blk * 32 + lane;
    const int64_t dst_off = (int64_t)(pos_start + t) * (blocks_per_tok * 34) + blk * 34;

    auto quant_one = [&](const __nv_bfloat16* src, uint8_t* cache) {
        const float xf = nc_bf16_to_f32_dev(src[src_idx]);
        float amax = fabsf(xf);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float d  = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(xf * id);
        q = max(-127, min(127, q));
        uint8_t* dst = cache + dst_off;
        if (lane == 0) {
            *reinterpret_cast<uint16_t*>(dst) = __half_as_ushort(__float2half(d));
        }
        dst[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
    };

    quant_one(k, k_cache);
    quant_one(v, v_cache);
}

__global__ void k_kv_cache_append_q4_0(const __nv_bfloat16* __restrict__ k,
                                        const __nv_bfloat16* __restrict__ v,
                                        uint8_t* __restrict__ k_cache,
                                        uint8_t* __restrict__ v_cache,
                                        int pos_start, int T, int D) {
    const int64_t b = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_tok = D >> 5;
    const int64_t total_blocks = (int64_t)T * blocks_per_tok;
    if (b >= total_blocks) return;

    const int lane = threadIdx.x & 31;
    const int t    = (int)(b / blocks_per_tok);
    const int blk  = (int)(b % blocks_per_tok);
    const int64_t src_idx = (int64_t)t * D + blk * 32 + lane;
    const int64_t dst_off = (int64_t)(pos_start + t) * (blocks_per_tok * 18) + blk * 18;

    auto quant_one = [&](const __nv_bfloat16* src, uint8_t* cache) {
        const float xf = nc_bf16_to_f32_dev(src[src_idx]);
        float vmax = xf;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o = __shfl_xor_sync(0xffffffffu, vmax, off);
            if (fabsf(o) > fabsf(vmax) || (fabsf(o) == fabsf(vmax) && o > vmax)) vmax = o;
        }
        const float d  = vmax * (-0.125f);
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        int xi = __float2int_rn(xf * id + 8.0f);
        xi = max(0, min(15, xi));
        const int xi_hi = __shfl_down_sync(0xffffffffu, xi, 16);
        uint8_t* dst = cache + dst_off;
        if (lane == 0) {
            *reinterpret_cast<uint16_t*>(dst) = __half_as_ushort(__float2half(d));
        }
        if (lane < 16) {
            dst[2 + lane] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
        }
    };

    quant_one(k, k_cache);
    quant_one(v, v_cache);
}

// rows of 16-byte aligned bf16 / fp16 values into their caches at row pos_start (pos_d: the device's), 8 values a thread; b may be null
__global__ void __launch_bounds__(256) k_rows_append16(const uint4* __restrict__ a, uint4* __restrict__ a_cache, const uint4* __restrict__ b,
                                                       uint4* __restrict__ b_cache, int pos_start, int row_u4, int n_u4, const int32_t* __restrict__ pos_d) {
    const int i = (int)(blockIdx.x * 256u + threadIdx.x);
    if (i >= n_u4) return;
    const int64_t at = (int64_t)(pos_d ? pos_d[0] : pos_start) * row_u4 + i;
    a_cache[at] = a[i];
    if (b) b_cache[at] = b[i];
}
static bool rows_append16(const __nv_bfloat16* a, void* a_cache, const __nv_bfloat16* b, void* b_cache, int pos_start, int T, int D, const int32_t* pos_d,
                          cudaStream_t st) {
    const int64_t n = (int64_t)T * D / 8;
    if ((D & 7) != 0 || n > (1 << 30) || !nano_al16(a, static_cast<const __nv_bfloat16*>(a_cache), b, static_cast<const __nv_bfloat16*>(b_cache))) return false;
    k_rows_append16<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(reinterpret_cast<const uint4*>(a), static_cast<uint4*>(a_cache),
        reinterpret_cast<const uint4*>(b), static_cast<uint4*>(b_cache), pos_start, D / 8, (int)n, pos_d);
    return true;
}

void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                        void* k_cache, void* v_cache,
                        int pos_start, int T, int head_dim, cudaStream_t stream,
                        NcKvType kv_type, const int32_t* pos_d) {
    if (T <= 0) return;
    if (kv_type == NcKvType::BF16) {
        if (rows_append16(k, k_cache, v, v_cache, pos_start, T, head_dim, pos_d, stream)) return;
        int64_t total = (int64_t)T * head_dim;
        k_kv_cache_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            k, v, static_cast<__nv_bfloat16*>(k_cache), static_cast<__nv_bfloat16*>(v_cache),
            pos_start, T, head_dim, pos_d);
    } else if (kv_type == NcKvType::Q8_0) {
        int64_t total_blocks = (int64_t)T * (head_dim >> 5);
        k_kv_cache_append_q8_0<<<(int)((total_blocks + 7) / 8), 256, 0, stream>>>(
            k, v, static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
            pos_start, T, head_dim);
    } else {
        int64_t total_blocks = (int64_t)T * (head_dim >> 5);
        k_kv_cache_append_q4_0<<<(int)((total_blocks + 7) / 8), 256, 0, stream>>>(
            k, v, static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
            pos_start, T, head_dim);
    }
}

// NANO KV streaming (the 8 main DSA layers, kv_stream.hpp): QSA's kv_append rule for one cell a page.  Each row goes to
// the host copy always (unless `host_k` is null: the prompt path copies its rows there by DMA after this, as QSA's
// STRATA_KV_HOST_DMA=1), to the prompt's staging pool when one is given (identity layout, what the prompt's attention
// reads), and to the cell's VRAM slot only when the cell is resident (page_table >= 0) - so a slot never holds a stale
// row and nothing needs invalidating after a rejected draft.  16-byte stores (one thread per 8 values of K and of V);
// the values are the bf16 rows k_kv_cache_append writes, unchanged.
template <int ROW>   // row_u4 as a constant (0: any)
__global__ void __launch_bounds__(256) k_kv_cache_append_stream(const uint4* __restrict__ k, const uint4* __restrict__ v, uint4* host_k, uint4* host_v,
                                         uint4* stage_k, uint4* stage_v, uint4* slot_k, uint4* slot_v,
                                         const int32_t* __restrict__ page_table, int pos_start, int T, int row_u4,
                                         const int32_t* __restrict__ pos_d) {
    if constexpr (ROW != 0) row_u4 = ROW;
    if (pos_d) pos_start = pos_d[0];
    const unsigned idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= (unsigned)T * (unsigned)row_u4) return;
    const int t = (int)(idx / (unsigned)row_u4), c = (int)(idx % (unsigned)row_u4);
    const int64_t pos = pos_start + t;
    const uint4 kk = k[idx], vv = v[idx];
    const int64_t at = pos * row_u4 + c;
    if (host_k) { host_k[at] = kk; host_v[at] = vv; }
    if (stage_k) { stage_k[at] = kk; stage_v[at] = vv; }
    const int sl = page_table[pos];
    if (sl >= 0) { slot_k[(int64_t)sl * row_u4 + c] = kk; slot_v[(int64_t)sl * row_u4 + c] = vv; }
}

void nano_kv_append_stream(const __nv_bfloat16* k, const __nv_bfloat16* v, void* host_k, void* host_v, void* stage_k,
                           void* stage_v, void* slot_k, void* slot_v, const int32_t* page_table, int pos_start, int T,
                           int head_dim, cudaStream_t stream, const int32_t* pos_d) {
    if (T <= 0) return;
    const int row_u4 = head_dim * 2 / 16;
    const int64_t total = (int64_t)T * row_u4;
    const auto kern = row_u4 == 32 ? k_kv_cache_append_stream<32> : k_kv_cache_append_stream<0>;
    kern<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(k), reinterpret_cast<const uint4*>(v), static_cast<uint4*>(host_k),
        static_cast<uint4*>(host_v), static_cast<uint4*>(stage_k), static_cast<uint4*>(stage_v), static_cast<uint4*>(slot_k),
        static_cast<uint4*>(slot_v), page_table, pos_start, T, row_u4, pos_d);
}

__global__ void k_idx_k_cache_append(const __nv_bfloat16* __restrict__ k_idx,
                                     __nv_bfloat16* __restrict__ idx_k_cache,
                                     int pos_start, int T, int D, const int32_t* __restrict__ pos_d) {
    if (pos_d) pos_start = pos_d[0];   // NANO
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    idx_k_cache[(int64_t)(pos_start + t) * D + d] = k_idx[idx];
}

void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, __nv_bfloat16* idx_k_cache,
                           int pos_start, int T, int idx_dim, cudaStream_t stream, const int32_t* pos_d) {
    if (rows_append16(k_idx, idx_k_cache, nullptr, nullptr, pos_start, T, idx_dim, pos_d, stream)) return;
    int64_t total = (int64_t)T * idx_dim;
    k_idx_k_cache_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        k_idx, idx_k_cache, pos_start, T, idx_dim, pos_d);
}

// NANO: a decode window's launches between the input product and the selection, one block a job (256 threads): block 0 appends the K/V
// rows (k_kv_cache_append_stream; page_table null: the cache holds every cell), blocks 1 .. T the LayerNorm of the indexer keys straight
// into their cache, blocks T + 1 .. 2 T the LayerNorm of the indexer's query input.  They read the product and x only and write apart.
// The LayerNorm is k_layernorm_bf16's (d_layernorm_row).  f16: K, V, the key's input and its cache hold fp16.
struct NanoLn { const __nv_bfloat16 *in, *w, *b; __nv_bfloat16* out; int H; bool in16, out16; };
template <bool LIVE>
__global__ void __launch_bounds__(256) k_nano_dsa_window_pre(const uint4* __restrict__ k, const uint4* __restrict__ v, uint4* host_k, uint4* host_v,
                                                             uint4* slot_k, uint4* slot_v, const int32_t* __restrict__ page_table, NanoLn ik, NanoLn x,
                                                             const int32_t* __restrict__ pos_d, int T, float eps) {
    if constexpr (LIVE) { x.H = kLiveH; ik.in16 = ik.out16 = x.in16 = x.out16 = true; }
    const int tid = threadIdx.x, pos = pos_d[0];
    if (blockIdx.x == 0) {
        if (tid >= T * 32) return;
        const int t = tid >> 5, c = tid & 31;
        const uint4 kk = k[tid], vv = v[tid];
        const int64_t at = (int64_t) (pos + t) * 32 + c;
        if (host_k) { host_k[at] = kk; host_v[at] = vv; }
        const int sl = page_table ? page_table[pos + t] : pos + t;
        if (sl >= 0) { slot_k[(int64_t) sl * 32 + c] = kk; slot_v[(int64_t) sl * 32 + c] = vv; }
        return;
    }
    __shared__ float s[16];
    const int job = blockIdx.x - 1;
    if (job < T) d_layernorm_row<128>(ik.in + (int64_t) job * 128, ik.w, ik.b, ik.out + (int64_t) (pos + job) * 128, 128, eps, ik.in16, ik.out16, s);
    else d_layernorm_row<LIVE ? kLiveH : 0>(x.in + (int64_t) (job - T) * x.H, x.w, x.b, x.out + (int64_t) (job - T) * x.H, x.H, eps, x.in16, x.out16, s);
}
void nano_dsa_window_pre(const __nv_bfloat16* k, const __nv_bfloat16* v, void* host_k, void* host_v, void* slot_k, void* slot_v,
                         const int32_t* page_table, const __nv_bfloat16* ik, const __nv_bfloat16* ikw, const __nv_bfloat16* ikb,
                         __nv_bfloat16* idx_k_cache, const __nv_bfloat16* x, const __nv_bfloat16* xw, const __nv_bfloat16* xb,
                         __nv_bfloat16* qin, const int32_t* pos_d, int T, int H, float eps, bool f16, cudaStream_t st, int queries) {
    const NanoLn a{ik, ikw, ikb, idx_k_cache, 128, f16, f16}, b{x, xw, xb, qin, H, nano_act_f16(), nano_act_f16()};
    const auto kern = H == kLiveH && f16 && nano_act_f16() ? k_nano_dsa_window_pre<true> : k_nano_dsa_window_pre<false>;
    kern<<<(unsigned) (1 + T + (queries < 0 ? T : queries)), 256, 0, st>>>(reinterpret_cast<const uint4*>(k), reinterpret_cast<const uint4*>(v), static_cast<uint4*>(host_k),
        static_cast<uint4*>(host_v), static_cast<uint4*>(slot_k), static_cast<uint4*>(slot_v), page_table, a, b, pos_d, T, eps);
}
// The same for a prompt, a block a token: its K/V row to the host copy, the staging pool and its slot (each if given; page_table null: the
// slot of a cell is the cell), its indexer key's LayerNorm straight into the cache.
template <bool F16>
__global__ void __launch_bounds__(128) k_nano_dsa_prompt_pre(const uint4* __restrict__ k, const uint4* __restrict__ v, uint4* host_k, uint4* host_v,
                                                             uint4* stage_k, uint4* stage_v, uint4* slot_k, uint4* slot_v,
                                                             const int32_t* __restrict__ page_table, const __nv_bfloat16* __restrict__ ik,
                                                             const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b,
                                                             __nv_bfloat16* __restrict__ idx_k_cache, int pos_start, float eps) {
    const int t = blockIdx.x, pos = pos_start + t, c = threadIdx.x;
    if (c < 32) {
        const uint4 kk = k[(int64_t) t * 32 + c], vv = v[(int64_t) t * 32 + c];
        const int64_t at = (int64_t) pos * 32 + c;
        if (host_k) { host_k[at] = kk; host_v[at] = vv; }
        if (stage_k) { stage_k[at] = kk; stage_v[at] = vv; }
        const int sl = page_table ? page_table[pos] : pos;
        if (sl >= 0) { slot_k[(int64_t) sl * 32 + c] = kk; slot_v[(int64_t) sl * 32 + c] = vv; }
    }
    __shared__ float s[16];
    d_layernorm_row<128, 128>(ik + (int64_t) t * 128, w, b, idx_k_cache + (int64_t) pos * 128, 128, eps, F16, F16, s);
}
void nano_dsa_prompt_pre(const __nv_bfloat16* k, const __nv_bfloat16* v, void* host_k, void* host_v, void* stage_k, void* stage_v, void* slot_k,
                         void* slot_v, const int32_t* page_table, const __nv_bfloat16* ik, const __nv_bfloat16* ikw, const __nv_bfloat16* ikb,
                         __nv_bfloat16* idx_k_cache, int pos_start, int T, float eps, bool f16, cudaStream_t st) {
    if (T <= 0) return;
    const auto kern = f16 ? k_nano_dsa_prompt_pre<true> : k_nano_dsa_prompt_pre<false>;
    kern<<<(unsigned) T, 128, 0, st>>>(reinterpret_cast<const uint4*>(k), reinterpret_cast<const uint4*>(v), static_cast<uint4*>(host_k),
        static_cast<uint4*>(host_v), static_cast<uint4*>(stage_k), static_cast<uint4*>(stage_v), static_cast<uint4*>(slot_k),
        static_cast<uint4*>(slot_v), page_table, ik, ikw, ikb, idx_k_cache, pos_start, eps);
}

// Vectorized 128-bit LDG.E.128 DSA Lightning Indexer scorer (8 keys/block, shared Q_idx, ~850 GB/s at 256K!)
__global__ void __launch_bounds__(128, 4)
k_dsa_indexer_scores_vec(const __nv_bfloat16* __restrict__ q_idx,
                         const __nv_bfloat16* __restrict__ w_idx,
                         const __nv_bfloat16* __restrict__ idx_k_cache,
                         float* __restrict__ scores,
                         int pos_start, int score_stride, int idx_heads, float w_scale,
                         const int32_t* __restrict__ pos_d) {
    if (pos_d) {   // NANO: device position; the grid covers the capacity, blocks past the last query's keys leave
        pos_start = pos_d[0];
        if ((int)blockIdx.x * 8 > pos_start + (int)gridDim.y - 1) return;
    }
    const int t = blockIdx.y;
    const int q_pos = pos_start + t;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;     // 0..7 (8 keys per 128-thread block)
    const int slane = tid & 15;  // 0..15 (16 lanes x 8 BF16s = 128 dims)

    __shared__ uint4 s_q[8][16];
    __shared__ float s_w[8];

    const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;
    const int nq_vecs = idx_heads * 16;
    if (tid < nq_vecs) {
        const int h = tid >> 4;
        const int v = tid & 15;
        s_q[h][v] = __ldg(reinterpret_cast<const uint4*>(q_tok + (int64_t)h * 128) + v);
    }
    if (tid < idx_heads) {
        s_w[tid] = nc_bf16_to_f32_dev(w_tok[tid]) * w_scale;
    }
    __syncthreads();

    const int j = blockIdx.x * 8 + hw;
    const bool valid = (j <= q_pos);
    const uint4 kb = valid
        ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)j * 128) + slane)
        : make_uint4(0u, 0u, 0u, 0u);
    const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
    const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
    const float2 k45 = nc_bf162_to_f32x2_dev(kb.z);
    const float2 k67 = nc_bf162_to_f32x2_dev(kb.w);

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const uint4 qb = s_q[h][slane];
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
        const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
        const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
        float dot = q01.x * k01.x + q01.y * k01.y
                  + q23.x * k23.x + q23.y * k23.y
                  + q45.x * k45.x + q45.y * k45.y
                  + q67.x * k67.x + q67.y * k67.y;
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (slane == 0) {
            total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
    }
    if (valid && slane == 0) {
        scores[(int64_t)t * score_stride + j] = total;
    }
}

// Tensor Core (sm_80+/sm_89/sm_120a) DSA Lightning Indexer prefill scorer:
// 32 query tokens x 32 keys per CTA (64 threads = 2 warps), 32x less K-cache DRAM traffic + BF16 WMMA TC.
__global__ void __launch_bounds__(64, 8)
k_dsa_indexer_scores_tc(const __nv_bfloat16* __restrict__ q_idx,
                        const __nv_bfloat16* __restrict__ w_idx,
                        const __nv_bfloat16* __restrict__ idx_k_cache,
                        float* __restrict__ scores,
                        int pos_start, int T, int score_stride, int idx_heads, float w_scale) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int j0  = blockIdx.x * 32;
    const int t0  = blockIdx.y * 32;
    const int tid = threadIdx.x;       // 0..63
    const int wid = tid >> 5;          // 0..1 (16 query tokens each)
    const int tc  = min(32, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc  = min(32, (pos_start + t0 + tc) - j0);

    __shared__ __nv_bfloat16 s_Q[32][128];
    __shared__ __nv_bfloat16 s_K[32][128];
    __shared__ float s_W[32][8];
    __shared__ float s_dot[32][32];
    __shared__ float s_tot[32][32];

    for (int idx = tid; idx < 32 * 32; idx += 64) {
        s_tot[idx >> 5][idx & 31] = 0.0f;
    }
    if (tid < 32) {
        for (int h = 0; h < idx_heads; ++h) {
            s_W[tid][h] = (tid < tc)
                ? (nc_bf16_to_f32_dev(__ldg(w_idx + (int64_t)(t0 + tid) * idx_heads + h)) * w_scale)
                : 0.0f;
        }
    }

    // Load K[j0..j0+31][0..127] once into s_K (32 * 16 uint4s = 512 uint4s -> 8 uint4s/thread)
    for (int idx = tid; idx < 512; idx += 64) {
        const int jr = idx >> 4;       // 0..31
        const int kc = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(&s_K[jr][kc]) = (jr < jc)
            ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)(j0 + jr) * 128 + kc))
            : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    for (int h = 0; h < idx_heads; ++h) {
        for (int idx = tid; idx < 512; idx += 64) {
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&s_Q[qr][kc]) = (qr < tc)
                ? __ldg(reinterpret_cast<const uint4*>(
                      q_idx + ((int64_t)(t0 + qr) * idx_heads + h) * 128 + kc))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c0, c1;
        nvcuda::wmma::fill_fragment(c0, 0.0f);
        nvcuda::wmma::fill_fragment(c1, 0.0f);
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a,  &s_Q[wid * 16][k0], 128);
            nvcuda::wmma::load_matrix_sync(b0, &s_K[0][k0],  128);
            nvcuda::wmma::load_matrix_sync(b1, &s_K[16][k0], 128);
            nvcuda::wmma::mma_sync(c0, a, b0, c0);
            nvcuda::wmma::mma_sync(c1, a, b1, c1);
        }
        nvcuda::wmma::store_matrix_sync(&s_dot[wid * 16][0],  c0, 32, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(&s_dot[wid * 16][16], c1, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < 32 * 32; idx += 64) {
            const int qr = idx >> 5;
            const int jr = idx & 31;
            s_tot[qr][jr] = fmaf(s_W[qr][h], fmaxf(0.0f, s_dot[qr][jr]), s_tot[qr][jr]);
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 32 * 32; idx += 64) {
        const int qr = idx >> 5;
        const int jr = idx & 31;
        if (qr < tc && (j0 + jr) <= (pos_start + t0 + qr)) {
            scores[(int64_t)(t0 + qr) * score_stride + (j0 + jr)] = s_tot[qr][jr];
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
    (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale;
#endif
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// NANO: index-ordered top-k emission.  One 256-thread block walks keys [j0, j1) in index order and writes
// dst[out_base + k] for the k-th selected key, where a key is selected if it is above `thresh`, or equal to it and among
// the first `eq_take` equal keys of the whole row (eq_before = equal keys in earlier blocks).  Two block-wide prefix
// sums per 256-key chunk; no atomics, so order and set are the same every run.
__device__ __forceinline__ uint32_t nano_block_excl_scan256(uint32_t v, uint32_t* s_scan, uint32_t& total) {
    const int tid = threadIdx.x;
    s_scan[tid] = v;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
        __syncthreads();
        s_scan[tid] += add;
        __syncthreads();
    }
    const uint32_t incl = s_scan[tid];
    total = s_scan[255];
    __syncthreads();
    return incl - v;
}

__device__ void nano_emit_ordered(const float* __restrict__ s_row, int j0, int j1, uint32_t thresh, uint32_t eq_take,
                                  uint32_t eq_before, uint32_t out_base, int32_t* __restrict__ dst) {
    __shared__ uint32_t s_scan[256];
    const int tid = threadIdx.x;
    uint32_t eq_run = eq_before, out_run = out_base;
    for (int c = j0; c < j1; c += 256) {
        const int j = c + tid;
        uint32_t key = 0;
        if (j < j1) key = float_to_ordered_u32(s_row[j]);
        const uint32_t is_gt = (j < j1 && key > thresh) ? 1u : 0u;
        const uint32_t is_eq = (j < j1 && key == thresh) ? 1u : 0u;
        uint32_t eq_tot = 0, sel_tot = 0;
        const uint32_t eq_rank = eq_run + nano_block_excl_scan256(is_eq, s_scan, eq_tot);
        const uint32_t sel = is_gt | ((is_eq && eq_rank < eq_take) ? 1u : 0u);
        const uint32_t pos = out_run + nano_block_excl_scan256(sel, s_scan, sel_tot);
        if (sel) dst[pos] = j;
        eq_run += eq_tot;
        out_run += sel_tot;
    }
}

__global__ void k_dsa_radix_topk(const float* __restrict__ scores, int score_stride,
                                 int32_t* __restrict__ topk_out,
                                 int pos_start, int topk, const int32_t* __restrict__ pos_d) {
    if (pos_d) pos_start = pos_d[0];   // NANO
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + (int64_t)t * topk;

    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += blockDim.x) dst[i] = (i < kv_len) ? i : -1;
        return;
    }

    const float* s_row = scores + (int64_t)t * score_stride;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_write_cnt;

    if (tid == 0) { s_prefix = 0; s_rem = (uint32_t)topk; s_write_cnt = 0; }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        uint32_t pref = s_prefix;
        uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int j = tid; j < kv_len; j += blockDim.x) {
            uint32_t key = float_to_ordered_u32(s_row[j]);
            if ((key & mask) == pref) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    // NANO: deterministic ordered emission (UP emits through atomicAdd, so the order - and, among keys equal to the
    // threshold, the set - changes run to run).  Here: every key above the threshold, plus the `s_rem` lowest-index keys
    // equal to it, written in ascending index order.
    (void)s_write_cnt;
    nano_emit_ordered(s_row, 0, kv_len, s_prefix, s_rem, 0u, 0u, dst);
}

// Multi-block 11-bit parallel radix Top-K for long-context decode (kv_len up to 262,144+ in ~20 us!)
// topk_scratch layout: [0..2047] g_hist, [2048..2051] g_meta {bound_bin, rem, out_cnt, cand_cnt}, [2052..] g_cand_idx
__global__ void __launch_bounds__(256, 2)
k_dsa_hist11(const float* __restrict__ scores, int kv_len, uint32_t* __restrict__ g_hist) {
    __shared__ uint32_t s_hist[2048];
    for (int b = threadIdx.x; b < 2048; b += blockDim.x) s_hist[b] = 0;
    __syncthreads();

    const int stride = gridDim.x * blockDim.x;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < kv_len; j += stride) {
        uint32_t bin = float_to_ordered_u32(__ldg(scores + j)) >> 21;
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    for (int b = threadIdx.x; b < 2048; b += blockDim.x) {
        uint32_t c = s_hist[b];
        if (c) atomicAdd(&g_hist[b], c);
    }
}

__global__ void __launch_bounds__(256, 2)
k_dsa_find_bin11(const uint32_t* __restrict__ g_hist, uint32_t* __restrict__ g_meta, int topk) {
    // 256-thread parallel coalesced load of 2048 bins (8 bins/thread, descending) -> ~2.5 us vs 62.5 us serial!
    __shared__ uint32_t s_h[2048];
    __shared__ uint32_t s_grp[256];
    const int tid = threadIdx.x;
    const uint4* g4 = reinterpret_cast<const uint4*>(g_hist);
    uint4* s4 = reinterpret_cast<uint4*>(s_h);
    s4[tid]       = __ldg(g4 + tid);
    s4[tid + 256] = __ldg(g4 + tid + 256);
    __syncthreads();

    // Group tid covers bins [2047 - tid*8 .. 2040 - tid*8] in descending order
    const int b_hi = 2047 - tid * 8;
    uint32_t gsum = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) gsum += s_h[b_hi - k];
    s_grp[tid] = gsum;
    __syncthreads();

    if (tid == 0) {
        uint32_t rem = (uint32_t)topk;
        uint32_t chosen = 0;
        for (int g = 0; g < 256; ++g) {
            uint32_t gs = s_grp[g];
            if (gs >= rem) {
                int bh = 2047 - g * 8;
                for (int k = 0; k < 8; ++k) {
                    uint32_t c = s_h[bh - k];
                    if (c >= rem) { chosen = (uint32_t)(bh - k); break; }
                    rem -= c;
                }
                break;
            }
            rem -= gs;
        }
        g_meta[0] = chosen;
        g_meta[1] = rem;
        g_meta[2] = 0; // out_cnt
        g_meta[3] = 0; // cand_cnt
    }
}

__global__ void __launch_bounds__(256, 4)
k_dsa_emit11(const float* __restrict__ scores, int kv_len, int topk,
             uint32_t* __restrict__ g_meta, int32_t* __restrict__ topk_out, uint32_t* __restrict__ g_cand) {
    const uint32_t bound_bin = g_meta[0];
    const int stride = gridDim.x * blockDim.x;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < kv_len; j += stride) {
        uint32_t bin = float_to_ordered_u32(__ldg(scores + j)) >> 21;
        if (bin > bound_bin) {
            uint32_t pos = atomicAdd(&g_meta[2], 1u);
            if ((int)pos < topk) topk_out[pos] = j;
        } else if (bin == bound_bin) {
            uint32_t cpos = atomicAdd(&g_meta[3], 1u);
            g_cand[cpos] = (uint32_t)j;
        }
    }
}

__global__ void k_dsa_finish11(const float* __restrict__ scores, int topk,
                               uint32_t* __restrict__ g_meta, int32_t* __restrict__ topk_out,
                               const uint32_t* __restrict__ g_cand) {
    const int tid = threadIdx.x;
    const uint32_t bound_bin = g_meta[0];
    const uint32_t rem0      = g_meta[1];
    const uint32_t out_base  = g_meta[2];
    const uint32_t n_cand    = g_meta[3];
    if (rem0 == 0 || n_cand == 0 || (int)out_base >= topk) return;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_wcnt;

    if (tid == 0) {
        s_prefix = bound_bin << 21;
        s_rem    = rem0;
        s_wcnt   = out_base;
    }
    __syncthreads();

    // 3 radix passes covering remaining 21 bits: [20..14] (7b), [13..7] (7b), [6..0] (7b)
    const int shifts[3] = {14, 7, 0};
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int shift = shifts[p];
        const uint32_t mask = ~0u << (shift + 7);
        if (tid < 128) hist[tid] = 0;
        __syncthreads();
        const uint32_t pref = s_prefix;
        for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
            uint32_t key = float_to_ordered_u32(__ldg(scores + g_cand[i]));
            if ((key & mask) == pref) {
                atomicAdd(&hist[(key >> shift) & 0x7Fu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0;
            for (int b = 127; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    // NANO: no emission here; the exact threshold key and the count of equal keys to take go to g_meta[0] / g_meta[1]
    // for the ordered emission (k_nano_topk_count / k_nano_topk_emit)
    (void)topk_out; (void)s_wcnt;
    if (tid == 0) {
        g_meta[0] = s_prefix;
        g_meta[1] = s_rem;
    }
}

// NANO: ordered multi-block emission for the long-context T == 1 path.  Block b owns keys [b * chunk, (b + 1) * chunk):
// count its keys above / equal to the threshold, prefix the counts over the blocks, then emit in index order.
__global__ void __launch_bounds__(256) k_nano_topk_count(const float* __restrict__ scores, int kv_len, int chunk,
                                                         const uint32_t* __restrict__ g_meta, uint32_t* __restrict__ g_cnt) {
    __shared__ uint32_t s_gt, s_eq;
    if (threadIdx.x == 0) { s_gt = 0; s_eq = 0; }
    __syncthreads();
    const uint32_t thresh = g_meta[0];
    const int j0 = blockIdx.x * chunk, j1 = min(kv_len, j0 + chunk);
    uint32_t gt = 0, eq = 0;
    for (int j = j0 + threadIdx.x; j < j1; j += blockDim.x) {
        const uint32_t key = float_to_ordered_u32(__ldg(scores + j));
        gt += key > thresh;
        eq += key == thresh;
    }
    atomicAdd(&s_gt, gt);   // integer sums: order-free
    atomicAdd(&s_eq, eq);
    __syncthreads();
    if (threadIdx.x == 0) { g_cnt[2 * blockIdx.x] = s_gt; g_cnt[2 * blockIdx.x + 1] = s_eq; }
}

__global__ void __launch_bounds__(256) k_nano_topk_emit(const float* __restrict__ scores, int kv_len, int chunk,
                                                        const uint32_t* __restrict__ g_meta, const uint32_t* __restrict__ g_cnt,
                                                        int32_t* __restrict__ topk_out) {
    const uint32_t thresh = g_meta[0], eq_take = g_meta[1];
    uint32_t gt_before = 0, eq_before = 0;
    for (int b = 0; b < (int)blockIdx.x; ++b) { gt_before += g_cnt[2 * b]; eq_before += g_cnt[2 * b + 1]; }
    const uint32_t eq_sel_before = min(eq_before, eq_take);
    const int j0 = blockIdx.x * chunk, j1 = min(kv_len, j0 + chunk);
    nano_emit_ordered(scores, j0, j1, thresh, eq_take, eq_before, gt_before + eq_sel_before, topk_out);
}

void nc_dsa_indexer_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                         const __nv_bfloat16* idx_k_cache,
                         float* score_scratch, int32_t* topk_out,
                         int pos_start, int T, int idx_heads, int idx_dim, int topk,
                         cudaStream_t stream, uint32_t* topk_scratch, bool use_tc, bool scores_only) {
    int max_kv = pos_start + T;
    float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
#if !defined(STRATA_USE_HIP)
    if (use_tc && T >= 16 && idx_dim == 128 && idx_heads <= 8) {
        dim3 grid_tc((max_kv + 31) / 32, (T + 31) / 32);
        k_dsa_indexer_scores_tc<<<grid_tc, 64, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, score_scratch, pos_start, T, max_kv, idx_heads, w_scale);
    } else
#else
    (void)use_tc;
#endif
    {
        dim3 grid((max_kv + 7) / 8, T);
        k_dsa_indexer_scores_vec<<<grid, 128, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, score_scratch, pos_start, max_kv, idx_heads, w_scale, nullptr);
    }

    if (scores_only) return;
    nano_dsa_topk_select(score_scratch, topk_out, pos_start, T, topk, stream, topk_scratch);
}

// NANO: the selection half of nc_dsa_indexer_topk (UP's code after `if (scores_only) return;`), callable on its own
void nano_dsa_indexer_topk_dev(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k_cache,
                               float* score_scratch, int32_t* topk_out, const int32_t* pos_d, int T, int capacity, int idx_heads,
                               int idx_dim, int topk, cudaStream_t stream) {
    // NANO: launch sizes from the capacity only; the device position bounds the work.  Always the single-block ordered
    // selection: its output equals the multi-block path's (same exact threshold, same lowest-index ties, index order).
    const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
    dim3 grid((capacity + 7) / 8, T);
    k_dsa_indexer_scores_vec<<<grid, 128, 0, stream>>>(q_idx, w_idx, idx_k_cache, score_scratch, 0, capacity, idx_heads, w_scale, pos_d);
    nano_dsa_select_dev(score_scratch, topk_out, pos_d, T, capacity, topk, stream);
}

void nano_dsa_select_dev(const float* scores, int32_t* topk_out, const int32_t* pos_d, int T, int capacity, int topk, cudaStream_t stream) {
    k_dsa_radix_topk<<<T, 256, 0, stream>>>(scores, capacity, topk_out, 0, topk, pos_d);
}

void nano_dsa_topk_select(float* score_scratch, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t stream,
                          uint32_t* topk_scratch) {
    const int max_kv = pos_start + T;
    if (T == 1 && max_kv > 8192 && max_kv > topk && topk_scratch != nullptr) {
        uint32_t* g_hist = topk_scratch;
        uint32_t* g_meta = topk_scratch + 2048;
        uint32_t* g_cand = topk_scratch + 2052;
        cudaMemsetAsync(g_hist, 0, 2048 * sizeof(uint32_t), stream);
        int nb = (max_kv + 4095) / 4096;
        if (nb > 82) nb = 82;
        k_dsa_hist11<<<nb, 256, 0, stream>>>(score_scratch, max_kv, g_hist);
        k_dsa_find_bin11<<<1, 256, 0, stream>>>(g_hist, g_meta, topk);
        k_dsa_emit11<<<nb, 256, 0, stream>>>(score_scratch, max_kv, topk, g_meta, topk_out, g_cand);
        k_dsa_finish11<<<1, 256, 0, stream>>>(score_scratch, topk, g_meta, topk_out, g_cand);
        // NANO: ordered emission (UP: atomic emission in k_dsa_emit11 / k_dsa_finish11).  The block counts live after
        // the candidate list's worst case (max_kv entries) in topk_scratch: 2052 + max_kv + 2 * nbe <= 2052 + 2 * max_ctx.
        const int chunk = 4096;
        const int nbe = (max_kv + chunk - 1) / chunk;
        uint32_t* g_cnt = topk_scratch + 2052 + (size_t)max_kv;
        k_nano_topk_count<<<nbe, 256, 0, stream>>>(score_scratch, max_kv, chunk, g_meta, g_cnt);
        k_nano_topk_emit<<<nbe, 256, 0, stream>>>(score_scratch, max_kv, chunk, g_meta, g_cnt, topk_out);
    } else {
        k_dsa_radix_topk<<<T, 256, 0, stream>>>(
            score_scratch, max_kv, topk_out, pos_start, topk, nullptr);
    }
}

template <NcKvType KV>
__device__ __forceinline__ void d_unpack_smem_kv8(const uint4* smem_row, int lane, float out[8]) {
    if constexpr (KV == NcKvType::BF16) {
        const uint4 kb = smem_row[lane];
        const float2 p01 = nc_bf162_to_f32x2_dev(kb.x);
        const float2 p23 = nc_bf162_to_f32x2_dev(kb.y);
        const float2 p45 = nc_bf162_to_f32x2_dev(kb.z);
        const float2 p67 = nc_bf162_to_f32x2_dev(kb.w);
        out[0] = p01.x; out[1] = p01.y;
        out[2] = p23.x; out[3] = p23.y;
        out[4] = p45.x; out[5] = p45.y;
        out[6] = p67.x; out[7] = p67.y;
    } else if constexpr (KV == NcKvType::Q8_0) {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(smem_row) + (lane >> 2) * 34;
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2 + ((lane & 3) << 3));
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = d * static_cast<float>(qs[i]);
    } else {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(smem_row) + (lane >> 2) * 18;
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const uint8_t* qs = bp + 2 + ((lane & 1) << 3);
        const int shift = (lane & 2) << 1; // 0 for low nibble (0..15), 4 for high nibble (16..31)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = d * static_cast<float>(((qs[i] >> shift) & 0xF) - 8);
        }
    }
}

// Roofline 16-Warp Shared-KV MQA FlashAttention (reads K,V ONCE across all 16 Q heads via LDG.E.128!)
// 16 warps (512 threads) = 16 Q heads; 32 lanes x 8 dims = 256 head_dim; 8 KV vectors per tile in smem!
template <NcKvType KV>
__global__ void __launch_bounds__(512, 2)
k_mqa_attn_mqa16(const __nv_bfloat16* __restrict__ q,
                 const void* __restrict__ k_cache,
                 const void* __restrict__ v_cache,
                 const int32_t* __restrict__ sparse_idx,
                 int topk,
                 __nv_bfloat16* __restrict__ direct_out,
                 float* __restrict__ partial_out,
                 float* __restrict__ partial_ml,
                 int pos_start, int n_heads, int n_splits, const int32_t* __restrict__ pos_d,
                 const int32_t* __restrict__ page_table) {
    const int n_hg = n_heads >> 4; // 1 for Nano-95B (16h), 2 for Flash-422B (32h)
    if (pos_d) {   // NANO: device position; the indexer gate (sparse only when pos + T > topk) decided here
        pos_start = pos_d[0];
        if (pos_start + (int)(gridDim.x / n_hg) <= topk) sparse_idx = nullptr;
    }
    const int t    = blockIdx.x / n_hg;
    const int hg   = blockIdx.x % n_hg;
    const int sp   = blockIdx.y;
    const int tid  = threadIdx.x;  // 0..511
    const int wid  = tid >> 5;     // 0..15 (local Q head)
    const int lane = tid & 31;     // 0..31 (8 dims/lane)
    const int h    = hg * 16 + wid;
    const int th   = t * n_heads + h;

    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    constexpr int ROW_BYTES = (KV == NcKvType::BF16) ? 512 : ((KV == NcKvType::Q8_0) ? 272 : 144);
    constexpr int ROW_U4    = ROW_BYTES / 16; // 32 (BF16), 17 (Q8_0), 9 (Q4_0)
    constexpr int SMEM_U4   = (KV == NcKvType::BF16) ? 32 : ((KV == NcKvType::Q8_0) ? 18 : 10);
    __shared__ uint4 s_k[8][SMEM_U4];
    __shared__ uint4 s_v[8][SMEM_U4];

    const float scale = 1.0f / 16.0f; // 1 / sqrt(256)
    const uint4 qb = __ldg(reinterpret_cast<const uint4*>(q + (int64_t)th * 256) + lane);
    const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
    const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
    const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
    const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
    const float q0 = q01.x * scale, q1 = q01.y * scale;
    const float q2 = q23.x * scale, q3 = q23.y * scale;
    const float q4 = q45.x * scale, q5 = q45.y * scale;
    const float q6 = q67.x * scale, q7 = q67.y * scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    const int is_v_loader = tid >> 8;        // 0 -> K, 1 -> V
    const int ld_tk       = (tid >> 5) & 7;  // 0..7
    const int ld_d8       = tid & 31;        // 0..31
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_cache);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_cache);

    for (int base = i0; base < i1; base += 8) {
        const int cnt = min(8, i1 - base);
        int kv_pos = -1;
        if (ld_tk < cnt) {
            kv_pos = sp_row ? __ldg(sp_row + base + ld_tk) : (base + ld_tk);
        }
        if (kv_pos >= 0 && ld_d8 < ROW_U4) {
            // NANO KV streaming: the cell's VRAM slot from the residency map (kv_stream_resolve_nano ran just before and made
            // every cell of this call resident).  A -1 only after a resolve overflow, which the host sees in ctl[3] after the
            // window and reports: slot 0 keeps the load inside the pool (QSA's readers index the table the same way).
            int row = kv_pos;
            if (page_table) { row = __ldg(page_table + kv_pos); if (row < 0) row = 0; }
            if (!is_v_loader) {
                s_k[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint4*>(k_bytes + (int64_t)row * ROW_BYTES) + ld_d8);
            } else {
                s_v[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint4*>(v_bytes + (int64_t)row * ROW_BYTES) + ld_d8);
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            int pos = sp_row ? __ldg(sp_row + base + tk) : (base + tk);
            if (pos < 0) continue;
            float kv[8];
            d_unpack_smem_kv8<KV>(s_k[tk], lane, kv);
            float dot = q0 * kv[0] + q1 * kv[1]
                      + q2 * kv[2] + q3 * kv[3]
                      + q4 * kv[4] + q5 * kv[5]
                      + q6 * kv[6] + q7 * kv[7];
            float qk = warp_reduce_sum(dot);

            float new_max = fmaxf(m_max, qk);
            float alpha   = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - new_max);
            float p       = __expf(qk - new_max);

            float vv[8];
            d_unpack_smem_kv8<KV>(s_v[tk], lane, vv);

            a0 = fmaf(a0, alpha, p * vv[0]);
            a1 = fmaf(a1, alpha, p * vv[1]);
            a2 = fmaf(a2, alpha, p * vv[2]);
            a3 = fmaf(a3, alpha, p * vv[3]);
            a4 = fmaf(a4, alpha, p * vv[4]);
            a5 = fmaf(a5, alpha, p * vv[5]);
            a6 = fmaf(a6, alpha, p * vv[6]);
            a7 = fmaf(a7, alpha, p * vv[7]);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        uint4 ob;
        ob.x = nc_f32x2_to_bf162_bits(a0 * inv_l, a1 * inv_l);
        ob.y = nc_f32x2_to_bf162_bits(a2 * inv_l, a3 * inv_l);
        ob.z = nc_f32x2_to_bf162_bits(a4 * inv_l, a5 * inv_l);
        ob.w = nc_f32x2_to_bf162_bits(a6 * inv_l, a7 * inv_l);
        reinterpret_cast<uint4*>(direct_out + (int64_t)th * 256)[lane] = ob;
    } else {
        float* po = partial_out + ((int64_t)th * n_splits + sp) * 256 + lane * 8;
        reinterpret_cast<float4*>(po)[0] = make_float4(a0, a1, a2, a3);
        reinterpret_cast<float4*>(po)[1] = make_float4(a4, a5, a6, a7);
        if (lane == 0) {
            int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = m_max;
            partial_ml[ml_idx + 1] = l_sum;
        }
    }
}

template <NcKvType KV>
__device__ __forceinline__ float d_load_kv_elem(const void* cache, int kv_pos, int d, int head_dim) {
    if constexpr (KV == NcKvType::BF16) {
        return nc_bf16_to_f32_dev(static_cast<const __nv_bfloat16*>(cache)[(int64_t)kv_pos * head_dim + d]);
    } else if constexpr (KV == NcKvType::Q8_0) {
        const int blk = d >> 5;
        const int sub = d & 31;
        const uint8_t* bp = static_cast<const uint8_t*>(cache) + (int64_t)kv_pos * ((head_dim >> 5) * 34) + blk * 34;
        const float scale = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        return scale * static_cast<float>(reinterpret_cast<const int8_t*>(bp + 2)[sub]);
    } else {
        const int blk = d >> 5;
        const int sub = d & 31;
        const uint8_t* bp = static_cast<const uint8_t*>(cache) + (int64_t)kv_pos * ((head_dim >> 5) * 18) + blk * 18;
        const float scale = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const uint8_t b = bp[2 + (sub & 15)];
        const int q = ((sub < 16) ? (b & 0xF) : (b >> 4)) - 8;
        return scale * static_cast<float>(q);
    }
}

template <NcKvType KV>
__global__ void k_mqa_attn_split(const __nv_bfloat16* __restrict__ q,
                                 const void* __restrict__ k_cache,
                                 const void* __restrict__ v_cache,
                                 const int32_t* __restrict__ sparse_idx,
                                 int topk,
                                 float* __restrict__ partial_out,
                                 float* __restrict__ partial_ml,
                                 int pos_start, int n_heads, int n_splits) {
    const int th    = blockIdx.x;
    const int sp    = blockIdx.y;
    const int t     = th / n_heads;
    const int d     = threadIdx.x; // 0..255
    const int lane  = d & 31;
    const int wid   = d >> 5;

    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ float s_dot[8];
    const float scale = rsqrtf(256.0f);
    const float q_val = nc_bf16_to_f32_dev(q[(int64_t)th * 256 + d]) * scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    for (int i = i0; i < i1; ++i) {
        int kv_pos = sp_row ? sp_row[i] : i;
        if (kv_pos < 0) continue;
        float k_val = d_load_kv_elem<KV>(k_cache, kv_pos, d, 256);
        float dot = warp_reduce_sum(q_val * k_val);
        if (lane == 0) s_dot[wid] = dot;
        __syncthreads();
        float qk = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]
                 + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];

        float new_max = fmaxf(m_max, qk);
        float alpha   = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        float p       = expf(qk - new_max);
        float v_val   = d_load_kv_elem<KV>(v_cache, kv_pos, d, 256);
        acc   = fmaf(acc, alpha, p * v_val);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_max;
        __syncthreads();
    }

    int64_t out_idx = ((int64_t)th * n_splits + sp) * 256 + d;
    partial_out[out_idx] = acc;
    if (d == 0) {
        int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
        partial_ml[ml_idx + 0] = m_max;
        partial_ml[ml_idx + 1] = l_sum;
    }
}

__global__ void k_mqa_attn_merge(const float* __restrict__ partial_out,
                                 const float* __restrict__ partial_ml,
                                 __nv_bfloat16* __restrict__ out,
                                 int n_splits,
                                 uint8_t* __restrict__ out_act_q8, int K_tot, size_t dsz) {
    const int th = blockIdx.x;
    const int d  = threadIdx.x;

    float g_max = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        if (m > g_max) g_max = m;
    }
    float g_sum = 0.0f;
    float g_acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        float l = partial_ml[((int64_t)th * n_splits + sp) * 2 + 1];
        if (l > 0.0f) {
            float w = expf(m - g_max);
            g_sum = fmaf(l, w, g_sum);
            g_acc = fmaf(partial_out[((int64_t)th * n_splits + sp) * 256 + d], w, g_acc);
        }
    }
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(g_sum > 0.0f ? (g_acc / g_sum) : 0.0f);
    int64_t idx = (int64_t)th * 256 + d;
    out[idx] = ob;
    if (out_act_q8 != nullptr) {
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), (int)(idx >> 5), d & 31, out_act_q8, K_tot, dsz);
    }
}

#if !defined(STRATA_USE_HIP)
__device__ __forceinline__ void nc_mma_m16n8k16_bf16(float* x, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)x; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t nc_pack_bf16_pair_dev(float x, float y) {
    return (uint32_t)__bfloat16_as_ushort(nc_f32_to_bf16_dev(x)) |
           ((uint32_t)__bfloat16_as_ushort(nc_f32_to_bf16_dev(y)) << 16);
}
#endif

// Exact Tiled cp.async + BF16 mma.sync.m16n8k16 MQA Prefill (sm_80..sm_120a)
// Two-pass hi+lo probability residual preserves full FP32 softmax precision (zero BF16 truncation).
template <int W, bool Sparse>
__global__ void k_mqa_attn_tiled_tc(const __nv_bfloat16* __restrict__ q,
                                    const __nv_bfloat16* __restrict__ k,
                                    const __nv_bfloat16* __restrict__ v,
                                    const int32_t* __restrict__ idx,
                                    int top,
                                    __nv_bfloat16* __restrict__ o,
                                    int pos, int H, int T) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int stride = 264;
    __shared__ __nv_bfloat16 sm[2][2][16][stride];
    const int id = threadIdx.x;
    const int w  = id >> 5;
    const int l  = id & 31;
    const int r  = l >> 2;
    const int c  = l & 3;
    const int base = Sparse ? (blockIdx.x * H) : (blockIdx.x * W * 16);
    const int end  = Sparse ? (base + H) : min(T * H, base + W * 16);
    const int first = base + w * 16;
    const int start = pos + 1;
    const int n = Sparse ? top : (start + (end - 1) / H);

    auto stage = [&](int offset, int buf) {
        for (int j = id; j < 512; j += W * 32) {
            const int i = offset + (j >> 5);
            const int p = (i < n) ? (Sparse ? idx[(int64_t)blockIdx.x * top + i] : i) : -1;
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm[buf][b][j >> 5][(j & 31) * 8]);
                const __nv_bfloat16* src = (b ? v : k) + (int64_t)max(p, 0) * 256 + (j & 31) * 8;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src),
                             "r"(p < 0 ? 0 : 16));
            }
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[32][4] = {};
    float m[2] = {-FLT_MAX, -FLT_MAX};
    float s[2] = {0.0f, 0.0f};
    stage(0, 0);
    for (int tile = 0; tile < n; tile += 16) {
        const int b = (tile >> 4) & 1;
        stage(tile + 16, b ^ 1);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        float z[2][4] = {};
        #pragma unroll 2
        for (int d = 0; d < 256; d += 16) {
            uint32_t a[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j] = *reinterpret_cast<const uint32_t*>(
                    q + (int64_t)min(first + r + (j & 1) * 8, end - 1) * 256 + d + 2 * c + (j >> 1) * 8);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(&sm[b][0][r + j * 8][d + 2 * c]);
                nc_mma_m16n8k16_bf16(z[j], a, p[0], p[4]);
            }
        }

        uint32_t hi[4], lo[4];
        float scale[2];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int th = first + r + u * 8;
            float mx = m[u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = tile + (j >> 1) * 8 + 2 * c + (j & 1);
                float& x = z[j >> 1][u * 2 + (j & 1)];
                const bool ok = Sparse ? (p < top && idx[(int64_t)blockIdx.x * top + p] >= 0) : (p < start + th / H);
                x = ok ? (x * 0.0625f) : -FLT_MAX;
                mx = fmaxf(mx, x);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            scale[u] = (m[u] == -FLT_MAX) ? 0.0f : __expf(m[u] - mx);
            m[u] = mx;
            float den = 0.0f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float x = z[j][u * 2];
                float y = z[j][u * 2 + 1];
                x = (x == -FLT_MAX) ? 0.0f : __expf(x - mx);
                y = (y == -FLT_MAX) ? 0.0f : __expf(y - mx);
                den += x + y;
                hi[j * 2 + u] = nc_pack_bf16_pair_dev(x, y);
                lo[j * 2 + u] = nc_pack_bf16_pair_dev(
                    x - nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(x)),
                    y - nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(y)));
            }
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 1);
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
            s[u] = fmaf(s[u], scale[u], den);
        }

        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            uint32_t v0, v1;
            const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm[b][1][l & 15][j * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(v0), "=r"(v1)
                         : "r"(addr));
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] *= scale[i >> 1];
            nc_mma_m16n8k16_bf16(acc[j], hi, v0, v1);
            nc_mma_m16n8k16_bf16(acc[j], lo, v0, v1);
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");

    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int th = first + r + (i >> 1) * 8;
            if (th < end) {
                const int64_t d = (int64_t)th * 256 + j * 8 + c * 2 + (i & 1);
                const float y = (s[i >> 1] > 0.0f) ? (acc[j][i] / s[i >> 1]) : 0.0f;
                o[d] = nc_f32_to_bf16_dev(y);
            }
        }
    }
#else
    (void)q; (void)k; (void)v; (void)idx; (void)top; (void)o; (void)pos; (void)H; (void)T;
#endif
}

void nc_mqa_attention(const __nv_bfloat16* q,
                      const void* k_cache, const void* v_cache,
                      const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out,
                      float* split_out_scratch, float* split_ml_scratch,
                      int pos_start, int T, int n_heads, int head_dim,
                      cudaStream_t stream,
                      uint8_t* out_act_q8,
                      NcKvType kv_type,
                      bool use_tc, const int32_t* pos_d, const int32_t* page_table) {
    int max_kv = sparse_idx ? topk : (pos_start + T);
    if (page_table != nullptr && !(head_dim == 256 && (n_heads & 15) == 0 && T <= 16 && kv_type == NcKvType::BF16)) {
        // only k_mqa_attn_mqa16 reads through a residency map (the streamed DSA layers' windows and small prompt chunks)
        std::fprintf(stderr, "[nano] nc_mqa_attention: a page table needs bf16, head_dim 256, 16k heads and T <= 16\n");
        std::abort();
    }
    if (pos_d != nullptr && !(head_dim == 256 && (n_heads & 15) == 0 && T <= 8)) {
        std::fprintf(stderr, "[nano] nc_mqa_attention: device positions need head_dim 256, 16k heads and T <= 8\n");
        return;
    }
    const int K_tot = n_heads * head_dim;
#if !defined(STRATA_USE_HIP)
    if (use_tc && page_table == nullptr && kv_type == NcKvType::BF16 && head_dim == 256 && (n_heads & 15) == 0 &&
        T > 8 && out_act_q8 == nullptr) {
        if (sparse_idx != nullptr) {
            if (n_heads == 16) {
                k_mqa_attn_tiled_tc<1, true><<<T, 32, 0, stream>>>(
                    q, static_cast<const __nv_bfloat16*>(k_cache),
                    static_cast<const __nv_bfloat16*>(v_cache),
                    sparse_idx, topk, out, pos_start, n_heads, T);
                return;
            } else if (n_heads == 32) {
                k_mqa_attn_tiled_tc<2, true><<<T, 64, 0, stream>>>(
                    q, static_cast<const __nv_bfloat16*>(k_cache),
                    static_cast<const __nv_bfloat16*>(v_cache),
                    sparse_idx, topk, out, pos_start, n_heads, T);
                return;
            }
        } else if (T * n_heads >= 1024) {
            k_mqa_attn_tiled_tc<4, false><<<(T * n_heads + 63) / 64, 128, 0, stream>>>(
                q, static_cast<const __nv_bfloat16*>(k_cache),
                static_cast<const __nv_bfloat16*>(v_cache),
                nullptr, 0, out, pos_start, n_heads, T);
            return;
        }
    }
#else
    (void)use_tc;
#endif
    if (head_dim == 256 && (n_heads & 15) == 0) {
        int n_splits = 1;
        if (T <= 8) n_splits = 32;  // nc-fastmtp: one split count for every row of a decode window, so a row gives the bits it gives alone (T == 1)
        else if (T == 1 && max_kv >= 512) n_splits = 32;
        else if (T <= 4 && max_kv >= 256) n_splits = 16;
        else if (T <= 6 && max_kv >= 256) n_splits = 8;
        else if (T <= 16 && max_kv >= 512) n_splits = 4;
        dim3 grid(T * (n_heads >> 4), n_splits);
        if (kv_type == NcKvType::BF16) {
            k_mqa_attn_mqa16<NcKvType::BF16><<<grid, 512, 0, stream>>>(
                q, k_cache, v_cache, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, pos_d, page_table);
        } else if (kv_type == NcKvType::Q8_0) {
            k_mqa_attn_mqa16<NcKvType::Q8_0><<<grid, 512, 0, stream>>>(
                q, k_cache, v_cache, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, pos_d, page_table);
        } else {
            k_mqa_attn_mqa16<NcKvType::Q4_0><<<grid, 512, 0, stream>>>(
                q, k_cache, v_cache, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, pos_d, page_table);
        }
        if (n_splits > 1) {
            const bool fuse_q8 = (out_act_q8 != nullptr && T == 1);
            k_mqa_attn_merge<<<T * n_heads, 256, 0, stream>>>(
                split_out_scratch, split_ml_scratch, out, n_splits,
                fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
        }
        return;
    }

    int n_splits = 1;
    if (T <= 4 && max_kv >= 128) n_splits = 8;
    else if (T <= 16 && max_kv >= 512) n_splits = 4;

    dim3 grid(T * n_heads, n_splits);
    if (kv_type == NcKvType::BF16) {
        k_mqa_attn_split<NcKvType::BF16><<<grid, head_dim, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
    } else if (kv_type == NcKvType::Q8_0) {
        k_mqa_attn_split<NcKvType::Q8_0><<<grid, head_dim, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
    } else {
        k_mqa_attn_split<NcKvType::Q4_0><<<grid, head_dim, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
    }
    const bool fuse_q8 = (out_act_q8 != nullptr && T == 1 && (head_dim & 31) == 0);
    k_mqa_attn_merge<<<T * n_heads, head_dim, 0, stream>>>(
        split_out_scratch, split_ml_scratch, out, n_splits,
        fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
}

// ---- UP nc_kernels.cu:3600-3801
// ============================================================================
// 6. Parallel 256-Thread MoE Router Top-K (17x faster, exact tie-breaking!)
// ============================================================================
__device__ __forceinline__ bool nc_f32_isnan_bits(float x) {
    return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ bool nc_f32_isfinite_bits(float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ float nc_sanitize_router_key(float v) {
    if (nc_f32_isnan_bits(v)) return -FLT_MAX;
    if (!nc_f32_isfinite_bits(v)) return (__float_as_uint(v) & 0x80000000u) ? -FLT_MAX : FLT_MAX;
    return v;
}

__device__ __forceinline__ float nc_safe_sigmoid(float lg) {
    if (nc_f32_isnan_bits(lg)) return 0.0f;
    if (!nc_f32_isfinite_bits(lg)) return (__float_as_uint(lg) & 0x80000000u) ? 0.0f : 1.0f;
    if (lg <= -88.0f) return 0.0f;
    if (lg >= 88.0f)  return 1.0f;
    float s = d_sigmoid(lg);
    return nc_f32_isfinite_bits(s) ? s : 0.0f;
}

__device__ __forceinline__ bool better_pair(float v_a, int i_a, float v_b, int i_b) {
    const bool va = (i_a != 0x7FFFFFFF);
    const bool vb = (i_b != 0x7FFFFFFF);
    if (va != vb) return va;
    if (!va) return false;
    return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

// better_pair's order of the keys as an integer, 0 = no candidate (a key's is at least 0x00800000).  Keys are never NaN
// (nc_sanitize_router_key); a denormal compares as 0 in these kernels.
__device__ __forceinline__ uint32_t router_order(float ky) {
    if ((__float_as_uint(ky) & 0x7F800000u) == 0u) ky = 0.0f;
    return lanes::order_key(ky);
}

// 1 block of 256 threads per token, E <= 512, K <= 16: each warp lists the first K of its 64 experts (two neighbours a thread), warp 0
// merges the eight lists.  Among equal keys the lower id wins without being compared: the candidates lie in ascending id over a lane's
// values, then over the lanes, and in the merge equal keys do so over the lists' entries (four neighbours a lane), so it is the first
// lane's first.  The weights are the experts' own scores, summed in rank order.  LIVE: E, K and the biases' use as constants.
constexpr int kLiveE = 512, kLiveK = 10;
template <bool LIVE>
__global__ void __launch_bounds__(256) k_moe_router_topk_par(const float* __restrict__ logits,
                                      const float* __restrict__ biases,
                                      int32_t* __restrict__ topk_ids,
                                      float* __restrict__ topk_weights,
                                      int E, int K, float routed_scale,
                                      bool bias_in_score_space) {
    if constexpr (LIVE) { E = kLiveE; K = kLiveK; bias_in_score_space = true; }
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* l_row = logits + (int64_t)t * E;
    __shared__ float    s_sc[512];
    __shared__ uint64_t s_top[8 * 16];

    float2 lv, bv = make_float2(0.0f, 0.0f);
    if constexpr (LIVE) {
        lv = reinterpret_cast<const float2*>(l_row)[tid];
        bv = reinterpret_cast<const float2*>(biases)[tid];
    }
    uint32_t ky[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int e = 2 * tid + j;
        ky[j] = 0;
        if (LIVE || e < E) {
            const float lg = LIVE ? (j ? lv.y : lv.x) : l_row[e], sc = nc_safe_sigmoid(lg);
            float b = LIVE ? (j ? bv.y : bv.x) : biases ? biases[e] : 0.0f;
            if (nc_f32_isnan_bits(b)) b = 0.0f;
            ky[j] = router_order(nc_sanitize_router_key(bias_in_score_space ? (sc + b) : (lg + b)));
            s_sc[e] = sc;
        }
    }
    uint64_t mine = 0;   // the entry of rank `lane`: key << 32 | ~id
    for (int k = 0; k < K; ++k) {
        const uint32_t win = lanes::lane_umax(ky[0] > ky[1] ? ky[0] : ky[1]);
        const int j = ky[0] == win ? 0 : 1, at = lanes::lane_first(j == 0 || ky[1] == win, lane);
        const int e = 64 * wid + 2 * at + lanes::lane_read(j, at);
        if (lane == k) mine = win != 0u ? ((uint64_t) win << 32) | (uint32_t) ~e : 0;
        if (lane == at) { if (j == 0) ky[0] = 0; else ky[1] = 0; }
    }
    if (lane < K) s_top[wid * K + lane] = mine;
    lanes::lds_barrier();
    if (wid != 0) return;

    uint32_t c[4], ci[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint64_t top = 4 * lane + j < 8 * K ? s_top[4 * lane + j] : 0;
        c[j] = (uint32_t) (top >> 32); ci[j] = (uint32_t) top;
    }
    for (int k = 0; k < K; ++k) {
        const uint32_t a = c[0] > c[1] ? c[0] : c[1], b = c[2] > c[3] ? c[2] : c[3];
        const uint32_t win = lanes::lane_umax(a > b ? a : b);
        const int j = c[0] == win ? 0 : c[1] == win ? 1 : c[2] == win ? 2 : 3, at = lanes::lane_first(j < 3 || c[3] == win, lane);
        const uint32_t nid = lanes::lane_read(j == 0 ? ci[0] : j == 1 ? ci[1] : j == 2 ? ci[2] : ci[3], at);
        if (lane == k) mine = win != 0u ? ((uint64_t) win << 32) | nid : 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) if (lane == at && j == i) c[i] = 0;
    }
    const int32_t id = mine != 0 ? (int32_t) ~(uint32_t) mine : 0;
    const float w = lane < K && mine != 0 ? s_sc[id] : 0.0f;
    float sum_w = 0.0f;
    for (int k = 0; k < K; ++k) sum_w += lanes::lane_read(w, k);
    if (lane < K) {
        const float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        topk_ids[(int64_t)t * K + lane] = id;
        topk_weights[(int64_t)t * K + lane] = w * inv;
    }
}

// sp-trunk: one WARP per token (E <= 512: 16 candidates per lane, no __syncthreads). The winner of each round is the same as in the block version
// ((key, id) is a total order), the weights are summed in the same order, so ids and weights are bit-identical; ~3 us instead of ~10 us for K = 10.
__global__ void __launch_bounds__(32) k_moe_router_topk_warp(const float* __restrict__ logits, const float* __restrict__ biases,
                                                             int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights, int E, int K,
                                                             float routed_scale, bool bias_in_score_space) {
    ncpdl::trigger();
    ncpdl::wait();
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    const float* l_row = logits + (int64_t)t * E;
    float ky[16], sc[16];
    int32_t id[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int e = lane + 32 * j;
        id[j] = (e < E) ? e : 0x7FFFFFFF;
        ky[j] = -FLT_MAX;
        sc[j] = 0.0f;
        if (e < E) {
            const float lg = l_row[e];
            sc[j] = nc_safe_sigmoid(lg);
            float b = biases ? biases[e] : 0.0f;
            if (nc_f32_isnan_bits(b)) b = 0.0f;
            ky[j] = nc_sanitize_router_key(bias_in_score_space ? (sc[j] + b) : (lg + b));
        }
    }
    float sum_w = 0.0f;
    float out_w[16];
    int32_t* ids = topk_ids + (int64_t)t * K;
    float* wts = topk_weights + (int64_t)t * K;
    for (int k = 0; k < K; ++k) {
        float bv = ky[0];
        int32_t bi = id[0];
        float bs = sc[0];
        #pragma unroll
        for (int j = 1; j < 16; ++j)
            if (better_pair(ky[j], id[j], bv, bi)) { bv = ky[j]; bi = id[j]; bs = sc[j]; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
        }
        const bool valid_win = (bi >= 0 && bi < E);
        const float safe_ws = valid_win ? bs : 0.0f;
        sum_w += safe_ws;
        if (lane == 0) ids[k] = valid_win ? bi : 0;
        if (k < 16 && lane == 0) out_w[k & 15] = safe_ws;
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            if (id[j] == bi) { id[j] = 0x7FFFFFFF; ky[j] = -FLT_MAX; sc[j] = 0.0f; }
    }
    if (lane == 0) {
        const float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < K; ++k) wts[k] = out_w[k & 15] * inv;
    }
}

void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream) {
    static const bool warp_ok = std::getenv("NCX_TOPK_WARP") != nullptr;  // measured slower than the block kernel on the PRO 6000 (147 vs 151.6 tok/s): opt-in
    if (warp_ok && E <= 512 && K <= 16) {
        ncpdl::launch(k_moe_router_topk_warp, dim3(T), dim3(32), 0, stream,
            router_logits, router_biases, topk_ids, topk_weights, E, K, routed_scale, bias_in_score_space);
        return;
    }
    const bool live = E == kLiveE && K == kLiveK && router_biases != nullptr && bias_in_score_space;
    ncpdl::launch(live ? k_moe_router_topk_par<true> : k_moe_router_topk_par<false>, dim3(T), dim3(256), 0, stream,
        router_logits, router_biases, topk_ids, topk_weights,
        E, K, routed_scale, bias_in_score_space);
}

// ---- UP nc_kernels.cu:3803-4140
// ============================================================================
// 6b. Roofline 0B-SMEM, 128-bit uint4, Register-Only E2M1 Native CUDA MXFP4 Experts
//     - Zero constant-memory serialization (3-instruction 0xC8643210u ALU decode)
//     - Zero shared memory (100% SM occupancy), L2-cached uint4 activations
//     - W1 (L=768/1536): 8 lanes/row (16 rows/block, exact 128B cache-line coalescing)
//     - W2 (I=4096/7168): 32 lanes/row (4 rows/block, 512B coalesced loads)
// ============================================================================
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
__device__ __forceinline__ uint32_t nc_prmt_u32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t v;
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(v) : "r"(a), "r"(b), "r"(sel));
    return v;
}
#endif

__device__ __forceinline__ float dot8_mxfp4_2x_bf16x8(uint32_t packed, uint4 xv) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    // Exact 3-instruction prmt.b32 branchless E2M1 -> 2*BF16 LUT (0 divergence across all 16 nibbles)
    float s = 0.0f;
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t n = packed >> (16 * j);
        const uint32_t k = n & 0x7777u;
        const uint32_t lo = nc_prmt_u32(0x40008000u, 0x4000c080u, k);
        uint32_t hi = nc_prmt_u32(0x40403f00u, 0x41414040u, k);
        const uint32_t sign = nc_prmt_u32(0x80808080u, 0x80808080u, n);
        hi |= (sign << 1) & 0x80808080u;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint32_t p = __byte_perm(lo, hi, u ? 0x7362u : 0x5140u);
            const uint32_t b = xw[2 * j + u];
            s = fmaf(__uint_as_float(p << 16), __uint_as_float(b << 16), s);
            s = fmaf(__uint_as_float(p & 0xffff0000u), __uint_as_float(b & 0xffff0000u), s);
        }
    }
    return s;
#else
    float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
    float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
    float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
    float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
    float s = d_e2m1_2x_reg(packed) * x0.x;
    s = fmaf(d_e2m1_2x_reg(packed >> 4),  x0.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 8),  x1.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 12), x1.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 16), x2.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 20), x2.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 24), x3.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 28), x3.y, s);
    return s;
#endif
}

__device__ __forceinline__ float dot32_mxfp4_bf16(uint4 wv, float sc_half, const uint4* x_blk4) {
    float b = dot8_mxfp4_2x_bf16x8(wv.x, __ldg(x_blk4 + 0))
            + dot8_mxfp4_2x_bf16x8(wv.y, __ldg(x_blk4 + 1))
            + dot8_mxfp4_2x_bf16x8(wv.z, __ldg(x_blk4 + 2))
            + dot8_mxfp4_2x_bf16x8(wv.w, __ldg(x_blk4 + 3));
    return b * sc_half;
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_batched(
    const __nv_bfloat16* __restrict__ latent_in,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const int32_t* __restrict__ tok_idx,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {

    const int task_i   = blockIdx.y;
    const int sub_wid  = threadIdx.x >> 3;  // 0..15 (16 rows per 128-thread block)
    const int sub_lane = threadIdx.x & 7;   // 0..7 (8 lanes/row = 128B coalesced line)
    const int row      = blockIdx.x * 16 + sub_wid;
    if (row >= inter_dim) return;

    const int tok = tok_idx[task_i];
    const int n_blocks = latent_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w1_ptrs[task_i] + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = s1_ptrs[task_i] + (int64_t)row * n_blocks;
    const uint4* xp = reinterpret_cast<const uint4*>(latent_in + (int64_t)tok * latent_dim);

    float acc = 0.0f;
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = nc_ld_cs_u4(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (sub_lane == 0) {
        inter_out[(int64_t)task_i * inter_dim + row] =
            nc_f32_to_bf16_dev(d_clamped_relu2(acc, clamp_scale, inv_clamp));
    }
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_batched(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {

    const int task_i = blockIdx.y;
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int row    = blockIdx.x * 4 + wid;
    if (row >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w2_ptrs[task_i] + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = s2_ptrs[task_i] + (int64_t)row * n_blocks;
    const uint4* xp = reinterpret_cast<const uint4*>(inter_in + (int64_t)task_i * inter_dim);

    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = nc_ld_cs_u4(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        int tok = tok_idx[task_i];
        atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], acc * weights[task_i]);
    }
}

void nc_mxfp4_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs,
    const int32_t* d_tok_idx, const float* d_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream) {
    if (n_tasks <= 0) return;
    dim3 g1((inter_dim + 15) / 16, n_tasks);
    k_mxfp4_w1_act_batched<<<g1, 128, 0, stream>>>(
        latent_in, d_w1_ptrs, d_s1_ptrs, d_tok_idx, inter_scratch,
        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);

    dim3 g2((latent_dim + 3) / 4, n_tasks);
    k_mxfp4_w2_accum_batched<<<g2, 128, 0, stream>>>(
        inter_scratch, d_w2_ptrs, d_s2_ptrs, d_tok_idx, d_weights, latent_accum,
        latent_dim, inter_dim);
}

// Grouped Prefill W1: decodes each 8-weight word ONCE into 8 regs, multiplies across cnt<=8 tokens (low regs, 0 spills, 0B smem!)
__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_grouped(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int sub_wid  = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row      = blockIdx.x * 16 + sub_wid;
    const int cnt      = grp.count;

    __shared__ int32_t s_toks[8];
    if (threadIdx.x < cnt) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
    __syncthreads();
    if (row >= inter_dim) return;

    const int n_blocks = latent_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = grp.w1_scale + (int64_t)row * n_blocks;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
            const uint32_t k0 = p & 0x7777u;
            const uint32_t lo0 = nc_prmt_u32(0x40008000u, 0x4000c080u, k0);
            uint32_t hi0 = nc_prmt_u32(0x40403f00u, 0x41414040u, k0);
            hi0 |= (nc_prmt_u32(0x80808080u, 0x80808080u, p) << 1) & 0x80808080u;
            const uint32_t p01 = __byte_perm(lo0, hi0, 0x5140u);
            const uint32_t p23 = __byte_perm(lo0, hi0, 0x7362u);
            const uint32_t n1 = p >> 16;
            const uint32_t k1 = n1 & 0x7777u;
            const uint32_t lo1 = nc_prmt_u32(0x40008000u, 0x4000c080u, k1);
            uint32_t hi1 = nc_prmt_u32(0x40403f00u, 0x41414040u, k1);
            hi1 |= (nc_prmt_u32(0x80808080u, 0x80808080u, n1) << 1) & 0x80808080u;
            const uint32_t p45 = __byte_perm(lo1, hi1, 0x5140u);
            const uint32_t p67 = __byte_perm(lo1, hi1, 0x7362u);
            float w0 = __uint_as_float(p01 << 16)         * sc_half;
            float w1 = __uint_as_float(p01 & 0xffff0000u) * sc_half;
            float w2 = __uint_as_float(p23 << 16)         * sc_half;
            float w3 = __uint_as_float(p23 & 0xffff0000u) * sc_half;
            float w4 = __uint_as_float(p45 << 16)         * sc_half;
            float w5 = __uint_as_float(p45 & 0xffff0000u) * sc_half;
            float w6 = __uint_as_float(p67 << 16)         * sc_half;
            float w7 = __uint_as_float(p67 & 0xffff0000u) * sc_half;
#else
            float w0 = d_e2m1_2x_reg(p)       * sc_half;
            float w1 = d_e2m1_2x_reg(p >> 4)  * sc_half;
            float w2 = d_e2m1_2x_reg(p >> 8)  * sc_half;
            float w3 = d_e2m1_2x_reg(p >> 12) * sc_half;
            float w4 = d_e2m1_2x_reg(p >> 16) * sc_half;
            float w5 = d_e2m1_2x_reg(p >> 20) * sc_half;
            float w6 = d_e2m1_2x_reg(p >> 24) * sc_half;
            float w7 = d_e2m1_2x_reg(p >> 28) * sc_half;
#endif
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * latent_dim) + xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                         fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, acc[m]))))))));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float s = acc[m];
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        if (sub_lane == 0) {
            inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row] =
                nc_f32_to_bf16_dev(d_clamped_relu2(s, clamp_scale, inv_clamp));
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_grouped(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    const int cnt  = grp.count;
    if (row >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = grp.w2_scale + (int64_t)row * n_blocks;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
            const uint32_t k0 = p & 0x7777u;
            const uint32_t lo0 = nc_prmt_u32(0x40008000u, 0x4000c080u, k0);
            uint32_t hi0 = nc_prmt_u32(0x40403f00u, 0x41414040u, k0);
            hi0 |= (nc_prmt_u32(0x80808080u, 0x80808080u, p) << 1) & 0x80808080u;
            const uint32_t p01 = __byte_perm(lo0, hi0, 0x5140u);
            const uint32_t p23 = __byte_perm(lo0, hi0, 0x7362u);
            const uint32_t n1 = p >> 16;
            const uint32_t k1 = n1 & 0x7777u;
            const uint32_t lo1 = nc_prmt_u32(0x40008000u, 0x4000c080u, k1);
            uint32_t hi1 = nc_prmt_u32(0x40403f00u, 0x41414040u, k1);
            hi1 |= (nc_prmt_u32(0x80808080u, 0x80808080u, n1) << 1) & 0x80808080u;
            const uint32_t p45 = __byte_perm(lo1, hi1, 0x5140u);
            const uint32_t p67 = __byte_perm(lo1, hi1, 0x7362u);
            float w0 = __uint_as_float(p01 << 16)         * sc_half;
            float w1 = __uint_as_float(p01 & 0xffff0000u) * sc_half;
            float w2 = __uint_as_float(p23 << 16)         * sc_half;
            float w3 = __uint_as_float(p23 & 0xffff0000u) * sc_half;
            float w4 = __uint_as_float(p45 << 16)         * sc_half;
            float w5 = __uint_as_float(p45 & 0xffff0000u) * sc_half;
            float w6 = __uint_as_float(p67 << 16)         * sc_half;
            float w7 = __uint_as_float(p67 & 0xffff0000u) * sc_half;
#else
            float w0 = d_e2m1_2x_reg(p)       * sc_half;
            float w1 = d_e2m1_2x_reg(p >> 4)  * sc_half;
            float w2 = d_e2m1_2x_reg(p >> 8)  * sc_half;
            float w3 = d_e2m1_2x_reg(p >> 12) * sc_half;
            float w4 = d_e2m1_2x_reg(p >> 16) * sc_half;
            float w5 = d_e2m1_2x_reg(p >> 20) * sc_half;
            float w6 = d_e2m1_2x_reg(p >> 24) * sc_half;
            float w7 = d_e2m1_2x_reg(p >> 28) * sc_half;
#endif
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(inter_in + (int64_t)(grp.tok_offset + m) * inter_dim) + xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                         fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, acc[m]))))))));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            int tok = group_tok_ids[grp.tok_offset + m];
            float wt = group_weights[grp.tok_offset + m];
            atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], s * wt);
        }
    }
}

void nc_mxfp4_w1_act_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    __nv_bfloat16* inter_out,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream) {
    if (n_groups <= 0 || inter_dim <= 0) return;
    dim3 g1((inter_dim + 15) / 16, n_groups);
    k_mxfp4_w1_act_grouped<<<g1, 128, 0, stream>>>(
        latent_in, d_groups, d_group_tok_ids, inter_out,
        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
}

// ---- UP nc_kernels.cu:4142-4653
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
__device__ __forceinline__ uint32_t nc_smem_u32(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void nc_ldsm4(uint32_t (&r)[4], const void* src_smem) {
    const uint32_t a = nc_smem_u32(src_smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void nc_mma_mxfp8_m16n8k32(float (&d)[4], const uint32_t (&a)[4],
                                                      uint32_t b0, uint32_t b1,
                                                      uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
__device__ __forceinline__ uint32_t nc_pack_e4m3x4(float f0, float f1, float f2, float f3) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(lo) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(hi) : "f"(f2), "f"(f3));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void nc_amax_to_ue8m0(float amax, uint8_t& ue8m0, float& inv) {
    if (amax > 0.0f) {
        const float req = amax * (1.0f / 448.0f);
        const uint32_t u = __float_as_uint(req);
        int e = (int)((u >> 23) & 0xFFu) - 127;
        if ((u & 0x007FFFFFu) != 0u) ++e;
        e = max(-126, min(126, e));
        ue8m0 = (uint8_t)(e + 127);
        inv = __uint_as_float((uint32_t)(127 - e) << 23);
    } else {
        ue8m0 = 1u;
        inv = 0.0f;
    }
}
__device__ __forceinline__ uint8_t nc_e2m1_to_e4m3_u8(uint32_t nib) {
    static constexpr uint8_t LUT[16] = {
        0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,
        0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC
    };
    return LUT[nib & 15u];
}
#endif

// Tensor Core Grouped Prefill W1+ReLU^2 (sm_120a native mxf8f6f4 block-scaled MMA, sm_80..sm_90 WMMA BF16)
__global__ void __launch_bounds__(64, 8) k_mxfp4_w1_tc_grouped(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int lane = tid & 31;
    const int cnt  = grp.count;
    if (row0 >= inter_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    __syncthreads();

    __shared__ uint8_t s_A_q[16][32];
    __shared__ uint8_t s_A_sc[16];
    __shared__ uint8_t s_W_q[32][32];
    __shared__ uint8_t s_W_sc[32];

    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int lm     = lane >> 3;
    const int l8     = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;
    const int n_blocks = latent_dim >> 5;

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int ql = tid & 3;
                float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                float amax = 0.0f;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        latent_in + (int64_t)s_toks[t0 + r] * latent_dim + blk * 32 + ql * 8));
                    float2 p0 = nc_bf162_to_f32x2_dev(v.x);
                    float2 p1 = nc_bf162_to_f32x2_dev(v.y);
                    float2 p2 = nc_bf162_to_f32x2_dev(v.z);
                    float2 p3 = nc_bf162_to_f32x2_dev(v.w);
                    f[0] = p0.x; f[1] = p0.y; f[2] = p1.x; f[3] = p1.y;
                    f[4] = p2.x; f[5] = p2.y; f[6] = p3.x; f[7] = p3.y;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                uint8_t ue8 = 1u;
                float inv = 0.0f;
                nc_amax_to_ue8m0(amax, ue8, inv);
                if (ql == 0) s_A_sc[r] = ue8;
                *reinterpret_cast<uint2*>(&s_A_q[r][ql * 8]) = make_uint2(
                    nc_pack_e4m3x4(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv),
                    nc_pack_e4m3x4(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv));
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < inter_dim) {
                    if (half == 0) s_W_sc[rr] = __ldg(grp.w1_scale + (int64_t)gr * n_blocks + blk);
                    const uint8_t* wp = grp.w1_packed + (int64_t)gr * (latent_dim >> 1) + blk * 16 + half * 8;
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        uint32_t out0 = (uint32_t)nc_e2m1_to_e4m3_u8(p) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 4) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 8) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 12) << 24);
                        uint32_t out1 = (uint32_t)nc_e2m1_to_e4m3_u8(p >> 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 20) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 24) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 28) << 24);
                        *reinterpret_cast<uint2*>(&s_W_q[rr][half * 16 + u * 8]) = make_uint2(out0, out1);
                    }
                } else {
                    if (half == 0) s_W_sc[rr] = 1u;
                    *reinterpret_cast<uint4*>(&s_W_q[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            uint32_t a[4], bq[4];
            nc_ldsm4(a,  &s_W_q[wid * 16 + 8 * (lm & 1) + l8][(lm >> 1) * 16]);
            nc_ldsm4(bq, &s_A_q[8 * (lm >> 1) + l8][16 * (lm & 1)]);
            const uint32_t sfa  = (uint32_t)s_W_sc[wid * 16 + tidx_a];
            const uint32_t sfb0 = (uint32_t)s_A_sc[g];
            const uint32_t sfb1 = (uint32_t)s_A_sc[8 + g];
            nc_mma_mxfp8_m16n8k32(acc0, a, bq[0], bq[1], sfa, sfb0);
            nc_mma_mxfp8_m16n8k32(acc1, a, bq[2], bq[3], sfa, sfb1);
            __syncthreads();
        }

        const int r0 = row0 + wid * 16 + g;
        const int r1 = r0 + 8;
        const int c0 = 2 * tig;
        const int c1 = c0 + 1;
        if (r0 < inter_dim) {
            if (c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c0) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[0], clamp_scale, inv_clamp));
            if (c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c1) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[1], clamp_scale, inv_clamp));
            if (8 + c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c0) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[0], clamp_scale, inv_clamp));
            if (8 + c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c1) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[1], clamp_scale, inv_clamp));
        }
        if (r1 < inter_dim) {
            if (c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c0) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[2], clamp_scale, inv_clamp));
            if (c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c1) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[3], clamp_scale, inv_clamp));
            if (8 + c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c0) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[2], clamp_scale, inv_clamp));
            if (8 + c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c1) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[3], clamp_scale, inv_clamp));
        }
    }
#elif !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int cnt  = grp.count;
    if (row0 >= inter_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    __syncthreads();

    __shared__ __nv_bfloat16 s_A[16][32];
    __shared__ __nv_bfloat16 s_W[32][32];
    __shared__ float s_C[16][32];

    const int n_blocks = latent_dim >> 5;
    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
        nvcuda::wmma::fill_fragment(c_frag, 0.0f);

        for (int blk = 0; blk < n_blocks; ++blk) {
            // 1. Load s_A[16][32] (64 threads -> 8 uint4s/warp = 16x32 BF16)
            {
                const int r = tid >> 2;          // 0..15 (token)
                const int c = (tid & 3) << 3;    // 0,8,16,24
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        latent_in + (int64_t)s_toks[t0 + r] * latent_dim + blk * 32 + c));
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = v;
                } else {
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = make_uint4(0, 0, 0, 0);
                }
            }
            // 2. Dequantize 32 rows x 32 MXFP4 weights into s_W[32][32] (2 threads per row -> 16 weights/thread)
            {
                const int rr = tid >> 1;         // 0..31 (row)
                const int half = tid & 1;        // 0 or 1 (16 weights = 8 bytes)
                const int gr = row0 + rr;
                if (gr < inter_dim) {
                    const uint8_t* wp = grp.w1_packed + (int64_t)gr * (latent_dim >> 1) + blk * 16 + half * 8;
                    const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(grp.w1_scale + (int64_t)gr * n_blocks + blk));
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            s_W[rr][half * 16 + u * 8 + b] = nc_f32_to_bf16_dev(d_e2m1_2x_reg(p >> (b * 4)) * sc_half);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16 + 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a0, &s_A[0][0], 32);
            nvcuda::wmma::load_matrix_sync(b0, &s_W[wid * 16][0], 32);
            nvcuda::wmma::mma_sync(c_frag, a0, b0, c_frag);
            nvcuda::wmma::load_matrix_sync(a1, &s_A[0][16], 32);
            nvcuda::wmma::load_matrix_sync(b1, &s_W[wid * 16][16], 32);
            nvcuda::wmma::mma_sync(c_frag, a1, b1, c_frag);
            __syncthreads();
        }

        nvcuda::wmma::store_matrix_sync(&s_C[0][wid * 16], c_frag, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < tc * 32; idx += 64) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (row0 + c < inter_dim) {
                inter_out[(int64_t)(grp.tok_offset + t0 + r) * inter_dim + row0 + c] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(s_C[r][c], clamp_scale, inv_clamp));
            }
        }
        __syncthreads();
    }
#else
    (void)latent_in; (void)groups; (void)group_tok_ids; (void)inter_out;
    (void)inter_dim; (void)latent_dim; (void)clamp_scale; (void)inv_clamp;
#endif
}

__global__ void __launch_bounds__(64, 8) k_mxfp4_w2_tc_grouped(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int cnt  = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    __shared__ float s_wts[64];
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wts[tid]  = group_weights[grp.tok_offset + tid];
    }
    __syncthreads();

    __shared__ uint8_t s_A_q[16][32];
    __shared__ uint8_t s_A_sc[16];
    __shared__ uint8_t s_W_q[32][32];
    __shared__ uint8_t s_W_sc[32];

    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int lm     = lane >> 3;
    const int l8     = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;
    const int n_blocks = inter_dim >> 5;

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int ql = tid & 3;
                float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                float amax = 0.0f;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        inter_in + (int64_t)(grp.tok_offset + t0 + r) * inter_dim + blk * 32 + ql * 8));
                    float2 p0 = nc_bf162_to_f32x2_dev(v.x);
                    float2 p1 = nc_bf162_to_f32x2_dev(v.y);
                    float2 p2 = nc_bf162_to_f32x2_dev(v.z);
                    float2 p3 = nc_bf162_to_f32x2_dev(v.w);
                    f[0] = p0.x; f[1] = p0.y; f[2] = p1.x; f[3] = p1.y;
                    f[4] = p2.x; f[5] = p2.y; f[6] = p3.x; f[7] = p3.y;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                uint8_t ue8 = 1u;
                float inv = 0.0f;
                nc_amax_to_ue8m0(amax, ue8, inv);
                if (ql == 0) s_A_sc[r] = ue8;
                *reinterpret_cast<uint2*>(&s_A_q[r][ql * 8]) = make_uint2(
                    nc_pack_e4m3x4(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv),
                    nc_pack_e4m3x4(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv));
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < latent_dim) {
                    if (half == 0) s_W_sc[rr] = __ldg(grp.w2_scale + (int64_t)gr * n_blocks + blk);
                    const uint8_t* wp = grp.w2_packed + (int64_t)gr * (inter_dim >> 1) + blk * 16 + half * 8;
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        uint32_t out0 = (uint32_t)nc_e2m1_to_e4m3_u8(p) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 4) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 8) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 12) << 24);
                        uint32_t out1 = (uint32_t)nc_e2m1_to_e4m3_u8(p >> 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 20) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 24) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 28) << 24);
                        *reinterpret_cast<uint2*>(&s_W_q[rr][half * 16 + u * 8]) = make_uint2(out0, out1);
                    }
                } else {
                    if (half == 0) s_W_sc[rr] = 1u;
                    *reinterpret_cast<uint4*>(&s_W_q[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            uint32_t a[4], bq[4];
            nc_ldsm4(a,  &s_W_q[wid * 16 + 8 * (lm & 1) + l8][(lm >> 1) * 16]);
            nc_ldsm4(bq, &s_A_q[8 * (lm >> 1) + l8][16 * (lm & 1)]);
            const uint32_t sfa  = (uint32_t)s_W_sc[wid * 16 + tidx_a];
            const uint32_t sfb0 = (uint32_t)s_A_sc[g];
            const uint32_t sfb1 = (uint32_t)s_A_sc[8 + g];
            nc_mma_mxfp8_m16n8k32(acc0, a, bq[0], bq[1], sfa, sfb0);
            nc_mma_mxfp8_m16n8k32(acc1, a, bq[2], bq[3], sfa, sfb1);
            __syncthreads();
        }

        const int r0 = row0 + wid * 16 + g;
        const int r1 = r0 + 8;
        const int c0 = 2 * tig;
        const int c1 = c0 + 1;
        if (r0 < latent_dim) {
            if (c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c0] * latent_dim + r0], s_wts[t0 + c0] * acc0[0]);
            if (c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c1] * latent_dim + r0], s_wts[t0 + c1] * acc0[1]);
            if (8 + c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c0] * latent_dim + r0], s_wts[t0 + 8 + c0] * acc1[0]);
            if (8 + c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c1] * latent_dim + r0], s_wts[t0 + 8 + c1] * acc1[1]);
        }
        if (r1 < latent_dim) {
            if (c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c0] * latent_dim + r1], s_wts[t0 + c0] * acc0[2]);
            if (c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c1] * latent_dim + r1], s_wts[t0 + c1] * acc0[3]);
            if (8 + c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c0] * latent_dim + r1], s_wts[t0 + 8 + c0] * acc1[2]);
            if (8 + c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c1] * latent_dim + r1], s_wts[t0 + 8 + c1] * acc1[3]);
        }
    }
#elif !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int cnt  = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    __shared__ float s_wts[64];
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wts[tid]  = group_weights[grp.tok_offset + tid];
    }
    __syncthreads();

    __shared__ __nv_bfloat16 s_A[16][32];
    __shared__ __nv_bfloat16 s_W[32][32];
    __shared__ float s_C[16][32];

    const int n_blocks = inter_dim >> 5;
    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
        nvcuda::wmma::fill_fragment(c_frag, 0.0f);

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int c = (tid & 3) << 3;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        inter_in + (int64_t)(grp.tok_offset + t0 + r) * inter_dim + blk * 32 + c));
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = v;
                } else {
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = make_uint4(0, 0, 0, 0);
                }
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < latent_dim) {
                    const uint8_t* wp = grp.w2_packed + (int64_t)gr * (inter_dim >> 1) + blk * 16 + half * 8;
                    const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(grp.w2_scale + (int64_t)gr * n_blocks + blk));
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            s_W[rr][half * 16 + u * 8 + b] = nc_f32_to_bf16_dev(d_e2m1_2x_reg(p >> (b * 4)) * sc_half);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16 + 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a0, &s_A[0][0], 32);
            nvcuda::wmma::load_matrix_sync(b0, &s_W[wid * 16][0], 32);
            nvcuda::wmma::mma_sync(c_frag, a0, b0, c_frag);
            nvcuda::wmma::load_matrix_sync(a1, &s_A[0][16], 32);
            nvcuda::wmma::load_matrix_sync(b1, &s_W[wid * 16][16], 32);
            nvcuda::wmma::mma_sync(c_frag, a1, b1, c_frag);
            __syncthreads();
        }

        nvcuda::wmma::store_matrix_sync(&s_C[0][wid * 16], c_frag, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < tc * 32; idx += 64) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (row0 + c < latent_dim) {
                atomicAdd(&latent_accum[(int64_t)s_toks[t0 + r] * latent_dim + row0 + c], s_wts[t0 + r] * s_C[r][c]);
            }
        }
        __syncthreads();
    }
#else
    (void)inter_in; (void)groups; (void)group_tok_ids; (void)group_weights;
    (void)latent_accum; (void)latent_dim; (void)inter_dim;
#endif
}

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids, const float* d_group_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream,
    bool use_tc) {
    if (n_groups <= 0) return;
#if defined(STRATA_USE_HIP)
    use_tc = false;  // the WMMA grouped kernels are compiled out (empty) on HIP
#endif
    if (use_tc && (latent_dim & 31) == 0 && (inter_dim & 31) == 0) {
        dim3 g1((inter_dim + 31) / 32, n_groups);
        k_mxfp4_w1_tc_grouped<<<g1, 64, 0, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_scratch,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);

        dim3 g2((latent_dim + 31) / 32, n_groups);
        k_mxfp4_w2_tc_grouped<<<g2, 64, 0, stream>>>(
            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
            latent_dim, inter_dim);
        return;
    }
    dim3 g1((inter_dim + 15) / 16, n_groups);
    k_mxfp4_w1_act_grouped<<<g1, 128, 0, stream>>>(
        latent_in, d_groups, d_group_tok_ids, inter_scratch,
        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);

    dim3 g2((latent_dim + 3) / 4, n_groups);
    k_mxfp4_w2_accum_grouped<<<g2, 128, 0, stream>>>(
        inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
        latent_dim, inter_dim);
}

// ============================================================================
// NANO: verify-window replay rows (state.hpp kGdpReplay): per GDP layer and window row, the pre-conv q|k|v (bf16, conv
// channel order q 3072, k 9216, v 4608) and the gate inputs (alpha 24, beta 72) as F32 (exact copies of the bf16 values).
// window_ro_save packs them; commit_replay unpacks the first `keep` rows and runs the same conv + recurrence as `update`.
// ============================================================================
__global__ void k_gdp_replay_pack(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                                  const __nv_bfloat16* __restrict__ v, const __nv_bfloat16* __restrict__ decay,
                                  const __nv_bfloat16* __restrict__ beta, uint8_t* __restrict__ replay, int row0,
                                  int dq, int dk, int dv, int dd, int db, size_t row_bytes, unsigned f32) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    uint8_t* row = replay + (size_t)(row0 + t) * row_bytes;
    __nv_bfloat16* conv_in = reinterpret_cast<__nv_bfloat16*>(row);
    float* gates = reinterpret_cast<float*>(row + (size_t)(dq + dk + dv) * 2);
    if (c < dq) conv_in[c] = q[(int64_t)t * dq + c];
    else if (c < dq + dk) conv_in[c] = k[(int64_t)t * dk + (c - dq)];
    else if (c < dq + dk + dv) conv_in[c] = v[(int64_t)t * dv + (c - dq - dk)];
    else if (c < dq + dk + dv + dd) gates[c - dq - dk - dv] = gdp_gate(decay, (int64_t)t * dd + (c - dq - dk - dv), f32);
    else if (c < dq + dk + dv + dd + db) gates[c - dq - dk - dv] = gdp_gate(beta, (int64_t)t * db + (c - dq - dk - dv - dd), f32);
}

__device__ __forceinline__ void gdp_put_gate(__nv_bfloat16* p, int64_t i, float v, unsigned f32) {
    if (f32 & 1u) reinterpret_cast<float*>(p)[i] = v;
    else p[i] = nc_f32_to_bf16_dev(v);
}
__global__ void k_gdp_replay_unpack(const uint8_t* __restrict__ replay, int row0, __nv_bfloat16* __restrict__ q,
                                    __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ v,
                                    __nv_bfloat16* __restrict__ decay, __nv_bfloat16* __restrict__ beta,
                                    int dq, int dk, int dv, int dd, int db, size_t row_bytes, unsigned f32) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint8_t* row = replay + (size_t)(row0 + t) * row_bytes;
    const __nv_bfloat16* conv_in = reinterpret_cast<const __nv_bfloat16*>(row);
    const float* gates = reinterpret_cast<const float*>(row + (size_t)(dq + dk + dv) * 2);
    if (c < dq) q[(int64_t)t * dq + c] = conv_in[c];
    else if (c < dq + dk) k[(int64_t)t * dk + (c - dq)] = conv_in[c];
    else if (c < dq + dk + dv) v[(int64_t)t * dv + (c - dq - dk)] = conv_in[c];
    else if (c < dq + dk + dv + dd) gdp_put_gate(decay, (int64_t)t * dd + (c - dq - dk - dv), gates[c - dq - dk - dv], f32);
    else if (c < dq + dk + dv + dd + db) gdp_put_gate(beta, (int64_t)t * db + (c - dq - dk - dv - dd), gates[c - dq - dk - dv], f32);
}

// Both ways where a row is a plain copy (F32 gates, every part and the row a multiple of 16 bytes): 16 bytes a thread
struct ReplayParts { uint4* p[5]; int n[5]; };   // q, k, v, decay, beta: [T][n] uint4
template <bool PACK>
__global__ void __launch_bounds__(256) k_gdp_replay_copy(uint4* replay, ReplayParts s, int row_u4) {
    int c = (int)(blockIdx.x * 256u + threadIdx.x), i = 0;
    const int t = blockIdx.y;
    uint4* row = replay + (int64_t)t * row_u4 + c;
    while (i < 5 && c >= s.n[i]) { c -= s.n[i]; ++i; }
    if (i == 5) return;
    uint4* part = s.p[i] + (int64_t)t * s.n[i] + c;
    if (PACK) *row = *part;
    else *part = *row;
}
static bool replay_copy(bool pack, const void* replay, int row0, int T, const void* const (&p)[5], const int (&bytes)[5], size_t row_bytes, cudaStream_t st) {
    ReplayParts s;
    uintptr_t al = reinterpret_cast<uintptr_t>(replay) | row_bytes;
    int n = 0;
    for (int i = 0; i < 5; ++i) {
        al |= reinterpret_cast<uintptr_t>(p[i]) | (unsigned) bytes[i];
        s.p[i] = static_cast<uint4*>(const_cast<void*>(p[i]));
        n += s.n[i] = bytes[i] / 16;
    }
    if ((al & 15u) != 0) return false;
    uint4* rows = static_cast<uint4*>(const_cast<void*>(replay)) + (size_t) row0 * (row_bytes / 16);
    const auto k = pack ? k_gdp_replay_copy<true> : k_gdp_replay_copy<false>;
    k<<<dim3((unsigned) ((n + 255) / 256), (unsigned) T), 256, 0, st>>>(rows, s, (int) (row_bytes / 16));
    return true;
}

void nano_gdp_replay_pack(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                          const __nv_bfloat16* decay, const __nv_bfloat16* beta, void* replay, int row0, int T,
                          int dq, int dk, int dv, int dd, int db, size_t row_bytes, cudaStream_t stream, unsigned f32) {
    if ((f32 & 1u) && replay_copy(true, replay, row0, T, {q, k, v, decay, beta}, {2 * dq, 2 * dk, 2 * dv, 4 * dd, 4 * db}, row_bytes, stream)) return;
    const int n = dq + dk + dv + dd + db;
    k_gdp_replay_pack<<<dim3((n + 255) / 256, T), 256, 0, stream>>>(q, k, v, decay, beta, static_cast<uint8_t*>(replay), row0,
                                                                    dq, dk, dv, dd, db, row_bytes, f32);
}

void nano_gdp_replay_unpack(const void* replay, int row0, int T, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
                            __nv_bfloat16* decay, __nv_bfloat16* beta, int dq, int dk, int dv, int dd, int db,
                            size_t row_bytes, cudaStream_t stream, unsigned f32) {
    if ((f32 & 1u) && replay_copy(false, replay, row0, T, {q, k, v, decay, beta}, {2 * dq, 2 * dk, 2 * dv, 4 * dd, 4 * db}, row_bytes, stream)) return;
    const int n = dq + dk + dv + dd + db;
    k_gdp_replay_unpack<<<dim3((n + 255) / 256, T), 256, 0, stream>>>(static_cast<const uint8_t*>(replay), row0, q, k, v, decay, beta,
                                                                      dq, dk, dv, dd, db, row_bytes, f32);
}


// ============================================================================
// NANO: the dense Q8_0 linears on the Qwen4 engine's own kernels (not UP's).  The same entry points the Qwen4 layer
// code calls for its Q8_0 projections:
//   * T <= kVerifyNarrowT (8, decode / verify windows): q8_1 activation blocks (the layout and the math of
//     strata::kernels::native_quantize_q8_1, read from the bf16 rows here) and strata::kernels::native_mmvq (llama.cpp's
//     MMVQ; Q8_0 x 8 columns takes the RDNA WMMA int8 kernel under STRATA_HIP_FAST_DEC / STRATA_RDNA_Q6K, as in Qwen4).
//   * T > 8 (prompt): the weight dequantized to bf16 by strata::kernels::dequant_bf16 into the scratch (UP's prompt
//     path dequantizes to bf16 too), and strata_wmma_gemm_bf16 - the matrix-core GEMM Gemm::bf16 runs under
//     STRATA_WMMA_GEMM=1 (src/prefill/wmma_gemm.cu; gfx12 -> hip_unsloth_wmma_gemm_bf16), FP32 out, rounded to bf16.
//     STRATA_WMMA_GEMM unset / 0: false, the caller keeps UP's dequant + hipBLAS path (nc_linear).
// ============================================================================
namespace {
struct NanoQ81 {   // native_mmvq.cu Q81Block: fp16 scale and sum, 32 int8
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(NanoQ81) == 36, "q8_1 block is 36 bytes");

// native_quantize_q8_1_kernel (native_mmvq.cu) on bf16 inputs: one thread per value, a warp per 32-value block
__global__ void __launch_bounds__(256) k_nano_quant_q8_1(const __nv_bfloat16* __restrict__ x, NanoQ81* __restrict__ y, int n, bool h16) {
#pragma clang fp reciprocal(off)
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i >= n) return;   // n is a multiple of 32: only whole warps return
    const float xi = nano_ld16(x + i, h16);
    const float amax = lanes::lane_fmax(fabsf(xi)), sum = lanes::lane_sum(xi);
    float d;
    if (amax >= 1e-30f) d = lanes::div_const<127>(amax);
    else d = amax / 127.0f;   // a NaN, or a quotient that may be denormal
    d = strata::kernels::q8_1_finite(d);
    y[i >> 5].qs[i & 31] = strata::kernels::q8_1_quant(xi, d, amax);
    if ((i & 31) == 0) y[i >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}

__global__ void k_nano_f32_to_bf16_2d(const float* __restrict__ in, int64_t ldi, __nv_bfloat16* __restrict__ out, int64_t ldo,
                                      int rows, int cols, float act, bool h16) {   // act > 0: the clamped ReLU^2 of the sum first
    const int c = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    const int r = (int) blockIdx.y;
    if (c >= cols || r >= rows) return;
    float v = in[(int64_t) r * ldi + c];
    if (act > 0.0f) v = d_clamped_relu2_fp32(v, act, 1.0f / act);
    nano_st16(out + (int64_t) r * ldo + c, v, h16);
}

// FIX E1: k_nano_f32_to_bf16_2d's conversion, each column into its split buffer (row r0 + r, column c0 + c of the [T][N] product)
__global__ void k_nano_f32_to_bf16_split(const float* __restrict__ in, int64_t ldi, NanoSplit6 sp, int r0, int c0, int rows, int cols) {
    const int c = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    const int r = (int) blockIdx.y;
    if (c >= cols || r >= rows) return;
    int col = c0 + c, i = 0;
    while (i < 5 && col >= sp.d[i]) { col -= sp.d[i]; ++i; }
    const float v = in[(int64_t) r * ldi + c];
    if ((sp.wide >> i) & 1u) reinterpret_cast<float*>(sp.o[i])[(int64_t) (r0 + r) * sp.d[i] + col] = v;
    else if ((sp.half >> i) & 1u) reinterpret_cast<__half*>(sp.o[i])[(int64_t) (r0 + r) * sp.d[i] + col] = nano_f32_to_half(v);
    else sp.o[i][(int64_t) (r0 + r) * sp.d[i] + col] = nc_f32_to_bf16_dev(v);
}
__global__ void __launch_bounds__(256) k_nano_bf16_to_f16_8(uint4* x, int64_t n8) {   // 8 values a thread
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n8) return;
    float v[8];
    nano_ld168(x[i], false, v);
    x[i] = nano_st168(v, true);
}
__global__ void k_nano_bf16_to_f16(__nv_bfloat16* x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) reinterpret_cast<__half*>(x)[i] = nano_f32_to_half(nc_bf16_to_f32_dev(x[i]));
}

// The kernels above for columns in fours (every boundary, the strides and the pointers with them): 4 values a thread
template <bool ACT, bool H16>
__global__ void __launch_bounds__(256) k_nano_f32_to_16_2d4(const float4* __restrict__ in, int64_t ldi4, uint2* __restrict__ out, int64_t ldo4, int cols4, float act,
                                                            float inv_act) {
    const int c = (int)(blockIdx.x * 256u + threadIdx.x), r = blockIdx.y;
    if (c >= cols4) return;
    float4 v = in[r * ldi4 + c];
    if (ACT) {
        v.x = d_clamped_relu2_fp32(v.x, act, inv_act); v.y = d_clamped_relu2_fp32(v.y, act, inv_act);
        v.z = d_clamped_relu2_fp32(v.z, act, inv_act); v.w = d_clamped_relu2_fp32(v.w, act, inv_act);
    }
    out[r * ldo4 + c] = make_uint2(nano_st162(v.x, v.y, H16), nano_st162(v.z, v.w, H16));
}
__global__ void __launch_bounds__(256) k_nano_f32_to_split4(const float4* __restrict__ in, int64_t ldi4, NanoSplit6 sp, int r0, int c0, int cols4) {
    const int c = (int)(blockIdx.x * 256u + threadIdx.x), r = blockIdx.y;
    if (c >= cols4) return;
    int col = c0 + 4 * c, i = 0;
    while (i < 5 && col >= sp.d[i]) { col -= sp.d[i]; ++i; }
    const float4 v = in[r * ldi4 + c];
    const int64_t at = ((int64_t)(r0 + r) * sp.d[i] + col) >> 2;
    if ((sp.wide >> i) & 1u) reinterpret_cast<float4*>(sp.o[i])[at] = v;
    else {
        const bool h = ((sp.half >> i) & 1u) != 0;
        reinterpret_cast<uint2*>(sp.o[i])[at] = make_uint2(nano_st162(v.x, v.y, h), nano_st162(v.z, v.w, h));
    }
}
static bool split_in_fours(const NanoSplit6& sp, int cols_end) {   // the parts the columns up to cols_end reach
    int at = 0;
    for (int i = 0; i < 6 && at < cols_end; at += sp.d[i++])
        if ((sp.d[i] & 3) != 0 || (reinterpret_cast<uintptr_t>(sp.o[i]) & 15u) != 0) return false;
    return true;
}

static void nano_f32_rows_to_split(const float* in, int64_t ldi, const NanoSplit6& sp, int r0, int c0, int rows, int cols, cudaStream_t st) {
    for (int a = 0; a < rows; a += 65535) {
        const int rr = std::min(65535, rows - a);
        if (((ldi | c0 | cols) & 3) == 0 && nano_al16(in) && split_in_fours(sp, c0 + cols)) {
            k_nano_f32_to_split4<<<dim3((unsigned) ((cols / 4 + 255) / 256), (unsigned) rr), 256, 0, st>>>(reinterpret_cast<const float4*>(in + (int64_t) a * ldi), ldi / 4,
                                                                                                         sp, r0 + a, c0, cols / 4);
            continue;
        }
        k_nano_f32_to_bf16_split<<<dim3((unsigned) ((cols + 255) / 256), (unsigned) rr), 256, 0, st>>>(in + (int64_t) a * ldi, ldi, sp, r0 + a,
                                                                                                         c0, rr, cols);
    }
}

void nano_f32_rows_to_bf16(const float* in, int64_t ldi, __nv_bfloat16* out, int64_t ldo, int rows, int cols, cudaStream_t st, float act = 0.0f) {
    for (int r0 = 0; r0 < rows; r0 += 65535) {
        const int rr = std::min(65535, rows - r0);
        if (((ldi | ldo | cols) & 3) == 0 && nano_al16(in) && (reinterpret_cast<uintptr_t>(out) & 7u) == 0) {
            const bool h = nano_act_f16();
            const auto k = act > 0.0f ? (h ? k_nano_f32_to_16_2d4<true, true> : k_nano_f32_to_16_2d4<true, false>)
                                      : (h ? k_nano_f32_to_16_2d4<false, true> : k_nano_f32_to_16_2d4<false, false>);
            k<<<dim3((unsigned) ((cols / 4 + 255) / 256), (unsigned) rr), 256, 0, st>>>(reinterpret_cast<const float4*>(in + (int64_t) r0 * ldi), ldi / 4,
                reinterpret_cast<uint2*>(out + (int64_t) r0 * ldo), ldo / 4, cols / 4, act, act > 0.0f ? 1.0f / act : 0.0f);
            continue;
        }
        k_nano_f32_to_bf16_2d<<<dim3((unsigned) ((cols + 255) / 256), (unsigned) rr), 256, 0, st>>>(
            in + (int64_t) r0 * ldi, ldi, out + (int64_t) r0 * ldo, ldo, rr, cols, act, nano_act_f16());
    }
}

int g_nano_lin_mode = [] {   // STRATA_NANO_LIN_MODE=0 UP / 1 new (debug); unset = live (-1)
    const char* v = std::getenv("STRATA_NANO_LIN_MODE");
    return v != nullptr && v[0] != 0 ? std::atoi(v) : -1;
}();
bool nano_wmma_env() {   // Gemm::bf16's switch: STRATA_WMMA_GEMM on, STRATA_WMMA_BF16 not 0
    static const bool on = [] {
        const char* v = std::getenv("STRATA_WMMA_GEMM");
        const char* b = std::getenv("STRATA_WMMA_BF16");
        return v && v[0] != 0 && v[0] != '0' && (!b || (b[0] != 0 && b[0] != '0'));
    }();
    return on;
}
}  // namespace

void nano_bf16_to_f16(__nv_bfloat16* x, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    if ((n & 7) == 0 && nano_al16(x)) k_nano_bf16_to_f16_8<<<(unsigned) ((n / 8 + 255) / 256), 256, 0, st>>>(reinterpret_cast<uint4*>(x), n / 8);
    else k_nano_bf16_to_f16<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(x, n);
}
bool nano_prompt_wmma() { return nano_wmma_env() && nano_dsa_wmma_on(); }
void nano_linear_set_mode(int mode) { g_nano_lin_mode = mode; }
bool nano_q8x_on() {   // STRATA_NANO_Q8X=0: decode's Q8_0 linears on int8 activations (native_mmvq) again
    static const bool on = [] { const char* e = std::getenv("STRATA_NANO_Q8X"); return e == nullptr || e[0] != '0'; }();
    return on;
}
int nano_linear_mode() { return g_nano_lin_mode; }

void nano_quant_q8_1(const __nv_bfloat16* x, void* xq, int T, int K, cudaStream_t stream) {
    const int n = T * K;
    k_nano_quant_q8_1<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(x, static_cast<NanoQ81*>(xq), n, nano_act_f16());
}

// columns [n0, n0 + n) of the product written by the GEMM in the formats of C or of the split; false: not taken, nothing written
static bool nano_gemm_to_parts(const __nv_bfloat16* A, const __nv_bfloat16* Wd, __nv_bfloat16* C, const NanoSplit6* split, int T, int n, int N, int K,
                               int n0, bool h16, cudaStream_t st) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    strata::kernels::hip_unsloth::GemmParts y{{C}, {N}, h16 ? 1u : 0u, 0u, n0};
    if (split != nullptr) {
        for (int i = 0; i < 6; ++i) { y.o[i] = split->o[i]; y.d[i] = split->d[i]; }
        y.half = split->half;
        y.wide = split->wide;
    }
    if (strata_wmma_gemm_parts(h16, reinterpret_cast<const uint16_t*>(A), reinterpret_cast<const uint16_t*>(Wd), y, T, n, K, st)) return true;
    (void) cudaGetLastError();
#else
    (void) A; (void) Wd; (void) C; (void) split; (void) T; (void) n; (void) N; (void) K; (void) n0; (void) h16; (void) st;
#endif
    return false;
}

bool nano_q8_linear(const __nv_bfloat16* A, const NcLinearWeight& W, __nv_bfloat16* C, float* Cf, int T, const NanoLinBufs& b,
                    cudaStream_t stream, bool xq_ready, const NanoSplit6* split, float act) {
    if (cudaPeekAtLastError() == cudaErrorNotReady) cudaGetLastError();   // a stream query's answer, not a failure: the checks below would refuse the product
    if (W.qtype != NcQuantType::Q8_0 || W.raw == nullptr || g_nano_lin_mode == 0 || T < 1) return false;
    const int N = W.N, K = W.K;
    if (K % 32 != 0) return false;
    if (T <= kNanoNarrowT) {
        if (nano_q8x_on()) {   // bf16 activations, F32 sums, one launch; b.xq is not filled, so what it declines quantises for itself
            if (stream != nullptr && nano_q8x_linear(A, W.raw, K, N, T, C, Cf, split, stream, act)) return true;
            xq_ready = false;
        }
        if (b.xq == nullptr || (size_t) T * (size_t) (K / 32) * sizeof(NanoQ81) > b.xq_bytes) return false;
        if (Cf == nullptr && (b.f32 == nullptr || (size_t) T * (size_t) N > b.f32_elems)) return false;
        if (stream == nullptr) return false;   // native_mmvq takes an explicit stream only
        if (!xq_ready) nano_quant_q8_1(A, b.xq, T, K, stream);
        float* y = Cf ? Cf : b.f32;
        try {
            strata::kernels::native_mmvq(8, W.raw, b.xq, y, K, N, T, stream);
        } catch (const std::exception& e) {   // its checks throw (pointer alignment, a launch error): UP's path rewrites C
            std::fprintf(stderr, "[nano] native_mmvq (N %d K %d T %d): %s\n", N, K, T, e.what());
            return false;
        }
        if (Cf == nullptr) {
            if (split != nullptr) nano_f32_rows_to_split(y, N, *split, 0, 0, T, N, stream);
            else nano_f32_rows_to_bf16(y, N, C, N, T, N, stream, act);
        }
        return true;
    }
    if (!(g_nano_lin_mode == 1 || nano_wmma_env())) return false;
    if (b.deq == nullptr || (Cf == nullptr && b.f32 == nullptr) || K % 64 != 0) return false;
    if (cudaPeekAtLastError() != cudaSuccess) return false;   // Gemm::bf16: the WMMA "false" is hipGetLastError
    const int64_t rows_w = slice_rows(N, K, b.deq_elems);   // (every value is one row's product with one activation row: the slices change no bit)
    if (rows_w <= 0) return false;
    bool first = true;
    for (int64_t n0 = 0; n0 < N; n0 += rows_w) {
        const int n = (int) std::min<int64_t>(rows_w, N - n0);
        const bool h16 = nano_act_f16();
        if (h16) strata::kernels::dequant_f16(8, W.raw, n0, n, K, reinterpret_cast<uint16_t*>(b.deq), stream);
        else strata::kernels::dequant_bf16(8, W.raw, n0, n, K, reinterpret_cast<uint16_t*>(b.deq), stream);
        if (Cf == nullptr && !(act > 0.0f) && nano_gemm_to_parts(A, b.deq, C, split, T, n, N, K, (int) n0, h16, stream)) { first = false; continue; }
        const auto gemm = h16 ? strata_wmma_gemm_f16 : strata_wmma_gemm_bf16;
        const int tile = Cf ? T : (int) std::max<int64_t>(1, std::min<int64_t>(T, (int64_t) (b.f32_elems / (size_t) n)));
        for (int t0 = 0; t0 < T; t0 += tile) {
            const int tt = std::min(tile, T - t0);
            float* y = Cf ? Cf + (int64_t) t0 * N + n0 : b.f32;
            const int64_t ldy = Cf ? N : n;
            if (!gemm(reinterpret_cast<const uint16_t*>(A) + (int64_t) t0 * K, reinterpret_cast<const uint16_t*>(b.deq), y, tt, n, K, ldy, 0.0f, stream)) {
                if (first) { (void) cudaGetLastError(); return false; }   // nothing written: UP's path runs
                std::fprintf(stderr, "[nano] FATAL: the WMMA GEMM refused a tile of a product it had started (N %d K %d)\n", N, K);
                std::abort();
            }
            first = false;
            if (Cf == nullptr) {
                if (split != nullptr) nano_f32_rows_to_split(y, ldy, *split, t0, (int) n0, tt, n, stream);
                else nano_f32_rows_to_bf16(y, ldy, C + (int64_t) t0 * N + n0, N, tt, n, stream, act);
            }
        }
    }
    return true;
}

}  // namespace strata::nano::nk
namespace strata::nano {
void act16_rows(const float* in, uint16_t* out, int64_t n, void* stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && nk::nano_al16(in) && (reinterpret_cast<uintptr_t>(out) & 7u) == 0) {
        const auto k = nk::nano_act_f16() ? nk::k_nano_f32_to_16_2d4<false, true> : nk::k_nano_f32_to_16_2d4<false, false>;
        k<<<dim3((unsigned) ((n / 4 + 255) / 256), 1), 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const float4*>(in), n / 4, reinterpret_cast<uint2*>(out), n / 4, (int) (n / 4), 0.0f, 0.0f);
        return;
    }
    nk::k_nano_f32_to_bf16_2d<<<dim3((unsigned) ((n + 255) / 256), 1), 256, 0, (cudaStream_t) stream>>>(in, n, reinterpret_cast<__nv_bfloat16*>(out), n, 1, (int) n, 0.0f, nk::nano_act_f16());
}
}  // namespace strata::nano
