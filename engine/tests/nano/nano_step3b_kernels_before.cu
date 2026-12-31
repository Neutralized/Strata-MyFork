// tests/nano/nano_step3b_kernels_before.cu - kernels as they were before their live shapes became constants and their rows 16-byte loads
// (engine commit 4c20ebde8, copied verbatim): nano_step3b_kernels.cu checks the engine's kernels against them bit for bit.  Its own file, so
// that it is compiled with the engine's options for these kernels (cmake/strata_gpu_engine.cmake).
#include "nano_kernels.cuh"
#include "strata/nano/f32_mid.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "../../src/prefill/wmma_gemm.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <type_traits>
#include <vector>
#include <float.h>
#include "strata/nano/state.hpp"
#include "strata/kernels/nano_experts.hpp"
#include "strata/nano/expert_runner_gpu.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <atomic>
#include <cstdint>
#include <string>
#include "../../src/kernels/cuda/lane_ops.cuh"

namespace nano_step3b_before {

// ==== src/nano/nano_kernels.cu
namespace nk {
using namespace strata::nano::nk;
namespace ncpdl {
__device__ __forceinline__ void wait() {}
__device__ __forceinline__ void trigger() {}
template <typename... KArgs, typename... Args>
inline void launch(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
    kern<<<grid, block, smem, st>>>(static_cast<KArgs>(args)...);
}
}  // namespace ncpdl
#pragma clang fp contract(fast) reciprocal(on)
#pragma clang fp contract(fast) reciprocal(on)
__device__ __forceinline__ void wait() {}
__device__ __forceinline__ void trigger() {}
template <typename... KArgs, typename... Args>
inline void launch(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
    kern<<<grid, block, smem, st>>>(static_cast<KArgs>(args)...);
}
namespace lanes = strata::kernels::lanes;
NcStampFn g_nc_stamp = nullptr;
thread_local NcStampFn g_nc_stamp_tl = nullptr;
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
__device__ __forceinline__ __half nano_f32_to_half(float x) { return __float2half(x > 65504.0f ? 65504.0f : x < -65504.0f ? -65504.0f : x); }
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
__device__ __forceinline__ float d_clamped_relu2_fp32(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    return (c > 0.0f) ? (c * c) : 0.0f;
}
__device__ __forceinline__ float warp_reduce_sum(float v) { return lanes::lane_sum(v); }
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
void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams,
                              int T, int H, int R, cudaStream_t stream) {
    int64_t total = (int64_t)T * R * H;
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
__global__ void k_wide_read_rmsnorm_v4(const float* __restrict__ streams,
                                       const float* __restrict__ read_param,
                                       const __nv_bfloat16* __restrict__ norm_w,
                                       __nv_bfloat16* __restrict__ out,
                                       int H, float eps, bool prebaked,
                                       uint8_t* __restrict__ out_act_q8,
                                       size_t col_bytes, size_t dsz, unsigned mid) {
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
    for (int k = 0; k < 6; ++k) {
        const int i = tid + k * 256;
        wreg[k] = (i < H4) ? nw4[i] : make_uint2(0u, 0u);
    }
    ncpdl::trigger();
    ncpdl::wait();  // PDL: the streams are written by earlier kernels

    const float4* st0 = reinterpret_cast<const float4*>(streams + (int64_t)t * 3 * H);
    const float4* st1 = st0 + H4;
    const float4* st2 = st1 + H4;

    float4 xr[6];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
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
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    lanes::lds_barrier();
    const float inv_rms = s_warp[0];

    uint2* out4 = reinterpret_cast<uint2*>(out + (int64_t)t * H);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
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
        ncpdl::launch(k_wide_read_rmsnorm_v4, dim3(T), dim3(256), 0, stream,
            streams, d_read_param, norm_w, out, H, eps, prebaked,
            fuse_q8 ? out_act_q8 : nullptr,
            fuse_q8 ? nc_act_img_col_bytes(H) : 0,
            fuse_q8 ? nc_act_img_dsz(H) : 0, hc_flags());
    } else {
        k_wide_read_rmsnorm<<<T, 256, 0, stream>>>(streams, d_read_param, norm_w, out, H, R, eps, prebaked, hc_flags());
        if (out_act_q8 != nullptr && T <= 6) nc_quant_bf16_to_act_img(out, out_act_q8, T, H, stream);
    }
}
__global__ void k_wide_write_v4(float* __restrict__ streams,
                                const __nv_bfloat16* __restrict__ update,
                                const __nv_bfloat16* __restrict__ extra_update,
                                const float* __restrict__ write_param,
                                const float* __restrict__ ret_param,
                                float max_forget, int T, int H, bool prebaked, bool u32) {
    const int H4 = H >> 2;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)T * H4;
    ncpdl::trigger();
    if (idx >= total) return;

    const float w0 = prebaked ? write_param[0] : (2.0f * d_sigmoid(write_param[0]));
    const float w1 = prebaked ? write_param[1] : (2.0f * d_sigmoid(write_param[1]));
    const float w2 = prebaked ? write_param[2] : (2.0f * d_sigmoid(write_param[2]));
    const float r0 = ret_param == nullptr ? 1.0f : prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[0]));
    const float r1 = ret_param == nullptr ? 1.0f : prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[1]));
    const float r2 = ret_param == nullptr ? 1.0f : prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[2]));

    ncpdl::wait();  // PDL: update / streams come from earlier kernels
    const int t = (int)(idx / H4);
    const int i = (int)(idx % H4);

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
__device__ __forceinline__ void hc_scale_store(const float4 (&xr)[6], float inv_rms, const uint2 (&wreg)[6], __nv_bfloat16* out,
                                               int t, int H, int H4, int tid, unsigned mid) {
    uint2* out4 = reinterpret_cast<uint2*>(out + (int64_t)t * H);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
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
__device__ __forceinline__ void hc_norm_store(const float4 (&xr)[6], float sumsq, const uint2 (&wreg)[6], __nv_bfloat16* out,
                                              int t, int H, int H4, float eps, float* s_warp, int tid, unsigned mid) {
    sumsq = warp_reduce_sum(sumsq);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    lanes::lds_barrier();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[8] = rsqrtf(total / (float)H + eps);
    lanes::lds_barrier();
    hc_scale_store(xr, s_warp[8], wreg, out, t, H, H4, tid, mid);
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
__global__ void __launch_bounds__(256) k_wide_read2_rmsnorm_v4(const float* __restrict__ streams,
                                        const float* __restrict__ read_a, const __nv_bfloat16* __restrict__ norm_a,
                                        __nv_bfloat16* __restrict__ out_a,
                                        const float* __restrict__ read_b, const __nv_bfloat16* __restrict__ norm_b,
                                        __nv_bfloat16* __restrict__ out_b, int H, float eps, bool prebaked, unsigned mid) {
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
    for (int k = 0; k < 6; ++k) {
        const int i = tid + k * 256;
        wa[k] = (i < H4) ? nwa[i] : make_uint2(0u, 0u);
        wb[k] = (i < H4) ? nwb[i] : make_uint2(0u, 0u);
    }
    const float4* st0 = reinterpret_cast<const float4*>(streams + (int64_t)t * 3 * H);
    const float4* st1 = st0 + H4;
    const float4* st2 = st1 + H4;
    float4 xa[6], xb[6];
    float sa = 0.0f, sb = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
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
#pragma clang fp reciprocal(off)   // each a full division as in hc_norm_store: two by the same H would become products with 1 / H
        float v[2] = {(tid < 8) ? s_warp[0][tid] : 0.0f, (tid < 8) ? s_warp[1][tid] : 0.0f};
        const float total = lanes::tsum<2>(v, lane);
        if ((lane & 15) == 0) s_warp[lane >> 4][8] = rsqrtf(total / (float)H + eps);
    }
    lanes::lds_barrier();
    hc_scale_store(xa, s_warp[0][8], wa, out_a, t, H, H4, tid, mid);
    hc_scale_store(xb, s_warp[1][8], wb, out_b, t, H, H4, tid, mid);
}
__global__ void __launch_bounds__(256) k_wide_write_read_v4(float* __restrict__ streams,
                                     const __nv_bfloat16* __restrict__ update,
                                     const __nv_bfloat16* __restrict__ extra_update,
                                     const float* __restrict__ write_param,
                                     const float* __restrict__ ret_param, float max_forget,
                                     const float* __restrict__ read_param, const __nv_bfloat16* __restrict__ norm_w,
                                     __nv_bfloat16* __restrict__ out, int H, float eps, bool prebaked, bool u32, unsigned mid) {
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
    for (int k = 0; k < 6; ++k) {
        const int i = tid + k * 256;
        wreg[k] = (i < H4) ? nw4[i] : make_uint2(0u, 0u);
    }
    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H);
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    float4 xr[6];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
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
    hc_norm_store(xr, sumsq, wreg, out, t, H, H4, eps, s_warp, tid, mid);
}
void nc_wide_read2_rmsnorm(const float* streams, const float* read_a, const __nv_bfloat16* norm_a, __nv_bfloat16* out_a,
                           const float* read_b, const __nv_bfloat16* norm_b, __nv_bfloat16* out_b,
                           int T, int H, float eps, cudaStream_t stream, bool prebaked) {
    k_wide_read2_rmsnorm_v4<<<T, 256, 0, stream>>>(streams, read_a, norm_a, out_a, read_b, norm_b, out_b, H, eps, prebaked, hc_flags());
}
void nc_wide_write_read(float* streams, const __nv_bfloat16* update, const __nv_bfloat16* extra_update, const float* d_write_param,
                        const float* d_ret_param, float max_forget, const float* d_read_param, const __nv_bfloat16* norm_w,
                        __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream, bool prebaked, bool u32) {
    k_wide_write_read_v4<<<T, 256, 0, stream>>>(streams, update, extra_update, d_write_param, d_ret_param, max_forget, d_read_param,
                                               norm_w, out, H, eps, prebaked, u32, hc_flags());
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
        int64_t total = (int64_t)T * (H >> 2);
        ncpdl::launch(k_wide_write_v4, dim3((int)((total + 255) / 256)), dim3(256), 0, stream,
            streams, update, extra_update, d_write_param, d_ret_param, max_forget, T, H, prebaked, u32);
    } else {
        if (u32 || d_ret_param == nullptr) { std::fprintf(stderr, "[nano] FATAL: F32 updates need the 3-stream write\n"); std::abort(); }
        int64_t total = (int64_t)T * H;
        k_wide_write<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            streams, update, extra_update, d_write_param, d_ret_param, max_forget, T, H, R, prebaked);
    }
}
// ---- UP nc_kernels.cu:475-672
template <typename InT>
__global__ void k_rmsnorm_tmpl(const InT* __restrict__ in,
                               const __nv_bfloat16* __restrict__ w,
                               __nv_bfloat16* __restrict__ out,
                               int H, float eps,
                               uint8_t* __restrict__ out_act_q8, size_t cs, size_t dsz, bool h16) {
    ncpdl::trigger();
    ncpdl::wait();
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_warp[8];
    const InT* row = in + (int64_t)t * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float x;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) x = nano_ld16(row + h, h16);
        else x = row[h];
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    lanes::lds_barrier();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    lanes::lds_barrier();
    float inv_rms = s_warp[0];

    __nv_bfloat16* dst = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float x;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) x = nano_ld16(row + h, h16);
        else x = row[h];
        nano_st16(dst + h, x * inv_rms * nc_bf16_to_f32_dev(w[h]), h16);
        if (out_act_q8 != nullptr) {
            d_store_q8_block_32x1(nano_ld16(dst + h, h16), h >> 5, h & 31,
                                  out_act_q8 + (size_t)t * cs, H, dsz);
        }
    }
}
void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream) {
    ncpdl::launch(k_rmsnorm_tmpl<__nv_bfloat16>, dim3(T), dim3(256), 0, stream, in, w, out, H, eps, (uint8_t*)nullptr, (size_t)0, (size_t)0, nano_act_f16());
}
void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                            uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (H & 31) == 0);
    k_rmsnorm_tmpl<float><<<T, 256, 0, stream>>>(
        in, w, out, H, eps, fuse_q8 ? out_act_q8 : nullptr,
        fuse_q8 ? nc_act_img_col_bytes(H) : 0, fuse_q8 ? nc_act_img_dsz(H) : 0, nano_act_f16());
}
__global__ void k_layernorm_bf16(const __nv_bfloat16* __restrict__ in,
                                 const __nv_bfloat16* __restrict__ w,
                                 const __nv_bfloat16* __restrict__ b,
                                 __nv_bfloat16* __restrict__ out,
                                 int H, float eps,
                                 uint8_t* __restrict__ out_act_q8, size_t cs, size_t dsz, bool f16) {   // f16: in and out are fp16 (w, b stay bf16)
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const __nv_bfloat16* row = in + (int64_t)t * H;
    float sum = 0.0f, sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float x = nano_ld16(row + h, f16);
        sum += x;
        sumsq = fmaf(x, x, sumsq);
    }
    int lane = tid & 31;
    int wid  = tid >> 5;
    float two[2] = {sum, sumsq};
    const float part = lanes::tsum<2>(two, lane);
    if (lane == 0) s_sum[wid] = part;
    if (lane == 16) s_sq[wid] = part;
    lanes::lds_barrier();
    float ts = 0.0f, tq = 0.0f;
    if (wid == 0) {
        float v[2] = {(tid < 8) ? s_sum[tid] : 0.0f, (tid < 8) ? s_sq[tid] : 0.0f};
        ts = lanes::tsum<2>(v, lane);
        tq = lanes::lane_read(ts, 16);
    }
    if (tid == 0) {
        float mean = ts / (float)H;
        float var = fmaxf(0.0f, tq / (float)H - mean * mean);
        s_sum[0] = mean;
        s_sq[0]  = rsqrtf(var + eps);
    }
    lanes::lds_barrier();
    float mean = s_sum[0];
    float inv_std = s_sq[0];
    __nv_bfloat16* dst = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float x = (nano_ld16(row + h, f16) - mean) * inv_std;
        float y = fmaf(x, nc_bf16_to_f32_dev(w[h]), nc_bf16_to_f32_dev(b[h]));
        nano_st16(dst + h, y, f16);
        if (out_act_q8 != nullptr) {
            d_store_q8_block_32x1(nano_ld16(dst + h, f16), h >> 5, h & 31, out_act_q8 + (size_t)t * cs, H, dsz);
        }
    }
}
void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                       const __nv_bfloat16* b, __nv_bfloat16* out,
                       int T, int H, float eps, cudaStream_t stream,
                       uint8_t* out_act_q8, bool f16) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (H & 31) == 0);
    k_layernorm_bf16<<<T, 256, 0, stream>>>(
        in, w, b, out, H, eps, fuse_q8 ? out_act_q8 : nullptr,
        fuse_q8 ? nc_act_img_col_bytes(H) : 0, fuse_q8 ? nc_act_img_dsz(H) : 0, f16);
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
void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream,
                              uint8_t* out_act_q8, int K_per_tok) {
    const int K = (K_per_tok > 0) ? K_per_tok : (int)n;
    const bool fuse_q8 = (out_act_q8 != nullptr && K > 0 && (K & 31) == 0 && (n % K) == 0 && (n / K) <= 6);
    k_clamped_relu2_inplace<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        x, n, clamp_scale, 1.0f / clamp_scale,
        fuse_q8 ? out_act_q8 : nullptr, K,
        fuse_q8 ? nc_act_img_col_bytes(K) : 0, fuse_q8 ? nc_act_img_dsz(K) : 0, nano_act_f16());
}
__global__ void k_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n, bool h16) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) nano_st16(out + i, nano_ld16(a + i, h16) + nano_ld16(b + i, h16), h16);
}
void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n, cudaStream_t stream) {
    k_add_bf16<<<(int)((n + 255) / 256), 256, 0, stream>>>(a, b, out, n, nano_act_f16());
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
void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                    __nv_bfloat16* out, int T, int H, cudaStream_t stream) {
    int64_t total = (int64_t)T * 2 * H;
    k_concat_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(a, b, out, T, H);
}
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
// fp16 rows times an F32 (or exact bf16) matrix, F32 sums, a warp a product value: for what the kernels above read as bf16 only
template <bool WB>
__global__ void __launch_bounds__(128) k_nano_f32_h16(const __half* __restrict__ A, const void* __restrict__ W, float* __restrict__ Cf, __nv_bfloat16* __restrict__ C, int M, int N, int K) {
    const int lane = threadIdx.x & 31, m = blockIdx.y, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= N) return;
    float s = 0.0f;
    for (int k = lane; k < K; k += 32) {
        const int64_t i = (int64_t) row * K + k;
        s = fmaf(__half2float(A[(int64_t) m * K + k]), WB ? nc_bf16_to_f32_dev(static_cast<const __nv_bfloat16*>(W)[i]) : static_cast<const float*>(W)[i], s);
    }
    s = warp_reduce_sum(s);
    if (lane != 0) return;
    if (Cf != nullptr) Cf[(int64_t) m * N + row] = s;
    else C[(int64_t) m * N + row] = nc_f32_to_bf16_dev(s);
}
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
// ---- WP11: FP32 GEMM without hipBLAS (the mixed-arch pair loads rocBLAS' fallback library for gfx1200 on first use:
// ~7.7 s of the first prompt, #3204).  C[m][n] (+)= sum_k A[m][k] * B(k, n), B(k, n) = trB ? B[n*ldb + k] : B[k*ldb + n],
// batched by blockIdx.z with element strides.  FP32 FMAs in ascending k per output (deterministic, any M: a row's value
// does not depend on the other rows).  16x16 tiles through LDS.
template <typename TA>
__device__ __forceinline__ float nx_ld(const TA* p) { return (float) *p; }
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
// FIX E1 (STRATA_NANO_WY_RT, default on): the batched FP32 product of the GDP WY steps with a register tile, (16 TM) x (16 TN)
// outputs a block, TM x TN a thread (rows tm + 16 i, columns tn + 16 j).  Every output is k_nano_f32_gemm's: the products of a
// 16-wide k slice summed by fmaf in ascending k from 0, the slices' sums added to the output in ascending order, then C (+)= it.
template <int TM, int TN>
__global__ void __launch_bounds__(256) k_nano_f32_gemm_rt(const float* __restrict__ A, int lda, long long sA, const float* __restrict__ B,
                                                          int ldb, long long sB, bool trB, float* __restrict__ C, int ldc, long long sC,
                                                          int M, int N, int K, bool add) {
    constexpr int BM = 16 * TM, BN = 16 * TN;
    __shared__ float As[16][BM + 1], Bs[16][BN + 1];   // [k][m], [k][n]
    const int z = blockIdx.z;
    A += (long long) z * sA; B += (long long) z * sB; C += (long long) z * sC;
    const int tid = threadIdx.x, tn = tid & 15, tm = tid >> 4;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = tid; i < 16 * BM; i += 256) {   // A tile: BM rows x 16 k (k fastest: coalesced rows)
            const int r = i >> 4, kk = i & 15, m = m0 + r, k = k0 + kk;
            As[kk][r] = (m < M && k < K) ? A[(long long) m * lda + k] : 0.0f;
        }
        for (int i = tid; i < 16 * BN; i += 256) {
            int kk, c;
            if (trB) { c = i >> 4; kk = i & 15; } else { kk = i / BN; c = i - kk * BN; }
            const int n = n0 + c, k = k0 + kk;
            Bs[kk][c] = (n < N && k < K) ? (trB ? B[(long long) n * ldb + k] : B[(long long) k * ldb + n]) : 0.0f;
        }
        lanes::lds_barrier();
        const int kk_end = min(16, K - k0);
        float part[TM][TN];
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) part[i][j] = 0.0f;
        for (int kk = 0; kk < kk_end; ++kk) {
            float a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[kk][tm + 16 * i];
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = Bs[kk][tn + 16 * j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) part[i][j] = fmaf(a[i], b[j], part[i][j]);
        }
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) acc[i][j] += part[i][j];
        lanes::lds_barrier();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int m = m0 + tm + 16 * i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + tn + 16 * j;
            if (n < N) { float* c = C + (long long) m * ldc + n; *c = add ? *c + acc[i][j] : acc[i][j]; }
        }
    }
}
static int g_wy_rt_force = -1;   // nano_wy_rt_set (tests)
static bool nano_wy_rt_env() {
    static const bool on = [] { const char* e = std::getenv("STRATA_NANO_WY_RT"); return e == nullptr || e[0] != '0'; }();
    return g_wy_rt_force >= 0 ? g_wy_rt_force != 0 : on;
}
// FIX E1: the register-tiled product where the shape fits whole tiles (the WY steps' 128 x 96 x 128 and 96 x 192 x 96); false: not taken
static bool nano_f32_gemm_rt(const float* A, int lda, long long sA, const float* B, int ldb, long long sB, bool trB, float* C, int ldc,
                             long long sC, int M, int N, int K, bool add, int batch, cudaStream_t st) {
    if (!nano_wy_rt_env()) return false;
    const int tm = M % 64 == 0 ? 4 : M % 32 == 0 ? 2 : 0, tn = N % 64 == 0 ? 4 : N % 32 == 0 ? 2 : 0;
    if (tm == 0 || tn == 0) return false;
    for (int b0 = 0; b0 < batch; b0 += 65535) {
        const int nb = std::min(65535, batch - b0);
        const dim3 g((unsigned) (N / (16 * tn)), (unsigned) (M / (16 * tm)), (unsigned) nb);
        const float* a = A + (long long) b0 * sA; const float* b = B + (long long) b0 * sB; float* c = C + (long long) b0 * sC;
        if (tm == 4 && tn == 4) k_nano_f32_gemm_rt<4, 4><<<g, 256, 0, st>>>(a, lda, sA, b, ldb, sB, trB, c, ldc, sC, M, N, K, add);
        else if (tm == 4) k_nano_f32_gemm_rt<4, 2><<<g, 256, 0, st>>>(a, lda, sA, b, ldb, sB, trB, c, ldc, sC, M, N, K, add);
        else if (tn == 4) k_nano_f32_gemm_rt<2, 4><<<g, 256, 0, st>>>(a, lda, sA, b, ldb, sB, trB, c, ldc, sC, M, N, K, add);
        else k_nano_f32_gemm_rt<2, 2><<<g, 256, 0, st>>>(a, lda, sA, b, ldb, sB, trB, c, ldc, sC, M, N, K, add);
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
int g_nano_conv_rows = [] {   // STRATA_NANO_CONV_ROWS=0: the row after row kernel for every length
    const char* e = std::getenv("STRATA_NANO_CONV_ROWS");
    return e == nullptr || e[0] != '0' ? 1 : 0;
}();
void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                            const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                            const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                            int T, cudaStream_t stream,
                            __nv_bfloat16* q_hist, __nv_bfloat16* k_hist, __nv_bfloat16* v_hist, bool ro) {
    int tot = dq + dk + dv;
    if (g_nano_conv_rows && T >= 16 && q_out != nullptr && q_hist == nullptr && k_hist == nullptr && v_hist == nullptr && q_in != q_out && k_in != k_out && v_in != v_out) {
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
__device__ __forceinline__ float gdp_gate(const __nv_bfloat16* p, int64_t i, unsigned f32) {
    return (f32 & 1u) ? reinterpret_cast<const float*>(p)[i] : nc_bf16_to_f32_dev(p[i]);
}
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
    const __nv_bfloat16* p = x + lane * 4;
    float4 a = make_float4(nano_ld16(p, h16), nano_ld16(p + 1, h16),
                           nano_ld16(p + 2, h16), nano_ld16(p + 3, h16));
    float sq = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    sq = warp_reduce_sum(sq);
    float inv = rsqrtf(sq + 1e-6f);
    return make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
}
__global__ void k_gdp_wy_prepare(const __nv_bfloat16* __restrict__ q,
                                 const __nv_bfloat16* __restrict__ k,
                                 const __nv_bfloat16* __restrict__ v,
                                 const __nv_bfloat16* __restrict__ decay_raw,
                                 const __nv_bfloat16* __restrict__ beta_raw,
                                 const float* __restrict__ A_log,
                                 const float* __restrict__ dt_bias,
                                 GdpWyBlock* __restrict__ blocks,
                                 int T, int H, float decay_lower_bound,
                                 bool neg_exp_a_prebaked, bool hh_outer, unsigned f32, bool h16) {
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
        for (int d = l; d < 64; d += 32) {
            z.rhs[i][128 + d] = (t < T) ? nano_ld16(v + kh_idx * 64 + d, h16) : 0.0f;
        }
    }
}
template <int M>
__device__ __forceinline__ void d_gdp_wy_invert(float (&L)[96][97]) {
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
                #pragma unroll 4
                for (int kk = 0; kk < (phase ? bottom : M); ++kk) {
                    const int p = base + (phase ? M : 0) + kk;
                    x = fmaf(L[row][p], L[p][col], x);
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
    __shared__ float L[96][97];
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
    for (int p = id; p < 96 * 96; p += 256) {
        const int i = p / 96, j = p % 96;
        L[i][j] = (j == i) ? 1.0f : ((j < i) ? (z.beta[i] * z.gram[i][j] * g[i / 3][j / 3 + 1]) : 0.0f);
    }
    lanes::lds_barrier();
    d_gdp_wy_invert<1>(L);
    d_gdp_wy_invert<2>(L);
    d_gdp_wy_invert<4>(L);
    d_gdp_wy_invert<8>(L);
    d_gdp_wy_invert<16>(L);
    d_gdp_wy_invert<32>(L);
    d_gdp_wy_invert<64>(L);
    for (int p = id; p < 96 * 96; p += 256) {
        const int i = p / 96, j = p % 96;
        z.gram[i][j] = L[i][j] * z.beta[j];
    }
    for (int p = id; p < 128 * 96; p += 256) {
        const int i = p / 128, j = p % 128;
        const float kk = z.qk[i][j];
        z.rhs[i][j] = -g[i / 3][0] * kk;
        z.r[32 + j][i] = g[31][i / 3 + 1] * kk;
    }
    for (int p = id; p < 32 * 96; p += 256) {
        const int i = p / 96, j = p % 96;
        z.r[i][j] = ((j / 3) <= i) ? (g[i][j / 3 + 1] * z.gram[96 + i][j]) : 0.0f;
    }
    if (id == 0) z.total = g[31][0];
    for (int p = id; p < 32 * 192; p += 256) {
        const int i = p / 192, j = p % 192;
        z.wu[96 + i][j] = (j < 128) ? (g[i][0] * z.qk[96 + i][j]) : 0.0f;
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
__global__ void __launch_bounds__(320) k_gdp_wy_seq2(float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
                                                     const GdpWyBlock* __restrict__ blocks, int nchunks, int T, int H, bool o32) {
    constexpr int JW = 8, LD = 132;
    __shared__ __align__(16) float S_s[JW][LD];
    __shared__ __align__(16) float U_s[JW][LD];
    const int h = blockIdx.y, jb = blockIdx.x * JW;
    const int tid = threadIdx.x;
    const int row = tid >> 1, jg = tid & 1;
    for (int p = tid; p < JW * 128; p += 320) S_s[p / 128][p % 128] = ssm_state[((int64_t)h * 64 + jb + p / 128) * 128 + (p % 128)];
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
            #pragma unroll 8
            for (int k4 = 0; k4 < 24; ++k4) {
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
    for (int p = tid; p < JW * 128; p += 320) ssm_state[((int64_t)h * 64 + jb + p / 128) * 128 + (p % 128)] = S_s[p / 128][p % 128];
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
    if (!cublas || !workspace || T <= 0 || n_heads <= 0) return false;
    const size_t per_chunk_bytes = (size_t)n_heads * sizeof(GdpWyBlock);
    const int max_chunks = (int)(workspace_bytes / per_chunk_bytes);
    if (max_chunks < 1) return false;
    const int max_sub_T = max_chunks * 32;

    cublasSetStream(cublas, stream);
    constexpr long long stride = (long long)(sizeof(GdpWyBlock) / sizeof(float));
    const float one = 1.0f, zero = 0.0f;
    static const bool wy_check = [] { const char* e = std::getenv("STRATA_NANO_WY_CHECK"); return e != nullptr && e[0] == '1'; }();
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
                  float* C, int ldc, int batch, bool tr, bool add, bool state) -> cublasStatus_t {
        if (nano_f32_blas_env('w')) return mm_blas(M, N, K, A, lda, Bp, ldb, C, ldc, batch, tr, add, state);
        static int nchk = 0;
        if (wy_check && !add && nchk < 12) {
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
        if (!nano_f32_gemm_rt(A, lda, stride, Bp, ldb, state ? 8192LL : stride, tr, C, ldc, stride, M, N, K, add, batch, stream))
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
        k_gdp_wy_prepare<<<dim3(32, count), 128, 0, stream>>>(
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
        if (mm(96, 192, 96, &z->gram[0][0], 96, &z->rhs[0][0], 192, &z->wu[0][0], 192, count, false, false, false) != CUBLAS_STATUS_SUCCESS)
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
            if (seq_v2) { k_gdp_wy_seq2<<<dim3(8, n_heads), 320, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads, o32); return; }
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
// Zero-barrier, zero-shared-mem 4-warps/block bf162 gated RMSNorm for prefill (dv == 64, T >= 16).
__global__ void k_gdp_o_norm_gated_warp64(const __nv_bfloat16* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ z,
                                          const __nv_bfloat16* __restrict__ w,
                                          __nv_bfloat16* __restrict__ out,
                                          int total_heads, int n_heads, float eps, bool x32, bool h16) {
    const int th = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (th >= total_heads) return;
    const int h = th % n_heads;
    const int lane = threadIdx.x & 31;
    const int64_t base = (int64_t)th * 64;
    const int64_t wbase = (int64_t)h * 64;
    const float2 xv = x32 ? reinterpret_cast<const float2*>(reinterpret_cast<const float*>(x) + base)[lane] : nc_bf162_to_f32x2_dev(reinterpret_cast<const uint32_t*>(x + base)[lane]);
    const float2 zv = nano_ld162(reinterpret_cast<const uint32_t*>(z + base)[lane], h16);
    const float2 wv = nc_bf162_to_f32x2_dev(reinterpret_cast<const uint32_t*>(w + wbase)[lane]);
    const float g0 = xv.x * d_silu(zv.x);
    const float g1 = xv.y * d_silu(zv.y);
    const float inv_rms = rsqrtf(warp_reduce_sum(g0 * g0 + g1 * g1) * (1.0f / 64.0f) + eps);
    reinterpret_cast<uint32_t*>(out + base)[lane] = nano_st162(g0 * inv_rms * wv.x, g1 * inv_rms * wv.y, h16);
}
void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream,
                         uint8_t* out_act_q8, bool x32) {
    const int K_tot = n_heads * head_v_dim;
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (head_v_dim & 31) == 0);
    if (!fuse_q8 && head_v_dim == 64 && T >= 16 &&
        ((((uintptr_t)x | (uintptr_t)z | (uintptr_t)w | (uintptr_t)out) & 3u) == 0u)) {
        const int total_heads = T * n_heads;
        k_gdp_o_norm_gated_warp64<<<(total_heads + 3) / 4, 128, 0, stream>>>(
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
void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                        void* k_cache, void* v_cache,
                        int pos_start, int T, int head_dim, cudaStream_t stream,
                        NcKvType kv_type, const int32_t* pos_d) {
    if (T <= 0) return;
    if (kv_type == NcKvType::BF16) {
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
__global__ void k_kv_cache_append_stream(const uint4* __restrict__ k, const uint4* __restrict__ v, uint4* host_k, uint4* host_v,
                                         uint4* stage_k, uint4* stage_v, uint4* slot_k, uint4* slot_v,
                                         const int32_t* __restrict__ page_table, int pos_start, int T, int row_u4,
                                         const int32_t* __restrict__ pos_d) {
    if (pos_d) pos_start = pos_d[0];
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)T * row_u4) return;
    const int t = (int)(idx / row_u4), c = (int)(idx % row_u4);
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
    k_kv_cache_append_stream<<<(int)((total + 255) / 256), 256, 0, stream>>>(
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
    int64_t total = (int64_t)T * idx_dim;
    k_idx_k_cache_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        k_idx, idx_k_cache, pos_start, T, idx_dim, pos_d);
}
// NANO: a decode window's launches between the input product and the selection, one block a job (256 threads): block 0 appends the K/V
// rows (k_kv_cache_append_stream; page_table null: the cache holds every cell), blocks 1 .. T the LayerNorm of the indexer keys straight
// into their cache, blocks T + 1 .. 2 T the LayerNorm of the indexer's query input.  They read the product and x only and write apart.
// The LayerNorm is k_layernorm_bf16's, step for step (the same bits).  f16: K, V, the key's input and its cache hold fp16.
struct NanoLn { const __nv_bfloat16 *in, *w, *b; __nv_bfloat16* out; int H; bool in16, out16; };
__global__ void __launch_bounds__(256) k_nano_dsa_window_pre(const uint4* __restrict__ k, const uint4* __restrict__ v, uint4* host_k, uint4* host_v,
                                                             uint4* slot_k, uint4* slot_v, const int32_t* __restrict__ page_table, NanoLn ik, NanoLn x,
                                                             const int32_t* __restrict__ pos_d, int T, float eps) {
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
    const int job = blockIdx.x - 1, t = job % T;
    const NanoLn& L = job < T ? ik : x;
    const int H = L.H;
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const __nv_bfloat16* row = L.in + (int64_t) t * H;
    float sum = 0.0f, sumsq = 0.0f;
    for (int h = tid; h < H; h += 256) {
        const float y = nano_ld16(row + h, L.in16);
        sum += y;
        sumsq = fmaf(y, y, sumsq);
    }
    const int lane = tid & 31, wid = tid >> 5;
    float two[2] = {sum, sumsq};
    const float part = lanes::tsum<2>(two, lane);
    if (lane == 0) s_sum[wid] = part;
    if (lane == 16) s_sq[wid] = part;
    lanes::lds_barrier();
    float ts = 0.0f, tq = 0.0f;
    if (wid == 0) {
        float v[2] = {(tid < 8) ? s_sum[tid] : 0.0f, (tid < 8) ? s_sq[tid] : 0.0f};
        ts = lanes::tsum<2>(v, lane);
        tq = lanes::lane_read(ts, 16);
    }
    if (tid == 0) {
        const float mean = ts / (float) H;
        const float var = fmaxf(0.0f, tq / (float) H - mean * mean);
        s_sum[0] = mean;
        s_sq[0] = rsqrtf(var + eps);
    }
    lanes::lds_barrier();
    const float mean = s_sum[0], inv_std = s_sq[0];
    __nv_bfloat16* dst = L.out + (int64_t) (job < T ? pos + t : t) * H;
    for (int h = tid; h < H; h += 256) {
        const float y = (nano_ld16(row + h, L.in16) - mean) * inv_std;
        nano_st16(dst + h, fmaf(y, nc_bf16_to_f32_dev(L.w[h]), nc_bf16_to_f32_dev(L.b[h])), L.out16);
    }
}
void nano_dsa_window_pre(const __nv_bfloat16* k, const __nv_bfloat16* v, void* host_k, void* host_v, void* slot_k, void* slot_v,
                         const int32_t* page_table, const __nv_bfloat16* ik, const __nv_bfloat16* ikw, const __nv_bfloat16* ikb,
                         __nv_bfloat16* idx_k_cache, const __nv_bfloat16* x, const __nv_bfloat16* xw, const __nv_bfloat16* xb,
                         __nv_bfloat16* qin, const int32_t* pos_d, int T, int H, float eps, bool f16, cudaStream_t st) {
    const NanoLn a{ik, ikw, ikb, idx_k_cache, 128, f16, f16}, b{x, xw, xb, qin, H, nano_act_f16(), nano_act_f16()};
    k_nano_dsa_window_pre<<<(unsigned) (1 + 2 * T), 256, 0, st>>>(reinterpret_cast<const uint4*>(k), reinterpret_cast<const uint4*>(v), static_cast<uint4*>(host_k),
        static_cast<uint4*>(host_v), static_cast<uint4*>(slot_k), static_cast<uint4*>(slot_v), page_table, a, b, pos_d, T, eps);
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
// better_pair's order as one integer: the key above, the lower id first, 0 = no candidate.  Keys are never NaN (nc_sanitize_router_key);
// a denormal compares as 0 in these kernels.
__device__ __forceinline__ uint64_t router_order(float ky, int32_t id) {
    if ((__float_as_uint(ky) & 0x7F800000u) == 0u) ky = 0.0f;
    return ((uint64_t) lanes::order_key(ky) << 32) | (uint32_t) ~id;
}
// 1 block of 256 threads per token, E <= 512, K <= 16: each warp lists the first K of its 64 experts, warp 0 merges the eight lists.  The
// weights are the experts' own scores, summed in rank order.
__global__ void __launch_bounds__(256) k_moe_router_topk_par(const float* __restrict__ logits,
                                      const float* __restrict__ biases,
                                      int32_t* __restrict__ topk_ids,
                                      float* __restrict__ topk_weights,
                                      int E, int K, float routed_scale,
                                      bool bias_in_score_space) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* l_row = logits + (int64_t)t * E;
    __shared__ float    s_sc[512];
    __shared__ uint64_t s_top[8 * 16];

    uint64_t ky[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int e = tid + j * 256;
        ky[j] = 0;
        if (e < E) {
            const float lg = l_row[e], sc = nc_safe_sigmoid(lg);
            float b = biases ? biases[e] : 0.0f;
            if (nc_f32_isnan_bits(b)) b = 0.0f;
            ky[j] = router_order(nc_sanitize_router_key(bias_in_score_space ? (sc + b) : (lg + b)), e);
            s_sc[e] = sc;
        }
    }
    uint64_t mine = 0;   // the entry of rank `lane`
    for (int k = 0; k < K; ++k) {
        const uint64_t win = lanes::lane_max(ky[0] > ky[1] ? ky[0] : ky[1]);
        if (lane == k) mine = win;
        #pragma unroll
        for (int j = 0; j < 2; ++j) if (ky[j] == win) ky[j] = 0;
    }
    if (lane < K) s_top[wid * K + lane] = mine;
    lanes::lds_barrier();
    if (wid != 0) return;

    uint64_t c[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) c[j] = lane + 32 * j < 8 * K ? s_top[lane + 32 * j] : 0;
    for (int k = 0; k < K; ++k) {
        const uint64_t a = c[0] > c[1] ? c[0] : c[1], b = c[2] > c[3] ? c[2] : c[3];
        const uint64_t win = lanes::lane_max(a > b ? a : b);
        if (lane == k) mine = win;
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (c[j] == win) c[j] = 0;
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
    ncpdl::launch(k_moe_router_topk_par, dim3(T), dim3(256), 0, stream,
        router_logits, router_biases, topk_ids, topk_weights,
        E, K, routed_scale, bias_in_score_space);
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
void nano_gdp_replay_pack(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                          const __nv_bfloat16* decay, const __nv_bfloat16* beta, void* replay, int row0, int T,
                          int dq, int dk, int dv, int dd, int db, size_t row_bytes, cudaStream_t stream, unsigned f32) {
    const int n = dq + dk + dv + dd + db;
    k_gdp_replay_pack<<<dim3((n + 255) / 256, T), 256, 0, stream>>>(q, k, v, decay, beta, static_cast<uint8_t*>(replay), row0,
                                                                    dq, dk, dv, dd, db, row_bytes, f32);
}
void nano_gdp_replay_unpack(const void* replay, int row0, int T, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
                            __nv_bfloat16* decay, __nv_bfloat16* beta, int dq, int dk, int dv, int dd, int db,
                            size_t row_bytes, cudaStream_t stream, unsigned f32) {
    const int n = dq + dk + dv + dd + db;
    k_gdp_replay_unpack<<<dim3((n + 255) / 256, T), 256, 0, stream>>>(static_cast<const uint8_t*>(replay), row0, q, k, v, decay, beta,
                                                                      dq, dk, dv, dd, db, row_bytes, f32);
}
struct NanoQ81 {   // native_mmvq.cu Q81Block: fp16 scale and sum, 32 int8
    half2 ds;
    int8_t qs[32];
};
// native_quantize_q8_1_kernel (native_mmvq.cu) on bf16 inputs: one thread per value, a warp per 32-value block
__global__ void __launch_bounds__(256) k_nano_quant_q8_1(const __nv_bfloat16* __restrict__ x, NanoQ81* __restrict__ y, int n, bool h16) {
#pragma clang fp reciprocal(off)
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i >= n) return;   // n is a multiple of 32: only whole warps return
    const float xi = nano_ld16(x + i, h16);
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    const float d = strata::kernels::q8_1_finite(amax / 127.0f);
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
__global__ void k_nano_bf16_to_f16(__nv_bfloat16* x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) reinterpret_cast<__half*>(x)[i] = nano_f32_to_half(nc_bf16_to_f32_dev(x[i]));
}
static void nano_f32_rows_to_split(const float* in, int64_t ldi, const NanoSplit6& sp, int r0, int c0, int rows, int cols, cudaStream_t st) {
    for (int a = 0; a < rows; a += 65535) {
        const int rr = std::min(65535, rows - a);
        k_nano_f32_to_bf16_split<<<dim3((unsigned) ((cols + 255) / 256), (unsigned) rr), 256, 0, st>>>(in + (int64_t) a * ldi, ldi, sp, r0 + a,
                                                                                                         c0, rr, cols);
    }
}
void nano_f32_rows_to_bf16(const float* in, int64_t ldi, __nv_bfloat16* out, int64_t ldo, int rows, int cols, cudaStream_t st, float act = 0.0f) {
    for (int r0 = 0; r0 < rows; r0 += 65535) {
        const int rr = std::min(65535, rows - r0);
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
void nano_bf16_to_f16(__nv_bfloat16* x, int64_t n, cudaStream_t st) { if (n > 0) k_nano_bf16_to_f16<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(x, n); }
bool nano_q8x_on() {   // STRATA_NANO_Q8X=0: decode's Q8_0 linears on int8 activations (native_mmvq) again
    static const bool on = [] { const char* e = std::getenv("STRATA_NANO_Q8X"); return e == nullptr || e[0] != '0'; }();
    return on;
}
void nano_quant_q8_1(const __nv_bfloat16* x, void* xq, int T, int K, cudaStream_t stream) {
    const int n = T * K;
    k_nano_quant_q8_1<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(x, static_cast<NanoQ81*>(xq), n, nano_act_f16());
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
    const int64_t rows_w = std::min<int64_t>(N, (int64_t) (b.deq_elems / (size_t) K));
    if (rows_w <= 0) return false;
    bool first = true;
    for (int64_t n0 = 0; n0 < N; n0 += rows_w) {
        const int n = (int) std::min<int64_t>(rows_w, N - n0);
        const bool h16 = nano_act_f16();
        if (h16) strata::kernels::dequant_f16(8, W.raw, n0, n, K, reinterpret_cast<uint16_t*>(b.deq), stream);
        else strata::kernels::dequant_bf16(8, W.raw, n0, n, K, reinterpret_cast<uint16_t*>(b.deq), stream);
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
void act16_rows(const float* in, uint16_t* out, int64_t n, void* stream) {
    if (n > 0) nk::k_nano_f32_to_bf16_2d<<<dim3((unsigned) ((n + 255) / 256), 1), 256, 0, (cudaStream_t) stream>>>(in, n, reinterpret_cast<__nv_bfloat16*>(out), n, 1, (int) n, 0.0f, nk::nano_act_f16());
}
}  // namespace nk

// ==== src/nano/nano_dsa.cu
namespace dsa {
using namespace strata::nano::nk;
#pragma clang fp contract(fast) reciprocal(on)
#pragma clang fp contract(fast) reciprocal(on)
namespace lanes = strata::kernels::lanes;
typedef short nd_s8 __attribute__((ext_vector_type(8)));
typedef float nd_f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ float nd_bf(__nv_bfloat16 x) {
    uint16_t r;
    __builtin_memcpy(&r, &x, 2);
    return __uint_as_float((uint32_t) r << 16);
}
__device__ __forceinline__ uint16_t nd_bf_bits(float x) {   // nearest, ties to even
    const uint32_t i = __float_as_uint(x);
    return (uint16_t) ((i & 0x7FFFFFFFu) > 0x7F800000u ? (i >> 16) | 64u : (i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
}
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
typedef _Float16 nd_h8 __attribute__((ext_vector_type(8)));
template <bool F16>
__device__ __forceinline__ nd_f8 nd_mm(nd_s8 a, nd_s8 b, nd_f8 c) {
    if constexpr (F16) return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12((nd_h8) a, (nd_h8) b, c);
    else return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
#endif
__device__ __forceinline__ uint16_t nd_h_bits(float x) {
    const half h = __float2half(x);
    uint16_t r;
    __builtin_memcpy(&r, &h, 2);
    return r;
}
/// a value of the attention's K/V side: fp16 or bf16
template <bool F16>
__device__ __forceinline__ float nd_kvf(__nv_bfloat16 x) {
    if constexpr (F16) {
        half h;
        __builtin_memcpy(&h, &x, 2);
        return __half2float(h);
    } else return nd_bf(x);
}
__device__ __forceinline__ uint32_t nd_key(float f) {   // nano_kernels.cu float_to_ordered_u32
    const uint32_t u = __float_as_uint(f);
    return u ^ ((uint32_t) ((int32_t) u >> 31) | 0x80000000u);
}
static int g_dsa_set = -1;
// STRATA_NANO_DSA_V2: the selection's faster loops, a bit each, all with the same bits as what they replace (0: none, unset: all).
// 1: a window of up to 4 rows scores a key tile in 8 matrix products instead of 32; 2: the top-k passes keep 4 reads in flight;
// 4: a prompt's row tiles walk the same keys side by side once those are more than kSideBytes; 8: a long row is read about once, not five times.
int g_dsa_v2 = [] { const char* e = std::getenv("STRATA_NANO_DSA_V2"); return e == nullptr || e[0] == 0 ? 15 : std::atoi(e); }();
constexpr int64_t kSideBytes = (int64_t) 24 << 20;   // below it the keys stay in the cache of either card (32 / 64 MB)
bool nano_dsa_wmma_on() {
    if (g_dsa_set == 0) return false;
    static const bool want = [] { const char* e = std::getenv("STRATA_NANO_DSA_WMMA"); return e == nullptr || e[0] != '0'; }();
    if (!want) return false;
    static int ok[32] = {};   // per device: 0 unknown, 1 gfx1200 / gfx1201 (what this file is compiled for), 2 not
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return false;
    if (ok[dev] == 0) {
        hipDeviceProp_t p{};
        ok[dev] = hipGetDeviceProperties(&p, dev) == hipSuccess && std::strncmp(p.gcnArchName, "gfx120", 6) == 0 ? 1 : 2;
    }
    return ok[dev] == 1;
}
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
struct NdQueries {   // one lane's part of 16 query rows: the four heads' A fragments, and the weights of the 8 rows whose sums it gets
    nd_s8 a[4][8];
    float w[4][8];
};
template <bool F16>
__device__ __forceinline__ void nd_load_queries(NdQueries& Q, const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, int rows, int lane, float w_scale) {
    const int n = lane & 15, hh = lane >> 4;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const __nv_bfloat16* q = q_idx + ((int64_t) min(n, rows - 1) * 4 + h) * 128 + 8 * hh;
#pragma unroll
        for (int k = 0; k < 8; ++k) Q.a[h][k] = *reinterpret_cast<const nd_s8*>(q + k * 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) Q.w[h][i] = nd_kvf<F16>(w_idx[(int64_t) min(8 * hh + i, rows - 1) * 4 + h]) * w_scale;
    }
}
/// Keys j0 .. j0 + 15 (past `last`: key `last` again, not stored) against the 16 rows: this lane's 8 rows at key j0 + lane % 16.
/// A row's value does not depend on the other rows, so prompt rows and decode windows of any width score alike, bit for bit.
template <bool F16>
__device__ __forceinline__ void nd_score_tile(const NdQueries& Q, const __nv_bfloat16* idx_k, int j0, int last, int lane, float* tot) {
    const __nv_bfloat16* kp = idx_k + (int64_t) min(j0 + (lane & 15), last) * 128 + 8 * (lane >> 4);
    nd_s8 kb[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) kb[k] = *reinterpret_cast<const nd_s8*>(kp + k * 16);
#pragma unroll
    for (int i = 0; i < 8; ++i) tot[i] = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const nd_f8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        nd_f8 d[2];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int k = s * 4;
            nd_f8 a = nd_mm<F16>(Q.a[h][k], kb[k], z);
            a += nd_mm<F16>(Q.a[h][k + 1], kb[k + 1], z);
            nd_f8 b = nd_mm<F16>(Q.a[h][k + 2], kb[k + 2], z);
            b += nd_mm<F16>(Q.a[h][k + 3], kb[k + 3], z);
            d[s] = a + b;
        }
        d[0] += d[1];
#pragma unroll
        for (int i = 0; i < 8; ++i) tot[i] = fmaf(Q.w[h][i], fmaxf(0.0f, d[0][i]), tot[i]);
    }
}
#endif
constexpr int kScRun = 32;   // tiles of 16 keys a wave walks
// SIDE: the grid is (row tiles, key runs), so blocks that start together read the same keys (a long history's keys do not fit the
// card's cache); else (key runs, row tiles).
template <bool SIDE, bool F16>
__global__ void __launch_bounds__(128) k_nano_dsa_scores_wmma(const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx,
                                                              const __nv_bfloat16* __restrict__ idx_k, float* __restrict__ scores,
                                                              int pos_start, int T, int stride, float w_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const int lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int t0 = (SIDE ? blockIdx.x : blockIdx.y) * 16, rows = min(16, T - t0);
    const int last = pos_start + t0 + rows - 1;   // the furthest key a query of this tile sees
    const int tile0 = ((SIDE ? blockIdx.y : blockIdx.x) * 4 + (threadIdx.x >> 5)) * kScRun;
    if (tile0 * 16 > last) return;
    NdQueries Q;
    nd_load_queries<F16>(Q, q_idx + (int64_t) t0 * 512, w_idx + (int64_t) t0 * 4, rows, lane, w_scale);
    for (int tl = tile0; tl < tile0 + kScRun; ++tl) {
        if (tl * 16 > last) break;
        const int j = tl * 16 + n;
        float tot[8];
        nd_score_tile<F16>(Q, idx_k, tl * 16, last, lane, tot);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = 8 * hh + i;
            if (r < rows && j <= pos_start + t0 + r) scores[(int64_t) (t0 + r) * stride + j] = tot[i];
        }
    }
#endif
}
void nano_dsa_scores_wmma(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k, float* scores, int stride,
                          int pos_start, int T, cudaStream_t st) {
    const dim3 g((unsigned) ((pos_start + T + 64 * kScRun - 1) / (64 * kScRun)), (unsigned) ((T + 15) / 16));
    const float ws = 1.0f / sqrtf(512.0f);
    const bool side = (g_dsa_v2 & 4) && (int64_t) (pos_start + T) * 256 > kSideBytes, f16 = nano_kv_f16();
    const dim3 gs = side ? dim3(g.y, g.x) : g;
    if (side && f16) k_nano_dsa_scores_wmma<true, true><<<gs, 128, 0, st>>>(q_idx, w_idx, idx_k, scores, pos_start, T, stride, ws);
    else if (side) k_nano_dsa_scores_wmma<true, false><<<gs, 128, 0, st>>>(q_idx, w_idx, idx_k, scores, pos_start, T, stride, ws);
    else if (f16) k_nano_dsa_scores_wmma<false, true><<<gs, 128, 0, st>>>(q_idx, w_idx, idx_k, scores, pos_start, T, stride, ws);
    else k_nano_dsa_scores_wmma<false, false><<<gs, 128, 0, st>>>(q_idx, w_idx, idx_k, scores, pos_start, T, stride, ws);
}
// ---- ordered top-k, one block a row: the exact threshold key by three radix passes (11 + 11 + 10 bits), then every key above it
// and the lowest positions equal to it, in ascending position: k_dsa_radix_topk's output bit for bit, without its serial
// histogram walk and block-wide prefix sums.  `stride` a multiple of 4 (four scores a thread and read).
// pos_d (captured decode windows): the first row's position on the device.  NW waves a block: 8 for prompt rows (many blocks a card),
// 32 for the few rows of a window.  U: reads a thread keeps in flight.
template <int NW, int U, bool ONCE>
__global__ void __launch_bounds__(NW * 32) k_nano_topk_rows(const float* __restrict__ scores, int stride, int32_t* __restrict__ out,
                                                            int pos_start, int topk, const int32_t* __restrict__ pos_d) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    constexpr int NT = NW * 32;
    if (pos_d) pos_start = pos_d[0];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int kv = pos_start + t + 1;
    int32_t* dst = out + (int64_t) t * topk;
    if (kv <= topk) {
        for (int i = tid; i < topk; i += NT) dst[i] = i < kv ? i : -1;
        return;
    }
    const float* row = scores + (int64_t) t * stride;
    __shared__ uint32_t hist[2048], s_a[NW], s_b[NW], s_prefix, s_rem;
    // the bin of `hist` holding the want-th largest key: its number in `at`, the rank left inside it returned (0: fewer keys than want)
    auto find = [&](int bins, uint32_t want, uint32_t& at) -> uint32_t {
        const int per = bins / NT, top = bins - 1 - tid * per;   // thread tid owns `per` bins, highest first
        uint32_t own = 0;
        for (int i = 0; i < per; ++i) own += hist[top - i];
        const uint32_t incl = lanes::lane_scan(own, lane);
        if (lane == 31) s_a[wave] = incl;
        if (tid == 0) s_rem = 0;
        lanes::lds_barrier();
        uint32_t before = incl - own;
        for (int i = 0; i < wave; ++i) before += s_a[i];
        if (before < want && want <= before + own) {   // one thread
            uint32_t r = want - before;
            int i = 0;
            while (hist[top - i] < r) r -= hist[top - i++];
            s_prefix = (uint32_t) (top - i);
            s_rem = r;
        }
        lanes::lds_barrier();
        at = s_prefix;
        const uint32_t got = s_rem;
        lanes::lds_barrier();
        return got;
    };
    // a histogram of the keys with (key & mask) == pref over every `skip`-th group of four keys of the row
    auto fill = [&](int bins, int shift, uint32_t mask, uint32_t pref, int skip) {
        for (int i = tid; i < bins; i += NT) hist[i] = 0;
        lanes::lds_barrier();
        const int step = NT * 4 * skip;
        for (int jj = tid * 4 * skip; jj < kv; jj += step * U) {
            float4 vv[U];
#pragma unroll
            for (int u = 0; u < U; ++u)
                if (jj + u * step < kv) vv[u] = *reinterpret_cast<const float4*>(row + jj + u * step);
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int j = jj + u * step;
                if (j >= kv) break;
                const uint32_t k[4] = {nd_key(vv[u].x), nd_key(vv[u].y), nd_key(vv[u].z), nd_key(vv[u].w)};
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    if (j + i < kv && (k[i] & mask) == pref) __atomic_fetch_add(&hist[(k[i] >> shift) & (uint32_t) (bins - 1)], 1u, __ATOMIC_RELAXED);
            }
        }
        lanes::lds_barrier();
    };
    uint32_t at = 0;
    if constexpr (ONCE) {
        // One read of a long row instead of five (they are what a row costs: the card's memory bandwidth).  Two histograms of one key
        // group in 8 give a bound with about topk * 4 / 3 + 256 keys above it; one pass collects those keys, in order within each group
        // of 128 positions; the exact threshold, the counts and the output then come from local memory.  Too many or too few keys above
        // the bound: the passes below, over all keys.  Either way the same rows, bit for bit.
        constexpr int CAP = 4096, GMAX = 4096;
        __shared__ uint32_t c_key[CAP], c_n;
        __shared__ uint16_t g_off[GMAX];
        __shared__ uint8_t c_idx[CAP], g_cnt[GMAX];
        const int groups = (kv + 127) / 128, gw = (groups + NW - 1) / NW, g0 = wave * gw, g1 = min(groups, g0 + gw);
        if (kv > 6 * topk && groups <= GMAX) {
            uint32_t lo = 0;
            fill(2048, 21, 0u, 0u, 8);
            const uint32_t r1 = find(2048, (uint32_t) (topk / 8 + topk / 24 + 32), at);
            if (r1 != 0) {
                lo = at << 21;
                fill(2048, 10, ~0u << 21, lo, 8);
                find(2048, r1, at);
                lo |= at << 10;
            }
            if (tid == 0) c_n = 0;
            lanes::lds_barrier();
            for (int gg = g0; gg < g1; gg += U) {
                float4 vv[U];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    vv[u] = float4{0.f, 0.f, 0.f, 0.f};
                    if (gg + u < g1 && (gg + u) * 128 + lane * 4 < kv) vv[u] = *reinterpret_cast<const float4*>(row + (gg + u) * 128 + lane * 4);
                }
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const int g = gg + u;
                    if (g >= g1) break;
                    const uint32_t k[4] = {nd_key(vv[u].x), nd_key(vv[u].y), nd_key(vv[u].z), nd_key(vv[u].w)};
                    uint32_t all = 0, mine = 0;
                    bool in[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        in[i] = g * 128 + lane * 4 + i < kv && k[i] >= lo;
                        const uint32_t m = __builtin_amdgcn_ballot_w32(in[i]);
                        all += __builtin_popcount(m);
                        mine = __builtin_amdgcn_mbcnt_lo(m, mine);
                    }
                    uint32_t off = 0;
                    if (all != 0) {
                        if (lane == 0) off = __atomic_fetch_add(&c_n, all, __ATOMIC_RELAXED);
                        off = lanes::lane_read(off, 0);
                    }
                    if (lane == 0) { g_cnt[g] = (uint8_t) all; g_off[g] = (uint16_t) min(off, 65535u); }
                    if (all == 0 || off + all > (uint32_t) CAP) continue;
                    mine += off;
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        if (in[i]) { c_key[mine] = k[i]; c_idx[mine] = (uint8_t) (lane * 4 + i); ++mine; }
                }
            }
            lanes::lds_barrier();
            const int n = (int) c_n;
            lanes::lds_barrier();
            if (n >= topk && n <= CAP) {
                uint32_t pref = 0, rem = (uint32_t) topk;
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    const int shift = p == 0 ? 21 : p == 1 ? 10 : 0, bins = p == 2 ? 1024 : 2048;
                    const uint32_t mask = p == 0 ? 0u : p == 1 ? ~0u << 21 : ~0u << 10;
                    for (int i = tid; i < bins; i += NT) hist[i] = 0;
                    lanes::lds_barrier();
                    for (int i = tid; i < n; i += NT)
                        if ((c_key[i] & mask) == pref) __atomic_fetch_add(&hist[(c_key[i] >> shift) & (uint32_t) (bins - 1)], 1u, __ATOMIC_RELAXED);
                    lanes::lds_barrier();
                    rem = find(bins, rem, at);
                    pref |= at << shift;
                }
                uint32_t gt = 0, eq = 0;
                for (int g = g0; g < g1; ++g) {
                    const int c = g_cnt[g], o = g_off[g];
                    for (int i = lane; i < c; i += 32) { gt += c_key[o + i] > pref; eq += c_key[o + i] == pref; }
                }
                gt = lanes::lane_sum(gt);
                eq = lanes::lane_sum(eq);
                if (lane == 0) { s_a[wave] = gt; s_b[wave] = eq; }
                lanes::lds_barrier();
                gt = eq = 0;
                for (int i = 0; i < wave; ++i) { gt += s_a[i]; eq += s_b[i]; }
                for (int g = g0; g < g1; ++g) {
                    const int c = g_cnt[g], o = g_off[g];
                    for (int b = 0; b < c; b += 32) {
                        const bool have = b + lane < c;
                        const uint32_t k = have ? c_key[o + b + lane] : 0u;
                        const uint32_t mg = __builtin_amdgcn_ballot_w32(have && k > pref), me = __builtin_amdgcn_ballot_w32(have && k == pref);
                        const uint32_t e = __builtin_amdgcn_mbcnt_lo(me, eq);
                        if (have && (k > pref || (k == pref && e < rem))) dst[__builtin_amdgcn_mbcnt_lo(mg, gt) + min(e, rem)] = g * 128 + c_idx[o + b + lane];
                        gt += __builtin_popcount(mg);
                        eq += __builtin_popcount(me);
                    }
                }
                return;
            }
        }
    }
    uint32_t pref = 0, rem = (uint32_t) topk;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int shift = p == 0 ? 21 : p == 1 ? 10 : 0, bins = p == 2 ? 1024 : 2048;
        fill(bins, shift, p == 0 ? 0u : p == 1 ? ~0u << 21 : ~0u << 10, pref, 1);
        rem = find(bins, rem, at);
        pref |= at << shift;
    }
    // wave w owns keys [w * run, (w + 1) * run): count, then write in order
    const int run = (kv + NT * 4 - 1) / (NT * 4) * 128, j0 = wave * run, j1 = min(kv, j0 + run);
    uint32_t gt = 0, eq = 0;
    for (int jj = j0 + lane * 4; jj < j1; jj += 128 * U) {
        float4 vv[U];
#pragma unroll
        for (int u = 0; u < U; ++u)
            if (jj + u * 128 < j1) vv[u] = *reinterpret_cast<const float4*>(row + jj + u * 128);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int j = jj + u * 128;
            if (j >= j1) break;
            const uint32_t k[4] = {nd_key(vv[u].x), nd_key(vv[u].y), nd_key(vv[u].z), nd_key(vv[u].w)};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                gt += j + i < j1 && k[i] > pref;
                eq += j + i < j1 && k[i] == pref;
            }
        }
    }
    gt = lanes::lane_sum(gt);
    eq = lanes::lane_sum(eq);
    if (lane == 0) { s_a[wave] = gt; s_b[wave] = eq; }
    lanes::lds_barrier();
    gt = eq = 0;
    for (int i = 0; i < wave; ++i) { gt += s_a[i]; eq += s_b[i]; }
    for (int bb = j0; bb < j1; bb += 128 * U) {
        float4 vv[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            vv[u] = float4{0.f, 0.f, 0.f, 0.f};
            if (bb + u * 128 + lane * 4 < j1) vv[u] = *reinterpret_cast<const float4*>(row + bb + u * 128 + lane * 4);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
        const int b = bb + u * 128, j = b + lane * 4;
        if (b >= j1) break;   // the whole wave
        const float4 v = vv[u];
        const uint32_t k[4] = {nd_key(v.x), nd_key(v.y), nd_key(v.z), nd_key(v.w)};
        uint32_t g_all = 0, e_all = 0, g_lt = 0, e_lt = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t mg = __builtin_amdgcn_ballot_w32(j + i < j1 && k[i] > pref);
            const uint32_t me = __builtin_amdgcn_ballot_w32(j + i < j1 && k[i] == pref);
            g_all += __builtin_popcount(mg);
            e_all += __builtin_popcount(me);
            g_lt = __builtin_amdgcn_mbcnt_lo(mg, g_lt);
            e_lt = __builtin_amdgcn_mbcnt_lo(me, e_lt);
        }
        uint32_t g = gt + g_lt, e = eq + e_lt;   // keys above / equal before this one
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (j + i >= j1) continue;
            const uint32_t at = g + min(e, rem);
            if (k[i] > pref) { dst[at] = j + i; ++g; }
            else if (k[i] == pref) { if (e < rem) dst[at] = j + i; ++e; }
        }
        gt += g_all;
        eq += e_all;
        }
    }
#endif
}
// ---- decode windows (T <= 8, captured graphs, the position on the device): the prompt kernel's arithmetic, so a row scores the same in
// a window of any width and in a prompt.  A fixed number of waves walks the keys up to the window's last position, each key read once
// for all rows: one launch fits every history, and an empty context costs nothing.
constexpr int kDecBlocks = 128;   // x 4 waves; 256 and 512 blocks and loading a tile ahead were not faster on either card
template <bool F16>
__global__ void __launch_bounds__(128) k_nano_dsa_scores_win(const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx,
                                                             const __nv_bfloat16* __restrict__ idx_k, float* __restrict__ scores,
                                                             const int32_t* __restrict__ pos_d, int T, int stride, float w_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const int lane = threadIdx.x & 31, pos = pos_d[0], last = pos + T - 1;
    int j0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 16;
    if (j0 > last) return;
    NdQueries Q;
    nd_load_queries<F16>(Q, q_idx, w_idx, T, lane, w_scale);
    for (; j0 <= last; j0 += kDecBlocks * 4 * 16) {
        float tot[8];
        nd_score_tile<F16>(Q, idx_k, j0, last, lane, tot);
        const int j = j0 + (lane & 15);
        if (lane < 16)   // rows 0 .. 7
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (i < T && j <= pos + i) scores[(int64_t) i * stride + j] = tot[i];
    }
#endif
}
/// The same for T <= 4: the 16 A rows are the four heads of four tokens, so a key tile takes 8 products (the kernel above fills its 16
/// rows with one head of T tokens and copies).  Each value has the same k-step and head order: the same bits.  U tiles in flight.
template <int U, bool F16>
__global__ void __launch_bounds__(128) k_nano_dsa_scores_win4(const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx,
                                                              const __nv_bfloat16* __restrict__ idx_k, float* __restrict__ scores,
                                                              const int32_t* __restrict__ pos_d, int T, int stride, float w_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const int lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4, pos = pos_d[0], last = pos + T - 1;
    const int step = (int) gridDim.x * 4 * 16;
    int j0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 16;
    if (j0 > last) return;
    nd_s8 a[8];
    float w[2][4];   // this lane's two tokens
    const __nv_bfloat16* q = q_idx + ((int64_t) min(n >> 2, T - 1) * 4 + (n & 3)) * 128 + 8 * hh;
#pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = *reinterpret_cast<const nd_s8*>(q + k * 16);
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int h = 0; h < 4; ++h) w[p][h] = nd_kvf<F16>(w_idx[(int64_t) min(2 * hh + p, T - 1) * 4 + h]) * w_scale;
    for (; j0 <= last; j0 += step * U) {
        nd_s8 kb[U][8];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const __nv_bfloat16* kp = idx_k + (int64_t) min(j0 + u * step + n, last) * 128 + 8 * hh;
#pragma unroll
            for (int k = 0; k < 8; ++k) kb[u][k] = *reinterpret_cast<const nd_s8*>(kp + k * 16);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int j = j0 + u * step + n;
            if (j - n > last) break;
            const nd_f8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            nd_f8 d[2];
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int k = s * 4;
                nd_f8 x = nd_mm<F16>(a[k], kb[u][k], z);
                x += nd_mm<F16>(a[k + 1], kb[u][k + 1], z);
                nd_f8 y = nd_mm<F16>(a[k + 2], kb[u][k + 2], z);
                y += nd_mm<F16>(a[k + 3], kb[u][k + 3], z);
                d[s] = x + y;
            }
            d[0] += d[1];
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int t = 2 * hh + p;
                float tot = 0.0f;
#pragma unroll
                for (int h = 0; h < 4; ++h) tot = fmaf(w[p][h], fmaxf(0.0f, d[0][4 * p + h]), tot);
                if (t < T && j <= pos + t) scores[(int64_t) t * stride + j] = tot;
            }
        }
    }
#endif
}
bool nano_dsa_window(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k, float* scores, int32_t* out,
                     const int32_t* pos_d, int T, int capacity, int topk, cudaStream_t st, int parts) {
    static const bool off = [] { const char* e = std::getenv("STRATA_NANO_DSA_DECODE"); return e != nullptr && e[0] == '0'; }();
    if (off || T < 1 || T > 8 || capacity % 4 != 0 || !nano_dsa_wmma_on()) return false;
    const float ws = 1.0f / sqrtf(512.0f);
    const int v2 = g_dsa_v2;
    if ((parts & 1) && (v2 & 1) && T <= 4) {
        // 1 tile or 128 blocks: slower past the card's cache
        if (nano_kv_f16()) k_nano_dsa_scores_win4<2, true><<<256, 128, 0, st>>>(q_idx, w_idx, idx_k, scores, pos_d, T, capacity, ws);
        else k_nano_dsa_scores_win4<2, false><<<256, 128, 0, st>>>(q_idx, w_idx, idx_k, scores, pos_d, T, capacity, ws);
    } else if (parts & 1) {
        if (nano_kv_f16()) k_nano_dsa_scores_win<true><<<kDecBlocks, 128, 0, st>>>(q_idx, w_idx, idx_k, scores, pos_d, T, capacity, ws);
        else k_nano_dsa_scores_win<false><<<kDecBlocks, 128, 0, st>>>(q_idx, w_idx, idx_k, scores, pos_d, T, capacity, ws);
    }
    if ((parts & 2) && (v2 & 8)) k_nano_topk_rows<32, 4, true><<<T, 1024, 0, st>>>(scores, capacity, out, 0, topk, pos_d);
    else if ((parts & 2) && (v2 & 2)) k_nano_topk_rows<32, 4, false><<<T, 1024, 0, st>>>(scores, capacity, out, 0, topk, pos_d);
    else if (parts & 2) k_nano_topk_rows<32, 1, false><<<T, 1024, 0, st>>>(scores, capacity, out, 0, topk, pos_d);
    if (parts & 4) k_nano_topk_rows<8, 1, false><<<T, 256, 0, st>>>(scores, capacity, out, 0, topk, pos_d);   // the bench's comparison
    return true;
}
// ---- sparse attention (16 query heads on one K/V head, head_dim 256, bf16 K/V): one block a query, wave w owns dims
// [64 w, 64 w + 64) for q.k and p.v; 32 selected cells at a time (Qwen4's S6 prompt attention, prompt_attn_wmma_body, KVM 0, on
// bf16).  q and K, V enter exactly; p as three bf16 parts (its 24 bits); online softmax and all sums in FP32.
// SPLIT (a decode window): blockIdx.y = one of 16 equal runs of the row's cells, walked side by side; its unnormalised sums, largest
// exponent and weight sum go to split_o / split_ml for k_nano_mqa_merge, and the row's position comes from the device.
// F16: q, K, V are fp16; p then goes in as two fp16 parts, the lower one scaled up (22 bits of p, the products' other factor has 11).
template <bool SPLIT, bool F16, bool O16>   // O16: the output rows are fp16 (nano_act_f16)
__global__ void __launch_bounds__(128) k_nano_mqa_wmma(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k_cache,
                                                       const __nv_bfloat16* __restrict__ v_cache, const int32_t* __restrict__ sparse, int topk,
                                                       __nv_bfloat16* __restrict__ out, int pos_start, float scale_log2,
                                                       const int32_t* __restrict__ page_table, const int32_t* __restrict__ pos_d, float* __restrict__ split_o,
                                                       float* __restrict__ split_ml) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    constexpr int HD = 256, G = 16, WCH = 32;
    struct alignas(16) Smem {
        float part[4][G][WCH + 1];   // q.k per dim group
        float p[G][WCH + 1];
        uint16_t v[4][WCH][72];      // per wave: the chunk's V slice (64 bf16 a cell, 144-byte rows)
        int valid[WCH];
        float alpha[G], lsum[G], mrow[G];
    };
    __shared__ Smem S;
    const int qi = blockIdx.x;
    if (SPLIT) {
        pos_start = pos_d[0];
        if (pos_start + (int) gridDim.x <= topk) sparse = nullptr;
    }
    const int kv = pos_start + qi + 1;
    q += (size_t) qi * G * HD;
    out += (size_t) qi * G * HD;
    const int32_t* ids = sparse ? sparse + (size_t) qi * topk : nullptr;   // null: every key (kv <= topk)
    int n = min(topk, kv), first = 0;   // a row with fewer keys than topk lists them first, then -1
    if (SPLIT) {
        const int run = (n + 15) / 16;
        first = min(n, (int) blockIdx.y * run);
        n = min(n, first + run) - first;
        if (ids) ids += first;
    }
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, col = lane & 15, half = lane >> 4, dim0 = wave * 64;
    if (t < G) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    nd_s8 qa[4];
    nd_f8 acc[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        qa[k] = *reinterpret_cast<const nd_s8*>(q + (size_t) col * HD + dim0 + k * 16 + 8 * half);
        acc[k] = nd_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
    lanes::lds_barrier();
    for (int c0 = 0; c0 < n; c0 += WCH) {
        int row = c0 + lane < n ? (ids ? ids[c0 + lane] : first + c0 + lane) : -1;
        // NANO KV streaming: a streamed layer's cell -> its VRAM slot (kv_stream_resolve_nano ran for these rows just before);
        // -1 only after a resolve overflow (counted in ctl[3], reported on the host): slot 0 keeps the load inside the pool
        if (page_table && row >= 0) { row = page_table[row]; if (row < 0) row = 0; }
        {   // V: this lane's cell, 64 dims
            uint4 v[4];
            uint4 v2[4];
            const uint4* src = reinterpret_cast<const uint4*>(v_cache + (size_t) (row >= 0 ? row : 0) * HD + dim0);
#pragma unroll
            for (int j = 0; j < 4; ++j) { v[j] = src[j]; v2[j] = src[j + 4]; }
            nd_s8 kx[2][4];
            const int other = lanes::lane_xor<16>(row);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int rr = nt == half ? row : other;   // lane nt * 16 + col's
                const __nv_bfloat16* kp = k_cache + (size_t) (rr >= 0 ? rr : 0) * HD + dim0 + 8 * half;
#pragma unroll
                for (int k = 0; k < 4; ++k) kx[nt][k] = *reinterpret_cast<const nd_s8*>(kp + k * 16);
            }
            uint4* dst = reinterpret_cast<uint4*>(&S.v[wave][lane][0]);
#pragma unroll
            for (int j = 0; j < 4; ++j) { dst[j] = v[j]; dst[j + 4] = v2[j]; }
            if (wave == 0) S.valid[lane] = row >= 0;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                nd_f8 sc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int k = 0; k < 4; ++k) sc = nd_mm<F16>(qa[k], kx[nt][k], sc);
#pragma unroll
                for (int i = 0; i < 8; ++i) S.part[wave][half * 8 + i][nt * 16 + col] = sc[i];
            }
        }
        lanes::lds_barrier();
        {   // online softmax: head t / 8, 4 cells a thread
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.valid[c] ? ((S.part[0][r][c] + S.part[1][r][c]) + (S.part[2][r][c] + S.part[3][r][c])) * scale_log2 : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
            mx = fmaxf(mx, lanes::lane_xor<1>(mx));   // (1, 2, 4: a sum's order is part of its bits)
            mx = fmaxf(mx, lanes::lane_xor<2>(mx));
            mx = fmaxf(mx, lanes::lane_xor<4>(mx));
            const float m_old = S.mrow[r], m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
            sum += lanes::lane_xor<1>(sum);
            sum += lanes::lane_xor<2>(sum);
            sum += lanes::lane_xor<4>(sum);
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        lanes::lds_barrier();
        {   // p.v over this wave's 64 dims
            nd_f8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = nd_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if constexpr (F16) {
                nd_s8 ah[2], v[2][4];
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int cb = ks * 16 + 8 * half;
                    nd_s8 al;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float pv = S.p[col][cb + i];
                        const float hv = pv < 6.103515625e-05f ? 0.0f : pv;   // under 2^-14: all of it in the scaled part, not in fp16's subnormals
                        const __half h = __float2half(hv);
                        ah[ks][i] = (short) nd_h_bits(hv);
                        al[i] = (short) nd_h_bits((pv - __half2float(h)) * 16384.0f);   // the difference is exact
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) v[ks][j][i] = (short) S.v[wave][cb + i][j * 16 + col];
                        tmp[j] = nd_mm<true>(al, v[ks][j], tmp[j]);
                    }
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    tmp[j] *= 1.0f / 16384.0f;
                    tmp[j] = nd_mm<true>(ah[0], v[0][j], tmp[j]);
                    tmp[j] = nd_mm<true>(ah[1], v[1][j], tmp[j]);
                }
            } else {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cb = ks * 16 + 8 * half;
                nd_s8 ah, am, al;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float pv = S.p[col][cb + i];
                    const uint16_t hi = nd_bf_bits(pv);
                    const float r1 = pv - __uint_as_float((uint32_t) hi << 16);   // exact
                    const uint16_t mid = nd_bf_bits(r1);
                    ah[i] = (short) hi;
                    am[i] = (short) mid;
                    al[i] = (short) nd_bf_bits(r1 - __uint_as_float((uint32_t) mid << 16));   // exact: 24 = 3 x 8 bits
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    nd_s8 b;
#pragma unroll
                    for (int i = 0; i < 8; ++i) b[i] = (short) S.v[wave][cb + i][j * 16 + col];
                    tmp[j] = nd_mm<F16>(al, b, tmp[j]);
                    tmp[j] = nd_mm<F16>(am, b, tmp[j]);
                    tmp[j] = nd_mm<F16>(ah, b, tmp[j]);
                }
            }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float a = S.alpha[half * 8 + i];
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[j][i] = fmaf(acc[j][i], a, tmp[j][i]);
            }
        }
        // no barrier: S.v is this wave's own; part / valid are not read here, and p / alpha are rewritten only after the next
        // chunk's first barrier, which every wave reaches after its p.v
    }
    lanes::lds_barrier();
    if (SPLIT) {
        float* o = split_o + ((size_t) qi * 16 + blockIdx.y) * G * HD;
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) o[(size_t) (half * 8 + i) * HD + dim0 + j * 16 + col] = acc[j][i];
        if (t < G) {
            float* ml = split_ml + (((size_t) qi * 16 + blockIdx.y) * G + t) * 2;
            ml[0] = S.mrow[t];
            ml[1] = S.lsum[t];
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float l = S.lsum[half * 8 + i], inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t o = O16 ? nd_h_bits(acc[j][i] * inv) : nd_bf_bits(acc[j][i] * inv);
            __builtin_memcpy(&out[(size_t) (half * 8 + i) * HD + dim0 + j * 16 + col], &o, 2);
        }
    }
#endif
}
/// The 16 splits of a row's 16 heads into the row's output: one block a head.
__global__ void __launch_bounds__(256) k_nano_mqa_merge(const float* __restrict__ split_o, const float* __restrict__ split_ml, __nv_bfloat16* __restrict__ out, bool o16) {
    const int d = threadIdx.x, qi = blockIdx.x >> 4, h = blockIdx.x & 15;
    const float *ml = split_ml + ((size_t) qi * 256 + h) * 2, *o = split_o + ((size_t) qi * 256 + h) * 256 + d;
    float m[16], l[16], v[16], mx = -INFINITY;
#pragma unroll
    for (int s = 0; s < 16; ++s) { m[s] = ml[s * 32]; l[s] = ml[s * 32 + 1]; v[s] = o[(size_t) s * 4096]; }
#pragma unroll
    for (int s = 0; s < 16; ++s) mx = fmaxf(mx, m[s]);
    float sum = 0.0f, acc = 0.0f;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        const float w = l[s] > 0.0f ? exp2f(m[s] - mx) : 0.0f;   // an empty split: weight 0, its values are 0
        sum = fmaf(l[s], w, sum);
        acc = fmaf(v[s], w, acc);
    }
    const float y = sum > 0.0f ? acc / sum : 0.0f;
    const uint16_t r = o16 ? nd_h_bits(y) : nd_bf_bits(y);
    __builtin_memcpy(&out[(size_t) blockIdx.x * 256 + d], &r, 2);
}
void nano_mqa_wmma(const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const int32_t* sparse, int topk,
                   __nv_bfloat16* out, int pos_start, int T, cudaStream_t st, const int32_t* page_table) {
    const float sc = (1.0f / 16.0f) * 1.4426950408889634f;
    auto go = [&](auto kv, auto o) {
        k_nano_mqa_wmma<false, decltype(kv)::value, decltype(o)::value><<<T, 128, 0, st>>>(q, k_cache, v_cache, sparse, topk, out, pos_start, sc, page_table, nullptr, nullptr, nullptr);
    };
    using Y = std::true_type; using N = std::false_type;
    if (nano_kv_f16()) { if (nano_act_f16()) go(Y{}, Y{}); else go(Y{}, N{}); }
    else { if (nano_act_f16()) go(N{}, Y{}); else go(N{}, N{}); }
}
static int g_mqa_win = -1;
bool nano_mqa_window_on() {   // STRATA_NANO_MQA_WIN=0: decode windows attend with the scalar kernel (bf16 K/V only)
    static const bool env = [] { const char* e = std::getenv("STRATA_NANO_MQA_WIN"); return e == nullptr || e[0] != '0'; }();
    return (g_mqa_win < 0 ? env : g_mqa_win != 0) && nano_dsa_wmma_on();
}
bool nano_kv_f16() { return strata::nano::g_kv_f16; }
bool nano_mqa_window(const __nv_bfloat16* q, const void* k_cache, const void* v_cache, const int32_t* sparse, int topk, __nv_bfloat16* out,
                     float* split_o, float* split_ml, const int32_t* pos_d, int T, cudaStream_t st, const int32_t* page_table) {
    if (T < 1 || T > 8 || pos_d == nullptr || !nano_mqa_window_on()) return false;
    const float sc = (1.0f / 16.0f) * 1.4426950408889634f;
    const auto *k = static_cast<const __nv_bfloat16*>(k_cache), *v = static_cast<const __nv_bfloat16*>(v_cache);
    const dim3 g((unsigned) T, 16);
    if (nano_kv_f16()) k_nano_mqa_wmma<true, true, false><<<g, 128, 0, st>>>(q, k, v, sparse, topk, nullptr, 0, sc, page_table, pos_d, split_o, split_ml);
    else k_nano_mqa_wmma<true, false, false><<<g, 128, 0, st>>>(q, k, v, sparse, topk, nullptr, 0, sc, page_table, pos_d, split_o, split_ml);
    k_nano_mqa_merge<<<(unsigned) (T * 16), 256, 0, st>>>(split_o, split_ml, out, nano_act_f16());
    return true;
}
}  // namespace dsa

// ==== src/nano/nano_q8x.cu
namespace q8x {
using namespace strata::nano::nk;
namespace lanes = strata::kernels::lanes;
__device__ __forceinline__ float qx_bf(uint32_t bits16) { return __uint_as_float(bits16 << 16); }
__device__ __forceinline__ uint16_t qx_to_bf(float x) {   // nc_f32_to_bf16_dev
    const uint32_t i = __float_as_uint(x);
    return ((i & 0x7FFFFFFFu) > 0x7F800000u) ? (uint16_t) ((i >> 16) | 64u) : (uint16_t) ((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
}
__device__ __forceinline__ uint16_t qx_to_half(float x) {   // nearest even; the largest finite value instead of an infinity, a NaN stays one
    const half h = __float2half(x > 65504.0f ? 65504.0f : x < -65504.0f ? -65504.0f : x);
    uint16_t r;
    __builtin_memcpy(&r, &h, 2);
    return r;
}
__device__ __forceinline__ float qx_half(uint32_t bits16) {
    const uint16_t r = (uint16_t) bits16;
    half h;
    __builtin_memcpy(&h, &r, 2);
    return __half2float(h);
}
struct QxOut {
    float* f32;          ///< [T][N] or null
    uint16_t* bf16;      ///< [T][N] or null
    NanoSplit6 sp;       ///< used when both are null
    float act;           ///< > 0: the clamped ReLU^2 of the sum, (act tanh(x / act))^2 for x > 0, before it is stored
    bool half;           ///< bf16 holds fp16 (nano_act_f16)
};
template <int M, int ROWS, int NW, int U, bool H16>   // H16: the activations are fp16
__global__ void __launch_bounds__(NW * 32) k_nano_q8x(const uint8_t* __restrict__ W, const uint16_t* __restrict__ A, const QxOut out,
                                                      int K, int N) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int row0 = (int) blockIdx.x * ROWS;
    const int bundles = K >> 7;                       // K is a multiple of 128
    const size_t row_bytes = (size_t) (K >> 5) * 34;
    const int sub = lane >> 3, word = lane & 7;
    float acc[M][ROWS] = {};
    for (int b = w; b < bundles; b += NW * U) {
        uint2 x[U][M];
        uint32_t q[U][ROWS];
        half d[U][ROWS];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int bb = b + u * NW;
            if (bb < bundles) {
                const int blk = bb * 4 + sub;
#pragma unroll
                for (int m = 0; m < M; ++m)
                    x[u][m] = *reinterpret_cast<const uint2*>(A + (size_t) m * K + (size_t) blk * 32 + word * 4);
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const uint8_t* p = W + (size_t) (row0 + (row0 + r < N ? r : 0)) * row_bytes + (size_t) blk * 34;
                    d[u][r] = *reinterpret_cast<const half*>(p);
                    q[u][r] = *reinterpret_cast<const uint32_t*>(p + 2 + word * 4);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u * NW < bundles) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const int v = (int) q[u][r];
                    const float q0 = (float) ((v << 24) >> 24), q1 = (float) ((v << 16) >> 24), q2 = (float) ((v << 8) >> 24),
                                q3 = (float) (v >> 24);
                    const float df = __half2float(d[u][r]);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        float t = q0 * (H16 ? qx_half(x[u][m].x) : qx_bf(x[u][m].x & 0xFFFFu));
                        t = fmaf(q1, (H16 ? qx_half(x[u][m].x >> 16) : __uint_as_float(x[u][m].x & 0xFFFF0000u)), t);
                        t = fmaf(q2, (H16 ? qx_half(x[u][m].y) : qx_bf(x[u][m].y & 0xFFFFu)), t);
                        t = fmaf(q3, (H16 ? qx_half(x[u][m].y >> 16) : __uint_as_float(x[u][m].y & 0xFFFF0000u)), t);
                        acc[m][r] = fmaf(df, t, acc[m][r]);
                    }
                }
            }
        }
    }
    constexpr int P = lanes::pow2_ceil(M * ROWS), SH = lanes::tshift<P>();
    __shared__ float part[NW][P];
    float v[P] = {};
#pragma unroll
    for (int i = 0; i < M * ROWS; ++i) v[i] = acc[i / ROWS][i % ROWS];
    const float mine = lanes::tsum<P>(v, lane);
    if ((lane & ((1 << SH) - 1)) == 0) part[w][lane >> SH] = mine;
    lanes::lds_barrier();
    const int e = threadIdx.x;
    if (e >= M * ROWS) return;
    const int m = e / ROWS, col = row0 + e % ROWS;
    if (col >= N) return;
    float s = part[0][e];
#pragma unroll
    for (int i = 1; i < NW; ++i) s += part[i][e];
    if (out.act > 0.0f) {
        const float c = s > 0.0f ? out.act * tanhf(s * (1.0f / out.act)) : 0.0f;
        s = c * c;
    }
    if (out.f32 != nullptr) {
        out.f32[(size_t) m * N + col] = s;
    } else if (out.bf16 != nullptr) {
        out.bf16[(size_t) m * N + col] = out.half ? qx_to_half(s) : qx_to_bf(s);
    } else {
        int c = col, i = 0;
        while (i < 5 && c >= out.sp.d[i]) c -= out.sp.d[i++];
        if ((out.sp.wide >> i) & 1u) reinterpret_cast<float*>(out.sp.o[i])[(size_t) m * out.sp.d[i] + c] = s;
        else reinterpret_cast<uint16_t*>(out.sp.o[i])[(size_t) m * out.sp.d[i] + c] = (out.sp.half >> i) & 1u ? qx_to_half(s) : qx_to_bf(s);
    }
}
template <int M, int ROWS, int NW, int U>
void qx_go(const uint8_t* W, const uint16_t* A, const QxOut& o, int K, int N, cudaStream_t st) {
    if (o.half) k_nano_q8x<M, ROWS, NW, U, true><<<(unsigned) ((N + ROWS - 1) / ROWS), NW * 32, 0, st>>>(W, A, o, K, N);
    else k_nano_q8x<M, ROWS, NW, U, false><<<(unsigned) ((N + ROWS - 1) / ROWS), NW * 32, 0, st>>>(W, A, o, K, N);
}
int g_layout = -1;   // tests: 0.. forces a layout
template <int M>
void qx_layout(const uint8_t* W, const uint16_t* A, const QxOut& o, int K, int N, cudaStream_t st) {
    const int l = g_layout >= 0 ? g_layout : nano_q8x_layout(K, N, M);
    switch (l) {
    case 0: qx_go<M, 1, 4, 1>(W, A, o, K, N, st); break;
    case 1: qx_go<M, 1, 4, 2>(W, A, o, K, N, st); break;
    case 2: qx_go<M, 2, 4, 1>(W, A, o, K, N, st); break;
    case 3: qx_go<M, 2, 4, 2>(W, A, o, K, N, st); break;
    case 4: qx_go<M, 4, 2, 1>(W, A, o, K, N, st); break;
    default: qx_go<M, 2, 2, 2>(W, A, o, K, N, st); break;
    }
}
int nano_q8x_layout(int K, int N, int M) { (void) K; (void) N; (void) M; return 3; }
bool nano_q8x_linear(const __nv_bfloat16* A, const void* W, int K, int N, int T, __nv_bfloat16* C, float* Cf, const NanoSplit6* split,
                     cudaStream_t st, float act_clamp) {
    if (T < 1 || T > 8 || K % 128 != 0 || N < 1 || (C == nullptr && Cf == nullptr && split == nullptr)) return false;
    QxOut o{};
    o.f32 = Cf;
    o.act = act_clamp;
    o.half = nano_act_f16();
    o.bf16 = Cf == nullptr && split == nullptr ? reinterpret_cast<uint16_t*>(C) : nullptr;
    if (split != nullptr) o.sp = *split;
    const uint8_t* w = static_cast<const uint8_t*>(W);
    const uint16_t* a = reinterpret_cast<const uint16_t*>(A);
    const bool clean = cudaPeekAtLastError() == cudaSuccess;   // an older error is not this launch's
    switch (T) {
    case 1: qx_layout<1>(w, a, o, K, N, st); break;
    case 2: qx_layout<2>(w, a, o, K, N, st); break;
    case 3: qx_layout<3>(w, a, o, K, N, st); break;
    case 4: qx_layout<4>(w, a, o, K, N, st); break;
    case 5: qx_layout<5>(w, a, o, K, N, st); break;
    case 6: qx_layout<6>(w, a, o, K, N, st); break;
    case 7: qx_layout<7>(w, a, o, K, N, st); break;
    default: qx_layout<8>(w, a, o, K, N, st); break;
    }
    const cudaError_t e = cudaPeekAtLastError();
    if (clean && e != cudaSuccess) { (void) cudaGetLastError();   // reported here; the caller's other path is judged by its own launch
        std::fprintf(stderr, "[nano] q8x (N %d K %d T %d): %s\n", N, K, T, cudaGetErrorString(e)); return false; }
    return true;
}
}  // namespace q8x

// ==== src/kernels/cuda/nano_experts.cu
namespace nx {
using namespace strata::kernels;
// ---- UP's device helpers (nc_kernels.cu:61-73, 75-87, 110-119, 128-139), the non-sm_80 paths: the same bits on HIP
__device__ __forceinline__ uint16_t nx_f32_to_bf16(float x) {
    const uint32_t i = __float_as_uint(x);
    return ((i & 0x7FFFFFFFu) > 0x7F800000u) ? (uint16_t) ((i >> 16) | 64u)
                                             : (uint16_t) ((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
}
__device__ __forceinline__ float nx_bf16_to_f32(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }
__device__ __forceinline__ float nx_bf16_round(float x) { return nx_bf16_to_f32(nx_f32_to_bf16(x)); }
__device__ __forceinline__ float nx_clamped_relu2(float x, float clamp_scale, float inv_clamp) {   // inv_clamp < 0: f32_mid, no rounding before the square
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * fabsf(inv_clamp));
    if (inv_clamp > 0.0f) c = nx_bf16_round(c);
    return (c > 0.0f) ? (c * c) : 0.0f;
}
inline float nx_inv_clamp(float clamp) { return strata::nano::f32_mid() ? -1.0f / clamp : 1.0f / clamp; }
__device__ __forceinline__ float nx_e8m0(uint8_t e) {
    if (e == 0) return 0.0f;
    return __uint_as_float((uint32_t) e << 23);
}
// 2 * |E2M1| = {0,1,2,3,4,6,8,12}, sign bit 3
__device__ __forceinline__ float nx_e2m1_2x(uint32_t nib) {
    const uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    const float v = __uint2float_rn(mag);
    return __uint_as_float(__float_as_uint(v) | ((nib & 8u) << 28));
}
__device__ __forceinline__ float2 nx_bf162(uint32_t p) {
    float2 r;
    r.x = __uint_as_float((p & 0xFFFFu) << 16);
    r.y = __uint_as_float(p & 0xFFFF0000u);
    return r;
}
typedef const STRATA_GLOBAL_MEM uint8_t* nx_bytes;   // weights: a pointer from an integer table, known to be the card's memory
// One GGUF MXFP4 block (17 bytes, any alignment) -> its 32 values as 4 words of 8 nibbles in VALUE order (UP's packed
// layout: word u holds values 8u .. 8u+7, value 8u+i in bits 4i..4i+3), and the half scale.
__device__ __forceinline__ void nx_load_block(nx_bytes b, uint32_t (&w)[4], float& sc_half) {
    sc_half = 0.5f * nx_e8m0(b[0]);
    uint32_t q[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        q[j] = (uint32_t) b[1 + 4 * j] | ((uint32_t) b[2 + 4 * j] << 8) | ((uint32_t) b[3 + 4 * j] << 16) |
               ((uint32_t) b[4 + 4 * j] << 24);
    // values 0..15: low nibbles of qs[0..15]; 16..31: high nibbles.  q[j] holds qs[4j..4j+3].
#pragma unroll
    for (int h = 0; h < 2; ++h) {        // h = 0: low nibbles -> words 0, 1; h = 1: high nibbles -> words 2, 3
#pragma unroll
        for (int half = 0; half < 2; ++half) {   // word 2h + half: qs[8 half .. 8 half + 7]
            const uint32_t a = q[2 * half], c = q[2 * half + 1];
            const uint32_t sa = h ? (a >> 4) : a, sc = h ? (c >> 4) : c;
            w[2 * h + half] = (sa & 0xFu) | ((sa >> 4) & 0xF0u) | ((sa >> 8) & 0xF00u) | ((sa >> 12) & 0xF000u) |
                              ((sc & 0xFu) << 16) | ((sc << 12) & 0xF00000u) | ((sc << 8) & 0xF000000u) |
                              ((sc << 4) & 0xF0000000u);
        }
    }
}
// the activations' 16 bits: bf16, or fp16 (h16, f32_mid.hpp g_act_f16)
__device__ __forceinline__ float nx_half(uint32_t b) {
    const uint16_t r = (uint16_t) b;
    half h;
    __builtin_memcpy(&h, &r, 2);
    return __half2float(h);
}
__device__ __forceinline__ float2 nx_162(uint32_t p, bool h16) { return h16 ? make_float2(nx_half(p), nx_half(p >> 16)) : nx_bf162(p); }
__device__ __forceinline__ uint16_t nx_16(float x, bool h16) {
    if (!h16) return nx_f32_to_bf16(x);
    const half h = __float2half(x > 65504.0f ? 65504.0f : x);   // a clamped ReLU^2: never negative
    uint16_t r;
    __builtin_memcpy(&r, &h, 2);
    return r;
}
#define NX_DECODE8(p, sc)                                                                         \
    const float w0 = nx_e2m1_2x(p) * sc, w1 = nx_e2m1_2x(p >> 4) * sc, w2 = nx_e2m1_2x(p >> 8) * sc,  \
                w3 = nx_e2m1_2x(p >> 12) * sc, w4 = nx_e2m1_2x(p >> 16) * sc,                     \
                w5 = nx_e2m1_2x(p >> 20) * sc, w6 = nx_e2m1_2x(p >> 24) * sc,                     \
                w7 = nx_e2m1_2x(p >> 28) * sc;
#define NX_FMA8(acc, xv)                                                                                  \
    {                                                                                                     \
        const float2 x0 = nx_162(xv.x, h16), x1 = nx_162(xv.y, h16), x2 = nx_162(xv.z, h16), x3 = nx_162(xv.w, h16);  \
        acc = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,                                 \
              fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, acc))))))));                    \
    }
// Lane `lane`'s part of one weight row times R activation rows (acc[m] += w . xr[m]): the row's blocks lane, lane + LANES, ..
// The number format and R are template arguments: neither is tested in the inner loop.  A block's activations are requested before the
// first of them is waited for: all of them for R <= 2 (nearly every group of a decode window), a word's R rows for more (registers).
// The products and the order of the fused adds are the same for every R.
template <bool H16, int R, int LANES>
__device__ __forceinline__ void nx_row_dot(nx_bytes wrow, const uint4* const* xr, int lane, int n_blocks, float* acc) {
    constexpr bool h16 = H16;
    constexpr int A = R <= 2 ? 4 : 1;   // the words requested together
    for (int blk = lane; blk < n_blocks; blk += LANES) {
        uint4 xs[R][A];
        if constexpr (A == 4) {
#pragma unroll
            for (int m = 0; m < R; ++m)
#pragma unroll
                for (int u = 0; u < 4; ++u) xs[m][u] = xr[m][(blk << 2) + u];
        }
        uint32_t wd[4];
        float sc_half;
        nx_load_block(wrow + (size_t) blk * kMxfp4BlockBytes, wd, sc_half);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if constexpr (A == 1) {
                asm volatile("" ::: "memory");   // the scheduler would request the next words too: more registers than 12 waves have
#pragma unroll
                for (int m = 0; m < R; ++m) xs[m][0] = xr[m][(blk << 2) + u];
            }
            const uint32_t p = wd[u];
            NX_DECODE8(p, sc_half)
#pragma unroll
            for (int m = 0; m < R; ++m) NX_FMA8(acc[m], xs[m][A == 4 ? u : 0])
        }
    }
}
// One weight row times a chunk of cnt <= 8 activation rows (row(m)), 2 O lanes a row: store(m, sum) in one lane for each m.  Every size is
// its own code: no test of cnt in the loop, and no registers for rows that are not there.
template <bool H16, int R, int O, typename Row, typename Store>
__device__ __forceinline__ void nx_chunk(nx_bytes wrow, int cnt, int lane, int n_blocks, Row&& row, Store&& store) {
    if constexpr (R < 8) {
        if (cnt != R) { nx_chunk<H16, R + 1, O>(wrow, cnt, lane, n_blocks, row, store); return; }
    }
    constexpr int P = lanes::pow2_ceil(R), SH = lanes::tshift<P, 2 * O>();
    const uint4* xr[R];
#pragma unroll
    for (int m = 0; m < R; ++m) xr[m] = reinterpret_cast<const uint4*>(row(m));
    float acc[P] = {};
    nx_row_dot<H16, R, 2 * O>(wrow, xr, lane, n_blocks, acc);
    const float s = lanes::tsum<P, O>(acc, lane);   // P sums at once
    if ((lane & ((1 << SH) - 1)) == 0 && (lane >> SH) < R) store(lane >> SH, s);
}
// up: 16 rows a 128-thread block, 8 lanes a row (UP k_mxfp4_w1_act_grouped); a group's entries in chunks of 8
template <bool H16>
__global__ void __launch_bounds__(128) nano_up_kernel(const unsigned long long* __restrict__ grp_up,
                                                      const int32_t* __restrict__ grp_start,
                                                      const int32_t* __restrict__ n_groups,
                                                      const int32_t* __restrict__ ent_tok, const uint16_t* __restrict__ x,
                                                      uint16_t* __restrict__ inter, int n_in, int n_ff, float clamp,
                                                      float inv_clamp) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int sub_wid = threadIdx.x >> 3, sub_lane = threadIdx.x & 7;
    const int row = blockIdx.x * 16 + sub_wid;
    if (row >= n_ff) return;   // whole groups of 8 lanes: no block barrier below
    const int n_blocks = n_in >> 5;
    const nx_bytes wrow = (nx_bytes) grp_up[g] + (size_t) row * (size_t) n_blocks * kMxfp4BlockBytes;
    for (int m0 = e0; m0 < e1; m0 += 8) {
        const int cnt = min(8, e1 - m0);
        nx_chunk<H16, 1, 4>(wrow, cnt, sub_lane, n_blocks, [&](int m) { return x + (int64_t) ent_tok[m0 + m] * n_in; }, [&](int m, float s) {
            inter[(int64_t) (m0 + m) * n_ff + row] = nx_16(nx_clamped_relu2(s, clamp, inv_clamp), H16);
        });
    }
}
// down: 4 rows a 128-thread block, 32 lanes a row (UP k_mxfp4_w2_accum_grouped), unweighted rows out
template <bool H16>
__global__ void __launch_bounds__(128) nano_down_kernel(const unsigned long long* __restrict__ grp_up,
                                                        const unsigned long long* __restrict__ grp_down, size_t down_off,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_dst,
                                                        const uint16_t* __restrict__ inter, float* __restrict__ out,
                                                        int n_ff, int n_out) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= n_out) return;   // whole warps: no block barrier below
    const int n_blocks = n_ff >> 5;
    const nx_bytes base = grp_down ? (nx_bytes) grp_down[g] : (nx_bytes) grp_up[g] + down_off;
    const nx_bytes wrow = base + (size_t) row * (size_t) n_blocks * kMxfp4BlockBytes;
    for (int m0 = e0; m0 < e1; m0 += 8) {
        const int cnt = min(8, e1 - m0);
        nx_chunk<H16, 1, 16>(wrow, cnt, lane, n_blocks, [&](int m) { return inter + (int64_t) (m0 + m) * n_ff; },
                          [&](int m, float s) { out[(int64_t) ent_dst[m0 + m] * n_out + row] = s; });
    }
}
#undef NX_DECODE8
#undef NX_FMA8
#if defined(__HIPCC__)
#define NX_FAST_PATHS 1
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define NX_GFX12 1
#endif
constexpr int kKs = 256;                    // K values a slice
constexpr int kRowSlice = kKs / 32 * 17;    // raw bytes of one row's slice (136)
constexpr int kXs = kKs + 8;                // bf16 a staged activation row (WMMA), padded against bank conflicts
typedef short nx_bf8 __attribute__((ext_vector_type(8)));
typedef float nx_f8 __attribute__((ext_vector_type(8)));
// 4 nibbles (one a byte, values 0..15) -> 4 bf16 of 2 x E2M1 (two words, value order)
__device__ __forceinline__ void nx_nib4_bf16(uint32_t x, uint32_t& p0, uint32_t& p1) {
    const uint32_t idx = x & 0x07070707u;
    const uint32_t hb = __builtin_amdgcn_perm(0x41414040u, 0x40403F00u, idx) | ((x & 0x08080808u) << 4);
    const uint32_t lb = __builtin_amdgcn_perm(0x4000C080u, 0x40008000u, idx);
    p0 = __builtin_amdgcn_perm(hb, lb, 0x05010400u);
    p1 = __builtin_amdgcn_perm(hb, lb, 0x07030602u);
}
template <bool H16>
__device__ __forceinline__ void nx_nib4_16(uint32_t x, uint32_t& p0, uint32_t& p1) {   // the same values as fp16: their lower byte is 0
    if constexpr (!H16) { nx_nib4_bf16(x, p0, p1); return; }
    const uint32_t hb = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, x & 0x07070707u) | ((x & 0x08080808u) << 4);
    p0 = __builtin_amdgcn_perm(hb, 0u, 0x05010400u);
    p1 = __builtin_amdgcn_perm(hb, 0u, 0x07030602u);
}
#if defined(NX_GFX12)
typedef _Float16 nx_h8 __attribute__((ext_vector_type(8)));
template <bool H16>
__device__ __forceinline__ nx_f8 nx_mm(nx_bf8 a, nx_bf8 b, nx_f8 c) {
    if constexpr (H16) return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(nx_h8, a), __builtin_bit_cast(nx_h8, b), c);
    else return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
#endif
// 4 nibbles (one a byte) -> 4 int8 of 2 x E2M1
__device__ __forceinline__ uint32_t nx_nib4_i8(uint32_t x) {
    const uint32_t idx = x & 0x07070707u;
    const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, idx);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, idx);
    const uint32_t m = ((x >> 3) & 0x01010101u) * 0xFFu;
    return (pos & ~m) | (neg & m);
}
// MODE 0 = WMMA, 1 = dp4a.  UP: A rows = x[ent_idx[e]] (K = n_in), out = inter[e] (bf16, ClampedReLU2); else A rows =
// inter[e] (K = n_ff), out = out[ent_idx[e]] (f32, unweighted).  MR = entries a pass (WMMA: 16 MF; dp4a: 8).
template <int MODE, bool UP, int NW, int MF, int GT, int NTN, int RC, bool H16>
__global__ void __launch_bounds__(NW * 32) nano_fast_kernel(const unsigned long long* __restrict__ grp_up,
                                                             const unsigned long long* __restrict__ grp_down, size_t down_off,
                                                             const int32_t* __restrict__ grp_start,
                                                             const int32_t* __restrict__ n_groups,
                                                             const int32_t* __restrict__ ent_idx,
                                                             const uint16_t* __restrict__ A, uint16_t* __restrict__ inter_out,
                                                             float* __restrict__ out, int K, int N, float clamp,
                                                             float inv_clamp) {
#if defined(NX_GFX12)
    constexpr int NT = NW * 32, NR = NW * 16 * NTN;
    constexpr int MR = MODE == 0 ? 16 * MF : 8;
    constexpr int WPT = (NR * 17 + NT - 1) / NT;         // 8-byte weight words a thread stages per slice
    constexpr int XPT = (MR * (kKs / 8) + NT - 1) / NT;  // 16-byte activation chunks a thread stages per slice
    static_assert(MODE == 0 || (MR * (kKs / 8)) % NT == 0, "dp4a staging: whole 4-thread blocks a pass");
    __shared__ __align__(16) uint8_t s_w[NR * kRowSlice + 16];
    // WMMA: bf16 rows [MR][kXs]; dp4a: hi plane [MR][kKs], lo plane [MR][kKs] (int8), scales [MR][8]
    constexpr int kXBytes = MODE == 0 ? MR * kXs * 2 : 2 * MR * kKs;
    __shared__ __align__(16) uint8_t s_x[kXBytes];
    __shared__ float s_xsc[MODE == 0 ? 1 : MR * (kKs / 32)];
    // WMMA up: the bf16 output tile [MR][NR + 8], written to inter as 16-byte rows
    constexpr int kOs = NR + 8;
    __shared__ __align__(16) uint16_t s_o[(MODE == 0 && UP) ? MR * kOs : 8];

    const int g = blockIdx.y;
    const int ng = *n_groups;
    if (g >= ng) return;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, n = lane & 15, h = lane >> 4;
    auto wptr = [&](int i) -> unsigned long long {
        if (UP) return grp_up[i];
        return grp_down ? grp_down[i] : grp_up[i] + down_off;
    };
    const unsigned long long wp = wptr(g);
    int last = g;
    if (GT > 1) {
        // the position of g in its run of groups with the same weights: a tile starts every GT groups of the run
        int p = 0;
        for (int base = 0;; base += 32) {
            const int i = g - 1 - base - lane;
            const bool same = i >= 0 && wptr(i) == wp;
            const unsigned long long ns = __ballot(!same);
            if (ns) { p = base + __ffsll((long long) ns) - 1; break; }
        }
        if (p % GT) return;   // the whole block: every warp computes the same p
        for (int j = 1; j < GT && g + j < ng && wptr(g + j) == wp; ++j) last = g + j;
    }
    const int e0 = grp_start[g], e1 = grp_start[last + 1];
    const nx_bytes wbase = (nx_bytes) wp;
    const size_t row_bytes = (size_t) (K >> 5) * 17;
    const bool al8 = (wp & 7ull) == 0;

    uint2 wreg[WPT];
    uint4 xreg[XPT];
    int xrow[XPT];   // the activation row of each staged chunk (-1: padding), set once a pass: no index load in the K loop
    auto load_slice = [&](int ks, int row0) {
#pragma unroll
        for (int u = 0; u < WPT; ++u) {
            const int i = threadIdx.x + u * NT;
            if (i < NR * 17) {
                const int r = i / 17, c = i - r * 17;
                const nx_bytes src = wbase + (size_t) (row0 + r) * row_bytes + (size_t) (ks >> 5) * 17 + c * 8;
                if (al8) {
                    const unsigned long long v = *(const STRATA_GLOBAL_MEM unsigned long long*) src;
                    wreg[u] = make_uint2((uint32_t) v, (uint32_t) (v >> 32));
                } else {
                    wreg[u].x = (uint32_t) src[0] | ((uint32_t) src[1] << 8) | ((uint32_t) src[2] << 16) | ((uint32_t) src[3] << 24);
                    wreg[u].y = (uint32_t) src[4] | ((uint32_t) src[5] << 8) | ((uint32_t) src[6] << 16) | ((uint32_t) src[7] << 24);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < XPT; ++u) {
            const int i = threadIdx.x + u * NT;
            const int c = i & 31;
            xreg[u] = make_uint4(0, 0, 0, 0);
            if (xrow[u] >= 0) xreg[u] = *reinterpret_cast<const uint4*>(A + (int64_t) xrow[u] * K + ks + c * 8);
        }
    };
    auto store_slice = [&]() {
#pragma unroll
        for (int u = 0; u < WPT; ++u) {
            const int i = threadIdx.x + u * NT;
            if (i < NR * 17) {
                const int r = i / 17, c = i - r * 17;
                *reinterpret_cast<uint2*>(s_w + r * kRowSlice + c * 8) = wreg[u];
            }
        }
#pragma unroll
        for (int u = 0; u < XPT; ++u) {
            const int i = threadIdx.x + u * NT;
            const int r = i >> 5, c = i & 31;
            if (MODE == 0) {
                if (r < MR) *reinterpret_cast<uint4*>(s_x + (r * kXs + c * 8) * 2) = xreg[u];
            } else {
                // 4 consecutive threads = one 32-value block
                const uint32_t uu[4] = {xreg[u].x, xreg[u].y, xreg[u].z, xreg[u].w};
                float f[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 p = nx_162(uu[j], H16);
                    f[2 * j] = p.x;
                    f[2 * j + 1] = p.y;
                }
                float mx = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(f[j]));
                mx = fmaxf(mx, lanes::lane_xor<1>(mx));
                mx = fmaxf(mx, lanes::lane_xor<2>(mx));
                const float inv = mx > 0.0f ? 32512.0f / mx : 0.0f;
                uint32_t hi[2] = {0, 0}, lo[2] = {0, 0};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int q = __float2int_rn(f[j] * inv);
                    q = max(-32512, min(32512, q));
                    const int qh = (q + 128) >> 8, ql = q - qh * 256;
                    hi[j >> 2] |= (uint32_t) (qh & 255) << (8 * (j & 3));
                    lo[j >> 2] |= (uint32_t) (ql & 255) << (8 * (j & 3));
                }
                *reinterpret_cast<uint2*>(s_x + r * kKs + c * 8) = make_uint2(hi[0], hi[1]);
                *reinterpret_cast<uint2*>(s_x + MR * kKs + r * kKs + c * 8) = make_uint2(lo[0], lo[1]);
                if ((c & 3) == 0) s_xsc[r * (kKs / 32) + (c >> 2)] = mx * (1.0f / 32512.0f);
            }
        }
    };

    for (int m0 = e0; m0 < e1; m0 += MR) {
        const int cnt = min(MR, e1 - m0);
        nx_f8 acc[MODE == 0 ? MF : 1][NTN];
        float dacc[MODE == 0 ? 1 : MR][NTN];
#pragma unroll
        for (int j = 0; j < NTN; ++j) {
#pragma unroll
            for (int f = 0; f < (MODE == 0 ? MF : 1); ++f)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[f][j][i] = 0.0f;
#pragma unroll
            for (int m = 0; m < (MODE == 0 ? 1 : MR); ++m) dacc[m][j] = 0.0f;
        }
#pragma unroll
        for (int u = 0; u < XPT; ++u) {
            const int r = (int) (threadIdx.x + u * NT) >> 5;
            xrow[u] = r < cnt ? (UP ? ent_idx[m0 + r] : m0 + r) : -1;
        }
        // RC row chunks of NR rows, K / kKs slices each, as one pipeline: the next step's slice is in flight during this one
        const int nks = K / kKs, n_steps = RC * nks;
        load_slice(0, blockIdx.x * RC * NR);
        for (int stp = 0; stp < n_steps; ++stp) {
            const int row0 = (blockIdx.x * RC + stp / nks) * NR;
            const bool chunk_end = (stp % nks) == nks - 1;
            lanes::lds_barrier();   // the previous slice (or pass) is read
            store_slice();
            lanes::lds_barrier();
            if (stp + 1 < n_steps) load_slice(((stp + 1) % nks) * kKs, (blockIdx.x * RC + (stp + 1) / nks) * NR);
#pragma unroll 2
            for (int kb = 0; kb < kKs / 32; ++kb) {
                nx_bf8 a0[MODE == 0 ? MF : 1], a1[MODE == 0 ? MF : 1];
                if (MODE == 0) {
#pragma unroll
                    for (int f = 0; f < (MODE == 0 ? MF : 1); ++f) {
                        if (f * 16 < cnt) {
                            const uint16_t* xr = reinterpret_cast<const uint16_t*>(s_x) + (f * 16 + n) * kXs + kb * 32 + 8 * h;
                            a0[f] = __builtin_bit_cast(nx_bf8, *reinterpret_cast<const uint4*>(xr));
                            a1[f] = __builtin_bit_cast(nx_bf8, *reinterpret_cast<const uint4*>(xr + 16));
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NTN; ++j) {
                    const int wrow = (w * NTN + j) * 16 + n;
                    const int boff = wrow * kRowSlice + kb * 17;
                    const float sc = 0.5f * nx_e8m0(s_w[boff]);
                    const int qo = boff + 1 + 8 * h;
                    const uint32_t* d = reinterpret_cast<const uint32_t*>(s_w + (qo & ~3));
                    const uint32_t d0 = d[0], d1 = d[1], d2 = d[2];
                    const uint32_t sh = (uint32_t) (qo & 3);
                    const uint32_t q0 = __builtin_amdgcn_alignbyte(d1, d0, sh), q1 = __builtin_amdgcn_alignbyte(d2, d1, sh);
                    if (MODE == 0) {
                        uint32_t b[8];
                        nx_nib4_16<H16>(q0 & 0x0F0F0F0Fu, b[0], b[1]);
                        nx_nib4_16<H16>(q1 & 0x0F0F0F0Fu, b[2], b[3]);
                        nx_nib4_16<H16>((q0 >> 4) & 0x0F0F0F0Fu, b[4], b[5]);
                        nx_nib4_16<H16>((q1 >> 4) & 0x0F0F0F0Fu, b[6], b[7]);
                        const nx_bf8 b0 = __builtin_bit_cast(nx_bf8, make_uint4(b[0], b[1], b[2], b[3]));
                        const nx_bf8 b1 = __builtin_bit_cast(nx_bf8, make_uint4(b[4], b[5], b[6], b[7]));
#pragma unroll
                        for (int f = 0; f < (MODE == 0 ? MF : 1); ++f) {
                            if (f * 16 < cnt) {
                                nx_f8 t = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                                t = nx_mm<H16>(a0[f], b0, t);
                                t = nx_mm<H16>(a1[f], b1, t);
#pragma unroll
                                for (int i = 0; i < 8; ++i) acc[f][j][i] = fmaf(t[i], sc, acc[f][j][i]);
                            }
                        }
                    } else {
                        const int wl0 = (int) nx_nib4_i8(q0 & 0x0F0F0F0Fu), wl1 = (int) nx_nib4_i8(q1 & 0x0F0F0F0Fu);
                        const int wh0 = (int) nx_nib4_i8((q0 >> 4) & 0x0F0F0F0Fu), wh1 = (int) nx_nib4_i8((q1 >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                        for (int m = 0; m < (MODE == 0 ? 1 : MR); ++m) {
                            if (m >= cnt) break;
                            const uint8_t* xh = s_x + m * kKs + kb * 32 + 8 * h;
                            const uint8_t* xl = xh + MR * kKs;
                            const uint2 ha = *reinterpret_cast<const uint2*>(xh), hb = *reinterpret_cast<const uint2*>(xh + 16);
                            const uint2 la = *reinterpret_cast<const uint2*>(xl), lb = *reinterpret_cast<const uint2*>(xl + 16);
                            int s = __builtin_amdgcn_sudot4(true, wl0, true, (int) ha.x, 0, false);
                            s = __builtin_amdgcn_sudot4(true, wl1, true, (int) ha.y, s, false);
                            s = __builtin_amdgcn_sudot4(true, wh0, true, (int) hb.x, s, false);
                            s = __builtin_amdgcn_sudot4(true, wh1, true, (int) hb.y, s, false);
                            int t = __builtin_amdgcn_sudot4(true, wl0, true, (int) la.x, 0, false);
                            t = __builtin_amdgcn_sudot4(true, wl1, true, (int) la.y, t, false);
                            t = __builtin_amdgcn_sudot4(true, wh0, true, (int) lb.x, t, false);
                            t = __builtin_amdgcn_sudot4(true, wh1, true, (int) lb.y, t, false);
                            dacc[m][j] = fmaf((float) (s * 256 + t), sc * s_xsc[m * (kKs / 32) + kb], dacc[m][j]);
                        }
                    }
                }
            }
            if (!chunk_end) continue;
            // epilogue of this row chunk
#pragma unroll
            for (int j = 0; j < NTN; ++j) {
                const int row = row0 + (w * NTN + j) * 16 + n;
                if (MODE == 0) {
#pragma unroll
                    for (int f = 0; f < (MODE == 0 ? MF : 1); ++f)
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int m = f * 16 + 8 * h + i;
                            if (UP) {
                                if (f * 16 < cnt)
                                    s_o[m * kOs + (w * NTN + j) * 16 + n] = nx_16(nx_clamped_relu2(acc[f][j][i], clamp, inv_clamp), H16);
                            } else if (m < cnt) {
                                out[(int64_t) ent_idx[m0 + m] * N + row] = acc[f][j][i];
                            }
                            acc[f][j][i] = 0.0f;
                        }
                } else {
#pragma unroll
                    for (int m = 0; m < (MODE == 0 ? 1 : MR); ++m) {
                        const float v = dacc[m][j] + lanes::lane_xor<16>(dacc[m][j]);
                        if (m < cnt && h == 0) {
                            if (UP) inter_out[(int64_t) (m0 + m) * N + row] = nx_16(nx_clamped_relu2(v, clamp, inv_clamp), H16);
                            else out[(int64_t) ent_idx[m0 + m] * N + row] = v;
                        }
                        dacc[m][j] = 0.0f;
                    }
                }
            }
            if (MODE == 0 && UP) {
                lanes::lds_barrier();
                for (int i = threadIdx.x; i < MR * (NR / 8); i += NT) {
                    const int r = i / (NR / 8), c = i - r * (NR / 8);
                    if (r < cnt)
                        *reinterpret_cast<uint4*>(inter_out + (int64_t) (m0 + r) * N + row0 + c * 8) =
                            *reinterpret_cast<const uint4*>(s_o + r * kOs + c * 8);
                }
            }
        }
    }
#endif
}
#endif  // __HIPCC__
__global__ void nano_combine_kernel(const float* __restrict__ parts, const float* __restrict__ weights,
                                    float* __restrict__ out, int k, int n_out) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_out) return;
    const float* p = parts + (int64_t) t * k * n_out + c;
    const float* w = weights + (int64_t) t * k;
    float s = 0.0f;
    for (int r = 0; r < k; ++r) {
#if defined(__HIPCC__)
        const float prod = p[(int64_t) r * n_out] * w[r];
#else
        const float prod = __fmul_rn(p[(int64_t) r * n_out], w[r]);
#endif
        s = s + prod;
    }
    out[(int64_t) t * n_out + c] = s;
}
bool fail(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return false;
    std::fprintf(stderr, "nano experts: %s: %s\n", what, cudaGetErrorString(e));
    return true;
}
template <bool H16>
void exact_launch(const unsigned long long* grp_up, const unsigned long long* grp_down, size_t down_off, const int32_t* grp_start,
                  const int32_t* n_groups, const int32_t* ent_tok, const int32_t* ent_dst, int64_t cap_groups, const uint16_t* x,
                  uint16_t* inter, float* out, int n_in, int n_ff, int n_out, float clamp, cudaStream_t s) {
    const dim3 g1((unsigned) ((n_ff + 15) / 16), (unsigned) cap_groups);
    nano_up_kernel<H16><<<g1, 128, 0, s>>>(grp_up, grp_start, n_groups, ent_tok, x, inter, n_in, n_ff, clamp, nx_inv_clamp(clamp));
    if (fail("up")) return;
    const dim3 g2((unsigned) ((n_out + 3) / 4), (unsigned) cap_groups);
    nano_down_kernel<H16><<<g2, 128, 0, s>>>(grp_up, grp_down, down_off, grp_start, n_groups, ent_dst, inter, out, n_ff, n_out);
    fail("down");
}
int g_debug_only = 0;
#if defined(NX_FAST_PATHS)
// up: NW warps x NTN tiles of 16 rows; down: NWD warps x NTND tiles
template <int MODE, int NW, int MF, int GT, int NTN, int NWD, int NTND, int RCU, bool H16>
void fast_launch_as(const unsigned long long* grp_up, const unsigned long long* grp_down, size_t down_off, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_tok, const int32_t* ent_dst, int64_t cap_groups, const uint16_t* x,
                 uint16_t* inter, float* out, int n_in, int n_ff, int n_out, float clamp, cudaStream_t s) {
    const dim3 gu((unsigned) (n_ff / (NW * 16 * NTN * RCU)), (unsigned) cap_groups), gd((unsigned) (n_out / (NWD * 16 * NTND)), (unsigned) cap_groups);
    if (g_debug_only != 2)
        nano_fast_kernel<MODE, true, NW, MF, GT, NTN, RCU, H16><<<gu, NW * 32, 0, s>>>(grp_up, grp_down, down_off, grp_start, n_groups, ent_tok, x,
                                                                           inter, out, n_in, n_ff, clamp, nx_inv_clamp(clamp));
    if (fail("fast up") || g_debug_only == 1) return;
    nano_fast_kernel<MODE, false, NWD, MF, GT, NTND, 1, H16><<<gd, NWD * 32, 0, s>>>(grp_up, grp_down, down_off, grp_start, n_groups, ent_dst, inter,
                                                                           inter, out, n_ff, n_out, clamp, nx_inv_clamp(clamp));
    fail("fast down");
}
template <int MODE, int NW, int MF, int GT, int NTN, int NWD, int NTND, int RCU, typename... A>
void fast_launch(A... a) {
    if (strata::nano::g_act_f16) fast_launch_as<MODE, NW, MF, GT, NTN, NWD, NTND, RCU, true>(a...);
    else fast_launch_as<MODE, NW, MF, GT, NTN, NWD, NTND, RCU, false>(a...);
}
#endif
int g_force_path = kNanoPathAuto;
int env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? std::atoi(v) : dflt;
}
#if defined(NX_FAST_PATHS)
bool device_is_gfx12() {
    static std::atomic<int> cache[64];   // 0 = not asked yet, 1 = gfx12, 2 = other (zero-initialized: no init race)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (dev < 0 || dev >= 64) return false;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t pr{};
        const hipError_t r = hipGetDeviceProperties(&pr, dev);
        if (r != hipSuccess) (void) hipGetLastError();   // only our own failure is cleared: a caller's pending error stays
        v = (r == hipSuccess && std::strncmp(pr.gcnArchName, "gfx120", 6) == 0) ? 1 : 2;
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}
#endif
void nano_experts_force_path(int path) { g_force_path = path; }
int nano_experts_path_for(int64_t cap_groups, int n_in, int n_ff, int n_out) {
#if defined(NX_FAST_PATHS)
    static const bool wmma_on = env_int("STRATA_NANO_WMMA_EXPERTS", 1) != 0;
    static const bool dp4a_on = env_int("STRATA_NANO_DP4A_EXPERTS", 0) != 0;
    static const int wmma_min = env_int("STRATA_NANO_WMMA_MIN_GROUPS", kNanoWmmaMinGroups);
    const bool shape_ok = n_in % kKs == 0 && n_ff % kKs == 0 && n_ff % 512 == 0 && n_out % 128 == 0;   // the launches' row tiling
    if (!shape_ok || !device_is_gfx12()) return kNanoPathScalar;
    if (g_force_path != kNanoPathAuto) return g_force_path >= kNanoPathScalar && g_force_path <= kNanoPathWmmaSmall ? g_force_path : kNanoPathScalar;
    if (wmma_on && cap_groups >= wmma_min) return kNanoPathWmma;
    if (dp4a_on) return kNanoPathDp4a;
    return kNanoPathScalar;
#else
    (void) cap_groups; (void) n_in; (void) n_ff; (void) n_out;
    return kNanoPathScalar;
#endif
}
void nano_mxfp4_grouped(const unsigned long long* grp_up, const unsigned long long* grp_down, size_t down_off,
                        const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const int32_t* ent_dst,
                        int64_t cap_groups, const uint16_t* x, uint16_t* inter, float* out, int n_in, int n_ff, int n_out,
                        float clamp, void* stream) {
    if (cap_groups <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
#if defined(NX_FAST_PATHS)
    switch (nano_experts_path_for(cap_groups, n_in, n_ff, n_out)) {
    case kNanoPathWmma:   // prompt: 128 rows a step (8 warps x 1 tile), up 4 row chunks a block, tiles of <= 32 entries (4 merged groups)
        fast_launch<0, 8, 2, 4, 1, 8, 1, 4>(grp_up, grp_down, down_off, grp_start, n_groups, ent_tok, ent_dst, cap_groups, x, inter, out, n_in,
                                         n_ff, n_out, clamp, s);
        return;
    case kNanoPathWmmaSmall:   // decode: one group a tile (16 entries a pass), up 64 rows / down 32 rows a block
        fast_launch<0, 4, 1, 1, 1, 2, 1, 1>(grp_up, grp_down, down_off, grp_start, n_groups, ent_tok, ent_dst, cap_groups, x, inter, out, n_in,
                                         n_ff, n_out, clamp, s);
        return;
    case kNanoPathDp4a:
        fast_launch<1, 4, 1, 1, 1, 2, 1, 1>(grp_up, grp_down, down_off, grp_start, n_groups, ent_tok, ent_dst, cap_groups, x, inter, out, n_in,
                                         n_ff, n_out, clamp, s);
        return;
    default: break;
    }
#endif
    if (strata::nano::g_act_f16) exact_launch<true>(grp_up, grp_down, down_off, grp_start, n_groups, ent_tok, ent_dst, cap_groups, x, inter, out, n_in, n_ff, n_out, clamp, s);
    else exact_launch<false>(grp_up, grp_down, down_off, grp_start, n_groups, ent_tok, ent_dst, cap_groups, x, inter, out, n_in, n_ff, n_out, clamp, s);
}
void nano_expert_combine(const float* parts, const float* weights, float* out, int T, int k, int n_out, void* stream) {
    if (T <= 0) return;
    nano_combine_kernel<<<dim3((unsigned) ((n_out + 255) / 256), (unsigned) T), 256, 0, (cudaStream_t) stream>>>(
        parts, weights, out, k, n_out);
    fail("combine");
}
}  // namespace nx
}  // namespace nano_step3b_before
