// tests/nano/nano_deckern_before.cu - kernels of a decode window, a commit and a draft as they were before nano_joined.cu, nano_planes.cu,
// nano_kernels.cu and kv_stream.cu gave them the live sizes as constants, two channels a thread and shared exchanges: word for word (but
// for the unused Q8_0 output of nc_rmsnorm_f32_to_bf16), the entry points with their own signatures.  Compared by nano_deckern_parity.cu.
#include "nano_kernels.cuh"
#include "nano_joined.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "../../src/kernels/cuda/lane_ops.cuh"

#include <float.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#pragma clang fp contract(fast) reciprocal(on)

namespace nano_deckern_before {
using namespace strata::nano;
using namespace strata::nano::nk;
namespace lanes = strata::kernels::lanes;

// ---- nano_planes.hpp
/// The activations of the drafter's head: blocks of 32 as scale * int8.
struct PlanesAct { int8_t q[3072]; float s[96]; };
/// One block, v: this lane's value (a warp a block)
__device__ __forceinline__ void planes_act_block(float v, int blk, int lane, PlanesAct& out) {
    float mx = fabsf(v), bad = v * 0.0f;        // (a NaN or an infinity makes the scale, and so every logit, a NaN)
    for (int o = 16; o > 0; o >>= 1) { const float y = __shfl_xor_sync(0xFFFFFFFFu, mx, o); mx = y > mx ? y : mx; bad += __shfl_xor_sync(0xFFFFFFFFu, bad, o); }
    const float s = mx * (1.0f / 127.0f), q = mx > 0.0f ? rintf(fminf(fmaxf(v / s, -127.0f), 127.0f)) : 0.0f;
    out.q[blk * 32 + lane] = (int8_t) (int) q;
    if (lane == 0) out.s[blk] = s + bad;
}

namespace {
// ---- nano_joined.cu
void jn_check(const char* what) {
    const cudaError_t e = cudaPeekAtLastError();
    if (e != cudaSuccess && e != cudaErrorNotReady) { std::fprintf(stderr, "[nano] FATAL: %s: %s\n", what, cudaGetErrorString(e)); std::abort(); }
}

// ---- the 16-bit rows (nano_kernels.cu nano_ld16 / nano_st16)
__device__ __forceinline__ float jn_ld(uint32_t bits16, bool f16) {
    if (!f16) return __uint_as_float(bits16 << 16);
    const uint16_t r = (uint16_t) bits16;
    __half h;
    __builtin_memcpy(&h, &r, 2);
    return __half2float(h);
}
__device__ __forceinline__ uint16_t jn_st(float x, bool f16) {
    if (f16) {   // the largest finite value instead of an infinity, a NaN stays one
        const __half h = __float2half(x > 65504.0f ? 65504.0f : x < -65504.0f ? -65504.0f : x);
        uint16_t r;
        __builtin_memcpy(&r, &h, 2);
        return r;
    }
    const uint32_t i = __float_as_uint(x);
    return ((i & 0x7FFFFFFFu) > 0x7F800000u) ? (uint16_t) ((i >> 16) | 64u) : (uint16_t) ((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
}
__device__ __forceinline__ float2 jn_ld2(uint32_t pair, bool f16) { return make_float2(jn_ld(pair & 0xFFFFu, f16), jn_ld(pair >> 16, f16)); }
__device__ __forceinline__ uint32_t jn_st2(float a, float b, bool f16) { return (uint32_t) jn_st(a, f16) | ((uint32_t) jn_st(b, f16) << 16); }

// ---- the streams: k_wide_write_v4, then k_wide_read2_rmsnorm_v4 (`mid`: bit 0 the mix stays F32, bit 1 fp16 rows out)
__device__ __forceinline__ float jn_round(unsigned mid, float x) { return (mid & 1u) ? x : jn_ld(jn_st(x, false), false); }
__device__ __forceinline__ float4 jn_update4(const void* u, int64_t i, bool u32) {
    if (u32) return static_cast<const float4*>(u)[i];
    const uint2 x = static_cast<const uint2*>(u)[i];
    const float2 a = jn_ld2(x.x, false), b = jn_ld2(x.y, false);
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 jn_update(const void* u, const void* extra, int64_t i, bool u32) {   // u + extra (null: u alone)
    float4 v = jn_update4(u, i, u32);
    if (extra != nullptr) {
        const float4 e = jn_update4(extra, i, u32);
        v.x += e.x; v.y += e.y; v.z += e.z; v.w += e.w;
    }
    return v;
}
__device__ __forceinline__ float4 jn_write(float4 s, float rf, float wf, float4 v) {   // a stream's new value
    s.x = fmaf(s.x, rf, wf * v.x);
    s.y = fmaf(s.y, rf, wf * v.y);
    s.z = fmaf(s.z, rf, wf * v.z);
    s.w = fmaf(s.w, rf, wf * v.w);
    return s;
}
__device__ __forceinline__ float4 jn_mix(float4 a, float4 b, float4 c, const float (&f)[3], float& sumsq, unsigned mid) {
    float4 m;
    m.x = jn_round(mid, fmaf(a.x, f[0], fmaf(b.x, f[1], c.x * f[2])));
    m.y = jn_round(mid, fmaf(a.y, f[0], fmaf(b.y, f[1], c.y * f[2])));
    m.z = jn_round(mid, fmaf(a.z, f[0], fmaf(b.z, f[1], c.z * f[2])));
    m.w = jn_round(mid, fmaf(a.w, f[0], fmaf(b.w, f[1], c.w * f[2])));
    sumsq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq))));
    return m;
}
__device__ __forceinline__ uint2 jn_scale(float4 m, float inv, uint2 w, unsigned mid) {
    const float2 a = jn_ld2(w.x, false), b = jn_ld2(w.y, false);
    return make_uint2(jn_st2(m.x * inv * a.x, m.y * inv * a.y, (mid & 2u) != 0), jn_st2(m.z * inv * b.x, m.w * inv * b.y, (mid & 2u) != 0));
}

// four values of a mapped row another card or the host writes again for every window: uncached, and no load waits for the one before
__device__ __forceinline__ float4 jn_ld_mapped(const float4* p) {
#if STRATA_LANE_OPS_AMD && defined(__HIP_DEVICE_COMPILE__)
    const STRATA_GLOBAL_MEM uint64_t* q = lanes::global_mem(reinterpret_cast<const uint64_t*>(p));
    const uint64_t v[2] = {__scoped_atomic_load_n(q, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM), __scoped_atomic_load_n(q + 1, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM)};
    float4 r;
    __builtin_memcpy(&r, v, 16);
    return r;
#else
    const volatile float4& v = *reinterpret_cast<const volatile float4*>(p);
    return make_float4(v.x, v.y, v.z, v.w);
#endif
}

// HAND: no write; the streams come from the mapped rows `u` and are stored as they are
template <bool HAND>
__global__ void __launch_bounds__(256) k_nano_wide_write_read2(float* __restrict__ streams, const void* __restrict__ u, const void* __restrict__ extra,
    bool u32, const float* __restrict__ write, const float* __restrict__ mix, const float* __restrict__ read_a, const uint2* __restrict__ norm_a,
    uint2* __restrict__ out_a, const float* __restrict__ read_b, const uint2* __restrict__ norm_b, uint2* __restrict__ out_b, int H, float eps, unsigned mid) {
    const int t = blockIdx.x, tid = threadIdx.x, H4 = H >> 2;
    __shared__ float s_warp[2][9];
    float wf[3], rf[3], fa[3], fb[3];
#pragma unroll
    for (int r = 0; r < 3; ++r) { if constexpr (!HAND) { wf[r] = write[r]; rf[r] = mix[r]; } fa[r] = read_a[r]; fb[r] = read_b[r]; }
    uint2 wa[6], wb[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int i = tid + k * 256;
        wa[k] = (i < H4) ? norm_a[i] : make_uint2(0u, 0u);
        wb[k] = (i < H4) ? norm_b[i] : make_uint2(0u, 0u);
    }
    float4* st = reinterpret_cast<float4*>(streams + (int64_t) t * 3 * H);
    float4 xa[6], xb[6];
    float4 in[HAND ? 6 : 1][3];
    if constexpr (HAND) {   // every load under way before the first is used
        const float4* row = static_cast<const float4*>(u) + (int64_t) t * 3 * H4;
#pragma unroll
        for (int k = 0; k < 6; ++k) if (tid + k * 256 < H4) {
#pragma unroll
            for (int r = 0; r < 3; ++r) in[k][r] = jn_ld_mapped(row + (int64_t) r * H4 + tid + k * 256);
        }
    }
    float sum[2] = {0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int i = tid + k * 256;
        if (i < H4) {
            float4 s[3];
            if constexpr (HAND) {
#pragma unroll
                for (int r = 0; r < 3; ++r) st[(int64_t) r * H4 + i] = s[r] = in[k][r];
            } else {
                const float4 v = jn_update(u, extra, (int64_t) t * H4 + i, u32);
#pragma unroll
                for (int r = 0; r < 3; ++r) s[r] = st[(int64_t) r * H4 + i];
#pragma unroll
                for (int r = 0; r < 3; ++r) st[(int64_t) r * H4 + i] = s[r] = jn_write(s[r], rf[r], wf[r], v);   // stored, and read on as stored
            }
            xa[k] = jn_mix(s[0], s[1], s[2], fa, sum[0], mid);
            xb[k] = jn_mix(s[0], s[1], s[2], fb, sum[1], mid);
        }
    }
    const int lane = tid & 31, wid = tid >> 5;
    const float part = lanes::tsum<2>(sum, lane);
    if ((lane & 15) == 0) s_warp[lane >> 4][wid] = part;
    lanes::lds_barrier();
    if (wid == 0) {
#pragma clang fp reciprocal(off)   // two quotients by the same H: each a full division, not a product with 1 / H
        float v[2] = {(tid < 8) ? s_warp[0][tid] : 0.0f, (tid < 8) ? s_warp[1][tid] : 0.0f};
        const float total = lanes::tsum<2>(v, lane);
        if ((lane & 15) == 0) s_warp[lane >> 4][8] = rsqrtf(total / (float) H + eps);
    }
    lanes::lds_barrier();
    const float ia = s_warp[0][8], ib = s_warp[1][8];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int i = tid + k * 256;
        if (i < H4) {
            out_a[(int64_t) t * H4 + i] = jn_scale(xa[k], ia, wa[k], mid);
            out_b[(int64_t) t * H4 + i] = jn_scale(xb[k], ib, wb[k], mid);
        }
    }
}

// ---- the GDP convolution (k_gdp_conv1d_silu_qkv) with k_gdp_replay_pack / k_gdp_replay_unpack.  A replay row: q | k | v as the
// convolution's inputs (16 bits each), then decay | beta as F32.  A thread takes one channel or one gate through all rows.
__device__ __forceinline__ float jn_silu(float x) { return x / (1.0f + expf(-x)); }

struct JnConv {
    NanoConvPart p[3];
    uint8_t* replay;   // row 0 of this call
    size_t row_bytes;
    void *decay, *beta;
    int dd, db, T;
    bool gates32, h16;
};
template <bool COMMIT>
__global__ void __launch_bounds__(256) k_nano_gdp_conv_replay(const JnConv a) {
    const int g = blockIdx.x * 256 + threadIdx.x, dc = a.p[0].d + a.p[1].d + a.p[2].d;
    if (g >= dc) {
        int c = g - dc;
        if (c >= a.dd + a.db) return;
        float* gate = reinterpret_cast<float*>(a.replay + (size_t) dc * 2) + c;
        void* q = a.decay;
        int n = a.dd;
        if (c >= a.dd) { c -= a.dd; q = a.beta; n = a.db; }
        for (int t = 0; t < a.T; ++t) {
            float* rg = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(gate) + (size_t) t * a.row_bytes);
            const int64_t i = (int64_t) t * n + c;
            if (COMMIT) {
                if (a.gates32) static_cast<float*>(q)[i] = *rg;
                else static_cast<uint16_t*>(q)[i] = jn_st(*rg, false);
            } else *rg = a.gates32 ? static_cast<const float*>(q)[i] : jn_ld(static_cast<const uint16_t*>(q)[i], false);
        }
        return;
    }
    const int part = g < a.p[0].d ? 0 : g < a.p[0].d + a.p[1].d ? 1 : 2;
    const NanoConvPart p = a.p[part];
    const int c = part == 0 ? g : part == 1 ? g - a.p[0].d : g - a.p[0].d - a.p[1].d;
    uint16_t* raw = reinterpret_cast<uint16_t*>(a.replay) + g;
    const int64_t raw_step = (int64_t) (a.row_bytes / 2);
    const uint16_t* in = COMMIT ? raw : p.in + c;
    const int64_t step = COMMIT ? raw_step : p.d;
    float w[4], s[3];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = jn_ld(p.w[(int64_t) c * 4 + i], false);
#pragma unroll
    for (int i = 0; i < 3; ++i) s[i] = jn_ld(p.state[(int64_t) c * 3 + i], a.h16);
    for (int t = 0; t < a.T; t += 8) {
        uint16_t xb[8];   // the rows requested together
#pragma unroll
        for (int i = 0; i < 8; ++i) if (t + i < a.T) xb[i] = in[(int64_t) (t + i) * step];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (t + i < a.T) {
                if (!COMMIT) raw[(int64_t) (t + i) * raw_step] = xb[i];
                const float x = jn_ld(xb[i], a.h16);
                if (!COMMIT || part != 0) {   // a commit's filtered q has no reader
                    const float y = fmaf(s[0], w[0], fmaf(s[1], w[1], fmaf(s[2], w[2], x * w[3])));
                    p.out[(int64_t) (t + i) * p.d + c] = jn_st(jn_silu(y), a.h16);
                }
                s[0] = s[1]; s[1] = s[2]; s[2] = x;
            }
        }
    }
    if (COMMIT) {
#pragma unroll
        for (int i = 0; i < 3; ++i) p.state[(int64_t) c * 3 + i] = jn_st(s[i], a.h16);
    }
}
template <bool COMMIT>
void jn_conv(const NanoConvPart (&p)[3], void* decay, void* beta, int dd, int db, bool gates32, void* replay, int row0, size_t row_bytes, int T, void* stream) {
    if (T < 1) return;
    JnConv a{{p[0], p[1], p[2]}, static_cast<uint8_t*>(replay) + (size_t) row0 * row_bytes, row_bytes, decay, beta, dd, db, T, gates32, nano_act_f16()};
    k_nano_gdp_conv_replay<COMMIT><<<(unsigned) ((p[0].d + p[1].d + p[2].d + dd + db + 255) / 256), 256, 0, (cudaStream_t) stream>>>(a);
    jn_check(COMMIT ? "nano_gdp_conv_unpack" : "nano_gdp_conv_pack");
}

// ---- a Q8_0 row: scale * value has at most 19 bits, so F32 holds it.  The row comes in once, 16 bytes a thread, uncached (the host
// writes a mapped row again for every window), and goes through local memory: a block's 34 bytes lie across those 16.
constexpr int kQ8Fetch = 255;                         // a row's 16-byte pieces at most: thread 255 fetches none
__device__ __forceinline__ void jn_q8_fetch(const uint8_t* row, int pieces, uint16_t* raw) {
    const int tid = threadIdx.x;
    if (tid < pieces) {
#if STRATA_LANE_OPS_AMD
        typedef uint32_t Piece __attribute__((ext_vector_type(4)));
        const Piece v = lanes::global_mem(reinterpret_cast<const volatile Piece*>(row))[tid];
#else
        const volatile uint4& p = reinterpret_cast<const volatile uint4*>(row)[tid];
        const uint4 v = make_uint4(p.x, p.y, p.z, p.w);
#endif
        __builtin_memcpy(raw + 8 * tid, &v, 16);
    }
    lanes::lds_barrier();
}
__device__ __forceinline__ float jn_q8_scale(const uint16_t* raw, int block) {
    float d = jn_ld(raw[17 * block], true);
#if STRATA_LANE_OPS_AMD && defined(__HIP_DEVICE_COMPILE__)
    __asm__("" : "+v"(d));   // the scale as its own conversion: v_fma_mix, which the product may become, takes an fp16 denormal as 0
#endif
    return d;
}
__device__ __forceinline__ float2 jn_q8_two(uint16_t q, float d) { return make_float2((float) (int8_t) (q & 0xFFu) * d, (float) (int8_t) (q >> 8) * d); }

// ---- k_rmsnorm_tmpl<bf16>, a row a block, its values read once; H at most 256 * kNormK
constexpr int kNormK = 12;
__device__ __forceinline__ float jn_inv_rms(float sumsq, int H, float eps) {   // 1 / rms of the row, sumsq: this thread's squares
    __shared__ float s_warp[9];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    sumsq = lanes::lane_sum(sumsq);
    if (lane == 0) s_warp[wid] = sumsq;
    lanes::lds_barrier();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = lanes::lane_sum(tot);
    if (tid == 0) s_warp[8] = rsqrtf(tot / (float) H + eps);
    lanes::lds_barrier();
    return s_warp[8];
}
__device__ __forceinline__ void jn_row16(const uint16_t* row, int H, uint16_t (&raw)[kNormK]) {
#pragma unroll
    for (int k = 0; k < kNormK; ++k) if (threadIdx.x + k * 256 < H) raw[k] = row[threadIdx.x + k * 256];
}
__device__ __forceinline__ void jn_row(const uint16_t* row, int H, bool h16, float (&x)[kNormK]) {   // x: this thread's values of the row
    uint16_t raw[kNormK];
    jn_row16(row, H, raw);
#pragma unroll
    for (int k = 0; k < kNormK; ++k) if (threadIdx.x + k * 256 < H) x[k] = jn_ld(raw[k], h16);
}
__device__ __forceinline__ float jn_rms(const float (&x)[kNormK], int H, float eps) {   // the row's 1 / rms
    float sumsq = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormK; ++k) if (threadIdx.x + k * 256 < H) sumsq = fmaf(x[k], x[k], sumsq);
    return jn_inv_rms(sumsq, H, eps);
}
__device__ __forceinline__ float jn_rms_row(const uint16_t* row, int H, float eps, bool h16, float (&x)[kNormK]) {
    jn_row(row, H, h16, x);
    return jn_rms(x, H, eps);
}
__device__ __forceinline__ void jn_norm_store(const float (&x)[kNormK], float inv, const uint16_t* w, uint16_t* out, int H, bool h16) {
#pragma unroll
    for (int k = 0; k < kNormK; ++k) {
        const int h = threadIdx.x + k * 256;
        if (h < H) out[h] = jn_st(x[k] * inv * jn_ld(w[h], false), h16);
    }
}
// grid (2, T): block (i, t) row t of a or b
__global__ void __launch_bounds__(256) k_nano_rmsnorm_concat(const uint16_t* __restrict__ a, const uint16_t* __restrict__ wa, const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ wb, uint16_t* __restrict__ out, int H, float eps, bool h16) {
    const int64_t t = blockIdx.y;
    const bool second = blockIdx.x != 0;
    float x[kNormK];
    const float inv = jn_rms_row((second ? b : a) + t * H, H, eps, h16, x);
    jn_norm_store(x, inv, second ? wb : wa, out + (2 * t + (second ? 1 : 0)) * H, H, h16);
}
// the same with a = the tokens' Q8_0 rows; a token below 0: row t of `a`
__global__ void __launch_bounds__(256) k_nano_token_concat(const uint8_t* __restrict__ table, const int32_t* __restrict__ tokens, const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ wa, const uint16_t* __restrict__ b, const uint16_t* __restrict__ wb, uint16_t* __restrict__ out, int H, float eps, bool h16) {
    const int64_t t = blockIdx.y;
    const bool second = blockIdx.x != 0;
    const int id = second ? -1 : tokens[t], row_bytes = H / 32 * 34;
    alignas(16) __shared__ uint16_t raw[8 * kQ8Fetch];
    float x[kNormK];
    if (id >= 0) {
        jn_q8_fetch(table + (size_t) id * row_bytes, row_bytes / 16, raw);
#pragma unroll
        for (int k = 0; k < kNormK; ++k) {
            const int h = threadIdx.x + k * 256;
            if (h < H) {
                const float2 v = jn_q8_two(raw[17 * (h >> 5) + 1 + ((h & 31) >> 1)], jn_q8_scale(raw, h >> 5));
                x[k] = (h & 1) ? v.y : v.x;
            }
        }
    } else jn_row((second ? b : a) + t * H, H, h16, x);
    const float inv = jn_rms(x, H, eps);
    jn_norm_store(x, inv, second ? wb : wa, out + (2 * t + (second ? 1 : 0)) * H, H, h16);
}
__global__ void __launch_bounds__(256) k_nano_rmsnorm_two(const uint16_t* __restrict__ in, const uint16_t* __restrict__ wa, uint16_t* __restrict__ out_a,
    const uint16_t* __restrict__ wb, uint16_t* __restrict__ out_b, int H, float eps, bool h16) {
    const int64_t t = blockIdx.x;
    float x[kNormK];
    const float inv = jn_rms_row(in + t * H, H, eps, h16, x);
    jn_norm_store(x, inv, wa, out_a + t * H, H, h16);
    jn_norm_store(x, inv, wb, out_b + t * H, H, h16);
}
__global__ void __launch_bounds__(256) k_nano_rmsnorm_row(const uint16_t* __restrict__ in, const int32_t* __restrict__ row, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, int H, float eps, bool h16) {
    float x[kNormK];
    const float inv = jn_rms_row(in + (int64_t) *row * H, H, eps, h16, x);
    jn_norm_store(x, inv, w, out, H, h16);
}
// The drafter's residual (nc_add_bf16, k_rmsnorm_tmpl): a sum is rounded to 16 bits before the next step reads it, as if it had been stored.
__device__ __forceinline__ float jn_ld_own(uint16_t bits16, bool h16) {
    float x = jn_ld(bits16, h16);
#if STRATA_LANE_OPS_AMD && defined(__HIP_DEVICE_COMPILE__)
    __asm__("" : "+v"(x));   // a conversion of its own: v_fma_mix, which a sum may become, takes an fp16 denormal as 0
#endif
    return x;
}
__device__ __forceinline__ uint16_t jn_add16(uint16_t a, uint16_t b, bool h16) { return jn_st(jn_ld_own(a, h16) + jn_ld_own(b, h16), h16); }
template <bool H16>
__global__ void __launch_bounds__(256) k_nano_add_rmsnorm(uint16_t* __restrict__ x, const uint16_t* __restrict__ y, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, int H, float eps) {
    const int64_t at = (int64_t) blockIdx.x * H;
    uint16_t a[kNormK], b[kNormK];
    jn_row16(x + at, H, a);
    jn_row16(y + at, H, b);
    float v[kNormK], sumsq = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormK; ++k) {
        const int h = threadIdx.x + k * 256;
        if (h < H) { const uint16_t s = jn_add16(a[k], b[k], H16); x[at + h] = s; v[k] = jn_ld_own(s, H16); sumsq = fmaf(v[k], v[k], sumsq); }
    }
    jn_norm_store(v, jn_inv_rms(sumsq, H, eps), w, out + at, H, H16);
}
template <bool H16, bool ACT>
__global__ void __launch_bounds__(256) k_nano_add2_rmsnorm(const uint16_t* __restrict__ x, const uint16_t* __restrict__ y, const uint16_t* __restrict__ z,
    const int32_t* __restrict__ row, const uint16_t* __restrict__ w, uint16_t* __restrict__ out, int H, float eps, PlanesAct* __restrict__ act) {
    const int64_t at = (int64_t) (row != nullptr ? *row : (int) blockIdx.x) * H;
    uint16_t a[kNormK], b[kNormK], c[kNormK];
    jn_row16(x + at, H, a);
    jn_row16(y + at, H, b);
    jn_row16(z + at, H, c);
    float v[kNormK], sumsq = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormK; ++k)
        if (threadIdx.x + k * 256 < H) { v[k] = jn_ld_own(jn_add16(a[k], jn_add16(b[k], c[k], H16), H16), H16); sumsq = fmaf(v[k], v[k], sumsq); }
    uint16_t* o = out + (int64_t) blockIdx.x * H;
    jn_norm_store(v, jn_inv_rms(sumsq, H, eps), w, o, H, H16);
    if constexpr (ACT) {   // a warp a block of 32, from the values as stored
#pragma unroll
        for (int k = 0; k < kNormK; ++k) planes_act_block(jn_ld_own(o[threadIdx.x + k * 256], H16), (int) (threadIdx.x >> 5) + k * 8, threadIdx.x & 31, *act);
    }
}
void jn_norm_shape(int H) {
    if (H < 1 || H > 256 * kNormK) { std::fprintf(stderr, "[nano] FATAL: a joined norm of %d values\n", H); std::abort(); }
}

void jn_q8_shape(const char* what, const void* rows, int H) {
    if (H < 256 || H % 256 != 0 || H / 32 * 34 > 16 * kQ8Fetch || (reinterpret_cast<uintptr_t>(rows) & 15u) != 0) {
        std::fprintf(stderr, "[nano] FATAL: %s: Q8_0 rows of %d at %p\n", what, H, rows);
        std::abort();
    }
}

// block r: row r of h, two values a word; `expo`: the exponent bits of both
__global__ void __launch_bounds__(256) k_nano_finite_rows16(const uint32_t* __restrict__ h, int words, uint32_t expo, uint32_t* flags) {
    constexpr int F = strata::kernels::kNonfiniteBlocks;
    const int tid = (int) threadIdx.x;
    __shared__ uint32_t s_bad;
    if (tid == 0) s_bad = 0u;
    __syncthreads();
    const uint32_t* r = h + (size_t) blockIdx.x * words;
    bool bad = false;
    for (int i = tid; i < words; i += 256) {
        const uint32_t e = r[i] & expo;
        bad = bad || (e & 0xffffu) == (expo & 0xffffu) || (e >> 16) == (expo >> 16);
    }
    if (bad) atomicOr(&s_bad, 1u);
    __syncthreads();
    if (tid < F) *(volatile uint32_t*) (flags + (size_t) blockIdx.x * F + tid) = tid == 0 ? s_bad : 0u;
    __threadfence_system();
}

// ---- nano_planes.cu
constexpr int kBlkA = 16, kBlkD = 2;   // bytes a block: a row of the first part is A, D; of the second L
constexpr int kMaxT = 8;                     // activation rows a launch

__device__ __forceinline__ float px_half(uint32_t bits16) {
    const uint16_t r = (uint16_t) bits16;
    half h;
    __builtin_memcpy(&h, &r, 2);
    return __half2float(h);
}
template <bool H16>
__device__ __forceinline__ float px_act(uint32_t bits16) { return H16 ? px_half(bits16) : __uint_as_float(bits16 << 16); }
__device__ __forceinline__ float px_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

// Word w (four values) of a block as the four int8 the Q8_0 block had
__device__ __forceinline__ uint32_t px_word(const uint8_t* row, const uint8_t* low, int blk, int w) {
    const uint32_t a = reinterpret_cast<const uint32_t*>(row + blk * kBlkA)[w >> 1];
    const uint32_t l = reinterpret_cast<const uint32_t*>(low + blk * kBlkA)[w >> 1];
    const int s = 4 * (w & 1);
    return ((a >> s) & 0x0F0F0F0Fu) << 4 | ((l >> s) & 0x0F0F0F0Fu);
}

// M activation rows times ROWS weight rows on NW warps, nano_q8x.cu's k_nano_q8x step for step (lanes, bundles, sums): the same bits.
// part: the block's shared memory.
template <int M, int ROWS, int NW, int U, bool H16>
__device__ __forceinline__ void px_rows(const uint8_t* const (&wr)[ROWS], const uint8_t* const (&wl)[ROWS], const uint16_t* __restrict__ A, int K, float (*part)[M][ROWS]) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int bundles = K >> 7, nblk = K >> 5;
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
                    d[u][r] = reinterpret_cast<const half*>(wr[r] + nblk * kBlkA)[blk];
                    q[u][r] = px_word(wr[r], wl[r], blk, word);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u * NW < bundles) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const int v = (int) q[u][r];
                    const float q0 = (float) ((v << 24) >> 24), q1 = (float) ((v << 16) >> 24), q2 = (float) ((v << 8) >> 24), q3 = (float) (v >> 24);
                    const float df = __half2float(d[u][r]);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        float t = q0 * px_act<H16>(x[u][m].x & 0xFFFFu);
                        t = fmaf(q1, px_act<H16>(x[u][m].x >> 16), t);
                        t = fmaf(q2, px_act<H16>(x[u][m].y & 0xFFFFu), t);
                        t = fmaf(q3, px_act<H16>(x[u][m].y >> 16), t);
                        acc[m][r] = fmaf(df, t, acc[m][r]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float s = px_warp_sum(acc[m][r]);
            if (lane == 0) part[w][m][r] = s;
        }
}

__device__ __forceinline__ int px_dot4(uint32_t a, uint32_t b, int c) {   // four int8 pairs
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    for (int j = 0; j < 4; ++j) c += (int) (int8_t) (a >> (8 * j)) * (int) (int8_t) (b >> (8 * j));
    return c;
#endif
}

// the activations of the drafter's head
template <bool H16>
__global__ void __launch_bounds__(128) k_px_act(const uint16_t* __restrict__ A, int K, PlanesAct* __restrict__ out) {
    const int t = blockIdx.x, lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int blk = wid; blk < K / 32; blk += 4) planes_act_block(px_act<H16>(A[(size_t) t * K + blk * 32 + lane]), blk, lane, out[t]);
}

// M activation rows times the ROWS weight rows at p (A + D) in int8, on NW warps.  A lane takes 16 values of a block, two words of A.
// part: the block's shared memory.  Every head from the upper half goes through here: the same bits for a row wherever it stands.
template <int M, int ROWS, int NW, int U>
__device__ __forceinline__ void px_upper_rows(const uint8_t* const (&p)[ROWS], const PlanesAct* __restrict__ act, int K, float (*part)[M][ROWS]) {
    const int nblk = K >> 5, units = K >> 4;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    float acc[M][ROWS] = {};
    for (int g = threadIdx.x; g < units; g += NW * 32 * U) {
        uint4 x[U][M];
        float s[U][M];
        uint2 a[U][ROWS];
        half d[U][ROWS];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = g + u * NW * 32, blk = i >> 1;
            if (i < units) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    x[u][m] = *reinterpret_cast<const uint4*>(act[m].q + i * 16);
                    s[u][m] = act[m].s[blk];
                }
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    a[u][r] = *reinterpret_cast<const uint2*>(p[r] + i * 8);
                    d[u][r] = reinterpret_cast<const half*>(p[r] + nblk * kBlkA)[blk];
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (g + u * NW * 32 < units) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const uint32_t q0 = (a[u][r].x << 4 & 0xF0F0F0F0u) | 0x08080808u, q1 = (a[u][r].x & 0xF0F0F0F0u) | 0x08080808u;
                    const uint32_t q2 = (a[u][r].y << 4 & 0xF0F0F0F0u) | 0x08080808u, q3 = (a[u][r].y & 0xF0F0F0F0u) | 0x08080808u;
                    const float df = __half2float(d[u][r]);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const int t = px_dot4(q3, x[u][m].w, px_dot4(q2, x[u][m].z, px_dot4(q1, x[u][m].y, px_dot4(q0, x[u][m].x, 0))));
                        acc[m][r] = fmaf(df * s[u][m], (float) t, acc[m][r]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float v = px_warp_sum(acc[m][r]);
            if (lane == 0) part[wid][m][r] = v;
        }
}
// the launch's shape: rows, warps and blocks of weights read ahead a block
constexpr int kUpRows = 2, kUpWarps = 2, kUpAhead = 3;

// all N rows
template <int M, int ROWS, int NW, int U>
__global__ void __launch_bounds__(NW * 32) k_px_upper(const uint8_t* __restrict__ W, const PlanesAct* __restrict__ act, float* __restrict__ out, int K, int N) {
    static_assert(M * ROWS <= NW * 32);   // a thread writes one result
    __shared__ float part[NW][M][ROWS];
    const int row0 = (int) blockIdx.x * ROWS;
    const size_t row_bytes = (size_t) (K >> 5) * (kBlkA + kBlkD);
    const uint8_t* p[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) p[r] = W + (size_t) (row0 + (row0 + r < N ? r : 0)) * row_bytes;
    px_upper_rows<M, ROWS, NW, U>(p, act, K, part);
    __syncthreads();
    const int e = threadIdx.x;
    if (e >= M * ROWS) return;
    const int m = e / ROWS, col = row0 + e % ROWS;
    if (col >= N) return;
    float v = part[0][m][e % ROWS];
#pragma unroll
    for (int i = 1; i < NW; ++i) v += part[i][m][e % ROWS];
    out[(size_t) m * N + col] = v;
}

// ---- the short head (nano_planes.hpp): the slots' rows
__device__ __forceinline__ int px_slots(int first, const int32_t* count, int max_list) { return first + (max_list > 0 ? min(max(*count, 0), max_list) : 0); }
template <int ROWS, int NW, int U>
__global__ void __launch_bounds__(NW * 32) k_px_upper_short(const uint8_t* __restrict__ W, const PlanesAct* __restrict__ act, float* __restrict__ out, int K, int N,
                                                            int first, const int32_t* __restrict__ list, const int32_t* __restrict__ count, int max_list) {
    __shared__ float part[NW][1][ROWS];
    const int slot0 = (int) blockIdx.x * ROWS, n = px_slots(first, count, max_list);
    if (slot0 >= n) return;
    const size_t row_bytes = (size_t) (K >> 5) * (kBlkA + kBlkD);
    const uint8_t* p[ROWS];
    bool in[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int slot = slot0 + (slot0 + r < n ? r : 0), row = slot < first ? slot : list[slot - first];
        in[r] = row >= 0 && row < N;
        p[r] = W + (size_t) (in[r] ? row : 0) * row_bytes;
    }
    px_upper_rows<1, ROWS, NW, U>(p, act, K, part);
    __syncthreads();
    const int e = threadIdx.x;
    if (e >= ROWS || slot0 + e >= n) return;
    float v = part[0][0][e];
#pragma unroll
    for (int i = 1; i < NW; ++i) v += part[i][0][e];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) if (r == e && !in[r]) v = __int_as_float(0xff800000);
    out[slot0 + e] = v;
}

// The pick and its probability, one block: the largest value first, then the sum of exp(value - largest) and the lowest id that has it.
// A thread takes four slots at a time.
__global__ void __launch_bounds__(1024) k_px_short_pick(const float* __restrict__ logits, int first, const int32_t* __restrict__ list, const int32_t* __restrict__ count,
                                                        int max_list, int32_t* __restrict__ id, float* __restrict__ prob) {
    constexpr int kWarps = 32, kNone = 0x7fffffff;
    __shared__ float s_max[kWarps], s_sum[kWarps];
    __shared__ int s_id[kWarps];
    const int n = px_slots(first, count, max_list), tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float ninf = __int_as_float(0xff800000);
    float m = ninf;
#pragma unroll 4
    for (int v = 4 * tid; v < n; v += 4 * 32 * kWarps) {
        const float4 x = *reinterpret_cast<const float4*>(logits + v);
        if (x.x > m) m = x.x;                       // (a NaN never)
        if (v + 1 < n && x.y > m) m = x.y;
        if (v + 2 < n && x.z > m) m = x.z;
        if (v + 3 < n && x.w > m) m = x.w;
    }
    m = lanes::lane_fmax(m);
    if (lane == 0) s_max[wid] = m;
    __syncthreads();
    m = lanes::lane_fmax(s_max[lane]);
    float sum = 0.0f;
    int best = kNone;
    const auto take = [&](int slot, float x) {
        sum += __expf(x - m);
        if (x == m) best = min(best, slot < first ? slot : list[slot - first]);
    };
#pragma unroll 4
    for (int v = 4 * tid; v < n; v += 4 * 32 * kWarps) {
        const float4 x = *reinterpret_cast<const float4*>(logits + v);
        take(v, x.x);
        if (v + 1 < n) take(v + 1, x.y);
        if (v + 2 < n) take(v + 2, x.z);
        if (v + 3 < n) take(v + 3, x.w);
    }
    sum = lanes::lane_sum(sum);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) best = min(best, __shfl_xor_sync(0xFFFFFFFFu, best, o));
    if (lane == 0) { s_sum[wid] = sum; s_id[wid] = best; }
    __syncthreads();
    if (tid != 0) return;
    float all = 0.0f;
    for (int w = 0; w < kWarps; ++w) { all += s_sum[w]; best = min(best, s_id[w]); }
    *id = m > ninf ? best : 0;
    *prob = n > 0 ? 1.0f / all : 0.0f;
}

// all N rows from all planes: the Q8_0 head's own bits
template <int M, bool H16>
__global__ void __launch_bounds__(128) k_px_all(const uint8_t* __restrict__ W, const uint16_t* __restrict__ A, float* __restrict__ out, int K, int N) {
    constexpr int ROWS = 2, NW = 4, U = 2;
    __shared__ float part[NW][M][ROWS];
    const int row0 = (int) blockIdx.x * ROWS;
    const size_t nblk = (size_t) (K >> 5);
    const uint8_t *wr[ROWS], *wl[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const size_t i = (size_t) (row0 + (row0 + r < N ? r : 0));
        wr[r] = W + i * nblk * (kBlkA + kBlkD);
        wl[r] = W + (size_t) N * nblk * (kBlkA + kBlkD) + i * nblk * kBlkA;
    }
    px_rows<M, ROWS, NW, U, H16>(wr, wl, A, K, part);
    __syncthreads();
    const int e = threadIdx.x;
    if (e >= M * ROWS) return;
    const int m = e / ROWS, col = row0 + e % ROWS;
    if (col >= N) return;
    float s = part[0][m][e % ROWS];
#pragma unroll
    for (int i = 1; i < NW; ++i) s += part[i][m][e % ROWS];
    out[(size_t) m * N + col] = s;
}

// f(integral_constant<T>) for T = 1..8
template <typename F>
bool px_by_t(int T, F&& f) {
    switch (T) {
    case 1: f(std::integral_constant<int, 1>{}); return true;
    case 2: f(std::integral_constant<int, 2>{}); return true;
    case 3: f(std::integral_constant<int, 3>{}); return true;
    case 4: f(std::integral_constant<int, 4>{}); return true;
    case 5: f(std::integral_constant<int, 5>{}); return true;
    case 6: f(std::integral_constant<int, 6>{}); return true;
    case 7: f(std::integral_constant<int, 7>{}); return true;
    case 8: f(std::integral_constant<int, 8>{}); return true;
    default: return false;
    }
}
void px_act_rows(const uint16_t* A, int K, int T, PlanesAct* z, cudaStream_t st) {
    if (nano_act_f16()) k_px_act<true><<<(unsigned) T, 128, 0, st>>>(A, K, z);
    else k_px_act<false><<<(unsigned) T, 128, 0, st>>>(A, K, z);
}
void px_clear() { if (cudaPeekAtLastError() == cudaErrorNotReady) cudaGetLastError(); }   // a stream query's answer, not a failure of what follows
bool px_ok(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "[nano] head planes: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}
}  // namespace

bool nano_planes_shape(int K, int N) { return K == 3072 && N > 0; }
void nano_wide_write_read2(float* streams, const void* u, const void* extra, bool u32, const float* write, const float* mix, const float* read_a,
                           const uint16_t* norm_a, uint16_t* out_a, const float* read_b, const uint16_t* norm_b, uint16_t* out_b, int T, int H, float eps,
                           void* stream) {
    const unsigned mid = (strata::nano::f32_mid() ? 1u : 0u) | (nano_act_f16() ? 2u : 0u);
    k_nano_wide_write_read2<false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(streams, u, extra, u32, write, mix, read_a, reinterpret_cast<const uint2*>(norm_a),
        reinterpret_cast<uint2*>(out_a), read_b, reinterpret_cast<const uint2*>(norm_b), reinterpret_cast<uint2*>(out_b), H, eps, mid);
    jn_check("nano_wide_write_read2");
}
void nano_hand_read2(const float* rows_in, float* streams, const float* read_a, const uint16_t* norm_a, uint16_t* out_a, const float* read_b, const uint16_t* norm_b,
                     uint16_t* out_b, int T, int H, float eps, void* stream) {
    const unsigned mid = (strata::nano::f32_mid() ? 1u : 0u) | (nano_act_f16() ? 2u : 0u);
    k_nano_wide_write_read2<true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(streams, rows_in, nullptr, true, nullptr, nullptr, read_a, reinterpret_cast<const uint2*>(norm_a),
        reinterpret_cast<uint2*>(out_a), read_b, reinterpret_cast<const uint2*>(norm_b), reinterpret_cast<uint2*>(out_b), H, eps, mid);
    jn_check("nano_hand_read2");
}
void nano_gdp_conv_pack(const NanoConvPart (&p)[3], const void* decay, const void* beta, int dd, int db, bool gates32, void* replay, int row0,
                        size_t row_bytes, int T, void* stream) {
    jn_conv<false>(p, const_cast<void*>(decay), const_cast<void*>(beta), dd, db, gates32, replay, row0, row_bytes, T, stream);
}
void nano_gdp_conv_unpack(const NanoConvPart (&p)[3], void* decay, void* beta, int dd, int db, bool gates32, const void* replay, int row0,
                          size_t row_bytes, int T, void* stream) {
    jn_conv<true>(p, decay, beta, dd, db, gates32, const_cast<void*>(replay), row0, row_bytes, T, stream);
}
void nano_rmsnorm_concat(const uint16_t* a, const uint16_t* wa, const uint16_t* b, const uint16_t* wb, uint16_t* out, int T, int H, float eps, void* stream) {
    jn_norm_shape(H);
    k_nano_rmsnorm_concat<<<dim3(2, (unsigned) T), 256, 0, (cudaStream_t) stream>>>(a, wa, b, wb, out, H, eps, nano_act_f16());
    jn_check("nano_rmsnorm_concat");
}
void nano_token_rmsnorm_concat(const void* table, const int32_t* tokens, const uint16_t* a, const uint16_t* wa, const uint16_t* b, const uint16_t* wb,
                               uint16_t* out, int T, int H, float eps, void* stream) {
    if (T < 1) return;
    jn_norm_shape(H);
    jn_q8_shape("nano_token_rmsnorm_concat", table, H);
    k_nano_token_concat<<<dim3(2, (unsigned) T), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(table), tokens, a, wa, b, wb, out, H, eps, nano_act_f16());
    jn_check("nano_token_rmsnorm_concat");
}
void nano_rmsnorm_two(const uint16_t* in, const uint16_t* wa, uint16_t* out_a, const uint16_t* wb, uint16_t* out_b, int T, int H, float eps, void* stream) {
    jn_norm_shape(H);
    k_nano_rmsnorm_two<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(in, wa, out_a, wb, out_b, H, eps, nano_act_f16());
    jn_check("nano_rmsnorm_two");
}
void nano_rmsnorm_row(const uint16_t* in, const int32_t* row, const uint16_t* w, uint16_t* out, int H, float eps, void* stream) {
    jn_norm_shape(H);
    k_nano_rmsnorm_row<<<1, 256, 0, (cudaStream_t) stream>>>(in, row, w, out, H, eps, nano_act_f16());
    jn_check("nano_rmsnorm_row");
}
void nano_add_rmsnorm(uint16_t* x, const uint16_t* y, const uint16_t* w, uint16_t* out, int T, int H, float eps, void* stream) {
    jn_norm_shape(H);
    const auto k = nano_act_f16() ? k_nano_add_rmsnorm<true> : k_nano_add_rmsnorm<false>;
    k<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(x, y, w, out, H, eps);
    jn_check("nano_add_rmsnorm");
}
void nano_add2_rmsnorm(const uint16_t* x, const uint16_t* y, const uint16_t* z, const int32_t* row, const uint16_t* w, uint16_t* out, int T, int H, float eps, void* stream, void* act) {
    jn_norm_shape(H);
    if (act != nullptr && (!nano_planes_shape(H, 1) || (row == nullptr && T != 1))) { std::fprintf(stderr, "[nano] FATAL: head activations of %d rows of %d\n", T, H); std::abort(); }
    const bool h16 = nano_act_f16();
    const auto k = act == nullptr ? (h16 ? k_nano_add2_rmsnorm<true, false> : k_nano_add2_rmsnorm<false, false>) : (h16 ? k_nano_add2_rmsnorm<true, true> : k_nano_add2_rmsnorm<false, true>);
    k<<<row != nullptr ? 1u : (unsigned) T, 256, 0, (cudaStream_t) stream>>>(x, y, z, row, w, out, H, eps, static_cast<PlanesAct*>(act));
    jn_check("nano_add2_rmsnorm");
}
void nano_finite_rows16(const uint16_t* h, int T, int H, uint32_t* flags, void* stream) {
    if (T < 1) return;
    if (H % 2 != 0 || T > 65535) { std::fprintf(stderr, "[nano] FATAL: nano_finite_rows16: %d rows of %d\n", T, H); std::abort(); }
    k_nano_finite_rows16<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const uint32_t*>(h), H / 2, nano_act_f16() ? 0x7c007c00u : 0x7f807f80u, flags);
    jn_check("nano_finite_rows16");
}

bool nano_planes_full(const void* W, const uint16_t* A, float* out, int K, int N, int T, cudaStream_t st) {
    px_clear();
    const uint8_t* w = static_cast<const uint8_t*>(W);
    const bool h16 = nano_act_f16();
    const bool ok = nano_planes_shape(K, N) && px_by_t(T, [&](auto m) {
        constexpr int M = decltype(m)::value;
        if (h16) k_px_all<M, true><<<(unsigned) ((N + 1) / 2), 128, 0, st>>>(w, A, out, K, N);
        else k_px_all<M, false><<<(unsigned) ((N + 1) / 2), 128, 0, st>>>(w, A, out, K, N);
    });
    return ok && px_ok("read");
}
bool nano_planes_upper(const void* W, const uint16_t* A, float* out, int K, int N, int T, void* act, cudaStream_t st, bool act_ready) {
    px_clear();
    if (!nano_planes_shape(K, N) || T < 1 || T > kMaxT) return false;
    PlanesAct* z = static_cast<PlanesAct*>(act);
    const uint8_t* w = static_cast<const uint8_t*>(W);
    if (!act_ready) px_act_rows(A, K, T, z, st);
    (void) px_by_t(T, [&](auto m) {
        k_px_upper<decltype(m)::value, kUpRows, kUpWarps, kUpAhead><<<(unsigned) ((N + kUpRows - 1) / kUpRows), kUpWarps * 32, 0, st>>>(w, z, out, K, N);
    });
    return px_ok("upper half");
}

static bool px_short_shape(int first, const int32_t* list, const int32_t* count, int max_list) {
    return first >= 0 && max_list >= 0 && max_list <= 0x7fffff00 - first && first + max_list > 0 && (max_list == 0 || (list != nullptr && count != nullptr));
}
int nano_planes_short_slots(int first, int max_list) { return (first + max_list + 3) & ~3; }
bool nano_planes_upper_short(const void* W, const uint16_t* A, float* out, int K, int N, int first, const int32_t* list, const int32_t* count, int max_list,
                             void* act, cudaStream_t st, bool act_ready) {
    px_clear();
    if (!nano_planes_shape(K, N) || first > N || !px_short_shape(first, list, count, max_list)) return false;
    PlanesAct* z = static_cast<PlanesAct*>(act);
    if (!act_ready) px_act_rows(A, K, 1, z, st);
    k_px_upper_short<kUpRows, kUpWarps, kUpAhead><<<(unsigned) ((first + max_list + kUpRows - 1) / kUpRows), kUpWarps * 32, 0, st>>>(
        static_cast<const uint8_t*>(W), z, out, K, N, first, list, count, max_list);
    return px_ok("short head");
}
bool nano_planes_short_pick(const float* logits, int first, const int32_t* list, const int32_t* count, int max_list, int32_t* id, float* prob, cudaStream_t st) {
    px_clear();
    if (!px_short_shape(first, list, count, max_list) || (reinterpret_cast<uintptr_t>(logits) & 15u) != 0) return false;
    k_px_short_pick<<<1, 1024, 0, st>>>(logits, first, list, count, max_list, id, prob);
    return px_ok("short head's pick");
}

// ---- nano_kernels.cu
namespace {
namespace ncpdl {
template <typename... KArgs, typename... Args>
inline void launch(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
    kern<<<grid, block, smem, st>>>(static_cast<KArgs>(args)...);
}
}  // namespace ncpdl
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

__device__ __forceinline__ __half nano_f32_to_half(float x) { return __float2half(lanes::clamp_half(x)); }
__device__ __forceinline__ float nano_ld16(const __nv_bfloat16* p, bool f16) {
    return f16 ? __half2float(*reinterpret_cast<const __half*>(p)) : nc_bf16_to_f32_dev(*p);
}
__device__ __forceinline__ void nano_st16(__nv_bfloat16* p, float v, bool f16) {
    if (f16) *reinterpret_cast<__half*>(p) = nano_f32_to_half(v);
    else *p = nc_f32_to_bf16_dev(v);
}
constexpr int kLiveH = 3072;
/// total / H (H = kLiveH when LIVE); a NaN, an infinity and what `+ eps` leaves of a tiny total come out as from the division
template <bool LIVE>
__device__ __forceinline__ float d_mean_sq(float total, int H) {
#pragma clang fp reciprocal(off)
    if constexpr (LIVE) return lanes::div_const<kLiveH>(total);
    else return total / (float)H;
}
__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) { return lanes::lane_sum(v); }
template <typename InT, bool LIVE>
__global__ void __launch_bounds__(256) k_rmsnorm_tmpl(const InT* __restrict__ in,
                               const __nv_bfloat16* __restrict__ w,
                               __nv_bfloat16* __restrict__ out,
                               int H, float eps,
                               uint8_t* __restrict__ out_act_q8, size_t cs, size_t dsz, bool h16) {
    if constexpr (LIVE) { H = kLiveH; out_act_q8 = nullptr; h16 = true; }
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_warp[8];
    const InT* row = in + (int64_t)t * H;
    const auto load = [&](int h) {
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) return nano_ld16(row + h, h16);
        else return row[h];
    };
    float held[LIVE ? kLiveH / 256 : 1];   // LIVE: the thread's values of the row stay in registers for the second pass
    float sumsq = 0.0f;
    if constexpr (LIVE) {
        #pragma unroll
        for (int k = 0; k < kLiveH / 256; ++k) { held[k] = load(tid + 256 * k); sumsq = fmaf(held[k], held[k], sumsq); }
    } else for (int h = tid; h < H; h += 256) { const float x = load(h); sumsq = fmaf(x, x, sumsq); }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    lanes::lds_barrier();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(d_mean_sq<LIVE>(tot, H) + eps);
    lanes::lds_barrier();
    float inv_rms = s_warp[0];

    __nv_bfloat16* dst = out + (int64_t)t * H;
    if constexpr (LIVE) {
        #pragma unroll
        for (int k = 0; k < kLiveH / 256; ++k) nano_st16(dst + tid + 256 * k, held[k] * inv_rms * nc_bf16_to_f32_dev(w[tid + 256 * k]), true);
    } else for (int h = tid; h < H; h += 256) {
        nano_st16(dst + h, load(h) * inv_rms * nc_bf16_to_f32_dev(w[h]), h16);
    }
}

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

// better_pair's order as one integer: the key above, the lower id first, 0 = no candidate.  Keys are never NaN (nc_sanitize_router_key);
// a denormal compares as 0 in these kernels.
__device__ __forceinline__ uint64_t router_order(float ky, int32_t id) {
    if ((__float_as_uint(ky) & 0x7F800000u) == 0u) ky = 0.0f;
    return ((uint64_t) lanes::order_key(ky) << 32) | (uint32_t) ~id;
}

// 1 block of 256 threads per token, E <= 512, K <= 16: each warp lists the first K of its 64 experts (two neighbours a thread), warp 0
// merges the eight lists.  The weights are the experts' own scores, summed in rank order.  LIVE: E, K and the biases' use as constants.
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
    uint64_t ky[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int e = 2 * tid + j;
        ky[j] = 0;
        if (LIVE || e < E) {
            const float lg = LIVE ? (j ? lv.y : lv.x) : l_row[e], sc = nc_safe_sigmoid(lg);
            float b = LIVE ? (j ? bv.y : bv.x) : biases ? biases[e] : 0.0f;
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

}  // namespace

void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream) {
    ncpdl::launch(H == kLiveH && nano_act_f16() ? k_rmsnorm_tmpl<__nv_bfloat16, true> : k_rmsnorm_tmpl<__nv_bfloat16, false>, dim3(T), dim3(256), 0, stream, in, w, out, H, eps, (uint8_t*)nullptr, (size_t)0, (size_t)0, nano_act_f16());
}
void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                            uint8_t* out_act_q8) {
    if (out_act_q8 != nullptr) { std::fprintf(stderr, "nano_deckern_before: no fused Q8_0 rows here\n"); std::abort(); }
    const auto k = H == kLiveH && nano_act_f16() ? k_rmsnorm_tmpl<float, true> : k_rmsnorm_tmpl<float, false>;
    k<<<T, 256, 0, stream>>>(
        in, w, out, H, eps, (uint8_t*) nullptr,
        (size_t) 0, (size_t) 0, nano_act_f16());
}
void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream) {
    const bool live = E == kLiveE && K == kLiveK && router_biases != nullptr && bias_in_score_space;
    ncpdl::launch(live ? k_moe_router_topk_par<true> : k_moe_router_topk_par<false>, dim3(T), dim3(256), 0, stream,
        router_logits, router_biases, topk_ids, topk_weights,
        E, K, routed_scale, bias_in_score_space);
}

// ---- kv_stream.cu
using namespace strata::kernels;
namespace {
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_stream: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int RT = 1024;   // the resolve block

// The per-block byte runs of the (up to four) pool arrays: block b of array i is bytes [b * len, (b + 1) * len).
struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
};

Runs runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    Runs r{};
    if (fmt == kKvHybrid) {   // K8V4: int8 K codes, their scales, rotated q4_0 V
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        const int v = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.k_scale; r.dst[1] = (uint8_t*) slots.k_scale; r.len[1] = scales;
        r.src[2] = (const uint8_t*) host.v_q4;    r.dst[2] = (uint8_t*) slots.v_q4;    r.len[2] = v;
        r.n = 3;
    } else if (fmt == kKvQ4) {
        const int bytes = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q4; r.dst[0] = (uint8_t*) slots.k_q4; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_q4; r.dst[1] = (uint8_t*) slots.v_q4; r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == kKvInt8) {
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.v_q;     r.dst[1] = (uint8_t*) slots.v_q;     r.len[1] = codes;
        r.src[2] = (const uint8_t*) host.k_scale; r.dst[2] = (uint8_t*) slots.k_scale; r.len[2] = scales;
        r.src[3] = (const uint8_t*) host.v_scale; r.dst[3] = (uint8_t*) slots.v_scale; r.len[3] = scales;
        r.n = 4;
    } else {
        const int bytes = rows * (int) s.head_dim * 2;
        r.src[0] = (const uint8_t*) host.k_pool; r.dst[0] = (uint8_t*) slots.k_pool; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_pool; r.dst[1] = (uint8_t*) slots.v_pool; r.len[1] = bytes;
        r.n = 2;
    }
    return r;
}

// How many threads before this one have v set, over the block (RT threads); `total`: how many of all.
__device__ int block_scan(bool v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int all;
    const int before = lanes::lane_count(v, lane, all);
    if (lane == 0) warp_sums[w] = all;
    lanes::lds_barrier();
    const uint32_t t = lanes::lane_scan((uint32_t) warp_sums[lane], lane);   // (the caller's next barrier comes before the next scan)
    total = (int) lanes::lane_read(t, 31);
    return before + (w > 0 ? (int) lanes::lane_read(t, w - 1) : 0);
}

// Step 1 of a resolve for one block id `b`: a hit takes this epoch and its reference bit; a missing block is claimed
// exactly once (-1 -> -2) into the miss list.  (NemoChonk-Nano: shared by the QSA front end below and the DSA one,
// resolve_nano_kernel, which differ only in where the block ids come from.)
__device__ __forceinline__ void resolve_lookup(const KvStreamMap& m, int b, int epoch, int* s_nmiss) {
    const int sl = m.page_table[b];
    if (sl >= 0) {
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
    } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
        m.miss_block[atomicAdd(s_nmiss, 1)] = b;
    }
}

// Steps 2 and 3 of a resolve (after every lookup of the call and a __syncthreads): victims by the clock sweep, the
// page table re-pointed, the control words.  `s_nmiss` / `s_lookups`: the shared counters step 1 filled.
__device__ __forceinline__ void resolve_place(KvStreamMap m, int epoch, const int* s_nmiss, const int* s_lookups);

__device__ __forceinline__ void resolve_place(KvStreamMap m, int epoch, const int* s_nmiss, const int* s_lookups) {
    __shared__ int s_cut;
    __shared__ int warp_sums[32];
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken;
    //    a referenced one loses its bit as the hand passes it and is taken on the next pass.
    const int need = *s_nmiss, n = (int) m.n_slots;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        int j = hand + (int) threadIdx.x;   // hand < n, and RT <= n (checked by the callers)
        if (j >= n) j -= n;
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        if (threadIdx.x == 0) s_cut = RT;   // (read in the step before, in front of its last barrier)
        const int rank = block_scan(cand, warp_sums, total);
        const int want = need - got;
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;   // the hand stops just past the last slot taken
        lanes::lds_barrier();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand += cut;
        if (hand >= n) hand -= n;
        __syncthreads();
    }
    // 3. re-point the table; the copy kernel fills the slots
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }   // overflow: never happens with a legal n_slots
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] += 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) *s_lookups;
        c[2] += 1ull;
    }
}

__global__ void copy_kernel(KvStreamMap m, Runs r) {
    const int need = m.ctl[2];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}

// NemoChonk-Nano DSA (kv_stream_resolve_nano): the same resolve with the DSA attention's ids as the front end.  A page
// is one cell (the DSA selects single tokens, so a 4-cell page would bring three unselected cells per selected one).
// Row t of the window reads what k_mqa_attn_mqa16 reads: the ordered top-k row `ids + t * topk` (entries < 0 skipped)
// when pos + T > topk, else the dense prefix [0, pos + t].  The position comes from pos_d[0] when given (captured
// windows), else `pos` - the same rule as the attention kernel, so the resolve names exactly the cells it reads.
// No ascending-id dedupe: with one cell a page every id of a row is its own block; the rows of a window share many,
// which step 1's -1 -> -2 claim already handles (as for the QSA rows of a verify window).
__global__ void __launch_bounds__(RT) resolve_nano_kernel(KvStreamMap m, const int32_t* __restrict__ ids, int topk,
                                                          const int32_t* __restrict__ pos_d, int pos, int T) {
    __shared__ int s_nmiss, s_lookups;
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    lanes::lds_barrier();
    if (pos_d) pos = pos_d[0];
    const bool sparse = ids != nullptr && pos + T > topk;
    int lookups = 0;
    for (int q = 0; q < T; ++q) {
        const int width = sparse ? topk : min(pos + q + 1, (int) m.n_blocks);
        const int32_t* qi = sparse ? ids + (long long) q * topk : nullptr;
        for (int i = threadIdx.x; i < width; i += RT) {
            const int b = qi ? qi[i] : i;
            if (b < 0 || b >= (int) m.n_blocks) continue;   // an empty top-k entry (the attention skips it too)
            ++lookups;
            resolve_lookup(m, b, epoch, &s_nmiss);
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();
    resolve_place(m, epoch, &s_nmiss, &s_lookups);
}

}  // namespace

void kv_stream_resolve_nano(const KvStreamMap& m, uint16_t* slot_k, uint16_t* slot_v, const uint16_t* host_k,
                            const uint16_t* host_v, int row_bf16, const int32_t* ids, int topk, const int32_t* pos_d, int pos,
                            int T, void* stream) {
    if (T <= 0) return;
    // (QSA's check that a block's int8 scale run is a multiple of 16 bytes does not apply: bf16 K and V only)
    // the distinct cells one call can name: T rows of topk, and never more than the pos + T cells that exist (pos_d calls
    // are bounded by T x topk only: the host does not know the position)
    const int64_t most = pos_d ? (int64_t) T * topk : std::min<int64_t>((int64_t) T * topk, (int64_t) pos + T);
    if (m.n_slots < RT || m.n_slots < most) {
        std::fprintf(stderr, "kv_stream: %lld DSA slots cannot hold the %lld cells one call can name (and must be >= %d)\n",
                     (long long) m.n_slots, (long long) most, RT);
        std::exit(1);
    }
    // the runs of kKvF16 with one cell a page and one KV head: K and V rows of `row_bf16` values (Nano: 256, 512 B)
    QsaShapes s{};
    s.n_head_kv = 1;
    s.page_size = 1;
    s.head_dim = row_bf16;
    QsaAttnPools slots{};
    slots.k_pool = slot_k;
    slots.v_pool = slot_v;
    KvHostPools host{};
    host.k_pool = const_cast<uint16_t*>(host_k);
    host.v_pool = const_cast<uint16_t*>(host_v);
    resolve_nano_kernel<<<1, RT, 0, (cudaStream_t) stream>>>(m, ids, topk, pos_d, pos, T);
    check("resolve nano");
    // copy_kernel as QSA launches it, but 32 threads a block: a cell's run is 512 B = 32 lanes x 16 B (a QSA block's
    // 4,224 B fill 128 threads), and more blocks keep more PCIe reads in flight for a cold window's thousands of cells
    copy_kernel<<<512, 32, 0, (cudaStream_t) stream>>>(m, runs_of(slots, host, kKvF16, s));
    check("copy nano");
}

}  // namespace nano_deckern_before
