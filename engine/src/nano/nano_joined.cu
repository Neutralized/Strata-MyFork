// nano_joined.cu - NemoChonk-Nano: launches that follow each other joined into one (nano_joined.hpp).  Each value is computed with the
// operations of the kernel it had before, in their order (nano_kernels.cu, verify_kernels.cu, iq_kernels.cu, named at each kernel), and
// a 16-bit row between two steps is rounded as if it had been stored: the same bits.  tests/nano/nano_step3b_launches.cu compares them.
#include "nano_kernels.cuh"
#include "nano_joined.hpp"
#include "nano_planes.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "../kernels/cuda/lane_ops.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#pragma clang fp contract(fast) reciprocal(on)

namespace strata::nano::nk {
namespace lanes = strata::kernels::lanes;
namespace {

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
__device__ __forceinline__ float jn_ld_own(uint32_t bits16, bool h16) {
    float x = jn_ld(bits16, h16);
#if STRATA_LANE_OPS_AMD && defined(__HIP_DEVICE_COMPILE__)
    __asm__("" : "+v"(x));   // a conversion of its own: v_fma_mix, which a product or a sum may become, takes an fp16 denormal as 0
#endif
    return x;
}
__device__ __forceinline__ uint16_t jn_st(float x, bool f16) {
    if (f16) {   // the largest finite value instead of an infinity, a NaN stays one
        const __half h = __float2half(lanes::clamp_half(x));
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

// HAND: no write; the streams come from the mapped rows `u` and are stored as they are.  LIVE: rows of kJnLiveH, F32 updates
// and mix, fp16 rows out as constants (nano_kernels.cu's LIVE)
constexpr int kJnLiveH = 3072;
template <bool HAND, bool LIVE>
__global__ void __launch_bounds__(256) k_nano_wide_write_read2(float* __restrict__ streams, const void* __restrict__ u, const void* __restrict__ extra,
    bool u32, const float* __restrict__ write, const float* __restrict__ mix, const float* __restrict__ read_a, const uint2* __restrict__ norm_a,
    uint2* __restrict__ out_a, const float* __restrict__ read_b, const uint2* __restrict__ norm_b, uint2* __restrict__ out_b, int H, float eps, unsigned mid) {
    if constexpr (LIVE) { H = kJnLiveH; u32 = true; mid = 3u; }
    constexpr int parts = LIVE ? kJnLiveH / 4 / 256 : 6;   // the float4s of a stream a thread has
    const int t = blockIdx.x, tid = threadIdx.x, H4 = H >> 2;
    __shared__ float s_warp[2][9];
    float wf[3], rf[3], fa[3], fb[3];
#pragma unroll
    for (int r = 0; r < 3; ++r) { if constexpr (!HAND) { wf[r] = write[r]; rf[r] = mix[r]; } fa[r] = read_a[r]; fb[r] = read_b[r]; }
    uint2 wa[parts], wb[parts];
#pragma unroll
    for (int k = 0; k < parts; ++k) {
        const int i = tid + k * 256;
        wa[k] = (LIVE || i < H4) ? norm_a[i] : make_uint2(0u, 0u);
        wb[k] = (LIVE || i < H4) ? norm_b[i] : make_uint2(0u, 0u);
    }
    float4* st = reinterpret_cast<float4*>(streams + (int64_t) t * 3 * H);
    float4 xa[parts], xb[parts];
    float4 in[HAND ? parts : 1][3];
    if constexpr (HAND) {   // every load under way before the first is used
        const float4* row = static_cast<const float4*>(u) + (int64_t) t * 3 * H4;
#pragma unroll
        for (int k = 0; k < parts; ++k) if (LIVE || tid + k * 256 < H4) {
#pragma unroll
            for (int r = 0; r < 3; ++r) in[k][r] = jn_ld_mapped(row + (int64_t) r * H4 + tid + k * 256);
        }
    }
    float sum[2] = {0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < parts; ++k) {
        const int i = tid + k * 256;
        if (LIVE || i < H4) {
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
#pragma clang fp reciprocal(off)   // two quotients by the same H: each a full division, not a product with 1 / H (LIVE: that, corrected)
        float v[2] = {(tid < 8) ? s_warp[0][tid] : 0.0f, (tid < 8) ? s_warp[1][tid] : 0.0f};
        const float total = lanes::tsum<2>(v, lane);
        float mean;
        if constexpr (LIVE) mean = lanes::div_const<kJnLiveH>(total);   // (below 1e-30, where the two may differ, `+ eps` leaves eps)
        else mean = total / (float) H;
        if ((lane & 15) == 0) s_warp[lane >> 4][8] = rsqrtf(mean + eps);
    }
    lanes::lds_barrier();
    const float ia = s_warp[0][8], ib = s_warp[1][8];
#pragma unroll
    for (int k = 0; k < parts; ++k) {
        const int i = tid + k * 256;
        if (LIVE || i < H4) {
            out_a[(int64_t) t * H4 + i] = jn_scale(xa[k], ia, wa[k], mid);
            out_b[(int64_t) t * H4 + i] = jn_scale(xb[k], ib, wb[k], mid);
        }
    }
}

// k_wide_write_v4 with the new values in `out` alone: a stage's last write, straight into the hand-off
__global__ void __launch_bounds__(256) k_nano_wide_write_out(const float4* __restrict__ streams, const void* __restrict__ u, const void* __restrict__ extra, bool u32,
                                                             const float* __restrict__ write, const float* __restrict__ mix, float4* __restrict__ out, int H) {
    const int H4 = H >> 2, t = blockIdx.y, i = (int) (blockIdx.x * 256u + threadIdx.x);
    if (i >= H4) return;
    const float4 v = jn_update(u, extra, (int64_t) t * H4 + i, u32);
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int64_t at = ((int64_t) t * 3 + r) * H4 + i;
        out[at] = jn_write(streams[at], mix[r], write[r], v);
    }
}

// ---- the GDP convolution (k_gdp_conv1d_silu_qkv) with k_gdp_replay_pack / k_gdp_replay_unpack.  A replay row: q | k | v as the
// convolution's inputs (16 bits each), then decay | beta as F32.  A thread takes two neighbouring channels of a part (their weights and
// states in one load each) or one gate through all rows.
__device__ __forceinline__ float jn_silu(float x) { return x / (1.0f + expf(-x)); }

struct JnConv {
    NanoConvPart p[3];
    uint8_t* replay;   // row 0 of this call
    size_t row_bytes;
    void *decay, *beta;
    int dd, db, T;
    bool gates32;
};
// a pair of values, each a conversion of its own (jn_ld_own)
__device__ __forceinline__ float2 jn_ld2_own(uint32_t pair, bool h16) { return make_float2(jn_ld_own(pair & 0xFFFFu, h16), jn_ld_own(pair >> 16, h16)); }
template <bool COMMIT, bool H16>
__global__ void __launch_bounds__(256) k_nano_gdp_conv_replay(const JnConv a) {
    const int g = 2 * (int) (blockIdx.x * 256 + threadIdx.x), dc = a.p[0].d + a.p[1].d + a.p[2].d;
    if (g >= dc) {
        int c = (g - dc) / 2;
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
    uint32_t* raw = reinterpret_cast<uint32_t*>(a.replay) + g / 2;
    const int64_t raw_step = (int64_t) (a.row_bytes / 4);
    const uint32_t* in = COMMIT ? raw : reinterpret_cast<const uint32_t*>(p.in + c);
    const int64_t step = COMMIT ? raw_step : p.d / 2;
    uint32_t* out = reinterpret_cast<uint32_t*>(p.out + c);
    uint3* st = reinterpret_cast<uint3*>(p.state + 3 * c);   // s0 s1 s2 of one channel, then of the next
    const uint4 wv = reinterpret_cast<const uint4*>(p.w)[c / 2];
    const float2 a01 = jn_ld2(wv.x, false), a23 = jn_ld2(wv.y, false), b01 = jn_ld2(wv.z, false), b23 = jn_ld2(wv.w, false);
    const uint3 sb = *st;
    const float2 sx = jn_ld2_own(sb.x, H16), sy = jn_ld2_own(sb.y, H16), sz = jn_ld2_own(sb.z, H16);
    float2 s0 = make_float2(sx.x, sy.y), s1 = make_float2(sx.y, sz.x), s2 = make_float2(sy.x, sz.y);
    for (int t = 0; t < a.T; t += 8) {
        uint32_t xb[8];   // the rows requested together
#pragma unroll
        for (int i = 0; i < 8; ++i) if (t + i < a.T) xb[i] = in[(int64_t) (t + i) * step];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (t + i < a.T) {
                if (!COMMIT) raw[(int64_t) (t + i) * raw_step] = xb[i];
                const float2 x = jn_ld2_own(xb[i], H16);
                if (!COMMIT || part != 0) {   // a commit's filtered q has no reader
                    const float y0 = fmaf(s0.x, a01.x, fmaf(s1.x, a01.y, fmaf(s2.x, a23.x, x.x * a23.y)));
                    const float y1 = fmaf(s0.y, b01.x, fmaf(s1.y, b01.y, fmaf(s2.y, b23.x, x.y * b23.y)));
                    out[(int64_t) (t + i) * (p.d / 2)] = jn_st2(jn_silu(y0), jn_silu(y1), H16);
                }
                s0 = s1; s1 = s2; s2 = x;
            }
        }
    }
    if (COMMIT) *st = make_uint3(jn_st2(s0.x, s1.x, H16), jn_st2(s2.x, s0.y, H16), jn_st2(s1.y, s2.y, H16));
}
template <bool COMMIT>
void jn_conv(const NanoConvPart (&p)[3], void* decay, void* beta, int dd, int db, bool gates32, void* replay, int row0, size_t row_bytes, int T, void* stream) {
    if (T < 1) return;
    bool pairs = ((reinterpret_cast<uintptr_t>(replay) | row_bytes) & 3u) == 0;   // two channels a load
    for (const NanoConvPart& x : p)
        pairs = pairs && (x.d & 1) == 0 && ((reinterpret_cast<uintptr_t>(x.in) | reinterpret_cast<uintptr_t>(x.out) | reinterpret_cast<uintptr_t>(x.state)) & 3u) == 0 &&
                (reinterpret_cast<uintptr_t>(x.w) & 15u) == 0;
    if (!pairs) { std::fprintf(stderr, "[nano] FATAL: the GDP convolution of %d, %d and %d channels\n", p[0].d, p[1].d, p[2].d); std::abort(); }
    const JnConv a{{p[0], p[1], p[2]}, static_cast<uint8_t*>(replay) + (size_t) row0 * row_bytes, row_bytes, decay, beta, dd, db, T, gates32};
    const auto k = nano_act_f16() ? k_nano_gdp_conv_replay<COMMIT, true> : k_nano_gdp_conv_replay<COMMIT, false>;
    k<<<(unsigned) (((p[0].d + p[1].d + p[2].d) / 2 + dd + db + 255) / 256), 256, 0, (cudaStream_t) stream>>>(a);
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

// ---- k_rmsnorm_tmpl<bf16>, a row a block, its values read once; H at most 256 * kNormK.  HC: H as a constant (0: any)
constexpr int kNormK = 12;
template <int HC>
__device__ __forceinline__ bool jn_in(int h, int H) {   // the row has a value h
    static_assert(HC == 0 || HC == 256 * kNormK);
    return HC != 0 || h < H;
}
template <int HC>
__device__ __forceinline__ float jn_inv_rms(float sumsq, int H, float eps) {   // 1 / rms of the row, sumsq: this thread's squares
    __shared__ float s_warp[9];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    sumsq = lanes::lane_sum(sumsq);
    if (lane == 0) s_warp[wid] = sumsq;
    lanes::lds_barrier();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = lanes::lane_sum(tot);
    if (tid == 0) {
        float mean;
        if constexpr (HC != 0) mean = lanes::div_const<HC>(tot);   // (below 1e-30, where the two may differ, `+ eps` leaves eps)
        else mean = tot / (float) H;
        s_warp[8] = rsqrtf(mean + eps);
    }
    lanes::lds_barrier();
    return s_warp[8];
}
template <int HC>
__device__ __forceinline__ void jn_row16(const uint16_t* row, int H, uint16_t (&raw)[kNormK]) {
#pragma unroll
    for (int k = 0; k < kNormK; ++k) if (jn_in<HC>(threadIdx.x + k * 256, H)) raw[k] = row[threadIdx.x + k * 256];
}
template <int HC>
__device__ __forceinline__ void jn_row(const uint16_t* row, int H, bool h16, float (&x)[kNormK]) {   // x: this thread's values of the row
    uint16_t raw[kNormK];
    jn_row16<HC>(row, H, raw);
#pragma unroll
    for (int k = 0; k < kNormK; ++k) if (jn_in<HC>(threadIdx.x + k * 256, H)) x[k] = jn_ld_own(raw[k], h16);
}
template <int HC>
__device__ __forceinline__ float jn_rms(const float (&x)[kNormK], int H, float eps) {   // the row's 1 / rms
    float sumsq = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormK; ++k) if (jn_in<HC>(threadIdx.x + k * 256, H)) sumsq = fmaf(x[k], x[k], sumsq);
    return jn_inv_rms<HC>(sumsq, H, eps);
}
template <int HC>
__device__ __forceinline__ float jn_rms_row(const uint16_t* row, int H, float eps, bool h16, float (&x)[kNormK]) {
    jn_row<HC>(row, H, h16, x);
    return jn_rms<HC>(x, H, eps);
}
template <int HC>
__device__ __forceinline__ void jn_norm_store(const float (&x)[kNormK], float inv, const uint16_t* w, uint16_t* out, int H, bool h16) {
    uint16_t wb[kNormK];   // every load under way before the first is used
    jn_row16<HC>(w, H, wb);
#pragma unroll
    for (int k = 0; k < kNormK; ++k) if (const int h = threadIdx.x + k * 256; jn_in<HC>(h, H)) out[h] = jn_st(x[k] * inv * jn_ld(wb[k], false), h16);
}
// grid (2, T): block (i, t) row t of a or b
template <int HC>
__global__ void __launch_bounds__(256) k_nano_rmsnorm_concat(const uint16_t* __restrict__ a, const uint16_t* __restrict__ wa, const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ wb, uint16_t* __restrict__ out, int H, float eps, bool h16) {
    if constexpr (HC != 0) H = HC;
    const int64_t t = blockIdx.y;
    const bool second = blockIdx.x != 0;
    float x[kNormK];
    const float inv = jn_rms_row<HC>((second ? b : a) + t * H, H, eps, h16, x);
    jn_norm_store<HC>(x, inv, second ? wb : wa, out + (2 * t + (second ? 1 : 0)) * H, H, h16);
}
// the same with a = the tokens' Q8_0 rows; a token below 0: row t of `a`
template <int HC>
__global__ void __launch_bounds__(256) k_nano_token_concat(const uint8_t* __restrict__ table, const int32_t* __restrict__ tokens, const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ wa, const uint16_t* __restrict__ b, const uint16_t* __restrict__ wb, uint16_t* __restrict__ out, int H, float eps, bool h16) {
    if constexpr (HC != 0) H = HC;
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
            if (jn_in<HC>(h, H)) {
                const float2 v = jn_q8_two(raw[17 * (h >> 5) + 1 + ((h & 31) >> 1)], jn_q8_scale(raw, h >> 5));
                x[k] = (h & 1) ? v.y : v.x;
            }
        }
    } else jn_row<HC>((second ? b : a) + t * H, H, h16, x);
    const float inv = jn_rms<HC>(x, H, eps);
    jn_norm_store<HC>(x, inv, second ? wb : wa, out + (2 * t + (second ? 1 : 0)) * H, H, h16);
}
template <int HC>
__global__ void __launch_bounds__(256) k_nano_rmsnorm_two(const uint16_t* __restrict__ in, const uint16_t* __restrict__ wa, uint16_t* __restrict__ out_a,
    const uint16_t* __restrict__ wb, uint16_t* __restrict__ out_b, int H, float eps, bool h16) {
    if constexpr (HC != 0) H = HC;
    const int64_t t = blockIdx.x;
    float x[kNormK];
    const float inv = jn_rms_row<HC>(in + t * H, H, eps, h16, x);
    jn_norm_store<HC>(x, inv, wa, out_a + t * H, H, h16);
    jn_norm_store<HC>(x, inv, wb, out_b + t * H, H, h16);
}
template <int HC>
__global__ void __launch_bounds__(256) k_nano_rmsnorm_row(const uint16_t* __restrict__ in, const int32_t* __restrict__ row, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, int H, float eps, bool h16) {
    if constexpr (HC != 0) H = HC;
    float x[kNormK];
    const float inv = jn_rms_row<HC>(in + (int64_t) *row * H, H, eps, h16, x);
    jn_norm_store<HC>(x, inv, w, out, H, h16);
}
// The drafter's residual (nc_add_bf16, k_rmsnorm_tmpl): a sum is rounded to 16 bits before the next step reads it, as if it had been stored.
__device__ __forceinline__ uint16_t jn_add16(uint16_t a, uint16_t b, bool h16) { return jn_st(jn_ld_own(a, h16) + jn_ld_own(b, h16), h16); }
template <int HC, bool H16>
__global__ void __launch_bounds__(256) k_nano_add_rmsnorm(uint16_t* __restrict__ x, const uint16_t* __restrict__ y, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, int H, float eps) {
    if constexpr (HC != 0) H = HC;
    const int64_t at = (int64_t) blockIdx.x * H;
    uint16_t a[kNormK], b[kNormK];
    jn_row16<HC>(x + at, H, a);
    jn_row16<HC>(y + at, H, b);
    float v[kNormK], sumsq = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormK; ++k) {
        const int h = threadIdx.x + k * 256;
        if (jn_in<HC>(h, H)) { const uint16_t s = jn_add16(a[k], b[k], H16); x[at + h] = s; v[k] = jn_ld_own(s, H16); sumsq = fmaf(v[k], v[k], sumsq); }
    }
    jn_norm_store<HC>(v, jn_inv_rms<HC>(sumsq, H, eps), w, out + at, H, H16);
}
template <int HC, bool H16, bool ACT>
__global__ void __launch_bounds__(256) k_nano_add2_rmsnorm(const uint16_t* __restrict__ x, const uint16_t* __restrict__ y, const uint16_t* __restrict__ z,
    const int32_t* __restrict__ row, const uint16_t* __restrict__ w, uint16_t* __restrict__ out, int H, float eps, PlanesAct* __restrict__ act) {
    if constexpr (HC != 0) H = HC;
    const int64_t at = (int64_t) (row != nullptr ? *row : (int) blockIdx.x) * H;
    uint16_t a[kNormK], b[kNormK], c[kNormK];
    jn_row16<HC>(x + at, H, a);
    jn_row16<HC>(y + at, H, b);
    jn_row16<HC>(z + at, H, c);
    float v[kNormK], sumsq = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormK; ++k)
        if (jn_in<HC>(threadIdx.x + k * 256, H)) { v[k] = jn_ld_own(jn_add16(a[k], jn_add16(b[k], c[k], H16), H16), H16); sumsq = fmaf(v[k], v[k], sumsq); }
    uint16_t* o = out + (int64_t) blockIdx.x * H;
    jn_norm_store<HC>(v, jn_inv_rms<HC>(sumsq, H, eps), w, o, H, H16);
    if constexpr (ACT) {   // a warp a block of 32, from the values as stored
#pragma unroll
        for (int k = 0; k < kNormK; ++k) planes_act_block(jn_ld_own(o[threadIdx.x + k * 256], H16), (int) (threadIdx.x >> 5) + k * 8, threadIdx.x & 31, *act);
    }
}
// ---- verify_kernels.cu mtp_select_kernel (one row, no copy) and force_token_kernel
__global__ void __launch_bounds__(32) k_nano_select_force(const int32_t* __restrict__ id, const float* __restrict__ prob, int32_t* __restrict__ tok, float* out_p,
                                                          int32_t* out, const int32_t* force, int j) {
    if (threadIdx.x != 0) return;
    const int32_t f = lanes::global_mem((const volatile int32_t*) force)[j], d = *id;
    *tok = f >= 0 ? f : d;
    lanes::global_mem((volatile float*) out_p)[j] = *prob;
    __threadfence_system();
    lanes::global_mem((volatile int32_t*) out)[j] = d;
#if defined(__HIPCC__)
    __threadfence_system();   // as mtp_select_kernel: the store must not wait in the L2 for the stream's sync
#endif
}
// ---- elementwise.cu copy_from_mapped_multi_kernel for a few words, and the short head's new ids.  A thread reads one mapped word, so the
// block waits for the bus once.
struct JnCopies { strata::kernels::MappedCopy c[3]; };
__global__ void __launch_bounds__(128) k_nano_round_inputs(JnCopies in, const int32_t* message, int words, int32_t* list, int32_t* count, int room) {
    __shared__ int32_t s_head[2];
    const int tid = threadIdx.x;
    const int32_t* src = nullptr;
    int32_t* dst = nullptr;
    int at = 0;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid - at, n = (int) in.c[k].words;
        if (i >= 0 && i < n) { src = static_cast<const int32_t*>(in.c[k].src) + i; dst = static_cast<int32_t*>(in.c[k].dst) + i; }
        at += n;
    }
    const int m = tid - at;
    if (m >= 0 && m < words) src = message + m;
    const int32_t v = src != nullptr ? *lanes::global_mem((const volatile int32_t*) src) : 0;
    if (dst != nullptr) *lanes::global_mem(dst) = v;
    if (m == 0 || m == 1) s_head[m] = v;
    lanes::lds_barrier();
    const int start = s_head[0], n = s_head[1], i = m - 4;
    if (i >= 0 && i < n && m < words && start + i < room) list[start + i] = v;
    if (m == 0) *count = min(start + n, room);
}
void jn_norm_shape(int H) {
    if (H < 1 || H > 256 * kNormK) { std::fprintf(stderr, "[nano] FATAL: a joined norm of %d values\n", H); std::abort(); }
}

// ---- the token rows into the streams: a block a row, four values of each stream a thread and pass
__global__ void __launch_bounds__(256) k_nano_token_streams(const uint8_t* __restrict__ rows, float4* __restrict__ streams, int H, const volatile int32_t* pos,
                                                            int32_t* __restrict__ pos_d) {
    const int t = blockIdx.x, tid = threadIdx.x, H4 = H >> 2, row_bytes = H / 32 * 34;
    alignas(16) __shared__ uint16_t raw[8 * kQ8Fetch];
    if (tid == kQ8Fetch && pos_d != nullptr) pos_d[t] = lanes::global_mem(pos)[t];
    jn_q8_fetch(rows + (int64_t) t * row_bytes, row_bytes / 16, raw);
    float4* st = streams + (int64_t) t * 3 * H4;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = tid + k * 256;
        if (i < H4) {
            const int b = i >> 3, at = 17 * b + 1 + 2 * (i & 7);
            const float d = jn_q8_scale(raw, b);
            const float2 lo = jn_q8_two(raw[at], d), hi = jn_q8_two(raw[at + 1], d);
#pragma unroll
            for (int r = 0; r < 3; ++r) st[(int64_t) r * H4 + i] = make_float4(lo.x, lo.y, hi.x, hi.y);
        }
    }
}
void jn_q8_shape(const char* what, const void* rows, int H) {
    if (H < 256 || H % 256 != 0 || H / 32 * 34 > 16 * kQ8Fetch || (reinterpret_cast<uintptr_t>(rows) & 15u) != 0) {
        std::fprintf(stderr, "[nano] FATAL: %s: Q8_0 rows of %d at %p\n", what, H, rows);
        std::abort();
    }
}

// ---- verify_kernels.cu argmax_rows_kernel and logits_nonfinite_kernel.  The order of the picks as an integer: the value's key, the lower
// index; compared as bits, so this file's flushed F32 denormals stay apart.
constexpr int kPickBlocks = 128;                      // argmax_rows' kArgMaxBlocks
constexpr uint32_t kNoPick = 0x007fffffu;             // order_key(-inf): nothing above it is no pick
struct PickRow {   // a row's part of argmax_rows' scratch: the counter at its place, 0 between launches
    unsigned counter;
    unsigned pad[3];
    uint64_t key[kPickBlocks];                        // value key << 32 | (0x7fffffff - index) << 1 | the block holds a NaN or an infinity
};
// block r: row r of h, two values a word; `expo`: the exponent bits of both
__global__ void __launch_bounds__(256) k_nano_finite_rows16(const uint32_t* __restrict__ h, int words, uint32_t expo, uint32_t* flags) {
    constexpr int F = strata::kernels::kNonfiniteBlocks;
    const int tid = (int) threadIdx.x, lane = tid & 31;
    __shared__ int s_bad[8];
    const uint32_t* r = h + (size_t) blockIdx.x * words;
    bool bad = false;
    for (int i = tid; i < words; i += 256) {
        const uint32_t e = r[i] & expo;
        bad = bad || (e & 0xffffu) == (expo & 0xffffu) || (e >> 16) == (expo >> 16);
    }
    int all;
    (void) lanes::lane_count(bad, lane, all);
    if (lane == 0) s_bad[tid >> 5] = all;
    lanes::lds_barrier();
    uint32_t any = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) any |= (uint32_t) s_bad[w];
    if (tid < F) *(volatile uint32_t*) (flags + (size_t) blockIdx.x * F + tid) = tid == 0 && any != 0u ? 1u : 0u;
    __threadfence_system();
}
// grid (blocks, rows): block b scans [b * per_block, +per_block) of its row; the row's last block picks and writes the flags, each of
// `per_flag` blocks
__global__ void __launch_bounds__(256) k_nano_argmax_finite_rows(const float* __restrict__ logits, int n, int per_block, int per_flag, uint8_t* __restrict__ scratch,
                                                                 size_t scratch_row, uint32_t* flags, int32_t* out) {
    const int row = (int) blockIdx.y, b = (int) blockIdx.x, nb = (int) gridDim.x, tid = (int) threadIdx.x, lane = tid & 31, wid = tid >> 5;
    PickRow* pr = reinterpret_cast<PickRow*>(scratch + (size_t) row * scratch_row);
    const uint32_t* l = reinterpret_cast<const uint32_t*>(logits) + (size_t) row * n;
    const int lo = b * per_block, hi = min(n, lo + per_block);
    __shared__ uint64_t s_key[8];
    __shared__ uint32_t s_bad[8];
    __shared__ bool s_last;
    uint32_t bk = kNoPick;
    int bi = n, bad = 0;
#pragma unroll 8
    for (int v = lo + tid; v < hi; v += 256) {
        const uint32_t u = l[v];
        bad |= (u & 0x7f800000u) == 0x7f800000u;
        const uint32_t k = (u & 0x7fffffffu) > 0x7f800000u ? 0u : lanes::order_key(__uint_as_float(u));   // a NaN is no pick
        if (k > bk) { bk = k; bi = v; }
    }
    uint64_t key = lanes::lane_max(((uint64_t) bk << 32) | ((0x7fffffffu - (uint32_t) bi) << 1));
    int all;
    (void) lanes::lane_count(bad != 0, lane, all);
    if (lane == 0) { s_key[wid] = key; s_bad[wid] = (uint32_t) all; }
    lanes::lds_barrier();
    if (wid == 0) {
        key = lanes::lane_max(lane < 8 ? s_key[lane] : 0ull);
        if (lane == 0) {
            uint32_t any = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) any |= s_bad[w];
            pr->key[b] = key | (any != 0u ? 1u : 0u);
            __threadfence();
            s_last = atomicAdd(&pr->counter, 1u) == (unsigned) (nb - 1);
        }
    }
    lanes::lds_barrier();
    if (!s_last) return;
    __threadfence();
    uint64_t k = 0;
    if (tid < nb) {   // the other blocks' picks, behind the fence: this card only
#if STRATA_LANE_OPS_AMD
        k = __scoped_atomic_load_n((const STRATA_GLOBAL_MEM uint64_t*) &pr->key[tid], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
#else
        k = ((volatile const uint64_t*) pr->key)[tid];
#endif
    }
    key = lanes::lane_max(k);
    // the flagged blocks of a wave as bits
    uint32_t m = (k & 1u) != 0u ? 1u << lane : 0u;
    m = lanes::lane_scan(m, lane);
    if (lane == 0) s_key[wid] = key;
    if (lane == 31) s_bad[wid] = m;
    lanes::lds_barrier();
    if (wid == 0) {
        key = lanes::lane_max(lane < 8 ? s_key[lane] : 0ull);
        if (lane == 0) {
            out[row] = (uint32_t) (key >> 32) > kNoPick ? (int32_t) (0x7fffffffu - ((uint32_t) key >> 1)) : 0;   // no value above -inf: the first
            pr->counter = 0;
        }
    }
    if (tid < strata::kernels::kNonfiniteBlocks) {
        uint32_t any = 0u;
        for (int j = tid * per_flag; j < (tid + 1) * per_flag && j < nb; ++j) any |= (s_bad[j >> 5] >> (j & 31)) & 1u;
        flags[row * strata::kernels::kNonfiniteBlocks + tid] = any;
    }
}
}  // namespace

void nano_wide_write_read2(float* streams, const void* u, const void* extra, bool u32, const float* write, const float* mix, const float* read_a,
                           const uint16_t* norm_a, uint16_t* out_a, const float* read_b, const uint16_t* norm_b, uint16_t* out_b, int T, int H, float eps,
                           void* stream) {
    const unsigned mid = (strata::nano::f32_mid() ? 1u : 0u) | (nano_act_f16() ? 2u : 0u);
    const auto k = H == kJnLiveH && u32 && mid == 3u ? k_nano_wide_write_read2<false, true> : k_nano_wide_write_read2<false, false>;
    k<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(streams, u, extra, u32, write, mix, read_a, reinterpret_cast<const uint2*>(norm_a),
        reinterpret_cast<uint2*>(out_a), read_b, reinterpret_cast<const uint2*>(norm_b), reinterpret_cast<uint2*>(out_b), H, eps, mid);
    jn_check("nano_wide_write_read2");
}
void nano_hand_read2(const float* rows_in, float* streams, const float* read_a, const uint16_t* norm_a, uint16_t* out_a, const float* read_b, const uint16_t* norm_b,
                     uint16_t* out_b, int T, int H, float eps, void* stream) {
    const unsigned mid = (strata::nano::f32_mid() ? 1u : 0u) | (nano_act_f16() ? 2u : 0u);
    const auto k = H == kJnLiveH && mid == 3u ? k_nano_wide_write_read2<true, true> : k_nano_wide_write_read2<true, false>;
    k<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(streams, rows_in, nullptr, true, nullptr, nullptr, read_a, reinterpret_cast<const uint2*>(norm_a),
        reinterpret_cast<uint2*>(out_a), read_b, reinterpret_cast<const uint2*>(norm_b), reinterpret_cast<uint2*>(out_b), H, eps, mid);
    jn_check("nano_hand_read2");
}
void nano_wide_write_out(const float* streams, const void* u, const void* extra, bool u32, const float* write, const float* mix, float* rows_out, int T, int H,
                         void* stream) {
    k_nano_wide_write_out<<<dim3((unsigned) ((H / 4 + 255) / 256), (unsigned) T), 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const float4*>(streams), u, extra, u32, write,
                                                                                                                 mix, reinterpret_cast<float4*>(rows_out), H);
    jn_check("nano_wide_write_out");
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
    const auto k = H == kJnLiveH ? k_nano_rmsnorm_concat<kJnLiveH> : k_nano_rmsnorm_concat<0>;
    k<<<dim3(2, (unsigned) T), 256, 0, (cudaStream_t) stream>>>(a, wa, b, wb, out, H, eps, nano_act_f16());
    jn_check("nano_rmsnorm_concat");
}
void nano_token_rmsnorm_concat(const void* table, const int32_t* tokens, const uint16_t* a, const uint16_t* wa, const uint16_t* b, const uint16_t* wb,
                               uint16_t* out, int T, int H, float eps, void* stream) {
    if (T < 1) return;
    jn_norm_shape(H);
    jn_q8_shape("nano_token_rmsnorm_concat", table, H);
    const auto k = H == kJnLiveH ? k_nano_token_concat<kJnLiveH> : k_nano_token_concat<0>;
    k<<<dim3(2, (unsigned) T), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(table), tokens, a, wa, b, wb, out, H, eps, nano_act_f16());
    jn_check("nano_token_rmsnorm_concat");
}
void nano_rmsnorm_two(const uint16_t* in, const uint16_t* wa, uint16_t* out_a, const uint16_t* wb, uint16_t* out_b, int T, int H, float eps, void* stream) {
    jn_norm_shape(H);
    const auto k = H == kJnLiveH ? k_nano_rmsnorm_two<kJnLiveH> : k_nano_rmsnorm_two<0>;
    k<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(in, wa, out_a, wb, out_b, H, eps, nano_act_f16());
    jn_check("nano_rmsnorm_two");
}
void nano_rmsnorm_row(const uint16_t* in, const int32_t* row, const uint16_t* w, uint16_t* out, int H, float eps, void* stream) {
    jn_norm_shape(H);
    const auto k = H == kJnLiveH ? k_nano_rmsnorm_row<kJnLiveH> : k_nano_rmsnorm_row<0>;
    k<<<1, 256, 0, (cudaStream_t) stream>>>(in, row, w, out, H, eps, nano_act_f16());
    jn_check("nano_rmsnorm_row");
}
void nano_add_rmsnorm(uint16_t* x, const uint16_t* y, const uint16_t* w, uint16_t* out, int T, int H, float eps, void* stream) {
    jn_norm_shape(H);
    const auto k = H == kJnLiveH ? (nano_act_f16() ? k_nano_add_rmsnorm<kJnLiveH, true> : k_nano_add_rmsnorm<kJnLiveH, false>)
                                 : (nano_act_f16() ? k_nano_add_rmsnorm<0, true> : k_nano_add_rmsnorm<0, false>);
    k<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(x, y, w, out, H, eps);
    jn_check("nano_add_rmsnorm");
}
void nano_add2_rmsnorm(const uint16_t* x, const uint16_t* y, const uint16_t* z, const int32_t* row, const uint16_t* w, uint16_t* out, int T, int H, float eps, void* stream, void* act) {
    jn_norm_shape(H);
    if (act != nullptr && (!nano_planes_shape(H, 1) || (row == nullptr && T != 1))) { std::fprintf(stderr, "[nano] FATAL: head activations of %d rows of %d\n", T, H); std::abort(); }
    const bool h16 = nano_act_f16();
    const auto k = act != nullptr ? (h16 ? k_nano_add2_rmsnorm<kJnLiveH, true, true> : k_nano_add2_rmsnorm<kJnLiveH, false, true>)   // (nano_planes_shape's K)
                 : H == kJnLiveH  ? (h16 ? k_nano_add2_rmsnorm<kJnLiveH, true, false> : k_nano_add2_rmsnorm<kJnLiveH, false, false>)
                                  : (h16 ? k_nano_add2_rmsnorm<0, true, false> : k_nano_add2_rmsnorm<0, false, false>);
    k<<<row != nullptr ? 1u : (unsigned) T, 256, 0, (cudaStream_t) stream>>>(x, y, z, row, w, out, H, eps, static_cast<PlanesAct*>(act));
    jn_check("nano_add2_rmsnorm");
}
void nano_select_force(const int32_t* id, const float* prob, int32_t* tok, float* out_p, int32_t* out, const int32_t* force, int j, void* stream) {
    k_nano_select_force<<<1, 1, 0, (cudaStream_t) stream>>>(id, prob, tok, out_p, out, force, j);
    jn_check("nano_select_force");
}

void nano_round_inputs(const strata::kernels::MappedCopy* copies, int n, const int32_t* message, int words, int32_t* list, int32_t* count, int room,
                       void* stream) {
    JnCopies in{};
    int64_t all = words;
    for (int k = 0; k < n && k < 3; ++k) { in.c[k] = copies[k]; all += copies[k].words; }
    if (n > 3 || words < 4 || all > 128) { std::fprintf(stderr, "[nano] FATAL: a round's inputs: %d copies, %lld words\n", n, (long long) all); std::abort(); }
    k_nano_round_inputs<<<1, 128, 0, (cudaStream_t) stream>>>(in, message, words, list, count, room);
    jn_check("nano_round_inputs");
}

void nano_token_streams(const void* rows, float* streams, int T, int H, const int32_t* pos, int32_t* pos_d, void* stream) {
    if (T < 1) return;
    jn_q8_shape("nano_token_streams", rows, H);
    k_nano_token_streams<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(rows), reinterpret_cast<float4*>(streams), H, pos, pos_d);
    jn_check("nano_token_streams");
}

namespace {
struct PickShape { int per_flag, per_block; size_t scratch_row; bool ok; };
PickShape pick_shape(int n) {
    constexpr int F = strata::kernels::kNonfiniteBlocks;
    const int per_word = (n + F - 1) / F;                                          // logits_nonfinite_rows' slices ..
    const int per_flag = std::min(kPickBlocks / F, std::max(1, (per_word + 4095) / 4096));   // .. each of so many blocks
    const size_t scratch_row = (size_t) strata::kernels::argmax_rows_scratch_bytes(1);
    return {per_flag, (per_word + per_flag - 1) / per_flag, scratch_row, per_word % per_flag == 0 && scratch_row >= sizeof(PickRow)};
}
}  // namespace

strata::kernels::RowBlockMaxima nano_argmax_finite_maxima(const void* scratch, int n) {
    static_assert(offsetof(PickRow, key) % sizeof(uint64_t) == 0);
    const PickShape s = pick_shape(std::max(n, 1));
    if (scratch == nullptr || n < 1 || !s.ok || s.scratch_row % sizeof(uint64_t) != 0) return {};
    return {reinterpret_cast<const uint64_t*>(static_cast<const uint8_t*>(scratch) + offsetof(PickRow, key)), s.scratch_row / sizeof(uint64_t),
            strata::kernels::kNonfiniteBlocks * s.per_flag, s.per_block};
}

void nano_argmax_finite_rows(const float* logits, int T, int n, uint32_t* flags, void* scratch, int32_t* out, void* stream) {
    if (T < 1 || n < 1) return;
    constexpr int F = strata::kernels::kNonfiniteBlocks;
    const auto [per_flag, per_block, scratch_row, ok] = pick_shape(n);
    if (!ok) {   // the slices are not whole blocks
        strata::kernels::logits_nonfinite_rows(logits, T, n, flags, stream);
        strata::kernels::argmax_rows(logits, T, n, scratch, out, stream);
        return;
    }
    k_nano_argmax_finite_rows<<<dim3((unsigned) (F * per_flag), (unsigned) T), 256, 0, (cudaStream_t) stream>>>(logits, n, per_block, per_flag,
                                                                                                             static_cast<uint8_t*>(scratch), scratch_row, flags, out);
    jn_check("nano_argmax_finite_rows");
}

void nano_finite_rows16(const uint16_t* h, int T, int H, uint32_t* flags, void* stream) {
    if (T < 1) return;
    if (H % 2 != 0 || T > 65535) { std::fprintf(stderr, "[nano] FATAL: nano_finite_rows16: %d rows of %d\n", T, H); std::abort(); }
    k_nano_finite_rows16<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const uint32_t*>(h), H / 2, nano_act_f16() ? 0x7c007c00u : 0x7f807f80u, flags);
    jn_check("nano_finite_rows16");
}

}  // namespace strata::nano::nk
