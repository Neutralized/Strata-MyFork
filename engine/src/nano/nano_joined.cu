// nano_joined.cu - NemoChonk-Nano: launches that follow each other joined into one (nano_joined.hpp).  Each value is computed with the
// operations of the kernel it had before, in their order (nano_kernels.cu, verify_kernels.cu, iq_kernels.cu, named at each kernel), and
// a 16-bit row between two steps is rounded as if it had been stored: the same bits.  tests/nano/nano_step3b_launches.cu compares them.
#include "nano_kernels.cuh"
#include "nano_joined.hpp"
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

__global__ void __launch_bounds__(256) k_nano_wide_write_read2(float* __restrict__ streams, const void* __restrict__ u, const void* __restrict__ extra,
    bool u32, const float* __restrict__ write, const float* __restrict__ mix, const float* __restrict__ read_a, const uint2* __restrict__ norm_a,
    uint2* __restrict__ out_a, const float* __restrict__ read_b, const uint2* __restrict__ norm_b, uint2* __restrict__ out_b, int H, float eps, unsigned mid) {
    const int t = blockIdx.x, tid = threadIdx.x, H4 = H >> 2;
    __shared__ float s_warp[2][9];
    float wf[3], rf[3], fa[3], fb[3];
#pragma unroll
    for (int r = 0; r < 3; ++r) { wf[r] = write[r]; rf[r] = mix[r]; fa[r] = read_a[r]; fb[r] = read_b[r]; }
    uint2 wa[6], wb[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int i = tid + k * 256;
        wa[k] = (i < H4) ? norm_a[i] : make_uint2(0u, 0u);
        wb[k] = (i < H4) ? norm_b[i] : make_uint2(0u, 0u);
    }
    float4* st = reinterpret_cast<float4*>(streams + (int64_t) t * 3 * H);
    float4 xa[6], xb[6];
    float sum[2] = {0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int i = tid + k * 256;
        if (i < H4) {
            float4 v = jn_update4(u, (int64_t) t * H4 + i, u32);
            if (extra != nullptr) {
                const float4 e = jn_update4(extra, (int64_t) t * H4 + i, u32);
                v.x += e.x; v.y += e.y; v.z += e.z; v.w += e.w;
            }
            float4 s[3];
#pragma unroll
            for (int r = 0; r < 3; ++r) s[r] = st[(int64_t) r * H4 + i];
#pragma unroll
            for (int r = 0; r < 3; ++r) {   // the streams' new values: stored, and read on as stored
                s[r].x = fmaf(s[r].x, rf[r], wf[r] * v.x);
                s[r].y = fmaf(s[r].y, rf[r], wf[r] * v.y);
                s[r].z = fmaf(s[r].z, rf[r], wf[r] * v.z);
                s[r].w = fmaf(s[r].w, rf[r], wf[r] * v.w);
                st[(int64_t) r * H4 + i] = s[r];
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

// ---- k_rmsnorm_tmpl<bf16>, a row a block, its values read once; H at most 256 * kNormK
constexpr int kNormK = 12;
__device__ __forceinline__ float jn_rms_row(const uint16_t* row, int H, float eps, bool h16, float (&x)[kNormK]) {   // the row's 1 / rms, x: this thread's values
    __shared__ float s_warp[9];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    uint16_t raw[kNormK];
#pragma unroll
    for (int k = 0; k < kNormK; ++k) if (tid + k * 256 < H) raw[k] = row[tid + k * 256];
    float sumsq = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormK; ++k) if (tid + k * 256 < H) { x[k] = jn_ld(raw[k], h16); sumsq = fmaf(x[k], x[k], sumsq); }
    sumsq = lanes::lane_sum(sumsq);
    if (lane == 0) s_warp[wid] = sumsq;
    lanes::lds_barrier();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = lanes::lane_sum(tot);
    if (tid == 0) s_warp[8] = rsqrtf(tot / (float) H + eps);
    lanes::lds_barrier();
    return s_warp[8];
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
void jn_norm_shape(int H) {
    if (H < 1 || H > 256 * kNormK) { std::fprintf(stderr, "[nano] FATAL: a joined norm of %d values\n", H); std::abort(); }
}

// ---- iq_kernels.cu dq_q8_0 (blocks of an fp16 scale and 32 int8), then the row in 16 bits; four values a thread
__global__ void __launch_bounds__(256) k_nano_embed_rows16(const uint8_t* __restrict__ table, size_t row_bytes, const int32_t* __restrict__ tokens, int H,
                                                           uint2* __restrict__ out, bool h16) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i >= H / 4) return;
    const uint8_t* b = table + (size_t) tokens[t] * row_bytes + (size_t) (i >> 3) * 34;
    float d = __half2float(*reinterpret_cast<const __half*>(b));
#if STRATA_LANE_OPS_AMD && defined(__HIP_DEVICE_COMPILE__)
    __asm__("" : "+v"(d));   // the scale as its own conversion: v_fma_mix, which the product may become, takes an fp16 denormal as 0
#endif
    const int v = *reinterpret_cast<const int*>(b + 2 + (i & 7) * 4);
    const float q0 = (float) ((v << 24) >> 24), q1 = (float) ((v << 16) >> 24), q2 = (float) ((v << 8) >> 24), q3 = (float) (v >> 24);
    out[(int64_t) t * (H / 4) + i] = make_uint2(jn_st2(q0 * d, q1 * d, h16), jn_st2(q2 * d, q3 * d, h16));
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
    k_nano_wide_write_read2<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(streams, u, extra, u32, write, mix, read_a, reinterpret_cast<const uint2*>(norm_a),
        reinterpret_cast<uint2*>(out_a), read_b, reinterpret_cast<const uint2*>(norm_b), reinterpret_cast<uint2*>(out_b), H, eps, mid);
    jn_check("nano_wide_write_read2");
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

void nano_embed_rows16(const void* table, size_t row_bytes, const int32_t* tokens, int T, int H, uint16_t* out, void* stream) {
    if (T < 1) return;
    if (H % 32 != 0 || T > 65535) { std::fprintf(stderr, "[nano] FATAL: nano_embed_rows16: %d rows of %d\n", T, H); std::abort(); }
    k_nano_embed_rows16<<<dim3((unsigned) ((H / 4 + 255) / 256), (unsigned) T), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(table), row_bytes, tokens,
                                                                                                               H, reinterpret_cast<uint2*>(out), nano_act_f16());
    jn_check("nano_embed_rows16");
}

void nano_argmax_finite_rows(const float* logits, int T, int n, uint32_t* flags, void* scratch, int32_t* out, void* stream) {
    if (T < 1 || n < 1) return;
    constexpr int F = strata::kernels::kNonfiniteBlocks;
    const int per_word = (n + F - 1) / F;                                          // logits_nonfinite_rows' slices ..
    const int per_flag = std::min(kPickBlocks / F, std::max(1, (per_word + 4095) / 4096));   // .. each of so many blocks
    const int per_block = (per_word + per_flag - 1) / per_flag;
    const size_t scratch_row = (size_t) strata::kernels::argmax_rows_scratch_bytes(1);
    if (per_word % per_flag != 0 || scratch_row < sizeof(PickRow)) {               // the slices are not whole blocks
        strata::kernels::logits_nonfinite_rows(logits, T, n, flags, stream);
        strata::kernels::argmax_rows(logits, T, n, scratch, out, stream);
        return;
    }
    k_nano_argmax_finite_rows<<<dim3((unsigned) (F * per_flag), (unsigned) T), 256, 0, (cudaStream_t) stream>>>(logits, n, per_block, per_flag,
                                                                                                             static_cast<uint8_t*>(scratch), scratch_row, flags, out);
    jn_check("nano_argmax_finite_rows");
}

}  // namespace strata::nano::nk
