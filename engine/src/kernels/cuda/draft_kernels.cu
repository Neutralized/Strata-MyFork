// src/kernels/cuda/draft_kernels.cu - see include/strata/kernels/draft_kernels.hpp.
#include "strata/kernels/draft_kernels.hpp"

#include "strata/core/geometry.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "q8_rows.cuh"

namespace strata::kernels {
#if !defined(STRATA_NANO)
namespace {
using namespace q8;
constexpr int N = (int) strata::core::kCompiledGeometry.n_embd, KU = (int) strata::core::kCompiledGeometry.n_expert_used, HC = 4;
constexpr int IT = 256, LOADS = (HC * N / 4 + IT - 1) / IT;   // draft_inputs: threads of a block, 16-byte loads of one for the widest row
constexpr int WAVES = 4;

template <typename T>
__device__ __forceinline__ float4 load4(const T* p, int64_t i) { return ((const float4*) p)[i]; }

/// the sum over a block's waves of `v` (each lane's part), in every thread
template <int NW>
__device__ __forceinline__ float block_sum(float v, float* s) {
    v = lanes::lane_sum(v);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
    lanes::lds_barrier();
    float t = s[0];
#pragma unroll
    for (int w = 1; w < NW; ++w) t += s[w];
    lanes::lds_barrier();   // (s is used again)
    return t;
}
template <int NW>
__device__ __forceinline__ uint64_t block_max(uint64_t v, uint64_t* s) {
    v = lanes::lane_max(v);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
    lanes::lds_barrier();
    uint64_t t = s[0];
#pragma unroll
    for (int w = 1; w < NW; ++w) t = s[w] > t ? s[w] : t;
    lanes::lds_barrier();
    return t;
}

// grid (1 + groups, T): block 0 the token's embedding, the others its hidden streams
__global__ void __launch_bounds__(IT) draft_inputs_kernel(const DraftInputs a, float eps) {
    __shared__ float part[IT / 32];
    const int t = blockIdx.y, g = (int) blockIdx.x - 1, th = threadIdx.x;
    const int cols = g < 0 ? N : HC * N / ((int) gridDim.x - 1), n4 = cols / 4, off4 = g < 0 ? 0 : g * n4;
    const float* const x = g < 0 ? a.emb + (size_t) t * N : a.hidden + (size_t) t * HC * N;
    float4 v[LOADS];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < LOADS; ++k) {
        const int i = th + k * IT;
        v[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i >= n4) continue;
        if (g < 0 && a.table != nullptr) {
            const uint2 w = ((const uint2*) (a.table + (size_t) a.tok[t] * N))[i];
            v[k] = make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u), __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u));
        } else v[k] = load4(x, off4 + i);
    }
#pragma unroll
    for (int k = 0; k < LOADS; ++k) ss = fmaf(v[k].x, v[k].x, fmaf(v[k].y, v[k].y, fmaf(v[k].z, v[k].z, fmaf(v[k].w, v[k].w, ss))));
    const float scale = rsqrtf(block_sum<IT / 32>(ss, part) / (float) cols + eps);
    const float* const gamma = g < 0 ? a.emb_gamma : a.hidden_gamma;
    float4* const out = (float4*) (g < 0 ? a.emb_out + (size_t) t * N : a.hidden_out + (size_t) t * HC * N);
#pragma unroll
    for (int k = 0; k < LOADS; ++k) {
        const int i = th + k * IT;
        if (i >= n4) break;
        const float4 w = load4(gamma, off4 + i);
        out[off4 + i] = make_float4(scale * v[k].x * w.x, scale * v[k].y * w.y, scale * v[k].z * w.z, scale * v[k].w * w.w);
    }
    if (g < 0 && t == 0)
        for (int c = 0; c < a.n_copies; ++c)
            for (int64_t i = th; i < a.copies[c].words; i += IT)
                lanes::global_mem((int32_t*) a.copies[c].dst)[i] = lanes::global_mem((const volatile int32_t*) a.copies[c].src)[i];
}

// a wave: R output rows of both matrices, for the 4 streams of a token
template <int R>
__global__ void __launch_bounds__(WAVES * 32) draft_input_products_kernel(const uint8_t* wh, const uint8_t* we, const float* __restrict__ hidden,
                                                                          const float* __restrict__ emb, float* __restrict__ out, int T) {
    constexpr size_t ROW = (size_t) N / 32 * BLOCK;
    constexpr int P = lanes::pow2_ceil(HC * R), SH = lanes::tshift<P>();
    const int lane = threadIdx.x & 31, r0 = (blockIdx.x * WAVES + (threadIdx.x >> 5)) * R;
    Weights rh[R], re[R];
#pragma unroll
    for (int r = 0; r < R; ++r) { rh[r] = (Weights) wh + (size_t) (r0 + r) * ROW; re[r] = (Weights) we + (size_t) (r0 + r) * ROW; }
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const float* xh[HC];
#pragma unroll
        for (int s = 0; s < HC; ++s) xh[s] = hidden + ((size_t) t * HC + s) * N;
        const float* xe[1] = {emb + (size_t) t * N};
        float ah[HC * R] = {}, ae[R] = {}, v[P] = {};
        add_blocks<N / 32, 32, HC, R>(rh, xh, lane, ah);
        add_blocks<N / 32, 32, 1, R>(re, xe, lane, ae);
#pragma unroll
        for (int j = 0; j < HC * R; ++j) v[j] = ah[j] + ae[j % R];
        const float s = lanes::tsum<P>(v, lane);
        const int j = lane >> SH;   // value j = row j % R of stream j / R
        if ((lane & ((1 << SH) - 1)) == 0 && j < HC * R) out[((size_t) t * HC + j / R) * N + r0 + j % R] = s;
    }
}

__global__ void __launch_bounds__(128) draft_combine_kernel(const float4* __restrict__ parts, const float* __restrict__ weights,
                                                            const float* __restrict__ gate, float4* __restrict__ out) {
    const int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= N / 4) return;
    float w[KU + 1];
#pragma unroll
    for (int k = 0; k < KU; ++k) w[k] = weights[k];
    w[KU] = 1.0f / (1.0f + __expf(-*gate));
    float4 p[KU + 1];
#pragma unroll
    for (int k = 0; k <= KU; ++k) p[k] = parts[k * (N / 4) + i];
    float4 s = make_float4(p[0].x * w[0], p[0].y * w[0], p[0].z * w[0], p[0].w * w[0]);
#pragma unroll
    for (int k = 1; k <= KU; ++k) {
        s.x = fmaf(p[k].x, w[k], s.x);
        s.y = fmaf(p[k].y, w[k], s.y);
        s.z = fmaf(p[k].z, w[k], s.z);
        s.w = fmaf(p[k].w, w[k], s.w);
    }
    out[i] = s;
}

constexpr int PT = 256, PB = 256;   // draft_pick: threads of a block, blocks at most
struct PickScratch {
    unsigned counter, pad[3];
    uint64_t key[PB];   // a block's largest logit and its index
    float sum[PB];      // sum of exp(l - the block's largest)
};
// a logit's place in the order and, below it, its index: the largest key is the largest logit, of equals the one with the lower index
__device__ __forceinline__ uint64_t pick_key(float l, int i) {
    return l > -INFINITY ? ((uint64_t) lanes::order_key(l) << 32) | (uint32_t) ~i : 0ull;
}
__device__ __forceinline__ float key_value(uint64_t k) {
    const uint32_t u = (uint32_t) (k >> 32);
    return __uint_as_float(u & 0x80000000u ? u ^ 0x80000000u : ~u);
}
// Each block reads its logits once for their maximum and once for the sum of their exponentials below it; the last block to finish brings the
// sums to the common maximum: sum of exp(l - m) = sum over blocks of exp(m_b - m) * sum_b.  A NaN stays in the sum: the probability is then 0.
__global__ void __launch_bounds__(PT) draft_pick_kernel(const DraftPick a, int per_block) {
    __shared__ uint64_t keys[PT / 32];
    __shared__ float sums[PT / 32];
    __shared__ int last;
    const int b = blockIdx.x, nb = gridDim.x, th = threadIdx.x, lo = b * per_block, hi = min(a.n, lo + per_block);
    for (int64_t i = (int64_t) b * PT + th; i < a.R_words / 4; i += (int64_t) nb * PT) ((float4*) a.R_next)[i] = load4(a.R, i);
    uint64_t key = 0;
    for (int v = lo + 4 * th; v < hi; v += 4 * PT) {
        if (v + 4 <= hi) {
            const float4 l = load4(a.logits, v / 4);
            const uint64_t k0 = pick_key(l.x, v), k1 = pick_key(l.y, v + 1), k2 = pick_key(l.z, v + 2), k3 = pick_key(l.w, v + 3);
            const uint64_t m0 = k0 > k1 ? k0 : k1, m1 = k2 > k3 ? k2 : k3, m = m0 > m1 ? m0 : m1;
            key = m > key ? m : key;
        } else
            for (int e = v; e < hi; ++e) { const uint64_t k = pick_key(a.logits[e], e); key = k > key ? k : key; }
    }
    key = block_max<PT / 32>(key, keys);
    float s = 0.0f;
    const float m = key != 0 ? key_value(key) : 0.0f;   // nothing above -inf in the block: its sum is 0, or NaN
    for (int v = lo + 4 * th; v < hi; v += 4 * PT) {
        if (v + 4 <= hi) {
            const float4 l = load4(a.logits, v / 4);
            s += (__expf(l.x - m) + __expf(l.y - m)) + (__expf(l.z - m) + __expf(l.w - m));
        } else
            for (int e = v; e < hi; ++e) s += __expf(a.logits[e] - m);
    }
    s = block_sum<PT / 32>(s, sums);
    PickScratch* const w = (PickScratch*) a.scratch;
    if (th == 0) {
        w->key[b] = key;
        w->sum[b] = s;
        __threadfence();
        last = atomicAdd(&w->counter, 1u) == (unsigned) nb - 1u;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const uint64_t mine = th < nb ? ((const volatile uint64_t*) w->key)[th] : 0ull;
    const float part = th < nb ? ((const volatile float*) w->sum)[th] : 0.0f;
    key = block_max<PT / 32>(mine, keys);
    const float total = block_sum<PT / 32>(mine != 0 ? __expf(key_value(mine) - key_value(key)) * part : part, sums);
    if (th != 0) return;
    w->counter = 0;
    const int i = key != 0 ? (int) ~(uint32_t) key : 0;   // nothing above -inf: the first
    const int32_t tok = a.table != nullptr ? a.table[i] : i;
    const int32_t f = a.force != nullptr ? lanes::global_mem((const volatile int32_t*) a.force)[a.j] : -1;
    *a.tok = f >= 0 ? f : tok;
    lanes::global_mem((volatile float*) a.prob)[a.j] = total > 0.0f && total < INFINITY ? 1.0f / total : 0.0f;
    __threadfence_system();
    lanes::global_mem((volatile int32_t*) a.out)[a.j] = tok;
#if defined(__HIPCC__)
    __threadfence_system();   // the host reads the word before the stream ends
#endif
}

void done(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void need(bool ok, const char* what) { if (!ok) throw std::invalid_argument(std::string(what) + ": invalid arguments"); }
template <typename... P>
bool on16(P... p) { return ((p != nullptr && ((uintptr_t) p & 15u) == 0) && ...); }
}  // namespace

bool draft_kernels_ok(int64_t n_embd, int64_t hc, int64_t k) noexcept {
    return n_embd == N && hc == HC && k == KU && strata::core::kCompiledGeometry.hc == HC && N % (WAVES * 32) == 0;
}
void draft_inputs(const DraftInputs& a, int T, float eps, void* stream) {
    need(T >= 1 && a.n_copies >= 0 && a.n_copies <= 2 && (a.table != nullptr ? a.tok != nullptr && ((uintptr_t) a.table & 7u) == 0 : on16(a.emb)) &&
             on16(a.emb_gamma, a.emb_out, a.hidden, a.hidden_gamma, a.hidden_out), "draft_inputs");
    draft_inputs_kernel<<<dim3(1 + (a.per_stream ? HC : 1), (unsigned) T), IT, 0, (cudaStream_t) stream>>>(a, eps);
    done("draft_inputs");
}
void draft_input_products(const void* w_hidden, const void* w_emb, const float* hidden, const float* emb, float* R, int T, void* stream) {
    need(T >= 1 && w_hidden != nullptr && w_emb != nullptr && on16(hidden, emb, R), "draft_input_products");
    draft_input_products_kernel<1><<<N / WAVES, WAVES * 32, 0, (cudaStream_t) stream>>>((const uint8_t*) w_hidden, (const uint8_t*) w_emb, hidden, emb, R, T);
    done("draft_input_products");
}
void draft_combine(const float* parts, const float* weights, const float* gate, float* out, void* stream) {
    need(on16(parts, out) && weights != nullptr && gate != nullptr, "draft_combine");
    draft_combine_kernel<<<(N / 4 + 127) / 128, 128, 0, (cudaStream_t) stream>>>((const float4*) parts, weights, gate, (float4*) out);
    done("draft_combine");
}
uint64_t draft_pick_scratch_bytes() { return sizeof(PickScratch); }
void draft_pick(const DraftPick& a, void* stream) {
    need(on16(a.logits, a.R, a.R_next, a.scratch) && a.n > 0 && a.R_words >= 0 && a.R_words % 4 == 0 && a.tok != nullptr && a.out != nullptr && a.prob != nullptr, "draft_pick");
    const int per_block = std::max(4 * PT, ((a.n + PB - 1) / PB + 3) & ~3);
    draft_pick_kernel<<<(unsigned) ((a.n + per_block - 1) / per_block), PT, 0, (cudaStream_t) stream>>>(a, per_block);
    done("draft_pick");
}
#else
bool draft_kernels_ok(int64_t, int64_t, int64_t) noexcept { return false; }
namespace { [[noreturn]] void none() { throw std::runtime_error("the drafter's joined kernels are not in this build"); } }
void draft_inputs(const DraftInputs&, int, float, void*) { none(); }
void draft_input_products(const void*, const void*, const float*, const float*, float*, int, void*) { none(); }
void draft_combine(const float*, const float*, const float*, float*, void*) { none(); }
uint64_t draft_pick_scratch_bytes() { return 0; }
void draft_pick(const DraftPick&, void*) { none(); }
#endif
}  // namespace strata::kernels
