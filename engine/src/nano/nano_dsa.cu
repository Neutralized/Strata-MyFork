// src/nano/nano_dsa.cu - the DSA mixer's prompt kernels on gfx12 (RDNA4) matrix cores: indexer scores, ordered top-k over
// many rows, sparse attention.  Prompt rows only (T > 8, host position); decode windows keep nano_kernels.cu's kernels.
//
// Precision: bf16 operands enter the matrix cores exactly and every sum is FP32.  Against nano_kernels.cu's kernels only
// the order of the additions differs; tests/nano/nano_parity ("dsa" mode) measures both against a double sum.
// Fragments of v_wmma_f32_16x16x16_bf16 (wave32; qsa_prompt_attn.cu S6): lane l of A holds A[l % 16][(l / 16) * 8 + i],
// of B B[(l / 16) * 8 + i][l % 16], of C / D D[(l / 16) * 8 + i][l % 16], i = 0..7.
#include "nano_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#pragma clang fp contract(fast) reciprocal(on)

namespace strata::nano::nk {

namespace {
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
__device__ __forceinline__ uint32_t nd_key(float f) {   // nano_kernels.cu float_to_ordered_u32
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
}  // namespace

static int g_dsa_set = -1;
void nano_dsa_wmma_set(int on) { g_dsa_set = on; }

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

// ---- indexer scores: score[t][j] = sum_h w[t][h] * relu(q[t][h] . k[j]) (k_dsa_indexer_scores_vec's formula and head order).
// One wave = 16 queries x a run of keys, 16 at a time: the queries' four heads stay in registers, each key is read once per 16
// queries (the per-query kernel read the whole key cache for every query).  The dot's 8 k-steps are summed as blocks of 16 products,
// then the 8 parts pairwise.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
struct NdQueries {   // one lane's part of 16 query rows: the four heads' A fragments, and the weights of the 8 rows whose sums it gets
    nd_s8 a[4][8];
    float w[4][8];
};
__device__ __forceinline__ void nd_load_queries(NdQueries& Q, const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, int rows, int lane, float w_scale) {
    const int n = lane & 15, hh = lane >> 4;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const __nv_bfloat16* q = q_idx + ((int64_t) min(n, rows - 1) * 4 + h) * 128 + 8 * hh;
#pragma unroll
        for (int k = 0; k < 8; ++k) Q.a[h][k] = *reinterpret_cast<const nd_s8*>(q + k * 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) Q.w[h][i] = nd_bf(w_idx[(int64_t) min(8 * hh + i, rows - 1) * 4 + h]) * w_scale;
    }
}
/// Keys j0 .. j0 + 15 (past `last`: key `last` again, not stored) against the 16 rows: this lane's 8 rows at key j0 + lane % 16.
/// A row's value does not depend on the other rows, so prompt rows and decode windows of any width score alike, bit for bit.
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
            nd_f8 a = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(Q.a[h][k], kb[k], z);
            a += __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(Q.a[h][k + 1], kb[k + 1], z);
            nd_f8 b = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(Q.a[h][k + 2], kb[k + 2], z);
            b += __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(Q.a[h][k + 3], kb[k + 3], z);
            d[s] = a + b;
        }
        d[0] += d[1];
#pragma unroll
        for (int i = 0; i < 8; ++i) tot[i] = fmaf(Q.w[h][i], fmaxf(0.0f, d[0][i]), tot[i]);
    }
}
#endif

constexpr int kScRun = 32;   // tiles of 16 keys a wave walks

__global__ void __launch_bounds__(128) k_nano_dsa_scores_wmma(const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx,
                                                              const __nv_bfloat16* __restrict__ idx_k, float* __restrict__ scores,
                                                              int pos_start, int T, int stride, float w_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const int lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int t0 = blockIdx.y * 16, rows = min(16, T - t0);
    const int last = pos_start + t0 + rows - 1;   // the furthest key a query of this tile sees
    const int tile0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * kScRun;
    if (tile0 * 16 > last) return;
    NdQueries Q;
    nd_load_queries(Q, q_idx + (int64_t) t0 * 512, w_idx + (int64_t) t0 * 4, rows, lane, w_scale);
    for (int tl = tile0; tl < tile0 + kScRun; ++tl) {
        if (tl * 16 > last) break;
        const int j = tl * 16 + n;
        float tot[8];
        nd_score_tile(Q, idx_k, tl * 16, last, lane, tot);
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
    k_nano_dsa_scores_wmma<<<g, 128, 0, st>>>(q_idx, w_idx, idx_k, scores, pos_start, T, stride, 1.0f / sqrtf(512.0f));
}

// ---- ordered top-k, one block a row: the exact threshold key by three radix passes (11 + 11 + 10 bits), then every key above it
// and the lowest positions equal to it, in ascending position: k_dsa_radix_topk's output bit for bit, without its serial
// histogram walk and block-wide prefix sums.  `stride` a multiple of 4 (four scores a thread and read).
// pos_d (captured decode windows): the first row's position on the device.  NW waves a block: 8 for prompt rows (many blocks a card),
// 32 for the few rows of a window.
template <int NW>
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
    uint32_t pref = 0, rem = (uint32_t) topk;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int shift = p == 0 ? 21 : p == 1 ? 10 : 0;
        const int bins = p == 2 ? 1024 : 2048;
        const uint32_t mask = p == 0 ? 0u : p == 1 ? ~0u << 21 : ~0u << 10;
        for (int i = tid; i < bins; i += NT) hist[i] = 0;
        __syncthreads();
        for (int j = tid * 4; j < kv; j += NT * 4) {
            const float4 v = *reinterpret_cast<const float4*>(row + j);
            const uint32_t k[4] = {nd_key(v.x), nd_key(v.y), nd_key(v.z), nd_key(v.w)};
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (j + i < kv && (k[i] & mask) == pref)
                    __atomic_fetch_add(&hist[(k[i] >> shift) & (uint32_t) (bins - 1)], 1u, __ATOMIC_RELAXED);
        }
        __syncthreads();
        // the bin holding the rem-th largest key: thread tid owns `per` bins, highest first
        const int per = bins / NT, top = bins - 1 - tid * per;
        uint32_t own = 0;
        for (int i = 0; i < per; ++i) own += hist[top - i];
        uint32_t incl = own;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t x = __shfl_up(incl, o);
            if (lane >= o) incl += x;
        }
        if (lane == 31) s_a[wave] = incl;
        __syncthreads();
        uint32_t before = incl - own;
        for (int i = 0; i < wave; ++i) before += s_a[i];
        if (before < rem && rem <= before + own) {   // one thread
            uint32_t r = rem - before;
            int i = 0;
            while (hist[top - i] < r) r -= hist[top - i++];
            s_prefix = pref | ((uint32_t) (top - i) << shift);
            s_rem = r;
        }
        __syncthreads();
        pref = s_prefix;
        rem = s_rem;
        __syncthreads();
    }
    // wave w owns keys [w * run, (w + 1) * run): count, then write in order
    const int run = (kv + NT * 4 - 1) / (NT * 4) * 128, j0 = wave * run, j1 = min(kv, j0 + run);
    uint32_t gt = 0, eq = 0;
    for (int j = j0 + lane * 4; j < j1; j += 128) {
        const float4 v = *reinterpret_cast<const float4*>(row + j);
        const uint32_t k[4] = {nd_key(v.x), nd_key(v.y), nd_key(v.z), nd_key(v.w)};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            gt += j + i < j1 && k[i] > pref;
            eq += j + i < j1 && k[i] == pref;
        }
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { gt += __shfl_xor(gt, o); eq += __shfl_xor(eq, o); }
    if (lane == 0) { s_a[wave] = gt; s_b[wave] = eq; }
    __syncthreads();
    gt = eq = 0;
    for (int i = 0; i < wave; ++i) { gt += s_a[i]; eq += s_b[i]; }
    for (int b = j0; b < j1; b += 128) {
        const int j = b + lane * 4;
        float4 v = {0.f, 0.f, 0.f, 0.f};
        if (j < j1) v = *reinterpret_cast<const float4*>(row + j);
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
#endif
}

void nano_dsa_topk_rows(const float* scores, int stride, int32_t* out, int pos_start, int T, int topk, cudaStream_t st) {
    k_nano_topk_rows<8><<<T, 256, 0, st>>>(scores, stride, out, pos_start, topk, nullptr);
}

// ---- decode windows (T <= 8, captured graphs, the position on the device): the prompt kernel's arithmetic, so a row scores the same in
// a window of any width and in a prompt.  A fixed number of waves walks the keys up to the window's last position, each key read once
// for all rows: one launch fits every history, and an empty context costs nothing.
constexpr int kDecBlocks = 128;   // x 4 waves; 256 and 512 blocks and loading a tile ahead were not faster on either card

__global__ void __launch_bounds__(128) k_nano_dsa_scores_win(const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx,
                                                             const __nv_bfloat16* __restrict__ idx_k, float* __restrict__ scores,
                                                             const int32_t* __restrict__ pos_d, int T, int stride, float w_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const int lane = threadIdx.x & 31, pos = pos_d[0], last = pos + T - 1;
    int j0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 16;
    if (j0 > last) return;
    NdQueries Q;
    nd_load_queries(Q, q_idx, w_idx, T, lane, w_scale);
    for (; j0 <= last; j0 += kDecBlocks * 4 * 16) {
        float tot[8];
        nd_score_tile(Q, idx_k, j0, last, lane, tot);
        const int j = j0 + (lane & 15);
        if (lane < 16)   // rows 0 .. 7
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (i < T && j <= pos + i) scores[(int64_t) i * stride + j] = tot[i];
    }
#endif
}

bool nano_dsa_window(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k, float* scores, int32_t* out,
                     const int32_t* pos_d, int T, int capacity, int topk, cudaStream_t st, int parts) {
    static const bool off = [] { const char* e = std::getenv("STRATA_NANO_DSA_DECODE"); return e != nullptr && e[0] == '0'; }();
    if (off || T < 1 || T > 8 || capacity % 4 != 0 || !nano_dsa_wmma_on()) return false;
    const float ws = 1.0f / sqrtf(512.0f);
    if (parts & 1) k_nano_dsa_scores_win<<<kDecBlocks, 128, 0, st>>>(q_idx, w_idx, idx_k, scores, pos_d, T, capacity, ws);
    if (parts & 2) k_nano_topk_rows<32><<<T, 1024, 0, st>>>(scores, capacity, out, 0, topk, pos_d);
    if (parts & 4) k_nano_topk_rows<8><<<T, 256, 0, st>>>(scores, capacity, out, 0, topk, pos_d);   // the bench's comparison
    return true;
}

// ---- sparse attention (16 query heads on one K/V head, head_dim 256, bf16 K/V): one block a query, wave w owns dims
// [64 w, 64 w + 64) for q.k and p.v; 32 selected cells at a time (Qwen4's S6 prompt attention, prompt_attn_wmma_body, KVM 0, on
// bf16).  q and K, V enter exactly; p as three bf16 parts (its 24 bits); online softmax and all sums in FP32.
__global__ void __launch_bounds__(128) k_nano_mqa_wmma(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k_cache,
                                                       const __nv_bfloat16* __restrict__ v_cache, const int32_t* __restrict__ sparse, int topk,
                                                       __nv_bfloat16* __restrict__ out, int pos_start, float scale_log2,
                                                       const int32_t* __restrict__ page_table) {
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
    const int qi = blockIdx.x, kv = pos_start + qi + 1;
    q += (size_t) qi * G * HD;
    out += (size_t) qi * G * HD;
    const int32_t* ids = sparse ? sparse + (size_t) qi * topk : nullptr;   // null: every key (kv <= topk)
    const int n = min(topk, kv);   // a row with fewer keys than topk lists them first, then -1
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, col = lane & 15, half = lane >> 4, dim0 = wave * 64;
    if (t < G) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    nd_s8 qa[4];
    nd_f8 acc[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        qa[k] = *reinterpret_cast<const nd_s8*>(q + (size_t) col * HD + dim0 + k * 16 + 8 * half);
        acc[k] = nd_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
    __syncthreads();
    for (int c0 = 0; c0 < n; c0 += WCH) {
        int row = c0 + lane < n ? (ids ? ids[c0 + lane] : c0 + lane) : -1;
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
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int rr = __shfl(row, nt * 16 + col);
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
                for (int k = 0; k < 4; ++k) sc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(qa[k], kx[nt][k], sc);
#pragma unroll
                for (int i = 0; i < 8; ++i) S.part[wave][half * 8 + i][nt * 16 + col] = sc[i];
            }
        }
        __syncthreads();
        {   // online softmax: head t / 8, 4 cells a thread
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.valid[c] ? ((S.part[0][r][c] + S.part[1][r][c]) + (S.part[2][r][c] + S.part[3][r][c])) * scale_log2 : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o));
            const float m_old = S.mrow[r], m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor(sum, o);
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        {   // p.v over this wave's 64 dims
            nd_f8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = nd_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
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
                    tmp[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(al, b, tmp[j]);
                    tmp[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(am, b, tmp[j]);
                    tmp[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, b, tmp[j]);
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
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float l = S.lsum[half * 8 + i], inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t o = nd_bf_bits(acc[j][i] * inv);
            __builtin_memcpy(&out[(size_t) (half * 8 + i) * HD + dim0 + j * 16 + col], &o, 2);
        }
    }
#endif
}

void nano_mqa_wmma(const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const int32_t* sparse, int topk,
                   __nv_bfloat16* out, int pos_start, int T, cudaStream_t st, const int32_t* page_table) {
    k_nano_mqa_wmma<<<T, 128, 0, st>>>(q, k_cache, v_cache, sparse, topk, out, pos_start, (1.0f / 16.0f) * 1.4426950408889634f,
                                       page_table);
}

// ---- STRATA_NANO_DSA_CHECK=1 (test only): two selections a (scores `scores`) and b of the same rows, both in ascending position.
// Per row: [0] keys of `a` that `b` misses, [1] the largest distance of a differing key's score from a's threshold and [2] the
// largest error of those scores against a double sum, both relative to the threshold, [3] 1 if b's keys have the larger exact sum.
__global__ void k_nano_topk_diff(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ k,
                                 const float* __restrict__ scores, int stride, const int32_t* __restrict__ a, const int32_t* __restrict__ b,
                                 int pos_start, int topk, float* __restrict__ res) {
    const int t = blockIdx.x;
    if (threadIdx.x != 0) return;
    const float* s = scores + (int64_t) t * stride;
    a += (int64_t) t * topk;
    b += (int64_t) t * topk;
    auto exact = [&](int j) {
        double tot = 0;
        for (int h = 0; h < 4; ++h) {
            double d = 0;
            for (int i = 0; i < 128; ++i) d += (double) nd_bf(q[((int64_t) t * 4 + h) * 128 + i]) * (double) nd_bf(k[(int64_t) j * 128 + i]);
            if (d > 0) tot += (double) nd_bf(w[(int64_t) t * 4 + h]) * d;
        }
        return tot * 0.04419417382415922;   // 1 / sqrt(512)
    };
    double miss = 0, gap = 0, err = 0, sum = 0;
    float th = INFINITY;
    const int n = min(topk, pos_start + t + 1);
    for (int i = 0; i < n; ++i) th = fminf(th, s[a[i]]);
    for (int i = 0, j = 0; i < n || j < n;) {
        if (i < n && j < n && a[i] == b[j]) { ++i; ++j; continue; }
        const bool ta = j >= n || (i < n && a[i] < b[j]);
        const int key = ta ? a[i] : b[j];
        const double x = exact(key);
        gap = fmax(gap, fabs((double) s[key] - th));
        err = fmax(err, fabs((double) s[key] - x));
        sum += ta ? -x : x;
        if (ta) { miss += 1; ++i; } else ++j;
    }
    const double den = fmax(fabs((double) th), 1e-30);
    res[4 * t] = (float) miss;
    res[4 * t + 1] = (float) (gap / den);
    res[4 * t + 2] = (float) (err / den);
    res[4 * t + 3] = miss > 0 && sum >= 0 ? 1.0f : 0.0f;
}
void nano_dsa_topk_diff(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k, const float* scores, int stride,
                        const int32_t* a, const int32_t* b, int pos_start, int T, int topk, float* res, cudaStream_t st) {
    k_nano_topk_diff<<<T, 32, 0, st>>>(q_idx, w_idx, idx_k, scores, stride, a, b, pos_start, topk, res);
}

}  // namespace strata::nano::nk
