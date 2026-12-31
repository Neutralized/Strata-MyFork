// tests/nano/nano_select_before.cu - a prompt's selection as it was before nano_dsa_select (0e5918fe6), unchanged: the table of all scores,
// then each row's ordered top-k from it.  What nano_select_parity.cu compares with, and the other tests' prompt rows.
#include "nano_kernels.cuh"
#include "strata/nano/state.hpp"
#include "nano_select_before.hpp"
#include "../../src/kernels/cuda/lane_ops.cuh"

#include <cmath>

#pragma clang fp contract(fast) reciprocal(on)

namespace strata::nano::nk {
namespace lanes = strata::kernels::lanes;
extern int g_dsa_v2;   // nano_dsa.cu

namespace {
typedef short nd_s8 __attribute__((ext_vector_type(8)));
typedef float nd_f8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float nd_bf(__nv_bfloat16 x) {
    uint16_t r;
    __builtin_memcpy(&r, &x, 2);
    return __uint_as_float((uint32_t) r << 16);
}
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
typedef _Float16 nd_h8 __attribute__((ext_vector_type(8)));
typedef float nd_f4 __attribute__((ext_vector_type(4)));
template <bool F16>
__device__ __forceinline__ nd_f8 nd_mm(nd_s8 a, nd_s8 b, nd_f8 c) {
    if constexpr (F16) return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12((nd_h8) a, (nd_h8) b, c);
    else return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
#endif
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
constexpr int64_t kSideBytes = (int64_t) 24 << 20;   // below it the keys stay in the cache of either card (32 / 64 MB)
constexpr int kOnceRows = 131072;   // prompt rows: shorter ones are not faster read once (many blocks a card, 40 KB of local memory each)

// ---- indexer scores: score[t][j] = sum_h w[t][h] * relu(q[t][h] . k[j]) (k_dsa_indexer_scores_vec's formula and head order).
// One wave = 16 queries x a run of keys, 16 at a time: the queries' four heads stay in registers, each key is read once per 16
// queries (the per-query kernel read the whole key cache for every query).  The dot's 8 k-steps are summed as blocks of 16 products,
// then the 8 parts pairwise.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
struct NdQueries {   // one lane's part of 16 query rows: the four heads' A fragments; the rows' weights are in local memory (registers)
    nd_s8 a[4][8];
    const float4* w;   // the wave's [4 heads][16 rows]
};
template <bool F16>
__device__ __forceinline__ void nd_load_queries(NdQueries& Q, const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, int rows, int lane, float w_scale,
                                               float4* w) {   // w: 256 bytes of local memory of this wave
    const int n = lane & 15, hh = lane >> 4;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const __nv_bfloat16* q = q_idx + ((int64_t) min(n, rows - 1) * 4 + h) * 128 + 8 * hh;
#pragma unroll
        for (int k = 0; k < 8; ++k) Q.a[h][k] = *reinterpret_cast<const nd_s8*>(q + k * 16);
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {   // lane: head lane / 8 (of heads 0 .. 3), rows lane % 8 and 8 on
        const int r = (lane & 7) + 8 * p, h = lane >> 3;
        reinterpret_cast<float*>(w)[h * 16 + r] = nd_kvf<F16>(w_idx[(int64_t) min(r, rows - 1) * 4 + h]) * w_scale;
    }
    __syncwarp();
    Q.w = w;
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
        const float4 w0 = Q.w[h * 4 + 2 * (lane >> 4)], w1 = Q.w[h * 4 + 2 * (lane >> 4) + 1];
        const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) tot[i] = fmaf(w[i], fmaxf(0.0f, d[0][i]), tot[i]);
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
    __shared__ __align__(16) float4 s_w[4][16];
    NdQueries Q;
    nd_load_queries<F16>(Q, q_idx + (int64_t) t0 * 512, w_idx + (int64_t) t0 * 4, rows, lane, w_scale, s_w[threadIdx.x >> 5]);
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
    // a histogram over every `skip`-th group of four keys of the row; bin(key): `bins` or more leaves the key out
    auto fill_by = [&](int bins, int skip, auto bin) {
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
                for (int i = 0; i < 4; ++i) {
                    const uint32_t b = bin(k[i]);
                    if (j + i < kv && b < (uint32_t) bins) __atomic_fetch_add(&hist[b], 1u, __ATOMIC_RELAXED);
                }
            }
        }
        lanes::lds_barrier();
    };
    // the keys with (key & mask) == pref by the bits from `shift` on
    auto fill = [&](int bins, int shift, uint32_t mask, uint32_t pref, int skip) {
        fill_by(bins, skip, [=](uint32_t k) { return (k & mask) == pref ? (k >> shift) & (uint32_t) (bins - 1) : ~0u; });
    };
    uint32_t at = 0;
    if constexpr (ONCE) {
        // One read of a long row instead of five (they are what a row costs: the card's memory bandwidth).  A histogram of one key
        // group in 8, 64 bins an octave from 2^-16 to 2^16, gives a bound with about topk * 4 / 3 + 256 keys above it, the bin taken as
        // evenly filled; where it is not that simple (the bound in an end bin, or most of the sample in one) two histograms by the key's
        // bits do.  One pass collects the keys above, in order within each group of 128 positions; the exact threshold, the counts and
        // the output then come from local memory.  Too many or too few keys above the bound: the passes below, over all keys.  Either
        // way the same rows, bit for bit.
        constexpr int CAP = 4096, GMAX = 4096;
        __shared__ uint32_t c_key[CAP], c_n;
        __shared__ uint16_t g_off[GMAX];
        __shared__ uint8_t c_idx[CAP], g_cnt[GMAX];
        const int groups = (kv + 127) / 128, gw = (groups + NW - 1) / NW, g0 = wave * gw, g1 = min(groups, g0 + gw);
        if (kv > 6 * topk && groups <= GMAX) {
            constexpr uint32_t BASE = (0x80000000u | (127u - 16u) << 23) >> 17;   // the key of 2^-16
            const uint32_t want = (uint32_t) (topk / 8 + topk / 24 + 32);
            uint32_t lo = 0;
            fill_by(2048, 8, [](uint32_t k) { return min(max(k >> 17, BASE) - BASE, 2047u); });
            const uint32_t r0 = find(2048, want, at), in_bin = hist[at];
            if (r0 != 0 && at != 0 && at != 2047 && in_bin <= want) {
                lo = ((BASE + at) << 17) + (uint32_t) ((float) (in_bin - r0) / (float) in_bin * 131072.0f);
            } else {
                lanes::lds_barrier();   // every thread has read hist[at]
                fill(2048, 21, 0u, 0u, 8);
                const uint32_t r1 = find(2048, want, at);
                if (r1 != 0) {
                    lo = at << 21;
                    fill(2048, 10, ~0u << 21, lo, 8);
                    find(2048, r1, at);
                    lo |= at << 10;
                }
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
}  // namespace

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

void nano_dsa_topk_rows(const float* scores, int stride, int32_t* out, int pos_start, int T, int topk, cudaStream_t st) {
    if ((g_dsa_v2 & 8) && pos_start + T > kOnceRows) k_nano_topk_rows<8, 4, true><<<T, 256, 0, st>>>(scores, stride, out, pos_start, topk, nullptr);
    else if (g_dsa_v2 & 2) k_nano_topk_rows<8, 4, false><<<T, 256, 0, st>>>(scores, stride, out, pos_start, topk, nullptr);
    else k_nano_topk_rows<8, 1, false><<<T, 256, 0, st>>>(scores, stride, out, pos_start, topk, nullptr);
}
}  // namespace strata::nano::nk
