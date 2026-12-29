// src/nano/nano_dsa.cu - the DSA mixer's prompt kernels on gfx12 (RDNA4) matrix cores: the selection (indexer scores and
// each row's ordered top-k), sparse attention.  Prompt rows only (T > 8, host position); decode windows keep nano_kernels.cu's kernels.
//
// Precision: bf16 operands enter the matrix cores exactly and every sum is FP32.  Against nano_kernels.cu's kernels only
// the order of the additions differs; tests/nano/nano_parity ("dsa" mode) measures both against a double sum.
// Fragments of v_wmma_f32_16x16x16_bf16 (wave32; qsa_prompt_attn.cu S6): lane l of A holds A[l % 16][(l / 16) * 8 + i],
// of B B[(l / 16) * 8 + i][l % 16], of C / D D[(l / 16) * 8 + i][l % 16], i = 0..7.
#include "nano_kernels.cuh"
#include "strata/nano/f32_mid.hpp"
#include "strata/nano/prompt_layout.hpp"
#include "strata/nano/state.hpp"
#include "../kernels/cuda/lane_ops.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <type_traits>
#include <cstdlib>
#include <cstring>

#pragma clang fp contract(fast) reciprocal(on)

namespace strata::nano::nk {
namespace lanes = strata::kernels::lanes;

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
// The two 16-bit formats of the attention's K/V side (nano_kv_f16).  Both matrix instructions take 16 x 16 x 16 values and sum in F32.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
typedef _Float16 nd_h8 __attribute__((ext_vector_type(8)));
typedef float nd_f4 __attribute__((ext_vector_type(4)));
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
}  // namespace

static int g_dsa_set = -1;
void nano_dsa_wmma_set(int on) { g_dsa_set = on; }
// STRATA_NANO_DSA_V2: the selection's faster loops, a bit each, all with the same bits as what they replace (0: none, unset: all).
// 1: a window of up to 4 rows scores a key tile in 8 matrix products instead of 32; 2: the top-k passes keep 4 reads in flight;
// 8: a long row is read about once, not five times.  (4: only the prompt's selection before nano_dsa_select, kept in tests/nano/nano_select_before.cu.)
int g_dsa_v2 = [] { const char* e = std::getenv("STRATA_NANO_DSA_V2"); return e == nullptr || e[0] == 0 ? 15 : std::atoi(e); }();
void nano_dsa_v2_set(int bits) { g_dsa_v2 = bits; }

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
/// 16 keys, `key` the one of lanes n and n + 16, against the 16 rows: this lane's 8 rows at its key.
/// A row's value does not depend on the other rows, so prompt rows and decode windows of any width score alike, bit for bit.
template <bool F16>
__device__ __forceinline__ void nd_score_tile(const NdQueries& Q, const __nv_bfloat16* idx_k, int key, int lane, float* tot) {
    const __nv_bfloat16* kp = idx_k + (int64_t) key * 128 + 8 * (lane >> 4);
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

// ---- a prompt's selection (nano_dsa_select): each row's `topk` best positions, ascending.  A key's place in a row's order: the larger score
// first (nd_key, so NaN and infinities have a place too), of equal scores the lower position.  No two keys share a place, so "the first
// topk" is one set, and any bound with at least topk keys above it finds that set.  The scores are never stored.  Four launches for all rows:
//   k_nano_select_bound   one key in 8 is scored; a histogram of a row's sample gives it a bound with about sqrt(topk x room) keys above
//   k_nano_select_list    every key is scored; what lies above the bound is gathered in local memory and goes to the row's list as (key, position), in any order
//   k_nano_select_bound<ALL>   only for rows whose list is short of topk or had no room for all (its count goes on past the room, so this is
//                         always noticed): the exact bound from histograms of all keys, then the list again.  The other rows' blocks end at once
//   k_nano_select_rows    the first topk of the list, by position
constexpr int kScRun = 32;   // tiles of 16 keys a wave walks
constexpr int kListMax = strata::nano::prompt::kPromptListKeys;
constexpr int kNoLimit = 0x7fffffff;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
/// whether a key of position j lies above a row's bound (lo, lim)
__device__ __forceinline__ bool nd_above(uint32_t key, int j, uint32_t lo, int lim) { return key > lo || (key == lo && j <= lim); }

/// The bin that holds the want-th largest of the keys counted in BINS bins (count(b): bin b's, the highest bin first), by one whole wave; every
/// lane gets the bin, its count `in` and the wanted key's `rank` inside it (0: fewer keys than `want`).
template <int BINS, class Count>
__device__ __forceinline__ uint32_t nd_rank_bin(Count count, uint32_t want, int lane, uint32_t& rank, uint32_t& in) {
    constexpr int per = BINS / 32;
    const int top = BINS - 1 - lane * per;
    uint32_t own = 0;
    for (int i = 0; i < per; ++i) own += count(top - i);
    const uint32_t before = lanes::lane_scan(own, lane) - own;
    const bool here = before < want && want <= before + own;   // one lane
    uint32_t r = 0, c = 0;
    int b = top;
    if (here) {
        r = want - before;
        for (c = count(b); c < r; c = count(b)) { r -= c; --b; }
    }
    const uint32_t m = __builtin_amdgcn_ballot_w32(here);
    const int at = m != 0 ? __builtin_ctz(m) : 0;
    rank = lanes::lane_read(r, at);
    in = lanes::lane_read(c, at);
    return (uint32_t) lanes::lane_read(b, at);
}

/// The keys a wave has found for its 16 rows and not written yet, in local memory: the lists' counts in the card's memory are then asked once for
/// many keys, and nothing of it takes registers from the queries.
template <int ROOM>   // of a row; written out when a further tile of 16 keys might not fit
struct NdFound {
    uint2 e[16][ROOM];
    uint32_t n[16], at[16];
};
/// One wave: what it found goes to the lists, a row's keys in one piece.
template <int ROOM>
__device__ __forceinline__ void nd_found_write(NdFound<ROOM>& f, int lane, int room, uint32_t* count, uint2* list) {
    const int r = lane & 15;
    __syncwarp();
    const uint32_t n = f.n[r];
    if (lane < 16) f.at[r] = n != 0 ? atomicAdd(&count[r], n) : 0u;
    __syncwarp();
    const uint32_t at = f.at[r];
    for (uint32_t i = lane >> 4; i < n; i += 2)
        if (at + i < (uint32_t) room) list[(int64_t) r * room + at + i] = f.e[r][i];
    __syncwarp();
    if (lane < 16) f.n[r] = 0;
    __syncwarp();
}
/// Keys j0 .. j0 + 15 of 16 rows (row r sees positions up to p0 + r): those above the rows' bounds.
template <bool F16, int ROOM>
__device__ __forceinline__ void nd_list_tile(const NdQueries& Q, const __nv_bfloat16* idx_k, int j0, int last, int p0, int lane, int room,
                                             const uint32_t* lo, const int* lim, uint32_t* count, uint2* list, NdFound<ROOM>& f) {
    const int hh = lane >> 4, j = j0 + (lane & 15);
    float tot[8];
    nd_score_tile<F16>(Q, idx_k, min(j, last), lane, tot);
    uint32_t most = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = 8 * hh + i;
        const uint32_t key = nd_key(tot[i]);
        if (j <= p0 + r && nd_above(key, j, lo[r], lim[r])) {
            const uint32_t at = __atomic_fetch_add(&f.n[r], 1u, __ATOMIC_RELAXED);
            f.e[r][at] = make_uint2(key, (uint32_t) j);
            most = max(most, at);
        }
    }
    if (__builtin_amdgcn_ballot_w32(most + 1u > (uint32_t) (ROOM - 16)) != 0) nd_found_write(f, lane, room, count, list);
}

/// The state of a bound's search for 16 rows.  A row's keys from `from` to `from + span` are still in question; the bound is the want-th largest of
/// them.  `tied`: they are all the one key `tie`, and what is searched is ~position.
template <bool ALL>
struct NdBounds {
    static constexpr int BINS = ALL ? 512 : 1024;
    uint32_t hist[ALL ? 16 : 8][BINS];   // the sample's: two rows a word, 16 bits each
    float4 w[8][16];
    uint32_t from[16], span[16], tie[16], want[16], lo[16], open;
    int lim[16];
    uint8_t shift[16], tied[16];
};
#endif

/// The bounds of 16 rows a block.  Not ALL: from one key in 2^skip (one at a scattered place of each group of 2^skip), so that about
/// `want` << skip keys lie above; a bin with up to want / 4 of the sample's keys is near enough and taken as evenly filled.  Also clears the counts.
/// ALL: see above; exact, from all keys.
/// First pass: 16 or 32 bins an octave from 2^-16 to 2^16, and one for exact zeros (a ReLU makes many).  Then the found bin alone in BINS
/// bins, and so on; where that ends at one key which more positions share than are wanted, their positions the same way.
template <bool F16, bool ALL>
__global__ void __launch_bounds__(256) k_nano_select_bound(const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx,
                                                           const __nv_bfloat16* __restrict__ idx_k, uint2* __restrict__ bound,
                                                           uint32_t* __restrict__ count, uint2* __restrict__ list, int pos_start, int T,
                                                           int topk, int room, int want, int skip, float w_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    using S = NdBounds<ALL>;
    constexpr int BINS = S::BINS, LG = ALL ? 9 : 10, SH0 = ALL ? 19 : 18;   // SH0: the first pass's bins, 2^SH0 keys each
    constexpr uint32_t ZERO = 0x80000000u, BASE = (ZERO | (127u - 16u) << 23) >> SH0;   // the keys of 0 and of 2^-16
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, n = lane & 15, hh = lane >> 4;
    const int t0 = blockIdx.x * 16, rows = min(16, T - t0), p0 = pos_start + t0, last = p0 + rows - 1;
    count += t0;
    // the rows to search
    bool mine = false;
    if (lane < rows) {
        const int kv = p0 + lane + 1;
        if (ALL) {
            const uint32_t c = count[lane];
            mine = kv > topk && (c < (uint32_t) topk || c > (uint32_t) room);
        } else mine = kv > room;   // else the list has room for every key
    }
    const uint32_t todo = __builtin_amdgcn_ballot_w32(mine);
    if (ALL && todo == 0) return;
    __shared__ S s;
    if (tid < 16) {
        s.want[tid] = (uint32_t) want;
        s.tied[tid] = 0;
        s.lo[tid] = ~0u;   // nothing: a row of up to topk keys takes them all without a list, and a good list stays
        s.lim[tid] = -1;
        if (!ALL && !mine && p0 + tid + 1 > topk) { s.lo[tid] = 0; s.lim[tid] = kNoLimit; }
    }
    if (tid == 0) s.open = todo;
    if (todo != 0) {
        NdQueries Q;
        nd_load_queries<F16>(Q, q_idx + (int64_t) t0 * 512, w_idx + (int64_t) t0 * 4, rows, lane, w_scale, s.w[wave]);
        uint32_t open = todo;   // the rows without a bound yet
        for (int pass = 0; open != 0; ++pass) {
            for (int i = tid; i < (int) (sizeof s.hist / 4); i += 256) s.hist[i / BINS][i % BINS] = 0;
            lanes::lds_barrier();
            for (int tl = wave;; tl += 8) {
                int j = tl * 16 + n;
                if (ALL) { if (tl * 16 > last) break; }
                else {
                    if (((int64_t) (tl * 16) << skip) > last) break;
                    j = (j << skip) + (int) (((uint32_t) j * 0x9E3779B1u) >> (32 - skip));
                }
                float tot[8];
                nd_score_tile<F16>(Q, idx_k, min(j, last), lane, tot);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = 8 * hh + i;
                    if (((open >> r) & 1u) == 0 || j > p0 + r) continue;
                    const uint32_t k = nd_key(tot[i]);
                    uint32_t b;
                    if (pass == 0) b = k < ZERO ? 0u : k == ZERO ? 1u : min(max(k >> SH0, BASE) - BASE, (uint32_t) (BINS - 3)) + 2u;
                    else {
                        const uint32_t d = !s.tied[r] ? k - s.from[r] : k == s.tie[r] ? ~(uint32_t) j - s.from[r] : ~0u;
                        if (d > s.span[r]) continue;
                        b = d >> s.shift[r];
                    }
                    if (ALL) __atomic_fetch_add(&s.hist[r][b], 1u, __ATOMIC_RELAXED);
                    else __atomic_fetch_add(&s.hist[i][b], hh ? 0x10000u : 1u, __ATOMIC_RELAXED);
                }
            }
            lanes::lds_barrier();
            for (int r = 2 * wave; r < 2 * wave + 2; ++r) {
                if (((open >> r) & 1u) == 0) continue;
                uint32_t rank, in;
                const uint32_t b = nd_rank_bin<BINS>([&](int x) -> uint32_t {
                    if constexpr (ALL) return s.hist[r][x];
                    else return (s.hist[r & 7][x] >> (r & 8 ? 16 : 0)) & 0xFFFFu;
                }, s.want[r], lane, rank, in);
                if (lane != 0) continue;
                uint32_t from, span;
                if (pass != 0) { from = s.from[r] + (b << s.shift[r]); span = min(s.span[r] - (b << s.shift[r]), (1u << s.shift[r]) - 1u); }
                else if (b == 0) { from = 0; span = ZERO - 1u; }
                else if (b == 1) { from = ZERO; span = 0; }
                else if (b == 2) { from = ZERO + 1u; span = ((BASE + 1u) << SH0) - 1u - from; }
                else { from = (BASE + b - 2u) << SH0; span = b == (uint32_t) (BINS - 1) ? ~0u - from : (1u << SH0) - 1u; }
                bool found = rank == in;   // the whole bin is wanted (rank 0, the sample has fewer keys than wanted: every key, below)
                if (!ALL && in <= (uint32_t) max(want / 4, 1) && span != 0 && (pass != 0 || (b != 0 && b != 2 && b != (uint32_t) (BINS - 1)))) {
                    from += (uint32_t) ((float) (in - rank) / (float) max(in, 1u) * ((float) span + 1.0f));
                    found = true;
                }
                if (!ALL && rank == 0) { from = 0; found = true; }
                if (found) {
                    s.lo[r] = s.tied[r] ? s.tie[r] : from;
                    s.lim[r] = s.tied[r] ? (int) ~from : kNoLimit;
                    __atomic_fetch_and(&s.open, ~(1u << r), __ATOMIC_RELAXED);
                    continue;
                }
                if (span == 0) {   // (never of a position: one key alone is a whole bin)
                    s.tie[r] = from;
                    s.tied[r] = 1;
                    span = (uint32_t) (p0 + r);   // ~position: from the row's last one to 0's
                    from = ~span;
                }
                s.from[r] = from;
                s.span[r] = span;
                s.want[r] = rank;
                s.shift[r] = (uint8_t) max(0, 32 - __builtin_clz(span) - LG);
            }
            lanes::lds_barrier();
            open = s.open;
        }
        if (ALL) {
            if (tid < 16 && mine) count[tid] = 0;
            using Found = NdFound<28>;
            static_assert(!ALL || sizeof s.hist >= 8 * sizeof(Found));
            Found& f = reinterpret_cast<Found*>(s.hist)[wave];   // (the histograms are done with)
            lanes::lds_barrier();
            if (lane < 16) f.n[lane] = 0;
            __syncthreads();   // the counts in the card's memory, before the atomics on them
            for (int tl = wave; tl * 16 <= last; tl += 8)
                nd_list_tile<F16>(Q, idx_k, tl * 16, last, p0, lane, room, s.lo, s.lim, count, list + (int64_t) t0 * room, f);
            nd_found_write(f, lane, room, count, list + (int64_t) t0 * room);
            return;
        }
    }
    lanes::lds_barrier();
    if (tid < rows) {
        count[tid] = 0;
        bound[t0 + tid] = make_uint2(s.lo[tid], (uint32_t) s.lim[tid]);
    }
#endif
}

/// The keys above the bounds into the lists.  The grid is (row tiles, key runs): blocks that start together read the same keys.
template <bool F16>
__global__ void __launch_bounds__(128) k_nano_select_list(const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx,
                                                          const __nv_bfloat16* __restrict__ idx_k, const uint2* __restrict__ bound,
                                                          uint32_t* __restrict__ count, uint2* __restrict__ list, int pos_start, int T, int topk,
                                                          int room, float w_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int t0 = blockIdx.x * 16, rows = min(16, T - t0), p0 = pos_start + t0, last = p0 + rows - 1;   // the furthest key a row of this tile sees
    const int tile0 = (blockIdx.y * 4 + wave) * kScRun;
    if (tile0 * 16 > last || last < topk) return;   // (up to topk keys: all of them are taken)
    __shared__ __align__(16) float4 s_w[4][16];
    __shared__ uint32_t s_lo[4][16];
    __shared__ int s_lim[4][16];
    __shared__ __align__(8) NdFound<32> s_found[4];
    if (lane < 16) {
        s_found[wave].n[lane] = 0;
        const uint2 b = lane < rows ? bound[t0 + lane] : make_uint2(~0u, ~0u);   // a row that is not there: nothing lies above
        s_lo[wave][lane] = b.x;
        s_lim[wave][lane] = (int) b.y;
    }
    NdQueries Q;
    nd_load_queries<F16>(Q, q_idx + (int64_t) t0 * 512, w_idx + (int64_t) t0 * 4, rows, lane, w_scale, s_w[wave]);   // (ends with __syncwarp)
    for (int tl = tile0; tl < tile0 + kScRun && tl * 16 <= last; ++tl)
        nd_list_tile<F16>(Q, idx_k, tl * 16, last, p0, lane, room, s_lo[wave], s_lim[wave], count + t0, list + (int64_t) t0 * room, s_found[wave]);
    nd_found_write(s_found[wave], lane, room, count + t0, list + (int64_t) t0 * room);
#endif
}

/// One block a row: the first topk of its list in a row's order, written by ascending position; a row of up to topk keys: all, then -1.
__global__ void __launch_bounds__(256) k_nano_select_rows(const uint2* __restrict__ list, const uint32_t* __restrict__ count, int32_t* __restrict__ out,
                                                          int pos_start, int topk, int room) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    constexpr int PER = kListMax / 256, WORDS = 4096;   // a thread's entries of the list; the positions a window of the bit map holds / 32
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, kv = pos_start + t + 1;
    int32_t* dst = out + (int64_t) t * topk;
    if (kv <= topk) {
        for (int i = tid; i < topk; i += 256) dst[i] = i < kv ? i : -1;
        return;
    }
    __shared__ uint32_t s_bits[WORDS], s_a[8];
    const int n = min((int) count[t], room);
    uint2 e[PER];
#pragma unroll
    for (int u = 0; u < PER; ++u) e[u] = tid + u * 256 < n ? list[(int64_t) t * room + tid + u * 256] : make_uint2(0u, 0u);
    uint32_t lo = 0;
    int lim = kNoLimit;
    if (n > topk) {   // the topk-th: 11 + 11 + 10 bits of the key, then of ~position among those that share the key
        uint32_t want = (uint32_t) topk, pref = 0;
        for (int p = 0; p < 6; ++p) {
            const int q = p % 3, shift = q == 0 ? 21 : q == 1 ? 10 : 0;
            const uint32_t mask = q == 0 ? 0u : q == 1 ? ~0u << 21 : ~0u << 10;
            for (int i = tid; i < 2048; i += 256) s_bits[i] = 0;
            lanes::lds_barrier();
#pragma unroll
            for (int u = 0; u < PER; ++u) {
                const uint32_t x = p < 3 ? e[u].x : ~e[u].y;
                if (tid + u * 256 < n && (p < 3 || e[u].x == lo) && (x & mask) == pref) __atomic_fetch_add(&s_bits[(x & ~mask) >> shift], 1u, __ATOMIC_RELAXED);
            }
            lanes::lds_barrier();
            if (wave == 0) {
                uint32_t rank, in;
                const uint32_t b = nd_rank_bin<2048>([&](int i) { return s_bits[i]; }, want, lane, rank, in);
                if (lane == 0) { s_a[0] = b; s_a[1] = rank; s_a[2] = in; }
            }
            lanes::lds_barrier();
            pref |= s_a[0] << shift;
            want = s_a[1];
            const bool whole = want == s_a[2];   // all of the bin
            if (p < 3 && (whole || p == 2)) lo = pref;
            if (p >= 3 && whole) lim = (int) ~pref;
            lanes::lds_barrier();
            if (whole) break;   // (at the latest at a single position)
            if (p == 2) pref = 0;
        }
    }
    // the taken positions as bits, 131,072 positions at a time
    uint32_t done = 0;
    for (int w0 = 0; w0 < kv; w0 += WORDS * 32) {
        for (int i = tid; i < WORDS; i += 256) s_bits[i] = 0;
        lanes::lds_barrier();
#pragma unroll
        for (int u = 0; u < PER; ++u) {
            const uint32_t d = e[u].y - (uint32_t) w0;
            if (tid + u * 256 < n && d < (uint32_t) WORDS * 32u && nd_above(e[u].x, (int) e[u].y, lo, lim)) __atomic_fetch_or(&s_bits[d >> 5], 1u << (d & 31u), __ATOMIC_RELAXED);
        }
        lanes::lds_barrier();
        constexpr int OWN = WORDS / 256;   // words a thread reads out, in order
        uint32_t own = 0;
#pragma unroll
        for (int i = 0; i < OWN; ++i) own += __builtin_popcount(s_bits[tid * OWN + i]);
        const uint32_t incl = lanes::lane_scan(own, lane);
        if (lane == 31) s_a[wave] = incl;
        lanes::lds_barrier();
        uint32_t at = done + incl - own;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < wave) at += s_a[i];
            done += s_a[i];
        }
        for (int i = 0; i < OWN; ++i)
            for (uint32_t m = s_bits[tid * OWN + i]; m != 0; m &= m - 1u) dst[at++] = w0 + (tid * OWN + i) * 32 + __builtin_ctz(m);
        lanes::lds_barrier();
    }
#endif
}

void nano_dsa_select(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k, int32_t* out, int pos_start, int T, int topk,
                     void* work, size_t work_bytes, cudaStream_t st, int aim) {
    constexpr size_t kRowBytes = strata::nano::prompt::kPromptListRow;
    // all rows at once where the area holds their lists, else in even parts
    const int fit = (int) std::min<size_t>((size_t) T, work_bytes / kRowBytes), whole = fit < T ? fit / 16 * 16 : T;
    if (whole < 1 || topk * 3 / 2 > kListMax) {
        std::fprintf(stderr, "[nano] FATAL: no room for a prompt's selection (%d rows, %zu bytes, %d keys a row)\n", T, work_bytes, topk);
        std::abort();
    }
    const int parts = (T + whole - 1) / whole, step = std::min(whole, ((T + parts - 1) / parts + 15) / 16 * 16);
    const int room = (int) std::min<size_t>((size_t) kListMax, (work_bytes / (size_t) step - sizeof(uint2) - sizeof(uint32_t)) / sizeof(uint2));
    uint2 *list = static_cast<uint2*>(work), *bound = list + (size_t) step * (size_t) room;
    uint32_t* count = reinterpret_cast<uint32_t*>(bound + step);
    int skip = 3;
    while (((pos_start + T) >> skip) >= 65535) ++skip;   // the sample's counts have 16 bits
    if (aim <= 0) aim = (int) std::sqrt((float) topk * (float) room);
    const int want = std::max(aim >> skip, 1);
    const float ws = 1.0f / sqrtf(512.0f);
    const bool f16 = nano_kv_f16();
    for (int t0 = 0; t0 < T; t0 += step) {
        const int n = std::min(step, T - t0), pos = pos_start + t0, keys = pos + n, tiles = (n + 15) / 16;
        const __nv_bfloat16 *q = q_idx + (size_t) t0 * 512, *w = w_idx + (size_t) t0 * 4;
        auto go = [&](auto f) {
            constexpr bool F16 = decltype(f)::value;
            k_nano_select_bound<F16, false><<<tiles, 256, 0, st>>>(q, w, idx_k, bound, count, list, pos, n, topk, room, want, skip, ws);
            const dim3 g((unsigned) tiles, (unsigned) ((keys + 64 * kScRun - 1) / (64 * kScRun)));
            k_nano_select_list<F16><<<g, 128, 0, st>>>(q, w, idx_k, bound, count, list, pos, n, topk, room, ws);
            if (keys > room) k_nano_select_bound<F16, true><<<tiles, 256, 0, st>>>(q, w, idx_k, bound, count, list, pos, n, topk, room, topk, 0, ws);
        };
        if (keys > topk) { if (f16) go(std::true_type{}); else go(std::false_type{}); }
        k_nano_select_rows<<<n, 256, 0, st>>>(list, count, out + (size_t) t0 * topk, pos, topk, room);
    }
}

// ---- ordered top-k, one block a row: the exact threshold key by three radix passes (11 + 11 + 10 bits), then every key above it
// and the lowest positions equal to it, in ascending position: k_dsa_radix_topk's output bit for bit, without its serial
// histogram walk and block-wide prefix sums.  `stride` a multiple of 4 (four scores a thread and read).
// pos_d (captured decode windows): the first row's position on the device.  NW waves a block: 32 for the few rows of a window (8: the bench's
// comparison).  U: reads a thread keeps in flight.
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
    __shared__ __align__(16) float4 s_w[4][16];
    NdQueries Q;
    nd_load_queries<F16>(Q, q_idx, w_idx, T, lane, w_scale, s_w[threadIdx.x >> 5]);
    for (; j0 <= last; j0 += kDecBlocks * 4 * 16) {
        float tot[8];
        const int j = j0 + (lane & 15);
        nd_score_tile<F16>(Q, idx_k, min(j, last), lane, tot);
#pragma unroll
        for (int i = 0; i < 8; ++i)   // rows 0 .. 7: the lower lanes (one test outside the loop would move the tile's sums behind it: spills)
            if (lane < 16 && i < T && j <= pos + i) scores[(int64_t) i * stride + j] = tot[i];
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

// ---- the router of a prompt chunk: C [M][N] = A [M][K] . W [N][K]^T, both exact bf16, F32 out.  Tiles of 64 x 64 staged in local memory
// (k_nano_f32_gemm64's), 16 products a matrix instruction, whose sums are added with their rounding errors carried (TwoSum), so the
// result is nearer to the exact sum than one plain F32 sum of the parts.
// 8 bf16 values times 64 as fp16: exact from 2^-23 up to 1023 (a router's weights), under it to the nearest 2^-31
__device__ __forceinline__ uint4 nd_bf_to_half64(uint4 x) {
    uint16_t v[8];
    __builtin_memcpy(v, &x, 16);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const half h = __float2half(64.0f * __uint_as_float((uint32_t) v[i] << 16));
        __builtin_memcpy(&v[i], &h, 2);
    }
    __builtin_memcpy(&x, v, 16);
    return x;
}
// H16: A is fp16, so the products are fp16 x fp16, W as 64 W (nd_bf_to_half64)
template <bool H16>
__global__ void __launch_bounds__(128) k_nano_router_wmma(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ W, float* __restrict__ C,
                                                          int M, int N, int K) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    __shared__ __align__(16) __nv_bfloat16 As[64][40], Ws[64][40];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, n = lane & 15, hh = lane >> 4;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    nd_f8 acc[4], err[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) acc[t] = err[t] = nd_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k0 = 0; k0 < K; k0 += 32) {
        uint4 a[2], w[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {   // 64 rows x 4 chunks of 8 values
            const int i = tid + u * 128, r = i >> 2, c = (i & 3) * 8;
            a[u] = *reinterpret_cast<const uint4*>(A + (int64_t) min(m0 + r, M - 1) * K + k0 + c);
            w[u] = *reinterpret_cast<const uint4*>(W + (int64_t) min(n0 + r, N - 1) * K + k0 + c);
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int i = tid + u * 128, r = i >> 2, c = (i & 3) * 8;
            *reinterpret_cast<uint4*>(&As[r][c]) = a[u];
            *reinterpret_cast<uint4*>(&Ws[r][c]) = H16 ? nd_bf_to_half64(w[u]) : w[u];
        }
        lanes::lds_barrier();
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const nd_s8 af = *reinterpret_cast<const nd_s8*>(&As[wave * 16 + n][k * 16 + 8 * hh]);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const nd_s8 wf = *reinterpret_cast<const nd_s8*>(&Ws[t * 16 + n][k * 16 + 8 * hh]);
                const nd_f8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const nd_f8 d = nd_mm<H16>(af, wf, z);
                const nd_f8 s = acc[t] + d, bb = s - acc[t];
                err[t] += (acc[t] - (s - bb)) + (d - bb);
                acc[t] = s;
            }
        }
        lanes::lds_barrier();
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int col = n0 + t * 16 + n;
        if (col >= N) continue;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = m0 + wave * 16 + 8 * hh + i;
            if (r < M) C[(int64_t) r * N + col] = (acc[t][i] + err[t][i]) * (H16 ? 0.015625f : 1.0f);
        }
    }
#endif
}
bool nano_router_wmma(const __nv_bfloat16* A, const __nv_bfloat16* W, float* C, int M, int N, int K, cudaStream_t st) {
    static const bool on = [] { const char* e = std::getenv("STRATA_NANO_ROUTER_WMMA"); return e == nullptr || e[0] != '0'; }();
    if (!on || K % 32 != 0 || !nano_dsa_wmma_on()) return false;
    if (nano_act_f16()) k_nano_router_wmma<true><<<dim3((unsigned) ((N + 63) / 64), (unsigned) ((M + 63) / 64)), 128, 0, st>>>(A, W, C, M, N, K);
    else k_nano_router_wmma<false><<<dim3((unsigned) ((N + 63) / 64), (unsigned) ((M + 63) / 64)), 128, 0, st>>>(A, W, C, M, N, K);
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
    constexpr int HD = 256, G = 16, WCH = 32, VROW = F16 ? 80 : 72, NP = F16 ? 2 : 3;
    struct alignas(16) Smem {
        float part[4][G][WCH + 4];   // q.k per dim group
        uint16_t p[NP][G][WCH + 8];  // the weights' parts, the highest first
        uint16_t v[4][WCH][VROW];    // per wave: the chunk's V slice (64 values a cell), rows padded against bank conflicts
        uint32_t valid;              // a bit a cell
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
            const uint32_t there = __builtin_amdgcn_ballot_w32(row >= 0);
            if (t == 0) S.valid = there;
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
            const uint32_t there = S.valid >> (sub * 4);
            nd_f4 g[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) g[w] = *reinterpret_cast<const nd_f4*>(&S.part[w][r][sub * 4]);
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                x[j] = (there >> j) & 1u ? ((g[0][j] + g[1][j]) + (g[2][j] + g[3][j])) * scale_log2 : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
            mx = fmaxf(mx, lanes::lane_xor<1>(mx));   // (1, 2, 4: a sum's order is part of its bits)
            mx = fmaxf(mx, lanes::lane_xor<2>(mx));
            mx = fmaxf(mx, lanes::lane_xor<4>(mx));
            const float m_old = S.mrow[r], m_new = fmaxf(m_old, mx);
            const float base = m_new == -INFINITY ? 0.0f : m_new;   // exp2(-inf) = 0: a cell that is not there, an empty head
            float sum = 0.0f;
            uint16_t ps[NP][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = exp2f(x[j] - base);
                sum += e;
                if constexpr (F16) {
                    const float hv = e < 6.103515625e-05f ? 0.0f : e;   // under 2^-14: all of it in the scaled part, not in fp16's subnormals
                    const __half h = __float2half(hv);
                    ps[0][j] = nd_h_bits(hv);
                    ps[1][j] = nd_h_bits((e - __half2float(h)) * 16384.0f);   // the difference is exact
                } else {
                    ps[0][j] = nd_bf_bits(e);
                    const float r1 = e - __uint_as_float((uint32_t) ps[0][j] << 16);   // exact
                    ps[1][j] = nd_bf_bits(r1);
                    ps[2][j] = nd_bf_bits(r1 - __uint_as_float((uint32_t) ps[1][j] << 16));   // exact: 24 = 3 x 8 bits
                }
            }
#pragma unroll
            for (int k = 0; k < NP; ++k)
                *reinterpret_cast<uint2*>(&S.p[k][r][sub * 4]) = make_uint2(ps[k][0] | ((uint32_t) ps[k][1] << 16), ps[k][2] | ((uint32_t) ps[k][3] << 16));
            sum += lanes::lane_xor<1>(sum);
            sum += lanes::lane_xor<2>(sum);
            sum += lanes::lane_xor<4>(sum);
            if (sub == 0) {
                const float a = exp2f(m_old - base);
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
            // the B fragment of cells cb .. cb + 7 at dim j * 16 + col: a pair of lanes reads two dims of the even and of the odd cells and
            // swaps halves
            auto cells = [&](int cb, int j) {
                uint4 b;
                uint32_t* bw = reinterpret_cast<uint32_t*>(&b);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const uint32_t own = *reinterpret_cast<const uint32_t*>(&S.v[wave][cb + 2 * m + (col & 1)][j * 16 + (col & ~1)]);
                    bw[m] = __builtin_amdgcn_perm(own, lanes::lane_xor<1>(own), (col & 1) ? 0x07060302u : 0x01000504u);
                }
                return __builtin_bit_cast(nd_s8, b);
            };
            auto weights = [&](int k, int cb) { return *reinterpret_cast<const nd_s8*>(&S.p[k][col][cb]); };
            if constexpr (F16) {
                nd_s8 v[2][4];
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int cb = ks * 16 + 8 * half;
                    const nd_s8 al = weights(1, cb);
#pragma unroll
                    for (int j = 0; j < 4; ++j) { v[ks][j] = cells(cb, j); tmp[j] = nd_mm<true>(al, v[ks][j], tmp[j]); }
                }
                const nd_s8 ah0 = weights(0, 8 * half), ah1 = weights(0, 16 + 8 * half);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    tmp[j] *= 1.0f / 16384.0f;
                    tmp[j] = nd_mm<true>(ah0, v[0][j], tmp[j]);
                    tmp[j] = nd_mm<true>(ah1, v[1][j], tmp[j]);
                }
            } else {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int cb = ks * 16 + 8 * half;
                    const nd_s8 ah = weights(0, cb), am = weights(1, cb), al = weights(2, cb);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const nd_s8 b = cells(cb, j);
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
/// The 16 splits of a row's 16 heads into the row's output: one block a head.  O16: the output rows are fp16.
template <bool O16>
__global__ void __launch_bounds__(256) k_nano_mqa_merge(const float* __restrict__ split_o, const float* __restrict__ split_ml, __nv_bfloat16* __restrict__ out) {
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
    const uint16_t r = O16 ? nd_h_bits(y) : nd_bf_bits(y);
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
void nano_mqa_window_set(int on) { g_mqa_win = on; }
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
    if (nano_act_f16()) k_nano_mqa_merge<true><<<(unsigned) (T * 16), 256, 0, st>>>(split_o, split_ml, out);
    else k_nano_mqa_merge<false><<<(unsigned) (T * 16), 256, 0, st>>>(split_o, split_ml, out);
    return true;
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
namespace strata::nano {
bool set_kv_f16(bool on) {
    if (!on) { g_kv_f16 = false; return true; }
    for (const char* name : {"STRATA_NANO_DSA_WMMA", "STRATA_NANO_DSA_DECODE", "STRATA_NANO_MQA_WIN"}) {   // each would hand the cells to a bf16 reader
        const char* e = std::getenv(name);
        if (e != nullptr && e[0] == '0') { std::fprintf(stderr, "strata-nano: fp16 K/V needs %s on\n", name); return false; }
    }
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || n < 1) return false;
    for (int d = 0; d < n; ++d) {   // the properties only: no context is made here
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, d) != hipSuccess || std::strncmp(p.gcnArchName, "gfx120", 6) != 0) {
            std::fprintf(stderr, "strata-nano: fp16 K/V: device %d (%s) has no kernels for it\n", d, p.gcnArchName);
            return false;
        }
    }
    g_kv_f16 = true;
    return true;
}
bool set_act_f16(bool on) {
    if (!on) { g_act_f16 = false; return true; }
    if (!f32_mid()) return false;
    for (const char* name : {"STRATA_NANO_DSA_WMMA", "STRATA_NANO_DSA_DECODE", "STRATA_NANO_MQA_WIN", "STRATA_NANO_Q8X", "STRATA_NANO_ROUTER_WMMA", "STRATA_WMMA_BF16", "STRATA_NANO_LIN_MODE"}) {
        const char* e = std::getenv(name);   // each off leaves a kernel that reads bf16 rows
        if (e != nullptr && (e[0] == '0' || (e[0] == 0 && !std::strcmp(name, "STRATA_WMMA_BF16")))) { std::fprintf(stderr, "strata-nano: fp16 activations need %s on\n", name); return false; }
    }
    const char* g = std::getenv("STRATA_WMMA_GEMM");
    if (g == nullptr || g[0] == 0 || g[0] == '0') { std::fprintf(stderr, "strata-nano: fp16 activations need STRATA_WMMA_GEMM=1\n"); return false; }
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || n < 1) return false;
    for (int d = 0; d < n; ++d) {
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, d) != hipSuccess || std::strncmp(p.gcnArchName, "gfx120", 6) != 0) return false;
    }
    g_act_f16 = true;
    return true;
}
}  // namespace strata::nano
