// src/kernels/cuda/qsa_prompt_select.cu - see include/strata/kernels/qsa_prompt_select.hpp.
//
// A query takes the `need` blocks of highest score, of equal scores the lower block, and of the last one as many cells as its width still has.  Its
// partial tail block is always taken.  The scores are never stored:
//   norms   the largest norm of a key, and of what fp16 loses of a key
//   bound   one key in 8 is scored; a histogram of that sample gives a query a bound with about 900 blocks above it
//   list    every key is scored with fp16 operands (one matrix product); the blocks above the bound go to the query's list
//   rows    the need-th score of the list decides all blocks but those within the error of the fp16 operands around it; these are scored
//           again in FP32, in the arithmetic of block_scores_kernel
//   full    a query whose list was too short or too long, or whose bound lies within that error: every block in FP32
// The error of a score is bounded from the norms (Cauchy-Schwarz), and a rank moves by no more than the scores do.  So the result is the FP32 one, always.
#include "strata/kernels/qsa_prompt_select.hpp"

#include "lane_ops.cuh"
#include "strata/core/geometry.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
static_assert(IDX_DIM == core::kCompiledGeometry.idx_key_dim && IDX_HEADS == core::kCompiledGeometry.idx_q_heads && R == core::kCompiledGeometry.idx_block);
constexpr int NEED = (int) (core::kCompiledGeometry.idx_top_k + 2 * (R - 1)) / R;   // the most whole blocks a query takes
constexpr int PER = (3 * NEED + 255) / 256;       // a list's entries per thread of the row kernel
constexpr int ROOM = PER * 256;                   // a list's entries
constexpr int SKIP = 3, WANT = (7 * NEED) >> (2 + SKIP);   // the sample: one key in 8, and the rank of the bound in it (1.75 NEED blocks above)
constexpr int WORDS = 2304;                       // the bit maps of the blocks: 9 words a thread
constexpr int64_t MAX_BLOCKS = 65536 + 2;         // a context of 262,144 cells
static_assert(MAX_BLOCKS <= (int64_t) WORDS * 32);
constexpr int RUN = 32;                           // tiles of 16 keys a wave of the list kernel walks

struct Norms { float key, lost; };   // squared

#if defined(__HIPCC__)
/// [nq] counts, [nq] bounds, the norms, then the lists
struct Scratch {
    int32_t* count;
    float* bound;
    Norms* norms;
    uint2* list;
    uint64_t bytes;
    Scratch(void* p, int64_t nq) {
        uint8_t* b = (uint8_t*) p;
        const uint64_t n4 = ((uint64_t) nq * 4 + 255) & ~(uint64_t) 255;
        count = (int32_t*) b;
        bound = (float*) (b + n4);
        norms = (Norms*) (b + 2 * n4);
        list = (uint2*) (b + 2 * n4 + 256);
        bytes = 2 * n4 + 256 + (uint64_t) nq * ROOM * sizeof(uint2);
    }
};

/// what is lost of x with fp16 operands; the matrix cores may take a subnormal one as 0
__device__ __forceinline__ float half_lost(float x) {
    const float a = fabsf(x);
    return a < 6.103515625e-5f ? a : fabsf(x - __half2float(__float2half(x)));
}

/// block_scores_kernel's score of a key by one wave, bit for bit: q = the lane's four values of each head
__device__ __forceinline__ float exact_score(const float* key, const float4 (&q)[IDX_HEADS], int lane) {
    const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = q[h];
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        d = lanes::lane_sum(d);
        score += d > 0.0f ? d : 0.0f;
    }
    return score;
}

/// The bin of the want-th largest of the keys counted in a[0 .. BINS), the highest bin first, by one whole wave; every lane gets the bin, its count
/// `in` and the wanted key's rank in it (0: fewer keys than wanted).
template <int BINS, class Count>
__device__ __forceinline__ int rank_bin(Count count, uint32_t want, int lane, uint32_t& rank, uint32_t& in) {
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
    const uint32_t m = __ballot_sync(0xffffffffu, here);
    const int at = m != 0 ? __ffs(m) - 1 : 0;
    rank = lanes::lane_read(r, at);
    in = lanes::lane_read(c, at);
    return lanes::lane_read(b, at);
}

/// The want-th largest of the bit patterns that `each` hands to its argument, 11 + 11 + 10 bits (256 threads); `above`: how many are larger.
template <class Each>
__device__ __forceinline__ uint32_t rank_key(Each each, uint32_t want, uint32_t* hist, uint32_t* share, int& above) {
    const int tid = threadIdx.x, lane = tid & 31;
    uint32_t pref = 0;
    above = 0;
    for (int p = 0; p < 3; ++p) {
        const int shift = p == 0 ? 21 : p == 1 ? 10 : 0;
        const uint32_t mask = p == 0 ? 0u : p == 1 ? ~0u << 21 : ~0u << 10;
        for (int i = tid; i < 2048; i += 256) hist[i] = 0;
        lanes::lds_barrier();
        each([&](uint32_t x) { if ((x & mask) == pref) atomicAdd(&hist[(x & ~mask) >> shift], 1u); });
        lanes::lds_barrier();
        if (tid < 32) {
            uint32_t rank, in;
            const int b = rank_bin<2048>([&](int i) { return hist[i]; }, want, lane, rank, in);
            if (lane == 0) { share[0] = (uint32_t) b; share[1] = rank; }
        }
        lanes::lds_barrier();
        pref |= share[0] << shift;
        above += (int) (want - share[1]);
        want = share[1];
        lanes::lds_barrier();
    }
    return pref;
}

/// The cells of a query, ascending: all of the blocks in `all`, of those in `some` the first `budget` cells, the tail's `tail` cells (256 threads).
__device__ __forceinline__ void write_cells(const uint32_t* all, const uint32_t* some, uint32_t* share, int budget, int n_bid, int tail, int width, int32_t* out) {
    constexpr int OWN = WORDS / 256;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    uint32_t na = 0, ns = 0;
#pragma unroll
    for (int i = 0; i < OWN; ++i) { na += __popc(all[tid * OWN + i]); ns += __popc(some[tid * OWN + i]); }
    const uint32_t pa = lanes::lane_scan(na, lane), ps = lanes::lane_scan(ns, lane);
    if (lane == 31) { share[wave] = pa; share[8 + wave] = ps; }
    lanes::lds_barrier();
    int a = (int) (pa - na), s = (int) (ps - ns);
    for (int w = 0; w < wave; ++w) { a += (int) share[w]; s += (int) share[8 + w]; }
    int left = budget - s * R;                               // of the cells for the blocks in `some`
    int at = a * R + (left > 0 ? s * R : budget);
    for (int i = 0; i < OWN; ++i) {
        const uint32_t wa = all[tid * OWN + i];
        for (uint32_t m = wa | some[tid * OWN + i]; m != 0; m &= m - 1) {
            const int bit = __ffs(m) - 1, b = (tid * OWN + i) * 32 + bit;
            int n = R;
            if (((wa >> bit) & 1u) == 0) { n = left < 0 ? 0 : left < R ? left : R; left -= R; }
            for (int c = 0; c < n; ++c, ++at)
                if (at < width) out[at] = b * R + c;
        }
    }
    if (tid < tail) out[width - tail + tid] = n_bid * R + tid;
}

/// The largest squared norm of the keys [0, n), and of what fp16 loses of them.
__global__ void __launch_bounds__(256) select_norms_kernel(const float* __restrict__ pooled, int64_t n, Norms* __restrict__ out) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    float most = 0.0f, lost = 0.0f;
    for (int64_t b = (int64_t) blockIdx.x * 256 + wave; b < n && b < (int64_t) (blockIdx.x + 1) * 256; b += 8) {
        const float4 k = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
        const float lx = half_lost(k.x), ly = half_lost(k.y), lz = half_lost(k.z), lw = half_lost(k.w);
        const float n2 = lanes::lane_sum(k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w), l2 = lanes::lane_sum(lx * lx + ly * ly + lz * lz + lw * lw);
        most = n2 > most || n2 != n2 ? n2 : most;   // (a NaN stays)
        lost = l2 > lost || l2 != l2 ? l2 : lost;
    }
    if (lane == 0) {   // (bits of values that are not negative: in their order, a NaN above all)
        atomicMax((unsigned*) &out->key, __float_as_uint(most) & 0x7fffffffu);
        atomicMax((unsigned*) &out->lost, __float_as_uint(lost) & 0x7fffffffu);
    }
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
typedef _Float16 ps_h8 __attribute__((ext_vector_type(8)));
typedef float ps_f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ ps_h8 load_h8(const float* p) {
    const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
    return ps_h8{(_Float16) a.x, (_Float16) a.y, (_Float16) a.z, (_Float16) a.w, (_Float16) b.x, (_Float16) b.y, (_Float16) b.z, (_Float16) b.w};
}
/// A lane's part of 16 queries in fp16 (gfx12's fragments: lane l of A holds A[l % 16][(l / 16) * 8 + i], of B B[(l / 16) * 8 + i][l % 16], of D
/// D[(l / 16) * 8 + i][l % 16]).
struct Queries { ps_h8 a[IDX_HEADS][IDX_DIM / 16]; };
__device__ __forceinline__ void load_queries(Queries& Q, const float* q_idx, int rows, int lane) {
    const float* q = q_idx + (int64_t) min(lane & 15, rows - 1) * (IDX_HEADS * IDX_DIM) + 8 * (lane >> 4);
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h)
#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k) Q.a[h][k] = load_h8(q + h * IDX_DIM + k * 16);
}
/// 16 keys, `b` the one of lanes n and n + 16, against the 16 queries: this lane's 8 queries, (lane / 16) * 8 + i
__device__ __forceinline__ ps_f8 score_tile(const Queries& Q, const float* pooled, int b, int lane) {
    const float* kp = pooled + (int64_t) b * IDX_DIM + 8 * (lane >> 4);
    ps_h8 key[IDX_DIM / 16];
#pragma unroll
    for (int k = 0; k < IDX_DIM / 16; ++k) key[k] = load_h8(kp + k * 16);
    ps_f8 tot = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        ps_f8 d = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k) d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Q.a[h][k], key[k], d);
#pragma unroll
        for (int i = 0; i < 8; ++i) tot[i] += d[i] > 0.0f ? d[i] : 0.0f;
    }
    return tot;
}
#endif

/// The bounds of 16 queries a block: blocks with a score above it go to the list.  A query with up to ROOM blocks lists them all (-1).
__global__ void __launch_bounds__(256) select_bound_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                                                           const int32_t* __restrict__ steps, int nq, int32_t* __restrict__ count, float* __restrict__ bound) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    constexpr int BINS = 1024, SH = 17;                      // 64 bins an octave, 2^-6 .. 2^10
    constexpr uint32_t BASE = (127u - 6u) << (23 - SH);
    __shared__ uint32_t s_hist[8][BINS];                     // two queries a word, 16 bits each
    __shared__ int s_n[16];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int t0 = blockIdx.x * 16, rows = min(16, nq - t0);
    if (tid < 16) s_n[tid] = tid < rows ? steps[(int64_t) (t0 + tid) * kStepCount + kStepNBid] : 0;
    for (int i = tid; i < 8 * BINS; i += 256) s_hist[i / BINS][i % BINS] = 0;
    lanes::lds_barrier();
    const int last = s_n[rows - 1];
    if (last > ROOM) {
        Queries Q;
        load_queries(Q, q_idx + (int64_t) t0 * (IDX_HEADS * IDX_DIM), rows, lane);
        int n[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) n[i] = s_n[8 * (lane >> 4) + i];
        for (int tl = wave; (tl * 16) << SKIP < last; tl += 8) {
            const int g = tl * 16 + (lane & 15), b = (g << SKIP) + (int) (((uint32_t) g * 0x9E3779B1u) >> (32 - SKIP));   // a scattered one of each 8
            const ps_f8 a = score_tile(Q, pooled, min(b, last - 1), lane);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (b >= n[i]) continue;
                const uint32_t k = __float_as_uint(a[i]) >> SH;
                atomicAdd(&s_hist[i][min(max(k, BASE) - BASE, (uint32_t) BINS - 1u)], lane >= 16 ? 0x10000u : 1u);
            }
        }
        lanes::lds_barrier();
        for (int r = 2 * wave; r < 2 * wave + 2; ++r) {
            uint32_t rank, in;
            const int b = rank_bin<BINS>([&](int x) { return (s_hist[r & 7][x] >> (r & 8 ? 16 : 0)) & 0xFFFFu; }, WANT, lane, rank, in);
            if (lane == 0 && r < rows) {
                const uint32_t in_bin = (uint32_t) ((float) (in - rank) / (float) max(in, 1u) * (float) (1u << SH));   // the bin taken as evenly filled
                bound[t0 + r] = s_n[r] <= ROOM ? -1.0f : b == 0 ? 0.0f : __uint_as_float(((BASE + (uint32_t) b) << SH) + in_bin);
            }
        }
    } else if (tid < rows) bound[t0 + tid] = -1.0f;
    if (tid < rows) count[t0 + tid] = 0;
#endif
}

/// The blocks above the bounds into the lists, as (score, block) in any order.  The grid is (query tiles, key runs): blocks that start together read
/// the same keys.
__global__ void __launch_bounds__(128) select_list_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                                                          const int32_t* __restrict__ steps, int nq, const float* __restrict__ bound,
                                                          int32_t* __restrict__ count, uint2* __restrict__ list) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    constexpr int KEEP = 32;                                 // what a wave keeps of a query before it asks for room in the list
    struct Found { uint2 e[16][KEEP]; uint32_t n[16], at[16]; float lo[16]; int nb[16]; };
    __shared__ Found s_f[4];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, l16 = lane & 15;
    const int t0 = blockIdx.x * 16, rows = min(16, nq - t0);
    const int32_t* st = steps + (int64_t) t0 * kStepCount;
    const int last = st[(int64_t) (rows - 1) * kStepCount + kStepNBid], tile0 = (blockIdx.y * 4 + wave) * RUN;
    if (tile0 * 16 >= last) return;
    Found& f = s_f[wave];
    if (lane < 16) {
        f.n[lane] = 0;
        f.lo[lane] = lane < rows ? bound[t0 + lane] : 0.0f;
        f.nb[lane] = lane < rows ? st[(int64_t) lane * kStepCount + kStepNBid] : 0;   // (a query that is not there has no blocks)
    }
    Queries Q;
    load_queries(Q, q_idx + (int64_t) t0 * (IDX_HEADS * IDX_DIM), rows, lane);
    const auto put = [&] {
        __syncwarp();
        const uint32_t n = f.n[l16];
        if (lane < 16) f.at[lane] = n != 0 ? (uint32_t) atomicAdd(&count[t0 + lane], (int) n) : 0u;
        __syncwarp();
        const uint32_t at = f.at[l16];
        for (uint32_t i = lane >> 4; i < n; i += 2)
            if (at + i < (uint32_t) ROOM) list[(int64_t) (t0 + l16) * ROOM + at + i] = f.e[l16][i];
        __syncwarp();
        if (lane < 16) f.n[lane] = 0;
        __syncwarp();
    };
    __syncwarp();
    for (int tl = tile0; tl < tile0 + RUN && tl * 16 < last; ++tl) {
        const int b = tl * 16 + l16;
        const ps_f8 a = score_tile(Q, pooled, min(b, last - 1), lane);
        uint32_t most = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = 8 * (lane >> 4) + i;
            if (b < f.nb[r] && a[i] > f.lo[r]) {
                const uint32_t at = atomicAdd(&f.n[r], 1u);
                f.e[r][at] = make_uint2(__float_as_uint(a[i]), (uint32_t) b);
                most = max(most, at + 1u);
            }
        }
        if (__ballot_sync(0xffffffffu, most > (uint32_t) (KEEP - 16)) != 0) put();
    }
    put();
#endif
}

/// The blocks a query takes, by its list; count = -1 where the list cannot tell.
__global__ void __launch_bounds__(256) select_rows_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                                                          const float* __restrict__ bound, const Norms* __restrict__ norms, const uint2* __restrict__ list,
                                                          int32_t* __restrict__ count, int64_t cap, int32_t* __restrict__ ids) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int32_t* st = steps + (int64_t) t * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + (int64_t) t * cap;
    if (n_kv <= width) {
        for (int j = tid; j < n_kv; j += 256) out[j] = j;
        return;
    }
    __shared__ uint32_t s_map[2 * WORDS];                    // the histograms, then the two bit maps
    __shared__ uint32_t s_share[16], s_block[ROOM], s_key[ROOM], s_near;
    const int tail = n_kv - n_bid * R, cells = width - tail, need = (cells + R - 1) / R, n = count[t];
    // the error of a score: of the fp16 operands, and of the sums' rounding (2^-15 of the norms, over a hundred times what 128 terms can lose)
    float4 q[IDX_HEADS];
    float err = 0.0f;
    const float key = sqrtf(norms->key), lost = sqrtf(norms->lost);
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        q[h] = *reinterpret_cast<const float4*>(q_idx + ((int64_t) t * IDX_HEADS + h) * IDX_DIM + lane * 4);
        const float4 v = q[h];
        const float lx = half_lost(v.x), ly = half_lost(v.y), lz = half_lost(v.z), lw = half_lost(v.w);
        const float qn = sqrtf(lanes::lane_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w)), ql = sqrtf(lanes::lane_sum(lx * lx + ly * ly + lz * lz + lw * lw));
        err += ql * key + (qn + ql) * lost + qn * key * 3.0517578125e-5f;
    }
    const float band = 2.001f * err;
    bool full = n < need || n > ROOM || !(band < 1e30f);
    if (!full) {
        uint2 e[PER];
#pragma unroll
        for (int u = 0; u < PER; ++u) e[u] = tid + u * 256 < n ? list[(int64_t) t * ROOM + tid + u * 256] : make_uint2(0u, 0u);
        int above;
        const float at = __uint_as_float(rank_key([&](auto&& put) {
#pragma unroll
            for (int u = 0; u < PER; ++u)
                if (tid + u * 256 < n) put(e[u].x);
        }, (uint32_t) need, s_map, s_share, above));
        const float lo = at - band, hi = at + band;
        full = bound[t] >= 0.0f && !(lo > bound[t]);
        if (!full) {
            for (int i = tid; i < 2 * WORDS; i += 256) s_map[i] = 0;
            if (tid == 0) { s_near = 0; s_share[0] = 0; }
            lanes::lds_barrier();
            uint32_t sure = 0;
#pragma unroll
            for (int u = 0; u < PER; ++u) {
                if (tid + u * 256 >= n) continue;
                const float a = __uint_as_float(e[u].x);
                if (a >= lo && a <= hi) s_block[atomicAdd(&s_near, 1u)] = e[u].y;
                sure += a > hi;
            }
            sure = lanes::lane_sum(sure);
            if (lane == 0) atomicAdd(&s_share[0], sure);
            lanes::lds_barrier();
            const int near = (int) s_near, in = (int) s_share[0];
            for (int i = wave; i < near; i += 8) {
                const float s = exact_score(pooled + (int64_t) s_block[i] * IDX_DIM, q, lane);
                if (lane == 0) s_key[i] = __float_as_uint(s);
            }
            lanes::lds_barrier();
            const uint32_t cut = rank_key([&](auto&& put) { for (int i = tid; i < near; i += 256) put(s_key[i]); }, (uint32_t) (need - in), s_map, s_share, above);
            for (int i = tid; i < 2048; i += 256) s_map[i] = 0;
            lanes::lds_barrier();
            const auto set = [&](int map, uint32_t b) { atomicOr(&s_map[map * WORDS + (b >> 5)], 1u << (b & 31u)); };
#pragma unroll
            for (int u = 0; u < PER; ++u)
                if (tid + u * 256 < n && __uint_as_float(e[u].x) > hi) set(0, e[u].y);
            for (int i = tid; i < near; i += 256)
                if (s_key[i] >= cut) set(s_key[i] > cut ? 0 : 1, s_block[i]);
            lanes::lds_barrier();
            write_cells(s_map, s_map + WORDS, s_share, cells - (in + above) * R, n_bid, tail, width, out);
        }
    }
    if (full && tid == 0) count[t] = -1;
}

/// The queries marked -1: the FP32 score of every block, in each of four passes.  The other queries' blocks end at once.
__global__ void __launch_bounds__(256) select_full_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                                                          const int32_t* __restrict__ count, int64_t cap, int32_t* __restrict__ ids) {
    const int t = blockIdx.x;
    if (count[t] != -1) return;
    __shared__ uint32_t s_map[2 * WORDS], s_share[16];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int32_t* st = steps + (int64_t) t * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth], tail = n_kv - n_bid * R, cells = width - tail, need = (cells + R - 1) / R;
    float4 q[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) q[h] = *reinterpret_cast<const float4*>(q_idx + ((int64_t) t * IDX_HEADS + h) * IDX_DIM + lane * 4);
    const auto each = [&](auto&& put) {
        for (int b = wave; b < n_bid; b += 8) {
            const float s = exact_score(pooled + (int64_t) b * IDX_DIM, q, lane);
            if (lane == 0) put(__float_as_uint(s), b);
        }
    };
    int above;
    const uint32_t cut = rank_key([&](auto&& put) { each([&](uint32_t k, int) { put(k); }); }, (uint32_t) need, s_map, s_share, above);
    for (int i = tid; i < 2 * WORDS; i += 256) s_map[i] = 0;
    lanes::lds_barrier();
    each([&](uint32_t k, int b) { if (k >= cut) atomicOr(&s_map[(k > cut ? 0 : WORDS) + (b >> 5)], 1u << (b & 31)); });
    lanes::lds_barrier();
    write_cells(s_map, s_map + WORDS, s_share, cells - above * R, n_bid, tail, width, ids + (int64_t) t * cap);
}
#endif

}  // namespace

bool qsa_prompt_select_on(int64_t max_blocks) {
#if defined(__HIPCC__)
    static const bool on = [] {
        const char* w = std::getenv("STRATA_SELECT_WMMA");
        if (std::getenv("STRATA_SELECT_OLD") != nullptr || (w != nullptr && (w[0] == 0 || w[0] == '0'))) return false;
        int cards = 0;
        bool all = hipGetDeviceCount(&cards) == hipSuccess && cards > 0;
        for (int d = 0; all && d < cards; ++d) {   // the cards this file has matrix-core code for
            hipDeviceProp_t p{};
            all = hipGetDeviceProperties(&p, d) == hipSuccess && std::strncmp(p.gcnArchName, "gfx120", 6) == 0;
        }
        (void) hipGetLastError();
        return all;
    }();
    return on && max_blocks <= MAX_BLOCKS;
#else
    (void) max_blocks;
    return false;
#endif
}

uint64_t qsa_prompt_select_bytes(int64_t nq) {
#if defined(__HIPCC__)
    return Scratch(nullptr, nq).bytes;
#else
    (void) nq;
    return 0;
#endif
}

bool qsa_prompt_select(const float* pooled, const float* q_idx, const int32_t* steps, int64_t nq, int64_t n_bid_last, int64_t cap, const QsaShapes& s,
                       int32_t* ids, void* scratch, void* stream) {
#if defined(__HIPCC__)
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || s.idx_top_k != core::kCompiledGeometry.idx_top_k ||
        nq > kPromptSelectRows || n_bid_last >= MAX_BLOCKS || cap < s.idx_top_k + s.idx_block - 1)
        return false;
    const Scratch m(scratch, nq);
    const cudaStream_t cs = (cudaStream_t) stream;
    const int n = (int) nq;
    const unsigned tiles = (unsigned) ((nq + 15) / 16);
    if (n_bid_last * R + R > s.idx_top_k + s.idx_block - 1) {   // (else each query takes every cell)
        cudaMemsetAsync(m.norms, 0, sizeof(Norms), cs);
        select_norms_kernel<<<(unsigned) ((n_bid_last + 255) / 256), 256, 0, cs>>>(pooled, n_bid_last, m.norms);
        select_bound_kernel<<<tiles, 256, 0, cs>>>(pooled, q_idx, steps, n, m.count, m.bound);
        select_list_kernel<<<dim3(tiles, (unsigned) ((n_bid_last + 64 * RUN - 1) / (64 * RUN))), 128, 0, cs>>>(pooled, q_idx, steps, n, m.bound, m.count, m.list);
    }
    select_rows_kernel<<<(unsigned) nq, 256, 0, cs>>>(pooled, q_idx, steps, m.bound, m.norms, m.list, m.count, cap, ids);
    if (n_bid_last * R + R > s.idx_top_k + s.idx_block - 1) select_full_kernel<<<(unsigned) nq, 256, 0, cs>>>(pooled, q_idx, steps, m.count, cap, ids);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) { std::fprintf(stderr, "qsa_prompt_select: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
#else
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) n_bid_last; (void) cap; (void) s; (void) ids; (void) scratch; (void) stream;
    return false;
#endif
}

}  // namespace strata::kernels
