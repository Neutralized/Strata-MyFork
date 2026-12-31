// dec_select.cu - see dec_select.hpp.
//
// Scores: a wave takes one key block (512 bytes, 16 a lane) at a time and keeps the window's query heads in registers; the next block is
// loaded before the present one is multiplied.  The up to 32 products of a block are reduced together (tsum), a head's sum has the bits of a
// shuffle reduction of its own.
// Top-k: a block of 1,024 threads holds a query's keys, a thread 4 .. 68 consecutive ones in registers.  The threshold is found by histograms
// over the range the candidates still span: the first one spreads over the scores' own range, each next one divides the chosen bin by 256.
#include "strata/kernels/dec_select.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/qsa.hpp"

#include <cstdio>
#include <cstdlib>

#include "dec_lanes.cuh"

namespace strata::kernels {
#if STRATA_DEC_AMD
#pragma clang fp contract(off)
namespace {
using namespace dec;
constexpr int ID = 128, IH = 4, R = 4;
static_assert(ID == strata::core::kCompiledGeometry.idx_key_dim && IH == strata::core::kCompiledGeometry.idx_q_heads && R == strata::core::kCompiledGeometry.idx_block);

template <int O>
__device__ __forceinline__ float lane_flip(float v) {   // lane_xor for every O below 32
    if constexpr (O > 16) return lanes::lane_xor<16>(lanes::lane_xor<O - 16>(v));
    else return lanes::lane_xor<O>(v);
}
/// head i's part of the product.  block_scores_multi_kernel leaves the fused adds to the compiler, which starts an even head with x and an
/// odd one with y; the same order here gives the same bits, and with them the same selection.
__device__ __forceinline__ float dot4f(F32x4 a, F32x4 b, int i) {
    return fmaf(a.w, b.w, fmaf(a.z, b.z, i & 1 ? fmaf(a.x, b.x, a.y * b.y) : fmaf(a.y, b.y, a.x * b.x)));
}

constexpr int SC_GRID = 256, SC_WAVES = 4;
/// P: 4 x the queries, the next power of two
template <int P>
__global__ void __launch_bounds__(SC_WAVES * 32) dec_block_scores_kernel(const float* pooled_, const float* dead_, const float* q_, const int32_t* steps_, int nq,
                                                                         long long max_blocks, float* out_) {
    constexpr int NQ = P / IH, SH = lanes::tshift<P>();
    const int lane = threadIdx.x & 31;
    const long long stride = (long long) gridDim.x * SC_WAVES;
    long long b = (long long) blockIdx.x * SC_WAVES + (threadIdx.x >> 5);
    const auto steps = lanes::global_mem(steps_);
    int n_bid[NQ], n_kv[NQ], top = 0, low = INT32_MAX;
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
        n_bid[i] = -1; n_kv[i] = 0;
        if (i < nq) {
            n_bid[i] = steps[i * kStepCount + kStepNBid];
            n_kv[i] = steps[i * kStepCount + kStepNKv];
            top = n_bid[i] > top ? n_bid[i] : top;
            low = n_bid[i] < low ? n_bid[i] : low;
        }
    }
    if (top >= max_blocks) top = (int) max_blocks - 1;
    if (b > top) return;
    const auto q = lanes::global_mem(q_) + lane * 4;
    const auto pooled = lanes::global_mem(pooled_) + lane * 4;
    F32x4 qv[P];
#pragma unroll
    for (int i = 0; i < P; ++i) { qv[i] = F32x4{}; if (i < nq * IH) qv[i] = load<F32x4>(q + i * ID); }
    const F32x4 spare = load<F32x4>(lanes::global_mem(dead_) + lane * 4);
    F32x4 k = load<F32x4>(pooled + b * ID);
    while (b <= top) {
        F32x4 next = k;
        if (b + stride <= top) next = load<F32x4>(pooled + (b + stride) * ID);
        float v[P];
        if (b < low) {
#pragma unroll
            for (int i = 0; i < P; ++i) v[i] = dot4f(k, qv[i], i);
        } else {   // a query's last, unfinished block is scored by the spare
#pragma unroll
            for (int i = 0; i < P; ++i) v[i] = dot4f(b == n_bid[i / IH] ? spare : k, qv[i], i);
        }
        const float d = lanes::tsum<P>(v, lane), r = d > 0.0f ? d : 0.0f;
        float score = ((r + lane_flip<(1 << SH)>(r)) + lane_flip<(2 << SH)>(r)) + lane_flip<(3 << SH)>(r);
        const int i = lane >> (SH + 2);
        if ((lane & ((IH << SH) - 1)) == 0 && i < nq && b <= n_bid[i]) {
            if (b == n_bid[i] && n_kv[i] % R != 0) score += 1e9f;
            lanes::global_mem(out_)[i * max_blocks + b] = score;
        }
        k = next;
        b += stride;
    }
}

__device__ __forceinline__ uint32_t order_key(float s) {   // qsa_select.cu's: a NaN is the smallest, the two zeros are one
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

constexpr int TT = 1024, TW = TT / 32, FOURS = 17;
__global__ void __launch_bounds__(TT) dec_block_topk_kernel(const float* scores, const int32_t* steps_, long long max_blocks, long long cap, int32_t* ids) {
    __shared__ uint32_t hist[4][256], s_a[TW], s_b[TW], s_digit, s_above;
    const long long query = blockIdx.x;
    const auto st = lanes::global_mem(steps_) + query * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    const auto out = lanes::global_mem(ids) + query * cap;
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    if (n_kv <= width) {
        for (int j = t; j < n_kv; j += TT) out[j] = j;
        return;
    }
    const int nb = n_bid + 1, last_w = n_kv - n_bid * R;   // the last, unfinished block has 0 .. 3 cells
    const int fours = (nb + TT * 4 - 1) / (TT * 4), b0 = t * fours * 4;
    const int cnt = nb - b0 < 0 ? 0 : nb - b0 < fours * 4 ? nb - b0 : fours * 4;
    const auto sc = lanes::global_mem(scores) + query * max_blocks + b0;
    uint32_t key[FOURS * 4];   // indexed by constants only (every loop over it is unrolled), so it stays in registers
    // f(j) for the thread's keys, four at a time: it ends with the last ones.  No lambda: its captures would keep the keys in scratch memory
#define STRATA_EACH_KEY(j) _Pragma("unroll") for (int q_ = 0; q_ < FOURS; ++q_) if (q_ * 4 >= cnt) break; else _Pragma("unroll") for (int j = q_ * 4; j < q_ * 4 + 4; ++j) if (j < cnt)
#pragma unroll
    for (int f = 0; f < FOURS; ++f) {
        F32x4 v = {};
        if (f * 4 + 4 <= cnt) v = load<F32x4>(sc + f * 4);
        else if (f * 4 < cnt) {
            v.x = sc[f * 4];
            if (f * 4 + 1 < cnt) v.y = sc[f * 4 + 1];
            if (f * 4 + 2 < cnt) v.z = sc[f * 4 + 2];
        }
        key[f * 4] = order_key(v.x); key[f * 4 + 1] = order_key(v.y); key[f * 4 + 2] = order_key(v.z); key[f * 4 + 3] = order_key(v.w);
    }
    // cells of key j of this thread
    const bool has_last = cnt > 0 && b0 + cnt == nb;
    const int short_at = has_last ? cnt - 1 : -1;
#define STRATA_CELLS(j) ((j) == short_at ? last_w : R)
    uint32_t big = 0, small_inv = 0;   // the largest key, and the largest complement: the smallest key
    STRATA_EACH_KEY(j) {
        if (STRATA_CELLS(j) == 0) continue;
        big = key[j] > big ? key[j] : big;
        small_inv = ~key[j] > small_inv ? ~key[j] : small_inv;
    }
    big = lanes::lane_umax(big); small_inv = lanes::lane_umax(small_inv);
    if (lane == 0) { s_a[wave] = big; s_b[wave] = small_inv; }
    hist[t >> 8][t & 255] = 0;
    lanes::lds_barrier();
    big = lanes::lane_umax(s_a[lane]); small_inv = lanes::lane_umax(s_b[lane]);
    static_assert(TW == 32);
    uint32_t lo = ~small_inv, hi = big, above = 0;   // the threshold lies in [lo, hi]; `above`: the cells whose key is larger than hi
    for (int pass = 0; pass < 4; ++pass) {   // 32 bits, 8 at least a pass
        const uint32_t range = hi - lo;
        const int shift = range > 255u ? 24 - __clz(range) : 0;
        STRATA_EACH_KEY(j) {
            const uint32_t off = key[j] - lo;
            if (off <= range) atomicAdd(&hist[pass][off >> shift], (uint32_t) STRATA_CELLS(j));   // a key below lo wraps past the range
        }
        lanes::lds_barrier();
        uint32_t mine = 0, upto = 0;
        if (t < 256) {   // from the largest digit down: how many cells lie at it and above
            mine = hist[pass][255 - t];
            upto = lanes::lane_scan(mine, lane);
            if (lane == 31) s_a[wave] = upto;
        }
        lanes::lds_barrier();
        if (t < 256) {
            const uint32_t before = above + lanes::lane_sum(lane < wave ? s_a[lane] : 0u) + upto - mine;
            if (before < (uint32_t) width && before + mine >= (uint32_t) width) { s_digit = 255 - t; s_above = before; }
        }
        lanes::lds_barrier();
        lo += s_digit << shift;
        const uint32_t end = lo + ((1u << shift) - 1u);
        hi = end < hi ? end : hi;
        above = s_above;
        if (shift == 0) break;   // s_digit and s_a are written again behind the next pass's barriers only
    }
    const uint32_t thr = lo;
    const int budget = width - (int) above;   // cells at the threshold that fit, the lowest index first
    uint32_t gt = 0, eq = 0;
    STRATA_EACH_KEY(j) {
        if (key[j] > thr) gt += STRATA_CELLS(j);
        else if (key[j] == thr) eq += STRATA_CELLS(j);
    }
    const uint32_t gt_to = lanes::lane_scan(gt, lane), eq_to = lanes::lane_scan(eq, lane);
    if (lane == 31) { s_a[wave] = gt_to; s_b[wave] = eq_to; }
    lanes::lds_barrier();
    const int gt_before = (int) (lanes::lane_sum(lane < wave ? s_a[lane] : 0u) + gt_to - gt);
    const int eq_before = (int) (lanes::lane_sum(lane < wave ? s_b[lane] : 0u) + eq_to - eq);
    int left = budget - eq_before;
    if (left < 0) left = 0;
    int at = gt_before + (eq_before < budget ? eq_before : budget);
    STRATA_EACH_KEY(j) {
        if (key[j] < thr) continue;
        int n = STRATA_CELLS(j);
        if (key[j] == thr) { n = n < left ? n : left; left -= n; }
#pragma unroll
        for (int c = 0; c < R; ++c)
            if (c < n) out[at + c] = (b0 + j) * R + c;
        at += n;
    }
#undef STRATA_EACH_KEY
#undef STRATA_CELLS
}
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}
}  // namespace

bool dec_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks, float* scores, void* stream) {
    if (nq < 1 || nq > 8 || max_blocks < 1 || max_blocks > INT32_MAX / R || !pooled || !dead || !q_idx || !steps || !scores) return false;
    const cudaStream_t st = (cudaStream_t) stream;
#define STRATA_DEC_SCORES(P) dec_block_scores_kernel<P><<<SC_GRID, SC_WAVES * 32, 0, st>>>(pooled, dead, q_idx, steps, (int) nq, (long long) max_blocks, scores)
    if (nq == 1) STRATA_DEC_SCORES(4);
    else if (nq == 2) STRATA_DEC_SCORES(8);
    else if (nq <= 4) STRATA_DEC_SCORES(16);
    else STRATA_DEC_SCORES(32);
#undef STRATA_DEC_SCORES
    check("dec_block_scores");
    return true;
}
bool dec_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap, int32_t* ids, void* stream) {
    if (nq < 1 || max_blocks < 1 || max_blocks > (int64_t) TT * FOURS * 4 || !scores || !steps || !ids) return false;
    dec_block_topk_kernel<<<(unsigned) nq, TT, 0, (cudaStream_t) stream>>>(scores, steps, (long long) max_blocks, (long long) cap, ids);
    check("dec_block_topk");
    return true;
}
bool dec_select_reserve(void* stream) {
    // one step row of zeros (no cells: the kernel returns at once); scores and ids are not touched, but are given valid memory
    int32_t* row = nullptr;
    if (cudaMalloc(&row, kStepCount * sizeof(int32_t)) != cudaSuccess) { cudaGetLastError(); return false; }
    bool ok = cudaMemsetAsync(row, 0, kStepCount * sizeof(int32_t), (cudaStream_t) stream) == cudaSuccess;
    if (ok) {
        dec_block_topk_kernel<<<1, TT, 0, (cudaStream_t) stream>>>((const float*) row, row, 1LL, 1LL, row);
        ok = cudaGetLastError() == cudaSuccess;
    }
    ok = cudaStreamSynchronize((cudaStream_t) stream) == cudaSuccess && ok;
    cudaFree(row);
    return ok;
}
#else
bool dec_block_scores(const float*, const float*, const float*, const int32_t*, int64_t, int64_t, float*, void*) { return false; }
bool dec_block_topk(const float*, const int32_t*, int64_t, int64_t, int64_t, int32_t*, void*) { return false; }
bool dec_select_reserve(void*) { return true; }
#endif
}  // namespace strata::kernels
