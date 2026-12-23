// nano_planes.cu - NemoChonk-Nano's output head in two halves, so the drafter reads half of the trunk's rows instead of a copy.
//
// A Q8_0 row (K / 32 blocks of an fp16 scale d and 32 int8 q) keeps its bytes, in two places of the same
// allocation: first A + D of all rows, then L of all rows.
//     A  the upper 4 bits of q   16 bytes a block   byte j of word k: the values 8 k + j (low half) and 8 k + 4 + j (high half)
//     D  the scales               2 bytes
//     L  the lower 4 bits        16 bytes           as A
// The window's head reads all of it, in nano_q8x.cu's own order of operations: the same bits as the Q8_0 rows give.  The drafter's
// head reads A + D, 18 bytes of 34, as many as a Q4_0 copy has: q' = the middle of the 16 values q can have there.
#include "nano_kernels.cuh"
#include "nano_planes.hpp"
#include "../kernels/cuda/lane_ops.cuh"

#include <cstdio>
#include <type_traits>

namespace strata::nano::nk {
namespace {
namespace lanes = strata::kernels::lanes;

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

// Q8_0 rows (Q: row row0 first) -> the two parts, one block a row
__global__ void __launch_bounds__(128) k_px_make(const uint8_t* __restrict__ Q, uint8_t* __restrict__ W, int K, int row0, int N) {
    const int row = row0 + (int) blockIdx.x;
    if (row >= N) return;
    const int nblk = K >> 5;
    const uint8_t* s = Q + (size_t) blockIdx.x * nblk * 34;
    uint8_t* p = W + (size_t) row * nblk * (kBlkA + kBlkD);
    uint8_t *pd = p + nblk * kBlkA, *pl = W + (size_t) N * nblk * (kBlkA + kBlkD) + (size_t) row * nblk * kBlkA;
    for (int i = threadIdx.x; i < nblk * 16; i += blockDim.x) {   // a byte of A and of L a thread
        const uint8_t* q = s + (i >> 4) * 34 + 2 + (i >> 2 & 3) * 8 + (i & 3);
        p[i] = (uint8_t) (q[0] >> 4 | (q[4] & 0xF0u));
        pl[i] = (uint8_t) ((q[0] & 0x0Fu) | (q[4] & 0x0Fu) << 4);
    }
    for (int i = threadIdx.x; i < nblk; i += blockDim.x) reinterpret_cast<uint16_t*>(pd)[i] = *reinterpret_cast<const uint16_t*>(s + i * 34);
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
size_t nano_planes_act_bytes(int T) { return (size_t) T * sizeof(PlanesAct); }

bool nano_planes_make(const void* Q, void* W, int K, int N, int row0, int rows, cudaStream_t st) {
    if (!nano_planes_shape(K, N) || row0 < 0 || rows < 1 || rows > N - row0) return false;
    px_clear();
    k_px_make<<<(unsigned) rows, 128, 0, st>>>(static_cast<const uint8_t*>(Q), static_cast<uint8_t*>(W), K, row0, N);
    return px_ok("make");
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

}  // namespace strata::nano::nk
