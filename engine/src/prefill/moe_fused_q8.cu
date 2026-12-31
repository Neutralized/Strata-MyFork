// src/prefill/moe_fused_q8.cu - the prompt experts of a Q8_0 / Q8_0 layer on gfx12 (RDNA4) matrix cores, from activations of 16 bits.
// The API and the reasons: include/strata/prefill/moe_fused_q8.hpp.
//
// The weights stay as they are, int8 times the block's fp16 scale.  An activation is 256 z_0 + z_1 times a scale, the two digits int8 planes of their
// own, so v_wmma_i32_16x16x16_iu8 multiplies each plane by the same weights and the int32 dots are exact.  H, the input of the down product, has the
// same form.  64 activations share a scale; of H 32 do, the ones a wave holds.
//
// A work item = 128 weight rows x up to 128 routed rows of one expert, 8 waves: 2 along the weight rows (64 each) x 4 along the routed rows (32
// each).  A stage = 64 values along K: the block copies its weights into local memory, one stage ahead, and a wave takes its activations from the
// card's memory.  gfx12's fragments: A lane l holds A[l % 16][8 (l / 16) + j], B lane l B[8 (l / 16) + j][l % 16] (j = 0..7), C / D lane l
// D[8 (l / 16) + i][l % 16].
#include "strata/prefill/moe_fused_q8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#if STRATA_Q8_PROMPT
namespace strata::prefill::fused {
namespace {
constexpr int N = kMoeEmbd, FF = kMoeFF, WB = 34;            // WB: bytes of a Q8_0 block
constexpr int ROWS = kQ8TileRows, THREADS = 256, LD = 80;    // LD: 64 weights of a row in local memory, 16 more against bank conflicts
constexpr int AB = 144;                                      // 64 activations: the planes of 64 z_0 and of 64 z_1, {d0, d1}, 8 bytes unused
constexpr float MAX = 32639.0f;                              // 127 * 256 + 127: both digits at most 127
constexpr int BLOCKS = 24;                                   // a processor's blocks of a launch: many more than run at once, so that all end together
static_assert(N % ROWS == 0 && 2 * FF % ROWS == 0 && N % 64 == 0 && FF % 64 == 0);

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "prefill Q8_0 experts: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

// c = 256 z_0 + z_1, both in -128 .. 127
__device__ __forceinline__ int low_digit(int c) { return (int) (int8_t) (uint8_t) c; }
__device__ __forceinline__ int high_digit(int c) { return (c - low_digit(c)) >> 8; }

__global__ void __launch_bounds__(THREADS) act_kernel(const float* __restrict__ x, int64_t nblk, uint8_t* __restrict__ xa) {   // a wave per 64 values
    const int lane = threadIdx.x & 31;
    for (int64_t w = (int64_t) blockIdx.x * (THREADS / 32) + threadIdx.x / 32; w < nblk; w += (int64_t) gridDim.x * (THREADS / 32)) {
        uint8_t* out = xa + w * AB;
        const float r0 = x[w * 64 + lane], r1 = x[w * 64 + 32 + lane], v[2] = {isfinite(r0) ? r0 : 0.0f, isfinite(r1) ? r1 : 0.0f};
        float a = fmaxf(fabsf(v[0]), fabsf(v[1]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = a > 0.0f ? (int) fmaxf(-MAX, fminf(MAX, rintf(v[h] * (MAX / a)))) : 0;
            out[32 * h + lane] = (uint8_t) high_digit(c);
            out[64 + 32 * h + lane] = (uint8_t) low_digit(c);
        }
        if (lane == 0) *(float2*) (out + 128) = make_float2(a / MAX, a / MAX);
    }
}

#if defined(__gfx1200__) || defined(__gfx1201__)
#define STRATA_Q8_W12 1
#else
#define STRATA_Q8_W12 0
#endif
// the card's memory by its address space: from a generic pointer a load at an even address is made of 2-byte pieces
#if defined(__HIPCC__)
#define STRATA_Q8_CARD __attribute__((address_space(1)))
#else
#define STRATA_Q8_CARD
#endif
template <class T> __device__ __forceinline__ STRATA_Q8_CARD const T* card(const void* p) { return (STRATA_Q8_CARD const T*) (const T*) p; }
template <class T> __device__ __forceinline__ STRATA_Q8_CARD T* card(void* p) { return (STRATA_Q8_CARD T*) (T*) p; }
typedef int V2 __attribute__((ext_vector_type(2)));
typedef float F4 __attribute__((ext_vector_type(4)));
typedef int V8 __attribute__((ext_vector_type(8)));
typedef uint32_t U4A2 __attribute__((ext_vector_type(4), aligned(2)));   // a Q8_0 block starts at any even address
__device__ __forceinline__ V8 dot16(V2 a, V2 b, V8 c) {
#if STRATA_Q8_W12
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    (void) a; (void) b;
    return c;
#endif
}
__device__ __forceinline__ void barrier() {   // the local memory's stores and loads of before are done
#if STRATA_Q8_W12
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void keep_order() {   // the compiler moves nothing across: all products of a stage at once do not fit the registers
#if STRATA_Q8_W12
    __builtin_amdgcn_sched_barrier(0);
#endif
}

constexpr int MAX_EXPERTS = 1024;
struct Tables { int32_t *off, *ts; int2* tiles; };
Tables tables(void* scratch, int n_expert) {   // fused::group's layout: counts | first rows | fill | first tiles | the tiles, 16-byte aligned
    int32_t* p = (int32_t*) scratch;
    return {p + n_expert, p + 3 * n_expert + 1, (int2*) ((uint8_t*) scratch + ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16)};
}
struct Args {
    Batch b;
    NativeGeom g;
    const int32_t *off, *ts;   // the experts' first rows, their first tiles
    const int2* tiles;         // {expert, first row}, ROWS rows each (q8_tiles)
    const uint8_t* act;
    const int32_t* src;
    uint8_t* h;
    float* dm;
};
// fused::group's tables with tiles of ROWS rows in place of 64: ts and the tiles are written again, from the experts' first rows.  One block.
__global__ void __launch_bounds__(THREADS) tiles_kernel(const int32_t* __restrict__ off, int32_t* __restrict__ ts, int2* __restrict__ tiles, int n_expert) {
    __shared__ int first[MAX_EXPERTS + 1];
    const int tid = threadIdx.x, lane = tid & 31;
#pragma unroll 1
    for (int e = tid; e < n_expert; e += THREADS) first[e] = (off[e + 1] - off[e] + ROWS - 1) / ROWS;
    __syncthreads();
    if (tid < 32) {   // a wave: the sums before, 32 experts at a time
        int base = 0;
#pragma unroll 1
        for (int e0 = 0; e0 < n_expert; e0 += 32) {
            const int c = e0 + lane < n_expert ? first[e0 + lane] : 0;
            int v = c;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) { const int u = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += u; }
            if (e0 + lane < n_expert) first[e0 + lane] = base + v - c;
            base += __shfl_sync(0xffffffffu, v, 31);
        }
        if (lane == 0) first[n_expert] = base;
    }
    __syncthreads();
#pragma unroll 1
    for (int e = tid; e <= n_expert; e += THREADS) {
        ts[e] = first[e];
        if (e == n_expert) break;
        const int row = off[e], n = first[e + 1] - first[e];
#pragma unroll 1
        for (int i = 0; i < n; ++i) tiles[first[e] + i] = make_int2(e, row + i * ROWS);
    }
}

template <bool GU>
__global__ void __launch_bounds__(THREADS) experts_kernel(const Args a) {
    constexpr int NS = (GU ? N : FF) / 64, NFB = (GU ? 2 * FF : N) / ROWS, ALD = NS * AB, HLD = FF / 64 * AB;
    __shared__ __align__(16) uint8_t wt[2][ROWS][LD];
    __shared__ __align__(16) float ws[2][2][ROWS];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wm = wave & 1, wn = wave >> 1, l16 = lane & 15, hi = lane >> 4;
    const int ur = tid >> 1, uj = tid & 1;   // the weight block this thread copies: row ur, half uj of the stage
    const int t0 = a.ts[a.b.e0], work = (a.ts[a.b.e1] - t0) * NFB;
    for (int w = blockIdx.x; w < work; w += gridDim.x) {
        const int2 tl = a.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y;
        const int nrows = min(ROWS, a.off[e + 1] - row0);
        const uint8_t* const blob = a.b.blob[e - a.b.e0];
        const uint8_t* const wrow = GU ? blob + ((ur & 1) ? a.g.up_off : 0) + (size_t) (fb * (ROWS / 2) + (ur >> 1)) * a.g.gu_row   // row r: feature r / 2, gate (even) or up
                                       : blob + a.g.down_off + (size_t) (fb * ROWS + ur) * a.g.d_row;
        U4A2 q0, q1;
        uint16_t qd;
        auto take = [&](int s) {
            const uint8_t* p = wrow + (2 * s + uj) * WB;
            qd = *card<uint16_t>(p);
            q0 = *card<U4A2>(p + 2);
            q1 = *card<U4A2>(p + 18);
        };
        auto put = [&](int buf) {
            uint4* d = reinterpret_cast<uint4*>(&wt[buf][ur][32 * uj]);
            d[0] = make_uint4(q0.x, q0.y, q0.z, q0.w);
            d[1] = make_uint4(q1.x, q1.y, q1.z, q1.w);
            ws[buf][uj][ur] = __half2float(__ushort_as_half(qd));
        };
        barrier();   // the item before is done with the buffers
        take(0);
        const bool on = 32 * wn < nrows;
        const uint8_t* row[2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int r = row0 + min(32 * wn + 16 * nt + l16, nrows - 1);   // past the end: a row that exists
            row[nt] = a.act + (size_t) (GU ? card<int32_t>(a.src)[r] : r) * ALD;
        }
        V2 bq[2][8];
        float2 bx[2];
        auto fetch = [&](int s, V2 (&q)[2][8], float2 (&x)[2]) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int z = 0; z < 2; ++z) {
                    const auto p = card<V2>(row[nt] + s * AB + 64 * z + 8 * hi);
                    q[nt][4 * z] = p[0]; q[nt][4 * z + 1] = p[2]; q[nt][4 * z + 2] = p[4]; q[nt][4 * z + 3] = p[6];
                }
                const auto f = card<float>(row[nt] + s * AB + 128);
                x[nt] = make_float2(f[0], f[1]);
            }
        };
        if (on) fetch(0, bq, bx);
        put(0);
        take(1);
        float acc[4][2][8];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][nt][i] = 0.0f;
#pragma unroll 2
        for (int s = 0; s < NS; ++s) {
            barrier();   // stage s's weights are in buffer s & 1
            V2 nq[2][8];
            float2 nx[2];
            if (on && s + 1 < NS) fetch(s + 1, nq, nx);
            if (on) {
                const int bf = s & 1;
                auto weights = [&](int j, V2& a0, V2& a1, F4& s0, F4& s1) {   // fragment j = 2 mt + h of the stage
                    const int rb = 64 * wm + 16 * (j >> 1), h = j & 1;
                    const V2* p = reinterpret_cast<const V2*>(&wt[bf][rb + l16][32 * h + 8 * hi]);
                    a0 = p[0]; a1 = p[2];
                    const F4* q = reinterpret_cast<const F4*>(&ws[bf][h][rb + 8 * hi]);
                    s0 = q[0]; s1 = q[1];
                };
                V2 NA0, NA1;
                F4 ns0, ns1;
                weights(0, NA0, NA1, ns0, ns1);
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    float t[2][8];   // GU: the stage's sum, before its one activation scale
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const V2 A0 = NA0, A1 = NA1;
                        const float sw[8] = {ns0.x, ns0.y, ns0.z, ns0.w, ns1.x, ns1.y, ns1.z, ns1.w};
                        if (2 * mt + h < 7) weights(2 * mt + h + 1, NA0, NA1, ns0, ns1);   // on their way while this one is multiplied
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const V8 zero = V8{0, 0, 0, 0, 0, 0, 0, 0};
                            auto dot32 = [&](int z, V8 c) { return dot16(A1, bq[nt][4 * z + 2 * h + 1], dot16(A0, bq[nt][4 * z + 2 * h], c)); };
                            const V8 d = dot32(1, dot32(0, zero) * 256);   // 32 products of at most 128 x 32,639
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                if constexpr (GU) {
                                    t[nt][i] = h ? fmaf(sw[i], (float) d[i], t[nt][i]) : sw[i] * (float) d[i];
                                    if (h) acc[mt][nt][i] = fmaf(bx[nt].x, t[nt][i], acc[mt][nt][i]);
                                } else acc[mt][nt][i] = fmaf(sw[i] * (h ? bx[nt].y : bx[nt].x), (float) d[i], acc[mt][nt][i]);
                            }
                        }
                        keep_order();
                    }
                }
            }
            if (s + 1 < NS) {
                put((s + 1) & 1);   // the other buffer: its readers passed this barrier
                if (s + 2 < NS) take(s + 2);
                if (on) {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        bx[nt] = nx[nt];
#pragma unroll
                        for (int j = 0; j < 8; ++j) bq[nt][j] = nq[nt][j];
                    }
                }
            }
        }
        if (!on) continue;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int r = 32 * wn + 16 * nt + l16;
            if constexpr (GU) {   // lanes l and l + 16 hold the 32 features of row r that share a scale: 8 mt + 4 hi + j, the gate in row 2 j, up in 2 j + 1
                float h[4][4], am = 0.0f;
#pragma unroll
                for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float g = acc[mt][nt][2 * j], u = acc[mt][nt][2 * j + 1];
                        h[mt][j] = g / (1.0f + __expf(-g)) * u;
                        am = fmaxf(am, fabsf(h[mt][j]));
                    }
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
                if (r >= nrows) continue;
                const float inv = am > 0.0f ? MAX / am : 0.0f;
                uint8_t* const o = a.h + (size_t) (row0 + r) * HLD + (size_t) fb * AB;
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    uint32_t z0 = 0, z1 = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int c = __float2int_rn(h[mt][j] * inv);
                        z0 |= (uint32_t) (uint8_t) high_digit(c) << (8 * j);
                        z1 |= (uint32_t) (uint8_t) low_digit(c) << (8 * j);
                    }
                    *card<uint32_t>(o + 32 * wm + 8 * mt + 4 * hi) = z0;
                    *card<uint32_t>(o + 64 + 32 * wm + 8 * mt + 4 * hi) = z1;
                }
                if (hi == 0) *card<float>(o + 128 + 4 * wm) = am / MAX;
            } else if (r < nrows) {
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const auto d = card<F4>(a.dm + (size_t) (row0 + r) * N + fb * ROWS + 64 * wm + 16 * mt + 8 * hi);
                    d[0] = F4{acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]};
                    d[1] = F4{acc[mt][nt][4], acc[mt][nt][5], acc[mt][nt][6], acc[mt][nt][7]};
                }
            }
        }
    }
}
int processors() {   // of the current card
    static int n[16] = {};
    int d = 0;
    ck(cudaGetDevice(&d), "device");
    if (n[d & 15] == 0) { cudaDeviceProp p; ck(cudaGetDeviceProperties(&p, d), "device properties"); n[d & 15] = p.multiProcessorCount; }
    return n[d & 15];
}
}  // namespace

void q8_quantize_act(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    if (rows <= 0) return;
    const int64_t nblk = rows * (cols / 64);
    act_kernel<<<(unsigned) std::min<int64_t>((nblk + 7) / 8, 1 << 16), THREADS, 0, (cudaStream_t) stream>>>(x, nblk, (uint8_t*) xa);
    ck(cudaGetLastError(), "activations");
}
void q8_tiles(void* scratch, int n_expert, void* stream) {
    if (n_expert < 1 || n_expert > MAX_EXPERTS) { std::fprintf(stderr, "prefill Q8_0 experts: %d experts\n", n_expert); std::exit(1); }
    const Tables t = tables(scratch, n_expert);
    tiles_kernel<<<1, THREADS, 0, (cudaStream_t) stream>>>(t.off, t.ts, t.tiles, n_expert);
    ck(cudaGetLastError(), "tiles");
}
void q8_experts(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa, const int32_t* src, void* ha, float* dm,
                void* stream) {
    if (b.e1 <= b.e0 || n <= 0) return;
    if (!q8_pair(g.gu_type, g.d_type) || (reinterpret_cast<uintptr_t>(dm) & 15) != 0) {
        std::fprintf(stderr, "prefill Q8_0 experts: types %d / %d, down rows at %p\n", g.gu_type, g.d_type, (void*) dm);
        std::exit(1);
    }
    const Tables t = tables(const_cast<void*>(scratch), n_expert);
    const Args gu{b, g, t.off, t.ts, t.tiles, (const uint8_t*) xa, src, (uint8_t*) ha, dm};
    Args d = gu;
    d.act = (const uint8_t*) ha;
    const cudaStream_t s = (cudaStream_t) stream;
    const int64_t tiles = (n + ROWS - 1) / ROWS + (b.e1 - b.e0), most = (int64_t) processors() * BLOCKS;   // the most tiles these experts can have
    experts_kernel<true><<<(unsigned) std::min<int64_t>(tiles * (2 * FF / ROWS), most), THREADS, 0, s>>>(gu);
    experts_kernel<false><<<(unsigned) std::min<int64_t>(tiles * (N / ROWS), most), THREADS, 0, s>>>(d);
    ck(cudaGetLastError(), "experts");
}
}  // namespace strata::prefill::fused
#endif  // STRATA_Q8_PROMPT
