// nano_trunk.cu - NemoChonk-Nano: products of a trunk file's matrices (trunk_format.hpp): FP8 (E4M3, a power of two for 32 values), and the BF16 ones beside them.
// Rows of activations are fp16 (nano_act_f16) or F32.
//
// What rounds: a product's F32 sums, its result when it is stored in 16 bits, and the inputs of an FP8 matrix, which the model has in FP8 too.
// The reference's rule (NemoChonk-Preview, mxfp8_utils.py _mxfp8_e4m3_quantize_torch) for 32 inputs, which it has in bf16:
//   2^s with s = ceil(log2(largest / 448)); x -> x / 2^s to the nearest E4M3 number, ties to the even one.
//
// A decode product (1..8 rows) is one launch.  Which wave and lane adds which weight, and in which order, is fixed for a type: a row's bits
// depend neither on the rows beside it nor on the layout.  A prompt's product widens the weights to fp16 for the matrix cores.
#include "nano_kernels.cuh"
#include "strata/nano/trunk_format.hpp"
#include "strata/nano/weight_slice.hpp"
#include "../prefill/wmma_gemm.h"
#include "../kernels/cuda/lane_ops.cuh"   // (on HIP with hip_unsloth_wmma.hpp: GemmParts)

#include <algorithm>
#include <cstdio>
#include <type_traits>

namespace strata::nano::nk {
namespace lanes = strata::kernels::lanes;
namespace {

// a conversion of its own: v_fma_mix, which a product may become, takes an fp16 denormal as 0
__device__ __forceinline__ float tk_own(float x) {
#if STRATA_LANE_OPS_AMD && defined(__HIP_DEVICE_COMPILE__)
    __asm__("" : "+v"(x));
#endif
    return x;
}
__device__ __forceinline__ float tk_half(uint32_t bits16) {
    const uint16_t r = (uint16_t) bits16;
    half h;
    __builtin_memcpy(&h, &r, 2);
    return tk_own(__half2float(h));
}
__device__ __forceinline__ void tk_half2(uint32_t pair, float* v) { v[0] = tk_half(pair & 0xFFFFu); v[1] = tk_half(pair >> 16); }
__device__ __forceinline__ uint32_t tk_to_half_raw(float x) {
    const half h = __float2half(x);
    uint16_t r;
    __builtin_memcpy(&r, &h, 2);
    return r;
}
__device__ __forceinline__ uint32_t tk_to_half(float x) { return tk_to_half_raw(lanes::clamp_half(x)); }   // the largest finite value instead of an infinity
__device__ __forceinline__ float tk_relu2(float s, float act, float inv_act) {
    const float c = s > 0.0f ? act * tanhf(s * inv_act) : 0.0f;
    return c * c;
}
/// 2^(the exponent of x), 0 for 0
__device__ __forceinline__ float tk_pow2(float x) { return __uint_as_float(__float_as_uint(x) & 0x7F800000u); }

/// the larger of two (of which a NaN is one)
__device__ __forceinline__ float tk_max(float a, float b) {
#if STRATA_LANE_OPS_AMD && defined(__GFX12__)
    return __builtin_elementwise_maximum(a, b);
#else
    return fmaxf(a, b);
#endif
}
/// trunk_fp8_pair of an FP8 word's bytes 0 and 1, and of its bytes 2 and 3
__device__ __forceinline__ void tk_fp8_word(uint32_t q, uint32_t& lo, uint32_t& hi) {
    // each byte into the upper half of 16 bits, zeros below
#if STRATA_LANE_OPS_AMD && defined(__HIP_DEVICE_COMPILE__)
    const uint32_t a = __builtin_amdgcn_perm(0u, q, 0x010C000Cu), b = __builtin_amdgcn_perm(0u, q, 0x030C020Cu);
#else
    const uint32_t a = (q & 0xFFu) << 8 | (q & 0xFF00u) << 16, b = (q >> 8 & 0xFF00u) | (q & 0xFF000000u);
#endif
    lo = (a & 0x80008000u) | (a >> 1 & 0x3F803F80u);
    hi = (b & 0x80008000u) | (b >> 1 & 0x3F803F80u);
}
/// The reference's rounding of an FP8 matrix's inputs, in F32.  V values a lane, 32 / V neighbouring lanes hold a block's 32.  t + v - t with
/// t = 1.5 * 2^k rounds v to F32's step at 2^k, ties to even: 8 bits of v for the bf16 the reference rounds from, then 4 bits, or the step
/// of E4M3's denormals, which is that of the block's smallest normal number.  A zero may lose its sign; a NaN or an infinity gives a NaN.
template <int V>
__device__ __forceinline__ void tk_fp8_round(float* v) {
    constexpr float C8 = 98304.0f, C4 = 1572864.0f;   // 1.5 * 2^16, 1.5 * 2^20
    float a = fabsf(v[0]);
#pragma unroll
    for (int i = 1; i < V; ++i) a = tk_max(a, fabsf(v[i]));
    a = __uint_as_float(lanes::lane_umax<16 / V>(__float_as_uint(a)));   // (none is negative: they compare as their bits)
    const float ta = tk_pow2(a);
    a = fmaf(ta, -C8, fmaf(ta, C8, a));                    // (the largest value rounded is the largest rounded value)
    // 2^(s + 8): the exponent of `a`, one more above 1.75 = 448 / 256
    const float top = __uint_as_float((__float_as_uint(a) + 0x1FFFFFu) & 0x7F800000u), low = top * 0x1p-14f;   // low = 2^(s - 6)
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const float t = tk_pow2(v[i]), x = fmaf(t, -C8, fmaf(t, C8, v[i])), u = fmaxf(t, low);
        v[i] = fmaf(u, -C4, fmaf(u, C4, x));
    }
}

struct TkOut {
    float* f32;          ///< [T][N] or null
    uint16_t* h16;       ///< [T][N] fp16 or null
    NanoSplit6 sp;       ///< used when both are null
    float act, inv_act;  ///< act > 0: the clamped ReLU^2 of the sum
};
enum TkTo { kAny, kF32, kHalf, kSplit, kF32Act, kHalfAct };   // the output as a constant; kAny reads TkOut
constexpr bool tk_act(TkTo to) { return to == kF32Act || to == kHalfAct; }

template <TkTo TO>
__device__ __forceinline__ void tk_store(const TkOut& o, int m, int N, int col, float s) {
    if (tk_act(TO) || (TO == kAny && o.act > 0.0f)) s = tk_relu2(s, o.act, o.inv_act);
    if (TO == kF32 || TO == kF32Act || (TO == kAny && o.f32 != nullptr)) o.f32[(size_t) m * N + col] = s;
    else if (TO == kHalf || TO == kHalfAct || (TO == kAny && o.h16 != nullptr)) o.h16[(size_t) m * N + col] = (uint16_t) tk_to_half(s);
    else {
        int i = 0;
        while (i < 5 && col >= o.sp.d[i]) col -= o.sp.d[i++];
        const size_t at = (size_t) m * o.sp.d[i] + col;
        if ((o.sp.wide >> i) & 1u) reinterpret_cast<float*>(o.sp.o[i])[at] = s;
        else if ((o.sp.half >> i) & 1u) reinterpret_cast<uint16_t*>(o.sp.o[i])[at] = (uint16_t) tk_to_half(s);
        else {   // bf16
            const uint32_t b = __float_as_uint(s);
            reinterpret_cast<uint16_t*>(o.sp.o[i])[at] = (b & 0x7FFFFFFFu) > 0x7F800000u ? (uint16_t) ((b >> 16) | 64u) : (uint16_t) ((b + ((b >> 16) & 1u) + 0x7FFFu) >> 16);
        }
    }
}

// ---- decode.  A lane's loads are 4 weights each.  U loads a row are on their way before their arithmetic.
template <bool A32>
struct TkX {   // 4 activations as they are in memory
    std::conditional_t<A32, float4, uint2> x;
    __device__ __forceinline__ void get(float* v) const {
        if constexpr (A32) { v[0] = x.x; v[1] = x.y; v[2] = x.z; v[3] = x.w; }
        else { tk_half2(x.x, v); tk_half2(x.y, v + 2); }
    }
};

// FP8: 4 waves share a row's bundles of 4 blocks (8 lanes a block), ROWS rows a thread block.  A block's 32 products are summed, then scaled.
constexpr int kFp8Waves = 4;
template <int M, int ROWS, int U, bool A32, TkTo TO>
__device__ __forceinline__ void tk_fp8_rows(const uint8_t* __restrict__ W, const void* __restrict__ A, const TkOut& out, int K, int N, int NC, int block) {
    const int lane = threadIdx.x & 31, w = lanes::lane_read((int) (threadIdx.x >> 5), 0), row0 = block * ROWS, bundles = K >> 7;   // (w: one for the wave, so branches are too)
    const int sub = lane >> 3, word = lane & 7;
    const size_t row_bytes = trunk_fp8_row_bytes(K);
    const uint8_t* wr[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) wr[r] = W + (size_t) (row0 + (row0 + r < N ? r : 0)) * row_bytes;
    const TkX<A32>* am = static_cast<const TkX<A32>*>(A) + sub * 8 + word;
    const int K4 = K >> 2;
    float acc[M][ROWS] = {};
    for (int b = w; b < bundles; b += kFp8Waves * U) {
        TkX<A32> x[U][M];
        uint32_t q[U][ROWS], e[U][ROWS];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int bb = b + u * kFp8Waves;
            if (bb < bundles) {
#pragma unroll
                for (int m = 0; m < M; ++m) x[u][m] = am[bb * 32 + m * K4];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    q[u][r] = reinterpret_cast<const uint32_t*>(wr[r])[bb * 32 + lane];
                    e[u][r] = reinterpret_cast<const uint32_t*>(wr[r] + K)[bb];
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u * kFp8Waves < bundles) {
                float a[M][4], h[ROWS][4], d[ROWS];
#pragma unroll
                for (int m = 0; m < M; ++m) { x[u][m].get(a[m]); tk_fp8_round<4>(a[m]); }
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    uint32_t lo, hi;
                    tk_fp8_word(q[u][r], lo, hi);
                    tk_half2(lo, h[r]);
                    tk_half2(hi, h[r] + 2);
                    d[r] = ldexpf(1.0f, (int) (e[u][r] << (24 - 8 * sub)) >> 24);
                }
#pragma unroll
                for (int m = 0; m < M; ++m)
#pragma unroll
                    for (int r = 0; r < ROWS; ++r)
                        acc[m][r] = fmaf(d[r], fmaf(h[r][3], a[m][3], fmaf(h[r][2], a[m][2], fmaf(h[r][1], a[m][1], h[r][0] * a[m][0]))), acc[m][r]);
            }
        }
    }
    static_assert(M * ROWS <= 32);
    constexpr int P = lanes::pow2_ceil(M * ROWS), SH = lanes::tshift<P>();
    __shared__ float part[kFp8Waves][P];
    float v[P] = {};
#pragma unroll
    for (int i = 0; i < M * ROWS; ++i) v[i] = acc[i / ROWS][i % ROWS];
    const float mine = lanes::tsum<P>(v, lane);
    if ((lane & ((1 << SH) - 1)) == 0) part[w][lane >> SH] = mine;
    lanes::lds_barrier();
    const int i = threadIdx.x;
    if (i >= M * ROWS) return;
    const int col = row0 + i % ROWS;
    if (col >= N) return;
    float s = part[0][i];
#pragma unroll
    for (int k = 1; k < kFp8Waves; ++k) s += part[k][i];
    tk_store<TO>(out, i / ROWS, NC, col, s);
}

// BF16: a wave has ROWS rows of its own; its 32 lanes take 4 weights each in turn (the order of qx_bf16_rows in nano_q8x.cu).  Into split buffers from column col0
constexpr int kBf16Waves = 4;
template <int M, int ROWS, int U>
__device__ __forceinline__ void tk_bf16_rows(const uint16_t* __restrict__ W, const void* __restrict__ A, const TkOut& out, int K, int N, int col0, int block) {
    const int lane = threadIdx.x & 31, row0 = (block * kBf16Waves + lanes::lane_read((int) (threadIdx.x >> 5), 0)) * ROWS, K4 = K >> 2, steps = K >> 7;
    if (row0 >= N) return;
    const uint2* wr[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) wr[r] = reinterpret_cast<const uint2*>(W + (size_t) (row0 + (row0 + r < N ? r : 0)) * K);
    const TkX<false>* am = static_cast<const TkX<false>*>(A);
    float acc[M][ROWS] = {};
    for (int i = 0; i < steps; i += U) {
        uint2 q[U][ROWS];
        TkX<false> x[U][M];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (i + u < steps) {
                const int j = (i + u) * 32 + lane;
#pragma unroll
                for (int m = 0; m < M; ++m) x[u][m] = am[j + m * K4];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) q[u][r] = wr[r][j];
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (i + u < steps) {
                float a[M][4];
#pragma unroll
                for (int m = 0; m < M; ++m) x[u][m].get(a[m]);
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const uint2 p = q[u][r];
                    const float w0 = __uint_as_float(p.x << 16), w1 = __uint_as_float(p.x & 0xFFFF0000u), w2 = __uint_as_float(p.y << 16), w3 = __uint_as_float(p.y & 0xFFFF0000u);
#pragma unroll
                    for (int m = 0; m < M; ++m) acc[m][r] = fmaf(a[m][3], w3, fmaf(a[m][2], w2, fmaf(a[m][1], w1, fmaf(a[m][0], w0, acc[m][r]))));
                }
            }
        }
    }
    static_assert(M * ROWS <= 32);
    constexpr int P = lanes::pow2_ceil(M * ROWS), SH = lanes::tshift<P>();
    float v[P] = {};
#pragma unroll
    for (int i = 0; i < M * ROWS; ++i) v[i] = acc[i / ROWS][i % ROWS];
    const float s = lanes::tsum<P>(v, lane);
    const int i = lane >> SH, row = row0 + i % ROWS;
    if ((lane & ((1 << SH) - 1)) != 0 || i >= M * ROWS || row >= N) return;
    tk_store<kSplit>(out, i / ROWS, 0, col0 + row, s);
}

// the layouts the products take (nano_trunk_force_layout has the others)
constexpr int fp8_rows(int) { return 4; }
constexpr int fp8_u(int) { return 1; }
constexpr int bf16_rows(int) { return 2; }
constexpr int bf16_u(int M) { return M <= 3 ? 4 : 2; }

template <int M, int ROWS, int U, bool A32, TkTo TO>
__global__ void __launch_bounds__(kFp8Waves * 32) k_trunk_fp8(const uint8_t* __restrict__ W, const void* __restrict__ A, const TkOut out, int K, int N) {
    tk_fp8_rows<M, ROWS, U, A32, TO>(W, A, out, K, N, N, (int) blockIdx.x);
}
// one product whose columns 0 .. N8 - 1 are the FP8 matrix's and the next NB the BF16 one's (blocks 0 .. gb - 1), into split buffers
template <int M>
__global__ void __launch_bounds__(kFp8Waves * 32) k_trunk_fp8_bf16(const uint8_t* __restrict__ W8, const uint16_t* __restrict__ WB, const void* __restrict__ A, const TkOut out, int K,
                                                                   int N8, int NB, int gb) {
    static_assert(kFp8Waves == kBf16Waves);
    const int b = (int) blockIdx.x;
    if (b < gb) tk_bf16_rows<M, bf16_rows(M), bf16_u(M)>(WB, A, out, K, NB, N8, b);
    else tk_fp8_rows<M, fp8_rows(M), fp8_u(M), false, kSplit>(W8, A, out, K, N8, 0, b - gb);
}

using TkFn = void (*)(const uint8_t*, const void*, const TkOut, int, int);
int g_layout = -1;   // tests: 0 .. kTrunkLayouts - 1
/// the kernel of M rows, and its matrix rows a thread block
template <int M>
TkFn tk_pick(const TkOut& o, bool a32, int& rows) {
    constexpr int R = fp8_rows(M), U = fp8_u(M), R5 = M <= 4 ? 8 : 1;
    rows = R;
    if (a32) return o.f32 != nullptr && !(o.act > 0.0f) ? k_trunk_fp8<M, R, U, true, kF32> : nullptr;
    static_assert(kTrunkLayouts == 6);
    switch (g_layout) {
    case 0: rows = 1; return k_trunk_fp8<M, 1, 2, false, kAny>;
    case 1: rows = 2; return k_trunk_fp8<M, 2, 1, false, kAny>;
    case 2: rows = 2; return k_trunk_fp8<M, 2, 2, false, kAny>;
    case 3: rows = 4; return k_trunk_fp8<M, 4, 1, false, kAny>;
    case 4: rows = 4; return k_trunk_fp8<M, 4, 2, false, kAny>;
    case 5: rows = R5; return k_trunk_fp8<M, R5, 1, false, kAny>;
    default: break;
    }
    if (o.act > 0.0f) return o.f32 != nullptr ? k_trunk_fp8<M, R, U, false, kF32Act> : o.h16 != nullptr ? k_trunk_fp8<M, R, U, false, kHalfAct> : nullptr;
    return o.f32 != nullptr ? k_trunk_fp8<M, R, U, false, kF32> : o.h16 != nullptr ? k_trunk_fp8<M, R, U, false, kHalf> : k_trunk_fp8<M, R, U, false, kSplit>;
}
TkFn tk_pick_t(const TkOut& o, bool a32, int T, int& rows) {
    switch (T) {
    case 1: return tk_pick<1>(o, a32, rows);
    case 2: return tk_pick<2>(o, a32, rows);
    case 3: return tk_pick<3>(o, a32, rows);
    case 4: return tk_pick<4>(o, a32, rows);
    case 5: return tk_pick<5>(o, a32, rows);
    case 6: return tk_pick<6>(o, a32, rows);
    case 7: return tk_pick<7>(o, a32, rows);
    default: return tk_pick<8>(o, a32, rows);
    }
}
/// `go`'s launch failed: said here (an error from before is not this launch's)
template <typename Go>
bool tk_launch(const char* what, int N, int K, int T, const Go& go) {
    if (cudaPeekAtLastError() == cudaErrorNotReady) cudaGetLastError();   // a stream query's answer
    const bool clean = cudaPeekAtLastError() == cudaSuccess;
    go();
    const cudaError_t e = cudaPeekAtLastError();
    if (!clean || e == cudaSuccess) return true;
    (void) cudaGetLastError();
    std::fprintf(stderr, "[nano] %s (N %d K %d T %d): %s\n", what, N, K, T, cudaGetErrorString(e));
    return false;
}
TkOut tk_out(uint16_t* h16, float* f32, const NanoSplit6* split, float act) {
    TkOut o{};
    o.f32 = f32;
    o.h16 = f32 == nullptr && split == nullptr ? h16 : nullptr;
    if (split != nullptr) o.sp = *split;
    o.act = act;
    o.inv_act = act > 0.0f ? 1.0f / act : 0.0f;
    return o;
}
bool tk_decode(const void* A, bool a32, const void* W, int K, int N, int T, const TkOut& o, cudaStream_t st) {
    int rows = 1;
    const TkFn k = tk_pick_t(o, a32, T, rows);
    if (k == nullptr) return false;
    return tk_launch("FP8 product", N, K, T, [&] { k<<<(unsigned) ((N + rows - 1) / rows), 128, 0, st>>>(static_cast<const uint8_t*>(W), A, o, K, N); });
}

// ---- prompts: 8 values a lane, 4 rows a thread, whose loads are all on their way before the first store
constexpr int kWideRows = 4;
__device__ __forceinline__ uint2 tk_scaled4(uint32_t q, float d) {
    uint32_t lo, hi;
    float v[4];
    tk_fp8_word(q, lo, hi);
    tk_half2(lo, v);
    tk_half2(hi, v + 2);
    return make_uint2(tk_to_half_raw(v[0] * d) | tk_to_half_raw(v[1] * d) << 16, tk_to_half_raw(v[2] * d) | tk_to_half_raw(v[3] * d) << 16);
}
template <bool FP8>
__global__ void __launch_bounds__(128) k_trunk_widen(const uint8_t* __restrict__ W, uint4* __restrict__ out, int K, int N) {
    using In = std::conditional_t<FP8, uint2, uint4>;
    const int i = (int) (blockIdx.x * 128 + threadIdx.x), row0 = (int) blockIdx.y * kWideRows;   // the lane's values are 8 i .. 8 i + 7 of a row
    if (i >= K >> 3) return;
    const size_t row_bytes = FP8 ? trunk_fp8_row_bytes(K) : (size_t) K * 2;
    In q[kWideRows];
    int e[kWideRows];
#pragma unroll
    for (int r = 0; r < kWideRows; ++r) {
        const uint8_t* p = W + (size_t) (row0 + (row0 + r < N ? r : 0)) * row_bytes;
        q[r] = reinterpret_cast<const In*>(p)[i];
        if constexpr (FP8) e[r] = reinterpret_cast<const int8_t*>(p + K)[i >> 2];
    }
#pragma unroll
    for (int r = 0; r < kWideRows; ++r) {
        uint4 o;
        if constexpr (FP8) {
            const float d = ldexpf(1.0f, e[r]);
            const uint2 a = tk_scaled4(q[r].x, d), b = tk_scaled4(q[r].y, d);
            o = make_uint4(a.x, a.y, b.x, b.y);
        } else {
            const auto two = [](uint32_t p) { return tk_to_half_raw(__uint_as_float(p << 16)) | tk_to_half_raw(__uint_as_float(p & 0xFFFF0000u)) << 16; };
            o = make_uint4(two(q[r].x), two(q[r].y), two(q[r].z), two(q[r].w));
        }
        if (row0 + r < N) out[(size_t) (row0 + r) * (K >> 3) + i] = o;
    }
}
// n8 * 8 fp16 inputs, whole rows of blocks of 32, to FP8's values (each of them is an fp16 number again; 65536 is stored as 65504)
__global__ void __launch_bounds__(256) k_trunk_round16(const uint4* in, uint4* out, int64_t n8) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n8) return;   // (whole blocks of 32 inputs, so no lane waits for one that has left)
    const uint4 x = in[i];
    float v[8];
    tk_half2(x.x, v); tk_half2(x.y, v + 2); tk_half2(x.z, v + 4); tk_half2(x.w, v + 6);
    tk_fp8_round<8>(v);
    const auto two = [&](int j) { return tk_to_half(v[j]) | tk_to_half(v[j + 1]) << 16; };
    out[i] = make_uint4(two(0), two(2), two(4), two(6));
}
// F32 sums of an up projection: its clamped ReLU^2, rounded as the down projection's inputs, stored as fp16.  Columns a multiple of 128
__global__ void __launch_bounds__(256) k_trunk_act_round(const float4* __restrict__ in, uint2* __restrict__ out, int ldo4, int cols4, float act, float inv_act) {
    const int c = (int) (blockIdx.x * 256 + threadIdx.x), r = (int) blockIdx.y;
    if (c >= cols4) return;
    const float4 x = in[(size_t) r * cols4 + c];
    float v[4] = {tk_relu2(x.x, act, inv_act), tk_relu2(x.y, act, inv_act), tk_relu2(x.z, act, inv_act), tk_relu2(x.w, act, inv_act)};
    tk_fp8_round<4>(v);
    out[(size_t) r * ldo4 + c] = make_uint2(tk_to_half_raw(v[0]) | tk_to_half_raw(v[1]) << 16, tk_to_half_raw(v[2]) | tk_to_half_raw(v[3]) << 16);
}
bool tk_al16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }
void tk_round_rows(const uint16_t* in, uint16_t* out, int64_t n, cudaStream_t st) {
    k_trunk_round16<<<(unsigned) ((n / 8 + 255) / 256), 256, 0, st>>>(reinterpret_cast<const uint4*>(in), reinterpret_cast<uint4*>(out), n / 8);
}
}  // namespace

void nano_trunk_force_layout(int layout) { g_layout = layout; }

void nano_trunk_widen(bool fp8, const void* W, int n0, int n, int K, uint16_t* out, cudaStream_t st) {
    const uint8_t* w = static_cast<const uint8_t*>(W) + (size_t) n0 * (fp8 ? trunk_fp8_row_bytes(K) : (size_t) K * 2);
    const dim3 grid((unsigned) ((K / 8 + 127) / 128), (unsigned) ((n + kWideRows - 1) / kWideRows));
    if (fp8) k_trunk_widen<true><<<grid, 128, 0, st>>>(w, reinterpret_cast<uint4*>(out), K, n);
    else k_trunk_widen<false><<<grid, 128, 0, st>>>(w, reinterpret_cast<uint4*>(out), K, n);
}
void nano_trunk_round_inputs(const uint16_t* in, uint16_t* out, int64_t n, cudaStream_t st) { tk_round_rows(in, out, n, st); }

bool nano_trunk_linear(bool fp8, const __nv_bfloat16* A, const void* W, int K, int N, int T, __nv_bfloat16* C, float* Cf, const NanoSplit6* split, const NanoLinBufs& b,
                       cudaStream_t st, float act, TrunkIn in) {
    if (cudaPeekAtLastError() == cudaErrorNotReady) cudaGetLastError();   // a stream query's answer
    if (W == nullptr || A == nullptr || T < 1 || N < 1 || K % 128 != 0 || !nano_act_f16() || (C == nullptr && Cf == nullptr && split == nullptr)) return false;
    if (T <= kNanoNarrowT) return fp8 && tk_decode(A, false, W, K, N, T, tk_out(reinterpret_cast<uint16_t*>(C), Cf, split, act), st);

    const bool with_act = act > 0.0f;   // an FFN's up projection: C's rows are the FP8 inputs of the down projection
    const uint16_t* a = reinterpret_cast<const uint16_t*>(A);
    const int64_t rows_w = b.deq == nullptr ? 0 : slice_rows(N, K, b.deq_elems);
    if (!nano_prompt_wmma() || rows_w <= 0 || !tk_al16(A) || !tk_al16(b.deq) || !tk_al16(b.f32) || cudaPeekAtLastError() != cudaSuccess) return false;
    if (with_act && (!fp8 || in == TrunkIn::keep || C == nullptr || Cf != nullptr || split != nullptr || N % 128 != 0 || !tk_al16(C) || b.f32_elems < (size_t) std::min<int64_t>(rows_w, N)))
        return false;
    const bool copy = fp8 && in == TrunkIn::keep;   // the rounded inputs go to b.f32, as many rows at a time as it holds
    int tile = copy ? (int) std::min<int64_t>(T, (int64_t) (b.f32_elems * 2 / (size_t) K)) : T;
    if (tile < 1) return false;
    if (fp8 && in == TrunkIn::own) tk_round_rows(a, const_cast<uint16_t*>(a), (int64_t) T * K, st);
    if (copy && tile == T) tk_round_rows(a, reinterpret_cast<uint16_t*>(b.f32), (int64_t) T * K, st);
    uint16_t* deq = reinterpret_cast<uint16_t*>(b.deq);
    for (int64_t n0 = 0; n0 < N; n0 += rows_w) {
        const int n = (int) std::min<int64_t>(rows_w, N - n0);
        nano_trunk_widen(fp8, W, (int) n0, n, K, deq, st);
        if (with_act) tile = (int) std::min<int64_t>(std::min(T, 65535), (int64_t) (b.f32_elems / (size_t) n));
        for (int t0 = 0; t0 < T; t0 += tile) {
            const int tt = std::min(tile, T - t0);
            const uint16_t* x = a + (int64_t) t0 * K;
            if (copy) {
                if (tile != T) tk_round_rows(x, reinterpret_cast<uint16_t*>(b.f32), (int64_t) tt * K, st);
                x = reinterpret_cast<const uint16_t*>(b.f32);
            }
            bool ok;
            if (with_act) {
                ok = strata_wmma_gemm_f16(x, deq, b.f32, tt, n, K, n, 0.0f, st);
                if (ok) k_trunk_act_round<<<dim3((unsigned) ((n / 4 + 255) / 256), (unsigned) tt), 256, 0, st>>>(reinterpret_cast<const float4*>(b.f32),
                    reinterpret_cast<uint2*>(C + (int64_t) t0 * N + n0), N / 4, n / 4, act, 1.0f / act);
            } else if (Cf != nullptr) {
                ok = strata_wmma_gemm_f16(x, deq, Cf + (int64_t) t0 * N + n0, tt, n, K, N, 0.0f, st);
            } else {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
                strata::kernels::hip_unsloth::GemmParts y{{C + (split ? 0 : (int64_t) t0 * N)}, {N}, 1u, 0u, (int) n0};
                if (split != nullptr) {
                    for (int i = 0; i < 6; ++i) {
                        const size_t wide = (split->wide >> i) & 1u ? 4 : 2;
                        y.o[i] = split->o[i] == nullptr ? nullptr : reinterpret_cast<uint8_t*>(split->o[i]) + (size_t) t0 * split->d[i] * wide;
                        y.d[i] = split->d[i];
                    }
                    y.half = split->half;
                    y.wide = split->wide;
                }
                ok = strata_wmma_gemm_parts(true, x, deq, y, tt, n, K, st);
#else
                ok = false;
#endif
            }
            if (!ok) {
                std::fprintf(stderr, "[nano] the matrix cores refused a trunk product (N %d K %d T %d, last error %d)\n", N, K, T, (int) cudaPeekAtLastError());
                return false;
            }
        }
    }
    return true;
}

bool nano_trunk_linear_from_f32(const float* A, const void* W, int K, int N, int T, float* C, cudaStream_t st) {
    if (T < 1 || T > kNanoNarrowT || K % 128 != 0 || N < 1 || C == nullptr) return false;
    return tk_decode(A, true, W, K, N, T, tk_out(nullptr, C, nullptr, 0.0f), st);
}

bool nano_trunk_fp8_bf16(const __nv_bfloat16* A, const void* W8, int N8, const void* WB, int NB, const NanoSplit6& split, int K, int T, cudaStream_t st) {
    if (T < 1 || T > kNanoNarrowT || K % 128 != 0 || N8 < 1 || NB < 1 || !nano_act_f16()) return false;
    const auto k = T == 1 ? k_trunk_fp8_bf16<1> : T == 2 ? k_trunk_fp8_bf16<2> : T == 3 ? k_trunk_fp8_bf16<3> : T == 4 ? k_trunk_fp8_bf16<4>
                 : T == 5 ? k_trunk_fp8_bf16<5> : T == 6 ? k_trunk_fp8_bf16<6> : T == 7 ? k_trunk_fp8_bf16<7> : k_trunk_fp8_bf16<8>;
    const int rb = bf16_rows(T) * kBf16Waves, gb = (NB + rb - 1) / rb, r8 = fp8_rows(T);
    return tk_launch("FP8 + BF16 product", N8 + NB, K, T, [&] {
        k<<<(unsigned) (gb + (N8 + r8 - 1) / r8), 128, 0, st>>>(static_cast<const uint8_t*>(W8), static_cast<const uint16_t*>(WB), A, tk_out(nullptr, nullptr, &split, 0.0f), K, N8, NB, gb);
    });
}

}  // namespace strata::nano::nk
