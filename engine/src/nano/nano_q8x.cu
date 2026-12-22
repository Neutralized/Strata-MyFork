// nano_q8x.cu - NemoChonk-Nano: Q8_0 weights times bf16 activations, 1..8 tokens, in one launch.
//
// The Qwen path (nano_quant_q8_1 + native_mmvq + a bf16 conversion) first rounds the activations to int8 per 32 values, with an
// fp16 scale.  Here they stay bf16: every weight int8 q is exact in F32, a block's 32 products are summed in F32 and scaled once by
// the block's d (fp16, exact in F32), as the MXFP4 expert kernels do.  Only the F32 sums round.  Three launches become one, and
// the product's columns can go straight into the split GDP buffers.
//
// A warp takes bundles of 4 weight blocks (8 lanes a block, 4 weights a lane), NW warps stride over a row's bundles, ROWS rows a
// block; U bundles are loaded before their arithmetic, so a thread keeps several loads in flight.
#include "nano_kernels.cuh"
#include "../kernels/cuda/lane_ops.cuh"

#include <cstdio>
#include <cstdlib>

namespace strata::nano::nk {
namespace lanes = strata::kernels::lanes;
namespace {

__device__ __forceinline__ float qx_bf(uint32_t bits16) { return __uint_as_float(bits16 << 16); }
__device__ __forceinline__ uint16_t qx_to_bf(float x) {   // nc_f32_to_bf16_dev
    const uint32_t i = __float_as_uint(x);
    return ((i & 0x7FFFFFFFu) > 0x7F800000u) ? (uint16_t) ((i >> 16) | 64u) : (uint16_t) ((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
}
__device__ __forceinline__ uint16_t qx_to_half(float x) {   // nearest even; the largest finite value instead of an infinity, a NaN stays one
    const half h = __float2half(lanes::clamp_half(x));
    uint16_t r;
    __builtin_memcpy(&r, &h, 2);
    return r;
}
__device__ __forceinline__ float qx_half(uint32_t bits16) {
    const uint16_t r = (uint16_t) bits16;
    half h;
    __builtin_memcpy(&h, &r, 2);
    return __half2float(h);
}

struct QxOut {
    float* f32;          ///< [T][N] or null
    uint16_t* bf16;      ///< [T][N] or null
    NanoSplit6 sp;       ///< used when both are null
    float act;           ///< > 0: the clamped ReLU^2 of the sum, (act tanh(x / act))^2 for x > 0, before it is stored
    bool half;           ///< bf16 holds fp16 (nano_act_f16)
    float inv_act;       ///< 1 / act
};
// which of QxOut's outputs a kernel has as a constant; kAny reads them
enum QxTo { kAny, kF32, kHalf, kHalfAct, kSplit };

template <int M, int ROWS, int NW, int U, bool H16, QxTo TO>   // H16: the activations are fp16
__global__ void __launch_bounds__(NW * 32) k_nano_q8x(const uint8_t* __restrict__ W, const uint16_t* __restrict__ A, const QxOut out,
                                                      int K, int N) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int row0 = (int) blockIdx.x * ROWS;
    const int bundles = K >> 7;                       // K is a multiple of 128
    const size_t row_bytes = (size_t) (K >> 5) * 34;
    const int sub = lane >> 3, word = lane & 7;
    const uint8_t* wr[ROWS];                          // the lane's first byte of row r and activation of token m
    const uint16_t* am[M];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) wr[r] = W + (size_t) (row0 + (row0 + r < N ? r : 0)) * row_bytes;
#pragma unroll
    for (int m = 0; m < M; ++m) am[m] = A + (size_t) m * K;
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
                    x[u][m] = *reinterpret_cast<const uint2*>(am[m] + (unsigned) (blk * 32 + word * 4));
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const uint8_t* p = wr[r] + (unsigned) (blk * 34);
                    d[u][r] = *reinterpret_cast<const half*>(p);
                    q[u][r] = *reinterpret_cast<const uint32_t*>(p + 2 + word * 4);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (b + u * NW < bundles) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const int v = (int) q[u][r];
                    const float q0 = (float) ((v << 24) >> 24), q1 = (float) ((v << 16) >> 24), q2 = (float) ((v << 8) >> 24),
                                q3 = (float) (v >> 24);
                    const float df = __half2float(d[u][r]);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        float t = q0 * (H16 ? qx_half(x[u][m].x) : qx_bf(x[u][m].x & 0xFFFFu));
                        t = fmaf(q1, (H16 ? qx_half(x[u][m].x >> 16) : __uint_as_float(x[u][m].x & 0xFFFF0000u)), t);
                        t = fmaf(q2, (H16 ? qx_half(x[u][m].y) : qx_bf(x[u][m].y & 0xFFFFu)), t);
                        t = fmaf(q3, (H16 ? qx_half(x[u][m].y >> 16) : __uint_as_float(x[u][m].y & 0xFFFF0000u)), t);
                        acc[m][r] = fmaf(df, t, acc[m][r]);
                    }
                }
            }
        }
    }
    constexpr int P = lanes::pow2_ceil(M * ROWS), SH = lanes::tshift<P>();
    __shared__ float part[NW][P];
    float v[P] = {};
#pragma unroll
    for (int i = 0; i < M * ROWS; ++i) v[i] = acc[i / ROWS][i % ROWS];
    const float mine = lanes::tsum<P>(v, lane);
    if ((lane & ((1 << SH) - 1)) == 0) part[w][lane >> SH] = mine;
    lanes::lds_barrier();
    const int e = threadIdx.x;
    if (e >= M * ROWS) return;
    const int m = e / ROWS, col = row0 + e % ROWS;
    if (col >= N) return;
    float s = part[0][e];
#pragma unroll
    for (int i = 1; i < NW; ++i) s += part[i][e];
    if (TO == kHalfAct || (TO == kAny && out.act > 0.0f)) {
        const float c = s > 0.0f ? out.act * tanhf(s * out.inv_act) : 0.0f;
        s = c * c;
    }
    if (TO == kF32 || (TO == kAny && out.f32 != nullptr)) {
        out.f32[(size_t) m * N + col] = s;
    } else if (TO == kHalf || TO == kHalfAct || (TO == kAny && out.bf16 != nullptr)) {
        out.bf16[(size_t) m * N + col] = TO != kAny || out.half ? qx_to_half(s) : qx_to_bf(s);
    } else {
        int c = col, i = 0;
        while (i < 5 && c >= out.sp.d[i]) c -= out.sp.d[i++];
        if ((out.sp.wide >> i) & 1u) reinterpret_cast<float*>(out.sp.o[i])[(size_t) m * out.sp.d[i] + c] = s;
        else reinterpret_cast<uint16_t*>(out.sp.o[i])[(size_t) m * out.sp.d[i] + c] = (out.sp.half >> i) & 1u ? qx_to_half(s) : qx_to_bf(s);
    }
}

template <int M, int ROWS, int NW, int U>
void qx_go(const uint8_t* W, const uint16_t* A, const QxOut& o, int K, int N, cudaStream_t st) {
    auto k = o.half ? k_nano_q8x<M, ROWS, NW, U, true, kAny> : k_nano_q8x<M, ROWS, NW, U, false, kAny>;
    if constexpr (ROWS == 2 && NW == 4 && U == 2) {   // nano_q8x_layout's
        if (o.half && o.f32 != nullptr && !(o.act > 0.0f)) k = k_nano_q8x<M, ROWS, NW, U, true, kF32>;
        else if (o.half && o.f32 == nullptr && o.bf16 != nullptr) k = o.act > 0.0f ? k_nano_q8x<M, ROWS, NW, U, true, kHalfAct> : k_nano_q8x<M, ROWS, NW, U, true, kHalf>;
        else if (o.half && o.f32 == nullptr && !(o.act > 0.0f)) k = k_nano_q8x<M, ROWS, NW, U, true, kSplit>;
    }
    k<<<(unsigned) ((N + ROWS - 1) / ROWS), NW * 32, 0, st>>>(W, A, o, K, N);
}
int g_layout = -1;   // tests: 0.. forces a layout
template <int M>
void qx_layout(const uint8_t* W, const uint16_t* A, const QxOut& o, int K, int N, cudaStream_t st) {
    const int l = g_layout >= 0 ? g_layout : nano_q8x_layout(K, N, M);
    switch (l) {
    case 0: qx_go<M, 1, 4, 1>(W, A, o, K, N, st); break;
    case 1: qx_go<M, 1, 4, 2>(W, A, o, K, N, st); break;
    case 2: qx_go<M, 2, 4, 1>(W, A, o, K, N, st); break;
    case 3: qx_go<M, 2, 4, 2>(W, A, o, K, N, st); break;
    case 4: qx_go<M, 4, 2, 1>(W, A, o, K, N, st); break;
    default: qx_go<M, 2, 2, 2>(W, A, o, K, N, st); break;
    }
}
}  // namespace

void nano_q8x_force_layout(int layout) { g_layout = layout; }
int nano_q8x_layout(int K, int N, int M) { (void) K; (void) N; (void) M; return 3; }

bool nano_q8x_linear(const __nv_bfloat16* A, const void* W, int K, int N, int T, __nv_bfloat16* C, float* Cf, const NanoSplit6* split,
                     cudaStream_t st, float act_clamp) {
    if (T < 1 || T > 8 || K % 128 != 0 || N < 1 || (C == nullptr && Cf == nullptr && split == nullptr)) return false;
    QxOut o{};
    o.f32 = Cf;
    o.act = act_clamp;
    o.inv_act = act_clamp > 0.0f ? 1.0f / act_clamp : 0.0f;
    o.half = nano_act_f16();
    o.bf16 = Cf == nullptr && split == nullptr ? reinterpret_cast<uint16_t*>(C) : nullptr;
    if (split != nullptr) o.sp = *split;
    const uint8_t* w = static_cast<const uint8_t*>(W);
    const uint16_t* a = reinterpret_cast<const uint16_t*>(A);
    const bool clean = cudaPeekAtLastError() == cudaSuccess;   // an older error is not this launch's
    switch (T) {
    case 1: qx_layout<1>(w, a, o, K, N, st); break;
    case 2: qx_layout<2>(w, a, o, K, N, st); break;
    case 3: qx_layout<3>(w, a, o, K, N, st); break;
    case 4: qx_layout<4>(w, a, o, K, N, st); break;
    case 5: qx_layout<5>(w, a, o, K, N, st); break;
    case 6: qx_layout<6>(w, a, o, K, N, st); break;
    case 7: qx_layout<7>(w, a, o, K, N, st); break;
    default: qx_layout<8>(w, a, o, K, N, st); break;
    }
    const cudaError_t e = cudaPeekAtLastError();
    if (clean && e != cudaSuccess) { (void) cudaGetLastError();   // reported here; the caller's other path is judged by its own launch
        std::fprintf(stderr, "[nano] q8x (N %d K %d T %d): %s\n", N, K, T, cudaGetErrorString(e)); return false; }
    return true;
}

}  // namespace strata::nano::nk
