// dec_head.cu - see dec_head.hpp.  A block computes 16 rows, a wave two of them; the tokens' activations are loaded into local memory once a
// block.  A lane takes one whole Q8_0 block (34 bytes) of a row per 1,024 inputs, and half a block of what is left.
#include "strata/kernels/dec_head.hpp"
#include "strata/kernels/dp4a.hpp"

#include <cstdio>
#include <cstdlib>

#include "dec_lanes.cuh"

namespace strata::kernels {
#if STRATA_DEC_AMD
#pragma clang fp contract(off)
namespace {
using namespace dec;
typedef uint32_t U32x4B2 __attribute__((ext_vector_type(4), aligned(2)));   // a Q8_0 block starts at any even address
constexpr int DT = 256, DW = DT / 32, RW = 2, WB = 34, XB = 36;              // bytes of a weight block, of an activation block

__device__ __forceinline__ int dot16(U32x4B2 w, int4 x, int sum) {
    sum = STRATA_DP4A((int) w.x, x.x, sum);
    sum = STRATA_DP4A((int) w.y, x.y, sum);
    sum = STRATA_DP4A((int) w.z, x.z, sum);
    return STRATA_DP4A((int) w.w, x.w, sum);
}
__device__ __forceinline__ float scale_at(STRATA_CARD const uint8_t* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<STRATA_CARD const uint16_t*>(p)));
}

template <int T, int N>
__global__ void __launch_bounds__(DT) dec_head_kernel(const uint8_t* w_, const uint8_t* x_, float* y, int n_out) {
    constexpr int BLK = N / 32, WHOLE = N / 1024, HALF = N % 1024 == 512, Q = WHOLE + HALF;
    __shared__ __align__(16) int4 xs[T][N / 16];
    __shared__ float sx[T][BLK];
    const int t = threadIdx.x, lane = t & 31, row0 = (blockIdx.x * DW + (t >> 5)) * RW;
    // the lane's weights first: they come from the card's memory while the block loads the activations
    U32x4B2 w[RW][Q][2];
    float d[RW][Q];
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            const bool whole = q < WHOLE;
            const int b = whole ? q * 32 + lane : WHOLE * 32 + (lane >> 1);
            w[r][q][0] = w[r][q][1] = U32x4B2{};
            d[r][q] = 0.0f;
            if (row0 + r >= n_out) continue;
            const auto p = lanes::global_mem(w_) + ((size_t) (row0 + r) * BLK + b) * WB;
            d[r][q] = scale_at(p);
            w[r][q][0] = load<U32x4B2>(p + 2 + (whole ? 0 : (lane & 1) * 16));
            if (whole) w[r][q][1] = load<U32x4B2>(p + 18);
        }
    for (int i = t; i < T * (N / 16); i += DT) {
        const int k = i / (N / 16), h = i % (N / 16);
        const auto p = lanes::global_mem(x_) + ((size_t) k * BLK + (h >> 1)) * XB;
        const U32x4 v = load<U32x4>(p + 4 + (h & 1) * 16);
        xs[k][h] = make_int4((int) v.x, (int) v.y, (int) v.z, (int) v.w);
        if (!(h & 1)) sx[k][h >> 1] = scale_at(p);
    }
    lanes::lds_barrier();
    constexpr int P = lanes::pow2_ceil(T * RW), SH = lanes::tshift<P>();
    float v[P] = {};
#pragma unroll
    for (int k = 0; k < T; ++k)
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            const bool whole = q < WHOLE;
            const int b = whole ? q * 32 + lane : WHOLE * 32 + (lane >> 1);
            const int4 x0 = xs[k][b * 2 + (whole ? 0 : (lane & 1))], x1 = whole ? xs[k][b * 2 + 1] : make_int4(0, 0, 0, 0);
            const float s = sx[k][b];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                int sum = dot16(w[r][q][0], x0, 0);
                if (whole) sum = dot16(w[r][q][1], x1, sum);
                v[k * RW + r] = fmaf(d[r][q] * s, (float) sum, v[k * RW + r]);
            }
        }
    const float s = lanes::tsum<P>(v, lane);
    const int e = lane >> SH, k = e / RW, row = row0 + e % RW;
    if ((lane & ((1 << SH) - 1)) == 0 && k < T && row < n_out) lanes::global_mem(y)[(size_t) k * n_out + row] = s;
}

template <int N>
void launch(const uint8_t* w, const uint8_t* x, float* y, int n_out, int T, cudaStream_t st) {
    const unsigned g = (unsigned) ((n_out + DW * RW - 1) / (DW * RW));
    switch (T) {
        case 1: dec_head_kernel<1, N><<<g, DT, 0, st>>>(w, x, y, n_out); break;
        case 2: dec_head_kernel<2, N><<<g, DT, 0, st>>>(w, x, y, n_out); break;
        case 3: dec_head_kernel<3, N><<<g, DT, 0, st>>>(w, x, y, n_out); break;
        case 4: dec_head_kernel<4, N><<<g, DT, 0, st>>>(w, x, y, n_out); break;
        case 5: dec_head_kernel<5, N><<<g, DT, 0, st>>>(w, x, y, n_out); break;
        case 6: dec_head_kernel<6, N><<<g, DT, 0, st>>>(w, x, y, n_out); break;
        case 7: dec_head_kernel<7, N><<<g, DT, 0, st>>>(w, x, y, n_out); break;
        default: dec_head_kernel<8, N><<<g, DT, 0, st>>>(w, x, y, n_out); break;
    }
}
}  // namespace

bool dec_head(const void* weights, const void* xq, float* y, int n_in, int n_out, int T, void* stream) {
    if (weights == nullptr || xq == nullptr || y == nullptr || n_out <= 0 || T < 1 || T > 8) return false;
    const auto w = static_cast<const uint8_t*>(weights), x = static_cast<const uint8_t*>(xq);
    const cudaStream_t st = (cudaStream_t) stream;
    if (n_in == 2048) launch<2048>(w, x, y, n_out, T, st);        // Qwen4-35B
    else if (n_in == 2560) launch<2560>(w, x, y, n_out, T, st);   // Flash-Next
    else return false;
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "dec_head: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
#else
bool dec_head(const void*, const void*, float*, int, int, int, void*) { return false; }
#endif
}  // namespace strata::kernels
