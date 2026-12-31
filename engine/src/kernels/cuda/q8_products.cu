// src/kernels/cuda/q8_products.cu - see include/strata/kernels/q8_products.hpp.  Blocks of 4 waves, a wave takes R rows of one matrix.
#include "strata/kernels/q8_products.hpp"

#include <stdexcept>
#include <string>

#include "dec_lanes.cuh"
#include "q8_rows.cuh"

namespace strata::kernels {
#if !defined(STRATA_NANO)
namespace {
using namespace q8;
constexpr int WAVES = 4;
struct Args { Q8Part p[kQ8Parts]; int end[kQ8Parts]; };   // end: the first block behind the part
__host__ __device__ constexpr int side_rows(int T) { return T <= 2 ? 4 : 8; }   // rows a wave of q8_side_kernel: fewer reads of the activations

template <int BLOCKS, int R>
__global__ void __launch_bounds__(WAVES * 32) q8_products_kernel(const Args a) {
    const int lane = threadIdx.x & 31;
    int i = 0, b = (int) blockIdx.x;
#pragma unroll 1
    while (b >= a.end[i]) ++i;
    if (i > 0) b -= a.end[i - 1];
    const Q8Part& p = a.p[i];
    const int r0 = (b * WAVES + (threadIdx.x >> 5)) * R, n_out = p.n_out, T = p.T;
    if (r0 >= n_out) return;
    Weights rows[R];
#pragma unroll
    for (int r = 0; r < R; ++r) rows[r] = (Weights) p.w + (size_t) (r0 + r < n_out ? r0 + r : r0) * (BLOCKS * BLOCK);   // past the end: a row that exists
    const float* const x = p.x;
    float* const y = p.y;
    const int64_t ldx = p.ldx, ldy = p.ldy;
#pragma unroll 1
    for (int t = 0; t < T; t += CHUNK)
        with_entries(T - t, [&](auto count) {
            constexpr int M = decltype(count)::value, P = lanes::pow2_ceil(M * R), SH = lanes::tshift<P>();
            const float* xr[M];
#pragma unroll
            for (int m = 0; m < M; ++m) xr[m] = x + (size_t) (t + m) * ldx;
            float acc[M * R] = {}, v[P] = {};
            add_blocks<BLOCKS, 32, M, R>(rows, xr, lane, acc);
#pragma unroll
            for (int j = 0; j < M * R; ++j) v[j] = acc[j];
            const float s = lanes::tsum<P>(v, lane);
            const int j = lane >> SH, r = r0 + j % R;   // value j = row j % R of activation row j / R
            if ((lane & ((1 << SH) - 1)) == 0 && j < M * R && r < n_out) y[(size_t) (t + j / R) * ldy + r] = s;
        });
}
template <int BLOCKS>
void launch(Args& a, int n, cudaStream_t s) {
    int rows = 0;
    for (int i = 0; i < n; ++i) rows += a.p[i].n_out;
    const int R = rows <= 4096 ? 2 : 4;   // enough waves to keep the memory busy; the bits do not depend on it
    int end = 0;
    for (int i = 0; i < n; ++i) a.end[i] = end += (a.p[i].n_out + WAVES * R - 1) / (WAVES * R);
    if (R == 2) q8_products_kernel<BLOCKS, 2><<<(unsigned) end, WAVES * 32, 0, s>>>(a);
    else q8_products_kernel<BLOCKS, 4><<<(unsigned) end, WAVES * 32, 0, s>>>(a);
}

#if STRATA_DEC_AMD
#pragma clang fp contract(off)
// Flash-Next's widths.  A lane takes 8 weights beside its neighbour's, so the wave reads its activations as whole cache lines (a block a lane reads
// 32 lines a load, again in each wave: several tokens then cost more than the weights' bytes do), and each token count has its own kernel (one for all
// takes the registers of the widest, and fewer waves fit the card).  The order of a sum follows from the width alone.
struct Eight { uint32_t w[2]; };
__device__ __forceinline__ Eight load8(Weights p) {
    typedef uint32_t u2 __attribute__((ext_vector_type(2), aligned(1)));
    const u2 v = *(const STRATA_GLOBAL_MEM u2*) p;
    return {{v.x, v.y}};
}
__device__ __forceinline__ float dot8(const Eight& c, const dec::F32x4& a, const dec::F32x4& b) {
    const int v = (int) c.w[0], u = (int) c.w[1];
    float t = (float) ((v << 24) >> 24) * a.x;
    t = fmaf((float) ((v << 16) >> 24), a.y, t); t = fmaf((float) ((v << 8) >> 24), a.z, t); t = fmaf((float) (v >> 24), a.w, t);
    t = fmaf((float) ((u << 24) >> 24), b.x, t); t = fmaf((float) ((u << 16) >> 24), b.y, t); t = fmaf((float) ((u << 8) >> 24), b.z, t);
    return fmaf((float) (u >> 24), b.w, t);
}
/// acc[m * R + r] += the lane's part of row r times the activations m: LANES * 8 weights a step, U steps in flight.  rows: from the lane's first block
template <int BLOCKS, int LANES, int U, int M, int R>
__device__ __forceinline__ void add_side(const Weights (&rows)[R], const float* activations, int64_t ldx, int lane, float (&acc)[M * R]) {
    constexpr int STEP = LANES / 4;   // blocks
    static_assert(BLOCKS % (STEP * U) == 0);
    const auto x = lanes::global_mem(activations) + lane * 8;
#pragma unroll 1
    for (int k = 0; k < BLOCKS; k += STEP * U) {
        Eight q[U][R];
        uint32_t d[U][R];
        dec::F32x4 v[U][M][2];
#pragma unroll
        for (int u = 0; u < U; ++u) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const Weights w = rows[r] + (k + u * STEP) * BLOCK;
                d[u][r] = *(const STRATA_GLOBAL_MEM uint16_t*) w;
                q[u][r] = load8(w + 2 + (lane & 3) * 8);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const auto at = x + m * ldx + (k + u * STEP) * 32;
                v[u][m][0] = dec::load<dec::F32x4>(at); v[u][m][1] = dec::load<dec::F32x4>(at + 4);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float s = scale_of(d[u][r]);
#pragma unroll
                for (int m = 0; m < M; ++m) acc[m * R + r] = fmaf(s, dot8(q[u][r], v[u][m][0], v[u][m][1]), acc[m * R + r]);
            }
    }
}
template <int BLOCKS, int T>
__global__ void __launch_bounds__(WAVES * 32) q8_side_kernel(const Args a) {
    constexpr int R = side_rows(T), U = T <= 2 || T > 6 ? 1 : 2, G = 4, P = lanes::pow2_ceil(T * G), SH = lanes::tshift<P>();
    const int lane = threadIdx.x & 31;
    int i = 0, b = (int) blockIdx.x;
#pragma unroll 1
    while (b >= a.end[i]) ++i;
    if (i > 0) b -= a.end[i - 1];
    const Q8Part& p = a.p[i];
    const int r0 = (b * WAVES + (threadIdx.x >> 5)) * R, n_out = p.n_out;
    if (r0 >= n_out) return;
    Weights rows[R];
#pragma unroll
    for (int r = 0; r < R; ++r) rows[r] = (Weights) p.w + (size_t) (r0 + r < n_out ? r0 + r : r0) * (BLOCKS * BLOCK) + (lane >> 2) * BLOCK;   // past the end: a row that exists
    float acc[T * R] = {};
    add_side<BLOCKS, 32, U, T, R>(rows, p.x, p.ldx, lane, acc);
#pragma unroll
    for (int g = 0; g < R; g += G) {
        float v[P] = {};
#pragma unroll
        for (int j = 0; j < T * G; ++j) v[j] = acc[j / G * R + g + j % G];
        const float s = lanes::tsum<P>(v, lane);
        const int j = lane >> SH, r = r0 + g + j % G;
        if ((lane & ((1 << SH) - 1)) == 0 && j < T * G && r < n_out) lanes::global_mem(p.y)[(size_t) (j / G) * p.ldy + r] = s;
    }
}
template <int BLOCKS, int T>
void side_launch(Args& a, int n, cudaStream_t s) {
    int end = 0;
    for (int i = 0; i < n; ++i) a.end[i] = end += (a.p[i].n_out + WAVES * side_rows(T) - 1) / (WAVES * side_rows(T));
    q8_side_kernel<BLOCKS, T><<<(unsigned) end, WAVES * 32, 0, s>>>(a);
}
/// f<T>() for up to 8 rows of activations at a time: f(first row, T)
template <typename F>
void in_eights(int n, const F& f) {
    for (int t = 0; t < n; t += 8) switch (n - t) {
        case 1: f(t, std::integral_constant<int, 1>{}); break;
        case 2: f(t, std::integral_constant<int, 2>{}); break;
        case 3: f(t, std::integral_constant<int, 3>{}); break;
        case 4: f(t, std::integral_constant<int, 4>{}); break;
        case 5: f(t, std::integral_constant<int, 5>{}); break;
        case 6: f(t, std::integral_constant<int, 6>{}); break;
        case 7: f(t, std::integral_constant<int, 7>{}); break;
        default: f(t, std::integral_constant<int, 8>{}); break;
    }
}
template <int BLOCKS>
void launch_side(const Q8Part* parts, int n, cudaStream_t s) {
    for (int i = 1; i < n; ++i)
        if (parts[i].T != parts[0].T) { for (int j = 0; j < n; ++j) launch_side<BLOCKS>(parts + j, 1, s); return; }
    in_eights(parts[0].T, [&](int t, auto count) {
        Args a{};
        for (int i = 0; i < n; ++i) { a.p[i] = parts[i]; a.p[i].x += (size_t) t * parts[i].ldx; a.p[i].y += (size_t) t * parts[i].ldy; }
        side_launch<BLOCKS, decltype(count)::value>(a, n, s);
    });
}

constexpr int GC = 2, GR = 2;   // q8_gated: hidden columns a wave of the first launch, output rows a half wave of the second
/// Blocks [0, gridDim.x - 1): GC hidden columns a wave, their gate and up rows together.  The last block: the scalar gates, a wave a token.
template <int IN, int T>
__global__ void __launch_bounds__(WAVES * 32) q8_gated_in_kernel(const Q8Gated a, int n_ff) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    if (blockIdx.x + 1 == gridDim.x) {
        const auto w = lanes::global_mem(a.scalar);
        for (int t = wave; t < T; t += WAVES) {
            const auto x = lanes::global_mem(a.x + (size_t) t * IN * 32);
            constexpr int NW = IN % 5 == 0 ? 5 : 4, SH = lanes::tshift<8>();   // dec_products' order for a row, bit for bit: the sums of its NW waves, here in one
            static_assert(IN / 8 % NW == 0);
            float p[8] = {};
#pragma unroll
            for (int i = 0; i < IN / 8; ++i) {
                const int at = (i * 32 + lane) * 8;
                const auto b = dec::load<dec::U32x4>(w + at);
                p[i % NW] += dec::dot4(b.x, b.y, dec::load<dec::F32x4>(x + at)) + dec::dot4(b.z, b.w, dec::load<dec::F32x4>(x + at + 4));
            }
            const float mine = lanes::tsum<8>(p, lane);
            auto part = [&](int j) { return lanes::lane_read(mine, j << SH); };
            float s = part(0) + part(1);
            s += part(2) + part(3);
            if (NW == 5) s += part(4);
            if (lane == 0) lanes::global_mem(a.s)[t] = s;
        }
        return;
    }
    constexpr int C = GC, P = lanes::pow2_ceil(T * 2 * C), SH = lanes::tshift<P>();
    const int c0 = (int) (blockIdx.x * WAVES + wave) * C;
    Weights rows[2 * C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        const size_t at = (size_t) (c0 + c) * (IN * BLOCK) + (lane >> 2) * BLOCK;
        rows[c] = (Weights) a.gate + at;
        rows[C + c] = (Weights) a.up + at;
    }
    float acc[T * 2 * C] = {}, v[P] = {};
    add_side<IN, 32, 2, T, 2 * C>(rows, a.x, IN * 32, lane, acc);
    // a sum's half of the wave: 0 the gate's, 1 the up's, so that one more exchange brings the pair together
#pragma unroll
    for (int j = 0; j < T * C; ++j) {
        v[j] = acc[j / C * 2 * C + j % C];
        v[P / 2 + j] = acc[j / C * 2 * C + C + j % C];
    }
    const float mine = lanes::tsum<P>(v, lane), up = lanes::lane_xor<16>(mine);
    const int j = lane >> SH;
    if (lane < 16 && (lane & ((1 << SH) - 1)) == 0 && j < T * C) lanes::global_mem(a.h)[(size_t) (j / C) * n_ff + c0 + j % C] = mine / (1.0f + __expf(-mine)) * up;
}
/// GR output rows a half wave, all their weights in flight
template <int FF, int T>
__global__ void __launch_bounds__(WAVES * 32) q8_gated_out_kernel(const Q8Gated a, int n_in) {
    constexpr int R = GR, P = lanes::pow2_ceil(T * R), SH = lanes::tshift<P, 16>();
    static_assert(P <= 16);
    const int lane = threadIdx.x & 15, r0 = (int) (blockIdx.x * WAVES * 2 + (threadIdx.x >> 4)) * R;
    Weights rows[R];
#pragma unroll
    for (int r = 0; r < R; ++r) rows[r] = (Weights) a.down + (size_t) (r0 + r) * (FF * BLOCK) + (lane >> 2) * BLOCK;
    float acc[T * R] = {}, v[P] = {};
    add_side<FF, 16, FF / 4, T, R>(rows, a.h, FF * 32, lane, acc);
#pragma unroll
    for (int j = 0; j < T * R; ++j) v[j] = acc[j];
    const float s = lanes::tsum<P, 8>(v, lane);
    const int j = lane >> SH;
    if ((lane & ((1 << SH) - 1)) == 0 && j < T * R) lanes::global_mem(a.out)[(size_t) (j / R) * n_in + r0 + j % R] = s * dec::sigmoid(lanes::global_mem(a.s)[j / R]);
}
template <int IN, int FF>
void launch_gated(const Q8Gated& g, int T, cudaStream_t s) {
    constexpr int n_in = IN * 32, n_ff = FF * 32;
    static_assert(n_ff % (WAVES * GC) == 0 && n_in % (WAVES * 2 * GR) == 0);
    in_eights(T, [&](int t, auto count) {
        constexpr int M = decltype(count)::value;
        Q8Gated a = g;
        a.x += (size_t) t * n_in; a.h += (size_t) t * n_ff; a.s += t; a.out += (size_t) t * n_in;
        q8_gated_in_kernel<IN, M><<<n_ff / (WAVES * GC) + 1, WAVES * 32, 0, s>>>(a, n_ff);
        q8_gated_out_kernel<FF, M><<<n_in / (WAVES * 2 * GR), WAVES * 32, 0, s>>>(a, n_in);
    });
}
#endif
}  // namespace

bool q8_products_ok(int64_t n_in) noexcept { return n_in == 512 || n_in == 2048 || n_in == 2560 || n_in == 4096 || n_in == 6144; }
void q8_products(const Q8Part* parts, int n, int64_t n_in, void* stream) {
    bool ok = parts != nullptr && n >= 1 && n <= kQ8Parts && q8_products_ok(n_in);
    Args a{};
    for (int i = 0; ok && i < n; ++i) {
        const Q8Part& p = a.p[i] = parts[i];
        ok = p.w != nullptr && p.x != nullptr && p.y != nullptr && p.n_out > 0 && p.T >= 1 && ((uintptr_t) p.x & 15u) == 0 && (p.ldx & 3) == 0 &&
             (p.T == 1 || (p.ldx >= n_in && p.ldy >= p.n_out));
    }
    if (!ok) throw std::invalid_argument("q8_products: invalid arguments");
    const auto s = (cudaStream_t) stream;
    switch (n_in) {
        case 512: launch<16>(a, n, s); break;
        case 2048: launch<64>(a, n, s); break;
#if STRATA_DEC_AMD
        case 2560: launch_side<80>(parts, n, s); break;
        case 6144: launch_side<192>(parts, n, s); break;
#else
        case 2560: launch<80>(a, n, s); break;
        case 6144: launch<192>(a, n, s); break;
#endif
        default: launch<128>(a, n, s); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("q8_products launch: ") + cudaGetErrorString(e));
}
bool q8_gated_ok(int64_t n_in, int64_t n_ff) noexcept { return STRATA_DEC_AMD && ((n_in == 2560 && n_ff == 640) || (n_in == 2048 && n_ff == 512)); }
void q8_gated(const Q8Gated& a, int64_t n_in, int64_t n_ff, int T, void* stream) {
    if (!q8_gated_ok(n_in, n_ff) || T < 1 || !a.gate || !a.up || !a.down || !a.scalar || !a.x || !a.h || !a.s || !a.out || (((uintptr_t) a.x | (uintptr_t) a.h) & 15u) != 0 ||
        ((uintptr_t) a.scalar & 3u) != 0)
        throw std::invalid_argument("q8_gated: invalid arguments");
#if STRATA_DEC_AMD
    if (n_in == 2560) launch_gated<80, 20>(a, T, (cudaStream_t) stream);
    else launch_gated<64, 16>(a, T, (cudaStream_t) stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("q8_gated launch: ") + cudaGetErrorString(e));
#endif
}
#else
bool q8_products_ok(int64_t) noexcept { return false; }
void q8_products(const Q8Part*, int, int64_t, void*) { throw std::runtime_error("q8_products: not in this build"); }
bool q8_gated_ok(int64_t, int64_t) noexcept { return false; }
void q8_gated(const Q8Gated&, int64_t, int64_t, int, void*) { throw std::runtime_error("q8_gated: not in this build"); }
#endif
}  // namespace strata::kernels
