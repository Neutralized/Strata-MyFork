// dec_hc.cu - see dec_hc.hpp.
//
//   down: a block computes 16 rows of w_down (then w_inject) over one half of one stream for all tokens.  The inputs, R' * w_norm with
//         R' = R + bo * 2 sigmoid(inj / 4), are made once a block in local memory; the first block row also sums R'^2.  The streams' norms are
//         not known yet, so what is stored are the partial sums of each half stream.
//   up:   a block computes 32 columns of the result: it weighs the partial sums with the streams' norms, takes the silu, multiplies the 4 x 32
//         rows of w_up and averages the gated streams.  The block with the first columns also writes the injections.
//   Q8_0 weights have two kernels of their own with the same steps: *_q8_kernel.
//
// The order of every sum follows from the shape alone, contraction is off, so a token's bits do not depend on the window.
#include "strata/kernels/dec_hc.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cstdio>
#include <cstdlib>

#include "dec_lanes.cuh"
#include "q8_rows.cuh"

namespace strata::kernels {
#if STRATA_DEC_AMD
#pragma clang fp contract(off)
namespace {
using namespace dec;
constexpr auto& G = strata::core::kCompiledGeometry;
constexpr bool kShape = G.hc == 4 && G.n_embd >= 512 && G.n_embd % 512 == 0 && G.hc_lr >= 32 && G.hc_lr % 32 == 0;
constexpr int N = kShape ? (int) G.n_embd : 2048, HC = 4, LR = kShape ? (int) G.hc_lr : 256, D = N * HC;
constexpr int H = N / 2, PR = LR + HC, HALVES = 2 * HC;   // rows with a partial sum; half streams
constexpr int DT = 256, DW = DT / 32, RW = 2, HQ = H / 256;   // down: 8 waves of 2 rows, a wave HQ x 256 weights of a row
constexpr int UT = 512, UC = 32, LU = LR / 32;                // up: 4 lanes a row, a lane LU x 8 weights
constexpr int WIDEST = 6;                                     // tokens of one pair of launches
static_assert(kFusedGrMaxT <= 2 * WIDEST);

struct HcArgs {
    FusedGrArgs a[kFusedGrMaxT];
    float* part;   // [token][half stream][PR]
    float* sq;     // [token][half stream]: the sum of R'^2
};
__device__ __forceinline__ float inject_weight(const FusedGrArgs& a, int c) { return 2.0f * sigmoid(lanes::global_mem(a.inj_prev)[c] * (1.0f / HC)); }

template <int T>
__global__ void __launch_bounds__(DT) dec_hc_down_kernel(const HcArgs m) {
    __shared__ __align__(16) float xs[T][H];
    __shared__ float sq[T][DW];
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const int half = blockIdx.y, c = half >> 1, e0 = half * H, row0 = (blockIdx.x * DW + wave) * RW;
    const bool inject = m.a[0].w_inject != nullptr, squares = blockIdx.x == 0;
    U32x4 w[RW][HQ];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = row0 + r;
        const uint16_t* base = row < LR ? m.a[0].w_down + (size_t) row * D : inject && row < PR ? m.a[0].w_inject + (size_t) (row - LR) * D : nullptr;
#pragma unroll
        for (int q = 0; q < HQ; ++q) { w[r][q] = U32x4{}; if (base != nullptr) w[r][q] = load<U32x4>(lanes::global_mem(base) + e0 + (q * 32 + lane) * 8); }
    }
    for (int i = t * 4; i < H; i += DT * 4) {
        F32x4 r[T], b[T];
        float gw[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            r[k] = load<F32x4>(lanes::global_mem(m.a[k].R) + e0 + i);
            b[k] = F32x4{}; gw[k] = 0.0f;
            if (m.a[k].apply) { b[k] = load<F32x4>(lanes::global_mem(m.a[k].bo_prev) + (half & 1) * H + i); gw[k] = inject_weight(m.a[k], c); }
        }
        const F32x4 g = load<F32x4>(lanes::global_mem(m.a[0].w_norm) + e0 + i);
        float square[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float x = fmaf(b[k].x, gw[k], r[k].x), y = fmaf(b[k].y, gw[k], r[k].y), z = fmaf(b[k].z, gw[k], r[k].z), v = fmaf(b[k].w, gw[k], r[k].w);
            *reinterpret_cast<float4*>(&xs[k][i]) = make_float4(x * g.x, y * g.y, z * g.z, v * g.w);
            square[k] = fmaf(v, v, fmaf(z, z, fmaf(y, y, x * x)));
        }
        if (squares) {
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float s = lanes::lane_sum(square[k]);   // whole waves make the loop's passes: H is a multiple of 128
                if (lane == 0) sq[k][wave] = i < DT * 4 ? s : sq[k][wave] + s;
            }
        }
    }
    lanes::lds_barrier();
    if (squares && t < T) {
        const float* s = sq[t];
        lanes::global_mem(m.sq)[t * HALVES + half] = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
    }
    constexpr int P = lanes::pow2_ceil(T * RW), SH = lanes::tshift<P>();
    float v[P] = {};
#pragma unroll
    for (int k = 0; k < T; ++k)
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int j = (q * 32 + lane) * 8;
            const float4 p0 = *reinterpret_cast<const float4*>(&xs[k][j]), p1 = *reinterpret_cast<const float4*>(&xs[k][j + 4]);
            const F32x4 x0 = {p0.x, p0.y, p0.z, p0.w}, x1 = {p1.x, p1.y, p1.z, p1.w};
#pragma unroll
            for (int r = 0; r < RW; ++r) v[k * RW + r] += dot4(w[r][q].x, w[r][q].y, x0) + dot4(w[r][q].z, w[r][q].w, x1);
        }
    const float s = lanes::tsum<P>(v, lane);
    const int e = lane >> SH, k = e / RW, row = row0 + e % RW;
    if ((lane & ((1 << SH) - 1)) == 0 && k < T && row < (inject ? PR : LR)) lanes::global_mem(m.part)[((size_t) k * HALVES + half) * PR + row] = s;
}

struct Q81 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q81) == 36);

template <int T, bool Q8>
__global__ void __launch_bounds__(UT) dec_hc_up_kernel(const HcArgs m) {
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rs[T][HC], mix[T][HC][UC];
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, q = t & 3;
    const int c = t >> 7, col = (t >> 2) & (UC - 1), d = blockIdx.x * UC + col, i = c * N + d;
    U32x4 w[LU];
#pragma unroll
    for (int u = 0; u < LU; ++u) w[u] = load<U32x4>(lanes::global_mem(m.a[0].w_up) + (size_t) i * LR + (u * 4 + q) * 8);
    // the row's epilogue: lane q of its four takes the tokens q and q + 4
    const float norm = lanes::global_mem(m.a[0].w_norm)[i];
    constexpr int OWN = (T + 3) / 4;
    float r[OWN];
#pragma unroll
    for (int o = 0; o < OWN; ++o) {
        const int k = q + o * 4;
        r[o] = 0.0f;
        if (k < T) {
            r[o] = lanes::global_mem(m.a[k].R)[i];
            if (m.a[k].apply) r[o] = fmaf(lanes::global_mem(m.a[k].bo_prev)[d], inject_weight(m.a[k], c), r[o]);
        }
    }
    if (t < T * HC) {
        const int k = t / HC, s = t % HC;
        const auto sq = lanes::global_mem(m.sq) + (size_t) k * HALVES + s * 2;
        rs[k][s] = rsqrtf((sq[0] + sq[1]) / (float) N + m.a[k].eps);
    }
    lanes::lds_barrier();
    for (int idx = t; idx < T * PR; idx += UT) {
        const int k = idx / PR, row = idx - k * PR;
        if (row >= LR && (blockIdx.x != 0 || m.a[k].w_inject == nullptr)) continue;
        const auto p = lanes::global_mem(m.part) + (size_t) k * HALVES * PR + row;
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < HC; ++h) s = fmaf(rs[k][h], p[2 * h * PR] + p[(2 * h + 1) * PR], s);
        if (row < LR) {
            const float x = s * (1.0f / HC);
            lo[k][row] = x / (1.0f + __expf(-x));
        } else lanes::global_mem(m.a[k].inject_out)[row - LR] = s;
    }
    lanes::lds_barrier();
    float acc[OWN][4] = {};
#pragma unroll
    for (int k = 0; k < T; ++k)
#pragma unroll
        for (int u = 0; u < LU; ++u) {
            const int j = (u * 4 + q) * 8;
            const float4 p0 = *reinterpret_cast<const float4*>(&lo[k][j]), p1 = *reinterpret_cast<const float4*>(&lo[k][j + 4]);
            const F32x4 x0 = {p0.x, p0.y, p0.z, p0.w}, x1 = {p1.x, p1.y, p1.z, p1.w};
            acc[k >> 2][k & 3] += dot4(w[u].x, w[u].y, x0) + dot4(w[u].z, w[u].w, x1);
        }
#pragma unroll
    for (int o = 0; o < OWN; ++o) {
        const float s = lanes::tsum<4, 2>(acc[o], lane);   // four tokens' sums over the row's four lanes: token q in lane q
        const int k = q + o * 4;
        if (k >= T) continue;
        if (m.a[k].apply) lanes::global_mem(m.a[k].R_out)[i] = r[o];
        mix[k][c][col] = r[o] * norm * rs[k][c] * sigmoid(s);
    }
    lanes::lds_barrier();
    if (wave >= T) return;
    const float x = (((mix[wave][0][lane] + mix[wave][1][lane]) + mix[wave][2][lane]) + mix[wave][3][lane]) * (1.0f / HC);
    lanes::global_mem(m.a[wave].mixed)[blockIdx.x * UC + lane] = x;
    if constexpr (Q8) {   // native_quantize_q8_1's block of these 32 values
        const float most = lanes::lane_fmax(fabsf(x)), sum = lanes::lane_sum(x), scale = q8_1_finite(most / 127.0f);
        Q81* y = reinterpret_cast<Q81*>(m.a[wave].q8_mixed) + blockIdx.x;
        y->qs[lane] = q8_1_quant(x, scale, most);
        if (lane == 0) y->ds = q8_1_ds(scale, sum);
    }
}

template <int T>
void launch(const HcArgs& m, bool q8, cudaStream_t st, unsigned long long* stamps, int at) {
    if (stamps) gpu_stamp(stamps, at, st);
    dec_hc_down_kernel<T><<<dim3((PR + DW * RW - 1) / (DW * RW), HALVES), DT, 0, st>>>(m);
    if (stamps) gpu_stamp(stamps, at + 1, st);
    if (q8) dec_hc_up_kernel<T, true><<<N / UC, UT, 0, st>>>(m);
    else dec_hc_up_kernel<T, false><<<N / UC, UT, 0, st>>>(m);
}

// ---- Q8_0 weights.  A block of 32 weights lies beside its neighbour's, 8 weights a lane.  Several tokens: more rows or columns a block, so that the
// tokens' values are written to and read from local memory less often, and the blocks of a launch fit the card's local memory in one round.
constexpr int down_rows(int T) { return T >= 3 ? 4 : 2; }     // a wave
constexpr int down_waves(int T) { return T >= 5 ? 16 : 8; }
constexpr int up_cols(int T) { return T >= 3 ? 2 : 1; }       // a row of 4 lanes

struct Eight { uint32_t w[2], scale; };
/// weights [at, at + 8) of a row; row == null: zeros
__device__ __forceinline__ Eight load8(const uint8_t* row, int at) {
    if (row == nullptr) return Eight{};
    typedef uint32_t u2 __attribute__((ext_vector_type(2), aligned(1)));
    const auto p = lanes::global_mem(row) + (at >> 5) * 34;
    const u2 v = *(STRATA_CARD const u2*) (p + 2 + (at & 31));
    return {{v.x, v.y}, *(STRATA_CARD const uint16_t*) p};
}
/// s + the eight products.  a, b: loaded by the caller once for all its rows - behind the asm below the compiler would load them again for each
__device__ __forceinline__ float add8(const Eight& e, float4 a, float4 b, float s) {
    const int v = (int) e.w[0], u = (int) e.w[1];
    float t = (float) ((v << 24) >> 24) * a.x;
    t = fmaf((float) ((v << 16) >> 24), a.y, t); t = fmaf((float) ((v << 8) >> 24), a.z, t); t = fmaf((float) (v >> 24), a.w, t);
    t = fmaf((float) ((u << 24) >> 24), b.x, t); t = fmaf((float) ((u << 16) >> 24), b.y, t); t = fmaf((float) ((u << 8) >> 24), b.z, t);
    s = fmaf(q8::scale_of(e.scale), fmaf((float) (u >> 24), b.w, t), s);
    __asm__ __volatile__("" : "+v"(s));   // finished here, before the next step's values are read: see each()
    return s;
}
/// add(token, step) for all of them, a token's steps in order.  A step's values are read when the sums before it are done: all weights as floats,
/// or the values of all steps, do not fit the registers.
template <int T, int S, typename F>
__device__ __forceinline__ void each(const F& add) {
#pragma unroll
    for (int s = 0; s < S; ++s) {
#pragma unroll
        for (int k = 0; k < T; ++k) add(k, s);
        __asm__ __volatile__("" ::: "memory");
    }
}

template <int T>
__global__ void __launch_bounds__(down_waves(T) * 32) dec_hc_down_q8_kernel(const HcArgs m) {
    constexpr int R = down_rows(T), W = down_waves(T), TH = W * 32, PARTS = H / 128;
    __shared__ __align__(16) float xs[T][H];
    __shared__ float sq[T][PARTS];
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const int half = blockIdx.y, c = half >> 1, e0 = half * H, row0 = (blockIdx.x * W + wave) * R;
    const bool squares = blockIdx.x == 0;
    const int rows = m.a[0].q8_inject != nullptr ? PR : LR;
    Eight w[R][HQ];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        const uint8_t* const base = row < LR ? m.a[0].q8_down + (size_t) row * (D / 32 * 34) : row < rows ? m.a[0].q8_inject + (size_t) (row - LR) * (D / 32 * 34) : nullptr;
#pragma unroll
        for (int q = 0; q < HQ; ++q) w[r][q] = load8(base, e0 + (q * 32 + lane) * 8);
    }
    for (int i = t * 4; i < H; i += TH * 4) {
        F32x4 r[T], b[T];
        float gw[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            r[k] = load<F32x4>(lanes::global_mem(m.a[k].R) + e0 + i);
            b[k] = F32x4{}; gw[k] = 0.0f;
            if (m.a[k].apply) { b[k] = load<F32x4>(lanes::global_mem(m.a[k].bo_prev) + (half & 1) * H + i); gw[k] = inject_weight(m.a[k], c); }
        }
        const F32x4 g = load<F32x4>(lanes::global_mem(m.a[0].w_norm) + e0 + i);
        float square[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float x = fmaf(b[k].x, gw[k], r[k].x), y = fmaf(b[k].y, gw[k], r[k].y), z = fmaf(b[k].z, gw[k], r[k].z), v = fmaf(b[k].w, gw[k], r[k].w);
            *reinterpret_cast<float4*>(&xs[k][i]) = make_float4(x * g.x, y * g.y, z * g.z, v * g.w);
            square[k] = fmaf(v, v, fmaf(z, z, fmaf(y, y, x * x)));
        }
        if (squares) {
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float s = lanes::lane_sum(square[k]);   // whole waves make the loop's passes: H is a multiple of 128
                if (lane == 0) sq[k][i >> 7] = s;
            }
        }
    }
    lanes::lds_barrier();
    if (squares && t < T) {
        float* const s = sq[t];   // joined as 8 waves would have them, whatever W is
        for (int i = 8; i < PARTS; ++i) s[i & 7] += s[i];
        lanes::global_mem(m.sq)[t * HALVES + half] = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
    }
    if (row0 >= rows) return;
    constexpr int P = lanes::pow2_ceil(T * R), SH = lanes::tshift<P>();
    float v[P] = {};
    each<T, HQ>([&](int k, int q) {
        const float* const x = &xs[k][(q * 32 + lane) * 8];
        const float4 a = *reinterpret_cast<const float4*>(x), b = *reinterpret_cast<const float4*>(x + 4);
#pragma unroll
        for (int r = 0; r < R; ++r) v[k * R + r] = add8(w[r][q], a, b, v[k * R + r]);
    });
    const float s = lanes::tsum<P>(v, lane);
    const int e = lane >> SH, k = e / R, row = row0 + e % R;
    if ((lane & ((1 << SH) - 1)) == 0 && k < T && row < rows) lanes::global_mem(m.part)[((size_t) k * HALVES + half) * PR + row] = s;
}

template <int T, bool Q8>
__global__ void __launch_bounds__(UT) dec_hc_up_q8_kernel(const HcArgs m) {
    constexpr int C = up_cols(T), OWN = (T + 3) / 4;
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rs[T][HC], mix[T][HC][UC * C];
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, q = t & 3;
    const int c = t >> 7, col = (t >> 2) & (UC - 1), first = blockIdx.x * (UC * C);
    Eight w[C][LU];
    float norm[C], r[C][OWN];
#pragma unroll
    for (int g = 0; g < C; ++g) {
        const int d = first + g * UC + col, i = c * N + d;
#pragma unroll
        for (int u = 0; u < LU; ++u) w[g][u] = load8(m.a[0].q8_up + (size_t) i * (LU * 34), (u * 4 + q) * 8);
        // the row's epilogue: lane q of its four takes the tokens q and q + 4
        norm[g] = lanes::global_mem(m.a[0].w_norm)[i];
#pragma unroll
        for (int o = 0; o < OWN; ++o) {
            const int k = q + o * 4;
            r[g][o] = 0.0f;
            if (k < T) {
                r[g][o] = lanes::global_mem(m.a[k].R)[i];
                if (m.a[k].apply) r[g][o] = fmaf(lanes::global_mem(m.a[k].bo_prev)[d], inject_weight(m.a[k], c), r[g][o]);
            }
        }
    }
    if (t < T * HC) {
        const int k = t / HC, s = t % HC;
        const auto sq = lanes::global_mem(m.sq) + (size_t) k * HALVES + s * 2;
        rs[k][s] = rsqrtf((sq[0] + sq[1]) / (float) N + m.a[k].eps);
    }
    lanes::lds_barrier();
    for (int idx = t; idx < T * PR; idx += UT) {
        const int k = idx / PR, row = idx - k * PR;
        if (row >= LR && (blockIdx.x != 0 || m.a[k].q8_inject == nullptr)) continue;
        const auto p = lanes::global_mem(m.part) + (size_t) k * HALVES * PR + row;
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < HC; ++h) s = fmaf(rs[k][h], p[2 * h * PR] + p[(2 * h + 1) * PR], s);
        if (row < LR) {
            const float x = s * (1.0f / HC);
            lo[k][row] = x / (1.0f + __expf(-x));
        } else lanes::global_mem(m.a[k].inject_out)[row - LR] = s;
    }
    lanes::lds_barrier();
    float acc[C][OWN][4] = {};
    each<T, LU>([&](int k, int u) {
        const float* const x = &lo[k][(u * 4 + q) * 8];
        const float4 a = *reinterpret_cast<const float4*>(x), b = *reinterpret_cast<const float4*>(x + 4);
#pragma unroll
        for (int g = 0; g < C; ++g) acc[g][k >> 2][k & 3] = add8(w[g][u], a, b, acc[g][k >> 2][k & 3]);
    });
#pragma unroll
    for (int g = 0; g < C; ++g)
#pragma unroll
        for (int o = 0; o < OWN; ++o) {
            const float s = lanes::tsum<4, 2>(acc[g][o], lane);   // four tokens' sums over the row's four lanes: token q in lane q
            const int k = q + o * 4;
            if (k >= T) continue;
            if (m.a[k].apply) lanes::global_mem(m.a[k].R_out)[c * N + first + g * UC + col] = r[g][o];
            mix[k][c][g * UC + col] = r[g][o] * norm[g] * rs[k][c] * sigmoid(s);
        }
    lanes::lds_barrier();
    if (wave >= T * C) return;
    const int k = wave / C, at = wave % C;   // a wave has 32 columns of a token
    const float* const s = &mix[k][0][at * UC + lane];
    const float x = (((s[0] + s[UC * C]) + s[2 * UC * C]) + s[3 * UC * C]) * (1.0f / HC);
    lanes::global_mem(m.a[k].mixed)[first + at * UC + lane] = x;
    if constexpr (Q8) {   // native_quantize_q8_1's block of these 32 values
        const float most = lanes::lane_fmax(fabsf(x)), sum = lanes::lane_sum(x), scale = q8_1_finite(most / 127.0f);
        Q81* y = reinterpret_cast<Q81*>(m.a[k].q8_mixed) + blockIdx.x * C + at;
        y->qs[lane] = q8_1_quant(x, scale, most);
        if (lane == 0) y->ds = q8_1_ds(scale, sum);
    }
}

template <int T>
void launch_q8(const HcArgs& m, bool q8, cudaStream_t st, unsigned long long* stamps, int at) {
    constexpr int ROWS = down_waves(T) * down_rows(T), BLOCKS = N / (UC * up_cols(T));
    static_assert(N % (UC * up_cols(T)) == 0 && T * up_cols(T) <= UT / 32);
    if (stamps) gpu_stamp(stamps, at, st);
    dec_hc_down_q8_kernel<T><<<dim3((PR + ROWS - 1) / ROWS, HALVES), down_waves(T) * 32, 0, st>>>(m);
    if (stamps) gpu_stamp(stamps, at + 1, st);
    if (q8) dec_hc_up_q8_kernel<T, true><<<BLOCKS, UT, 0, st>>>(m);
    else dec_hc_up_q8_kernel<T, false><<<BLOCKS, UT, 0, st>>>(m);
}
void launch_q8(int n, const HcArgs& m, bool q8, cudaStream_t st, unsigned long long* stamps, int at) {
    switch (n) {
        case 1: launch_q8<1>(m, q8, st, stamps, at); break;
        case 2: launch_q8<2>(m, q8, st, stamps, at); break;
        case 3: launch_q8<3>(m, q8, st, stamps, at); break;
        case 4: launch_q8<4>(m, q8, st, stamps, at); break;
        case 5: launch_q8<5>(m, q8, st, stamps, at); break;
        case 6: launch_q8<6>(m, q8, st, stamps, at); break;
        case 7: launch_q8<7>(m, q8, st, stamps, at); break;
        default: launch_q8<8>(m, q8, st, stamps, at); break;
    }
}
}  // namespace

bool dec_hc_read(const FusedGrArgs* a, int n_tok, float* scratch, void* stream, unsigned long long* stamps, int at) {
    if (!kShape || n_tok < 1 || n_tok > kFusedGrMaxT || scratch == nullptr) return false;
    bool q8 = true;
    const bool q8_0 = a[0].q8_down != nullptr && a[0].q8_up != nullptr;   // the weights, all three of them
    if (q8_0 && a[0].w_inject != nullptr && a[0].q8_inject == nullptr) return false;
    for (int t = 0; t < n_tok; ++t) {
        const FusedGrArgs& x = a[t];
        if ((!q8_0 && (!x.w_down || !x.w_up)) || x.s_down || x.s_up || (x.apply && !x.R_out)) return false;
        q8 = q8 && x.q8_mixed != nullptr;
    }
    static_assert(HALVES * PR + HALVES <= HC * N, "a token's partial sums fit its part of the scratch");
    const cudaStream_t st = (cudaStream_t) stream;
    // BF16: 7 and 8 tokens go in two halves: together their values do not fit the registers, and scratch memory costs more than the two launches
    static_assert(kFusedGrMaxT <= 8);
    for (int first = 0, n; first < n_tok; first += n) {
        n = q8_0 || n_tok <= WIDEST ? n_tok : first == 0 ? (n_tok + 1) / 2 : n_tok - first;
        HcArgs m;
        for (int t = 0; t < n; ++t) m.a[t] = a[first + t];
        m.part = scratch;
        m.sq = scratch + (size_t) n * HALVES * PR;
        unsigned long long* const at_first = first == 0 ? stamps : nullptr;
        if (q8_0) launch_q8(n, m, q8, st, at_first, at);
        else switch (n) {
            case 1: launch<1>(m, q8, st, at_first, at); break;
            case 2: launch<2>(m, q8, st, at_first, at); break;
            case 3: launch<3>(m, q8, st, at_first, at); break;
            case 4: launch<4>(m, q8, st, at_first, at); break;
            case 5: launch<5>(m, q8, st, at_first, at); break;
            default: launch<6>(m, q8, st, at_first, at); break;
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "dec_hc_read: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
#else
bool dec_hc_read(const FusedGrArgs*, int, float*, void*, unsigned long long*, int) { return false; }
#endif
}  // namespace strata::kernels
