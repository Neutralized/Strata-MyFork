// dec_hc.cu - see dec_hc.hpp.
//
//   down: a block computes 16 rows of w_down (then w_inject) over one half of one stream for all tokens.  The inputs, R' * w_norm with
//         R' = R + bo * 2 sigmoid(inj / 4), are made once a block in local memory; the first block row also sums R'^2.  The streams' norms are
//         not known yet, so what is stored are the partial sums of each half stream.
//   up:   a block computes 32 columns of the result: it weighs the partial sums with the streams' norms, takes the silu, multiplies the 4 x 32
//         rows of w_up and averages the gated streams.  The block with the first columns also writes the injections.
//
// The order of every sum follows from the shape alone, contraction is off, so a token's bits do not depend on the window.
#include "strata/kernels/dec_hc.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cstdio>
#include <cstdlib>

#include "dec_lanes.cuh"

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
}  // namespace

bool dec_hc_read(const FusedGrArgs* a, int n_tok, float* scratch, void* stream, unsigned long long* stamps, int at) {
    if (!kShape || n_tok < 1 || n_tok > kFusedGrMaxT || scratch == nullptr) return false;
    bool q8 = true;
    for (int t = 0; t < n_tok; ++t) {
        const FusedGrArgs& x = a[t];
        if (!x.w_down || !x.w_up || x.s_down || x.s_up || (x.apply && !x.R_out)) return false;
        q8 = q8 && x.q8_mixed != nullptr;
    }
    static_assert(HALVES * PR + HALVES <= HC * N, "a token's partial sums fit its part of the scratch");
    const cudaStream_t st = (cudaStream_t) stream;
    // 7 and 8 tokens go in two halves: together their values do not fit the registers, and scratch memory costs more than the two launches
    for (int first = 0, n; first < n_tok; first += n) {
        n = n_tok <= WIDEST ? n_tok : first == 0 ? (n_tok + 1) / 2 : n_tok - first;
        HcArgs m;
        for (int t = 0; t < n; ++t) m.a[t] = a[first + t];
        m.part = scratch;
        m.sq = scratch + (size_t) n * HALVES * PR;
        unsigned long long* const at_first = first == 0 ? stamps : nullptr;
        switch (n) {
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
