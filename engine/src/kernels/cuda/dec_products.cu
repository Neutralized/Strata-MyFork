// dec_products.cu - see dec_products.hpp.
//
// A block computes 8 rows for all tokens: the weights once, the activations once for the 8 rows.  A lane takes 8 weights (16 bytes) at a
// step, so a wave's step is 256 weights = 4 cache lines of each row; the NW waves of a block stride over the row.  U steps are loaded
// before their arithmetic.  A step's 8 products are two chains of 4 fused adds, then one add into the lane's sum.  The waves' sums go
// through DPP (tsum), the block's through local memory.
#include "strata/kernels/dec_products.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cfloat>
#include <stdexcept>
#include <string>

#include "dec_lanes.cuh"

namespace strata::kernels {

#if STRATA_DEC_AMD
#pragma clang fp contract(off)
namespace {
using namespace dec;

constexpr int DP_ROWS = 8;

struct DpPart { const uint16_t *w, *w2; float* y; const float *a, *b; int64_t ldy; int n_out, out, end; };
struct DpArgs { DpPart p[kDecParts]; const float* x; int64_t ldx; int k; };
struct DpRoute : DpArgs { int32_t* ids; float* weights; uint32_t* count; };

/// native_router.cu's top 10 of 512, one wave a token, the same arithmetic in the same order: the softmax over all experts, a NaN last, of
/// equal probabilities the expert with the lower number, the weights over the sum of the selected ones.
__device__ __forceinline__ void top10(STRATA_CARD const float* logits, STRATA_CARD int32_t* ids, STRATA_CARD float* weights) {
    constexpr int V = 16, K = 10;
    const int lane = threadIdx.x & 31;
    float p[V], top = -INFINITY, sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) { p[i] = logits[lane + i * 32]; top = fmaxf(top, p[i]); }
    top = lanes::lane_fmax(top);
#pragma unroll
    for (int i = 0; i < V; ++i) { p[i] = expf(p[i] - top); sum += p[i]; }
    const float r = 1.0f / lanes::lane_sum(sum);
#pragma unroll
    for (int i = 0; i < V; ++i) { p[i] *= r; if (__isnanf(p[i])) p[i] = -FLT_MAX; }
    float mine = 0.0f, picked = 0.0f;
#pragma unroll 1
    for (int k = 0; k < K; ++k) {
        float best = p[0];
        int at = 0;
#pragma unroll
        for (int i = 1; i < V; ++i) if (p[i] > best) { best = p[i]; at = i; }
        const uint64_t w = lanes::lane_max(((uint64_t) lanes::order_key(best) << 32) | (uint32_t) ~(lane + at * 32));   // the largest; of equals the lowest expert
        const int e = (int) ~(uint32_t) w;
        if ((e & 31) == lane) {
#pragma unroll
            for (int i = 0; i < V; ++i) if (i == at) p[i] = -INFINITY;   // no indexed store: the values stay in registers
            ids[k] = e;
            picked += best;
        }
        const float b = lanes::lane_read(best, e & 31);
        if (k == lane) mine = b;
    }
    const float inverse = 1.0f / fmaxf(lanes::lane_sum(picked), 6.103515625e-5f);
    if (lane < K) weights[lane] = mine * inverse;
}

// L: weights a lane and step (8, or 4 for a width that is not whole 256)
template <int T, int L, int NW, int U, typename A = DpArgs>
__global__ void __launch_bounds__(NW * 32) dec_products_kernel(const A a) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    int i = 0, b = (int) blockIdx.x;
#pragma unroll 1
    while (b >= a.p[i].end) ++i;
    if (i > 0) b -= a.p[i - 1].end;
    const DpPart& p = a.p[i];
    const bool pair = p.out == kDecSwiglu;
    const int row0 = b * (pair ? DP_ROWS / 2 : DP_ROWS), K = a.k, steps = K / (L * 32);
    using W = std::conditional_t<L == 8, U32x4, U32x2>;
    STRATA_CARD const uint16_t* wr[DP_ROWS];
    STRATA_CARD const float* xr[T];
#pragma unroll
    for (int r = 0; r < DP_ROWS; ++r) {
        const int row = row0 + (pair ? r & (DP_ROWS / 2 - 1) : r);
        wr[r] = lanes::global_mem((pair && r >= DP_ROWS / 2 ? p.w2 : p.w) + (size_t) (row < p.n_out ? row : row0) * K);   // a row past the end: read one that exists
    }
#pragma unroll
    for (int t = 0; t < T; ++t) xr[t] = lanes::global_mem(a.x + (size_t) t * a.ldx);
    float acc[T][DP_ROWS] = {};
    for (int s = wave; s < steps; s += NW * U) {   // steps is a multiple of NW * U (dp_layout)
        W w[U][DP_ROWS];
        F32x4 x[U][T][L / 4];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int at = ((s + u * NW) * 32 + lane) * L;
#pragma unroll
            for (int r = 0; r < DP_ROWS; ++r) w[u][r] = load<W>(wr[r] + at);
#pragma unroll
            for (int t = 0; t < T; ++t)
#pragma unroll
                for (int h = 0; h < L / 4; ++h) x[u][t][h] = load<F32x4>(xr[t] + at + h * 4);
        }
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int r = 0; r < DP_ROWS; ++r)
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    float d = dot4(w[u][r].x, w[u][r].y, x[u][t][0]);
                    if constexpr (L == 8) d += dot4(w[u][r].z, w[u][r].w, x[u][t][1]);
                    acc[t][r] += d;
                }
    }
    // value t * 8 + r of the block: wave sums in one or two groups of up to 32
    constexpr int V = T * DP_ROWS, P0 = V >= 32 ? 32 : lanes::pow2_ceil(V), V1 = V - P0 > 0 ? V - P0 : 0;
    __shared__ float part[NW][V <= P0 ? P0 : 64];
    {
        constexpr int SH = lanes::tshift<P0>();
        float v[P0] = {};
#pragma unroll
        for (int j = 0; j < P0; ++j)
            if (j < V) v[j] = acc[j / DP_ROWS][j % DP_ROWS];
        const float mine = lanes::tsum<P0>(v, lane);
        if ((lane & ((1 << SH) - 1)) == 0) part[wave][lane >> SH] = mine;
    }
    if constexpr (V1 > 0) {
        constexpr int P1 = lanes::pow2_ceil(V1), SH = lanes::tshift<P1>();
        float v[P1] = {};
#pragma unroll
        for (int j = 0; j < V1; ++j) v[j] = acc[(32 + j) / DP_ROWS][j % DP_ROWS];
        const float mine = lanes::tsum<P1>(v, lane);
        if ((lane & ((1 << SH) - 1)) == 0) part[wave][32 + (lane >> SH)] = mine;
    }
    lanes::lds_barrier();
    const int e = threadIdx.x;
    if constexpr (!std::is_same_v<A, DpRoute>) if (e >= V) return;
    auto total = [&](int j) {
        float s = part[0][j] + part[1][j];
        if constexpr (NW >= 4) s += part[2][j] + part[3][j];
        if constexpr (NW == 5) s += part[4][j];
        return s;
    };
    if constexpr (std::is_same_v<A, DpRoute>) {
        __shared__ int last;
        if (e < V) lanes::global_mem(p.y)[(size_t) (e / DP_ROWS) * p.ldy + row0 + e % DP_ROWS] = total(e);
        __threadfence();
        __syncthreads();
        if (e == 0) last = atomicAdd(a.count, 1u) + 1 == gridDim.x;
        __syncthreads();
        if (!last) return;
        __threadfence();   // the other blocks' rows
        for (int t = wave; t < T; t += NW)
            top10(lanes::global_mem((const float*) p.y) + (size_t) t * p.ldy, lanes::global_mem(a.ids) + t * 10, lanes::global_mem(a.weights) + t * 10);
        if (e == 0) *a.count = 0;
        return;
    }
    const int t = e / DP_ROWS, r = e % DP_ROWS, row = row0 + r;
    if (row >= p.n_out || (pair && r >= DP_ROWS / 2)) return;
    float s = total(e);
    switch (p.out) {
        case kDecSigmoid: s = sigmoid(s); break;
        case kDecSoftplus: {
            const float x = s + p.a[row];
            s = (fmaxf(x, 0.0f) + log1pf(__expf(-fabsf(x)))) * p.b[row];
            break;
        }
        case kDecSwiglu: s = __fdividef(s, 1.0f + __expf(-s)) * total(e + DP_ROWS / 2); break;
        case kDecScaled: s *= sigmoid(p.a[t]); break;
        default: break;
    }
    lanes::global_mem(p.y)[(size_t) t * p.ldy + row] = s;
}

// The waves of a block, from the width alone (it decides the order of the sum); the steps in flight, also from T (registers: 8 rows x 4 a
// step for the weights, 8 a token for the activations, 8 sums a token)
template <int T>
void dp_launch(const DpArgs& a, unsigned blocks, cudaStream_t st) {
    constexpr bool two = T <= 4;
    const int steps = a.k / 256;
    if (a.k % 256 != 0) dec_products_kernel<T, 4, 5, 1><<<blocks, 160, 0, st>>>(a);
    else if (steps % 4 == 0) {
        if (two && steps % 8 == 0) dec_products_kernel<T, 8, 4, two ? 2 : 1><<<blocks, 128, 0, st>>>(a);
        else dec_products_kernel<T, 8, 4, 1><<<blocks, 128, 0, st>>>(a);
    } else if (steps % 5 == 0) dec_products_kernel<T, 8, 5, 1><<<blocks, 160, 0, st>>>(a);
    else dec_products_kernel<T, 8, 2, 1><<<blocks, 64, 0, st>>>(a);
}

template <int T>
void dp_route(const DpRoute& a, unsigned blocks, cudaStream_t st) { dec_products_kernel<T, 8, 5, 1, DpRoute><<<blocks, 160, 0, st>>>(a); }

}  // namespace

bool dec_route_ok(int64_t k, int64_t n_expert, int64_t top) { return k == 2560 && n_expert == 512 && top == 10; }
void dec_route(const DecRoute& r, int64_t k, int T, void* stream) {
    if (!dec_route_ok(k, 512, 10) || T < 1 || T > kDecRouteMaxT || !r.w || !r.x || r.ldx < k || !r.logits || !r.ids || !r.weights || !r.count ||
        (((uintptr_t) r.w | (uintptr_t) r.x) & 3u) != 0)
        throw std::invalid_argument("dec_route: invalid arguments");
    DpRoute a{};
    const int blocks = 512 / DP_ROWS;
    a.p[0] = {r.w, nullptr, r.logits, nullptr, nullptr, 512, 512, kDecPlain, blocks};
    a.x = r.x; a.ldx = r.ldx; a.k = (int) k;
    a.ids = r.ids; a.weights = r.weights; a.count = r.count;
    const cudaStream_t st = (cudaStream_t) stream;
    switch (T) {
        case 1: dp_route<1>(a, blocks, st); break;
        case 2: dp_route<2>(a, blocks, st); break;
        case 3: dp_route<3>(a, blocks, st); break;
        case 4: dp_route<4>(a, blocks, st); break;
        default: dp_route<5>(a, blocks, st); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("dec_route launch: ") + cudaGetErrorString(e));
}

bool dec_products_ok(int64_t k) {
    if (k <= 0 || k > (1 << 20) || k % 128 != 0) return false;
    return k % 256 != 0 ? k % 640 == 0 : k % 512 == 0 || k % 1280 == 0;   // dp_launch's layouts take whole steps only
}

void dec_products(const DecPart* parts, int n, const float* x, int64_t ldx, int64_t k, int T, void* stream) {
    bool ok = parts != nullptr && n >= 1 && n <= kDecParts && x != nullptr && ((uintptr_t) x & 3u) == 0 && ldx >= k && T >= 1 && T <= kWindowMaxT && dec_products_ok(k);
    for (int i = 0; ok && i < n; ++i) {
        const DecPart& p = parts[i];
        ok = p.w != nullptr && ((uintptr_t) p.w & 3u) == 0 && p.y != nullptr && p.n_out > 0 && (T == 1 || p.ldy >= p.n_out) &&
             (p.out != kDecSwiglu || p.w2 != nullptr) && (p.out != kDecSoftplus || (p.a != nullptr && p.b != nullptr)) && (p.out != kDecScaled || p.a != nullptr);
    }
    if (!ok) throw std::invalid_argument("dec_products: invalid arguments");
    for (int t0 = 0; t0 < T; t0 += 8) {
        const int nt = T - t0 < 8 ? T - t0 : 8;
        DpArgs a{};
        int end = 0;
        for (int i = 0; i < n; ++i) {
            const DecPart& p = parts[i];
            const int rows = p.out == kDecSwiglu ? DP_ROWS / 2 : DP_ROWS;
            end += (p.n_out + rows - 1) / rows;
            a.p[i] = {p.w, p.w2, p.y + (size_t) t0 * p.ldy, p.out == kDecScaled ? p.a + t0 : p.a, p.b, p.ldy, p.n_out, p.out, end};
        }
        a.x = x + (size_t) t0 * ldx;
        a.ldx = ldx;
        a.k = (int) k;
        const cudaStream_t st = (cudaStream_t) stream;
        switch (nt) {
            case 1: dp_launch<1>(a, (unsigned) end, st); break;
            case 2: dp_launch<2>(a, (unsigned) end, st); break;
            case 3: dp_launch<3>(a, (unsigned) end, st); break;
            case 4: dp_launch<4>(a, (unsigned) end, st); break;
            case 5: dp_launch<5>(a, (unsigned) end, st); break;
            case 6: dp_launch<6>(a, (unsigned) end, st); break;
            case 7: dp_launch<7>(a, (unsigned) end, st); break;
            default: dp_launch<8>(a, (unsigned) end, st); break;
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("dec_products launch: ") + cudaGetErrorString(e));
    }
}
#else
bool dec_products_ok(int64_t) { return false; }
void dec_products(const DecPart*, int, const float*, int64_t, int64_t, int, void*) { throw std::runtime_error("dec_products: not in this build"); }
bool dec_route_ok(int64_t, int64_t, int64_t) { return false; }
void dec_route(const DecRoute&, int64_t, int, void*) { throw std::runtime_error("dec_route: not in this build"); }
#endif

}  // namespace strata::kernels
