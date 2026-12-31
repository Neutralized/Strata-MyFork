// src/kernels/cuda/q8_products.cu - see include/strata/kernels/q8_products.hpp.  Blocks of 4 waves, a wave takes R rows of one matrix.
#include "strata/kernels/q8_products.hpp"

#include <stdexcept>
#include <string>

#include "q8_rows.cuh"

namespace strata::kernels {
#if !defined(STRATA_NANO)
namespace {
using namespace q8;
constexpr int WAVES = 4;
struct Args { Q8Part p[kQ8Parts]; int end[kQ8Parts]; };   // end: the first block behind the part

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
}  // namespace

bool q8_products_ok(int64_t n_in) noexcept { return n_in == 512 || n_in == 2048 || n_in == 2560 || n_in == 4096; }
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
        case 2560: launch<80>(a, n, s); break;
        default: launch<128>(a, n, s); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("q8_products launch: ") + cudaGetErrorString(e));
}
#else
bool q8_products_ok(int64_t) noexcept { return false; }
void q8_products(const Q8Part*, int, int64_t, void*) { throw std::runtime_error("q8_products: not in this build"); }
#endif
}  // namespace strata::kernels
