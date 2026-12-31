// src/kernels/cuda/q8_experts.cu - see include/strata/kernels/q8_experts.hpp.
//
// At 25 to 90 MB a layer these launches run at the memory's speed (q8_rows.cuh).  A value depends on its weights and its activations alone, not
// on the group's size or the window's length.
#include "strata/kernels/q8_experts.hpp"

#include "strata/core/geometry.hpp"

#include <cstdio>
#include <cstdlib>

#include "q8_rows.cuh"

namespace strata::kernels {

#if !defined(STRATA_NANO)   // (its experts are MXFP4: nano_experts.cu)
namespace {
using namespace q8;
constexpr int NE = (int) strata::core::kCompiledGeometry.n_embd, NF = (int) strata::core::kCompiledGeometry.n_ff;
constexpr size_t GU_ROW = (size_t) NE / 32 * BLOCK, D_ROW = (size_t) NF / 32 * BLOCK;
constexpr size_t UP = GU_ROW * NF, DOWN = 2 * UP, BYTES = DOWN + D_ROW * NE;   // the blob: gate, up, down
constexpr int WAVES = 4;                                                    // a block's
constexpr int C = 4;                                                        // hidden columns of a wave
constexpr int DR = 4;                                                       // down rows of 16 lanes, a wave has two sets of them

// Entries [e, e1) of one expert, their hidden columns c0 .. c0 + C (a wave's): gate and up rows, then SwiGLU.  tok(e): the entry's row of x.
template <typename Tok>
__device__ __forceinline__ void gate_up(Weights blob, int e, int e1, const Tok& tok, int c0, const float* __restrict__ x, float* __restrict__ h) {
    const int lane = threadIdx.x & 31;
    Weights rows[2 * C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        rows[c] = blob + (size_t) (c0 + c) * GU_ROW;
        rows[C + c] = blob + UP + (size_t) (c0 + c) * GU_ROW;
    }
    for (; e < e1; e += CHUNK)
        with_entries(e1 - e, [&](auto count) {
            constexpr int M = decltype(count)::value, P = lanes::pow2_ceil(M * C), SH = lanes::tshift<P>();
            const float* xr[M];
#pragma unroll
            for (int m = 0; m < M; ++m) xr[m] = x + (size_t) tok(e + m) * NE;
            float acc[M * 2 * C] = {}, gate[P] = {}, up[P] = {};
            add_blocks<NE / 32, 32, M, 2 * C>(rows, xr, lane, acc);
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    gate[m * C + c] = acc[m * 2 * C + c];
                    up[m * C + c] = acc[m * 2 * C + C + c];
                }
            const float vg = lanes::tsum<P>(gate, lane), vu = lanes::tsum<P>(up, lane);
            const int j = lane >> SH;   // value j = column j % C of entry j / C
            if ((lane & ((1 << SH) - 1)) == 0 && j < M * C)
                h[(size_t) (e + j / C) * NF + c0 + j % C] = vg / (1.0f + __expf(-vg)) * vu;
        });
}
// The same entries, output rows r0 .. r0 + DR (16 lanes').  dst(e): the entry's row of `out`.
template <typename Dst>
__device__ __forceinline__ void down(Weights blob, int e, int e1, const Dst& dst, int r0, const float* __restrict__ h, float* __restrict__ out) {
    const int lane = threadIdx.x & 15;
    Weights rows[DR];
#pragma unroll
    for (int r = 0; r < DR; ++r) rows[r] = blob + DOWN + (size_t) (r0 + r) * D_ROW;
    for (; e < e1; e += CHUNK)
        with_entries(e1 - e, [&](auto count) {
            constexpr int M = decltype(count)::value, P = lanes::pow2_ceil(M * DR), SH = lanes::tshift<P, 16>();
            static_assert(P <= 16);
            const float* xr[M];
#pragma unroll
            for (int m = 0; m < M; ++m) xr[m] = h + (size_t) (e + m) * NF;
            float acc[M * DR] = {}, v[P] = {};
            add_blocks<NF / 32, 16, M, DR>(rows, xr, lane, acc);
#pragma unroll
            for (int j = 0; j < M * DR; ++j) v[j] = acc[j];
            const float s = lanes::tsum<P, 8>(v, lane);
            const int j = lane >> SH;   // value j = row j % DR of entry j / DR
            if ((lane & ((1 << SH) - 1)) == 0 && j < M * DR) out[(size_t) dst(e + j / DR) * NE + r0 + j % DR] = s;
        });
}
__device__ __forceinline__ int first_col() { return (blockIdx.x * WAVES + (threadIdx.x >> 5)) * C; }
__device__ __forceinline__ int first_row() { return (blockIdx.x * WAVES * 2 + (threadIdx.x >> 4)) * DR; }

__global__ void __launch_bounds__(WAVES * 32) q8_gate_up_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                                const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                                const float* __restrict__ x, float* __restrict__ h) {
    const int c0 = first_col(), ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y)
        gate_up((Weights) grp_ptr[g], grp_start[g], grp_start[g + 1], [&](int e) { return ent_tok[e]; }, c0, x, h);
}
__global__ void __launch_bounds__(WAVES * 32) q8_down_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                             const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                             const float* __restrict__ h, float* __restrict__ out) {
    const int r0 = first_row(), ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y)
        down((Weights) grp_ptr[g], grp_start[g], grp_start[g + 1], [&](int e) { return ent_dst[e]; }, r0, h, out);
}

// one row of x: entry g is expert ids[g] of the table `base`, the last one the expert at `extra`
__device__ __forceinline__ Weights row_blob(const int32_t* ids, const uint8_t* base, const uint8_t* extra, int g) {
    return (Weights) (g + 1 < (int) gridDim.y ? base + (size_t) ids[g] * BYTES : extra);
}
__global__ void __launch_bounds__(WAVES * 32) q8_row_gate_up_kernel(const int32_t* __restrict__ ids, const uint8_t* base, const uint8_t* extra,
                                                                    const float* __restrict__ x, float* __restrict__ h) {
    const int g = blockIdx.y;
    gate_up(row_blob(ids, base, extra, g), g, g + 1, [](int) { return 0; }, first_col(), x, h);
}
__global__ void __launch_bounds__(WAVES * 32) q8_row_down_kernel(const int32_t* __restrict__ ids, const uint8_t* base, const uint8_t* extra,
                                                                 const float* __restrict__ h, float* __restrict__ out) {
    const int g = blockIdx.y;
    down(row_blob(ids, base, extra, g), g, g + 1, [](int e) { return e; }, first_row(), h, out);
}

// a short prompt's experts: g is the expert at b.at[g], its entries are [start[g], start[g + 1])
struct Blobs { const uint8_t* at[kQ8Blobs]; };
__global__ void __launch_bounds__(WAVES * 32) q8_blobs_gate_up_kernel(const Blobs b, const int32_t* __restrict__ start, const int32_t* __restrict__ ent_tok,
                                                                      const float* __restrict__ x, float* __restrict__ h) {
    const int g = blockIdx.y;
    gate_up((Weights) b.at[g], start[g], start[g + 1], [&](int e) { return ent_tok[e]; }, first_col(), x, h);
}
__global__ void __launch_bounds__(WAVES * 32) q8_blobs_down_kernel(const Blobs b, const int32_t* __restrict__ start, const float* __restrict__ h,
                                                                   float* __restrict__ out) {
    const int g = blockIdx.y;
    down((Weights) b.at[g], start[g], start[g + 1], [](int e) { return e; }, first_row(), h, out);
}

void done(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
}  // namespace

bool q8_experts_f32(const NativeExpertLayout& L) noexcept {
    return L.gu_type == 8 && L.d_type == 8 && L.n_embd == NE && L.n_ff == NF && L.gu_row == GU_ROW && L.d_row == D_ROW && L.up_off == UP &&
           L.down_off == DOWN && L.tail_off == 0 && L.had_block == 0 && !L.gu_nib && NF % (WAVES * 4) == 0 && NE % (WAVES * 2 * DR) == 0;
}
void q8_expert_gate_up(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                       const int32_t* ent_tok, int64_t grid_groups, const float* x, float* h, void* stream) {
    (void) L;
    const auto s = (cudaStream_t) stream;
    q8_gate_up_kernel<<<dim3(NF / (WAVES * C), (unsigned) grid_groups), WAVES * 32, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x, h);
    done("q8_expert_gate_up");
}
void q8_expert_down(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                    const int32_t* ent_dst, int64_t grid_groups, const float* h, float* out, void* stream) {
    (void) L;
    q8_down_kernel<<<dim3(NE / (WAVES * 2 * DR), (unsigned) grid_groups), WAVES * 32, 0, (cudaStream_t) stream>>>(grp_ptr, grp_start, n_groups,
                                                                                                             ent_dst, h, out);
    done("q8_expert_down");
}
void q8_experts_blobs(const uint8_t* const* blobs, int n, const int32_t* start, const int32_t* ent_tok, const float* x, float* h, float* out, void* stream) {
    if (n < 1) return;
    if (n > kQ8Blobs || ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(h)) & 15) != 0) {
        std::fprintf(stderr, "q8_experts_blobs: %d experts, rows at %p and %p\n", n, (const void*) x, (void*) h);
        std::exit(1);
    }
    Blobs b{};
    for (int i = 0; i < n; ++i) b.at[i] = blobs[i];
    const auto s = (cudaStream_t) stream;
    q8_blobs_gate_up_kernel<<<dim3(NF / (WAVES * C), (unsigned) n), WAVES * 32, 0, s>>>(b, start, ent_tok, x, h);
    q8_blobs_down_kernel<<<dim3(NE / (WAVES * 2 * DR), (unsigned) n), WAVES * 32, 0, s>>>(b, start, h, out);
    done("q8_experts_blobs");
}
void q8_experts_row_gate_up(const int32_t* ids, int k, const uint8_t* base, const uint8_t* extra, const float* x, float* h, void* stream) {
    q8_row_gate_up_kernel<<<dim3(NF / (WAVES * C), (unsigned) k + 1), WAVES * 32, 0, (cudaStream_t) stream>>>(ids, base, extra, x, h);
    done("q8_experts_row_gate_up");
}
void q8_experts_row_down(const int32_t* ids, int k, const uint8_t* base, const uint8_t* extra, const float* h, float* out, void* stream) {
    q8_row_down_kernel<<<dim3(NE / (WAVES * 2 * DR), (unsigned) k + 1), WAVES * 32, 0, (cudaStream_t) stream>>>(ids, base, extra, h, out);
    done("q8_experts_row_down");
}
#else
bool q8_experts_f32(const NativeExpertLayout&) noexcept { return false; }
void q8_expert_gate_up(const NativeExpertLayout&, const unsigned long long*, const int32_t*, const int32_t*, const int32_t*, int64_t,
                       const float*, float*, void*) { std::abort(); }
void q8_expert_down(const NativeExpertLayout&, const unsigned long long*, const int32_t*, const int32_t*, const int32_t*, int64_t, const float*,
                    float*, void*) { std::abort(); }
void q8_experts_row_gate_up(const int32_t*, int, const uint8_t*, const uint8_t*, const float*, float*, void*) { std::abort(); }
void q8_experts_row_down(const int32_t*, int, const uint8_t*, const uint8_t*, const float*, float*, void*) { std::abort(); }
void q8_experts_blobs(const uint8_t* const*, int, const int32_t*, const int32_t*, const float*, float*, float*, void*) { std::abort(); }
#endif

}  // namespace strata::kernels
