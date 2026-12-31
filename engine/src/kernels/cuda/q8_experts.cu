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

// a wave: C hidden columns, their gate and up rows
__global__ void __launch_bounds__(WAVES * 32) q8_gate_up_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                                const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                                const float* __restrict__ x, float* __restrict__ h) {
    const int lane = threadIdx.x & 31, c0 = (blockIdx.x * WAVES + (threadIdx.x >> 5)) * C, ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const Weights blob = (Weights) grp_ptr[g];
        Weights rows[2 * C];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            rows[c] = blob + (size_t) (c0 + c) * GU_ROW;
            rows[C + c] = blob + UP + (size_t) (c0 + c) * GU_ROW;
        }
        const int e1 = grp_start[g + 1];
        for (int e = grp_start[g]; e < e1; e += CHUNK)
            with_entries(e1 - e, [&](auto count) {
                constexpr int M = decltype(count)::value, P = lanes::pow2_ceil(M * C), SH = lanes::tshift<P>();
                const float* xr[M];
#pragma unroll
                for (int m = 0; m < M; ++m) xr[m] = x + (size_t) ent_tok[e + m] * NE;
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
}

// a wave: two sets of 16 lanes, each DR rows
__global__ void __launch_bounds__(WAVES * 32) q8_down_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                             const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                             const float* __restrict__ h, float* __restrict__ out) {
    const int lane = threadIdx.x & 15, r0 = (blockIdx.x * WAVES * 2 + (threadIdx.x >> 4)) * DR, ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const Weights blob = (Weights) grp_ptr[g];
        Weights rows[DR];
#pragma unroll
        for (int r = 0; r < DR; ++r) rows[r] = blob + DOWN + (size_t) (r0 + r) * D_ROW;
        const int e1 = grp_start[g + 1];
        for (int e = grp_start[g]; e < e1; e += CHUNK)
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
                if ((lane & ((1 << SH) - 1)) == 0 && j < M * DR) out[(size_t) ent_dst[e + j / DR] * NE + r0 + j % DR] = s;
            });
    }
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
#else
bool q8_experts_f32(const NativeExpertLayout&) noexcept { return false; }
void q8_expert_gate_up(const NativeExpertLayout&, const unsigned long long*, const int32_t*, const int32_t*, const int32_t*, int64_t,
                       const float*, float*, void*) { std::abort(); }
void q8_expert_down(const NativeExpertLayout&, const unsigned long long*, const int32_t*, const int32_t*, const int32_t*, int64_t, const float*,
                    float*, void*) { std::abort(); }
#endif

}  // namespace strata::kernels
