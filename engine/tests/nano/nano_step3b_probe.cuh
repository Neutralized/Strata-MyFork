// tests/nano/nano_step3b_probe.cuh - the kernels of nano_bits_parity's part "step3probe" and of step3kernels' first part: this card's instructions
// on every input of a range.  Two files compile it, since the answers may depend on the mode a kernel runs in: nano_step3b_probe_nano.cu with
// the options of the engine's Nano kernels (F32 denormals flushed), nano_step3b_probe_std.cu with the default ones (kept).
#include "../../src/kernels/cuda/lane_ops.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "nano_step3b_probe.hpp"

namespace PROBE_NAMESPACE {
namespace {
namespace lanes = strata::kernels::lanes;
#define WAIT_ALU "\n s_wait_alu depctr_va_vdst(0) depctr_va_sdst(0)"   // the compiler does not see into the asm: no wait of its own
#pragma clang fp contract(off) reciprocal(off)
__device__ __forceinline__ bool same(float a, float b) {   // on the bits: a comparison of floats would flush, too
    const uint32_t x = __float_as_uint(a), y = __float_as_uint(b);
    return x == y || ((x & 0x7fffffffu) > 0x7f800000u && (y & 0x7fffffffu) > 0x7f800000u);
}
__device__ __forceinline__ void tally(bool differs, uint32_t in, unsigned long long* n) {   // n[0]: how many, n[1]: one of them
    if (differs) { atomicAdd(&n[0], 1ull); atomicExch(&n[1], (unsigned long long) in); }
}
// block b takes the 2^16 inputs whose upper half is from + b
template <int F>
__global__ void k_probe_all(unsigned from, unsigned long long* n) {
    const uint32_t u = (from + blockIdx.x) << 16;
    if constexpr (F == 0) {
        for (uint32_t in = u + threadIdx.x; in - u < 65536u; in += 256) {   // lanes::clamp_half and the conversion after it against the two comparisons
            const float x = __uint_as_float(in);
            const half a = __float2half(lanes::clamp_half(x)), b = __float2half(x > 65504.0f ? 65504.0f : x < -65504.0f ? -65504.0f : x);
            uint16_t p, q; __builtin_memcpy(&p, &a, 2); __builtin_memcpy(&q, &b, 2);
            tally(p != q && !((p & 0x7fff) > 0x7c00 && (q & 0x7fff) > 0x7c00), in, n);
        }
    }
#if STRATA_LANE_OPS_AMD && defined(__GFX12__)
    if constexpr (F == 1 || F == 2) {   // V_S_EXP_F32 / V_S_RSQ_F32 (a scalar register: a wave takes 2^13 inputs one by one) against the vector forms
        const uint32_t w = __builtin_amdgcn_readfirstlane(u + (threadIdx.x >> 5) * 8192u);
        for (uint32_t si = w; si - w < 8192u; ++si) {
            float s, v;
            if constexpr (F == 1) { asm("v_s_exp_f32 %0, %1" WAIT_ALU : "=s"(s) : "s"(si)); asm("v_exp_f32_e32 %0, %1" WAIT_ALU : "=v"(v) : "v"(si)); }
            else { asm("v_s_rsq_f32 %0, %1" WAIT_ALU : "=s"(s) : "s"(si)); asm("v_rsq_f32_e32 %0, %1" WAIT_ALU : "=v"(v) : "v"(si)); }
            if ((threadIdx.x & 31) == 0) tally(!same(s, v), si, n);
        }
    }
#endif
}
// the corrected quotient against the division, every positive x from 1e-30 on: the smallest one the engine gives it (the norms add 1e-6
// or more, the int8 blocks test for 1e-30)
template <int H>
__global__ void k_probe_div(unsigned from, unsigned long long* n) {
    const uint32_t u = ((from + blockIdx.x) << 16) + threadIdx.x * 256;
    volatile float h = (float) H; const float d = h;
    for (uint32_t k = 0; k < 256; ++k) {
        const uint32_t in = u + k; const float x = __uint_as_float(in);
        if (in < 0x0da24260u) continue;
        tally(!same(lanes::div_const<H>(x), x / d), in, n);
    }
}
// V_DOT2_F32_F16 / V_DOT2_F32_BF16, the results for the host to compare
template <bool BF>
__global__ void k_probe_dot2(const Dot2* __restrict__ in, int cnt, float* __restrict__ out) {
#if STRATA_LANE_OPS_AMD && defined(__GFX12__)
    for (int i = (int) (blockIdx.x * blockDim.x + threadIdx.x); i < cnt; i += (int) (gridDim.x * blockDim.x)) {
        const Dot2 d = in[i]; float r;
        if constexpr (BF) asm("v_dot2_f32_bf16 %0, %1, %2, %3" WAIT_ALU : "=v"(r) : "v"(d.a), "v"(d.b), "v"(d.c));
        else asm("v_dot2_f32_f16 %0, %1, %2, %3" WAIT_ALU : "=v"(r) : "v"(d.a), "v"(d.b), "v"(d.c));
        out[i] = r;
    }
#else
    (void) in; (void) cnt; (void) out;
#endif
}
__global__ void k_probe_few(float* o, volatile const float* x) {
    if (threadIdx.x == 0) { o[0] = rsqrtf(x[0]); o[1] = logf(x[1]); o[2] = 1.0f / x[2]; o[3] = 1.0f / x[3]; }
}
}  // namespace

void all(int f, unsigned from, unsigned blocks, unsigned long long* n, cudaStream_t st) {
    const auto k = f == 0 ? k_probe_all<0> : f == 1 ? k_probe_all<1> : k_probe_all<2>;
    k<<<blocks, 256, 0, st>>>(from, n);
}
void quotient(int H, unsigned long long* n, cudaStream_t st) {
    const auto k = H == 48 ? k_probe_div<48> : H == 96 ? k_probe_div<96> : H == 127 ? k_probe_div<127> : H == 192 ? k_probe_div<192> : H == 768 ? k_probe_div<768> : k_probe_div<3072>;
    k<<<0x7f81, 256, 0, st>>>(0u, n);   // to +infinity
}
void dot2(bool bf, const Dot2* in, int cnt, float* out, cudaStream_t st) {
    const auto k = bf ? k_probe_dot2<true> : k_probe_dot2<false>;
    k<<<4096, 256, 0, st>>>(in, cnt, out);
}
void few(float* o, const float* x, cudaStream_t st) { k_probe_few<<<1, 32, 0, st>>>(o, x); }
}  // namespace PROBE_NAMESPACE
