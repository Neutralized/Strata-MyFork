// tests/nano/nano_decsig_before.cu - what nano_bits_parity's part "decsig" checks the engine's kernels against: the wait and copy of a
// window's plan as it was with 4 bytes a read (engine commit 8496ba3e6, verbatim but for the names).  The doorbell that counts and the
// three launches behind the wait for the pool's rows are still the engine's own.
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "../../src/kernels/cuda/lane_ops.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace decsig_before {
namespace {
namespace lanes = strata::kernels::lanes;
__device__ __forceinline__ void bounded_wait(const volatile uint32_t* flag, uint32_t value, uint32_t* err) {
#if defined(__HIPCC__) && defined(_WIN32)
    constexpr unsigned long long kWddmCapNs = 1'200'000'000ull;
    const unsigned long long t0 = wall_clock64() * 10ull;
#endif
    while (*lanes::global_mem(flag) < value) {
        strata_spin_pause();
#if defined(__HIPCC__) && defined(_WIN32)
        if (wall_clock64() * 10ull - t0 > kWddmCapNs) {
            *lanes::global_mem((volatile uint32_t*) err) = 1u;
            break;
        }
#endif
    }
    __threadfence_system();
}
__global__ void wait_handoff_copy_i32_kernel(const volatile uint32_t* flag, uint32_t value, uint32_t* err, int32_t* __restrict__ dst,
                                             const volatile int32_t* src, int n) {
    if (threadIdx.x == 0) bounded_wait(flag, value, err);
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = lanes::global_mem(src)[i];
}
}  // namespace
void wait_handoff_copy_i32(const uint32_t* flag, uint32_t value, uint32_t* err, int32_t* dst, const int32_t* src, int64_t n,
                           void* stream) {
    wait_handoff_copy_i32_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(flag, value, err, dst, src, (int) n);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) { std::fprintf(stderr, "wait_handoff_copy_i32: %s\n", cudaGetErrorString(e)); std::exit(1); }
}
}  // namespace decsig_before
