// nano_rows.cu - see include/strata/nano/place_rows.hpp: the CPU experts' rows of a prompt call, uploaded packed.
#include "strata/nano/place_rows.hpp"

#include <cuda_runtime.h>

namespace strata::nano {
namespace {
constexpr int kLanes = 192;   // a block a row: a routed expert's 768 floats are one float4 a lane
__global__ void k_place_rows(const uint4* __restrict__ packed, const int32_t* __restrict__ dst, uint4* __restrict__ out, int quads) {
    const int64_t from = (int64_t) blockIdx.x * quads, to = (int64_t) dst[blockIdx.x] * quads;
    for (int c = threadIdx.x; c < quads; c += blockDim.x) out[to + c] = packed[from + c];
}
}  // namespace

bool place_rows(const void* packed, const int32_t* dst, void* out, int64_t rows, int row_floats, void* stream) {
    if (rows <= 0) return true;
    if (row_floats <= 0 || row_floats % 4 != 0) return false;
    if (cudaPeekAtLastError() == cudaErrorNotReady) (void) cudaGetLastError();   // a query's answer, not a failure
    k_place_rows<<<(unsigned) rows, kLanes, 0, (cudaStream_t) stream>>>((const uint4*) packed, dst, (uint4*) out, row_floats / 4);
    return cudaPeekAtLastError() == cudaSuccess;   // the caller reads the error
}
}  // namespace strata::nano
