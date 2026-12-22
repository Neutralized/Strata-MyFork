// tests/nano/nano_step3b_probe.hpp - what nano_step3b_probe.cuh launches, in both modes (nano_step3b_kernels.cu calls it).
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
struct Dot2 { uint32_t a, b; float c; };   // two pairs of 16-bit values and the addend
#define NANO_PROBE_DECLARE                                                                                                          \
    void all(int f, unsigned from, unsigned blocks, unsigned long long* n, cudaStream_t st); /* f: 0 clamp, 1 exp, 2 rsq */         \
    void quotient(int H, unsigned long long* n, cudaStream_t st);                                                                   \
    void dot2(bool bf, const Dot2* in, int cnt, float* out, cudaStream_t st);                                                       \
    void few(float* o, const float* x, cudaStream_t st);
namespace nano_probe_flushed { NANO_PROBE_DECLARE }   // as the engine's Nano kernels
namespace nano_probe_kept { NANO_PROBE_DECLARE }      // as the files with the default options
