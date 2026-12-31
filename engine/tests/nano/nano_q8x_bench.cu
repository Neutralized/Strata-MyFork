// tests/nano/nano_q8x_bench.cu - the decode's Q8_0 linears of NemoChonk-Nano, per shape and token count: today's path (activations to
// q8_1, native_mmvq, bf16 conversion) against nano_q8x_linear (bf16 activations, one launch).  Error against a double-precision
// product on the host, and us per linear on a stream of chained calls over `COPIES` different weight matrices (so the weights come
// from VRAM, not the cache).  Arguments: --dev N, --ts 1,2,3
#include "nano_kernels.cuh"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)
using namespace strata::nano::nk;

// nano_kernels.cu's two helpers of today's path, as they are there
struct Q81 { half2 ds; int8_t qs[32]; };
__global__ void b_quant(const uint16_t* __restrict__ x, Q81* __restrict__ y, int n) {
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i >= n) return;
    const float xi = __uint_as_float((uint32_t) x[i] << 16);
    float amax = fabsf(xi), sum = xi;
    for (int off = 16; off > 0; off >>= 1) { amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off)); sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off); }
    const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    y[i >> 5].qs[i & 31] = (int8_t) lroundf(xi * id);
    if ((i & 31) == 0) y[i >> 5].ds = make_half2(__float2half(d), __float2half(sum));
}
__global__ void b_to_bf(const float* __restrict__ in, uint16_t* __restrict__ out, int n) {
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i >= n) return;
    const uint32_t v = __float_as_uint(in[i]);
    out[i] = (uint16_t) ((v + ((v >> 16) & 1u) + 0x7FFFu) >> 16);
}
static float h2f(uint16_t h) {
    const uint32_t s = (h & 0x8000u) << 16; int e = (h >> 10) & 31; uint32_t m = h & 0x3FFu; float f; uint32_t b;
    if (e == 0) { f = std::ldexp((float) m, -24); return s ? -f : f; }
    b = s | ((uint32_t) (e + 112) << 23) | (m << 13); std::memcpy(&f, &b, 4); return f;
}
static uint16_t f2h_normal(float f) { uint32_t b; std::memcpy(&b, &f, 4); return (uint16_t) (((b >> 16) & 0x8000u) | ((((b >> 23) & 255) - 112) << 10) | ((b >> 13) & 0x3FFu)); }
static float bf(uint16_t v) { uint32_t b = (uint32_t) v << 16; float f; std::memcpy(&f, &b, 4); return f; }

int main(int argc, char** argv) {
    int dev = 1; std::vector<int> ts = {1, 2, 3};
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--dev")) dev = std::atoi(argv[i + 1]);
        if (!std::strcmp(argv[i], "--ts")) { ts.clear(); for (const char* p = argv[i + 1]; *p;) { ts.push_back(std::atoi(p)); while (*p >= '0' && *p <= '9') ++p; while (*p && (*p < '0' || *p > '9')) ++p; } }
    }
    CK(cudaSetDevice(dev));
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev));
    std::printf("device %d %s %s\n", dev, pr.name, pr.gcnArchName);
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    strata::kernels::native_mmvq_set_multi_exact(true);
    struct Sh { int K, N; const char* what; };
    const Sh shapes[] = {{3072, 18528, "gdp in"}, {1536, 3072, "gdp out"}, {4096, 3072, "ffn down / attn out"}, {3072, 4096, "ffn up"},
                         {3072, 768, "latent down"}, {768, 3072, "latent up"}, {3072, 131072, "head (half)"}};
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (const Sh& s : shapes) {
        const size_t rb = (size_t) (s.K / 32) * 34, wb = rb * s.N;
        const int copies = (int) std::max<size_t>(1, std::min<size_t>(64, ((size_t) 512 << 20) / wb));
        std::vector<uint8_t> hw(wb);
        for (size_t b = 0; b < wb; b += 34) {
            const uint16_t d = f2h_normal(0.0005f * (1.0f + 0.5f * (float) (rng() % 1000) / 1000.0f));
            std::memcpy(&hw[b], &d, 2);
            for (int j = 0; j < 32; ++j) hw[b + 2 + j] = (uint8_t) (int8_t) std::max(-127.0f, std::min(127.0f, std::round(nd(rng) * 40.0f)));
        }
        uint8_t* dw; CK(cudaMalloc(&dw, wb * copies));
        for (int c = 0; c < copies; ++c) CK(cudaMemcpy(dw + wb * c, hw.data(), wb, cudaMemcpyHostToDevice));
        std::vector<uint16_t> hx((size_t) 8 * s.K);
        for (size_t i = 0; i < hx.size(); ++i) {   // like a residual stream: a few large values a row
            float f = nd(rng) * (rng() % 97 == 0 ? 12.0f : 1.0f); uint32_t b; std::memcpy(&b, &f, 4); hx[i] = (uint16_t) (b >> 16);
        }
        uint16_t *dx, *dy; float* df; Q81* dq;
        CK(cudaMalloc(&dx, hx.size() * 2)); CK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dy, (size_t) 8 * s.N * 2)); CK(cudaMalloc(&df, (size_t) 8 * s.N * 4)); CK(cudaMalloc(&dq, (size_t) 8 * (s.K / 32) * sizeof(Q81)));
        for (int T : ts) {
            auto old_path = [&](int c) {
                b_quant<<<(unsigned) ((T * s.K + 255) / 256), 256, 0, st>>>(dx, dq, T * s.K);
                strata::kernels::native_mmvq(8, dw + wb * c, dq, df, s.K, s.N, T, st);
                b_to_bf<<<(unsigned) ((T * s.N + 255) / 256), 256, 0, st>>>(df, dy, T * s.N);
            };
            auto new_path = [&](int c) {
                if (!nano_q8x_linear(reinterpret_cast<const __nv_bfloat16*>(dx), dw + wb * c, s.K, s.N, T, reinterpret_cast<__nv_bfloat16*>(dy), nullptr, nullptr, st)) std::exit(3);
            };
            std::vector<double> ref; std::vector<int> rr;
            double scale = 0;
            for (int i = 0; i < 64; ++i) rr.push_back((int) (rng() % s.N));
            for (int t = 0; t < T; ++t) for (int r : rr) {
                double a = 0;
                for (int b = 0; b < s.K / 32; ++b) {
                    const uint8_t* p = &hw[(size_t) r * rb + (size_t) b * 34]; uint16_t d; std::memcpy(&d, p, 2);
                    double z = 0; for (int j = 0; j < 32; ++j) z += (double) (int8_t) p[2 + j] * bf(hx[(size_t) t * s.K + b * 32 + j]);
                    a += z * h2f(d);
                }
                ref.push_back(a); scale += a * a;
            }
            scale = std::sqrt(scale / ref.size());
            auto err = [&]() {
                std::vector<uint16_t> hy((size_t) T * s.N); CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(hy.data(), dy, hy.size() * 2, cudaMemcpyDeviceToHost));
                double e = 0; size_t k = 0;
                for (int t = 0; t < T; ++t) for (int r : rr) { const double v = bf(hy[(size_t) t * s.N + r]) - ref[k++]; e += v * v; }
                return std::sqrt(e / ref.size()) / scale;
            };
            auto time = [&](auto&& f) {
                const int n = std::max(copies, 48);
                double best = 1e9;
                for (int rep = 0; rep < 4; ++rep) {
                    CK(cudaStreamSynchronize(st));
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < n; ++i) f(i % copies);
                    CK(cudaStreamSynchronize(st));
                    best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n);
                }
                return best;
            };
            old_path(0); const double e0 = err(), t0 = time(old_path);
            nano_q8x_force_layout(-1); new_path(0); const double e1 = err();
            std::printf("%-20s %5d->%-6d T%d  today %7.1f us err %.1e | bf16 err %.1e  us by layout:", s.what, s.K, s.N, T, t0, e0, e1);
            for (int l = 0; l < 6; ++l) { nano_q8x_force_layout(l); new_path(0); const double el = err(); std::printf(" %7.1f%s", time(new_path), el > 2 * e1 + 1e-6 ? "!" : ""); }
            std::printf("  (%.1f GB/s today)\n", (double) wb / t0 / 1e3);
            std::fflush(stdout);
        }
        CK(cudaFree(dw)); CK(cudaFree(dx)); CK(cudaFree(dy)); CK(cudaFree(df)); CK(cudaFree(dq));
    }
    return 0;
}
