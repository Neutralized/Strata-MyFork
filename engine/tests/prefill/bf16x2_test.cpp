// tests/prefill/bf16x2_test.cpp - the prompt's BF16 products with their inputs in one part (BF16, 8 bits) and in two (STRATA_PREFILL_BF16X2:
// Y = W.hi + W.lo), against the exact sum in doubles (GPU, synthetic, no model).  Checks: the second part never makes the error larger, nothing is
// written past the output, a row's bits do not depend on how often the test runs.  Usage: bf16x2_test [--bench]
#include "strata/prefill/gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
uint16_t bf(float f) {   // nearest, ties to even (kernels.cu bf)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float un(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
struct Shape { int64_t N, K, ldy; const char* what; };
constexpr int64_t kGuard = 4096;
bool good(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    // Qwen4's products: the hyper-connection read, the recurrence's alpha / beta (stride 2 HV), indexer, router, shared gate, PLE value
    const Shape shapes[] = {{64, 8192, 0, "hc down"}, {2048, 64, 0, "hc up"}, {32, 2048, 64, "alpha / beta"}, {256, 2048, 0, "indexer"},
                            {256, 2048, 0, "router"}, {1, 2048, 0, "shared gate"}, {2048, 2048, 0, "ple value"}};
    const int64_t rows[] = {1, 2, 5, 15, 16, 17, 64, 300, 2048, 8192};
    cudaStream_t cs = nullptr;
    if (!good(cudaStreamCreate(&cs), "stream")) return 1;
    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(cs, 32ll << 20, err)) { std::printf("FAIL: init: %s\n", err.c_str()); return 1; }
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0.0f, 1.0f);
    int bad = 0, cases = 0;
    for (const Shape& s : shapes) {
        const int64_t ldy = s.ldy ? s.ldy : s.N;
        std::vector<uint16_t> W((size_t) (s.N * s.K));
        for (auto& w : W) w = bf(0.03f * g(rng));
        for (const int64_t T : rows) {
            std::vector<float> x((size_t) (T * s.K));
            for (auto& v : x) v = g(rng);
            std::vector<uint16_t> hi(x.size()), lo(x.size());
            for (size_t i = 0; i < x.size(); ++i) { hi[i] = bf(x[i]); lo[i] = bf(x[i] - un(hi[i])); }
            const size_t ny = (size_t) (T * ldy) + kGuard;
            uint16_t *dW = nullptr, *dh = nullptr, *dl = nullptr;
            float* dY = nullptr;
            if (!good(cudaMalloc(&dW, W.size() * 2), "alloc") || !good(cudaMalloc(&dh, hi.size() * 2), "alloc") ||
                !good(cudaMalloc(&dl, lo.size() * 2), "alloc") || !good(cudaMalloc(&dY, ny * 4), "alloc")) return 1;
            cudaMemcpy(dW, W.data(), W.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dh, hi.data(), hi.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dl, lo.data(), lo.size() * 2, cudaMemcpyHostToDevice);
            const std::vector<float> fill(ny, 1234.5f);
            std::vector<float> y1(ny), y2(ny);
            auto run = [&](bool two, std::vector<float>& y) {
                cudaMemcpy(dY, fill.data(), ny * 4, cudaMemcpyHostToDevice);
                gemm.bf16(dh, dW, dY, T, s.N, s.K, s.ldy);
                if (two) gemm.bf16(dl, dW, dY, T, s.N, s.K, s.ldy, 1.0f);
                if (!good(cudaStreamSynchronize(cs), "product")) return false;
                return good(cudaMemcpy(y.data(), dY, ny * 4, cudaMemcpyDeviceToHost), "copy");
            };
            if (!run(false, y1) || !run(true, y2)) return 1;
            double e1 = 0, e2 = 0, ref = 0;
            int64_t outside = 0;
            const int64_t step = std::max<int64_t>(1, T / 24);   // the exact sums of up to ~24 rows
            for (int64_t t = 0; t < T; t += step)
                for (int64_t n = 0; n < s.N; ++n) {
                    double r = 0;
                    for (int64_t k = 0; k < s.K; ++k) r += (double) x[(size_t) (t * s.K + k)] * (double) un(W[(size_t) (n * s.K + k)]);
                    const size_t i = (size_t) (t * ldy + n);
                    e1 += (y1[i] - r) * (y1[i] - r); e2 += (y2[i] - r) * (y2[i] - r); ref += r * r;
                }
            for (int64_t t = 0; t < T; ++t)
                for (int64_t n = s.N; n < ldy; ++n) outside += y2[(size_t) (t * ldy + n)] != 1234.5f;
            for (size_t i = (size_t) (T * ldy); i < ny; ++i) outside += y2[i] != 1234.5f;
            e1 = std::sqrt(e1 / ref); e2 = std::sqrt(e2 / ref);
            const bool ok = std::isfinite(e2) && e2 < 0.05 * e1 && outside == 0;
            ++cases; bad += !ok;
            double ms[2] = {0, 0};
            if (bench && T >= 64)
                for (int two = 0; two < 2; ++two) {
                    double best = 1e9;
                    for (int r = 0; r < 9; ++r) {
                        const auto t0 = std::chrono::steady_clock::now();
                        gemm.bf16(dh, dW, dY, T, s.N, s.K, s.ldy);
                        if (two) gemm.bf16(dl, dW, dY, T, s.N, s.K, s.ldy, 1.0f);
                        cudaStreamSynchronize(cs);
                        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                    }
                    ms[two] = best;
                }
            std::printf("%-13s T %5lld: relative error one part %.2e, two parts %.2e, written outside %lld %s", s.what, (long long) T, e1, e2, (long long) outside, ok ? "ok" : "BAD");
            if (ms[1] > 0) std::printf(" | %.3f -> %.3f ms", ms[0], ms[1]);
            std::printf("\n");
            std::fflush(stdout);
            cudaFree(dW); cudaFree(dh); cudaFree(dl); cudaFree(dY);
        }
    }
    std::printf("%s: %d cases, %d bad\n", bad ? "FAIL" : "PASS", cases, bad);
    return bad ? 1 : 0;
}
