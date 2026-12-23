// tests/nano/nano_pass2.hpp - what the files of nano_bits_parity's part "pass2" share: buffers, inputs, a comparison of two launches byte
// for byte (a NaN equals a NaN) and their times.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)
namespace nano_pass2 {
struct Rig {
    cudaStream_t st;
    std::mt19937 rng{91};
    std::vector<void*> held;
    int bad = 0;
    Rig() { CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking)); }
    ~Rig() { release(); (void) cudaStreamDestroy(st); }
    void* alloc(size_t n) { void* d; CK(cudaMalloc(&d, n)); CK(cudaMemsetAsync(d, 0, n, st)); held.push_back(d); return d; }
    template <class T> T* up(const std::vector<T>& v) {
        void* d; CK(cudaMalloc(&d, v.size() * sizeof(T))); held.push_back(d);
        CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return static_cast<T*>(d);
    }
    void release() { CK(cudaStreamSynchronize(st)); for (void* p : held) CK(cudaFree(p)); held.clear(); }

    /// kind 0: normal; 1: 13 distinct values, zeros of both signs among them; 2: also denormals (of F32 and fp16), huge and tiny values; 3: also
    /// infinities and NaN
    std::vector<float> gen(size_t n, float s, int kind = 0) {
        static const std::vector<float> pool = [] { std::mt19937 r(5); std::normal_distribution<float> nd; std::vector<float> p((1u << 20) + 7); for (auto& x : p) x = nd(r); return p; }();
        const float inf = std::numeric_limits<float>::infinity(), odd[10] = {1e-40f, -3e-42f, 60000.0f * s, -60000.0f * s, 1e-30f, 3e-6f, -4e-7f, inf, -inf, std::nanf("")};
        size_t at = rng() % pool.size();
        std::vector<float> v(n);
        for (auto& x : v) {
            if (++at >= pool.size()) at = rng() % 1000;
            x = pool[at] * s;
            if (kind == 1) { const int k = (int) (rng() % 13); x = k == 0 ? -0.0f : k == 1 ? 0.0f : (float) (k - 7) * 0.25f * s; }
            else if (kind >= 2 && rng() % 97 == 0) x = odd[rng() % (kind == 3 ? 10 : 7)];
        }
        return v;
    }
    static std::vector<uint16_t> to16(const std::vector<float>& f, bool half) {
        std::vector<uint16_t> r(f.size());
        for (size_t i = 0; i < f.size(); ++i) {
            if (half) { const _Float16 h = (_Float16) f[i]; std::memcpy(&r[i], &h, 2); }
            else { uint32_t b; std::memcpy(&b, &f[i], 4); r[i] = (b & 0x7fffffffu) > 0x7f800000u ? 0x7fc0 : (uint16_t) ((b + ((b >> 16) & 1u) + 0x7FFFu) >> 16); }
        }
        return r;
    }

    enum Kind { RAW, F32, HALF, BF16 };
    struct Out { void* p; size_t bytes; Kind kind; const void* start; };   // start: device bytes to begin from; null: 0xAB
    void begin(const std::vector<Out>& o) {
        for (const Out& x : o) CK(x.start ? cudaMemcpyAsync(x.p, x.start, x.bytes, cudaMemcpyDeviceToDevice, st) : cudaMemsetAsync(x.p, 0xAB, x.bytes, st));
    }
    std::vector<uint8_t> result(const std::vector<Out>& o) {
        std::vector<uint8_t> all;
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess && e != cudaErrorNotReady) { std::fprintf(stderr, "pass2: a launch failed: %s\n", cudaGetErrorString(e)); std::exit(2); }
        CK(cudaStreamSynchronize(st));
        for (const Out& x : o) {
            std::vector<uint8_t> h(x.bytes);
            CK(cudaMemcpy(h.data(), x.p, x.bytes, cudaMemcpyDeviceToHost));
            if (x.kind == F32) for (size_t i = 0; i + 4 <= h.size(); i += 4) { uint32_t u; std::memcpy(&u, &h[i], 4); if ((u & 0x7fffffffu) > 0x7f800000u) { u = 0x7fc00000u; std::memcpy(&h[i], &u, 4); } }
            if (x.kind == HALF || x.kind == BF16) for (size_t i = 0; i + 2 <= h.size(); i += 2) { uint16_t u; std::memcpy(&u, &h[i], 2); if ((u & 0x7fffu) > (x.kind == HALF ? 0x7c00u : 0x7f80u)) { u = 0x7fff; std::memcpy(&h[i], &u, 2); } }
            all.insert(all.end(), h.begin(), h.end());
        }
        return all;
    }
    using Go = std::function<void()>;
    size_t diff = 0, bytes = 0;
    int cases = 0;
    /// a, then b `times` times, each from the same start
    void same(const char* what, const std::vector<Out>& o, const Go& a, const Go& b, int times = 1) {
        begin(o); a(); const auto ra = result(o);
        size_t n = 0, live = 0;
        for (uint8_t x : ra) live += x != 0xAB;
        for (int k = 0; k < times; ++k) {
            begin(o); b(); const auto rb = result(o);
            if (std::memcmp(ra.data(), rb.data(), ra.size()) != 0) for (size_t i = 0; i < ra.size(); ++i) n += ra[i] != rb[i];
        }
        ++cases; diff += n; bytes += ra.size();
        if (n != 0 || live == 0) { ++bad; std::printf("pass2 %s, case %d: %s, %zu bytes differ\n", what, cases, live ? "DIFFERENT" : "nothing was written", n); }
    }
    void report(const char* what) {
        std::printf("pass2 %-34s %4d cases, %zu differing bytes of %zu\n", what, cases, diff, bytes); std::fflush(stdout);
        cases = 0; diff = bytes = 0;
    }
    /// us a launch: the best of 5 runs of `n` in a row
    double us(const std::function<void(int)>& f, int n = 16) {
        double best = 1e12;
        for (int r = 0; r < 5; ++r) {
            CK(cudaStreamSynchronize(st));
            const auto t = std::chrono::steady_clock::now();
            for (int i = 0; i < n; ++i) f(i);
            CK(cudaStreamSynchronize(st));
            best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / n);
        }
        return best;
    }
};
}  // namespace nano_pass2
