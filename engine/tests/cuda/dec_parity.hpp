// dec_parity.hpp - the harness of tests/cuda/dec_*.cu: guarded buffers, errors against a double reference, microseconds a launch.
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
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace dt {
inline int g_fail = 0;
inline cudaStream_t g_st = nullptr;
inline std::mt19937 g_rng(20261231u);

// the first error of the card ends the program: nothing else may be launched after it
inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::printf("STOP: %s: %s\n", what, cudaGetErrorString(e)); std::fflush(stdout); std::_Exit(2); }
}
inline void sync() { ck(cudaStreamSynchronize(g_st), "synchronize"); ck(cudaGetLastError(), "a launch"); }
inline void fail(const std::string& s) { ++g_fail; std::printf("FAIL %s\n", s.c_str()); }

// n values between two guards of 4 KiB; the guards are compared after each use, so a write next to a buffer is seen
template <typename T>
struct Buf {
    static constexpr size_t G = 4096;
    uint8_t* base = nullptr;
    size_t n = 0;
    explicit Buf(size_t count) : n(count) {
        ck(cudaMalloc((void**) &base, bytes() + 2 * G), "malloc");
        clear(base, 0xA5, bytes() + 2 * G);
    }
    explicit Buf(const std::vector<T>& v) : Buf(v.size()) { put(v); }
    Buf(const Buf&) = delete;
    ~Buf() { cudaFree(base); }
    size_t bytes() const { return (n * sizeof(T) + 255) / 256 * 256; }
    T* p() const { return reinterpret_cast<T*>(base + G); }
    /// [first, first + count) must lie in the buffer: called for what a launch will touch, before it
    T* at(size_t first, size_t count) const {
        if (first + count > n) { std::printf("STOP: a launch would use %zu + %zu of %zu\n", first, count, n); std::_Exit(3); }
        return p() + first;
    }
    void put(const std::vector<T>& v) { if (v.size() > n) std::_Exit(3); ck(cudaMemcpy(p(), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload"); }
    void fill(int byte = 0xA5) { clear(p(), byte, n * sizeof(T)); }
    // on the stream of the launches, and waited for: HIP runs a memset of the default stream later than kernels queued behind it
    static void clear(void* at, int byte, size_t size) { ck(cudaMemsetAsync(at, byte, size, g_st), "memset"); sync(); }
    std::vector<T> get() const {
        std::vector<T> v(n);
        ck(cudaMemcpy(v.data(), p(), n * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return v;
    }
    void guards(const char* what) const {
        uint8_t h[2 * G];
        ck(cudaMemcpy(h, base, G, cudaMemcpyDeviceToHost), "download");
        ck(cudaMemcpy(h + G, base + G + bytes(), G, cudaMemcpyDeviceToHost), "download");
        for (uint8_t b : h) if (b != 0xA5) { fail(std::string(what) + ": a guard was written"); return; }
    }
};

inline uint16_t bf16(float f) { uint32_t b; std::memcpy(&b, &f, 4); return (uint16_t) ((b + 0x7FFF + ((b >> 16) & 1)) >> 16); }
inline float f32(uint16_t h) { uint32_t b = (uint32_t) h << 16; float f; std::memcpy(&f, &b, 4); return f; }
inline std::vector<uint16_t> weights(size_t n, float s) {
    std::normal_distribution<float> d(0.0f, s);
    std::vector<uint16_t> w(n);
    for (auto& v : w) v = bf16(d(g_rng));
    return w;
}
inline double half(uint16_t h) {   // finite values only
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e ? std::ldexp((double) (m | 1024), e - 25) : std::ldexp((double) m, -24);
    return h & 0x8000 ? -v : v;
}
/// rows of n_in Q8_0 weights: codes of a normal distribution, a block's largest near 127, scales of 0.0002 .. 0.0005
inline std::vector<uint8_t> q8_weights(size_t rows, int n_in) {
    static const std::vector<int8_t> codes = [] {
        std::normal_distribution<float> d(0.0f, 45.0f);
        std::vector<int8_t> c(1 << 20);
        for (auto& v : c) v = (int8_t) std::lround(std::max(-127.0f, std::min(127.0f, d(g_rng))));
        return c;
    }();
    std::vector<uint8_t> w(rows * n_in / 32 * 34);
    for (size_t b = 0; b < w.size() / 34; ++b) {
        const uint32_t r = g_rng();
        const uint16_t d = (uint16_t) (0x0A80 + (r & 0x3FF));
        std::memcpy(&w[b * 34], &d, 2);
        std::memcpy(&w[b * 34 + 2], &codes[(r >> 10) % (codes.size() - 32)], 32);
    }
    return w;
}
/// hidden rows: most values small, some channels large (as the model's are)
inline std::vector<float> rows(size_t n, float s) {
    std::normal_distribution<float> d(0.0f, s);
    std::vector<float> x(n);
    for (size_t i = 0; i < n; ++i) x[i] = d(g_rng) * (g_rng() % 97 == 0 ? 12.0f : 1.0f);
    return x;
}

/// b filled with v again and again
template <typename T>
inline void repeat(const Buf<T>& b, const std::vector<T>& v) {
    for (size_t at = 0; at < b.n; at += v.size()) ck(cudaMemcpy(b.at(at, v.size()), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}

/// rms and largest error of `got` against `ref`, both relative to the rms of ref
struct Err { double rms = 0, max = 0; };
inline Err err(const std::vector<float>& got, const std::vector<double>& ref, size_t n) {
    double s = 0, e = 0, m = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) got[i] - ref[i];
        if (!std::isfinite(got[i])) return {1e30, 1e30};
        s += ref[i] * ref[i]; e += d * d; m = std::max(m, std::fabs(d));
    }
    s = std::sqrt(s / n);
    return {std::sqrt(e / n) / s, m / s};
}
template <typename T>
inline size_t differ(const std::vector<T>& a, const std::vector<T>& b, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) c += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return c;
}

// The error's largest values are 10 to 40 times its rms, so one set of data is decided by a few of them (the shared expert: -3 %, 0 % and +12 % on
// three sets).  The checks run over many sets and the errors are compared over all of them.
struct Lines { double a = 0, b = 0, ma = 0, mb = 0, slack = 1, r = 0, r2 = 0; int n = 0, closer = 0; };
inline std::vector<std::pair<std::string, Lines>> g_lines;
inline void line(const char* what, const Err& a, const Err& b, double slack = 1.01) {
    auto it = std::find_if(g_lines.begin(), g_lines.end(), [&](const auto& l) { return l.first == what; });
    if (it == g_lines.end()) { g_lines.push_back({what, {}}); it = g_lines.end() - 1; }
    Lines& l = it->second;
    const double r = b.rms / a.rms - 1;
    l.a += a.rms * a.rms; l.b += b.rms * b.rms; l.ma = std::max(l.ma, a.max); l.mb = std::max(l.mb, b.max); l.slack = slack;
    l.r += r; l.r2 += r * r; ++l.n; l.closer += b.rms < a.rms;
}
/// what the errors of all sets so far say
inline void line_verdicts() {
    for (const auto& [what, l] : g_lines) {
        const double a = std::sqrt(l.a / l.n), b = std::sqrt(l.b / l.n), m = l.r / l.n, se = l.n > 1 ? std::sqrt(std::max(0.0, l.r2 / l.n - m * m) / (l.n - 1)) : 0;
        std::printf("%-22s error against doubles, %d sets: old rms %.3e max %.2e | new rms %.3e max %.2e | %+.1f %%, a set %+.1f +- %.1f %%, closer in %d\n", what.c_str(), l.n, a, l.ma, b, l.mb,
                    100 * (b / a - 1), 100 * m, 100 * se, l.closer);
        if (b > a * l.slack) fail(what + ": the error grew");
    }
    g_lines.clear();
}

/// f recorded once and replayed, as a decode window is
inline void replay(const std::function<void()>& f) {
    cudaGraph_t g; cudaGraphExec_t x;
    ck(cudaStreamBeginCapture(g_st, cudaStreamCaptureModeThreadLocal), "begin capture");
    f();
    ck(cudaStreamEndCapture(g_st, &g), "end capture");
    ck(cudaGraphInstantiate(&x, g, 0), "instantiate");
    ck(cudaGraphLaunch(x, g_st), "graph launch");
    sync();
    ck(cudaGraphExecDestroy(x), "destroy"); ck(cudaGraphDestroy(g), "destroy");
}

/// microseconds of f(i), n of them in one recorded graph; the smallest of 5 replays (the first one warms up)
inline bool g_times = true;   // off in the further data sets
inline double micros(int n, const std::function<void(int)>& f) {
    if (!g_times) return 0;
    cudaGraph_t g; cudaGraphExec_t x;
    ck(cudaStreamBeginCapture(g_st, cudaStreamCaptureModeThreadLocal), "begin capture");
    for (int i = 0; i < n; ++i) f(i);
    ck(cudaStreamEndCapture(g_st, &g), "end capture");
    ck(cudaGraphInstantiate(&x, g, 0), "instantiate");
    double best = 1e30;
    for (int r = 0; r < 6; ++r) {
        const auto a = std::chrono::steady_clock::now();
        ck(cudaGraphLaunch(x, g_st), "graph launch");
        sync();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count();
        if (r > 0) best = std::min(best, us / n);
    }
    ck(cudaGraphExecDestroy(x), "destroy"); ck(cudaGraphDestroy(g), "destroy");
    return best;
}
/// old and new in turn, the best of each: one pass differs from the next by up to 8 us
inline std::pair<double, double> turns(int n, const std::function<void(int)>& before, const std::function<void(int)>& now) {
    double a = 1e30, b = 1e30;
    for (int r = 0; r < 4; ++r) { a = std::min(a, micros(n, before)); b = std::min(b, micros(n, now)); }
    return {a, b};
}
}  // namespace dt
