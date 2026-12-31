// tests/hip/doorbell_parity.cpp - the hand-over of a window's token rows to the host's experts: what the host finds at every ring
// (the ring's number, the rows, the expert ids), for the ring counted on the card and the ring stored as the step's own number, with and
// without the residency table, in a captured graph as the engine runs it.  Prints the time of a ring and its answer, old against new.
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <random>
#include <vector>

namespace sk = strata::kernels;
namespace {
std::mt19937_64 rng(31);
int bad = 0;
cudaStream_t st;
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\nFAILED\n", what, cudaGetErrorString(e));
    std::exit(1);   // the first error of the card ends the program
}
template <class T> T* up(const std::vector<T>& v) {
    void* p = nullptr;
    ck(cudaMalloc(&p, v.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return (T*) p;
}
template <class T> struct Mapped { T *h = nullptr, *d = nullptr; };
template <class T> Mapped<T> mapped(size_t n) {
    void *h = nullptr, *d = nullptr;
    ck(cudaHostAlloc(&h, n * sizeof(T), cudaHostAllocMapped), "mapped memory");
    ck(cudaHostGetDevicePointer(&d, h, 0), "mapped memory's address");
    std::memset(h, 0, n * sizeof(T));
    return {(T*) h, (T*) d};
}
void fence() { std::atomic_thread_fence(std::memory_order_seq_cst); _mm_sfence(); }

enum Form { COUNTED, STORED, COUNTED_TABLE, STORED_TABLE };
const char* const kName[] = {"counted, with weights", "stored, no weights", "table, counted", "table, stored"};

// n_embd, experts a token, experts a layer, rings a window; residency: 0 every expert in VRAM, 1 none, 2 mixed
void windows(int N, int K, int NE, int rings, int T, int residency, bool spoil) {
    const size_t nx = (size_t) T * N, ni = (size_t) T * K;
    constexpr int kWindows = 400;
    std::vector<std::vector<uint32_t>> x((size_t) rings);   // every bit pattern: the rows must not pass through arithmetic
    std::vector<std::vector<int32_t>> ids((size_t) rings), res((size_t) rings);
    std::vector<uint8_t> missing((size_t) rings, 0);
    std::vector<uint32_t*> dx; std::vector<int32_t*> di, dr;
    for (int r = 0; r < rings; ++r) {
        x[r].resize(nx); ids[r].resize(ni); res[r].resize((size_t) NE);
        for (auto& v : x[r]) v = (uint32_t) rng();
        for (auto& v : ids[r]) v = (int32_t) (rng() % (unsigned) NE);
        for (auto& v : res[r]) v = residency == 0 || (residency == 2 && rng() % 100 < 97) ? (int32_t) (rng() % 4000) : -1;
        for (int32_t id : ids[r]) missing[r] |= res[r][(size_t) id] < 0;
        dx.push_back(up(x[r])); di.push_back(up(ids[r])); dr.push_back(up(res[r]));
    }
    float* dw = up(std::vector<float>(ni, 0.25f));
    auto mx = mapped<uint32_t>(nx); auto mi = mapped<int32_t>(ni); auto mw = mapped<float>(ni);
    auto seq = mapped<uint32_t>(16), flag = mapped<uint32_t>(16), err = mapped<uint32_t>(16);
    double us[4] = {};
    for (int form = residency == 0 && !spoil ? COUNTED : COUNTED_TABLE; form <= STORED_TABLE; ++form) {
        cudaGraph_t g; cudaGraphExec_t ex;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
        for (int r = 0; r < rings; ++r) {
            const uint32_t ring = (uint32_t) r + 1 + (spoil && r == rings - 1 ? 1 : 0);   // (the control: a last ring with a wrong number)
            const float* rx = (const float*) dx[r];
            if (form == COUNTED) sk::doorbell_publish(rx, di[r], dw, (int64_t) nx, (int64_t) ni, (float*) mx.d, mi.d, mw.d, seq.d, st);
            if (form == STORED) sk::doorbell_publish_value(rx, di[r], dw, (int64_t) nx, (int64_t) ni, (float*) mx.d, mi.d, nullptr, seq.d, ring, st);
            if (form == COUNTED_TABLE) sk::doorbell_publish_res(rx, di[r], dr[r], NE, (int64_t) nx, (int64_t) ni, (float*) mx.d, mi.d, seq.d, st);
            if (form == STORED_TABLE) sk::doorbell_publish_res_value(rx, di[r], dr[r], NE, (int64_t) nx, (int64_t) ni, (float*) mx.d, mi.d, seq.d, ring, st);
            sk::wait_handoff(flag.d, (uint32_t) r + 1, err.d, 0ull, st);
        }
        ck(cudaStreamEndCapture(st, &g), "end capture");
        ck(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0), "graph");
        ck(cudaGraphDestroy(g), "graph destroy");
        int never = 0, number = 0, rows = 0, idx = 0, last = 0, touched = 0;
        std::memset(mw.h, 0, ni * 4);
        double t = 0;
        for (int w = 0; w < kWindows && never == 0; ++w) {
            seq.h[0] = 0; flag.h[0] = 0;
            fence();
            const double t0 = now_s();
            ck(cudaGraphLaunch(ex, st), "launch"); (void) cudaStreamQuery(st);
            for (int r = 0; r < rings; ++r) {
                const double s = now_s();
                while (*(volatile uint32_t*) seq.h < (uint32_t) r + 1) { _mm_pause(); if (now_s() - s > 1.0) { ++never; break; } }
                if (never) { *(volatile uint32_t*) flag.h = UINT32_MAX; break; }
                _mm_lfence();
                number += *(volatile uint32_t*) seq.h != (uint32_t) r + 1;
                if (form < COUNTED_TABLE || missing[r]) rows += std::memcmp(mx.h, x[r].data(), nx * 4) != 0;
                idx += std::memcmp(mi.h, ids[r].data(), ni * 4) != 0;
                fence();
                *(volatile uint32_t*) flag.h = (uint32_t) r + 1;
            }
            ck(cudaStreamSynchronize(st), "the window");
            last += never == 0 && *(volatile uint32_t*) seq.h != (uint32_t) rings;
            t += now_s() - t0;
        }
        for (size_t i = 0; i < ni; ++i) touched += mw.h[i] != 0.0f;
        ck(cudaGraphExecDestroy(ex), "graph free");
        us[form] = t / kWindows / rings * 1e6;
        const bool wrong = never || number || rows || idx || last || err.h[0] != 0 || (touched != 0) != (form == COUNTED);
        const bool as_wanted = spoil && form == STORED_TABLE ? wrong : !wrong;
        if (!as_wanted) ++bad;
        if (!as_wanted || spoil)
            std::printf("  N %d K %d T %d residency %d%s, %s: %d never came, %d with another number, %d other rows, %d other ids, %d windows ended on another number, %d weights\n",
                        N, K, T, residency, spoil ? " (control)" : "", kName[form], never, number, rows, idx, last, touched);
    }
    if (!spoil && residency == 0) std::printf("N %d K %d T %d, a ring and its answer: %.2f -> %.2f us", N, K, T, us[COUNTED], us[STORED]);
    if (!spoil) std::printf("%s table, residency %d: %.2f -> %.2f us%s", residency == 0 ? ";" : "", residency, us[COUNTED_TABLE], us[STORED_TABLE], residency == 2 ? "\n" : "");
    std::fflush(stdout);
    for (auto* p : dx) cudaFree(p);
    for (auto* p : di) cudaFree(p);
    for (auto* p : dr) cudaFree(p);
    cudaFree(dw);
    for (void* p : {(void*) mx.h, (void*) mi.h, (void*) mw.h, (void*) seq.h, (void*) flag.h, (void*) err.h}) cudaFreeHost(p);
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) { std::printf("no device\n"); return 77; }
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    windows(2048, 8, 256, 2, 1, 0, false);   // the smallest case first
    std::printf("\n");
    windows(2048, 8, 256, 26, 1, 2, true);   // the control must be seen
    for (int T = 1; T <= 8; ++T) for (int r = 0; r < 3; ++r) windows(2048, 8, 256, 26, T, r, false);     // Qwen4-35B, the second card's layers
    for (int T : {1, 2, 3, 4, 5, 7, 8}) for (int r = 0; r < 3; ++r) windows(2560, 10, 512, 36, T, r, false);   // Flash-Next's
    std::printf("doorbell_parity: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad != 0;
}
