// host_wait_test - the kernels that wait for the host (host_wait.cuh): a word raised before, during and never; the error word, the empty plan, the time.
// Never raised: 1.2 s a wait, below Windows' 2 s limit.  Also the scratch reserves of a window's stream.
#include "strata/kernels/dec_select.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace k = strata::kernels;
namespace {
int bad = 0;
void must(cudaError_t e, const char* what) { if (e != cudaSuccess) { std::printf("HIP error at %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); } }
void say(bool ok, const char* what, double ms) { bad += !ok; std::printf("%s %-62s %8.1f ms\n", ok ? "PASS" : "FAIL", what, ms); std::fflush(stdout); }
}

int main() {
    constexpr int E = strata::core::kCompiledGeometry.n_embd, K = strata::core::kCompiledGeometry.n_expert_used, T = 2, P = 256;
    cudaStream_t s; must(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    must(k::dec_select_reserve(s) ? cudaSuccess : cudaErrorInvalidValue, "dec_select_reserve");
    must(k::qsa_decode_attn_reserve(false, s) && k::qsa_decode_attn_reserve(true, s) ? cudaSuccess : cudaErrorInvalidValue, "qsa_decode_attn_reserve");
    say(true, "scratch reserves", 0);
    uint32_t *hf, *df; must(cudaHostAlloc((void**) &hf, 64, cudaHostAllocMapped), "flag"); must(cudaHostGetDevicePointer((void**) &df, hf, 0), "flag");
    int32_t *hp, *mp, *dp; must(cudaHostAlloc((void**) &hp, P * 4, cudaHostAllocMapped), "plan"); must(cudaHostGetDevicePointer((void**) &mp, hp, 0), "plan");
    must(cudaMalloc(&dp, P * 4), "plan"); for (int i = 0; i < P; ++i) hp[i] = 1000 + i;
    const size_t R = (size_t) T * K * E;
    float *hr, *mr; must(cudaHostAlloc((void**) &hr, R * 4, cudaHostAllocMapped), "rows"); must(cudaHostGetDevicePointer((void**) &mr, hr, 0), "rows");
    for (size_t i = 0; i < R; ++i) hr[i] = (float) (i % 977) * 0.25f + 1.0f;
    float *hits, *w, *sh, *out; int32_t *dst, *cnt;
    must(cudaMalloc(&hits, R * 4), "hits"); must(cudaMalloc(&w, T * K * 4), "w"); must(cudaMalloc(&sh, T * E * 4), "sh"); must(cudaMalloc(&out, R * 4), "out");
    must(cudaMalloc(&dst, T * K * 4), "dst"); must(cudaMalloc(&cnt, 16), "cnt");
    must(cudaMemset(hits, 0, R * 4), "set"); must(cudaMemset(sh, 0, T * E * 4), "set"); must(cudaMemset(dst, 0, T * K * 4), "set"); must(cudaMemset(cnt, 0, 16), "set"); must(cudaDeviceSynchronize(), "set");   // (HIP on Windows runs a memset of the default stream late)
    std::vector<float> one(T * K, 1.0f), got(R); must(cudaMemcpy(w, one.data(), T * K * 4, cudaMemcpyHostToDevice), "w");
    std::vector<int32_t> plan(P);
    volatile uint32_t* const f = hf;
    // raise: 0 before the launch, > 0 that many ms after it, < 0 never.  Returns the ms until the stream is empty
    auto run = [&](auto&& launch, int raise_ms, uint32_t err0) {
        f[0] = raise_ms == 0 ? 7u : 6u; f[1] = err0; std::atomic_thread_fence(std::memory_order_seq_cst);
        const auto t0 = std::chrono::steady_clock::now();
        launch(); must(cudaGetLastError(), "launch"); (void) cudaStreamQuery(s);
        if (raise_ms > 0) { std::this_thread::sleep_for(std::chrono::milliseconds(raise_ms)); f[0] = 7u; std::atomic_thread_fence(std::memory_order_seq_cst); }
        must(cudaStreamSynchronize(s), "sync");
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    auto plan_is = [&](bool full) { must(cudaMemcpy(plan.data(), dp, P * 4, cudaMemcpyDeviceToHost), "read"); for (int i = 0; i < P; ++i) if (plan[i] != (full ? 1000 + i : 0)) return false; return true; };
    auto wplan = [&] { k::wait_copy_i32_from_mapped(df, 7, dp, mp, P, s, df + 1); };
    auto wflag = [&] { k::wait_flag_ge(df, 7, s, df + 1); };
    auto wrows = [&] { k::copy_rows_from_mapped_after(df, 7, out, mr, T * K, E, dst, cnt, s, df + 1); };
    auto wcomb = [&] { k::native_moe_combine_cpu_rows(df, 7, mr, hits, dst, cnt, w, sh, out, E, K, T, s, df + 1); };
    const bool comb = k::native_moe_combine_cpu_rows_supported(mr, hits, sh, out, E, K, T);
    auto sums_ok = [&] {
        must(cudaMemcpy(got.data(), out, (size_t) T * E * 4, cudaMemcpyDeviceToHost), "read");
        for (int t = 0; t < T; ++t) for (int c = 0; c < E; ++c) { float a = 0; for (int r = 0; r < K; ++r) a += hr[((size_t) t * K + r) * E + c]; if (got[(size_t) t * E + c] != a) return false; }
        return true;
    };
    auto rows_ok = [&] { must(cudaMemcpy(got.data(), out, R * 4, cudaMemcpyDeviceToHost), "read"); return std::memcmp(got.data(), hr, R * 4) == 0; };
    for (int ms : {0, 300}) {
        const char* const when = ms == 0 ? "raised before" : "raised after 300 ms";
        char b[96]; auto name = [&](const char* what) { std::snprintf(b, sizeof b, "%s, %s", what, when); return (const char*) b; };
        double d = run(wflag, ms, 0); say(f[1] == 0 && (ms == 0 || d >= 290), name("flag"), d);
        must(cudaMemsetAsync(dp, 0x55, P * 4, s), "set"); d = run(wplan, ms, 0); say(f[1] == 0 && plan_is(true), name("plan"), d);
        d = run(wrows, ms, 0); say(f[1] == 0 && rows_ok(), name("the CPU's rows"), d);
        if (comb) { d = run(wcomb, ms, 0); say(f[1] == 0 && sums_ok(), name("rows and sum"), d); }
    }
#if defined(_WIN32)
    auto cap = [](double d) { return d > 1150 && d < 1500; };
    double d = run(wflag, -1, 0); say(f[1] == 1 && cap(d), "flag, never raised: gives up, error word", d);
    must(cudaMemsetAsync(dp, 0x55, P * 4, s), "set"); d = run(wplan, -1, 0); say(f[1] == 1 && cap(d) && plan_is(false), "plan, never raised: gives up, empty plan", d);
    d = run(wrows, -1, 0); say(f[1] == 1 && cap(d), "the CPU's rows, never raised: gives up", d);
    if (comb) { d = run(wcomb, -1, 0); say(f[1] == 1 && cap(d), "rows and sum, never raised: gives up", d); }
    must(cudaMemsetAsync(dp, 0x55, P * 4, s), "set"); d = run(wplan, -1, 1); say(d < 200 && plan_is(false), "plan, never raised, error known: gives up at once", d);
    if (comb) { d = run(wcomb, -1, 1); say(d < 200, "rows and sum, never raised, error known: gives up at once", d); }
    // the plan came, but an earlier wait of the window had given up: the host may be writing over it
    must(cudaMemsetAsync(dp, 0x55, P * 4, s), "set"); d = run(wplan, 0, 1); say(d < 100 && plan_is(false), "plan, raised, error known: empty all the same", d);
    // a window of 26 layers, two waits each, in one recorded graph; the word never comes: the whole graph has to end below 2 s
    cudaGraph_t gr; cudaGraphExec_t ex;
    must(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
    for (int l = 0; l < 26; ++l) { wplan(); if (comb) wcomb(); else wrows(); }
    must(cudaStreamEndCapture(s, &gr), "capture"); must(cudaGraphInstantiate(&ex, gr, 0), "instantiate");
    d = run([&] { must(cudaGraphLaunch(ex, s), "graph"); }, 0, 0); say(f[1] == 0 && plan_is(true), "26 layers in a graph, raised before", d);
    d = run([&] { must(cudaGraphLaunch(ex, s), "graph"); }, 300, 0); say(f[1] == 0 && plan_is(true), "26 layers in a graph, raised after 300 ms", d);
    d = run([&] { must(cudaGraphLaunch(ex, s), "graph"); }, -1, 0); say(f[1] == 1 && plan_is(false) && d < 1700, "26 layers in a graph, never raised: ends below 2 s", d);
#endif
    std::printf("host_wait_test: %d failures\n", bad);
    return bad != 0;
}
