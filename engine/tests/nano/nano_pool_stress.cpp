// tests/nano/nano_pool_stress.cpp - ExpertPool's protocol (one-batch layer calls, ranges, whole experts, sleeps between them)
// with small stand-in kernels: every row is computed exactly once, no expert's down rows before all its up rows, no batch
// returns early, no hang.  Also the row cuts against the equal cuts they replaced.  Needs no card and no other source:
//   g++ -std=c++20 -O2 -DSTRATA_NATIVE_EXPERTS=1 -Iinclude -I<geometry> tests/nano/nano_pool_stress.cpp src/kernels/cpu/pool.cpp -lpthread
//   nano_pool_stress [seconds]
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/stall_watch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace cpu = strata::kernels::cpu;
namespace {
constexpr int kH = 768, kFF = 4096;
std::atomic<long> g_bad{0};
std::atomic<int> g_up[cpu::ExpertPool::kMaxSplitMulti][kFF / 16], g_dn[cpu::ExpertPool::kMaxSplitMulti][kH / 16];
int g_ff = kFF, g_h = kH;
void bad(const char* what) { if (g_bad.fetch_add(1) < 10) std::printf("FAILED: %s\n", what); }
int expert_of(const uint8_t* blob) { int e; std::memcpy(&e, blob, 4); return e; }
uint32_t mix(uint32_t a, uint32_t b) { a ^= b * 0x9E3779B1u; a ^= a >> 15; return a * 0x85EBCA77u; }
float up_value(int e, int t, int r, uint32_t salt) { return (float) (mix(mix((uint32_t) e * 97u + salt, (uint32_t) t), (uint32_t) r) >> 12); }
}  // namespace

namespace strata::kernels::cpu {
void native_gu_rows_invariant(const NativeFmt&, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0, int r1) {
    const int e = expert_of(blob);
    if (r0 >= r1 || r0 % 16 != 0 || (r1 % 16 != 0 && r1 != g_ff)) bad("an up range is empty or cut inside a line");
    for (int r = r0; r < r1; r += 16) if (g_up[e][r / 16].fetch_add(1) != 0) bad("an up row twice");
    for (int t = 0; t < nt; ++t) {
        uint32_t salt;
        std::memcpy(&salt, act[t], 4);
        for (int r = r0; r < r1; ++r) ff[t][r] = up_value(e, t, r, salt);
    }
}
void native_down_rows_invariant(const NativeFmt&, const uint8_t* blob, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    const int e = expert_of(blob);
    if (r0 >= r1 || r0 % 16 != 0 || (r1 % 16 != 0 && r1 != g_h)) bad("a down range is empty or cut inside a line");
    for (int r = r0; r < r1; r += 16) if (g_dn[e][r / 16].fetch_add(1) != 0) bad("a down row twice");
    for (int u = 0; u < (g_ff + 15) / 16; ++u) if (g_up[e][u].load(std::memory_order_relaxed) != 1) bad("a down row before the up rows");
    for (int t = 0; t < nt; ++t) {
        const float* f = (const float*) hq[t];
        double s = 0;
        for (int i = 0; i < g_ff; i += 7) s += f[i];
        for (int r = r0; r < r1; ++r) out[t][r] = (float) (s + r);
    }
}
void native_gu_rows(const NativeFmt& f, const uint8_t* b, const void* const* a, int nt, float* const* ff, int r0, int r1) { native_gu_rows_invariant(f, b, a, nt, ff, r0, r1); }
void native_down_rows(const NativeFmt& f, const uint8_t* b, const void* const* h, int nt, float* const* o, int r0, int r1) { native_down_rows_invariant(f, b, h, nt, o, r0, r1); }
// (this test's blobs are not by neuron: nano_byneuron_pool.cpp)
void native_active(const NativeFmt&, const void* const*, int, NativeActive&) { std::abort(); }
void native_down_rows_active(const NativeFmt&, const uint8_t*, const void* const*, int, const NativeActive&, NativeArithmetic, float* const*, int, int) { std::abort(); }
void s2_expert_vnni_q(const uint8_t* blob, const ActQ&, float* out, ExpertScratch&) { out[0] += (float) (expert_of(blob) + 1); }
// not reached by this test
void native_quant_h(const NativeFmt&, const float*, void*) { std::abort(); }
bool cpu_avx1_ok() { return false; }
bool cpu_avx2_ok() { return false; }
bool expert_oracle_q8_0_enabled() { return false; }
void q2_rows_any(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) { std::abort(); }
void act_quant_any(const float*, int, ActQ&) { std::abort(); }
void act_quant_q8_1(const float*, int, ActQ&) { std::abort(); }
void s2_expert_gu_rows(const uint8_t*, const ActQ&, float*, int, int) { std::abort(); }
void s2_expert_down_rows(const uint8_t*, const ActQ&, float*, int, int) { std::abort(); }
void s2_expert_gu_rows_multi(const uint8_t*, const ActQ* const*, int, float* const*, int, int) { std::abort(); }
void s2_expert_down_rows_multi(const uint8_t*, const ActQ* const*, int, float* const*, int, int) { std::abort(); }
void bf16_rows_dot_multi(const uint16_t*, int, int, const float*, int, float*) { std::abort(); }
}  // namespace strata::kernels::cpu

int main(int argc, char** argv) {
    const double seconds = argc > 1 ? std::atof(argv[1]) : 4.0;
    // the cuts: a partition into whole lines, none empty, no more tasks than asked for, the longest no longer than an equal cut's
    for (int rows : {1, 15, 16, 17, 512, 640, 768, 2048, 2560, 4096, 4100})
        for (int want = 1; want <= 200; ++want) {
            const int k = cpu::row_cut_tasks(rows, want), units = (rows + 15) / 16;
            int longest = 0;
            bool ok = k >= 1 && k <= want && cpu::row_cut(rows, k, 0) == 0 && cpu::row_cut(rows, k, k) == rows;
            for (int p = 0; p < k; ++p) {
                const int r0 = cpu::row_cut(rows, k, p), r1 = cpu::row_cut(rows, k, p + 1);
                ok = ok && r0 < r1 && r0 % 16 == 0 && (r1 % 16 == 0 || p == k - 1);
                longest = std::max(longest, r1 - r0);
            }
            if (!ok || longest > (units + want - 1) / want * 16) bad("row cuts");
        }

    // the stall watch, on made-up times: `step` seconds between checks, a finished task every `done_s`, another task taken every `work_s` (0: never)
    const auto watched = [](double step, double done_s, double work_s, double end_s) {   // when it gives up, -1: not by end_s
        cpu::StallWatch w;
        const auto at = [](double s) { return cpu::StallWatch::Time(std::chrono::nanoseconds((int64_t) (s * 1e9))); };
        for (double s = 5; s < end_s; s += step)
            if (w.stalled(at(s), done_s > 0 ? (uint32_t) (s / done_s) : 0u, std::chrono::seconds(60), [&] { return work_s > 0 ? (uint64_t) (s / work_s) : 7ull; }))
                return s - 5;
        return -1.0;
    };
    for (double step : {0.001, 0.4, 3.0}) {
        const double t = watched(step, 0, 0, 200);
        if (t < 60 || t > 61.1 + 2 * step) bad("a batch without progress is given up after 60 s");
        if (watched(step, 0, 50, 1000) >= 0) bad("tasks taken inside one uncounted batch are progress");
        if (watched(step, 50, 0, 1000) >= 0) bad("tasks finished are progress");
        if (watched(step, 0, 70, 1000) < 0) bad("one task of 70 s is a stall");
    }
    {   // a short wait never looks at the workers' lines
        cpu::StallWatch w;
        int looks = 0;
        for (int us = 0; us < 900'000; us += 35) (void) w.stalled(cpu::StallWatch::Time(std::chrono::microseconds(us)), 0, std::chrono::seconds(60), [&] { return (uint64_t) ++looks; });
        if (looks != 0) bad("a short wait looked at the workers");
    }

    std::atomic<long> beat{0};
    std::atomic<bool> over{false};
    std::thread dog([&] {
        long last = -1;
        for (int still = 0; !over.load();) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const long b = beat.load();
            still = b == last ? still + 1 : 0;
            last = b;
            if (still > 100) { std::printf("FAILED: a batch hangs\n"); std::fflush(stdout); std::_Exit(3); }
        }
    });
    long batches = 0;
    {
        cpu::ExpertPool pool(7, false);
        cpu::NativeFmt f;
        f.gu_type = f.d_type = 39;
        f.h_f32 = true;
        std::mt19937 rng(7);
        std::vector<std::vector<uint8_t>> blob((size_t) cpu::ExpertPool::kMaxSplitMulti, std::vector<uint8_t>(64));
        for (int e = 0; e < (int) blob.size(); ++e) std::memcpy(blob[(size_t) e].data(), &e, 4);
        std::vector<float> out((size_t) blob.size() * cpu::MAXT * kH);
        uint32_t act[cpu::MAXT][16];
        std::vector<cpu::ExpertJobMulti> jobs(blob.size());
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - t0 < std::chrono::duration<double>(seconds)) {
            if (rng() % 300 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(21 + rng() % 5));   // long enough for the workers to sleep
            const int what = (int) (rng() % 10);
            if (what == 0) {
                const int n = 1 + (int) (rng() % 40);
                std::vector<std::atomic<int>> hit((size_t) n);
                pool.run_range(n, [](void* c, int i) { ((std::atomic<int>*) c)[i].fetch_add(1); }, hit.data());
                for (auto& h : hit) if (h.load() != 1) bad("a range task not once");
            } else if (what == 1) {
                const int n = 1 + (int) (rng() % 6);
                float r[6][1] = {};
                cpu::ActQ a;
                cpu::ExpertJob j[6];
                for (int i = 0; i < n; ++i) { j[i].blob = blob[(size_t) i].data(); j[i].act = &a; j[i].out = r[i]; }
                pool.run(j, n);
                for (int i = 0; i < n; ++i) if (r[i][0] != (float) (i + 1)) bad("a whole expert not once");
            } else {
                g_ff = rng() % 4 ? kFF : 512;
                g_h = rng() % 4 ? kH : 40;
                f.n_ff = g_ff;
                f.n_embd = g_h;
                const int n = rng() % 50 == 0 ? (int) blob.size() : 1 + (int) (rng() % 12);
                for (int e = 0; e < n; ++e) {
                    for (auto& u : g_up[e]) u.store(0, std::memory_order_relaxed);
                    for (auto& u : g_dn[e]) u.store(0, std::memory_order_relaxed);
                }
                for (auto& a : act) a[0] = rng();
                for (int e = 0; e < n; ++e) {
                    cpu::ExpertJobMulti& j = jobs[(size_t) e];
                    j.blob = blob[(size_t) e].data();
                    j.nt = 1 + (int) (rng() % cpu::MAXT);
                    for (int t = 0; t < j.nt; ++t) { j.nact[t] = act[t]; j.out[t] = out.data() + ((size_t) e * cpu::MAXT + (size_t) t) * kH; }
                }
                pool.run_split_multi_native(f, jobs.data(), n, cpu::NativeArithmetic::WindowInvariant);
                for (int e = 0; e < n; ++e) {
                    for (int u = 0; u < (g_ff + 15) / 16; ++u) if (g_up[e][u].load() != 1) bad("an up row missing");
                    for (int u = 0; u < (g_h + 15) / 16; ++u) if (g_dn[e][u].load() != 1) bad("a down row missing");
                    for (int t = 0; t < jobs[(size_t) e].nt; ++t) {
                        double s = 0;
                        for (int i = 0; i < g_ff; i += 7) s += up_value(e, t, i, act[t][0]);
                        for (int r = 0; r < g_h; ++r) if (jobs[(size_t) e].out[t][r] != (float) (s + r)) { bad("a wrong value"); break; }
                    }
                }
            }
            ++batches;
            beat.fetch_add(1);
        }
    }
    over = true;
    dog.join();
    std::printf("nano_pool_stress: %ld batches, %s\n", batches, g_bad.load() == 0 ? "ok" : "FAILED");
    return g_bad.load() == 0 ? 0 : 1;
}
