// tests/nano/nano_cpu_rows_bench.cpp - us per expert of the CPU rows before (nano_cpu_rows_before.hpp) and now
// (src/kernels/cpu/nano_mx_rows.hpp) at 1 / 2 / 3 / 4 / 8 tokens, weights in L2 (computing alone) and in RAM (as live: three experts
// a call, 24 tasks a phase, the down rows behind their own up rows).  Windows; one source file, no engine library:
//   nano_cpu_rows_bench check <gguf>                       every variant's bits against the old rows, one thread, no timing
//   nano_cpu_rows_bench time <gguf> [cpus] [s] [repeats]   default 0,2,4,6,8,10,12,14 (P-cores) 0.08 5; the median of the repeats
#define NOMINMAX
#define NANO_ROWS_STANDALONE 1
#include <windows.h>
#include "nano_cpu_rows_before.hpp"
#include "nano_cpu_rows_standalone.hpp"
#include "nano_cpu_rows_data.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <numeric>
#include <thread>

namespace cpu = strata::kernels::cpu;
using cpu::MAXT;
using cpu::NativeArithmetic;
using namespace nano_rows;

namespace {
const cpu::NativeFmt g_fmt = nano_rows::fmt();
constexpr int kExperts = 512, kPerCall = 3, kTasks = 24 / kPerCall;
constexpr int kNt[] = {1, 2, 3, 4, 8};
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

using RowsFn = void (*)(const cpu::NativeFmt& f, const uint8_t* blob, const void* const* x, int nt, float* const* out, int r0, int r1);
struct Variant {
    const char* name;
    RowsFn up, down;
    bool def;      // the prompt's arithmetic (Default): at one token the same rows as the window's
    int min_nt;
};
constexpr Variant kVariants[] = {
    {"old window", before::nano_up_rows<NativeArithmetic::WindowInvariant>, before::nano_down_rows<NativeArithmetic::WindowInvariant>, false, 1},
    {"new window", cpu::mx::nano_up_rows<NativeArithmetic::WindowInvariant>, cpu::mx::nano_down_rows<NativeArithmetic::WindowInvariant>, false, 1},
    {"old prompt", before::nano_up_rows<NativeArithmetic::Default>, before::nano_down_rows<NativeArithmetic::Default>, true, 2},
    {"new prompt", cpu::mx::nano_up_rows<NativeArithmetic::Default>, cpu::mx::nano_down_rows<NativeArithmetic::Default>, true, 2},
};
constexpr int kNv = (int) (sizeof kVariants / sizeof kVariants[0]);

struct alignas(64) Scratch {   // one expert's rows, as the pool's SplitBufMulti
    alignas(64) float ff[MAXT][kI];
    alignas(64) float out[MAXT][kH];
    const void* x[MAXT];
    const void* h[MAXT];
    float* ffp[MAXT];
    float* outp[MAXT];
    const uint8_t* blob = nullptr;
    alignas(64) std::atomic<int> gu_left{0};
    Scratch() { for (int t = 0; t < MAXT; ++t) { ffp[t] = ff[t]; h[t] = ff[t]; outp[t] = out[t]; x[t] = nullptr; } }
};

uint8_t* g_w = nullptr;    // kExperts blobs
std::vector<float> g_x;    // 256 latents
const uint8_t* blob_of(int e) { return g_w + (size_t) e * g_fmt.bytes; }
void set_x(Scratch& s, int nt, size_t at) { for (int t = 0; t < nt; ++t) s.x[t] = &g_x[((at * 5 + (size_t) t) % 256) * kH]; }

/// a whole expert from the first 256 up rows and 48 down rows of a blob, again and again: 209 KB of weights
void whole_l2(const Variant& v, Scratch& s, const uint8_t* blob, int nt) {
    for (int r = 0; r < kI; r += 256) v.up(g_fmt, blob - (size_t) r * kUpRow, s.x, nt, s.ffp, r, r + 256);
    for (int r = 0; r < kH; r += 48) v.down(g_fmt, blob - (size_t) r * kDownRow, s.h, nt, s.outp, r, r + 48);
}

struct Pool {
    std::vector<std::thread> th;
    alignas(64) std::atomic<int> epoch{0};
    alignas(64) std::atomic<int> head{0};
    alignas(64) std::atomic<int> parked{0};
    alignas(64) std::atomic<bool> quit{false};
    int n = 0;
    void (*job)(void*, int) = nullptr;   // called once by every thread with its index
    void* ctx = nullptr;
    static void pin(int c) { SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << c); }
    explicit Pool(const std::vector<int>& cpus) : n((int) cpus.size()) {
        pin(cpus[0]);
        for (int i = 1; i < n; ++i) th.emplace_back([this, i, c = cpus[(size_t) i]] {
            pin(c);
            for (int e = 0;;) {
                while (epoch.load(std::memory_order_acquire) == e) { if (quit.load(std::memory_order_relaxed)) return; _mm_pause(); }
                ++e;
                job(ctx, i);
                parked.fetch_add(1, std::memory_order_release);
            }
        });
    }
    ~Pool() { quit = true; for (auto& t : th) t.join(); }
    template <class F>
    void all(F& f) {
        ctx = &f;
        job = [](void* p, int i) { (*static_cast<F*>(p))(i); };
        head.store(0, std::memory_order_relaxed);
        parked.store(0, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_release);
        f(0);
        while (parked.load(std::memory_order_acquire) < n - 1) _mm_pause();
    }
};

/// one layer call: kPerCall experts, all up tasks, then the down tasks, each behind its own expert's up rows
void call_ram(Pool& p, const Variant& v, Scratch* s, int nt) {
    for (int e = 0; e < kPerCall; ++e) s[e].gu_left.store(kTasks, std::memory_order_relaxed);
    auto f = [&](int) {
        for (int i; (i = p.head.fetch_add(1)) < 2 * kPerCall * kTasks;) {
            const bool up = i < kPerCall * kTasks;
            const int j = up ? i : i - kPerCall * kTasks, k = j % kTasks;
            Scratch& e = s[j / kTasks];
            if (up) {
                v.up(g_fmt, e.blob, e.x, nt, e.ffp, kI * k / kTasks, kI * (k + 1) / kTasks);
                e.gu_left.fetch_sub(1, std::memory_order_release);
            } else {
                while (e.gu_left.load(std::memory_order_acquire) > 0) _mm_pause();
                v.down(g_fmt, e.blob, e.h, nt, e.outp, kH * k / kTasks, kH * (k + 1) / kTasks);
            }
        }
    };
    p.all(f);
}

bool load(const char* path, int n) {
    Gguf g;
    std::string err;
    if (!g.open(path, err)) { std::printf("%s: %s\n", path, err.c_str()); return false; }
    g_w = (uint8_t*) VirtualAlloc(nullptr, (size_t) n * g_fmt.bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (g_w == nullptr) { std::printf("no memory\n"); return false; }
    const std::vector<int> l = g.layers();
    for (int e = 0; e < n; ++e) if (l.empty() || !g.expert(l[0], e, g_w + (size_t) e * g_fmt.bytes)) { std::printf("expert %d not read\n", e); return false; }
    std::mt19937 rng(1);
    g_x.resize((size_t) 256 * kH);
    for (int t = 0; t < 256; ++t) fill_x(&g_x[(size_t) t * kH], 0, rng);
    return true;
}

int check() {   // each variant against the old rows of its arithmetic; the tasks go through the pool of one thread
    Pool pool({0});
    std::vector<Scratch> a(kPerCall), b(kPerCall);
    int bad = 0;
    for (int i = 0; i < kNv; ++i) {
        const Variant& v = kVariants[i];
        long long diff = 0;
        for (int nt = v.min_nt; nt <= MAXT; ++nt) for (int l2 = 0; l2 < 2; ++l2) {
            for (auto* s : {&a, &b}) for (int e = 0; e < kPerCall; ++e) { (*s)[(size_t) e].blob = blob_of(e); set_x((*s)[(size_t) e], nt, (size_t) (nt * 7 + e)); }
            const Variant& ref = kVariants[v.def ? 2 : 0];
            if (l2) { whole_l2(ref, a[0], blob_of(3), nt); whole_l2(v, b[0], blob_of(3), nt); }
            else { call_ram(pool, ref, a.data(), nt); call_ram(pool, v, b.data(), nt); }
            for (int e = 0; e < kPerCall; ++e) for (int t = 0; t < nt; ++t) {
                diff += std::memcmp(a[(size_t) e].ff[t], b[(size_t) e].ff[t], sizeof a[0].ff[0]) != 0;
                diff += std::memcmp(a[(size_t) e].out[t], b[(size_t) e].out[t], sizeof a[0].out[0]) != 0;
            }
        }
        std::printf("%-14s rows of a token that differ from the old ones: %lld\n", v.name, diff);
        bad += diff != 0;
    }
    std::printf("check: %s\n", bad ? "FAIL" : "PASS");
    return bad != 0;
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string mode = argc > 2 ? argv[1] : "";
    if (mode != "check" && mode != "time") { std::printf("nano_cpu_rows_bench check|time <gguf> [cpus] [seconds a cell] [repeats]\n"); return 2; }
    strata::nano::g_f32_mid = 1;   // as live
    strata::nano::g_act_f16 = true;
    if (!cpu::cpu_avx2_ok()) { std::printf("no AVX2/FMA\n"); return 77; }
    if (mode == "check") return load(argv[2], 4) ? check() : 1;

    std::vector<int> cpus;
    for (const char* p = argc > 3 ? argv[3] : "0,2,4,6,8,10,12,14"; *p != 0;) {
        cpus.push_back(std::atoi(p));
        while (*p != 0 && *p != ',') ++p;
        if (*p == ',') ++p;
    }
    const double sec = argc > 4 ? std::atof(argv[4]) : 0.08;
    const int reps = std::max(1, argc > 5 ? std::atoi(argv[5]) : 5);
    const double t0 = now();
    if (!load(argv[2], kExperts)) return 1;
    std::vector<int> perm(kExperts);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), std::mt19937(7));
    Pool pool(cpus);
    std::vector<Scratch> s(std::max((size_t) kPerCall, cpus.size()));
    constexpr int kNn = (int) (sizeof kNt / sizeof kNt[0]);
    std::vector<double> us[2][kNv][kNn];
    size_t at = 0;
    for (int rep = 0; rep < reps; ++rep) for (int ram = 0; ram < 2; ++ram) for (int n = 0; n < kNn; ++n) for (int k = 0; k < kNv; ++k) {
        const int i = (k + rep) % kNv, nt = kNt[n];   // another variant first in each repeat
        const Variant& v = kVariants[i];
        if (nt < v.min_nt) continue;
        double r = 0;
        if (ram) {
            const double a = now();
            long done = 0;
            do {
                for (int e = 0; e < kPerCall; ++e) { s[(size_t) e].blob = blob_of(perm[at % kExperts]); set_x(s[(size_t) e], nt, at++); }
                call_ram(pool, v, s.data(), nt);
                done += kPerCall;
            } while (now() - a < sec);
            r = (now() - a) / (double) done;
        } else {
            std::vector<double> each(cpus.size());
            auto f = [&](int w) {
                Scratch& z = s[(size_t) w];
                set_x(z, nt, (size_t) w * 13);
                const uint8_t* b = blob_of(16 + w * 9);   // (rows before it are never read, only addressed)
                whole_l2(v, z, b, nt);
                const double a = now();
                long done = 0;
                do { whole_l2(v, z, b, nt); ++done; } while (now() - a < sec);
                each[(size_t) w] = (now() - a) / (double) done;
            };
            pool.all(f);
            r = std::accumulate(each.begin(), each.end(), 0.0) / (double) (each.size() * each.size());
        }
        us[ram][i][n].push_back(r * 1e6);
    }
    for (int ram = 0; ram < 2; ++ram) {
        std::printf("\nweights in %s, %zu threads, us per expert: median (min)\n%-14s", ram ? "RAM" : "L2", cpus.size(), "tokens");
        for (int nt : kNt) std::printf("%16d", nt);
        std::printf("\n");
        for (int i = 0; i < kNv; ++i) {
            std::printf("%-14s", kVariants[i].name);
            for (int n = 0; n < kNn; ++n) {
                std::vector<double>& u = us[ram][i][n];
                if (u.empty()) { std::printf("%16s", "-"); continue; }
                std::sort(u.begin(), u.end());
                std::printf("%8.1f (%5.1f)", u[u.size() / 2], u[0]);
            }
            std::printf("\n");
        }
    }
    std::printf("wall %.0f s\n", now() - t0);
    return 0;
}
