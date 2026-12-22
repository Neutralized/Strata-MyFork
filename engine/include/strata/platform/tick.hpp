// include/strata/platform/tick.hpp - a cheap clock for statistics and for "has it been a while" tests in polling loops.
//
// On x86 the time stamp counter, scaled once at start: `steady_clock::now()` is a call into the system (Windows:
// QueryPerformanceCounter).  Where the counter does not run at a constant rate, and on other CPUs, steady_clock itself.
// The scale is measured over a few ms (good to about 1e-4), so a limit that ends a request is still taken on steady_clock:
// compare ticks as `elapsed_ns(since) > limit` to decide when to look at it.
#pragma once

#include "strata/platform/cpu_relax.hpp"

#include <chrono>
#include <cstdint>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace strata::platform {

inline int64_t steady_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

#if defined(STRATA_X86)
struct TickScale {
    uint64_t t0 = 0;
    int64_t base = 0;  ///< t0 in ns
    double ns = 0.0;   ///< per tick; 0: no constant-rate counter
    TickScale() = default;
    TickScale(uint64_t at, double per_tick) : t0(at), base((int64_t) ((double) at * per_tick)), ns(per_tick) {}
    /// Signed against t0: a counter that started again from 0 (the machine slept) goes on from there, below t0.
    int64_t to_ns(uint64_t t) const { return base + (int64_t) ((double) (int64_t) (t - t0) * ns); }
    static TickScale measured() {
        unsigned r[4] = {0, 0, 0, 0};
        const auto id = [&r](unsigned leaf) {
#if defined(_MSC_VER) && !defined(__clang__)
            __cpuid((int*) r, (int) leaf);
#else
            __asm__ volatile("cpuid" : "=a"(r[0]), "=b"(r[1]), "=c"(r[2]), "=d"(r[3]) : "a"(leaf), "c"(0));
#endif
        };
        id(0x80000000u);
        if (r[0] < 0x80000007u) return {};
        id(0x80000007u);
        if ((r[3] & (1u << 8)) == 0) return {};   // the invariant counter
        uint64_t ta = 0, tb = 0;
        int64_t ca = 0, cb = 0;
        pair(ta, ca);
        while (steady_ns() - ca < 4'000'000) strata_cpu_pause();
        pair(tb, cb);
        if (tb <= ta || cb <= ca) return {};
        return {ta, (double) (cb - ca) / (double) (tb - ta)};
    }
    /// The two clocks at one moment: the tightest of a few reads.
    static void pair(uint64_t& t, int64_t& c) {
        uint64_t best = UINT64_MAX;
        for (int i = 0; i < 8; ++i) {
            const uint64_t a = __rdtsc();
            const int64_t m = steady_ns();
            const uint64_t b = __rdtsc();
            if (b - a < best) { best = b - a; t = a + (b - a) / 2; c = m; }
        }
    }
};
inline const TickScale g_tick_scale = TickScale::measured();   // set before main: no guard at the reads

/// ns since the counter's own zero (steady_clock's epoch where there is no constant counter), never negative
inline int64_t tick_ns() {
    if (g_tick_scale.ns == 0.0) return steady_ns();
    return g_tick_scale.to_ns(__rdtsc());
}
#else
inline int64_t tick_ns() { return steady_ns(); }
#endif

/// From an earlier tick_ns(); a counter that went back (the machine slept) reads as a very long time.
inline uint64_t elapsed_ns(int64_t since) { return (uint64_t) (tick_ns() - since); }
inline double tick_ms(int64_t from, int64_t to) { return (double) (to - from) / 1e6; }

}  // namespace strata::platform
