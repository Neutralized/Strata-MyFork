// host_wait.cuh - a kernel's wait for a word the host raises, with an end.
//
// Windows resets a card whose kernel runs for 2 s, and here a reset has brought the whole PC down (evals: CRASH_2026-12-31.md).  So a wait gives
// up after 1.2 s and says so in *err (mapped host memory); the host does not use that window (Verifier::flag_wait_failed).  All waits of a window
// share the word: once it is set each later one gives up after 5 ms, so that the whole window, one submission to the driver, ends below 2 s too.
// Elsewhere the wait has no end, as before.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "strata/kernels/dp4a.hpp"

namespace strata::kernels {

/// True: *flag >= value.  False: gave up, *err (where given) is 1.  The clock is not read during the first 64 polls.
__device__ __forceinline__ bool host_wait(const volatile uint32_t* flag, uint32_t value, volatile uint32_t* err) {
#if defined(__HIPCC__) && defined(_WIN32) && !defined(STRATA_HIP_GFX906)
    constexpr unsigned long long kTicksMs = 100'000ull;   // wall_clock64: 10 ns a tick
    unsigned long long t0 = 0;
    for (uint32_t polls = 1; *flag < value; ++polls) {
        strata_spin_pause();
        if ((polls & 63u) != 0u) continue;
        const unsigned long long now = wall_clock64();
        if (t0 == 0) { t0 = now; continue; }
        const unsigned long long waited = now - t0;
        if (waited < 5 * kTicksMs || (waited < 1200 * kTicksMs && (err == nullptr || *err == 0u))) continue;
        if (err != nullptr) *err = 1u;
        __threadfence_system();
        return false;
    }
#else
    (void) err;
    while (*flag < value) strata_spin_pause();
#endif
    __threadfence_system();
    return true;
}

}  // namespace strata::kernels
