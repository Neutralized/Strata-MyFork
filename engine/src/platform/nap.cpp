// src/platform/nap.cpp - see include/strata/platform/nap.hpp
#include "strata/platform/nap.hpp"

#include <chrono>
#include <thread>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
#endif

namespace strata::platform {

void nap_us(int us) {
    if (us <= 0) return;
#if defined(_WIN32)
    struct Timer {   // the thread's own; null before Windows 10 1803
        HANDLE h = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        ~Timer() { if (h != nullptr) CloseHandle(h); }
    };
    static thread_local Timer t;
    LARGE_INTEGER due;
    due.QuadPart = -10ll * us;   // from now, in 100 ns
    if (t.h != nullptr && SetWaitableTimerEx(t.h, &due, 0, nullptr, nullptr, nullptr, 0) &&
        WaitForSingleObject(t.h, INFINITE) == WAIT_OBJECT_0)
        return;
#endif
    std::this_thread::sleep_for(std::chrono::microseconds(us));
}

}  // namespace strata::platform
