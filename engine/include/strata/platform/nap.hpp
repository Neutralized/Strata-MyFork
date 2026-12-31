// include/strata/platform/nap.hpp - a sleep of part of a millisecond.
#pragma once

namespace strata::platform {

/// Puts the calling thread to sleep for about `us` microseconds.  Windows: on a high-resolution timer, because Sleep() and
/// std::this_thread::sleep_for wake only at the system timer's next tick, up to 15.6 ms later.
/// Defined in src/platform/nap.cpp (windows.h stays out of every file that includes this).
void nap_us(int us);

}  // namespace strata::platform
