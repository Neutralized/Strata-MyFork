// strata/kernels/cpu/stall_watch.hpp - when a wait for a batch has seen no progress for too long.
#pragma once

#include <chrono>
#include <cstdint>

namespace strata::kernels::cpu {

/// Progress is a change of the finished count, or, looked at once a second only, of `work()`: a number that changes whenever a
/// thread takes another task.  The threads write that per task and share it with nobody while a batch is short.
class StallWatch {
public:
    using Time = std::chrono::steady_clock::time_point;
    static constexpr std::chrono::seconds kLook{1};
    template <class Work>
    bool stalled(Time now, uint32_t done, std::chrono::nanoseconds limit, Work&& work) {
        if (!started_ || done != done_) {
            started_ = true;
            done_ = done;
            since_ = looked_ = now;
            return false;
        }
        if (now - looked_ >= kLook) {
            looked_ = now;
            const uint64_t w = work();
            if (!known_ || w != work_) since_ = now;
            known_ = true;
            work_ = w;
        }
        return now - since_ > limit;
    }

private:
    Time since_{}, looked_{};
    uint64_t work_ = 0;
    uint32_t done_ = 0;
    bool started_ = false, known_ = false;
};

}  // namespace strata::kernels::cpu
