// strata/core/one_worker.hpp - a thread kept for one job at a time, for work the decode loop hands off every few windows
// (a std::thread per job costs its creation each time).
#pragma once

#include "strata/platform/cpu_relax.hpp"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace strata::core {

/// submit, busy and wait belong to one thread, the owner.  What a job wrote is visible to the owner once busy() is false or
/// wait() has returned.
class OneWorker {
public:
    OneWorker() = default;
    OneWorker(const OneWorker&) = delete;
    OneWorker& operator=(const OneWorker&) = delete;
    ~OneWorker() {
        if (!th_.joinable()) return;
        wait();
        { std::lock_guard<std::mutex> lk(mu_); stop_ = true; }
        cv_.notify_all();
        th_.join();
    }
    /// The job before has ended (busy() false, or wait()).
    void submit(std::function<void()> job) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = std::move(job);
            busy_.store(true, std::memory_order_relaxed);
        }
        if (th_.joinable()) cv_.notify_all();
        else th_ = std::thread([this] { run(); });
    }
    bool busy() const { return busy_.load(std::memory_order_acquire); }
    void wait() {
        if (!busy()) return;
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return !busy_.load(std::memory_order_relaxed); });
    }

private:
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [this] { return stop_ || busy_.load(std::memory_order_relaxed); });
            if (stop_) return;
            std::function<void()> job = std::move(job_);
            lk.unlock();
            job();
            job = nullptr;
            strata_store_fence();   // a large memcpy may use non-temporal stores: they come before the flag
            lk.lock();
            busy_.store(false, std::memory_order_release);
            cv_.notify_all();
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::function<void()> job_;
    std::atomic<bool> busy_{false};
    bool stop_ = false;
    std::thread th_;
};

}  // namespace strata::core
