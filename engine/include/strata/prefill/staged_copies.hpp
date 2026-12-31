// The copies of a staged prompt layer (a chunk below the stream floor): in which order its experts run, which blob is copied next and which
// events the copies need.  Host code only: tests/prefill/staged_copies_test.cpp plays whole layers without a card.
#pragma once

#include "strata/nano/prompt_experts.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::prefill {

/// The order a staged layer's experts run in: first the ones on the card, which wait for nothing, then the streamed ones, those in page-locked
/// RAM and those the Stager copies mixed evenly, so that both sources are busy to the end.  Each kind keeps the order of `routed` (by id).
/// Every expert's rows keep their inner order and the combine reads rows by their place, so the order changes no value.
///   where(e): 0 on the card, 1 page-locked, 2 through the Stager.  Returns how many are on the card.
template <class Where>
size_t staged_order(const std::vector<int32_t>& routed, Where&& where, std::vector<int32_t>& order) {
    std::vector<int32_t> lock, ring;
    order.clear();
    for (const int32_t e : routed) {
        const int w = where(e);
        (w == 0 ? order : w == 1 ? lock : ring).push_back(e);
    }
    const size_t here = order.size(), n = lock.size() + ring.size();
    for (size_t i = 0, a = 0, b = 0; i < n; ++i) {
        // the kind that is behind its share; the page-locked ones first: the Stager needs a moment for its first blob
        if (b == ring.size() || (a < lock.size() && a * ring.size() <= b * lock.size())) order.push_back(lock[a++]);
        else order.push_back(ring[b++]);
    }
    return here;
}

/// Streamed expert s (counted in run order) goes to staging slot s % slots.  The experts run in batches, in order; a batch's slots are free for
/// others once it is launched (behind its event).  Within the free slots any blob that is ready goes at once, the Stager's before a
/// page-locked one, and the copies' ends are events for whole groups (CopyGroups).
class StagedCopies {
public:
    /// job[s]: the Stager job of streamed expert s, rising; -1: its blob is page-locked.  `first_end`: the number of group ends used so far.
    StagedCopies(std::vector<int32_t> job, size_t slots, int64_t first_end) : job_(std::move(job)), slots_(slots), no_(job_.size(), -1), first_(first_end) {
        groups_.head = groups_.tail = first_end;
        for (const int32_t j : job_) jobs_ += j >= 0;
        if (jobs_ == 0) groups_.size = 2 * groups_.size;   // (no thread waits for a buffer: the batches' ends are enough)
        skip();
    }
    size_t size() const { return job_.size(); }
    int64_t ends() const { return groups_.head; }
    /// Experts [0, n) are all queued.
    bool queued(size_t n) const { return std::min(ring_, lock_) >= std::min(n, job_.size()); }
    /// Experts [0, n) are launched.
    void launched(size_t n) { launched_ = n; }

    /// Queues every copy that can go now; of the page-locked ones no more than CopyGroups::most stay in flight, but those below `need` always go.
    ///   ready(job); landed(end): that event is done; copy(s) queues the copy; end(event, from, to) records the event behind the Stager's jobs
    ///   [from, to).  False: a call failed.
    template <class Ready, class Landed, class Copy, class End>
    bool pump(size_t need, Ready&& ready, Landed&& landed, Copy&& copy, End&& end) {
        const size_t limit = std::min(job_.size(), launched_ + slots_);
        for (;;) {
            if (ring_ < limit && ready(job_[ring_])) {
                const size_t s = ring_;
                if (!take(s, copy)) return false;
                ring_done_ = job_[s] + 1;
                ++ring_;
            } else if (lock_ < limit && (lock_ < need || jobs_ == 0 || groups_.room(landed))) {
                if (!take(lock_, copy)) return false;
                ++lock_;
            } else {
                return true;
            }
            skip();
            // (the Stager's last blob ends its group: the next layer's blobs go into these buffers)
            if ((groups_.full() || (ring_open_ < jobs_ && ring_done_ == jobs_)) && !close(end)) return false;
        }
    }
    /// pump() left an expert below `need` behind: its blob is not ready.  Ends the open group when no earlier end is still to come, else the
    /// caller sleeps until job `next()` is ready.  True: sleep.
    template <class Landed, class End>
    bool starved(Landed&& landed, End&& end, bool& ok) {
        ok = true;
        if (!groups_.open() || groups_.pending(landed)) return true;
        ok = close(end);
        return false;
    }
    int32_t next() const { return job_[ring_]; }
    /// The event that covers experts [a, b), all queued: ended now if their group is still open.  -1: they are known to be on the card, or the
    /// reader has waited for that event or a later one before.
    template <class End>
    int cover(size_t a, size_t b, End&& end, bool& ok) {
        ok = true;
        int64_t last = -1;
        for (size_t s = a; s < b; ++s) last = std::max(last, no_[s]);
        if (last >= groups_.closed) ok = close(end);
        if (last < groups_.landed) return -1;
        int64_t k = std::max(first_, groups_.head - nano::CopyGroups::kEnds);
        while (k + 1 < groups_.head && groups_.upto[k % nano::CopyGroups::kEnds] <= last) ++k;
        if (k <= waited_) return -1;
        waited_ = k;
        return (int) (k % nano::CopyGroups::kEnds);
    }

private:
    void skip() {
        while (ring_ < job_.size() && job_[ring_] < 0) ++ring_;
        while (lock_ < job_.size() && job_[lock_] >= 0) ++lock_;
    }
    template <class Copy>
    bool take(size_t s, Copy&& copy) {
        no_[s] = groups_.queued++;
        return copy(s);
    }
    template <class End>
    bool close(End&& end) {
        const int32_t from = ring_open_;
        ring_open_ = ring_done_;
        return end(groups_.close(), from, ring_done_);
    }
    std::vector<int32_t> job_;
    size_t slots_;
    std::vector<int64_t> no_;                 ///< per expert: its copy's number
    nano::CopyGroups groups_;
    int32_t jobs_ = 0;                        ///< the Stager's jobs
    int32_t ring_open_ = 0, ring_done_ = 0;   ///< its jobs whose copies have an end; that are queued
    size_t ring_ = 0, lock_ = 0;              ///< the next expert of each kind that is not queued
    size_t launched_ = 0;
    int64_t first_ = 0, waited_ = -1;
};

}  // namespace strata::prefill
