// staged_copies.hpp without a card: random layers are played on a model of the Stager's ring, the copy stream and the compute stream.  Checked:
// the run order; no slot is written while a batch that reads it has not been launched; no blob is copied before it is ready; every batch waits
// for an event behind all of its copies; nothing hangs; the Stager's jobs are handed back in order and all of them.
#include "strata/prefill/staged_copies.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>

using strata::prefill::StagedCopies;
using strata::prefill::staged_order;

namespace {
int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; std::printf("FAIL line %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); return -1; } } while (0)

struct Result { int events = 0, waits = 0, sleeps = 0; };

// One layer: `streamed` jobs (-1 or a job number), a ring of `ring` buffers, copies that land `lag` steps after they were queued at the earliest.
// `skip_wait`: the control - the batches do not wait for their copies.
int play(const std::vector<int32_t>& job, int ring, int slots, int batch, int64_t& ends, std::mt19937& rng, Result& res, bool skip_wait = false) {
    const int n = (int) job.size();
    int jobs = 0;
    for (int32_t j : job) jobs += j >= 0;
    StagedCopies c(job, (size_t) slots, ends);
    long now = 0;
    // the copy stream: its commands in order; a copy or an event is done once everything before it is
    std::vector<int> cmd;                                    // s >= 0: copy of s; -1 - e: event e
    size_t done_cmd = 0;
    int ev_at[32];
    std::fill(ev_at, ev_at + 32, -1);                        // the command index of the latest record of each event
    std::vector<int> freed((size_t) jobs, -2);               // job -> the event that frees its buffer (-2: none yet)
    std::vector<long> freed_cmd((size_t) jobs, -1);
    std::vector<long> ready_at((size_t) jobs, -1);           // when the job's host copy is done (-1: not started)
    std::vector<int> slot_of((size_t) slots, -1), queued((size_t) n, 0), cmd_of((size_t) n, -1);
    int launched = 0, waited_cmd = -1;
    auto step = [&] {                                        // time goes on: the copy stream works, the Stager's threads start jobs
        ++now;
        if (rng() % 2 && done_cmd < cmd.size()) ++done_cmd;
        for (int j = 0; j < jobs; ++j)
            if (ready_at[(size_t) j] < 0 && (j < ring || (freed_cmd[(size_t) (j - ring)] >= 0 && (size_t) freed_cmd[(size_t) (j - ring)] < done_cmd)))
                ready_at[(size_t) j] = now + 1 + (long) (rng() % 6);
    };
    auto ready = [&](int32_t j) { step(); return ready_at[(size_t) j] >= 0 && ready_at[(size_t) j] <= now; };
    auto landed = [&](int e) { step(); return ev_at[e] < 0 || (size_t) ev_at[e] < done_cmd; };
    int bad = 0, last_job = -1;
    auto copy = [&](size_t s) {
        const int sl = (int) s % slots;
        if (slot_of[(size_t) sl] >= launched) bad = 1;       // its last blob has not been read yet
        if (job[s] >= 0) {
            if (ready_at[(size_t) job[s]] < 0 || ready_at[(size_t) job[s]] > now) bad = 2;
            if (job[s] != last_job + 1) bad = 3;
            last_job = job[s];
        }
        if (queued[s]++) bad = 4;
        slot_of[(size_t) sl] = (int) s;
        cmd_of[s] = (int) cmd.size();
        cmd.push_back((int) s);
        return true;
    };
    int handed = 0;
    auto end = [&](int e, int32_t from, int32_t to) {
        if (from != handed || to < from || to > last_job + 1) bad = 5;
        ev_at[e] = (int) cmd.size();
        cmd.push_back(-1 - e);
        for (int j = from; j < to; ++j) { freed[(size_t) j] = e; freed_cmd[(size_t) j] = ev_at[e]; }
        handed = to;
        ++res.events;
        return true;
    };
    for (int a = 0; a < n; a = launched) {
        const int b = std::min(n, a + batch);
        for (long guard = 0;; ++guard) {
            CHECK(guard < 100000, "hangs at %d of %d (ring %d)", a, n, ring);
            CHECK(c.pump((size_t) b, ready, landed, copy, end), "pump failed");
            if (c.queued((size_t) b)) break;
            bool ok = true;
            if (c.starved(landed, end, ok)) {                // sleep: until that job is ready (must come by itself)
                ++res.sleeps;
                const int32_t j = c.next();
                CHECK(j >= 0, "sleeps on a page-locked blob");
                for (long g = 0; !(ready_at[(size_t) j] >= 0 && ready_at[(size_t) j] <= now); ++g) {
                    CHECK(g < 100000, "job %d never gets ready (ring %d, %d jobs)", j, ring, jobs);
                    step();
                }
            }
        }
        bool ok = true;
        const int ev = c.cover((size_t) a, (size_t) b, end, ok);
        if (ev >= 0) { ++res.waits; if (!skip_wait) waited_cmd = std::max(waited_cmd, ev_at[ev]); }
        for (int s = a; s < b; ++s) {
            CHECK(queued[(size_t) s] == 1, "expert %d runs without a copy", s);
            if (!(cmd_of[(size_t) s] < waited_cmd || (size_t) cmd_of[(size_t) s] < done_cmd)) return -2;   // read before it landed
        }
        launched = b;
        c.launched((size_t) b);
        CHECK(bad == 0, "rule %d broken", bad);
    }
    CHECK(handed == jobs, "%d of %d jobs handed back", handed, jobs);
    ends = c.ends();
    return 0;
}
}  // namespace

int main() {
    std::mt19937 rng(11);
    // the order
    for (int t = 0; t < 2000; ++t) {
        std::vector<int32_t> routed, order, kind(256);
        for (int32_t e = 0; e < 256; ++e) { kind[(size_t) e] = (int32_t) (rng() % (1 + rng() % 3)); if (rng() % 3) routed.push_back(e); }
        const size_t here = staged_order(routed, [&](int32_t e) { return kind[(size_t) e]; }, order);
        std::multiset<int32_t> a(routed.begin(), routed.end()), b(order.begin(), order.end());
        bool ok = a == b;
        for (size_t i = 0; i < order.size(); ++i) ok = ok && (kind[(size_t) order[i]] == 0) == (i < here);
        int last[3] = {-1, -1, -1};
        size_t n[3] = {};
        const size_t lock = (size_t) std::count_if(routed.begin(), routed.end(), [&](int32_t e) { return kind[(size_t) e] == 1; }), all = order.size() - here;
        for (size_t i = 0; i < order.size(); ++i) {
            const int k = kind[(size_t) order[i]];
            ok = ok && order[i] > last[k];
            last[k] = order[i];
            ++n[k];
            if (i >= here) ok = ok && std::abs((double) n[1] - (double) (i + 1 - here) * (double) lock / (double) all) <= 1.0 + 1e-9;   // mixed evenly
        }
        if (!ok) { ++fails; std::printf("FAIL: the order of case %d\n", t); break; }
    }
    // the copies
    Result all;
    int64_t ends = 0;
    long copies = 0;
    for (int t = 0; t < 20000 && fails == 0; ++t) {
        const int n = t < 300 ? t % 40 : (int) (rng() % 230), share = (int) (rng() % 11), ring = t % 5 == 0 ? 9 + (int) (rng() % 40) : 16;
        std::vector<int32_t> job;
        int32_t j = 0;
        for (int s = 0; s < n; ++s) job.push_back((int) (rng() % 10) < share ? j++ : -1);
        if (play(job, ring, 32, 16, ends, rng, all) == -2) { ++fails; std::printf("FAIL: a batch read a blob before it landed (case %d)\n", t); }
        copies += n;
    }
    std::printf("%ld copies: %d events, %d waits, %d sleeps\n", copies, all.events, all.waits, all.sleeps);
    // the control: without the batches' waits the model must see blobs read too early
    int early = 0;
    for (int t = 0; t < 200 && fails == 0; ++t) {
        Result r;
        early += play(std::vector<int32_t>(48, -1), 16, 32, 16, ends, rng, r, true) == -2;
    }
    std::printf("control, no waits: %d of 200 layers read a blob too early\n", early);
    if (early == 0) ++fails;
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
