// tests/nano/nano_exchange_stress.cpp - the exchange's copies beside the decode loop (generate.cpp pl_apply / pl_release over
// OneWorker), on a small model of the resident RAM copy: the "windows" read every expert the card does not hold from where the
// tables say it lies while the worker moves evicted blobs, and every byte read must be that expert's.  The join is taken at
// random places, as the loop's end and its error exits do.  First the same steps on made-up times: the rounds per verdict against
// the loop that copied inline at the verdict.  Run it under the thread sanitizer too.  Needs no card:
//   g++ -std=c++20 -O2 -Iinclude tests/nano/nano_exchange_stress.cpp -o nano_exchange_stress -lpthread
#include "strata/core/one_worker.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace {
constexpr int kExperts = 64, kCard = 24, kSwaps = 8;
constexpr size_t kBlob = 192 * 1024;
struct Exchange { int in, out, q; };
long g_bad = 0;
void bad(const char* what) { if (g_bad++ < 10) std::printf("FAILED: %s\n", what); }

// generate.cpp's steps (pl_exchange, pl_apply, pl_adapt and the poll between verdicts) over a model's `Ops`
enum class Job { None, Adapt, Copy };
template <class Ops>
struct Tier {
    Ops& o;
    Job job = Job::None;
    bool wait = false, due = false;
    void exchange() {
        if (job == Job::Copy) {
            if (o.busy()) return;
            job = Job::None;
            o.release(true);
            wait = false;
        } else if (o.passed()) {
            job = Job::Copy;
            o.submit_copies();
        }
    }
    void apply() {
        if (wait) { exchange(); return; }
        if (o.pending() && o.landed()) { o.apply(); wait = true; }
    }
    void round() { due = false; job = Job::Adapt; o.submit_round(); }
    void verdict() {
        if (job == Job::Adapt) {
            if (o.busy()) return;
            job = Job::None;
        }
        apply();
        if (wait) due = due || job == Job::Copy;
        else if (!o.pending()) round();
    }
    void between() {
        if (!wait) return;
        exchange();
        if (!wait && due) round();
    }
};

// Made-up times in us.  kind 0: the copies inline at the verdict (before OneWorker), 1: the helper, looked at at verdicts only,
// 2: the loop as it is.  Rounds started in `verdicts` windows of the same lengths.
struct Times {
    double now = 0, busy_end = 0, event_at = 0, land_at = 0;
    double copy, event, round, land;
    bool pend = false;
    long rounds = 0;
    bool busy() const { return now < busy_end; }
    bool passed() const { return now >= event_at; }
    bool pending() const { return pend; }
    bool landed() const { return now >= land_at; }
    void submit_copies() { busy_end = now + copy; }
    void release(bool) {}
    void apply() { pend = false; event_at = now + event; }
    void submit_round() { ++rounds; busy_end = now + round; land_at = busy_end + land; pend = true; }
};
long rounds_of(int kind, unsigned seed, int verdicts, double copy, double event) {
    std::mt19937 r(seed);
    Times t;
    t.copy = copy; t.event = event; t.round = 2500; t.land = 3000;
    Tier<Times> tier{t};
    for (int v = 0; v < verdicts; ++v) {
        const double next = t.now + 9000 + (double) (r() % 9000);
        double asked = t.now;
        for (; t.now + 20 < next; t.now += 20) {
            if (kind != 2 || !(tier.job == Job::Copy || t.now - asked >= 500)) continue;
            if (tier.job != Job::Copy) asked = t.now;
            tier.between();
        }
        t.now = next;
        if (kind == 0 && tier.wait) {
            if (t.passed()) tier.wait = false;   // copied and flipped here; the next round starts in the same call
        }
        if (kind == 1) tier.due = false;
        tier.verdict();
        if (kind == 1) tier.due = false;
    }
    return t.rounds;
}

uint8_t byte_of(int e, size_t i) { return (uint8_t) (e * 37 + (i >> 6) * 11 + 1); }
}  // namespace

int main(int argc, char** argv) {
    const double seconds = argc > 1 ? std::atof(argv[1]) : 3.0;
    std::mt19937 rng(11);
    std::vector<uint8_t> ram((size_t) (kExperts - kCard) * kBlob), card((size_t) kCard * kBlob), stage((size_t) kSwaps * kBlob);
    std::vector<int> place(kExperts, -1), slot(kExperts, -1);   // complement_offsets_, host_res
    std::vector<const uint8_t*> over(kExperts, nullptr);        // override_
    for (int e = 0; e < kExperts; ++e) {
        uint8_t* d = e < kCard ? card.data() + (size_t) e * kBlob : ram.data() + (size_t) (e - kCard) * kBlob;
        if (e < kCard) slot[(size_t) e] = e; else place[(size_t) e] = e - kCard;
        for (size_t i = 0; i < kBlob; ++i) d[i] = byte_of(e, i);
    }
    // windows of 9 to 18 ms; the last window's work passes after `event`
    for (double event : {500.0, 3000.0, 6000.0})
        for (double copy : {200.0, 2000.0, 8000.0, 14000.0, 30000.0}) {
            long n[3] = {0, 0, 0};
            for (unsigned seed = 1; seed <= 20; ++seed)
                for (int k = 0; k < 3; ++k) n[k] += rounds_of(k, seed, 1000, copy, event);
            const bool in_time = event + 500 + copy + 40 < 9000;   // the copies always end before the next verdict
            std::printf("rounds in 20000 windows, work passed after %4.1f ms, copies %4.1f ms: inline %ld, helper at verdicts only %ld, now %ld%s\n",
                        event / 1000, copy / 1000, n[0], n[1], n[2], in_time ? " (in time)" : "");
            if (in_time ? n[2] != n[0] : n[2] < n[1]) bad("fewer rounds than before");
        }
    long rounds = 0, beside = 0, requests = 0;
    const auto t0 = std::chrono::steady_clock::now();
    auto worker = std::make_unique<strata::core::OneWorker>();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::duration<double>(seconds)) {
        ++requests;
        if (rng() % 20 == 0) worker = std::make_unique<strata::core::OneWorker>();   // a destructor with or without a thread
        struct Ops {
            std::mt19937& rng;
            std::vector<uint8_t>&ram, &card, &stage;
            std::vector<int>&place, &slot;
            std::vector<const uint8_t*>& over;
            strata::core::OneWorker& worker;
            long& rounds;
            std::vector<Exchange> staged;
            std::vector<std::pair<int, int>> landing;
            bool adapt_ok = true;
            bool busy() const { return worker.busy(); }
            bool passed() { return rng() % 2; }
            bool landed() { return rng() % 2; }
            bool pending() const { return !landing.empty(); }
            void copies() { for (const Exchange& x : staged) std::memcpy(ram.data() + (size_t) place[(size_t) x.in] * kBlob, over[(size_t) x.out], kBlob); }
            void submit_copies() { worker.submit([this] { copies(); }); }
            void release(bool copied) {
                if (!copied) copies();
                for (const Exchange& x : staged) { place[(size_t) x.out] = place[(size_t) x.in]; place[(size_t) x.in] = -1; over[(size_t) x.out] = nullptr; }
                staged.clear();
            }
            void apply() {
                if (!adapt_ok) bad("the round's result is lost");
                for (auto& [i, s] : landing) slot[(size_t) i] = s;
                landing.clear();
            }
            void submit_round() {
                if (!staged.empty()) bad("a round starts before the exchange is joined");
                const int seed = (int) rng();
                adapt_ok = false;
                ++rounds;
                worker.submit([this, seed] { adapt_ok = adapt(seed); });
            }
            bool adapt(int seed) {   // the round: evicted slots to the exchange buffers, then the new experts into the slots
                std::mt19937 r((unsigned) seed);
                std::vector<int> in, out;
                for (int e = 0; e < kExperts; ++e) (slot[(size_t) e] < 0 ? in : out).push_back(e);
                std::shuffle(in.begin(), in.end(), r);
                std::shuffle(out.begin(), out.end(), r);
                for (int q = 0; q < kSwaps; ++q) {
                    const int i = in[(size_t) q], o = out[(size_t) q], s = slot[(size_t) o];
                    uint8_t* b = stage.data() + (size_t) q * kBlob;
                    std::memcpy(b, card.data() + (size_t) s * kBlob, kBlob);
                    over[(size_t) o] = b;
                    staged.push_back({i, o, q});
                    std::memcpy(card.data() + (size_t) s * kBlob, ram.data() + (size_t) place[(size_t) i] * kBlob, kBlob);
                    landing.emplace_back(i, s);
                    slot[(size_t) o] = -1;
                }
                return true;
            }
        } o{rng, ram, card, stage, place, slot, over, *worker, rounds, {}, {}};
        Tier<Ops> tier{o};
        // a window's CPU experts (the loop reads tables a round is writing word by word; here the round runs alone)
        const auto reads = [&] {
            if (tier.job == Job::Adapt) return;
            for (int n = 0; n < 3; ++n) {
                const int e = (int) (rng() % kExperts);
                if (slot[(size_t) e] >= 0) continue;
                const uint8_t* b = place[(size_t) e] >= 0 ? ram.data() + (size_t) place[(size_t) e] * kBlob : over[(size_t) e];
                if (b == nullptr) { bad("an expert is nowhere"); continue; }
                if (tier.job == Job::Copy) ++beside;
                for (size_t i = rng() % 512; i < kBlob; i += 512) if (b[i] != byte_of(e, i)) { bad("another expert's bytes"); break; }
            }
        };
        const int verdicts = (int) (rng() % 60);
        for (int v = 0; v < verdicts; ++v) {
            if (rng() % 3 == 0) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 100));
            for (int k = (int) (rng() % 4); k > 0; --k) { reads(); tier.between(); }
            reads();
            tier.verdict();
        }
        // the end of the request
        worker->wait();
        if (worker->busy()) bad("busy after wait");
        if (tier.wait) o.release(tier.job == Job::Copy);
        if (o.pending()) { o.apply(); o.release(false); }
        for (int e = 0; e < kExperts; ++e) if ((slot[(size_t) e] >= 0) == (place[(size_t) e] >= 0)) bad("an expert is in two places or none");
    }
    std::printf("nano_exchange_stress: %ld requests, %ld rounds, %ld reads beside a copy, %s\n", requests, rounds, beside, g_bad == 0 ? "ok" : "FAILED");
    return g_bad == 0 ? 0 : 1;
}
