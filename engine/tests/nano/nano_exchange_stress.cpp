// tests/nano/nano_exchange_stress.cpp - the exchange's copies beside the decode loop (generate.cpp pl_apply / pl_release over
// OneWorker), on a small model of the resident RAM copy: the "windows" read every expert the card does not hold from where the
// tables say it lies while the worker moves evicted blobs, and every byte read must be that expert's.  The join is taken at
// random places, as the loop's end and its error exits do.  Run it under the thread sanitizer too.  Needs no card:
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
    long rounds = 0, beside = 0, requests = 0;
    const auto t0 = std::chrono::steady_clock::now();
    auto worker = std::make_unique<strata::core::OneWorker>();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::duration<double>(seconds)) {
        ++requests;
        if (rng() % 20 == 0) worker = std::make_unique<strata::core::OneWorker>();   // a destructor with or without a thread
        std::vector<Exchange> staged;
        std::vector<std::pair<int, int>> pending;
        enum class Job { None, Adapt, Copy } job = Job::None;
        bool exch_wait = false, adapt_ok = false;
        int usage = 0;
        auto copies = [&] { for (const Exchange& x : staged) std::memcpy(ram.data() + (size_t) place[(size_t) x.in] * kBlob, over[(size_t) x.out], kBlob); };
        auto release = [&](bool copied) {
            if (!copied) copies();
            for (const Exchange& x : staged) { place[(size_t) x.out] = place[(size_t) x.in]; place[(size_t) x.in] = -1; over[(size_t) x.out] = nullptr; }
            staged.clear();
            exch_wait = false;
        };
        auto adapt = [&](int seed) {   // the round: evicted slots to the exchange buffers, then the new experts into the slots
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
                pending.emplace_back(i, s);
                slot[(size_t) o] = -1;
            }
            return true;
        };
        const int verdicts = (int) (rng() % 60);
        for (int v = 0; v < verdicts; ++v) {
            if (rng() % 3 == 0) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 100));
            if (job != Job::Adapt)   // (the loop reads tables the round is writing word by word; here the round runs alone)
                for (int n = 0; n < 6; ++n) {   // a window's CPU experts
                    const int e = (int) (rng() % kExperts);
                    if (slot[(size_t) e] >= 0) continue;
                    const uint8_t* b = place[(size_t) e] >= 0 ? ram.data() + (size_t) place[(size_t) e] * kBlob : over[(size_t) e];
                    if (b == nullptr) { bad("an expert is nowhere"); continue; }
                    if (job == Job::Copy) ++beside;
                    for (size_t i = rng() % 512; i < kBlob; i += 512) if (b[i] != byte_of(e, i)) { bad("another expert's bytes"); break; }
                }
            if (job == Job::Adapt) {
                if (worker->busy()) continue;
                job = Job::None;
                if (!adapt_ok) bad("the round's result is lost");
            }
            if (exch_wait) {
                if (job == Job::Copy) {
                    if (worker->busy()) continue;
                    job = Job::None;
                    release(true);
                } else if (rng() % 2) {
                    job = Job::Copy;
                    worker->submit([&] { copies(); });
                }
            } else if (!pending.empty() && rng() % 2) {
                for (auto& [i, s] : pending) slot[(size_t) i] = s;
                pending.clear();
                exch_wait = true;
            }
            if (pending.empty() && !exch_wait) {
                usage = (int) rng();
                adapt_ok = false;
                job = Job::Adapt;
                ++rounds;
                worker->submit([&] { adapt_ok = adapt(usage); });
            }
        }
        // the end of the request
        worker->wait();
        if (worker->busy()) bad("busy after wait");
        if (exch_wait) release(job == Job::Copy);
        if (!pending.empty()) { for (auto& [i, s] : pending) slot[(size_t) i] = s; pending.clear(); release(false); }
        for (int e = 0; e < kExperts; ++e) if ((slot[(size_t) e] >= 0) == (place[(size_t) e] >= 0)) bad("an expert is in two places or none");
    }
    std::printf("nano_exchange_stress: %ld requests, %ld rounds, %ld reads beside a copy, %s\n", requests, rounds, beside, g_bad == 0 ? "ok" : "FAILED");
    return g_bad == 0 ? 0 : 1;
}
