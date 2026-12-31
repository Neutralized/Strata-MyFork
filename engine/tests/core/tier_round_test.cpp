// tests/core/tier_round_test.cpp - the adaptive tier's round: scan::swap_pays against the tier's own choice of swaps (a layer's missing
// experts by falling use, its resident ones by rising use, pair by pair), and the length of nap_us, the wait between two looks at the
// window's fence.  CPU only.
#include "strata/core/host_scan.hpp"
#include "strata/platform/nap.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <thread>
#include <utility>
#include <vector>

namespace {
// the tier's rule in full (generate.cpp, adapt): how many swaps a layer gives
int swaps_of(const float* u, const int32_t* r, int n, float enough, float gain) {
    std::vector<std::pair<float, int>> cand, vict;
    for (int e = 0; e < n; ++e) {
        if (r[e] < 0) { if (u[e] >= enough) cand.emplace_back(u[e], e); }
        else vict.emplace_back(u[e], e);
    }
    std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
    std::sort(vict.begin(), vict.end(), [](auto& a, auto& b) { return a.first < b.first; });
    int k = 0;
    for (size_t i = 0; i < std::min(cand.size(), vict.size()) && !(cand[i].first < vict[i].first + gain); ++i) ++k;
    return k;
}
double us_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count(); }
}  // namespace

int main() {
    std::mt19937_64 rng(3);
    int bad = 0, pays = 0, cases = 0, control = 0;
    for (const int n : {1, 7, 8, 9, 63, 64, 65, 255, 256, 512}) {
        for (int rep = 0; rep < 20000; ++rep) {
            std::vector<float> u((size_t) n);
            std::vector<int32_t> r((size_t) n);
            const int held = (int) (rng() % 5);   // none, all, or a part of the experts in VRAM
            const float top = (float) (1 + rng() % 12);
            for (int e = 0; e < n; ++e) {
                u[(size_t) e] = rng() % 4 == 0 ? (float) (rng() % 8) : top * (float) (rng() % 1024) / 1024.0f;   // (whole numbers: the rule's borders)
                r[(size_t) e] = held == 0 ? -1 : held == 1 ? (int32_t) e : rng() % 100 < (held == 2 ? 97u : 50u) ? (int32_t) (rng() % 9000) : -1 - (int32_t) (rng() % 2);
            }
            const float gain = rep % 3 == 0 ? 0.0f : rep % 3 == 1 ? 1.0f : 2.5f;
            const bool want = swaps_of(u.data(), r.data(), n, 2.0f, gain) > 0;
            const bool got = strata::core::scan::swap_pays(u.data(), r.data(), n, 2.0f, gain);
            bad += got != want; pays += want; ++cases;
            control += strata::core::scan::swap_pays(u.data(), r.data(), n, 2.0f, gain + 0.5f) != want;   // (another gain must be seen)
        }
    }
    std::printf("swap_pays: %d cases, %d with a swap, %d wrong (control with another gain: %d)\n", cases, pays, bad, control);
    if (control == 0 || pays == 0 || pays == cases) { std::printf("the cases do not test the rule\n"); ++bad; }
    for (const auto& [layers, n] : {std::pair<int, int>{40, 256}, {48, 512}}) {   // a round without a swap: every layer is looked at
        std::vector<float> u((size_t) (layers * n), 3.0f);
        std::vector<int32_t> r((size_t) (layers * n), 5);
        for (int i = 0; i < layers * n; i += 7) { r[(size_t) i] = -1; u[(size_t) i] = 1.5f; }
        int hits = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 2000; ++rep)
            for (int l = 0; l < layers; ++l) hits += strata::core::scan::swap_pays(u.data() + l * n, r.data() + l * n, n, 2.0f, 1.0f);
        const double a = us_since(t0) / 2000;
        const auto t1 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 200; ++rep)
            for (int l = 0; l < layers; ++l) hits += swaps_of(u.data() + l * n, r.data() + l * n, n, 2.0f, 1.0f);
        std::printf("%d layers of %d: %.2f us a round, the whole choice %.1f us (%d)\n", layers, n, a, us_since(t1) / 200, hits);
    }
    double nap = 0, longest = 0, plain = 0;
    for (int i = 0; i < 100; ++i) {
        auto t = std::chrono::steady_clock::now();
        strata::platform::nap_us(500);
        const double d = us_since(t);
        nap += d / 100; longest = std::max(longest, d);
        t = std::chrono::steady_clock::now();
        std::this_thread::sleep_for(std::chrono::microseconds(500));
        plain += us_since(t) / 100;
        if (d < 490) { std::printf("nap_us(500) ended after %.0f us\n", d); ++bad; }
    }
    std::printf("nap_us(500): %.0f us on average, %.0f at most; sleep_for(500 us): %.0f us\n", nap, longest, plain);
    std::printf("tier_round_test: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad != 0;
}
