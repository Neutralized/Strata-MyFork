// staging_ring against a search over every slot count: the smallest one that holds two layers' missing experts, never past the rule's.
#include "strata/prefill/staging_ring_rule.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(5);
    int bad = 0, cases = 0, capped = 0, below = 0;
    for (int c = 0; c < 20000; ++c) {
        const int64_t layers = 1 + rng() % 12, ne = 8 + rng() % 57, all = layers * ne;
        const int64_t slots = 1 + rng() % (all + 20), base = rng() % (slots + 1);   // the loan's bytes beside the ring, in slots
        const int least = 1 + rng() % 16, rule = 1 + rng() % 96;
        std::vector<int32_t> who((size_t) all), res((size_t) all, -1);
        std::iota(who.begin(), who.end(), 0);
        std::shuffle(who.begin(), who.end(), rng);
        for (int64_t s = 0; s < std::min(slots, all); ++s)
            if (rng() % 20) res[(size_t) who[(size_t) s]] = (int32_t) s;
        const auto first = [&](int s) { return std::max<int64_t>(0, slots - base - s); };
        const auto need = [&](int s) {
            int64_t most = 0;
            for (int64_t l = 0; l < layers; ++l) {
                int64_t miss = 0;
                for (int64_t e = 0; e < ne; ++e) { const int32_t r = res[(size_t) (l * ne + e)]; miss += r < 0 || r >= first(s); }
                most = std::max(most, miss);
            }
            return std::min<int64_t>(rule, 2 * most);
        };
        int want = std::min(least, rule);
        while (need(want) > want) ++want;
        const int got = strata::prefill::staging_ring(res.data(), 0, layers, ne, least, rule, first);
        bad += got != want;
        capped += got == rule;
        below += got < rule;
        ++cases;
    }
    // the live split's first card: 14 layers of 256 experts, all held; 607 slots of other buffers and a rule of 192
    std::vector<int32_t> spread(14 * 256);
    for (size_t i = 0; i < spread.size(); ++i) spread[(i % 14) * 256 + i / 14] = (int32_t) i;   // (every layer has the same share of the cache's tail)
    const int live = strata::prefill::staging_ring(spread.data(), 0, 14, 256, 32, 192, [](int s) { return (int64_t) 3584 - 607 - s; });
    std::printf("%s: %d cases, %d different from the search (%d at the rule's count, %d below it); the first card's loan: %d slots for a rule of 192\n",
                bad ? "FAIL" : "PASS", cases, bad, capped, below, live);
    return bad != 0 || capped == 0 || below == 0;
}
