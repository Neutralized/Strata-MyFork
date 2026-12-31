// The staging slots a loan's streamed walk needs (chunks from the stream floor up).  Host code only: tests/prefill/staging_ring_rule_test.cpp.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::prefill {

/// Twice the most experts that one of the layers [lo, hi) misses once the loan with these slots has taken the tail of the card's expert cache: one
/// layer's experts are read while the next one's arrive.  At least `least`, at most `rule`.  `host_res`: the cache slot of each (layer, expert),
/// negative where the cache does not hold it; `first_lent(s)`: the cache's first lent slot with s staging slots.  More staging slots lend more, so a
/// layer misses no fewer: the count only climbs, to the smallest one that is enough.
template <class FirstLent>
int staging_ring(const int32_t* host_res, int64_t lo, int64_t hi, int64_t n_expert, int least, int rule, FirstLent&& first_lent) {
    for (int s = std::min(least, rule);;) {
        const int64_t first = first_lent(s);
        int64_t most = 0;
        for (int64_t l = lo; l < hi; ++l) {
            int64_t held = 0;
            for (int64_t e = 0; e < n_expert; ++e) {
                const int32_t slot = host_res[l * n_expert + e];
                held += slot >= 0 && slot < first;
            }
            most = std::max(most, n_expert - held);
        }
        const int want = (int) std::min<int64_t>(rule, 2 * most);
        if (want <= s) return s;
        s = want;
    }
}

}  // namespace strata::prefill
