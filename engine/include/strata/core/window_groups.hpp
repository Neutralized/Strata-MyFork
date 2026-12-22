// strata/core/window_groups.hpp - the entries of a verify window's layer (tokens x top-k expert ids) by expert.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::core {

/// "Met already in this round?" per expert, without clearing a table per round.
struct SeenExperts {
    std::vector<uint32_t> gen;   ///< per expert: the round it was last met in
    std::vector<int16_t> at;     ///< its place in that round
    uint32_t now = 0;

    /// A new round: every expert is unmet again.
    void start(size_t n_expert) {
        if (gen.size() != n_expert) { gen.assign(n_expert, 0); at.assign(n_expert, 0); now = 0; }
        if (++now == 0) { std::fill(gen.begin(), gen.end(), 0u); now = 1; }
    }
    /// Expert `e`'s place: `next` when it is met for the first time.
    int meet(size_t e, int next) {
        if (gen[e] == now) return at[e];
        gen[e] = now;
        at[e] = (int16_t) next;
        return next;
    }
};

/// Groups ids[n] (n <= INT16_MAX): distinct[q] is expert q's first entry, in order of appearance; next_of[i] the next entry
/// of i's expert (-1: the last); q_of[i] its q.  Ids outside [0, n_expert) are grouped too.  `last` is room for n.
/// Returns how many experts there are.
inline int group_entries(const int32_t* ids, int64_t n, int64_t n_expert, SeenExperts& seen, int64_t* distinct,
                         int16_t* next_of, int16_t* q_of, int16_t* last) {
    int nd = 0;
    seen.start((size_t) n_expert);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        int q = 0;
        if (e >= 0 && e < n_expert) q = seen.meet((size_t) e, nd);
        else while (q < nd && ids[distinct[q]] != e) ++q;
        next_of[i] = -1;
        q_of[i] = (int16_t) q;
        if (q < nd) next_of[last[q]] = (int16_t) i;
        else distinct[nd++] = i;
        last[q] = (int16_t) i;
    }
    return nd;
}

}  // namespace strata::core
