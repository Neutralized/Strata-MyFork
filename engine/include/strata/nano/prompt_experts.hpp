// include/strata/nano/prompt_experts.hpp - the decisions of a prompt's expert streaming that need no card (NanoPf in
// prefill.cpp): which blob is copied next, which groups run in which launch.  Tested by tests/nano/nano_host_parity.cpp.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::nano {

/// Queues the copies of n_ring blobs that host threads prepare (in their order: the ring's buffers are reused in it) and of n_pinned
/// blobs that can go at any time.  A prepared blob goes as soon as it is there; while the next one is not, a pinned one goes, but only
/// with `room` (few copies in flight): a long queue of pinned copies would hold the ring's buffers, and with them the host threads.
///   ready(j): blob j is prepared.  ring(j) queues it (waits for it if it must), pinned(i) the i-th pinned one; false ends everything.
///   idle(): nothing to do now.
template <class Ready, class Room, class Ring, class Pinned, class Idle>
bool copy_ready_first(int n_ring, int n_pinned, Ready&& ready, Room&& room, Ring&& ring, Pinned&& pinned, Idle&& idle) {
    int j = 0, i = 0;
    while (j < n_ring) {
        if (i == n_pinned || ready(j)) {
            if (!ring(j++)) return false;
        } else if (room()) {
            if (!pinned(i++)) return false;
        } else {
            idle();
        }
    }
    while (i < n_pinned)
        if (!pinned(i++)) return false;
    return true;
}

/// A layer's group tables: groups of at most 8 entries of one expert each.  gptr as nano_mxfp4_grouped reads it; tok / dst per entry (its
/// token, its row of the results).
struct PromptGroups {
    unsigned long long* gptr;
    int32_t *gstart, *tok, *dst;
};
/// Fills them: first the experts whose blob is on the card already, which need not wait for anything (`landed`: those staged by an
/// earlier call are there too, no look-ahead is running), then round 0's others, then every later round's.
///   used: the experts with entries, ascending; kind: 1 VRAM cache, 2 staged earlier, 3 streamed in round rnd[e], 4 the CPU's;
///   off / order: e's entries are order[off[e] .. off[e + 1]), entry = token * topk + rank; blob[e]: its device address
/// first[r] = round r's first group (first[n_rounds]: all groups); the groups in front of round 0 are [0, first[0]).  Returns the number of
/// entries.
inline int32_t group_prompt_experts(const std::vector<int32_t>& used, const int8_t* kind, const int32_t* rnd, const int32_t* off,
                                    const int32_t* order, const uint8_t* const* blob, int n_rounds, bool landed, int topk,
                                    const PromptGroups& t, std::vector<int32_t>& first) {
    int32_t g = 0, n = 0;
    first.assign((size_t) n_rounds + 1, 0);
    for (int r = -1; r < n_rounds; ++r) {
        if (r >= 0) first[(size_t) r] = g;
        for (const int32_t e : used) {
            const int8_t k = kind[e];
            if (k == 4) continue;
            const int at = k == 3 ? rnd[e] : k == 1 || landed ? -1 : 0;
            if (at != r) continue;
            for (int32_t a = off[e]; a < off[e + 1]; a += 8) {
                t.gptr[g] = (unsigned long long) (uintptr_t) blob[e];
                t.gstart[g++] = n;
                for (int32_t q = a; q < std::min(a + 8, off[e + 1]); ++q, ++n) {
                    t.tok[n] = order[q] / topk;
                    t.dst[n] = order[q];
                }
            }
        }
    }
    first[(size_t) n_rounds] = g;
    t.gstart[g] = n;
    return n;
}

/// The batches these groups run in, each up then down: at most `rows` entries, the rows of the buffer between the two products, and an
/// expert's groups stay together (rows >= the most entries of one expert).  Batch b holds the groups [cut[b], cut[b + 1]); those in front of
/// round 0 are batches [0, of[0]), round r's [of[r], of[r + 1]).
inline void batch_prompt_groups(const unsigned long long* gptr, const int32_t* gstart, const std::vector<int32_t>& first, int64_t rows,
                                std::vector<int32_t>& cut, std::vector<int32_t>& of) {
    cut.clear();
    of.clear();
    int32_t g = 0;
    for (const int32_t end : first) {
        while (g < end) {
            cut.push_back(g);
            const int32_t e0 = gstart[g];
            int32_t next = g;
            do {   // one expert more
                int32_t run = next + 1;
                while (run < end && gptr[run] == gptr[next]) ++run;
                if (next > g && gstart[run] - e0 > rows) break;
                next = run;
            } while (next < end);
            g = next;
        }
        of.push_back((int32_t) cut.size());
    }
    cut.push_back(g);
}

}  // namespace strata::nano
