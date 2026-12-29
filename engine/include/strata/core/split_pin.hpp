// Strata - which experts of the pageable RAM copy a layer split page-locks for its last card (STRATA_SPLIT_PIN_LAST_GIB), and
// how the copy is laid out for it.  Host code only: tests/nano/nano_split_pin_test.cpp runs it without a card.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr uint64_t kSplitPinNone = ~uint64_t{0};   ///< the offset of an expert that is not in the copy

/// The order in which the copy's experts of layers [lb, le) are page-locked, as indices into `offsets`.  First the experts the prompt
/// path's lent slots hold (`lend_regions`, highest slot first, as the slots are lent): every prompt that lends a slot copies
/// its expert back afterwards, so they are the only ones certain to cross the link.  Then the experts no GPU holds
/// (`gpu_less`), hottest first by `rank`, the unranked ones in layer order.  Experts outside the copy are passed over.
/// `lent`: how many at the front come from the lent slots.
inline std::vector<size_t> split_pin_order(int64_t n_expert, int64_t lb, int64_t le, const std::vector<uint64_t>& offsets,
                                           const std::vector<uint8_t>& gpu_less,
                                           const std::vector<std::vector<std::pair<int32_t, int32_t>>>& lend_regions,
                                           const std::vector<std::pair<int32_t, int32_t>>* rank, size_t& lent) {
    std::vector<size_t> head;
    std::vector<uint8_t> in_head(offsets.size(), 0);
    auto take = [&](int64_t l, int64_t e, bool any) {
        if (l < lb || l >= le || e < 0 || e >= n_expert) return;
        const size_t i = (size_t) l * (size_t) n_expert + (size_t) e;
        if (i >= offsets.size() || offsets[i] == kSplitPinNone || in_head[i] || !(any || gpu_less[i])) return;
        in_head[i] = 1;
        head.push_back(i);
    };
    for (const auto& region : lend_regions)
        for (const auto& pr : region) take(pr.first, pr.second, true);
    lent = head.size();
    if (rank != nullptr)
        for (const auto& pr : *rank) take(pr.first, pr.second, false);
    for (int64_t l = lb; l < le; ++l)
        for (int64_t e = 0; e < n_expert; ++e) take(l, e, false);
    return head;
}

// STRATA_SPLIT_PIN_LAST_GIB: the copy laid out again.  The blobs `head` names (indices into `offsets`, each in the copy, in that
// order) are packed at its start in slices of at most `slice` bytes that no blob crosses, each starting on an `align` boundary:
// first the PLANNED slices, while their bytes stay within `cap` (each slice rounded up to whole 4 KiB pages: the slices together
// stay within `cap`), then SPARE slices with the rest of `head`, which take the budget of a planned slice that is not registered
// (split_pin_register).  Every other blob of the copy follows in its old order from the next boundary.  The slices' [start,
// end) go to `slices`, the planned ones first (`planned` of them); returns the copy's new size.  Only the offsets move: the
// blobs, their count and the bytes per layer are those of the old plan (plus at most `align` per slice of padding).
inline uint64_t split_pin_relayout(int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes, std::vector<uint64_t>& offsets,
                                   const std::vector<size_t>& head, uint64_t cap, uint64_t slice, uint64_t align,
                                   std::vector<std::pair<uint64_t, uint64_t>>& slices, size_t& planned) {
    const uint64_t none = kSplitPinNone;
    auto up = [&](uint64_t x) { return (x + align - 1) / align * align; };
    std::vector<uint64_t> next(offsets.size(), none);
    // `spent`: the planned slices' bytes plus one 4 KiB page per slice, the most its registration rounds up
    constexpr uint64_t kPage = 4096;
    uint64_t at = 0, s0 = 0, spent = kPage;
    auto place = [&](bool capped) {
        for (const size_t i : head) {
            if (i >= offsets.size() || offsets[i] == none || next[i] != none) continue;
            const uint64_t b = layer_blob_bytes[i / (size_t) n_expert];
            if (b == 0 || b > slice) continue;
            const bool new_slice = at > s0 && at + b - s0 > slice;   // the slice is full: the next one starts on a boundary
            const uint64_t need = b + (new_slice ? kPage : 0);
            if (capped && (spent > cap || need > cap - spent)) continue;
            if (new_slice) {
                slices.emplace_back(s0, at);
                at = s0 = up(at);
            }
            next[i] = at;
            at += b;
            spent += need;
        }
        if (at > s0) {
            slices.emplace_back(s0, at);
            at = s0 = up(at);
        }
    };
    place(true);
    planned = slices.size();
    place(false);   // the spares: the rest of the head, colder first-come
    std::vector<size_t> rest;
    for (size_t i = 0; i < offsets.size(); ++i)
        if (offsets[i] != none && next[i] == none) rest.push_back(i);
    std::sort(rest.begin(), rest.end(), [&](size_t a, size_t b) { return offsets[a] < offsets[b]; });
    at = up(at);
    for (const size_t i : rest) {
        next[i] = at;
        at += layer_blob_bytes[i / (size_t) n_expert];
    }
    offsets.swap(next);
    return at;
}

// STRATA_SPLIT_PIN_LAST_GIB: which slices to register, in order, each rounded up to whole 4 KiB pages, while the registered total
// stays within `cap`.  try_one(k, bytes) registers slice k: 0 done, 1 refused by #3431's alias check (skipped: the next slice takes
// its budget), 2 refused otherwise (the end).  Returns the registered slices in order; `skipped` and `stopped` say what happened.
template <class Try>
std::vector<size_t> split_pin_register(const std::vector<std::pair<uint64_t, uint64_t>>& slices, uint64_t cap, Try try_one,
                                       size_t& skipped, bool& stopped, uint64_t& used) {
    std::vector<size_t> reg;
    skipped = 0;
    stopped = false;
    used = 0;
    for (size_t k = 0; k < slices.size(); ++k) {
        const uint64_t len = (slices[k].second - slices[k].first + 4095) / 4096 * 4096;
        if (len > cap - used) break;   // the budget is full
        const int r = try_one(k, len);
        if (r == 0) {
            reg.push_back(k);
            used += len;
        } else if (r == 1) {
            ++skipped;
        } else {
            stopped = true;
            break;
        }
    }
    return reg;
}

// STRATA_SPLIT_PIN_LAST_GIB: the registered slice [start[k], end[k]) that holds all of [off, off + len), or -1 (a skipped slice,
// a blob outside every slice)
inline int64_t split_pin_slice_of(const std::vector<uint64_t>& start, const std::vector<uint64_t>& end, uint64_t off, uint64_t len) {
    const auto it = std::upper_bound(start.begin(), start.end(), off);
    if (it == start.begin()) return -1;
    const size_t k = (size_t) (it - start.begin()) - 1;
    return off + len <= end[k] ? (int64_t) k : -1;
}

/// How many of the first `n` experts of `head` lie in a registered slice (`reg`: indices into `slices`); `offsets` after the relayout
inline size_t split_pin_registered(const std::vector<size_t>& head, size_t n, const std::vector<uint64_t>& offsets,
                                   const std::vector<std::pair<uint64_t, uint64_t>>& slices, const std::vector<size_t>& reg) {
    size_t in = 0;
    for (size_t h = 0; h < n && h < head.size(); ++h)
        for (const size_t k : reg)
            if (offsets[head[h]] >= slices[k].first && offsets[head[h]] < slices[k].second) { ++in; break; }   // no blob crosses a slice
    return in;
}

}  // namespace strata::core
