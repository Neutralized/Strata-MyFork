// tests/nano/nano_split_pin_test.cpp - which experts of the RAM copy are page-locked for the last card (split_pin.hpp): the order, the
// cap, a lend region larger than the cap, skipped slices, no lend region.  Needs no card:
//   g++ -std=c++20 -O2 -Iinclude tests/nano/nano_split_pin_test.cpp -o nano_split_pin_test   (from engine/)
#include "strata/core/split_pin.hpp"

#include <cstdio>
#include <set>

namespace {
using namespace strata::core;
using Pairs = std::vector<std::pair<int32_t, int32_t>>;
int g_bad = 0;
void check(bool ok, const char* what) {
    if (!ok) { ++g_bad; std::printf("FAILED: %s\n", what); }
}

constexpr uint64_t kSlice = 512ull << 20, kAlign = 64ull << 10, kGiB = 1ull << 30;

// A split of `layers` layers from `lb` on the last card, `held` of each layer's experts on a card, and a copy with every other one and
// the lend regions: what pin_cache_complement has when it asks for the order.
struct Copy {
    int64_t n_expert = 0, lb = 0, le = 0;
    std::vector<uint64_t> blob, offsets;
    std::vector<uint8_t> gpu_less;
    std::vector<Pairs> regions;
    Pairs rank;
    uint64_t bytes = 0;
    size_t at(int64_t l, int64_t e) const { return (size_t) (l * n_expert + e); }
    void add(int64_t l, int64_t e) {
        offsets[at(l, e)] = bytes;
        bytes += blob[(size_t) l];
    }
};
// Experts 0 .. held - 1 of a layer are cached; the last `lent` cached ones of every stage, highest expert first, are its lend region.
Copy make(int64_t layers, int64_t n_expert, int64_t lb, uint64_t blob, int64_t held, int64_t lent0, int64_t lent1) {
    Copy c;
    c.n_expert = n_expert; c.lb = lb; c.le = layers;
    c.blob.assign((size_t) layers, blob);
    c.offsets.assign((size_t) (layers * n_expert), kSplitPinNone);
    c.gpu_less.assign(c.offsets.size(), 0);
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t e = held; e < n_expert; ++e) { c.add(l, e); c.gpu_less[c.at(l, e)] = 1; }
    auto region = [&](int64_t a, int64_t b, int64_t n) {
        Pairs r;
        for (int64_t e = held - 1; e >= 0; --e)
            for (int64_t l = a; l < b && (int64_t) r.size() < n; ++l) r.emplace_back((int32_t) l, (int32_t) e);
        for (const auto& p : r) c.add(p.first, p.second);
        if (!r.empty()) c.regions.push_back(std::move(r));
    };
    region(0, lb, lent0);
    region(lb, layers, lent1);
    for (int64_t e = 0; e + 1 < n_expert; ++e)   // the profile: by expert number, backwards over the layers; the last expert is unranked
        for (int64_t l = layers - 1; l >= 0; --l) c.rank.emplace_back((int32_t) l, (int32_t) e);
    return c;
}
std::vector<size_t> order(const Copy& c, size_t& lent) {
    return split_pin_order(c.n_expert, c.lb, c.le, c.offsets, c.gpu_less, c.regions, &c.rank, lent);
}

// The laid out copy: every expert of the old one in it once, nothing overlaps, no blob crosses a slice, the slices on their boundary.
void check_layout(const Copy& c, const std::vector<uint64_t>& now, uint64_t bytes, const std::vector<std::pair<uint64_t, uint64_t>>& slices) {
    std::set<std::pair<uint64_t, uint64_t>> used;
    for (size_t i = 0; i < now.size(); ++i) {
        check((now[i] == kSplitPinNone) == (c.offsets[i] == kSplitPinNone), "the layout gained or lost an expert");
        if (now[i] == kSplitPinNone) continue;
        const uint64_t b = c.blob[i / (size_t) c.n_expert];
        check(now[i] + b <= bytes, "an expert lies behind the copy's end");
        used.emplace(now[i], now[i] + b);
        for (const auto& s : slices)
            check(now[i] + b <= s.first || now[i] >= s.second || (now[i] >= s.first && now[i] + b <= s.second), "an expert crosses a slice");
    }
    uint64_t end = 0;
    for (const auto& u : used) { check(u.first >= end, "two experts overlap"); end = u.second; }
    for (const auto& s : slices) check(s.first % kAlign == 0 && s.second - s.first <= kSlice, "a slice off its boundary or too long");
}

struct Pinned { std::vector<uint64_t> offsets; std::vector<std::pair<uint64_t, uint64_t>> slices; std::vector<size_t> reg; size_t planned = 0, skipped = 0; uint64_t used = 0; };
// The engine's two steps; `refuse`: a slice the alias check refuses.
Pinned pin(const Copy& c, const std::vector<size_t>& head, uint64_t cap, size_t refuse = ~size_t{0}) {
    Pinned p;
    p.offsets = c.offsets;
    const uint64_t bytes = split_pin_relayout(c.n_expert, c.blob, p.offsets, head, cap, kSlice, kAlign, p.slices, p.planned);
    check_layout(c, p.offsets, bytes, p.slices);
    bool stopped = false;
    p.reg = split_pin_register(p.slices, cap, [&](size_t k, uint64_t) { return k == refuse ? 1 : 0; }, p.skipped, stopped, p.used);
    check(p.used <= cap && !stopped, "more page-locked than the cap");
    uint64_t sum = 0;
    for (const size_t k : p.reg) sum += (p.slices[k].second - p.slices[k].first + 4095) / 4096 * 4096;
    check(sum == p.used, "the page-locked bytes are not the slices' whole pages");
    return p;
}
size_t in_pages(const Pinned& p, const std::vector<size_t>& head, size_t n) { return split_pin_registered(head, n, p.offsets, p.slices, p.reg); }

void test_order() {
    // 4 layers of 6 experts, the last card from layer 2, experts 0-2 of a layer cached; the cards lend 2 and 3 slots
    const Copy c = make(4, 6, 2, 10, 3, 2, 3);
    size_t lent = 0;
    const std::vector<size_t> want = {c.at(2, 2), c.at(3, 2), c.at(2, 1),    // the last card's lent slots as they are lent
                                      c.at(3, 3), c.at(2, 3), c.at(3, 4), c.at(2, 4),   // no card holds them: by the profile
                                      c.at(2, 5), c.at(3, 5)};               // and the unranked ones in layer order
    check(order(c, lent) == want && lent == 3, "the order: the last card's lent slots, the profile, the unranked");
    // a lent expert that did not fit into the copy is passed over
    Copy d = c;
    d.offsets[d.at(3, 2)] = kSplitPinNone;
    const std::vector<size_t> less = order(d, lent);
    check(lent == 2 && less.size() == want.size() - 1 && less[0] == d.at(2, 2) && less[1] == d.at(2, 1), "an expert outside the copy");
    // no profile
    const std::vector<size_t> plain = split_pin_order(c.n_expert, c.lb, c.le, c.offsets, c.gpu_less, c.regions, nullptr, lent);
    check(lent == 3 && plain.size() == want.size() && plain[3] == c.at(2, 3) && plain[4] == c.at(2, 4), "without a profile: layer order");
}

void test_no_region() {
    // no lent slots (and the decode share, which passes none): the experts no card holds, as before
    Copy c = make(4, 6, 2, 10, 3, 0, 0);
    size_t lent = 7;
    const std::vector<size_t> want = {c.at(3, 3), c.at(2, 3), c.at(3, 4), c.at(2, 4), c.at(2, 5), c.at(3, 5)};
    check(order(c, lent) == want && lent == 0, "no lend region");
    // only the first card lends
    c = make(4, 6, 2, 10, 3, 2, 0);
    check(order(c, lent) == want && lent == 0, "only the first card lends");
    // one card: the caller asks for no layers
    c.lb = c.le = 0;
    check(order(c, lent).empty() && lent == 0, "no layers asked for");
}

void test_cap() {
    // the sizes of a real start: 40 layers of 512 experts of 3,342,336 bytes, the last card from 14; regions of several sizes
    const uint64_t blob = 3342336, cap = 12 * kGiB;
    size_t total = 0;
    for (const int64_t lent1 : {0, 290, 861, 1394}) {
        const Copy c = make(40, 512, 14, blob, 100, 607, lent1);
        size_t lent = 0;
        const std::vector<size_t> head = order(c, lent);
        const Pinned p = pin(c, head, cap);
        const size_t n = in_pages(p, head, head.size());
        check(p.skipped == 0 && p.reg.size() == p.planned, "a planned slice was not registered");
        check(lent == (size_t) lent1 && in_pages(p, head, lent) == lent, "a lent slot's copy is not page-locked");
        check(cap - n * blob < 2 * blob, "the cap is not used up");
        if (total == 0) total = n;
        check(n == total, "the number of page-locked experts depends on the lend region");
        for (size_t h = 0; h < n; ++h) check(in_pages(p, {head[h]}, 1) == 1, "the page-locked experts are not the first of the order");
        // the first slice refused: its experts stay pageable, a spare slice takes its budget, never more than the cap
        const Pinned q = pin(c, head, cap, 0);
        const size_t first = (size_t) (kSlice / blob);
        check(q.skipped == 1 && q.reg.size() == p.reg.size() && q.reg.front() == 1 && q.reg.back() >= q.planned, "no spare for a skipped slice");
        check(in_pages(q, head, lent) == lent - std::min(lent, first), "the count includes the skipped slice");
    }
}

void test_region_over_cap() {
    // more lent slots than the cap holds: the highest slots are page-locked, nothing else
    const uint64_t blob = 3342336;
    const Copy c = make(40, 512, 14, blob, 100, 607, 861);
    size_t lent = 0;
    const std::vector<size_t> head = order(c, lent);
    const Pinned p = pin(c, head, kGiB);
    const size_t n = in_pages(p, head, head.size());
    check(n > 0 && n < lent && in_pages(p, head, n) == n, "a region larger than the cap");
    // a cap below one expert: nothing
    const Pinned q = pin(c, head, blob / 2);
    check(q.reg.empty() && q.planned == 0 && in_pages(q, head, head.size()) == 0, "a cap smaller than an expert");
}
}  // namespace

int main() {
    test_order();
    test_no_region();
    test_cap();
    test_region_over_cap();
    std::printf(g_bad == 0 ? "nano_split_pin_test: ok\n" : "nano_split_pin_test: %d FAILED\n", g_bad);
    return g_bad == 0 ? 0 : 1;
}
