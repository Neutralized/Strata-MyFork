// src/spec/suffix_drafter.cpp - see include/strata/spec/suffix_drafter.hpp.
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstring>

namespace strata::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)) {
    size_t cap = 1;
    while (cap < capacity_tokens * 2) cap <<= 1;          // load factor <= 0.5 at the nominal capacity
    table_.assign(cap, Slot{});
    mask_ = cap - 1;
    hist_.reserve(capacity_tokens);
}

void SuffixDrafter::reset() {
    hist_.clear();
    if (++round_ == 0) {                                    // the numbers are used up: clear once and start again
        std::fill(table_.begin(), table_.end(), Slot{});
        round_ = 1;
    }
    last_match_ = 0;
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table_[i];
        if (s.round != round_) {
            if (!insert) return nullptr;
            s = Slot{};
            s.key = key;
            s.round = round_;
            return &s;
        }
        if (s.key == key) return &s;
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    const size_t first = hist_.size();
    hist_.insert(hist_.end(), tokens, tokens + n);
    index_from(first);
}

void SuffixDrafter::append(const int64_t* tokens, size_t n) {
    const size_t first = hist_.size();
    hist_.resize(first + n);
    for (size_t i = 0; i < n; ++i) hist_[first + i] = (int32_t) tokens[i];
    index_from(first);
}

void SuffixDrafter::index_from(size_t first) {
    // the slots lie anywhere in the table: each is asked for kAhead tokens before it is written
    constexpr size_t kAhead = 16;
    uint64_t keys[kAhead];
    const size_t end_all = hist_.size();
    size_t made = std::max<size_t>(first, 2);
    for (size_t end = made; end < end_all; ++end) {
        for (; made < end_all && made < end + kAhead; ++made) {
            keys[made % kAhead] = key_at(made);
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(&table_[keys[made % kAhead] & mask_], 1);
#endif
        }
        Slot* s = find_slot(keys[end % kAhead], true);
        if (s == nullptr) continue;
        for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
        s->pos[0] = (uint32_t) end;
        if (s->n < WAYS) ++s->n;
    }
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    const Slot* s = find_slot(key_at(cur), false);
    if (s == nullptr) return 0;
    size_t best_end = 0;
    int best_len = 0;
    for (int w = 0; w < s->n; ++w) {
        const size_t p = s->pos[w];
        if (p >= cur) continue;                             // the current suffix itself
        const int most = (int) std::min<size_t>((size_t) max_match_, p + 1);
        const int32_t *a = hist_.data() + p, *b = hist_.data() + cur;   // compared backwards, eight at a time first
        int len = 0;
        while (len + 8 <= most && std::memcmp(a - len - 7, b - len - 7, 8 * sizeof(int32_t)) == 0) len += 8;
        while (len < most && a[-len] == b[-len]) ++len;
        if (len > best_len) { best_len = len; best_end = p; }   // most recent first, so ties keep the newer
    }
    if (best_len < min_match_) return 0;
    last_match_ = best_len;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    if (n_extra <= 0) return propose(max_k, out);
    // the index holds the history's trigrams only: appended without indexing, the extra tokens just form the suffix
    const size_t n0 = hist_.size();
    hist_.insert(hist_.end(), extra, extra + n_extra);
    const int k = propose(max_k, out);
    hist_.resize(n0);
    return k;
}

}  // namespace strata::spec
