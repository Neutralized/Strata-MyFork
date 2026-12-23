// strata/core/draft_ids.hpp - the vocabulary rows a round's first draft reads: every id below kFirst and a list of the ids from kFirst on that
// occur in the conversation.  The host keeps the list; its copy on the card is written once a request and then grows by the new ids of
// each round.  Any vocabulary; no card here.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::core {

class DraftIds {
public:
    static constexpr int kFirst = 32768;   ///< the ids below are always read
    static constexpr int kRoom = 32768;    ///< the longest list
    static constexpr int kReply = 4096;    ///< of it kept free for the reply when a prompt's ids are listed
    static constexpr int kHead = 4;        ///< words before the ids, in the image and in a round's message
    static constexpr int kMessage = 64;    ///< a round's message {start, n, 0, 0, ids}, in words

    /// The short head pays only where it leaves out most of the vocabulary
    static bool fits(int64_t vocab) { return vocab >= 2 * ((int64_t) kFirst + kRoom); }

    void init(int64_t vocab) {
        vocab_ = vocab;
        seen_.assign((size_t) ((vocab + 63) / 64), 0);
        image_.assign((size_t) (kHead + kRoom), 0);
        size_ = sent_ = 0;
    }
    /// A request: the list anew from its whole prompt, the latest ids first.  With more of them than kRoom - kReply the ids that occur
    /// only further back stay out.
    template <typename T>
    void begin(const T* ids, size_t n) {
        std::fill(seen_.begin(), seen_.end(), 0);
        size_ = sent_ = 0;
        for (size_t i = n; i > 0 && size_ < kRoom - kReply; --i) add((int64_t) ids[i - 1]);
    }
    /// An accepted token.  A full list takes no more: the reply's newest ids stay out.
    void add(int64_t id) {
        if (id < kFirst || id >= vocab_ || size_ >= kRoom) return;
        uint64_t& w = seen_[(size_t) (id >> 6)];
        const uint64_t bit = 1ull << (id & 63);
        if ((w & bit) != 0) return;
        w |= bit;
        image_[(size_t) (kHead + size_++)] = (int32_t) id;
    }
    /// Whether the short head has the id's row
    bool has(int64_t id) const { return id >= 0 && id < vocab_ && (id < kFirst || ((seen_[(size_t) (id >> 6)] >> (id & 63)) & 1u) != 0); }
    int size() const { return size_; }
    const int32_t* ids() const { return image_.data() + kHead; }

    /// {count, 0, 0, 0, ids} for the card, image_words() long.  add() leaves these words alone, begin() writes them.
    const int32_t* image() { image_[0] = size_; sent_ = size_; return image_.data(); }
    size_t image_words() const { return (size_t) (kHead + size_); }
    /// The ids the card does not have yet, as many as fit (the rest goes with the next rounds): they belong at list[start ..], and the list
    /// then has start + n
    void message(int32_t* out) {
        const int n = std::min(size_ - sent_, kMessage - kHead);
        out[0] = sent_; out[1] = n; out[2] = out[3] = 0;
        std::copy_n(image_.data() + kHead + sent_, n, out + kHead);
        sent_ += n;
    }

private:
    int64_t vocab_ = 0;
    std::vector<uint64_t> seen_;
    std::vector<int32_t> image_;
    int size_ = 0, sent_ = 0;
};

}  // namespace strata::core
