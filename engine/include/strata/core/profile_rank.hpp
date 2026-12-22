// strata/core/profile_rank.hpp - the order of rank_learned_profile (expert_cache.hpp says what it is).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace strata::core {

inline std::vector<std::pair<int32_t, int32_t>> rank_profile(int64_t n_layers, int64_t n_expert, const std::vector<uint8_t>& resident,
                                                             const std::vector<double>& heat,
                                                             const std::vector<std::pair<int32_t, int32_t>>& prior) {
    const size_t n = (size_t) (n_layers * n_expert);
    // one number pair per expert, smaller first: the heat falling (its bits, ordered as the values are, inverted), then
    // the prior rank and the index
    struct Key { uint64_t heat, rest; };
    std::vector<uint32_t> prior_rank(n, UINT32_MAX);
    for (size_t r = 0; r < prior.size(); ++r) {
        const auto [l, e] = prior[r];
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) {
            uint32_t& pr = prior_rank[(size_t) (l * n_expert + e)];
            if (pr == UINT32_MAX) pr = (uint32_t) r;
        }
    }
    std::vector<Key> keys[2];   // the residents, the others
    keys[0].reserve(n);
    keys[1].reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const double h = (i < heat.size() ? heat[i] : 0.0) + 0.0;   // (-0 counts as 0)
        uint64_t b;
        std::memcpy(&b, &h, 8);
        b = (b >> 63) != 0 ? ~b : b | (1ull << 63);
        const bool resident_now = i < resident.size() && resident[i] != 0;
        keys[resident_now ? 0 : 1].push_back({~b, (uint64_t) prior_rank[i] << 32 | (uint64_t) i});
    }
    std::vector<std::pair<int32_t, int32_t>> ranked;
    ranked.reserve(n);
    for (auto& part : keys) {
        std::sort(part.begin(), part.end(), [](const Key& a, const Key& b) { return a.heat != b.heat ? a.heat < b.heat : a.rest < b.rest; });
        for (const Key& k : part) {
            const int64_t i = (int64_t) (uint32_t) k.rest;
            ranked.push_back({(int32_t) (i / n_expert), (int32_t) (i % n_expert)});
        }
    }
    return ranked;
}

} // namespace strata::core
