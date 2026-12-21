// tests/nano/nano_expert_slots_test.cpp - WP3c: the VRAM tier's slot plan over NemoChonk-Nano's expert table, CPU only.
//
// Builds the table the loader gives (expert_layout_load_nano: 40 trunk rows + the MTP row, MoE rows hold the gate-less
// MXFP4 blob [up 4096 x 768 | down 768 x 4096], the 12 dense / no-FFN rows are empty), plans the slots for a VRAM
// budget in both modes (per row, profile order), and checks: no slot on an empty row, per-row admission ranges only on
// the MoE rows, the bytes add up.  Usage: nano_expert_slots_test [budget GiB, default 12].
#include "strata/core/expert_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace c = strata::core;
namespace n = strata::nano;

static int g_fail = 0;
#define CHECK(cond, ...)                                       \
    do {                                                       \
        if (!(cond)) {                                         \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::printf(__VA_ARGS__);                          \
            std::printf("\n");                                 \
            ++g_fail;                                          \
        }                                                      \
    } while (0)

int main(int argc, char** argv) {
    const double gib = argc > 1 ? std::atof(argv[1]) : 12.0;
    const uint64_t budget = (uint64_t) (gib * 1073741824.0);
    const int64_t n_rows = n::kLayers + 1;   // + the MTP row

    // the blob sizes from the shape constants, as expert_layout_load_nano derives them
    CHECK(c::kNanoUpBytes == 4096ull * 408, "up bytes %llu", (unsigned long long) c::kNanoUpBytes);
    CHECK(c::kNanoDownBytes == 768ull * 2176, "down bytes %llu", (unsigned long long) c::kNanoDownBytes);
    CHECK(c::kNanoBlobBytes == 3342336ull, "blob bytes %llu", (unsigned long long) c::kNanoBlobBytes);
    CHECK(c::kNanoBlobBytes % 256 == 0, "blob not 256-aligned");
    CHECK(c::kFirstExpertRow == 3, "first expert row %lld", (long long) c::kFirstExpertRow);
    CHECK(c::kExpertIo == 768, "expert io %lld", (long long) c::kExpertIo);

    std::vector<uint64_t> row_blob((size_t) n_rows, 0);
    int moe = 0;
    for (int64_t l = 0; l < n_rows; ++l)
        if (c::expert_row(l)) { row_blob[(size_t) l] = c::kNanoBlobBytes; ++moe; }
    CHECK(moe == n::kMoeLayers + 1, "expert rows %d", moe);

    // the dispatch counter's walk: from 0, MoE rows only
    {
        int visits = 0;
        for (int64_t r = c::next_expert_row(0); r < n::kLayers; r = c::next_expert_row(r + 1)) {
            CHECK(n::has_moe((int) r), "walk visited row %lld", (long long) r);
            ++visits;
        }
        CHECK(visits == n::kMoeLayers, "walk visits %d", visits);
    }

    // per-row mode
    c::ExpertSlotPlan pr;
    std::string err;
    CHECK(c::plan_expert_slots(row_blob, n::kExperts, {}, budget, 0, true, pr, err), "per-row plan: %s", err.c_str());
    const int64_t slots = (int64_t) pr.slot_bytes.size();
    std::printf("budget %.2f GiB, blob %llu B (up %llu + down %llu), %d expert rows (28 MoE + MTP)\n", gib,
                (unsigned long long) c::kNanoBlobBytes, (unsigned long long) c::kNanoUpBytes,
                (unsigned long long) c::kNanoDownBytes, moe);
    std::printf("per-row plan: %lld slots, %lld per expert row, %.3f GiB\n", (long long) slots, (long long) pr.quota,
                pr.bytes / 1073741824.0);
    CHECK(pr.bytes <= budget, "per-row plan over budget");
    CHECK(pr.bytes == (uint64_t) slots * c::kNanoBlobBytes, "per-row bytes do not add up");
    // per-row admission over those slots (ExpertCache::layer_slot_range)
    int64_t covered = 0;
    std::printf("  row  ffn    slots  range\n");
    for (int64_t l = 0; l < n_rows; ++l) {
        int64_t lo = 0, hi = 0;
        c::per_row_slot_range(slots, n_rows, l, lo, hi);
        const char* ffn = l >= n::kLayers ? "MTP" : n::ffn_name(n::ffn_of((int) l));
        std::printf("  %3lld  %-5s  %5d  [%lld, %lld)\n", (long long) l, ffn, pr.per_row[(size_t) l], (long long) lo,
                    (long long) hi);
        if (!c::expert_row(l)) {
            CHECK(pr.per_row[(size_t) l] == 0, "row %lld has slots", (long long) l);
            CHECK(lo == 0 && hi == 0, "empty row %lld owns a range", (long long) l);
        } else {
            CHECK(pr.per_row[(size_t) l] == pr.quota, "row %lld slots %d", (long long) l, pr.per_row[(size_t) l]);
            CHECK(lo == covered, "row %lld range starts at %lld, want %lld", (long long) l, (long long) lo, (long long) covered);
            CHECK(hi - lo == pr.quota, "row %lld range %lld", (long long) l, (long long) (hi - lo));
            covered = hi;
        }
    }
    CHECK(covered == slots, "ranges cover %lld of %lld", (long long) covered, (long long) slots);

    // profile mode: a neutral 41 x 512 ranking (expert-major, every row) - the empty rows' pairs are passed over
    std::vector<std::pair<int32_t, int32_t>> ranked;
    for (int32_t e = 0; e < n::kExperts; ++e)
        for (int32_t l = 0; l < (int32_t) n_rows; ++l) ranked.emplace_back(l, e);
    c::ExpertSlotPlan pp;
    CHECK(c::plan_expert_slots(row_blob, n::kExperts, ranked, budget, 0, false, pp, err), "profile plan: %s", err.c_str());
    std::printf("profile plan: %zu slots, %.3f GiB, %lld empty-row pairs passed over\n", pp.slot_bytes.size(),
                pp.bytes / 1073741824.0, (long long) pp.skipped);
    for (const auto& p : pp.pairs) CHECK(c::expert_row(p.first), "profile slot on empty row %d", p.first);
    for (int64_t l = 0; l < n_rows; ++l)
        if (!c::expert_row(l)) CHECK(pp.per_row[(size_t) l] == 0, "profile: row %lld has slots", (long long) l);
    CHECK(pp.bytes <= budget && pp.bytes + c::kNanoBlobBytes > budget, "profile plan does not fill the budget");
    std::printf("  slots per row:");
    for (int64_t l = 0; l < n_rows; ++l) std::printf(" %d", pp.per_row[(size_t) l]);
    std::printf("\n");

    // a table that disagrees with the layer table is refused
    {
        std::vector<uint64_t> bad = row_blob;
        bad[0] = c::kNanoBlobBytes;   // a dense row with expert bytes
        c::ExpertSlotPlan px;
        CHECK(!c::plan_expert_slots(bad, n::kExperts, {}, budget, 0, true, px, err), "a dense row with experts was accepted");
        bad = row_blob;
        bad[3] = 0;                   // a MoE row without
        CHECK(!c::plan_expert_slots(bad, n::kExperts, {}, budget, 0, true, px, err), "a MoE row without experts was accepted");
    }

    std::printf(g_fail == 0 ? "nano_expert_slots_test: OK\n" : "nano_expert_slots_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
