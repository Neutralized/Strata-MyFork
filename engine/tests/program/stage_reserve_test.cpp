// tests/program/stage_reserve_test.cpp - #3702: the later-stage reserve arithmetic of the layer split search.
// reserve_mib / room_bytes must equal generate.cpp's `stage_room` expression as it was written there. (The unused
// window-term proposal and its checks are in research/stage-reserve-proposal/.)
#include "strata/program/stage_reserve.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

using namespace strata::program::stage_reserve;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_fail;
}

// the expression as it stood in generate.cpp before the move (kWindowMib, kDrafterMib, kPipeSnapMib, kPipeWindowMib)
int64_t legacy_room(int64_t fb, int64_t vram_reserve_mib, int64_t vram_reserve_later_mib, int64_t pf, bool later, bool drafter,
                    int64_t pipeline_windows) {
    const int64_t kWin = 96, kDrafter = 1000;
    const int64_t kPipeWindow = pipeline_windows > 0 ? 160 : 0;
    const int64_t kPipeSnap = pipeline_windows >= 2 ? 96 : 0;
    const int64_t base_reserve = later && vram_reserve_later_mib >= 0 ? vram_reserve_later_mib : vram_reserve_mib;
    const int64_t reserve = (base_reserve + pf + (later ? kWin : kPipeSnap) + kPipeWindow + (drafter ? kDrafter : 0)) << 20;
    return std::max<int64_t>(fb - reserve, 0);
}
}  // namespace

int main() {
    // the same numbers as the old expression over a grid of settings
    long cases = 0;
    for (int64_t fb : {int64_t(0), int64_t(500) << 20, int64_t(3000) << 20, int64_t(15) << 30})
        for (int64_t vr : {int64_t(0), int64_t(700), int64_t(1280)})
            for (int64_t vl : {int64_t(-1), int64_t(0), int64_t(1400)})
                for (int64_t pf : {int64_t(0), int64_t(160 + 4096 * 680 / 1024)})
                    for (int later = 0; later < 2; ++later)
                        for (int dr = 0; dr < 2; ++dr)
                            for (int64_t pw : {int64_t(0), int64_t(1), int64_t(2)}) {
                                Inputs in;
                                in.base_reserve_mib = later && vl >= 0 ? vl : vr;
                                in.prompt_buffers_mib = pf;
                                in.later = later != 0;
                                in.drafter = dr != 0;
                                in.pipe_window_mib = pw > 0 ? 160 : 0;
                                in.pipe_snap_mib = pw >= 2 ? 96 : 0;
                                ++cases;
                                check(room_bytes(fb, in) == legacy_room(fb, vr, vl, pf, later != 0, dr != 0, pw),
                                      "room differs from the old expression (fb " + std::to_string(fb >> 20) + " MiB, reserve " +
                                          std::to_string(vr) + "/" + std::to_string(vl) + ", later " + std::to_string(later) + ")");
                            }
    // the check after a later card's slots are written; the free figures are from the traces of earlier starts
    for (int64_t late : {int64_t(552), int64_t(672)}) {   // what is priced for later without and with the BLAS handles and copy streams
        const int64_t M = 1 << 20, reserve = 2300, kept = (reserve + late) * M, want = after_write_bytes(kept, reserve, true);
        check(want == (late + kReaderPeakMib) * M, "what comes later and the picture reader's room");
        check(after_write_bytes(kept, reserve, false) == (late + kLowFreeMib) * M, "without pictures: the low line");
        for (int64_t free_mib : {int64_t(1716), int64_t(1876), int64_t(1906), int64_t(2125), int64_t(2159), int64_t(2355), int64_t(2556)})
            check(give_back_bytes(free_mib * M, want) == 0, "an ordinary start with " + std::to_string(free_mib) + " MiB gives nothing back");
        for (int64_t drop : {int64_t(0), int64_t(765), int64_t(859), int64_t(1002), int64_t(1103)})
            check(give_back_bytes(kept - drop * M, want) == 0, "nor does a drop of " + std::to_string(drop) + " MiB");
        // a start as short as the one that ended with 77 MiB may have been before the write (that one left no trace): 283 to 408 MiB are taken after it
        for (int64_t free_mib : {int64_t(77 + 283), int64_t(77 + 408)}) {
            const int64_t give = give_back_bytes(free_mib * M, want);
            check(give > 0 && free_mib * M + give >= want, "a start that is really short gives the shortage back");
            check(give_back_bytes(free_mib * M + give, want) == 0, "and one try is enough");
        }
        check(after_write_bytes((300 + late) * M, 300, false) == (300 + late) * M, "a reserve below the low line is kept whole");
    }
    {   // the slots given back: whole ones from the end, down to a working cache, never to none
        const int64_t slot = 3342336;
        auto same = [&](size_t) { return slot; };
        check(slots_left(2231, 0, 263, same) == 2231, "nothing to give back");
        check(slots_left(2231, 1, 263, same) == 2230 && slots_left(2231, slot, 263, same) == 2230 && slots_left(2231, slot + 1, 263, same) == 2229, "rounded up to slots");
        check(slots_left(2231, int64_t(1) << 40, 263, same) == 263, "not below a working cache");
        check(slots_left(150, int64_t(1) << 40, 263, same) == 150, "a smaller cache stays as it is");
        check(slots_left(10, 24, 0, [](size_t i) { return (int64_t) i; }) == 7, "each slot by its own size, the last one first");
    }
    // the configuration of #3702: default reserves (700), borrowed prompt buffers, CUDA1 = the last card with the drafter
    {
        Inputs in;
        in.base_reserve_mib = 700;
        in.later = true;
        in.drafter = true;
        check(reserve_mib(in) == 700 + 96 + 1000, "the last card of #3702 keeps 1796 MiB planned");
        in.drafter = false;
        check(reserve_mib(in) == 796, "a later card without the drafter keeps 796 MiB planned");
        in.later = false;
        check(reserve_mib(in) == 700, "the first card keeps the base reserve alone");
        in.pipe_snap_mib = 96;
        check(reserve_mib(in) == 796, "the first card books the pipeline's second GDN state");
    }
    // the same arithmetic with --vram-reserve-later-mib 1400 (the workaround that worked in #3702)
    {
        Inputs in;
        in.base_reserve_mib = 1400;
        in.later = true;
        check(reserve_mib(in) == 1496, "the workaround reserve: 1400 + 96");
    }
    // DFlash2 on the last card of a layer split: the cache step takes what it binds after the cache (its draft logits and, in
    // serve, the prompt staging) out of that stage's room, so the plan books it on the drafter's stage only.  2x 8 GB (RTX
    // 3060 Ti + RTX 3070 Ti), --vram-reserve-later-mib 5800, CUDA1 7578 MiB free at the search ("0.42 GiB free before its
    // session carve")
    {
        check(df2_after_mib(true) == 160 && df2_after_mib(false) == 48, "DFlash2 binds 48 MiB after the cache, 160 in serve");
        Inputs in;
        in.base_reserve_mib = 5800 + 256;
        in.later = true;
        in.drafter = true;
        const int64_t free_b = int64_t(7578) << 20;
        check((room_bytes(free_b, in) >> 20) == 426, "without DFlash2 the last card's plan is unchanged: 426 MiB");
        check(df2_search_mib(true) == 112 + 160, "the search books DFlash2's drafter over kDrafterMib and its after-cache bind");
        in.df2_bind_mib = df2_search_mib(true);
        check((room_bytes(free_b, in) >> 20) == 154, "with DFlash2 the last card's plan keeps 272 MiB more: 154 MiB");
        in.drafter = false;
        check(reserve_mib(in) == 5800 + 256 + 96, "a stage without the drafter books no DFlash2 term");
    }
    // larger native MTP pack (e.g. Q4_0 / IQ4_NL: 1675 MiB instead of Q2_0's 1000 MiB)
    {
        Inputs in;
        in.base_reserve_mib = 1800;
        in.later = true;
        in.drafter = true;
        in.drafter_mib = 1675;
        check(reserve_mib(in) == 1800 + 96 + 1675, "custom drafter_mib applies when drafter is true");
        in.drafter = false;
        check(reserve_mib(in) == 1800 + 96, "custom drafter_mib ignored when drafter is false");
    }
    std::printf("stage_reserve_test: %ld cases, %s\n", cases, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
