// tests/nano/nano_prompt_layout_test.cpp - prompt_layout.hpp, CPU only.
//
// The launches of a prompt walk, with what each reads, writes anew and adds to, are listed here from nano_block.cu, prefill.cpp and the
// kernels, not from the table under test.  From them follow, whatever the placement:
//   - the steps in which each buffer holds something: exactly the table's (so any step taken out of the table is noticed, or added to it);
//   - the pairs of buffers that hold data together: each has a step in common in the table.
// Then, over many chunks and contexts: no two buffers with a step in common overlap.  The rest: the room of the selection's lists, a walk's super-chunks,
// the staging slots, and that no request lends more than the start.  The drafter's prompt pass has a scratch and rows of its own.
#include "strata/nano/prompt_layout.hpp"
#include "strata/program/split_ring.hpp"

#include <cstdio>
#include <vector>

namespace n = strata::nano;
using namespace strata::nano::prompt;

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

using Items = std::vector<int>;
struct Launch { PromptStep step; Items reads, writes, adds; };   // writes: new contents; adds: the old ones stay
struct Block { bool dsa; n::Ffn ffn; };

/// The launches of one stage call.
struct Walk {
    bool staged = false, carry = false;   // carry: a block's last write of the streams is done by the next block's first launch
    bool one_matrix = false;              // a DSA block's inputs come from one product, the indexer's head weights with them
    std::vector<Launch> run;
    Items left;
    bool left_mixer = false;              // what is left is a mixer's update (the block had no FFN)

    void add(PromptStep s, Items r, Items w, Items a = {}) { run.push_back({s, std::move(r), std::move(w), std::move(a)}); }
    void write(PromptStep s, Items what, bool mixer) {
        if (carry) { left = std::move(what); left_mixer = mixer; }
        else add(s, std::move(what), {});
    }
    void stage_in() { if (staged) add(!left.empty() && left_mixer ? kSStageAfter0 : kSStage, {}, {kIStage}); }
    void first(bool dsa, Items w) {
        const bool after0 = !left.empty() && left_mixer;
        add(dsa ? (after0 ? kSReadAfter0 : kSRead) : (after0 ? kGReadAfter0 : kGRead), left, std::move(w));
        left.clear();
    }
    void mixer(const Block& b) {
        if (b.dsa) {
            first(true, {kSNormed, kSShortcut});
            add(kSRouter, {kSShortcut}, {kSRouterLogits});
            add(kSRouter, {kSRouterLogits}, {});
            add(kSLatent, {}, {kSDeq});
            add(kSLatent, {kSShortcut, kSDeq}, {kSF32});
            add(kSLatent, {kSF32}, {});
            add(kSIn, {}, {kSDeq});
            add(kSIn, {kSNormed, kSDeq}, {kSQ, kSK, kSV, kSIdxK, kSIdxW, kSF32});
            add(kSIn, {kSF32}, {}, {kSQ, kSK, kSV, kSIdxK, kSIdxW});
            add(kSPre, {kSK, kSV, kSIdxK}, {}, staged ? Items{kIStage} : Items{});
            if (!one_matrix) {
                add(kSQin, {}, {kSDeq});
                add(kSQin, {kSNormed, kSDeq}, {kSIdxW, kSF32});
                add(kSQin, {kSF32}, {}, {kSIdxW});
            }
            add(kSQin, {kSNormed}, {kSQinRows});
            add(kSQuery, {}, {kSDeq});
            add(kSQuery, {kSQinRows, kSDeq}, {kSIdxQ, kSF32});
            add(kSQuery, {kSF32}, {}, {kSIdxQ});
            add(kSScore, {}, {kSTopk});
            for (int k = 0; k < 3; ++k) {
                add(kSScore, {kSIdxQ, kSIdxW}, {kSLists});              // the rows' bounds and counts
                add(kSScore, {kSIdxQ, kSIdxW}, {}, {kSLists});          // their lists, then the exact search's
                add(kSScore, {kSLists}, {}, {kSTopk});
            }
            add(kSAttn, staged ? Items{kSQ, kSTopk, kIStage} : Items{kSQ, kSTopk}, {kSO});
            add(kSOut, {}, {kSDeq});
            add(kSOut, {kSO, kSDeq}, {kIMix});
            return;
        }
        if (b.ffn == n::Ffn::MoE) {
            first(false, {kGNormed, kGShortcut});
            add(kGRouter, {kGShortcut}, {kGRouterLogits});
            add(kGRouter, {kGRouterLogits}, {});
            add(kGLatent, {}, {kGDeq});
            add(kGLatent, {kGShortcut, kGDeq}, {kGF32});
            add(kGLatent, {kGF32}, {});
        } else first(false, {kGNormed});
        add(kGIn, {}, {kGDeq});
        add(kGIn, {kGNormed, kGDeq}, {kGQ, kGK, kGV, kGGate, kGGates, kGF32});
        add(kGIn, {kGF32}, {}, {kGQ, kGK, kGV, kGGate, kGGates});
        add(kGConv, {kGQ}, {kGQc});
        add(kGConv, {kGK}, {kGKc});
        add(kGConv, {kGV}, {kGVc});
        add(kGRec, {}, {kGO32});
        for (int k = 0; k < 3; ++k) {
            add(kGRec, {kGQc, kGKc, kGVc, kGGates}, {kGWy});
            add(kGRec, {kGWy, kGVc, kGGates}, {}, {kGO32});
        }
        add(kGNorm, {kGO32, kGGate}, {kGONorm});
        add(kGOut, {}, {kGDeq});
        add(kGOut, {kGONorm, kGDeq}, {kIMix});
    }
    void ffn(bool d) {
        const int in = d ? kSFfnIn : kGFfnIn, deq = d ? kSDeq : kGDeq, f32 = d ? kSF32 : kGF32, inner = d ? kSInner : kGInner;
        const PromptStep up = d ? kSUp : kGUp, down = d ? kSDown : kGDown;
        add(d ? kSWrite : kGWrite, {kIMix}, {in});
        add(up, {}, {deq, inner});
        for (int k = 0; k < 3; ++k) {
            add(up, {in, deq}, {f32});
            add(up, {f32}, {}, {inner});
        }
        add(down, {f32}, {deq});                                        // (a tail's inner rows stay in f32)
        add(down, {inner, f32, deq}, {kIShared});
    }
    void back() { if (staged) add(kSBack, {kIStage}, {}); }
    void experts(bool d) {
        add(kRunExperts, {}, {kIInter, kIParts});                       // the CPU share's rows
        add(kRunExperts, {kIInter}, {}, {kIParts});
        for (int k = 0; k < 3; ++k) {
            add(kRunExperts, {}, {kIInter});
            add(kRunExperts, {kIInter}, {}, {kIParts});
        }
        add(kCombine, {kIParts}, {kIAccum});
        add(kRoutedNorm, {kIAccum}, {kILatentNorm});
        add(d ? kSRoutedUp : kGRoutedUp, {}, {d ? kSDeq : kGDeq});
        add(d ? kSRoutedUp : kGRoutedUp, {kILatentNorm, d ? kSDeq : kGDeq}, {kIRouted});
    }
    /// `halves`: every sub-chunk's mixer and shared expert, then every sub-chunk's experts; else block by block
    void stage(const std::vector<Block>& blocks, int subs, bool halves, bool embeds) {
        for (int a = 0; embeds && a < subs; ++a) {
            add(kEmbed, {}, {kIEmb});
            add(kEmbed, {kIEmb}, {});
        }
        for (const Block& b : blocks) {
            const PromptStep adds = b.dsa ? kSAdd : kGAdd;
            if (halves && b.ffn == n::Ffn::MoE) {
                if (b.dsa) stage_in();
                for (int a = 0; a < subs; ++a) {
                    mixer(b);
                    ffn(b.dsa);
                    write(adds, {kIShared}, false);
                }
                if (b.dsa) back();
                for (int a = 0; a < subs; ++a) {
                    experts(b.dsa);
                    write(kRoutedWrite, {kIRouted}, false);
                }
                continue;
            }
            for (int a = 0; a < subs; ++a) {
                if (b.dsa) stage_in();
                mixer(b);
                if (b.ffn == n::Ffn::None) { write(b.dsa ? kSWrite : kGWrite, {kIMix}, true); continue; }
                ffn(b.dsa);
                if (b.ffn == n::Ffn::Dense) { write(adds, {kIShared}, false); continue; }
                if (b.dsa) back();
                experts(b.dsa);
                write(kRoutedWrite, {kIRouted, kIShared}, false);
            }
        }
        if (!left.empty()) add(left_mixer ? kGWrite : kRoutedWrite, left, {});   // the stage's last block writes its own
        left.clear();
    }
};

/// What the launches ask of the table: the steps of each buffer, and which buffers hold data together.
struct Needs {
    std::vector<uint64_t> live = std::vector<uint64_t>((size_t) kPromptItems, 0);
    std::vector<std::vector<bool>> with = std::vector<std::vector<bool>>((size_t) kPromptItems, std::vector<bool>((size_t) kPromptItems, false));
    void take(const std::vector<Launch>& run) {
        struct Span { int item; size_t from, to; };
        std::vector<Span> spans;
        std::vector<int> cur((size_t) kPromptItems, -1);
        for (size_t t = 0; t < run.size(); ++t) {
            const auto use = [&](int i) {
                CHECK(cur[(size_t) i] >= 0, "launch %zu reads buffer %d, which nothing wrote", t, i);
                if (cur[(size_t) i] >= 0) spans[(size_t) cur[(size_t) i]].to = t;
            };
            for (int i : run[t].reads) use(i);
            for (int i : run[t].adds) use(i);
            for (int i : run[t].writes) { cur[(size_t) i] = (int) spans.size(); spans.push_back({i, t, t}); }
        }
        std::vector<std::vector<int>> at(run.size());
        for (const Span& s : spans)
            for (size_t t = s.from; t <= s.to; ++t) { live[(size_t) s.item] |= step(run[t].step); at[t].push_back(s.item); }
        for (const auto& together : at)
            for (int a : together)
                for (int b : together) if (a != b) with[(size_t) a][(size_t) b] = true;
    }
};

static bool separate(const PromptLayout& l, int a, int b) {
    return l.at[(size_t) a] + l.bytes[(size_t) a] <= l.at[(size_t) b] || l.at[(size_t) b] + l.bytes[(size_t) b] <= l.at[(size_t) a];
}

int main() {
    // ---- the table against the launches: the model's stages and every order of block kinds
    std::vector<std::vector<Block>> stages;
    for (const auto& s : {std::array<int, 2>{0, 14}, std::array<int, 2>{14, 40}, std::array<int, 2>{0, 40}, std::array<int, 2>{0, 1}}) {
        stages.emplace_back();
        for (int l = s[0]; l < s[1]; ++l) stages.back().push_back({n::is_dsa(l), n::ffn_of(l)});
    }
    const Block kinds[] = {{false, n::Ffn::None}, {false, n::Ffn::Dense}, {false, n::Ffn::MoE}, {true, n::Ffn::MoE}};
    stages.emplace_back();
    for (const Block& a : kinds)
        for (const Block& b : kinds) { stages.back().push_back(a); stages.back().push_back(b); }
    Needs needs;
    for (const bool staged : {false, true})
        for (const auto& blocks : stages)
            for (int kind = 0; kind < 8; ++kind) {
                Walk w;
                w.one_matrix = kind >= 4;
                w.staged = staged;
                w.carry = kind % 4 == 0;
                for (int call = 0; call < 2; ++call) w.stage(blocks, kind % 4 < 2 ? 1 : 3, kind % 4 == 2, true);
                needs.take(w.run);
            }
    const auto table = prompt_items({4096, 327680, (size_t) 327680 * 1024, true});
    int steps_seen = 0, pairs = 0;
    for (int i = 0; i < kPromptItems; ++i) {
        if (i == kIAlways) continue;
        for (int k = 0; k < kPromptSteps; ++k) {
            const bool holds = needs.live[(size_t) i] >> k & 1, listed = table[(size_t) i].live >> k & 1;
            steps_seen += holds;
            CHECK(!holds || listed, "buffer %d holds data in step %d, the table does not say so", i, k);
            CHECK(holds || !listed, "buffer %d holds nothing in step %d, the table says so", i, k);
        }
        for (int j = i + 1; j < kPromptItems; ++j) {
            if (!needs.with[(size_t) i][(size_t) j]) continue;
            ++pairs;
            CHECK((table[(size_t) i].live & table[(size_t) j].live) != 0, "buffers %d and %d hold data together, no step in common", i, j);
        }
    }
    // Run::q_src (nano_block.cu) knows an input of up to 8 rows again by its address: inputs of one width in a row must differ in it
    for (const auto& p : {std::array<int, 2>{kGShortcut, kGNormed}, std::array<int, 2>{kSShortcut, kSNormed}, std::array<int, 2>{kSNormed, kSQinRows}})
        CHECK(needs.with[(size_t) p[0]][(size_t) p[1]], "inputs %d and %d may lie at one address", p[0], p[1]);
    std::printf("%d live steps, %d pairs of buffers that hold data together\n", steps_seen, pairs);

    // ---- the layouts
    const int64_t chunks[] = {1, 8, 9, 100, 256, 300, 512, 768, 1000, 1024, 1536, 2048, 2304, 2560, 3072, 3328, 3840, 4096, 5120, 6144, 8192};
    const int64_t contexts[] = {4096, 8192, 32768, 65536, 131072, 200000, 262144, 327680, 1048576};
    for (int64_t cells : contexts)
        for (int64_t T : chunks) {
            if (T > cells) continue;
            for (const bool staged : {false, true})
                for (const bool first : {false, true}) {
                  for (const bool wy : {false, true})
                  for (const int64_t end : {int64_t(0), T, cells / 3}) {
                    if (end > 0 && !staged) continue;
                    const PromptNeed need = prompt_need_to({T, cells, staged ? (size_t) cells * 1024 : 0, first, wy}, end);
                    CHECK(!staged || (int64_t) need.stage_bytes >= end * 1024, "T %lld: the staged cells end before the request", (long long) T);
                    const PromptLayout l = prompt_layout(need);
                    const auto items = prompt_items(need);
                    CHECK(l.total == prompt_region_bytes(need), "T %lld cells %lld: priced %zu, laid out %zu", (long long) T, (long long) cells,
                          prompt_region_bytes(need), l.total);
                    for (int i = 0; i < kPromptItems; ++i) {
                        CHECK(l.at[(size_t) i] % 256 == 0, "T %lld buffer %d is not 256-aligned", (long long) T, i);
                        CHECK(l.bytes[(size_t) i] >= items[(size_t) i].bytes, "T %lld buffer %d is too small", (long long) T, i);
                        CHECK(l.at[(size_t) i] + l.bytes[(size_t) i] <= l.total, "T %lld buffer %d leaves the region", (long long) T, i);
                        for (int j = 0; j < i; ++j)
                            CHECK(l.bytes[(size_t) i] == 0 || l.bytes[(size_t) j] == 0 || (items[(size_t) i].live & items[(size_t) j].live) == 0 || separate(l, i, j),
                                  "T %lld cells %lld: buffers %d and %d lie on each other", (long long) T, (long long) cells, i, j);
                    }
                    CHECK(l.bytes[kSLists] >= (size_t) std::min<int64_t>(T, 4096) * kPromptListRow, "T %lld: %zu bytes for the selection's lists", (long long) T, l.bytes[kSLists]);
                    if (cells == 327680 && first && !wy && staged == (T > 2048) && T >= 256 && T % 256 == 0)
                        std::printf("chunk %5lld, a request to %6lld: region %6.1f MiB, lists %6.1f\n", (long long) T, (long long) (end > 0 ? end : cells), l.total / 1048576.0, l.bytes[kSLists] / 1048576.0);
                  }
                }
        }

    // ---- a walk's super-chunks: they fit, there is no small tail, and room for just those rows (or for more) cuts the read the same way
    for (const int64_t target : {4096, 12288, 32768})
        for (int64_t t = 256; t <= 70000; t += t < 20000 ? 1 : 37) {
            const int64_t cap = target + target / 4, S = prompt_super_chunk(t, cap, target, true);
            CHECK(S > 0 && S <= cap && S <= t && (S == t || S % 256 == 0), "read of %lld: super-chunks of %lld", (long long) t, (long long) S);
            const int64_t steps = (t + S - 1) / S, tail = t - (steps - 1) * S;
            CHECK(steps == 1 || S - tail <= 256 * steps, "read of %lld: a last super-chunk of %lld behind ones of %lld", (long long) t, (long long) tail, (long long) S);
            const int64_t room = std::min(cap, (S + 255) / 256 * 256);
            for (const int64_t r : {room, (room + cap) / 2, cap})
                CHECK(prompt_super_chunk(t, r, target, true) == S, "read of %lld: %lld rows of room change its super-chunks", (long long) t, (long long) r);
        }
    CHECK(prompt_super_chunk(16640, 15360, 12288, true) < prompt_super_chunk(12000, 15360, 12288, true), "a longer read may need fewer rows");
    // ---- the staging slots: enough for every layer once the loan is out, and one fewer is not (or the cap)
    for (const int per_layer : {0, 1, 60, 250, 400, 511, 512})
        for (const int64_t front : {0, 40, 340, 900}) {
            const int64_t lo = 14, hi = 40, slots = per_layer * (hi - lo);
            std::vector<int32_t> res((size_t) (n::kLayers * n::kExperts), -1);
            for (int64_t s = 0; s < slots; ++s)   // the hot end of each layer first, unevenly: later layers sit nearer the tail
                res[(size_t) ((lo + (s * 7 + s / 97) % (hi - lo)) * n::kExperts + s / (hi - lo))] = (int32_t) s;
            const auto first = [&](int s) { return slots - front - s; };
            const auto missing = [&](int s) {
                int most = 0;
                for (int64_t l = lo; l < hi; ++l) {
                    int held = 0;
                    for (int e = 0; e < n::kExperts; ++e) held += res[(size_t) (l * n::kExperts + e)] >= 0 && res[(size_t) (l * n::kExperts + e)] < first(s);
                    if (n::has_moe((int) l)) most = std::max(most, n::kExperts - held);
                }
                return most;
            };
            for (const int cap : {16, 128, 512}) {
                const int s = prompt_staging_slots(res.data(), lo, hi, cap, first);
                CHECK(s >= 16 && s <= cap, "%d staging slots", s);
                CHECK(s == cap || missing(s) <= s, "%d staging slots, a layer misses %d", s, missing(s));
                CHECK(s == 16 || missing(s - 1) > s - 1, "%d staging slots, %d would do", s, s - 1);
            }
        }
    // ---- no request lends more than the start: one card and both cards of a split, every chunk (also off the grid) and super-chunk
    constexpr uint64_t kSlot = 3342336;
    for (const auto& c : {std::array<int64_t, 4>{0, 40, 13800, 4096}, std::array<int64_t, 4>{0, 14, 3766, 4096}, std::array<int64_t, 4>{14, 40, 2129, 4096},
                          std::array<int64_t, 4>{0, 40, 13800, 8192}, std::array<int64_t, 4>{0, 40, 9000, 3840}, std::array<int64_t, 4>{0, 40, 9000, 1000}}) {
        const int64_t lo = c[0], hi = c[1], slots = c[2], chunk = c[3], planned = std::max<int64_t>(15360, chunk);
        std::vector<int32_t> res((size_t) (n::kLayers * n::kExperts), -1);
        for (int64_t s = 0; s < slots; ++s) res[(size_t) ((lo + s % (hi - lo)) * n::kExperts + s / (hi - lo))] = (int32_t) s;   // (fewer than 512 a layer)
        for (const int64_t cells : {65536, 131072, 327680}) {
            const auto front = [&](int64_t T, int64_t rows, int64_t end = 0) {
                const int64_t g = prompt_grid(T);
                PromptLoan p;
                p.need = prompt_need_to({g, cells, g > 2048 ? (size_t) cells * 1024 : 0, lo == 0}, end);
                p.T = T;
                p.rows = rows;
                p.last = hi == n::kLayers;
                uint64_t b = 0;
                prompt_buffers(p, [&](PromptBuf, size_t bytes) { b += (bytes + 255) / 256 * 256; });
                return b;
            };
            const auto lent = [&](uint64_t f, int cap) {
                const auto k = [&](int s) { return strata::program::split_lend_slots(slots, slots * (int64_t) kSlot, nullptr, kSlot, f + (uint64_t) s * kSlot); };
                return k(prompt_staging_slots(res.data(), lo, hi, cap, [&](int s) { return slots - k(s); }));
            };
            const int cap = chunk < 4096 ? 128 : 512;
            const int64_t start = lent(prompt_start_front(chunk, [&](int64_t T) { return front(T, planned); }), cap), plain = lent(front(chunk, planned), cap);
            int64_t most = 0, over = 0;
            for (int64_t T = 1; T <= chunk; T += T % 256 == 0 || T == chunk ? 1 : std::min<int64_t>(chunk - T, 255 - T % 256 + (T % 256 == 255)))
                for (const int64_t rows : {T, std::max(T, planned / 2), planned}) {
                    int64_t k = lent(front(T, rows), cap);
                    if (prompt_grid(T) > 2048)   // wherever the request ends
                        for (int64_t end = 4096; end < cells; end += 4096) k = std::max(k, lent(front(T, rows, end), cap));
                    most = std::max(most, k);
                    over += k > plain;
                    CHECK(k <= start, "%lld slots, chunk %lld, %lld rows: a request lends %lld slots, the start %lld", (long long) slots, (long long) T, (long long) rows, (long long) k, (long long) start);
                }
            if (cells == 327680)
                std::printf("blocks %lld..%lld, %lld slots, --prefill %lld: the start lends %lld, the largest request %lld (its own chunk alone %lld; %lld cases above that)\n",
                            (long long) lo, (long long) hi - 1, (long long) slots, (long long) chunk, (long long) start, (long long) most, (long long) plain, (long long) over);
        }
    }
    std::printf(g_fail ? "%d checks failed\n" : "prompt layout: all checks pass\n", g_fail);
    return g_fail ? 1 : 0;
}
