// tests/nano/nano_prompt_layout_test.cpp - prompt_layout.hpp, CPU only: plays whole prompt walks on the layout and checks that every read
// finds what the last write of that buffer left there.
//
// The walks: a stage's blocks 0..13, 14..39 and 0..39 (one card), as one piece with and without the carried write, in two halves over
// several sub-chunks, and several sub-chunks block by block (the staged K/V comes back for each).  The reads and writes below are taken from
// nano_block.cu (block, block_mix, block_experts and the mixers) and prefill.cpp (nano_stage, finish_cb, kv_leave), not from the table
// under test.  The drafter's prompt pass has a scratch and rows of its own; it reads nothing here.
#include "strata/nano/prompt_layout.hpp"

#include <cstdio>
#include <initializer_list>
#include <vector>

namespace n = strata::nano;
namespace p = strata::nano::prompt;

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

/// Who wrote each byte last (byte ranges cut at every buffer's ends).
struct Memory {
    const p::PromptLayout& l;
    std::vector<size_t> cut;
    std::vector<int> owner;
    int bad = 0;
    explicit Memory(const p::PromptLayout& lay) : l(lay) {
        for (int i = 0; i < p::kPromptItems; ++i) { cut.push_back(l.at[(size_t) i]); cut.push_back(l.at[(size_t) i] + l.bytes[(size_t) i]); }
        std::sort(cut.begin(), cut.end());
        cut.erase(std::unique(cut.begin(), cut.end()), cut.end());
        owner.assign(cut.size(), -1);
    }
    template <typename F> void each(int i, F&& f) {
        for (size_t c = 0; c < cut.size(); ++c)
            if (cut[c] >= l.at[(size_t) i] && cut[c] < l.at[(size_t) i] + l.bytes[(size_t) i]) f(owner[c]);
    }
    /// One launch: it reads `r` while it writes `w`, so a written buffer must not lie on a read one either.
    void run(std::initializer_list<int> r, std::initializer_list<int> w) {
        for (int i : r) check(i);
        for (int i : w) { CHECK(l.bytes[(size_t) i] > 0, "buffer %d is written but not there", i); each(i, [&](int& o) { o = i; }); }
        for (int i : r) check(i);
        for (int i : w) check(i);   // two outputs of one launch
    }
    void check(int i) { each(i, [&](int& o) { if (o != i) ++bad; }); }
};

enum class Left { Nothing, Mixer, Dense, Moe };   // the write a block leaves for the next one's first launch

struct Walk {
    Memory& m;
    bool staged, carry;
    Left left = Left::Nothing;

    void read(std::initializer_list<int> w) {
        if (left == Left::Mixer) m.run({p::kIMix}, w);
        else if (left == Left::Dense) m.run({p::kIShared}, w);
        else if (left == Left::Moe) m.run({p::kIRouted, p::kIShared}, w);
        else m.run({}, w);
        left = Left::Nothing;
    }
    void write(Left what) {   // last_write: now, or left
        left = what;
        if (!carry) read({});
    }
    void gdp(bool moe) {
        if (moe) {
            read({p::kGShortcut, p::kGNormed});
            m.run({p::kGShortcut}, {p::kGRouterLogits});
            m.run({p::kGRouterLogits}, {});
            m.run({p::kGShortcut}, {p::kGDeq});
            m.run({p::kGShortcut, p::kGDeq}, {p::kGF32});
        } else read({p::kGNormed});
        m.run({}, {p::kGDeq});
        m.run({p::kGNormed, p::kGDeq}, {p::kGQ, p::kGK, p::kGV, p::kGGate, p::kGGates, p::kGF32});
        m.run({p::kGQ, p::kGK, p::kGV}, {p::kGQc, p::kGKc, p::kGVc});
        m.run({p::kGQc, p::kGKc, p::kGVc, p::kGGates}, {p::kGWy});
        m.run({p::kGWy}, {p::kGO32});
        m.run({p::kGO32, p::kGGate}, {p::kGONorm});
        m.run({}, {p::kGDeq});
        m.run({p::kGONorm, p::kGDeq}, {p::kIMix});
    }
    void dsa() {
        read({p::kSShortcut, p::kSNormed});
        m.run({p::kSShortcut}, {p::kSRouterLogits});
        m.run({p::kSRouterLogits}, {});
        m.run({p::kSShortcut}, {p::kSDeq});
        m.run({p::kSShortcut, p::kSDeq}, {p::kSF32});
        m.run({}, {p::kSDeq});
        m.run({p::kSNormed, p::kSDeq}, {p::kSQ, p::kSK, p::kSV, p::kSIdxK, p::kSIdxW, p::kSF32});
        m.run({p::kSK, p::kSV, p::kSIdxK}, {});
        if (staged) m.check(p::kIStage);   // (the append adds rows to the staged ones)
        m.run({}, {p::kSDeq});             // the head weights' own projection where the inputs are not one matrix
        m.run({p::kSNormed, p::kSDeq}, {p::kSIdxW, p::kSF32});
        m.run({p::kSNormed}, {p::kSQinRows});
        m.run({}, {p::kSDeq});
        m.run({p::kSQinRows, p::kSDeq}, {p::kSIdxQ, p::kSF32});
        m.run({p::kSIdxQ, p::kSIdxW}, {p::kSScores});
        m.run({p::kSScores, p::kSIdxQ, p::kSIdxW}, {p::kSTopk});   // the next rows' scores still read the queries
        if (staged) m.check(p::kIStage);
        m.run({p::kSQ, p::kSTopk}, {p::kSO});
        if (staged) m.check(p::kIStage);
        m.run({}, {p::kSDeq});
        m.run({p::kSO, p::kSDeq}, {p::kIMix});
    }
    void ffn(int in, int deq, int f32, int inner) {   // up, down, for both kinds
        m.run({p::kIMix}, {in});
        m.run({}, {deq});
        m.run({in, deq}, {f32});
        m.run({f32}, {inner});
        m.run({}, {deq});
        m.run({inner, f32, deq}, {p::kIShared});   // (a tail's inner rows are in f32)
    }
    void back() { if (staged) m.check(p::kIStage); }
    void experts(int deq) {
        m.run({}, {p::kIInter});                   // the CPU share's rows
        m.run({p::kIInter}, {p::kIParts});
        m.run({p::kIParts}, {p::kIInter});         // a round's groups: other rows of parts stay
        m.run({p::kIInter, p::kIParts}, {});
        m.run({p::kIParts}, {p::kIAccum});
        m.run({p::kIAccum}, {p::kILatentNorm});
        m.run({}, {deq});
        m.run({p::kILatentNorm, deq}, {p::kIRouted});
    }
    void stage_in() { if (staged) m.run({}, {p::kIStage}); }

    void block(int l) {   // nano_stage's one-piece case, and one sub-chunk of a walk block by block
        const bool d = n::is_dsa(l);
        const n::Ffn f = n::ffn_of(l);
        if (d) stage_in();
        mixer(l);
        if (f == n::Ffn::None) { m.check(p::kIMix); write(Left::Mixer); return; }
        shared(d);
        if (f == n::Ffn::Dense) { write(Left::Dense); return; }
        if (d) back();
        experts(d ? p::kSDeq : p::kGDeq);
        write(Left::Moe);
    }
    void mixer(int l) { if (n::is_dsa(l)) dsa(); else gdp(n::has_moe(l)); }
    void shared(bool d) {
        if (d) ffn(p::kSFfnIn, p::kSDeq, p::kSF32, p::kSInner);
        else ffn(p::kGFfnIn, p::kGDeq, p::kGF32, p::kGInner);
    }
    void halves(int l, int subs) {
        const bool d = n::is_dsa(l);
        if (d) stage_in();
        for (int a = 0; a < subs; ++a) {
            mixer(l);
            shared(d);
            write(Left::Dense);   // the shared expert's update alone, at once
        }
        if (d) back();
        for (int a = 0; a < subs; ++a) {
            experts(d ? p::kSDeq : p::kGDeq);
            m.check(p::kIRouted);
        }
    }
};

static int play(const p::PromptLayout& l, const p::PromptNeed& need, int lo, int hi, int kind) {   // the reads that found something else
    Memory m(l);
    m.run({}, {p::kIAlways});
    for (int calls = 0; calls < 2; ++calls) {   // a call after the last one of the same prompt
        if (need.first) { m.run({}, {p::kIEmb}); m.check(p::kIEmb); }
        Walk w{m, need.stage_bytes > 0, kind == 0};
        for (int b = lo; b < hi; ++b) {
            if (kind == 2 && n::has_moe(b)) w.halves(b, 3);
            else for (int a = 0; a < (kind >= 2 ? 3 : 1); ++a) w.block(b);
        }
        w.read({});
    }
    m.check(p::kIAlways);
    return m.bad;
}

int main() {
    const int64_t chunks[] = {256, 512, 768, 1024, 1536, 2048, 2304, 2560, 3072, 3840, 4096, 5120, 6144, 8192};
    const int64_t contexts[] = {8192, 32768, 131072, 200000, 262144, 327680, 1048576};
    const int stages[][2] = {{0, 14}, {14, 40}, {0, 40}};
    for (int64_t cells : contexts)
        for (int64_t T : chunks) {
            if (T > cells) continue;
            for (int staged = 0; staged < 2; ++staged)
                for (const auto& s : stages) {
                    const p::PromptNeed need{T, cells, staged ? (size_t) cells * 1024 : 0, s[0] == 0};
                    const p::PromptLayout l = p::prompt_layout(need);
                    size_t sum = 0, most = 0;
                    const auto items = p::prompt_items(need);
                    for (int i = 0; i < p::kPromptItems; ++i) {
                        CHECK(l.at[(size_t) i] % 256 == 0, "T %lld buffer %d is not 256-aligned", (long long) T, i);
                        CHECK(l.bytes[(size_t) i] >= items[(size_t) i].bytes, "T %lld buffer %d is too small", (long long) T, i);
                        CHECK(l.at[(size_t) i] + l.bytes[(size_t) i] <= l.total, "T %lld buffer %d leaves the region", (long long) T, i);
                        sum += l.bytes[(size_t) i];
                    }
                    for (int k = 0; k < p::kPromptSteps; ++k) {
                        size_t at = 0;
                        for (const auto& it : items) if (it.live >> k & 1) at += it.bytes;
                        most = std::max(most, at);
                    }
                    CHECK(l.total >= most && l.total < sum, "T %lld cells %lld: %zu bytes, the fullest step %zu", (long long) T, (long long) cells, l.total, most);
                    CHECK(l.bytes[p::kSScores] / p::prompt_score_row(cells) >= 16, "T %lld cells %lld: fewer than 16 rows of scores", (long long) T, (long long) cells);
                    for (int kind = 0; kind < 4; ++kind)
                        CHECK(play(l, need, s[0], s[1], kind) == 0, "T %lld cells %lld staged %d blocks %d..%d walk %d: a read finds another buffer's rows",
                              (long long) T, (long long) cells, staged, s[0], s[1] - 1, kind);
                    if (cells == 327680 && s[0] == 0 && s[1] == 14 && staged == (T > 2048))
                        std::printf("chunk %5lld: region %7.1f MiB (fullest step %7.1f, the buffers side by side %7.1f), scores %6.1f MiB\n", (long long) T,
                                    l.total / 1048576.0, most / 1048576.0, sum / 1048576.0, l.bytes[p::kSScores] / 1048576.0);
                }
        }
    // a walk's super-chunks: they fit, there is no small tail, and room for just those rows (or for more) cuts the read the same way
    for (const int64_t target : {4096, 12288, 32768})
        for (int64_t t = 256; t <= 70000; t += t < 20000 ? 1 : 37) {
            const int64_t cap = target + target / 4, S = p::prompt_super_chunk(t, cap, target, true);
            CHECK(S > 0 && S <= cap && S <= t && (S == t || S % 256 == 0), "read of %lld: super-chunks of %lld", (long long) t, (long long) S);
            const int64_t steps = (t + S - 1) / S, tail = t - (steps - 1) * S;
            CHECK(steps == 1 || S - tail <= 256 * steps, "read of %lld: a last super-chunk of %lld behind ones of %lld", (long long) t, (long long) tail, (long long) S);
            const int64_t room = std::min(cap, (S + 255) / 256 * 256);
            for (const int64_t r : {room, (room + cap) / 2, cap})
                CHECK(p::prompt_super_chunk(t, r, target, true) == S, "read of %lld: %lld rows of room change its super-chunks", (long long) t, (long long) r);
        }
    CHECK(p::prompt_super_chunk(16640, 15360, 12288, true) < p::prompt_super_chunk(12000, 15360, 12288, true), "a longer read may need fewer rows");
    // the staging slots: enough for every layer once the loan is out, and one fewer is not (or the cap)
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
                const int s = p::prompt_staging_slots(res.data(), lo, hi, cap, first);
                CHECK(s >= 16 && s <= cap, "%d staging slots", s);
                CHECK(s == cap || missing(s) <= s, "%d staging slots, a layer misses %d", s, missing(s));
                CHECK(s == 16 || missing(s - 1) > s - 1, "%d staging slots, %d would do", s, s - 1);
            }
        }
    // the check itself: buffers of steps that follow each other, laid on one place, must be found
    const p::PromptNeed need{4096, 327680, (size_t) 327680 * 1024, true};
    const int wrong[][2] = {{p::kIShared, p::kIInter}, {p::kIStage, p::kSTopk}, {p::kIRouted, p::kSNormed}, {p::kIRouted, p::kIStage}, {p::kGGate, p::kGWy}, {p::kIMix, p::kSShortcut}};
    for (const auto& w : wrong) {
        p::PromptLayout l = p::prompt_layout(need);
        l.at[(size_t) w[1]] = l.at[(size_t) w[0]];
        int bad = 0;
        for (int kind = 0; kind < 4; ++kind) bad += play(l, need, 0, 40, kind);
        CHECK(bad > 0, "buffer %d on buffer %d's place goes unnoticed", w[1], w[0]);
    }
    std::printf(g_fail ? "%d checks failed\n" : "prompt layout: all checks pass\n", g_fail);
    return g_fail ? 1 : 0;
}
