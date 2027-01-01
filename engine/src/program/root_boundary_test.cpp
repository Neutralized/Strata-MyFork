#include "strata/program/conv_cache.hpp"
#include "strata/program/root_boundary.hpp"

#include <algorithm>
#include <cstdio>
#include <initializer_list>
#include <utility>
#include <vector>

namespace {
/// The rule before the system prompt's end was looked for: the first turn boundary of a read from token 0.
int64_t root_before(const std::vector<int64_t>& ids, int64_t last_turn, int64_t turn, int64_t min, bool from0) {
    if (turn >= 0 && min > 0 && from0)
        for (int64_t i = 1; i < last_turn; ++i)
            if (ids[std::size_t(i)] == turn) return i >= min ? i : -1;
    return -1;
}

/// The serve loop's steps around the boundaries (generate.cpp): resume from the deepest checkpoint, the parts the rest is
/// read in, a checkpoint at each of them, `cap` kept.
struct Serve {
    int64_t turn, cap;
    bool nano;   // [INST] opens user turns only: the turn checkpoint is the prompt's end
    strata::program::SeenPrefixes seen;
    std::vector<std::vector<int64_t>> checks;
    std::vector<uint64_t> used;
    uint64_t clock = 0;
    int64_t resume = 0;
    std::vector<int64_t> read(const std::vector<int64_t>& ids) {
        const int64_t n = int64_t(ids.size());
        resume = 0;
        for (std::size_t i = checks.size(); i-- > 0;) {
            if (int64_t(checks[i].size()) < n && std::equal(checks[i].begin(), checks[i].end(), ids.begin()))
                resume = std::max(resume, int64_t(checks[i].size()));
            else
                checks.erase(checks.begin() + std::ptrdiff_t(i)), used.erase(used.begin() + std::ptrdiff_t(i));
        }
        for (std::size_t i = 0; i < checks.size(); ++i)
            if (int64_t(checks[i].size()) == resume) used[i] = ++clock;
        int64_t turn_at = nano ? n - 1 : -1;
        for (int64_t i = n - 1; !nano && i > resume; --i)
            if (ids[std::size_t(i)] == turn) { turn_at = i; break; }
        const auto rb = strata::program::root_checkpoint_boundaries(ids, turn_at, turn, 2048, resume);
        if (rb.system_run > 0 && resume == rb.system_run) seen.used(ids, rb.system_run);
        const int64_t system_at = rb.system_end >= 0 && seen.split(ids, rb.system_end, false) ? rb.system_end : -1;
        std::vector<int64_t> cuts = {rb.first, system_at, turn_at, n - 1}, parts;
        std::sort(cuts.begin(), cuts.end());
        for (int64_t at = resume; const int64_t to : cuts) {
            if (to <= at) continue;
            parts.push_back(at = to);
            if (to != rb.first && to != system_at && to != turn_at) continue;
            checks.emplace_back(ids.begin(), ids.begin() + to);
            used.push_back(++clock);
            if (int64_t(checks.size()) <= cap) continue;
            bool keep[16] = {};
            for (std::size_t i = 0; i < checks.size(); ++i) keep[i] = int64_t(checks[i].size()) == rb.system_run;
            const auto v = std::ptrdiff_t(strata::program::conv_cache::eviction_victim(used.data(), used.size(), cap, nullptr, keep));
            checks.erase(checks.begin() + v), used.erase(used.begin() + v);
        }
        return parts;
    }
};
}  // namespace

int main() {
    using strata::program::root_checkpoint_boundaries;
    constexpr int64_t turn = 248045, sys = 8678, user = 846, asst = 74455;
    int checks = 0;
    auto prompt = [&](int64_t n, std::initializer_list<std::pair<int64_t, int64_t>> turns) {
        std::vector<int64_t> ids(std::size_t(n), 7);
        for (const auto& [at, role] : turns) {
            ids[std::size_t(at)] = turn;
            ids[std::size_t(at + 1)] = role;
        }
        return ids;
    };
    auto check = [&](const std::vector<int64_t>& ids, int64_t last, int64_t min, int64_t first, int64_t system_end,
                     int64_t read_start = 0) {
        ++checks;
        const auto r = root_checkpoint_boundaries(ids, last, turn, min, read_start);
        if (r.first != first || r.system_end != system_end) {
            std::printf("check %d: first %lld (want %lld), system_end %lld (want %lld)\n", checks, (long long) r.first,
                        (long long) first, (long long) r.system_end, (long long) system_end);
            return false;
        }
        return true;
    };
    bool ok = true;
    ok &= check(prompt(5000, {{0, sys}, {3000, user}, {4990, asst}}), 4990, 2048, 3000, -1);
    ok &= check(prompt(5000, {{0, sys}, {1500, user}, {4990, asst}}), 4990, 2048, -1, -1);
    ok &= check(prompt(5000, {{0, sys}, {10, sys}, {4400, user}, {4990, asst}}), 4990, 2048, -1, 4400);
    ok &= check(prompt(1700, {{0, sys}, {10, sys}, {1240, user}, {1690, asst}}), 1690, 1024, -1, 1240);
    ok &= check(prompt(1700, {{0, sys}, {10, sys}, {1240, user}, {1690, asst}}), 1690, 2048, -1, -1);
    ok &= check(prompt(40000, {{0, sys}, {20000, sys}, {35000, user}, {39990, asst}}), 39990, 2048, 20000, 35000);
    ok &= check(prompt(9000, {{0, sys}, {10, sys}, {3000, sys}, {6000, user}, {8990, asst}}), 8990, 2048, -1, 6000);
    ok &= check(prompt(9000, {{0, sys}, {10, sys}, {3000, user}, {5000, sys}, {8990, asst}}), 8990, 2048, -1, 3000);
    ok &= check(prompt(5000, {{0, sys}, {10, sys}, {4990, asst}}), 4990, 2048, -1, -1);
    ok &= check(prompt(5000, {{1, sys}, {11, sys}, {4400, user}, {4990, asst}}), 4990, 2048, -1, -1);
    ok &= check(prompt(6000, {{0, sys}, {4815, sys}, {4823, user}, {5990, asst}}), 5990, 1024, 4815, -1);
    ok &= check(prompt(9000, {{0, sys}, {4815, sys}, {5839, user}, {8990, asst}}), 8990, 1024, 4815, 5839);
    ok &= check(prompt(9000, {{0, sys}, {4815, sys}, {5838, user}, {8990, asst}}), 8990, 1024, 4815, -1);
    ok &= check(prompt(6000, {{0, sys}, {4815, sys}, {4823, user}, {5990, asst}}), 5990, 1024, -1, -1, 4815);
    ok &= check(prompt(9000, {{0, sys}, {4815, sys}, {6000, user}, {8990, asst}}), 8990, 1024, -1, 6000, 4815);
    ok &= check(prompt(9000, {{0, sys}, {4815, sys}, {6000, user}, {8990, asst}}), 8990, 1024, -1, -1, 7000);
    ok &= check(prompt(5000, {{0, sys}, {4990, asst}}), 4990, 2048, -1, -1);
    ok &= check(prompt(5000, {{0, sys}, {10, sys}, {4400, user}, {4990, asst}}), 4990, 0, -1, -1);
    ok &= check({}, 0, 2048, -1, -1);
    {
        ++checks;
        const auto r = root_checkpoint_boundaries(prompt(5000, {{0, sys}, {3000, user}}), 5000, -1, 2048, 0);
        ok &= r.first == -1 && r.system_end == -1 && r.system_run == -1;
    }
    {
        const auto run = [&](const std::vector<int64_t>& ids, int64_t start) {
            ++checks;
            return root_checkpoint_boundaries(ids, 8990, turn, 1024, start).system_run;
        };
        const auto tools = prompt(9000, {{0, sys}, {4815, sys}, {6000, user}, {8990, asst}});
        ok &= run(tools, 0) == 6000 && run(tools, 7000) == 6000;
        ok &= run(prompt(9000, {{0, sys}, {6000, user}, {8990, asst}}), 0) == -1;
    }
    {
        strata::program::SeenPrefixes seen;
        const auto a = prompt(5000, {{0, sys}, {10, sys}, {4400, user}, {4990, asst}});
        auto b = a;
        b[100] += 1;
        auto c = a;
        c[4500] += 1;
        const auto expect = [&](bool got, bool want, const char* what) {
            ++checks;
            if (got != want) std::printf("SeenPrefixes: %s: got %d\n", what, int(got));
            ok &= got == want;
        };
        expect(seen.split(a, 4400, false), false, "first request");
        expect(seen.split(a, 4400, true), false, "its own resumed read");
        expect(seen.split(b, 4400, false), false, "another system prompt");
        expect(seen.split(a, 4399, false), false, "another length");
        expect(seen.split(c, 4400, false), true, "second request");
        expect(seen.split(c, 4400, true), true, "the second request's resumed read");
        seen.used(a, 4400);
        expect(seen.split(a, 4400, false), true, "its used checkpoint was lost");
        expect(seen.split(a, 0, false) || seen.split(a, 5001, false), false, "bad lengths");
        for (int i = 0; i < int(strata::program::SeenPrefixes::kKeep); ++i) {
            auto d = a;
            d[200] += 1 + i;
            seen.split(d, 4400, false);
        }
        expect(seen.split(a, 4400, false), false, "forgotten after kKeep others");
    }
    {
        strata::program::SeenPrefixes seen;
        const auto a = prompt(5000, {{0, sys}, {10, sys}, {4400, user}, {4990, asst}});
        auto b = a;
        b[100] += 1;
        for (const auto& p : {a, b}) {
            std::vector<int> at;
            for (int i = 1; i <= 64; ++i)
                if (seen.split(p, 4400, false)) at.push_back(i);
            ++checks;
            const bool good = at == std::vector<int>{2, 6, 14, 30, 46, 62};
            if (!good) std::printf("SeenPrefixes: lost checkpoints: %zu splits\n", at.size());
            ok &= good;
        }
        seen.used(a, 4400);
        ++checks;
        ok &= seen.split(a, 4400, false) && !seen.split(a, 4400, false);
        seen.used(b, 4399);
        ++checks;
        ok &= !seen.split(b, 4400, false);
    }
    {   // Flash-Next: one system turn holds the effort line, the tools and the client's system prompt; Nano: BOS first, [INST]
        // opens user turns only.  The root is where it was, and there is no second boundary
        constexpr int64_t bos = 1, inst = 3, min = 2048;
        for (const int64_t s : {2047, 2048, 2049, 8400}) {
            const auto fn = prompt(9000, {{0, sys}, {s, user}, {8500, asst}, {8700, user}, {8990, asst}});
            auto nano = std::vector<int64_t>(9000, 7);   // (the text after BOS starts the first two user turns too: 7)
            nano[0] = bos;
            for (const int64_t at : {s, int64_t(8500), int64_t(8700)}) nano[std::size_t(at)] = inst;
            nano[8701] = 8;
            for (const int64_t start : {int64_t(0), s, int64_t(8700)})
                for (const int64_t last : {int64_t(-1), int64_t(8700), int64_t(8990), int64_t(8998), int64_t(8999)}) {
                    checks += 2;
                    const auto f = root_checkpoint_boundaries(fn, last, turn, min, start);
                    const auto n = root_checkpoint_boundaries(nano, last, inst, min, start);
                    ok &= f.first == root_before(fn, last, turn, min, start == 0) && f.system_end == -1 && f.system_run == -1;
                    ok &= n.first == root_before(nano, last, inst, min, start == 0) && n.system_end == -1 && n.system_run == -1;
                }
            ++checks;   // the control: Qwen4's header in front of the same prompt has the second boundary
            ok &= root_checkpoint_boundaries(prompt(9000, {{0, sys}, {20, sys}, {s, user}, {8990, asst}}), 8990, turn, min, 0).system_run == s;
        }
    }
    {   // the start that new chats share ends with the system prompt, also where no checkpoint is taken for its length
        using strata::program::shared_start_end;
        const auto is = [&](const std::vector<int64_t>& ids, int64_t token, int64_t want, const char* what) {
            ++checks;
            const int64_t got = shared_start_end(ids, token);
            if (got != want) std::printf("shared start, %s: %lld (want %lld)\n", what, (long long) got, (long long) want);
            ok &= got == want;
        };
        is(prompt(9000, {{0, sys}, {4540, sys}, {8400, user}, {8990, asst}}), turn, 8400, "Qwen4");
        is(prompt(9000, {{0, sys}, {20, sys}, {900, user}, {5000, asst}, {7000, user}, {8990, asst}}), turn, 900, "Qwen4, short, a later turn");
        is(prompt(9000, {{0, sys}, {4540, user}, {8990, asst}}), turn, 4540, "Qwen4, the client sends no system prompt");
        is(prompt(9000, {{0, sys}, {8400, user}, {8990, asst}}), turn, 8400, "Flash-Next");
        std::vector<int64_t> nano(9000, 7);   // BOS, system prompt, tools, [INST] .. a later [INST]
        nano[0] = 1, nano[8400] = nano[8700] = 3;
        is(nano, 3, 8400, "Nano");
        nano[1] = 3;
        is(nano, 3, 1, "Nano, no system prompt");
        is(nano, -1, -1, "no turn token");
        is(std::vector<int64_t>(9000, 7), turn, -1, "no turns");
    }
    {   // any prompt: the root is where it was
        uint64_t x = 1;
        const auto rnd = [&](uint64_t n) { return int64_t(((x = x * 6364136223846793005ull + 1442695040888963407ull) >> 33) % n); };
        for (int i = 0; i < 200000; ++i) {
            std::vector<int64_t> ids(std::size_t(rnd(24)));
            for (int64_t& t : ids) t = rnd(4);
            const int64_t n = int64_t(ids.size()), last = rnd(uint64_t(n + 1)) - 1, min = rnd(6), start = rnd(3);
            const auto r = root_checkpoint_boundaries(ids, last, 0, min, start);
            const bool good = r.first == root_before(ids, last, 0, min, start == 0) &&
                              (r.system_end < 0 || (r.system_end == r.system_run && r.system_end > start && r.system_end < last));
            if (!good) std::printf("random prompt %d: first %lld\n", i, (long long) r.first);
            ok &= good;
        }
        ++checks;
    }
    {   // new chats of one client, one after the other, and what each of them reads
        using Parts = std::vector<int64_t>;
        const auto expect = [&](Serve& s, const std::vector<int64_t>& ids, int64_t resume, const Parts& want, const char* what) {
            ++checks;
            const Parts got = s.read(ids);
            const bool good = s.resume == resume && got == want;
            if (!good) {
                std::printf("%s: resumed at %lld, parts", what, (long long) s.resume);
                for (const int64_t p : got) std::printf(" %lld", (long long) p);
                std::printf("\n");
            }
            ok &= good;
        };
        const auto chat = [&](int64_t n, std::initializer_list<std::pair<int64_t, int64_t>> turns, int64_t text) {
            auto ids = prompt(n, turns);
            for (int64_t i = 8402; i < 8430; ++i) ids[std::size_t(i)] = text;   // the user's first message
            return ids;
        };
        Serve q{turn, 6, false, {}, {}, {}};
        const auto q1 = [&](int64_t text) { return chat(8443, {{0, sys}, {4540, sys}, {8400, user}, {8440, asst}}, text); };
        expect(q, q1(11), 0, {4540, 8440, 8442}, "Qwen4, first chat");
        expect(q, q1(12), 4540, {8400, 8440, 8442}, "Qwen4, second chat");
        expect(q, q1(13), 8400, {8440, 8442}, "Qwen4, third chat");
        for (int64_t t = 1; t <= 12; ++t) {   // its turns rotate, the header and the system prompt stay
            auto ids = chat(8443 + 100 * t, {{0, sys}, {4540, sys}, {8400, user}, {8440, asst}}, 13);
            for (int64_t k = 1; k <= t; ++k) ids[std::size_t(8440 + 100 * k)] = turn, ids[std::size_t(8441 + 100 * k)] = asst;
            expect(q, ids, 8440 + 100 * (t - 1), {8440 + 100 * t, 8442 + 100 * t}, "Qwen4, a later turn");
        }
        expect(q, q1(14), 8400, {8440, 8442}, "Qwen4, fourth chat after a long one");
        Serve f{turn, 6, false, {}, {}, {}};
        const auto f1 = [&](int64_t text) { return chat(8443, {{0, sys}, {8400, user}, {8440, asst}}, text); };
        expect(f, f1(11), 0, {8400, 8440, 8442}, "Flash-Next, first chat");
        expect(f, f1(12), 8400, {8440, 8442}, "Flash-Next, second chat");
        expect(f, f1(13), 8400, {8440, 8442}, "Flash-Next, third chat");
        Serve a{3, 6, true, {}, {}, {}};
        const auto a1 = [&](int64_t text) {
            auto ids = chat(8443, {}, text);
            ids[0] = 1, ids[8400] = 3;
            return ids;
        };
        expect(a, a1(11), 0, {8400, 8442}, "Nano, first chat");
        expect(a, a1(12), 8400, {8442}, "Nano, second chat");
        expect(a, a1(13), 8400, {8442}, "Nano, third chat");
    }
    if (!ok) return 1;
    std::printf("root_boundary_test OK (%d checks)\n", checks);
}
