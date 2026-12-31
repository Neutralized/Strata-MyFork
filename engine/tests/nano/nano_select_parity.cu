// tests/nano/nano_select_parity.cu - nano_bits_parity's part "select": a prompt's selection without a table of the scores (nano_dsa_select)
// against the two launches a tile it replaces (nano_select_before.cu), byte for byte, on the same queries and keys; then the time of both.
#include "nano_select_before.hpp"
#include "nano_pass2.hpp"
#include "strata/nano/prompt_layout.hpp"
#include "strata/nano/state.hpp"

using namespace strata::nano::nk;
namespace {
using bf = __nv_bfloat16;
constexpr int kTopk = strata::nano::kIdxTopK, kCap = 327680;
constexpr size_t kTable = (size_t) 128 << 20, kRow = strata::nano::prompt::kPromptListRow, kGuard = 65536;

struct Input { bf *q, *w, *k; };

/// The rows pos .. pos + T - 1 as before: as many rows a pair of launches as the table holds.
void before(const Input& in, float* table, int32_t* out, int pos, int T, cudaStream_t st) {
    const int stride = (pos + T + 63) & ~63, rows = (int) std::min<size_t>((size_t) T, kTable / 4 / (size_t) stride / 16 * 16);
    for (int t0 = 0; t0 < T; t0 += rows) {
        const int n = std::min(rows, T - t0);
        nano_dsa_scores_wmma(in.q + (size_t) t0 * 512, in.w + (size_t) t0 * 4, in.k, table, stride, pos + t0, n, st);
        nano_dsa_topk_rows(table, stride, out + (size_t) t0 * kTopk, pos + t0, n, kTopk, st);
    }
}
/// The rows the exact search took after a nano_dsa_select in one part: their lists hold just the picked keys.
int searched(const uint8_t* work, int pos, int T) {
    const size_t room = std::min<size_t>((size_t) strata::nano::prompt::kPromptListKeys, (kRow - 12) / 8);
    std::vector<uint32_t> c((size_t) T);
    CK(cudaMemcpy(c.data(), work + (size_t) T * room * 8 + (size_t) T * 8, c.size() * 4, cudaMemcpyDeviceToHost));
    int n = 0;
    for (int t = 0; t < T; ++t) n += pos + t + 1 > kTopk && c[(size_t) t] == (uint32_t) kTopk;
    return n;
}
}  // namespace

int nano_select_parity() {
    if (!nano_dsa_wmma_on()) { std::printf("select: not a gfx120x card\n"); return 1; }
    nano_pass2::Rig g;
    const float inf = std::numeric_limits<float>::infinity(), nan = std::nanf("");
    const bool was = strata::nano::g_kv_f16;
    nano_dsa_v2_set(15);
    constexpr int TM = 40;
    // The scores of the cases but the first two: head h of every query is 1 at place h, so a key's score is the sum of w[h] * max(0, key[h]).
    const char* names[] = {"random", "random, neighbours alike", "all equal", "sorted up", "sorted down", "16 values", "zeros but 1 in 200", "one huge outlier", "NaN and infinities",
                           "negative", "narrow", "high keys the sample misses", "lists too short beside too long"};
    for (int f = 1; f >= 0; --f) for (int c = 0; c < (int) (sizeof names / sizeof names[0]); ++c) {
        strata::nano::g_kv_f16 = f != 0;
        int32_t* out = (int32_t*) g.alloc((size_t) TM * kTopk * 4);
        float* table = (float*) g.alloc(kTable);
        uint8_t* work = (uint8_t*) g.alloc((size_t) TM * kRow + kGuard);
        std::vector<float> q((size_t) TM * 512, 0.0f), w((size_t) TM * 4, 0.0f), k;
        if (c < 2) {
            q = g.gen(q.size(), 0.6f); w = g.gen(w.size(), 1.0f); k = g.gen((size_t) kCap * 128, 0.6f);
            for (size_t i = 0; i < w.size(); ++i) if (i / 4 % 4 != 0) w[i] = std::fabs(w[i]);   // every fourth row with weights of both signs
            if (c == 1) for (size_t j = 0; j < (size_t) kCap; ++j) if (j % 40 != 0) for (size_t d = 0; d < 128; ++d) k[j * 128 + d] = k[j / 40 * 40 * 128 + d] + 0.05f * k[j * 128 + d];
        } else {
            k.assign((size_t) kCap * 128, 0.0f);
            for (int t = 0; t < TM; ++t) {
                for (int h = 0; h < 4; ++h) q[(size_t) (t * 4 + h) * 128 + (size_t) h] = 1.0f;
                float* x = &w[(size_t) t * 4];
                x[0] = c == 9 ? -1.0f : 1.0f;
                if (c == 3 || c == 4) { x[1] = 1.0f / 128; x[2] = 1.0f / 16384; }
                if (c == 8) { x[0] = t % 5 == 0 ? nan : t % 5 == 1 ? -1.0f : 1.0f; x[1] = t % 5 == 2 ? -1.0f : 1.0f; }
                if (c == 10) x[1] = 0.002f;
                if (c == 12) { x[0] = t % 3 == 0 ? 1.0f : 0.0f; x[1] = t % 3 == 1 ? 1.0f : 0.0f; x[2] = t % 3 == 2 ? 1.0f : 0.0f; }
            }
            const auto z = g.gen((size_t) kCap * 2, 1.0f);
            for (int j = 0; j < kCap; ++j) {
                float* x = &k[(size_t) j * 128];
                const uint32_t r = g.rng();
                const float a = std::fabs(z[(size_t) j * 2]);
                const int s = c == 3 ? j : kCap - 1 - j;
                x[0] = a;
                if (c == 2) x[0] = 1.25f;
                if (c == 3 || c == 4) { x[0] = (float) (s >> 14); x[1] = (float) ((s >> 7) & 127); x[2] = (float) (s & 127); }
                if (c == 5) x[0] = (float) (r % 16) * 0.5f;
                if (c == 6) x[0] = r % 200 == 0 ? a : -a;
                if (c == 7) x[0] = j == 77 ? 60000.0f : -1.0f;
                if (c == 8) { if (r % 50 == 0) x[0] = inf; if (r % 60 < 2) x[1] = inf; if (r % 70 == 0) x[0] = nan; if (r % 45 == 0) x[2] = inf; }   // weight 0 x inf: NaN for these keys only
                if (c == 10) { x[0] = 10.0f; x[1] = a; }
                const bool sampled = (uint32_t) (j & 7) == ((uint32_t) (j >> 3) * 0x9E3779B1u) >> 29;
                if (c == 11 && !sampled && j / 8 % 2 == 0) x[0] = 9.0f + 0.1f * a;
                if (c == 12) { x[0] = sampled ? 9.0f + 0.1f * a : 0.1f * a; x[1] = sampled ? 0.1f * a : 9.0f + 0.1f * a; x[2] = std::fabs(z[(size_t) j * 2 + 1]); }
            }
        }
        const Input in{(bf*) g.up(g.to16(q, f != 0)), (bf*) g.up(g.to16(w, f != 0)), (bf*) g.up(g.to16(k, f != 0))};
        int again = 0, rows = 0;
        for (int kv : {2049, 4094, 4095, 16384, 66000, 131073, 200000, 327680}) for (int T : {1, 5, 16, TM}) {   // the last row sees kv positions
            const int pos = kv - T;
            for (int aim : {0, 40, 9000, 1 << 30}) {   // 40: bounds too high; 9000: lists that run over; 2^30: every key
                if (aim != 0 && T != TM) continue;
                const size_t bytes = (size_t) T * kRow;
                g.same(names[c], {{out, (size_t) T * kTopk * 4, g.RAW, nullptr}, {work + bytes, kGuard, g.RAW, nullptr}},
                       [&] { before(in, table, out, pos, T, g.st); }, [&] { nano_dsa_select(in.q, in.w, in.k, out, pos, T, kTopk, work, bytes, g.st, aim); });
                const int n = searched(work, pos, T);
                if (aim == 0) { again += n; rows += T; }
                else if (kv > 4095 && n == 0) { ++g.bad; std::printf("select %s, %d positions, aim %d: no row took the exact search\n", names[c], kv, aim); }
            }
            if (T == TM)   // less memory than the rows need: several parts
                g.same(names[c], {{out, (size_t) T * kTopk * 4, g.RAW, nullptr}, {work + 17 * kRow, kGuard, g.RAW, nullptr}},
                       [&] { before(in, table, out, pos, T, g.st); }, [&] { nano_dsa_select(in.q, in.w, in.k, out, pos, T, kTopk, work, 17 * kRow, g.st); });
        }
        std::printf("select %s, %-28s exact search for %d of %d rows\n", f ? "fp16" : "bf16", names[c], again, rows);
        if (c >= 11 && again == 0) { ++g.bad; std::printf("select %s: made for the exact search, but no row took it\n", names[c]); }
        g.release();
    }
    g.report("a prompt's selection");
    strata::nano::g_kv_f16 = true;
    {   // a whole call's rows, and the time
        constexpr int TB = 4096;
        int32_t* out = (int32_t*) g.alloc((size_t) TB * kTopk * 4);
        void* area = g.alloc(kTable);   // the table before, the lists now
        auto w = g.gen((size_t) TB * 4, 1.0f);
        for (float& x : w) x = std::fabs(x);
        const Input in{(bf*) g.up(g.to16(g.gen((size_t) TB * 512, 0.6f), true)), (bf*) g.up(g.to16(w, true)), (bf*) g.up(g.to16(g.gen((size_t) kCap * 128, 0.6f), true))};
        for (int kv : {TB, 10000, 66000, 200000, 327680}) for (int T : {12, 256, TB}) {
            const int pos = kv - T;
            auto old = [&] { before(in, (float*) area, out, pos, T, g.st); };
            auto now = [&] { nano_dsa_select(in.q, in.w, in.k, out, pos, T, kTopk, area, kTable, g.st); };
            g.same("a whole call", {{out, (size_t) T * kTopk * 4, g.RAW, nullptr}}, old, now);
            const double a = g.us([&](int) { old(); }, 2), b = g.us([&](int) { now(); }, 2);
            std::printf("select ms, %4d rows at %6d positions: %.2f -> %.2f\n", T, kv, a / 1000, b / 1000);
        }
        g.report("a whole call's selection");
    }
    strata::nano::g_kv_f16 = was;
    return g.bad;
}
