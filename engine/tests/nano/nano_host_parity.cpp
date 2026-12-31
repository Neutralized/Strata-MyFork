// tests/nano/nano_host_parity.cpp - the host's loops against the code they replaced (kept here as it was), bit for bit, on
// random and hostile inputs.  Needs no card:
//   g++ -std=c++20 -O2 -Iinclude tests/nano/nano_host_parity.cpp src/spec/suffix_drafter.cpp -o nano_host_parity -lpthread   (from engine/)
#include "strata/core/conversation_cache.hpp"
#include "strata/core/draft_ids.hpp"
#include "strata/core/host_scan.hpp"
#include "strata/core/profile_rank.hpp"
#include "strata/core/token_list.hpp"
#include "strata/core/window_groups.hpp"
#include "strata/nano/act16.hpp"
#include "strata/nano/load_convert.hpp"
#include "strata/nano/prompt_experts.hpp"
#include "strata/nano/prompt_layout.hpp"
#include "strata/platform/tick.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {
std::mt19937_64 rng(20261222);
int g_bad = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    if (++g_bad <= 20) std::printf("FAILED: %s\n", what);
}
int64_t pick(int64_t lo, int64_t hi) { return lo + (int64_t) (rng() % (uint64_t) (hi - lo + 1)); }
template <class T> bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}
float odd_float() {
    static const float v[] = {0.0f, -0.0f, 1.0f, 2.0f, 1.9999999f, 2.0000002f, 1e-45f, -1e-40f, 65504.0f, 65519.99f, 65520.0f, 1e30f, -65520.0f, 6.1035156e-05f,
                              6.0975552e-05f, 2.9802322e-08f, 2.9802326e-08f, 8.940697e-08f, 1.00048828125f, 1.00146484375f, 3.4028235e38f,
                              std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN(),
                              -std::numeric_limits<float>::quiet_NaN()};
    return v[rng() % (sizeof v / sizeof v[0])];
}
float any_float() {
    if (rng() % 4 == 0) return odd_float();
    uint32_t b = (uint32_t) rng();
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

// ---- the plain scans (host_scan.hpp)
void test_scans() {
    namespace scan = strata::core::scan;
    for (int it = 0; it < 20000; ++it) {
        const size_t n = (size_t) pick(0, it % 50 == 0 ? 3000 : 70), off = (size_t) pick(0, 7);
        const int64_t limit = it % 9 == 0 ? pick(1, 5) : it % 7 == 0 ? INT32_MAX : 131072;
        std::vector<int32_t> a(n + 8), b, r(n + 8);
        std::vector<int64_t> w(n + 8);
        for (auto& x : a) x = (int32_t) pick(0, limit - 1);
        for (auto& x : r) x = (int32_t) (rng() % 3 == 0 ? pick(0, 900) : rng() % 2 ? -1 : INT32_MIN + (int32_t) (rng() % 3));
        b = a;
        for (size_t i = 0; i < a.size(); ++i) w[i] = a[i];
        for (int c = (int) pick(0, 2); c > 0 && n > 0; --c) {   // a difference that only the high half shows, among others
            const size_t i = off + (size_t) pick(0, (int64_t) n - 1) - (rng() % 2 ? off : 0);
            const int64_t odd[] = {-1, limit, limit - 1, INT64_MIN, INT64_MAX, (int64_t) a[i] + (1ll << 32), (int64_t) a[i] - (1ll << 32), INT32_MAX, INT32_MIN};
            w[i] = odd[rng() % 9];
            b[i] = (int32_t) w[i];
        }
        const size_t len = std::min(n, a.size() - off);
        auto old_outside = [&](const auto* t) { for (size_t i = 0; i < len; ++i) if (t[i] < 0 || (int64_t) t[i] >= limit) return i; return len; };
        check(scan::first_outside(w.data() + off, len, limit) == old_outside(w.data() + off), "first_outside int64");
        check(scan::first_outside(b.data() + off, len, limit) == old_outside(b.data() + off), "first_outside int32");
        size_t p = 0;
        while (p < len && a[off + p] == b[off + p]) ++p;
        check(scan::common_prefix(a.data() + off, b.data() + off, len) == p, "common_prefix int32/int32");
        p = 0;
        while (p < len && (int64_t) a[off + p] == w[off + p]) ++p;
        check(scan::common_prefix(a.data() + off, w.data() + off, len) == p, "common_prefix int32/int64");
        std::vector<int32_t> na(len + 1, 77), nb(len + 1, 77);
        for (size_t i = 0; i < len; ++i) na[i] = (int32_t) w[off + i];
        scan::narrow(w.data() + off, len, nb.data());
        check(same_bits(na, nb), "narrow");
        std::vector<int> ea, eb;
        for (size_t e = 0; e < len; ++e) if (r[off + e] < 0) ea.push_back((int) e);
        scan::each_negative(r.data() + off, (int) len, [&](int e) { eb.push_back(e); });
        check(ea == eb && scan::count_negative(r.data() + off, (int) len) == (int) ea.size(), "each_negative / count_negative");
        ea.clear(); eb.clear();
        for (size_t e = 0; e < len; ++e) if (r[off + e] > 0) ea.push_back((int) e);
        for (int k = 0; k < (int) len; k += 64) scan::each_bit(scan::positive_bits(r.data() + off + k, std::min(64, (int) len - k)), k, [&](int e) { eb.push_back(e); });
        check(ea == eb, "positive_bits");
    }
}

// ---- the routing counts of one adaptive round
void test_usage() {
    for (int it = 0; it < 3000; ++it) {
        const size_t n = (size_t) pick(0, 700);
        const float decay = it % 5 == 0 ? 1.0f : 0.97f;
        std::vector<float> u0(n);
        std::vector<double> h0(it % 3 == 0 ? 0 : n);
        for (auto& x : u0) x = it % 2 ? any_float() : (float) pick(0, 300) * 0.37f;
        for (auto& x : h0) x = (double) pick(0, 1 << 30) * 1e-3;
        std::vector<float> u1 = u0, s1(n);
        std::vector<double> h1 = h0;
        std::vector<float> snap = u0;   // the old three passes
        for (size_t i = 0; i < h0.size(); ++i) h0[i] += (double) snap[i];
        for (float& v : u0) v *= decay;
        strata::core::scan::usage_round(u1.data(), n, h1.empty() ? nullptr : h1.data(), decay, s1.data());
        bool ok = same_bits(snap, s1);
        for (size_t i = 0; i < n; ++i) ok = ok && ((std::isnan(u0[i]) && std::isnan(u1[i])) || std::memcmp(&u0[i], &u1[i], 4) == 0);
        for (size_t i = 0; i < h0.size(); ++i) ok = ok && ((std::isnan(h0[i]) && std::isnan(h1[i])) || h0[i] == h1[i]);
        check(ok, "usage_round");
    }
}

// ---- which experts an adaptive round looks at, in order
void test_candidates() {
    namespace scan = strata::core::scan;
    for (int it = 0; it < 4000; ++it) {
        const int ne = it % 4 == 0 ? (int) pick(1, 200) : 512;
        std::vector<int32_t> r((size_t) ne);
        std::vector<float> u((size_t) ne);
        for (auto& x : r) x = rng() % 3 ? (int32_t) pick(0, 900) : -1;
        for (auto& x : u) x = rng() % 8 == 0 ? odd_float() : (float) pick(0, 9) * 0.5f;
        std::vector<int> c0, v0, c1, v1;
        for (int e = 0; e < ne; ++e) { if (r[(size_t) e] < 0) { if (u[(size_t) e] >= 2.0f) c0.push_back(e); } else v0.push_back(e); }
        for (int b = 0; b < ne; b += 64) {
            const int nb = std::min(64, ne - b);
            const uint64_t all = nb == 64 ? ~0ull : (1ull << nb) - 1, neg = scan::negative_bits(r.data() + b, nb);
            scan::each_bit(neg & scan::at_least_bits(u.data() + b, nb, 2.0f), b, [&](int e) { c1.push_back(e); });
            scan::each_bit(all & ~neg, b, [&](int e) { v1.push_back(e); });
        }
        check(c0 == c1 && v0 == v1, "adaptive candidates");
    }
}

// ---- a window's entries by expert
void test_groups() {
    strata::core::SeenExperts seen;
    for (int it = 0; it < 30000; ++it) {
        const int64_t k = it % 5 == 0 ? pick(1, 16) : 10, n = std::min<int64_t>(256, k * pick(1, 16)), ne = it % 11 == 0 ? 7 : 512;
        std::vector<int32_t> ids((size_t) n);
        const int64_t range = it % 3 == 0 ? 6 : ne - 1;
        for (auto& e : ids) e = (int32_t) pick(0, std::min(range, ne - 1));
        if (it % 6 == 0) for (int j = 0; j < 5; ++j) { const int32_t odd[] = {-1, (int32_t) ne, INT32_MIN, INT32_MAX}; ids[(size_t) pick(0, n - 1)] = odd[rng() % 4]; }
        if (it == 100) seen.now = UINT32_MAX - 1;   // the round counter's wrap
        int64_t distinct0[256], first_of[256], distinct1[256];
        int nd0 = 0;
        for (int64_t i = 0; i < n; ++i) {   // as it was
            first_of[i] = i;
            for (int64_t j = 0; j < i; ++j)
                if (ids[(size_t) j] == ids[(size_t) i]) { first_of[i] = first_of[j]; break; }
            if (first_of[i] == i) distinct0[nd0++] = i;
        }
        int16_t next_of[256], q_of[256], last[256];
        const int nd1 = strata::core::group_entries(ids.data(), n, ne, seen, distinct1, next_of, q_of, last);
        bool ok = nd0 == nd1 && std::equal(distinct0, distinct0 + nd0, distinct1);
        for (int q = 0; ok && q < nd0; ++q) {
            std::vector<int64_t> a, b;
            for (int64_t i = distinct0[q]; i < n; ++i) if (first_of[i] == distinct0[q]) a.push_back(i);
            for (int64_t i = distinct1[q]; i >= 0; i = next_of[i]) { b.push_back(i); ok = ok && q_of[i] == q; }
            ok = ok && a == b;
        }
        check(ok, "group_entries");
        // the CPU's experts, each once, in order
        std::vector<int64_t> m0, m1;
        std::vector<int32_t> kind((size_t) n);
        for (auto& x : kind) x = (int32_t) pick(-2, 1);
        for (int64_t i = 0; i < n; ++i)
            if (kind[(size_t) i] == -1 && ids[(size_t) i] >= 0 && ids[(size_t) i] < ne && std::find(m0.begin(), m0.end(), (int64_t) ids[(size_t) i]) == m0.end()) m0.push_back(ids[(size_t) i]);
        seen.start((size_t) ne);
        for (int64_t i = 0; i < n; ++i)
            if (kind[(size_t) i] == -1 && ids[(size_t) i] >= 0 && ids[(size_t) i] < ne && seen.meet((size_t) ids[(size_t) i], (int) m1.size()) == (int) m1.size()) m1.push_back(ids[(size_t) i]);
        check(m0 == m1, "the CPU's experts");
    }
}

// ---- the activation rows: all rows widened, then copied, against a row widened in place
void test_widen() {
    std::vector<uint16_t> h(65536);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (uint16_t) i;
    std::vector<float> a(h.size()), b(h.size() + 1);
    strata::nano::act16_widen(h.data(), h.size(), a.data());
    for (size_t t = 0; t + 768 <= h.size(); t += 768) strata::nano::act16_widen(h.data() + t, 768, b.data() + t);
    check(std::memcmp(a.data(), b.data(), (h.size() / 768) * 768 * 4) == 0, "act16_widen by rows");
}

// ---- a Q8_0 row to fp16: the scalar path (d * q, float_to_half) is the reference; every scale, every code
void test_q8_row() {
    using namespace strata::nano;
    constexpr int N = 128;
    std::vector<uint8_t> row(N / 32 * 34);
    uint16_t want[N], got[N + 8];
    for (int it = 0; it < 65536 + 20000; ++it) {
        for (auto& b : row) b = (uint8_t) rng();
        for (int b = 0; b < N / 32; ++b) {
            uint16_t s = it < 65536 ? (uint16_t) it : (uint16_t) (rng() % 0x5C00 | (rng() % 2 ? 0x8000 : 0));   // every code; then a usual row
            if (it < 65536 && b != it % 4) s = (uint16_t) (rng() % 0x5C00);   // with one unusual block among usual ones
            if (it >= 80000 && b == N / 32 - 1) s = (uint16_t) (0x5C00 + rng() % 0x2400);   // the last block alone
            std::memcpy(row.data() + b * 34, &s, 2);
        }
        for (int b = 0; b < N / 32; ++b) {
            uint16_t s;
            std::memcpy(&s, row.data() + b * 34, 2);
            for (int j = 0; j < 32; ++j) want[b * 32 + j] = float_to_half(half_to_float(s) * (float) (int8_t) row[(size_t) (b * 34 + 2 + j)]);
        }
        std::memset(got, 0xAB, sizeof got);
        act16_q8_0_row(row.data(), N, got);
        bool ok = got[N] == 0xABAB;
        for (int i = 0; i < N; ++i) ok = ok && got[i] == want[i];
        check(ok, "act16_q8_0_row");
    }
}

// ---- what the card makes of a Q8_0 row now (nano_joined.cu nano_token_streams), every scale times every int8: the F32 product is the exact
// one, and the fp16 it was rounded to before is not
void test_token_product() {
    using namespace strata::nano;
    size_t usual = 0, rounded = 0;
    bool exact = true;
    double worst = 0;
    for (int s = 0; s < 65536; ++s) {
        const int e = (s >> 10) & 31, m = s & 1023;
        if (e == 31) continue;   // infinities and NaN: no product to hold
        const double a = (e ? std::ldexp(1024 + m, e - 25) : std::ldexp(m, -24)) * (s & 0x8000 ? -1 : 1);
        const float d = half_to_float((uint16_t) s);
        exact = exact && (double) d == a;
        for (int q = -128; q < 128; ++q) {
            const double want = a * q;
            const float got = d * (float) q;
            exact = exact && (double) got == want && std::signbit(got) == std::signbit(want);
            if (e < 12 || e > 16 || q == 0) continue;
            const double old = half_to_float(float_to_half(got));
            ++usual;
            rounded += old != want;
            worst = std::max(worst, std::fabs(old / want - 1));
        }
    }
    check(exact, "scale * int8 in F32 is the exact product");
    check(rounded > usual / 2 && worst > 0x1p-12 && worst <= 0x1p-11, "the fp16 row was a rounded product");
    std::printf("             fp16 rounded %zu of %zu products, by up to %.2e of the value\n", rounded, usual, worst);
}

// ---- F32 to fp16 by eight: against float_to_half, over the floats' bit patterns (all of them with --full)
bool g_full = false;
void test_narrow() {
    using namespace strata::nano;
    const uint64_t step = g_full ? 1 : 97;
    float in[4096];
    uint16_t out[4096];
    size_t k = 0;
    auto flush = [&](size_t n) {
        act16_narrow(in, n, out);
        for (size_t i = 0; i < n; ++i) if (out[i] != float_to_half(in[i])) { check(false, "act16_narrow"); break; }
    };
    for (uint64_t b = 0; b < 1ull << 32; b += step) {
        const uint32_t u = (uint32_t) b;
        std::memcpy(&in[k++], &u, 4);
        if (k == 4096) { flush(k); k = 0; }
    }
    if (k > 0) flush(k);
    for (size_t n : {1, 7, 8, 15, 768}) { for (size_t i = 0; i < n; ++i) in[i] = any_float(); flush(n); }
}

// ---- a prompt layer's entries by expert, and the experts it uses (prefill.cpp begin_cb)
void test_prompt_groups() {
    constexpr int kE = 512, kK = 10;
    std::vector<int32_t> at, used;
    for (int it = 0; it < 400; ++it) {
        const int64_t ne = pick(1, 600) * kK;
        std::vector<int32_t> ids((size_t) ne);
        const int64_t range = it % 3 == 0 ? pick(1, 20) : kE;
        for (auto& e : ids) e = (int32_t) pick(0, range - 1);
        if (it % 7 == 0) ids[(size_t) pick(0, ne - 1)] = rng() % 2 ? -1 : kE;
        std::vector<int32_t> cnt0(kE, 0), off0(kE + 1, 0), order0((size_t) ne, 0), used0;
        bool good = true;
        for (int64_t i = 0; i < ne && good; ++i) {
            const int32_t e = ids[(size_t) i];
            if (e < 0 || e >= kE) good = false; else ++cnt0[(size_t) e];
        }
        check((strata::core::scan::first_outside(ids.data(), (size_t) ne, kE) == (size_t) ne) == good, "the prompt's id test");
        if (!good) continue;
        for (int e = 0; e < kE; ++e) off0[(size_t) e + 1] = off0[(size_t) e] + cnt0[(size_t) e];
        { std::vector<int32_t> a(off0.begin(), off0.end() - 1); for (int64_t i = 0; i < ne; ++i) order0[(size_t) a[(size_t) ids[(size_t) i]]++] = (int32_t) i; }
        for (int e = 0; e < kE; ++e) if (cnt0[(size_t) e] != 0) used0.push_back(e);
        std::vector<int32_t> order1((size_t) ne);
        at.assign(off0.begin(), off0.end() - 1);
        for (int64_t i = 0; i < ne; ++i) order1[(size_t) at[(size_t) ids[(size_t) i]]++] = (int32_t) i;
        used.clear();
        for (int b = 0; b < kE; b += 64)
            strata::core::scan::each_bit(strata::core::scan::positive_bits(cnt0.data() + b, std::min(64, kE - b)), b, [&](int e) { used.push_back(e); });
        check(order0 == order1 && used0 == used, "the prompt's grouping");
    }
}

// ---- the order of a layer's copies (copy_ready_first): each blob once, the ring's in order, the end word at the first failure; and on a
// model of the card's link and the host threads the last copy lands no later than in the order of the ids, where a blob that was not
// prepared yet held every pinned one behind it
struct CopyModel {
    static constexpr int kRing = 16, kThreads = 8;
    double link_ms, host_ms, call_ms;        // one blob over the link, one host copy, queueing one copy
    double now = 0, link = 0;                // the launching thread's clock; the link is busy until
    std::vector<double> landed, ready, threads = std::vector<double>(kThreads, 0.0), ends;
    CopyModel(double l, double h, double c) : link_ms(l), host_ms(h), call_ms(c) {}
    double ready_at(int j) {                 // (blob j - 1 has been queued; the model gives every copy its own end)
        while ((int) ready.size() <= j) {
            const size_t i = ready.size();
            auto th = std::min_element(threads.begin(), threads.end());
            *th = std::max(*th, i >= (size_t) kRing ? landed[i - kRing] : 0.0) + host_ms;
            ready.push_back(*th);
        }
        return ready[(size_t) j];
    }
    void queue() { now += call_ms; link = std::max(link, now) + link_ms; ends.push_back(link); }
    void ring(int j) { now = std::max(now, ready_at(j)); queue(); landed.push_back(link); }
};
void test_copy_order() {
    double sum_old = 0, sum_new = 0, worst = 0;
    for (int it = 0; it < 1500; ++it) {
        const int n = (int) pick(1, 460), p = it % 6 == 0 ? 0 : it % 6 == 1 ? 100 : (int) pick(1, 99);
        std::vector<char> pin((size_t) n);
        int n_ring = 0, n_pin = 0;
        for (auto& x : pin) { x = pick(0, 99) < p; ++(x ? n_pin : n_ring); }
        const double link = 0.06 + 0.02 * (double) pick(0, 12), host = 0.3 + 0.1 * (double) pick(0, 25), call = 0.002 * (double) pick(1, 5);
        CopyModel a(link, host, call), b(link, host, call);
        int j = 0;
        for (const char x : pin) { if (x) a.queue(); else a.ring(j++); }
        int next_ring = 0, next_pin = 0, waits = 0;
        bool order = true;
        const bool done = strata::nano::copy_ready_first(
            n_ring, n_pin, [&](int k) { return b.ready_at(k) <= b.now; }, [&] { return b.ends.size() < 4 || b.ends[b.ends.size() - 4] <= b.now; },
            [&](int k) { order = order && k == next_ring++; b.ring(k); return true; }, [&](int k) { order = order && k == next_pin++; b.queue(); return true; },
            [&] { b.now += 0.001; ++waits; return true; });
        check(done && order && next_ring == n_ring && next_pin == n_pin, "copy order: every blob once, each kind in its order");
        if (n_ring == 0) check(a.link == b.link && waits == 0, "copy order: pinned ones only, as before");
        check(b.link <= a.link + 0.02, "copy order: the last copy lands later than in the ids' order");
        sum_old += a.link;
        sum_new += b.link;
        worst = std::max(worst, b.link - a.link);
        // a failure ends it at once
        const int stop = (int) pick(1, n);
        int calls = 0;
        auto one = [&](int) { return ++calls < stop; };
        check(!strata::nano::copy_ready_first(n_ring, n_pin, [&](int) { return rng() % 2 == 0; }, [&] { return rng() % 2 == 0; }, one, one, [] { return true; }) && calls == stop, "copy order: a failure ends it");
    }
    std::printf("  model of a layer's copies: %.1f -> %.1f ms on average, at worst %.2f ms later\n", sum_old / 1500, sum_new / 1500, worst);
}

// ---- the copies' ends (CopyGroups): every copy ends in one group, in order, no group above its size; `landed` never runs ahead of the
// ends that are done, and with everything done nothing is pending
void test_copy_groups() {
    for (int it = 0; it < 1500; ++it) {
        strata::nano::CopyGroups g;
        g.head = g.tail = pick(0, 100);                                      // (the events go on from layer to layer)
        g.size = (int) pick(1, 16);
        g.most = (int) pick(1, 40);
        std::vector<int64_t> upto_of(strata::nano::CopyGroups::kEnds, 0);   // event -> the copies it stands for
        int64_t card = 0;                                                    // copies the card has done
        auto done = [&](int e) { return upto_of[(size_t) e] <= card; };
        auto close = [&] {
            const int64_t before = g.closed;
            const int e = g.close();
            check(e >= 0 && e < strata::nano::CopyGroups::kEnds && g.closed == g.queued && g.closed - before <= g.size, "copy groups: a group's size");
            upto_of[(size_t) e] = g.closed;
        };
        for (int k = 0, n = (int) pick(1, 600); k < n; ++k) {
            if (rng() % 4 != 0) { ++g.queued; if (g.full()) close(); }
            else if (g.open() && !g.pending(done)) close();
            if (rng() % 3 == 0) card = std::max(card, (int64_t) pick(card, g.queued));
            const bool room = g.room(done);
            check(g.landed <= card && g.landed <= g.closed && g.queued - g.closed < g.size, "copy groups: what is known to be done");
            check(!room || g.queued - card < g.most, "copy groups: room only with few copies on their way");
        }
        if (g.open()) close();
        card = g.queued;
        check(!g.pending(done) && !g.open() && g.landed == g.queued && g.room(done), "copy groups: all done");
    }
}

// ---- the order, the groups and a ring of any size together, as issue() puts them together: no blob is prepared before the copy that read
// its buffer has ended, nothing waits forever, every ring blob gets an end
void test_copy_ring() {
    for (int it = 0; it < 1500; ++it) {
        const int ring = (int) pick(2, 24), n_ring = (int) pick(0, 200), n_pin = (int) pick(0, 200);
        strata::nano::CopyGroups g;
        std::vector<int64_t> upto_of(strata::nano::CopyGroups::kEnds, 0), end_of((size_t) n_ring, -1), at((size_t) n_ring, 0);
        int64_t card = 0;                    // copies the card has done
        int prepared = 0, ring_n = 0, ring_open = 0, turns = 0;
        auto step = [&] {                    // the card and the host threads go on
            if (rng() % 2 == 0 && card < g.queued) ++card;
            while (prepared < n_ring && rng() % 3 != 0) {
                if (prepared >= ring) {
                    const int64_t end = end_of[(size_t) (prepared - ring)];
                    if (end < 0 || end > card) break;
                    check(at[(size_t) (prepared - ring)] <= card, "copy ring: a buffer is filled while its copy runs");
                }
                ++prepared;
            }
        };
        auto done = [&](int e) { return upto_of[(size_t) e] <= card; };
        auto close = [&] {
            upto_of[(size_t) g.close()] = g.queued;
            for (; ring_open < ring_n; ++ring_open) end_of[(size_t) ring_open] = g.closed;
            return true;
        };
        const bool ok = strata::nano::copy_ready_first(
            n_ring, n_pin, [&](int j) { step(); return j < prepared; }, [&] { return g.room(done); },
            [&](int j) { at[(size_t) j] = ++g.queued; ring_n = j + 1; return ring_n == n_ring || g.full() ? close() : true; },
            [&](int) { if (ring_n < n_ring) { ++g.queued; if (g.full()) (void) close(); } return true; },
            [&] { if (g.open() && !g.pending(done)) return close(); return ++turns < 1000000; });
        check(ok && ring_n == n_ring && ring_open == n_ring, "copy ring: every blob goes and gets its end");
    }
}

// ---- a prompt's group tables: the groups of the old tables, those on the card first, the others in the old order
void test_group_tables() {
    constexpr int kE = 512, kK = 10;
    static uint8_t mem[kE];
    for (int it = 0; it < 1500; ++it) {
        const int64_t ne = pick(1, 700) * kK;
        const int n_rounds = it % 3 == 0 ? 1 : (int) pick(1, 5);
        const bool landed = rng() % 2 == 0;
        std::vector<int32_t> ids((size_t) ne), cnt(kE), off(kE + 1), order((size_t) ne), used, rnd(kE);
        std::vector<int8_t> kind(kE);
        std::vector<const uint8_t*> eptr(kE);
        const int64_t range = it % 4 == 0 ? pick(1, 12) : kE;
        const int only = it % 5 == 0 ? (int) pick(1, 4) : 0;
        for (auto& x : ids) { x = (int32_t) pick(0, range - 1); ++cnt[(size_t) x]; }
        for (int e = 0; e < kE; ++e) {
            off[(size_t) e + 1] = off[(size_t) e] + cnt[(size_t) e];
            eptr[(size_t) e] = mem + e;
            if (cnt[(size_t) e] == 0) continue;
            used.push_back(e);
            kind[(size_t) e] = (int8_t) (only ? only : pick(1, 4));
            if (kind[(size_t) e] == 3) rnd[(size_t) e] = (int32_t) pick(0, n_rounds - 1);
        }
        std::vector<int32_t> at(off.begin(), off.end() - 1);
        for (int64_t i = 0; i < ne; ++i) order[(size_t) at[(size_t) ids[(size_t) i]]++] = (int32_t) i;
        struct Tab { std::vector<unsigned long long> p; std::vector<int32_t> s, c, t, d, first; };
        const size_t cap = (size_t) ne + kE + 2;
        auto tab = [&] { return Tab{std::vector<unsigned long long>(cap), std::vector<int32_t>(cap), std::vector<int32_t>((size_t) n_rounds + 1), std::vector<int32_t>(cap), std::vector<int32_t>(cap), {}}; };
        Tab o = tab(), w = tab();
        int64_t g = 0, ei = 0;   // the old loop
        o.first.assign((size_t) n_rounds + 1, 0);
        for (int r = 0; r < n_rounds; ++r) {
            o.first[(size_t) r] = (int32_t) g;
            for (const int32_t e : used) {
                const int8_t k = kind[(size_t) e];
                if (k == 4) continue;
                if (r == 0 ? (k == 3 && rnd[(size_t) e] != 0) : (k != 3 || rnd[(size_t) e] != r)) continue;
                for (int32_t a = off[(size_t) e]; a < off[(size_t) e + 1]; a += 8) {
                    const int32_t b = std::min(a + 8, off[(size_t) e + 1]);
                    o.p[(size_t) g] = (unsigned long long) (uintptr_t) eptr[(size_t) e];
                    o.s[(size_t) g] = (int32_t) ei;
                    ++g;
                    for (int32_t q = a; q < b; ++q, ++ei) { o.t[(size_t) ei] = order[(size_t) q] / kK; o.d[(size_t) ei] = order[(size_t) q]; }
                }
            }
            o.c[(size_t) r] = (int32_t) (g - o.first[(size_t) r]);
        }
        o.first[(size_t) n_rounds] = (int32_t) g;
        o.s[(size_t) g] = (int32_t) ei;
        const strata::nano::PromptGroups t{w.p.data(), w.s.data(), w.t.data(), w.d.data()};
        const int32_t n = strata::nano::group_prompt_experts(used, kind.data(), rnd.data(), off.data(), order.data(), eptr.data(), n_rounds, landed, kK, t, w.first);
        check(n == ei && w.first.back() == g && w.s[(size_t) g] == ei, "group tables: as many groups and entries");
        const int32_t early = w.first[0];
        check(w.first[1] == o.c[0], "group tables: the groups in front of round 0 and round 0's");
        auto group = [&](const Tab& x, int64_t i) {
            std::vector<int64_t> v{(int64_t) x.p[(size_t) i]};
            for (int32_t q = x.s[(size_t) i]; q < x.s[(size_t) i + 1]; ++q) { v.push_back(x.t[(size_t) q]); v.push_back(x.d[(size_t) q]); }
            return v;
        };
        std::vector<std::vector<int64_t>> a, b;
        for (int64_t i = 0; i < o.first[1]; ++i) {   // the old round 0 in its order: first what is there, then the rest
            const int8_t k = kind[(size_t) (o.p[(size_t) i] - (unsigned long long) (uintptr_t) mem)];
            if (k == 1 || (k == 2 && landed)) a.push_back(group(o, i));
        }
        check((int64_t) a.size() == early, "group tables: only blobs on the card in front");
        for (int64_t i = 0; i < o.first[1]; ++i) {
            const int8_t k = kind[(size_t) (o.p[(size_t) i] - (unsigned long long) (uintptr_t) mem)];
            if (!(k == 1 || (k == 2 && landed))) a.push_back(group(o, i));
        }
        for (int64_t i = o.first[1]; i < g; ++i) a.push_back(group(o, i));
        for (int64_t i = 0; i < g; ++i) b.push_back(group(w, i));
        check(a == b, "group tables: the same groups");
        for (int r = 1; r < n_rounds; ++r) check(w.first[(size_t) r] == o.first[(size_t) r], "group tables: the later rounds");
        // the batches: every group once and in order, no expert cut, none over the buffer, none that the next one's first expert still fitted
        const int64_t T = ne / kK, planned = (int64_t) strata::nano::prompt::prompt_inter_rows(T);
        const int64_t rows = std::max<int64_t>(*std::max_element(cnt.begin(), cnt.end()), it % 2 == 0 ? planned : pick(8, 1500));   // (a real token's experts differ: never more than T entries of one)
        std::vector<int32_t> cut, of;
        strata::nano::batch_prompt_groups(w.p.data(), w.s.data(), w.first, rows, cut, of);
        check(cut.front() == 0 && cut.back() == g && of.size() == (size_t) n_rounds + 1 && of.back() == (int32_t) cut.size() - 1, "batches: all groups");
        check(rows < 4 * T || cut.size() - 1 <= (size_t) strata::nano::prompt::kPromptMaxBatches, "batches: more than the table holds");
        for (size_t r = 0; r < of.size(); ++r) check(cut[(size_t) of[r]] == w.first[r], "batches: a round begins a batch");
        for (size_t b = 0; b + 1 < cut.size(); ++b) {
            const int32_t c0 = cut[b], c1 = cut[b + 1];
            check(c1 > c0 && w.s[(size_t) c1] - w.s[(size_t) c0] <= rows, "batches: over the buffer");
            if (std::find(of.begin(), of.end(), (int32_t) b + 1) != of.end()) continue;   // (a round's last)
            int32_t run = c1 + 1;
            while (run < g && w.p[(size_t) run] == w.p[(size_t) c1]) ++run;
            check(w.p[(size_t) c1] != w.p[(size_t) c1 - 1] && w.s[(size_t) run] - w.s[(size_t) c0] > rows, "batches: an expert cut, or room left");
        }
    }
}

// ---- a request's token line (token_list.hpp); the parser it replaces, verbatim
bool old_parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err) {
    out.clear();
    if (s == nullptr) { err = "token list was empty"; return false; }
    const size_t slen = std::strlen(s);
    if (slen >= 64) out.reserve(slen / 5);
    const char* p = s;
    const char* const end = s + slen;
    auto is_delim = [](unsigned char c) {
        return c == ',' || c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
    };
    while (p < end) {
        while (p < end && is_delim((unsigned char) *p)) ++p;
        if (p >= end) break;
        const char* tok_start = p;
        while (p < end && !is_delim((unsigned char) *p)) ++p;
        int32_t id = 0;
        const auto parsed = std::from_chars(tok_start, p, id);
        if (parsed.ec != std::errc{} || parsed.ptr != p || id < 0) {
            err = "invalid token id: expected an integer in [0, 2147483647]";
            out.clear();
            return false;
        }
        out.push_back(id);
    }
    if (out.empty()) { err = "token list was empty"; return false; }
    return true;
}
void parse_both(const std::string& s) {
    // an exact heap copy, so that a read past the end is seen by the address sanitizer
    std::vector<char> text(s.begin(), s.end());
    text.push_back('\0');
    std::vector<int64_t> a{5}, b{6};
    std::string ea = "-", eb = "-";
    const bool ra = old_parse_i64_list(text.data(), a, ea), rb = strata::core::parse_i64_list(text.data(), b, eb);
    check(ra == rb && a == b && ea == eb, "the token line's parser");
}
void test_parse() {
    for (const char* s : {"", ",", "0", "00000001", "0000001,", "12345678,1", "2147483647", "2147483648", "-1", "-0", "+1", "1-", "1,,2", "1.5", "9999999 ", "99999999 ",
                          "2147483647,00000000000000000002,3", "1234567\x80", "1234567,\x80", "12345/67", "12345:67,1", "123\x01""456,", "\v1\f2\r3\t4\n5 6"}) parse_both(s);
    for (int v = 0; v < 10'000'000; v += g_full ? 1 : 97) {
        char t[32];
        const int k = std::snprintf(t, sizeof t, "%d,1234567", v);
        int d = 0;
        check(strata::core::short_digits(t, d) == v && d == k - 8, "short_digits");
    }
    const std::string odd = std::string(",, \t\n\r\v\f0123456789/:-+.xe") + "\x80\xff\x01\xb0\xb9";
    for (int it = 0; it < 200'000; ++it) {
        std::string s;
        const int kind = (int) pick(0, 3), toks = (int) pick(0, 24);
        for (int i = 0; i < toks; ++i) {
            s += std::to_string(kind == 3 ? pick(0, 3'000'000'000ll) : pick(0, 1) ? pick(0, 262143) : pick(0, 20));
            s += kind == 1 ? odd[(size_t) pick(0, 7)] : ',';
        }
        if (kind == 2) for (int c = (int) pick(1, 3); c > 0 && !s.empty(); --c) s[(size_t) pick(0, (int64_t) s.size() - 1)] = odd[(size_t) pick(0, (int64_t) odd.size() - 1)];
        if (pick(0, 1) && !s.empty()) s.pop_back();
        parse_both(s);
    }
}

// ---- the suffix drafter; the one it replaces, verbatim
class OldSuffixDrafter {
public:
    static constexpr int WAYS = 4;
    explicit OldSuffixDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19)
        : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)) {
        size_t cap = 1;
        while (cap < capacity_tokens * 2) cap <<= 1;
        table_.assign(cap, Slot{});
        mask_ = cap - 1;
        hist_.reserve(capacity_tokens);
    }
    void reset() {
        hist_.clear();
        std::fill(table_.begin(), table_.end(), Slot{});
        last_match_ = 0;
    }
    void append(const int32_t* tokens, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            hist_.push_back(tokens[i]);
            const size_t end = hist_.size() - 1;
            if (end < 2) continue;
            Slot* s = find_slot(key_at(end), true);
            if (s == nullptr) continue;
            for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
            s->pos[0] = (uint32_t) end;
            if (s->n < WAYS) ++s->n;
        }
    }
    int propose(int max_k, int32_t* out) {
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
            if (p >= cur) continue;
            int len = 0;
            while (len < max_match_ && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
            if (len > best_len) { best_len = len; best_end = p; }
        }
        if (best_len < min_match_) return 0;
        last_match_ = best_len;
        int k = 0;
        for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
        return k;
    }
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
        if (n_extra <= 0) return propose(max_k, out);
        const size_t n0 = hist_.size();
        hist_.insert(hist_.end(), extra, extra + n_extra);
        const int k = propose(max_k, out);
        hist_.resize(n0);
        return k;
    }
    int last_match() const { return last_match_; }
    const std::vector<int32_t>& history() const { return hist_; }

private:
    struct Slot { uint64_t key = 0; uint32_t pos[WAYS] = {}; uint8_t n = 0; };
    static uint64_t mix(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ull;
        return x ^ (x >> 33);
    }
    uint64_t key_at(size_t end) const {
        const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
        return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
    }
    Slot* find_slot(uint64_t key, bool insert) {
        for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
            Slot& s = table_[i];
            if (s.key == key) return &s;
            if (s.key == 0) {
                if (!insert) return nullptr;
                s.key = key;
                return &s;
            }
        }
        return nullptr;
    }
    int min_match_, max_match_;
    std::vector<int32_t> hist_;
    std::vector<Slot> table_;
    size_t mask_ = 0;
    int last_match_ = 0;
};
void test_suffix() {
    for (int run = 0; run < 60; ++run) {
        const int mn = (int) pick(1, 5), mx = (int) pick(1, 70);
        const size_t cap = run % 3 == 0 ? (size_t) pick(4, 40) : 2000;   // a table that fills up, too
        OldSuffixDrafter a(mn, mx, cap);
        strata::spec::SuffixDrafter b(mn, mx, cap);
        for (int req = 0; req < 6; ++req) {
            a.reset();
            b.reset();
            const int64_t vocab = pick(0, 2) == 0 ? 2 : pick(2, 400);
            std::vector<int32_t> prompt((size_t) pick(0, 700));
            for (size_t i = 0; i < prompt.size(); ++i)
                prompt[i] = i > 40 && pick(0, 9) != 0 ? prompt[i - 37] : (int32_t) pick(0, vocab);
            a.append(prompt.data(), prompt.size());
            if (req % 2) {
                const std::vector<int64_t> wide(prompt.begin(), prompt.end());
                b.append(wide.data(), wide.size());
            } else b.append(prompt.data(), prompt.size());
            for (int step = 0; step < 150; ++step) {
                std::vector<int32_t> oa(24, -7), ob(24, -7), extra((size_t) pick(0, 5));
                for (auto& t : extra) t = (int32_t) pick(0, vocab);
                const int k = (int) pick(0, 24);
                const int ka = extra.empty() ? a.propose(k, oa.data()) : a.propose_after(extra.data(), (int) extra.size(), k, oa.data());
                const int kb = extra.empty() ? b.propose(k, ob.data()) : b.propose_after(extra.data(), (int) extra.size(), k, ob.data());
                check(ka == kb && oa == ob && a.last_match() == b.last_match() && a.history() == b.history(), "the suffix drafter's proposal");
                std::vector<int32_t> next((size_t) pick(1, 4));
                for (size_t i = 0; i < next.size(); ++i) next[i] = i < (size_t) ka && pick(0, 3) ? oa[i] : (int32_t) pick(0, vocab);
                a.append(next.data(), next.size());
                b.append(next.data(), next.size());
            }
            if (pick(0, 4) == 0) { strata::spec::SuffixDrafter c(mn, mx, cap); std::swap(b, c); std::swap(c, b); }   // the slots' histories change places
        }
    }
}

// ---- the learned profile's order; the ranking it replaces, verbatim
std::vector<std::pair<int32_t, int32_t>> old_rank(int64_t n_layers, int64_t n_expert, const std::vector<uint8_t>& resident,
                                                  const std::vector<double>& heat, const std::vector<std::pair<int32_t, int32_t>>& prior) {
    const size_t n = (size_t) (n_layers * n_expert);
    std::vector<int64_t> prior_rank(n, INT64_MAX);
    for (size_t r = 0; r < prior.size(); ++r) {
        const auto [l, e] = prior[r];
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) {
            int64_t& pr = prior_rank[(size_t) (l * n_expert + e)];
            if (pr == INT64_MAX) pr = (int64_t) r;
        }
    }
    std::vector<int64_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = (int64_t) i;
    auto res = [&](int64_t i) { return (size_t) i < resident.size() && resident[(size_t) i] != 0; };
    auto ht = [&](int64_t i) { return (size_t) i < heat.size() ? heat[(size_t) i] : 0.0; };
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        if (res(a) != res(b)) return res(a);
        if (ht(a) != ht(b)) return ht(a) > ht(b);
        if (prior_rank[(size_t) a] != prior_rank[(size_t) b]) return prior_rank[(size_t) a] < prior_rank[(size_t) b];
        return a < b;
    });
    std::vector<std::pair<int32_t, int32_t>> ranked(n);
    for (size_t r = 0; r < n; ++r)
        ranked[r] = {(int32_t) (order[r] / n_expert), (int32_t) (order[r] % n_expert)};
    return ranked;
}
void test_ranking() {
    const double odd[] = {0.0, -0.0, 1.0, std::nextafter(1.0, 2.0), 5e-324, -5e-324, -1.0, 1e308, INFINITY, -INFINITY, 0.1, 0.1f};
    for (int it = 0; it < 60; ++it) {
        const int64_t nl = it < 4 ? 40 : pick(1, 7), ne = it < 4 ? 512 : pick(1, 90);
        std::vector<uint8_t> resident((size_t) pick(0, 1) ? (size_t) (nl * ne) : (size_t) pick(0, nl * ne));
        for (auto& r : resident) r = (uint8_t) (pick(0, 2) == 0 ? pick(1, 255) : 0);
        std::vector<double> heat(it % 5 == 0 ? 0 : it % 5 == 1 ? (size_t) pick(0, nl * ne) : (size_t) (nl * ne));
        for (auto& h : heat) h = it % 3 == 0 ? odd[pick(0, 11)] : it % 3 == 1 ? (double) pick(0, 30) : (double) (rng() % 100000) * 0.37;
        std::vector<std::pair<int32_t, int32_t>> prior((size_t) pick(0, nl * ne));
        for (auto& p : prior) p = {(int32_t) pick(-1, nl), (int32_t) pick(-1, ne)};   // doubles and pairs outside, too
        check(old_rank(nl, ne, resident, heat, prior) == strata::core::rank_profile(nl, ne, resident, heat, prior), "the learned profile's order");
    }
}

// ---- which parked conversation a prompt continues; the comparisons they replace, verbatim
template<class Token>
int64_t old_prefix(const strata::core::ConversationCheckpoint& c, const std::vector<Token>& prompt,
                   const std::vector<strata::core::ConversationImageKey>& images) {
    const size_t n = c.ids.size();
    if (n == 0 || n >= prompt.size() || !std::equal(c.ids.begin(), c.ids.end(), prompt.begin())) return 0;
    size_t j = 0;
    for (const auto& image : images) {
        if (image.start >= (int64_t) n) continue;
        if (j == c.imgs.size() || !(c.imgs[j++] == image)) return 0;
    }
    if (j != c.imgs.size()) return 0;
    return (int64_t) n;
}
template<class Token>
bool old_covers(const strata::core::ConversationCheckpoint& c, const std::vector<Token>& ids,
                const std::vector<strata::core::ConversationImageKey>& images) {
    const size_t n = ids.size();
    if (n == 0 || c.ids.size() < n) return false;
    for (size_t i = 0; i < n; ++i)
        if ((int64_t) c.ids[i] != (int64_t) ids[i]) return false;
    size_t j = 0;
    for (const auto& image : c.imgs) {
        if (image.start >= (int64_t) n) continue;
        if (j == images.size() || !(images[j++] == image)) return false;
    }
    return j == images.size();
}
void test_cache() {
    using namespace strata::core;
    const int64_t wide = 1ll << 32;   // an id that only the high half tells from a stored one
    for (int run = 0; run < 400; ++run) {
        std::vector<int32_t> root((size_t) pick(1, 60));
        for (auto& t : root) t = (int32_t) pick(0, 3);
        const auto grow = [&](size_t keep, int64_t more) {
            std::vector<int32_t> v(root.begin(), root.begin() + (std::ptrdiff_t) std::min(keep, root.size()));
            for (int64_t i = 0; i < more; ++i) v.push_back((int32_t) pick(0, 1));
            return v;
        };
        const auto pictures = [&](size_t n) {
            std::vector<ConversationImageKey> v;
            if (run % 3 == 0) for (int64_t at = 5; at < (int64_t) n; at += 9) v.push_back({at, (uint64_t) pick(0, 7) == 0 ? 2u : 1u});
            return v;
        };
        ConversationCache cache(1u << 30, 8);
        std::vector<SavedConversation> kept;   // a copy of what the cache holds, in its order
        for (int k = 0; k < 6; ++k) {
            SavedConversation s;
            s.live.ids = grow((size_t) pick(1, 60), pick(0, 30));
            s.live.imgs = pictures(s.live.ids.size());
            s.cvec = pick(0, 5) != 0;
            for (int c = (int) pick(0, 4); c > 0; --c) {
                ConversationCheckpoint cp;
                cp.ids = s.live.ids;
                cp.ids.resize((size_t) pick(0, (int64_t) cp.ids.size()));
                if (pick(0, 5) == 0) cp.ids.push_back(9);                     // no start of `live`
                else if (pick(0, 9) == 0 && !cp.ids.empty()) cp.ids[(size_t) pick(0, (int64_t) cp.ids.size() - 1)] ^= 1;
                cp.imgs = pictures(cp.ids.size());
                s.checkpoints.push_back(cp);
            }
            cache.put(SavedConversation(s));
        }
        for (size_t i = 0; i < cache.size(); ++i) {   // (put drops what the new one supersedes)
            for (uint64_t serial = 1; serial < 20; ++serial)
                if (cache.index_of(serial) == i) kept.push_back(*cache.find(serial));
        }
        check(kept.size() == cache.size(), "the test's copy of the cache");
        for (int q = 0; q < 40; ++q) {
            std::vector<int32_t> p32 = pick(0, 1) && !kept.empty() ? kept[(size_t) pick(0, (int64_t) kept.size() - 1)].live.ids : grow((size_t) pick(0, 60), pick(0, 40));
            for (int64_t i = pick(0, 3); i > 0; --i) p32.push_back((int32_t) pick(0, 1));
            std::vector<int64_t> p64(p32.begin(), p32.end());
            if (pick(0, 5) == 0 && !p64.empty()) p64[(size_t) pick(0, (int64_t) p64.size() - 1)] += wide;
            const auto images = pictures(p32.size());
            const bool cvec = pick(0, 4) != 0;
            const auto both = [&](const auto& prompt) {
                size_t index = 0;
                int64_t tokens = 0;
                bool live = false, held = false;
                for (size_t i = kept.size(); i-- > 0;) {
                    if (kept[i].cvec != cvec) continue;
                    const auto consider = [&](const ConversationCheckpoint& c, bool l) {
                        const int64_t n = old_prefix(c, prompt, images);
                        if (n > tokens) { index = i; tokens = n; live = l; }
                        held = held || old_covers(c, prompt, images);
                    };
                    consider(kept[i].live, true);
                    for (const auto& c : kept[i].checkpoints) consider(c, false);
                }
                const auto m = cache.best(prompt, images, cvec);
                check(m.tokens == tokens && m.index == index && m.live == live, "the parked conversation a prompt continues");
                check(cache.holds(prompt, images, cvec) == held, "a parked conversation holds the state");
                for (const auto& e : kept) {
                    size_t same = 0;
                    while (same < std::min(e.live.ids.size(), prompt.size()) && (int64_t) e.live.ids[same] == (int64_t) prompt[same]) ++same;
                    check(shared_prefix(e.live.ids, prompt) == same, "shared_prefix");
                }
            };
            both(p32);
            both(p64);
        }
    }
}

void test_tick() {
    const int64_t s0 = strata::platform::steady_ns(), t0 = strata::platform::tick_ns();
    int64_t last = t0;
    bool up = true;
    while (strata::platform::steady_ns() - s0 < 50'000'000) { const int64_t t = strata::platform::tick_ns(); up = up && t >= last; last = t; }
    const double s = (double) (strata::platform::steady_ns() - s0), t = (double) (strata::platform::tick_ns() - t0);
    check(up, "tick_ns goes forward on one thread");
#if defined(STRATA_X86)
    for (double ns : {0.2, 0.31, 0.5, 0.7, 1.0, 1.9})   // a counter that starts again from 0, slow and fast ones, after a second to a year
        for (double s : {1.0, 3600.0, 1e5, 3e7}) {
            const uint64_t at = (uint64_t) (s * 1e9 / ns);
            const strata::platform::TickScale k(at, ns);
            const int64_t before = k.to_ns(at + 1'000'000);
            check(k.to_ns(0) == 0 && std::llabs(before - (int64_t) (s * 1e9 + 1e6 * ns)) < 64, "a tick's time");
            int64_t prev = -1;
            for (uint64_t t = 0; t < 4'000'000'000ull; t += 400'000'000ull) {
                const int64_t v = k.to_ns(t);
                check(v >= 0 && v > prev, "the time goes on after a restart, and is not negative");
                check(v >= before || (uint64_t) (v - before) > 1ull << 62, "a moment before the restart is long ago");
                prev = v;
            }
        }
#endif
    check(std::fabs(t / s - 1.0) < 2e-3, "tick_ns runs at steady_clock's rate");
    check(strata::platform::elapsed_ns(strata::platform::tick_ns() + 1'000'000'000) > 1ull << 62, "a counter that went back reads as long ago");
}

// ---- the load's conversions (load_convert.hpp) against nano_weights.cu's loops as they were
uint16_t old_f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t) (u >> 16);
}
float old_fp16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m != 0) {
            uint32_t mm = m;
            int shift = -14;
            while ((mm & 0x0400u) == 0) { mm <<= 1; --shift; }
            u = s | ((uint32_t) (shift + 127) << 23) | ((mm & 0x03FFu) << 13);
        } else {
            u = s;
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
void test_load() {
    namespace load = strata::nano::load;
    {   // every fp16 value, from an odd address
        std::vector<uint8_t> in(1 + 65536 * 2);
        for (uint32_t i = 0; i < 65536; ++i) { const uint16_t h = (uint16_t) i; std::memcpy(&in[1 + 2 * i], &h, 2); }
        std::vector<float> a(65536), b(65536);
        for (uint32_t i = 0; i < 65536; ++i) { uint16_t h; std::memcpy(&h, &in[1 + 2 * i], 2); a[i] = old_fp16_to_f32(h); }
        load::fp16_rows(in.data() + 1, 65536, b.data());
        check(same_bits(a, b), "fp16_rows: all values");
        for (uint32_t i = 0; i < 65536; ++i) { const float f = load::fp16_to_f32((uint16_t) i); check(std::memcmp(&f, &a[i], 4) == 0, "fp16_to_f32"); }
    }
    {   // F32 patterns: every 251st (--full: all)
        const uint64_t step = g_full ? 1 : 251;
        std::vector<float> in(4096);
        std::vector<uint16_t> a(4096), b(4096);
        for (uint64_t v = 0; v < (1ull << 32); v += step * 4096) {
            for (size_t i = 0; i < 4096; ++i) { const uint32_t u = (uint32_t) (v + i * step); std::memcpy(&in[i], &u, 4); a[i] = old_f32_to_bf16_rn(in[i]); }
            load::bf16_rows(in.data(), 4096, b.data());
            check(same_bits(a, b), "bf16_rows: F32 patterns");
        }
    }
    for (int it = 0; it < 20000; ++it) {   // lengths, tails, unaligned, and the exactness test
        const size_t n = (size_t) pick(0, 70), off = (size_t) pick(0, 3);
        std::vector<uint8_t> in(off + n * 4 + 1);
        for (auto& x : in) x = (uint8_t) rng();
        std::vector<float> fa(n + 1, 7.0f), fb(n + 1, 7.0f), v(n);
        for (size_t i = 0; i < n; ++i) { uint16_t h; std::memcpy(&h, &in[off + 2 * i], 2); fa[i] = old_fp16_to_f32(h); v[i] = any_float(); }
        load::fp16_rows(in.data() + off, n, fb.data());
        check(same_bits(fa, fb), "fp16_rows");
        std::vector<uint16_t> a(n + 1, 7), b(n + 1, 7);
        for (size_t i = 0; i < n; ++i) a[i] = old_f32_to_bf16_rn(v[i]);
        load::bf16_rows(v.data(), n, b.data());
        check(same_bits(a, b), "bf16_rows");
        for (size_t i = 0; i < n; ++i) { in[off + 4 * i] = 0; in[off + 4 * i + 1] = 0; }
        if (it % 2 && n > 0) in[off + 4 * (size_t) pick(0, (int64_t) n - 1) + (size_t) pick(0, 1)] = (uint8_t) (1u << (rng() % 8));
        bool old_ok = true;
        std::vector<uint16_t> c(n + 1, 7), d(n + 1, 7);
        for (size_t i = 0; i < n && old_ok; ++i) {
            uint32_t u;
            std::memcpy(&u, &in[off + 4 * i], 4);
            if (u & 0xFFFFu) old_ok = false;
            else c[i] = (uint16_t) (u >> 16);
        }
        const bool ok = load::bf16_exact_rows(in.data() + off, n, d.data());
        check(ok == old_ok && (!ok || same_bits(c, d)), "bf16_exact_rows");
    }
}

// ---- a prompt call's CPU rows (prefill.cpp begin_cb): the packed rows and their places against every row at its entry
void test_packed() {
    for (int it = 0; it < 3000; ++it) {
        const int E = 512, K = 10, T = (int) pick(1, it % 20 == 0 ? 4096 : 200), ne = T * K;
        std::vector<int32_t> ids, cnt(E, 0), off(E + 1, 0), order((size_t) ne);
        for (int i = 0; i < ne; ++i) ids.push_back((int32_t) (rng() % 3 ? pick(0, E - 1) : pick(0, 20)));
        for (int32_t e : ids) ++cnt[(size_t) e];
        for (int e = 0; e < E; ++e) off[(size_t) e + 1] = off[(size_t) e] + cnt[(size_t) e];
        std::vector<int32_t> at(off.begin(), off.end() - 1), used;
        for (int i = 0; i < ne; ++i) order[(size_t) at[(size_t) ids[(size_t) i]]++] = i;
        std::vector<char> cpu(E, 0);
        const int share = (int) pick(0, 4);   // 0: no expert, 4: every expert
        for (int e = 0; e < E; ++e) if (cnt[(size_t) e] > 0) { used.push_back(e); cpu[(size_t) e] = share == 4 || (int) (rng() % 4) < share; }
        auto value = [&](int ent) { return (int32_t) (ent * 7 + 3); };   // what the pool computes for an entry
        std::vector<int32_t> before((size_t) ne, -1), now((size_t) ne, -1), edst((size_t) ne, -1), packed((size_t) ne, -1);
        int ei = 0, ec, k = 0;
        for (int32_t e : used) if (!cpu[(size_t) e]) for (int32_t q = off[(size_t) e]; q < off[(size_t) e + 1]; ++q) edst[(size_t) ei++] = order[(size_t) q];
        ec = ei;
        for (int32_t e : used) if (cpu[(size_t) e]) for (int32_t q = off[(size_t) e]; q < off[(size_t) e + 1]; ++q) edst[(size_t) ec++] = order[(size_t) q];
        for (int32_t e : used) {   // the job list: groups of up to 8 entries
            if (!cpu[(size_t) e]) continue;
            for (int32_t a = off[(size_t) e]; a < off[(size_t) e + 1]; a += 8)
                for (int r = 0; r < std::min(8, off[(size_t) e + 1] - a); ++r) {
                    const int ent = order[(size_t) (a + r)];
                    before[(size_t) ent] = value(ent);
                    packed[(size_t) k++] = value(ent);
                }
        }
        check(ec == ne && k == ec - ei, "packed: every entry has one place");
        for (int i = 0; i < k; ++i) now[(size_t) edst[(size_t) (ei + i)]] = packed[(size_t) i];
        check(same_bits(before, now), "packed: the rows at their entries");
    }
}
}  // namespace

// ---- the short draft head's list (draft_ids.hpp) against a plain one, and the card's copy as the messages build it
void test_draft_ids() {
    using Ids = strata::core::DraftIds;
    check(Ids::fits(262144) && Ids::fits(131072) && !Ids::fits(131071) && !Ids::fits(32000), "draft ids: fits");
    Ids l;
    for (const int64_t vocab : {262144ll, 131073ll}) {
        l.init(vocab);
        for (int it = 0; it < 40; ++it) {   // requests one after the other on one list
            const size_t n = it % 8 == 0 ? 0 : (size_t) pick(1, it % 5 == 0 ? 400000 : 20000);
            std::vector<int64_t> p(n);
            for (auto& x : p) x = pick(0, vocab - 1);
            std::vector<int32_t> want;
            std::vector<char> in((size_t) vocab, 0);
            auto add = [&](int64_t id, int room) {
                if (id < Ids::kFirst || id >= vocab || in[(size_t) id] || (int) want.size() >= room) return;
                in[(size_t) id] = 1;
                want.push_back((int32_t) id);
            };
            for (size_t i = n; i-- > 0;) add(p[i], Ids::kRoom - Ids::kReply);
            l.begin(p.data(), n);
            std::vector<int32_t> card((size_t) (Ids::kHead + Ids::kRoom), -1), msg((size_t) Ids::kMessage);
            const int32_t* im = l.image();
            std::copy_n(im, l.image_words(), card.begin());
            const int rounds = it % 5 == 0 ? 120 : 30;
            for (int r = 0; r < rounds; ++r) {
                for (int k = (int) pick(0, it % 5 == 0 ? 120 : 9); k > 0; --k) { const int64_t id = rng() % 50 == 0 ? pick(-3, vocab + 3) : pick(0, vocab - 1); add(id, Ids::kRoom); l.add(id); }
                l.message(msg.data());
                check(msg[1] >= 0 && msg[1] <= Ids::kMessage - Ids::kHead && msg[0] + msg[1] <= Ids::kRoom && msg[0] == card[0], "draft ids: message");
                std::copy_n(msg.begin() + Ids::kHead, msg[1], card.begin() + Ids::kHead + msg[0]);
                card[0] = msg[0] + msg[1];
            }
            while (card[0] < l.size()) {
                l.message(msg.data());
                std::copy_n(msg.begin() + Ids::kHead, msg[1], card.begin() + Ids::kHead + msg[0]);
                if (msg[1] == 0) { check(false, "draft ids: ids that are never sent"); break; }
                card[0] = msg[0] + msg[1];
            }
            check(l.size() == (int) want.size() && card[0] == l.size() && std::equal(want.begin(), want.end(), l.ids()) && std::equal(want.begin(), want.end(), card.begin() + Ids::kHead), "draft ids: list");
            for (int k = 0; k < 2000; ++k) { const int64_t id = pick(-2, vocab + 1); check(l.has(id) == (id >= 0 && id < vocab && (id < Ids::kFirst || in[(size_t) id])), "draft ids: has"); }
        }
    }
}

int main(int argc, char** argv) {
    std::string only;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--full") == 0) g_full = true;
        else if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) only = argv[++i];
    }
    const struct { const char* name; void (*fn)(); } parts[] = {
        {"scans", test_scans}, {"usage", test_usage}, {"candidates", test_candidates}, {"groups", test_groups}, {"widen", test_widen}, {"tick", test_tick},
        {"q8row", test_q8_row}, {"product", test_token_product}, {"narrow", test_narrow}, {"prompt", test_prompt_groups}, {"copyorder", test_copy_order}, {"copygroups", test_copy_groups}, {"copyring", test_copy_ring}, {"grouptables", test_group_tables},
        {"load", test_load}, {"packed", test_packed}, {"parse", test_parse}, {"suffix", test_suffix}, {"cache", test_cache}, {"ranking", test_ranking}, {"draftids", test_draft_ids},
    };
    for (const auto& p : parts) {
        if (!only.empty() && only != p.name) continue;
        const int before = g_bad;
        p.fn();
        std::printf("%-12s %s\n", p.name, g_bad == before ? "ok" : "FAILED");
    }
    return g_bad == 0 ? 0 : 1;
}
