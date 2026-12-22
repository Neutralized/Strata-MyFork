// tests/nano/nano_host_parity.cpp - the host's loops against the code they replaced (kept here as it was), bit for bit, on
// random and hostile inputs.  Needs no card:
//   g++ -std=c++20 -O2 -Iinclude tests/nano/nano_host_parity.cpp -o nano_host_parity -lpthread   (from engine/)
#include "strata/core/host_scan.hpp"
#include "strata/core/window_groups.hpp"
#include "strata/nano/act16.hpp"
#include "strata/platform/tick.hpp"

#include <algorithm>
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

void test_tick() {
    const int64_t s0 = strata::platform::steady_ns(), t0 = strata::platform::tick_ns();
    int64_t last = t0;
    bool up = true;
    while (strata::platform::steady_ns() - s0 < 50'000'000) { const int64_t t = strata::platform::tick_ns(); up = up && t >= last; last = t; }
    const double s = (double) (strata::platform::steady_ns() - s0), t = (double) (strata::platform::tick_ns() - t0);
    check(up, "tick_ns goes forward on one thread");
    check(std::fabs(t / s - 1.0) < 2e-3, "tick_ns runs at steady_clock's rate");
    check(strata::platform::elapsed_ns(strata::platform::tick_ns() + 1'000'000'000) > 1ull << 62, "a counter that went back reads as long ago");
}
}  // namespace

int main(int argc, char** argv) {
    const std::string only = argc > 2 && std::strcmp(argv[1], "--only") == 0 ? argv[2] : "";
    const struct { const char* name; void (*fn)(); } parts[] = {
        {"scans", test_scans}, {"usage", test_usage}, {"candidates", test_candidates}, {"groups", test_groups}, {"widen", test_widen}, {"tick", test_tick},
    };
    for (const auto& p : parts) {
        if (!only.empty() && only != p.name) continue;
        const int before = g_bad;
        p.fn();
        std::printf("%-12s %s\n", p.name, g_bad == before ? "ok" : "FAILED");
    }
    return g_bad == 0 ? 0 : 1;
}
