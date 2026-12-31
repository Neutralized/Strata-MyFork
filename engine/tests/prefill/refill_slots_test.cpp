// The refill of the slots lent to the prompt path (Prefill::refill_slots): every expert back in its slot, byte for byte, nothing else
// written, and its time against the queued copies (ExpertCache::fill_slot_queued).  One card, no model; 401 MiB of page-locked RAM.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/mtp.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#define private public   // (the test sets up only the parts of Impl a refill uses)
#include "strata/prefill/prefill.hpp"
#undef private
#include "../../src/prefill/prefill.cpp"

using namespace strata;

namespace {
constexpr int64_t kBlob = 3342336, kExp = 256;   // a Q8_0 expert of Qwen4-35B
constexpr int64_t kPinned = 126;                 // of layer 1

void pattern(uint8_t* p, size_t n, uint64_t seed) {
    uint64_t* q = (uint64_t*) p;
    for (size_t i = 0; i < n / 8; ++i) { seed = seed * 6364136223846793005ull + 1442695040888963407ull; q[i] = seed ^ (seed >> 31); }
}

/// Layer 0: pageable; layer 1: its first kPinned experts page-locked, the others pageable; layer 2 (transient): made on request.
struct Source final : core::ExpertSource {
    std::vector<uint8_t> ram;
    uint8_t* lock = nullptr;
    int64_t n = 0;
    explicit Source(int64_t per_layer) : ram((size_t) (2 * per_layer * kBlob)), n(per_layer) {
        for (int64_t i = 0; i < 2 * n; ++i) pattern(ram.data() + i * kBlob, kBlob, (uint64_t) i + 1);
        if (cudaHostAlloc((void**) &lock, (size_t) (kPinned * kBlob), cudaHostAllocDefault) != cudaSuccess) std::abort();
        std::memcpy(lock, ram.data() + n * kBlob, (size_t) (kPinned * kBlob));
    }
    ~Source() override { (void) cudaFreeHost(lock); }
    const uint8_t* at(int64_t l, int64_t e) const { return ram.data() + (l * n + e) * kBlob; }
    const uint8_t* blob(int64_t l, int64_t e) override { return pinned(l, e) ? lock + e * kBlob : l < 2 ? at(l, e) : nullptr; }
    bool pinned(int64_t l, int64_t e) const override { return l == 1 && e < kPinned; }
    bool transient(int64_t l, int64_t) const override { return l == 2; }
    bool copy_blob(int64_t l, int64_t e, uint8_t* dst) override {
        if (l < 2) { std::memcpy(dst, blob(l, e), kBlob); return true; }
        pattern(dst, kBlob, 1000003 + (uint64_t) e);
        return true;
    }
    void want(int64_t l, int64_t e, std::vector<uint8_t>& out) {
        out.resize(kBlob);
        if (l < 2) std::memcpy(out.data(), at(l, e), kBlob); else pattern(out.data(), kBlob, 1000003 + (uint64_t) e);
    }
};
double ms(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
}  // namespace

int main() {
    (void) std::setvbuf(stdout, nullptr, _IONBF, 0);
    auto& lay = const_cast<kernels::cpu::ExpertLayout&>(kernels::cpu::expert_layout());
    lay.native = true;
    lay.n_layers = 3;
    lay.n_expert = kExp;
    lay.bytes.assign(3, (uint64_t) kBlob);
    lay.offset.assign(3, 0);
    lay.max_blob = (uint64_t) kBlob;
    std::string err;
    const int64_t per = 200, slots = 404;
    Source src(per);
    core::ExpertCache cache, wide;
    if (!cache.open(slots, 3, kExp, kBlob, err)) { std::printf("cache: %s\n", err.c_str()); return 1; }
    if (!wide.open_sized(std::vector<int64_t>(12, kBlob + 4096), 3, kExp, err)) { std::printf("wide cache: %s\n", err.c_str()); return 1; }
    prefill::Prefill pf;
    auto& m = *pf.impl_;
    m.src = &src;
    (void) cudaGetDevice(&m.device);
    if (cudaStreamCreateWithFlags(&m.cs, cudaStreamNonBlocking) != cudaSuccess || cudaStreamCreateWithFlags(&m.copy, cudaStreamNonBlocking) != cudaSuccess) return 1;
    for (cudaEvent_t& e : m.copy_end) if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) return 1;
    m.stager = std::make_unique<prefill::Stager>();
    if (!m.stager->init((size_t) kBlob, 8)) return 1;

    using Lent = std::vector<std::pair<int32_t, int32_t>>;
    std::mt19937 rng(7);
    std::vector<uint8_t> got((size_t) kBlob + 4096), want;
    int checks = 0, bad = 0;
    auto id = [](int64_t l, int64_t e) { return (int32_t) (l * kExp + e); };
    // fills `lent`'s slots with 0xEE, refills, then compares; `told`: what refill_slots is given (a control gives less)
    auto run = [&](core::ExpertCache& c, const Lent& lent, const Lent& told) -> int {
        std::vector<char> is((size_t) c.slots(), 0);
        for (const auto& [i, s] : lent) { is[(size_t) s] = 1; (void) cudaMemset(c.device_slot(s), 0xEE, c.slot_capacity(s)); }
        if (!pf.refill_slots(c, told, kExp, err)) { std::printf("refill: %s\n", err.c_str()); std::exit(1); }
        int wrong = 0;
        for (const auto& [i, s] : lent) {
            const size_t cap = c.slot_capacity(s);
            if (got.size() < cap) got.resize(cap);
            if (cudaMemcpy(got.data(), c.device_slot(s), cap, cudaMemcpyDeviceToHost) != cudaSuccess) { std::printf("read-back failed\n"); std::exit(1); }
            src.want(i / kExp, i % kExp, want);
            bool ok = std::memcmp(got.data(), want.data(), kBlob) == 0;
            for (size_t k = kBlob; k < cap; ++k) ok = ok && got[k] == (k < (size_t) kBlob + 512 ? 0x00 : 0xEE);
            wrong += !ok;
        }
        return wrong;
    };
    auto mixed = [&](int n_page, int n_lock, int n_made) {
        Lent v;
        std::vector<int32_t> s((size_t) slots);
        for (int i = 0; i < (int) slots; ++i) s[(size_t) i] = i;
        std::shuffle(s.begin(), s.end(), rng);
        size_t k = 0;
        for (int e = 0; e < n_page; ++e) v.emplace_back(id(e % 2 == 0 || e >= 70 ? 0 : 1, e % 2 == 0 || e >= 70 ? e : kPinned + e), s[k++]);
        for (int e = 0; e < n_lock; ++e) v.emplace_back(id(1, e), s[k++]);
        for (int e = 0; e < n_made; ++e) v.emplace_back(id(2, e), s[k++]);
        std::shuffle(v.begin(), v.end(), rng);
        return v;
    };
    for (const std::array<int, 3>& n : std::vector<std::array<int, 3>>{{0, 0, 0}, {0, 1, 0}, {1, 0, 0}, {1, 1, 0}, {0, 0, 1}, {7, 0, 0}, {8, 0, 0}, {9, 0, 0}, {16, 0, 0}, {17, 0, 0},
                                                                      {0, 7, 0}, {0, 8, 0}, {0, 33, 0}, {1, 40, 0}, {40, 1, 0}, {23, 9, 5}, {150, 126, 3}, {200, 0, 0}, {64, 64, 64}}) {
        const Lent v = mixed(n[0], n[1], n[2]);
        const int w = run(cache, v, v);
        ++checks; bad += w != 0;
        if (w) std::printf("DIFFERENT: %d pageable, %d locked, %d made: %d slots\n", n[0], n[1], n[2], w);
    }
    // the last case's neighbours: a slot that was not lent keeps its bytes
    {
        Lent v{{id(0, 3), 10}, {id(1, 4), 12}};
        (void) cudaMemset(cache.device_slot(11), 0x5A, (size_t) kBlob);
        const int w = run(cache, v, v);
        (void) cudaMemcpy(got.data(), cache.device_slot(11), (size_t) kBlob, cudaMemcpyDeviceToHost);
        const bool kept = std::all_of(got.begin(), got.begin() + kBlob, [](uint8_t b) { return b == 0x5A; });
        ++checks; bad += w != 0 || !kept;
        if (!kept) std::printf("a slot that was not lent changed\n");
    }
    // slots larger than their blob: zeros behind it, as fill_slot_queued leaves them
    {
        Lent v;
        for (int s = 0; s < 12; ++s) v.emplace_back(s % 3 == 0 ? id(1, s) : id(0, s), s);
        const int w = run(wide, v, v);
        ++checks; bad += w != 0;
        if (w) std::printf("DIFFERENT: slots larger than the blob: %d\n", w);
    }
    // controls: a slot left out is found, and a wrong slot is refused
    {
        Lent v = mixed(20, 20, 0), less(v.begin(), v.end() - 1);
        const int w = run(cache, v, less);
        std::printf("control, one of 40 left out: %d different (1 expected)\n", w);
        ++checks; bad += w != 1;
        const Lent out{{id(0, 0), (int32_t) slots}};
        const bool refused = !pf.refill_slots(cache, out, kExp, err);
        std::printf("control, a slot outside the cache: %s\n", refused ? "refused" : "TAKEN");
        ++checks; bad += !refused;
    }
    // time
    auto old_way = [&](const Lent& v) {
        const auto t = std::chrono::steady_clock::now();
        for (const auto& [i, s] : v)
            if (!cache.fill_slot_queued(s, src.blob_stable(i / kExp, i % kExp), err, kBlob)) { std::printf("%s\n", err.c_str()); std::exit(1); }
        if (!cache.sync_queued(err)) std::exit(1);
        return ms(t);
    };
    auto new_way = [&](const Lent& v) {
        const auto t = std::chrono::steady_clock::now();
        if (!pf.refill_slots(cache, v, kExp, err)) { std::printf("%s\n", err.c_str()); std::exit(1); }
        return ms(t);
    };
    for (const auto& [name, n] : std::vector<std::pair<const char*, std::array<int, 3>>>{{"pageable", {126, 0, 0}}, {"page-locked", {0, 126, 0}}, {"half and half", {63, 63, 0}}}) {
        const Lent v = mixed(n[0], n[1], n[2]);
        double o = 1e9, w = 1e9;
        for (int r = 0; r < 5; ++r) { o = std::min(o, old_way(v)); w = std::min(w, new_way(v)); }
        const double gb = 126.0 * (double) kBlob / 1e6;
        std::printf("126 experts, %-14s queued copies %6.1f ms (%4.1f GB/s), refill_slots %6.1f ms (%4.1f GB/s)\n", name, o, gb / o, w, gb / w);
    }
    std::printf("%s: %d checks, %d different\n", bad ? "FAIL" : "PASS", checks, bad);
    (void) cudaStreamSynchronize(m.copy);
    cache.close();
    wide.close();
    return bad != 0;
}
