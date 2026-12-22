// tests/nano/nano_load_parity.cpp - the load's file reads and the profile's list, before and now: FileExpertSource::read_direct
// (Windows: every request in flight, then the copies) on a real file of its own, and read_expert_profile.  Needs no card.
// Both sides are cut from the sources, so neither is a copy that could grow old (from engine/, any shell with sed; X = b, n):
//   git show 4c20ebde8:engine/src/core/expert_source.cpp | sed -n '/^bool FileExpertSource::read_direct/,/^}/p' > read_b.inc   (now: the file itself > read_n.inc)
//   git show 4c20ebde8:engine/src/core/expert_cache.cpp | sed -n '/^bool read_expert_profile/,/^}/p' > profile_b.inc           (now: > profile_n.inc)
//   clang++ -std=c++20 -O2 -DNOMINMAX -I<their folder> tests/nano/nano_load_parity.cpp -o nano_load_parity.exe
// Argument: a folder for the test's files (it writes 48 MiB there and removes it).
#include <windows.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

struct Map { const uint8_t* base; };
struct Fill { size_t v; int64_t layer, e; uint8_t* dst; };
#define SOURCE_CLASS                                                                                             \
    constexpr int kRoleFirst = 0, kRoleEnd = 3;                                                                  \
    struct FileExpertSource {                                                                                    \
        using Map = ::Map;                                                                                       \
        using Fill = ::Fill;                                                                                     \
        uint64_t direct_sector_ = 4096;                                                                          \
        int64_t n_layers_ = 0, n_expert_ = 0;                                                                    \
        std::vector<const uint8_t*> role_ptr_;                                                                   \
        std::vector<uint64_t> role_bytes_, layer_blob_bytes_, layer_offsets_;                                    \
        std::vector<int> role_file_;                                                                             \
        std::vector<Map> maps_;                                                                                  \
        std::vector<void*> direct_;                                                                              \
        bool read_direct(const Fill* fills, size_t n) const;                                                     \
    };
namespace before {
SOURCE_CLASS
#include "read_b.inc"
#include "profile_b.inc"
}
namespace now {
SOURCE_CLASS
#include "read_n.inc"
#include "profile_n.inc"
}

static std::mt19937_64 rng(20261222);
static int64_t pick(int64_t lo, int64_t hi) { return lo + (int64_t) (rng() % (uint64_t) (hi - lo + 1)); }
static int g_bad = 0;
static void check(bool ok, const char* what) { if (!ok && ++g_bad <= 20) std::printf("FAILED: %s\n", what); }

static void reads(const std::string& dir) {
    const std::string path = dir + "\\nano_load_parity.bin";
    const size_t bytes = 48u << 20;   // (the last role ends at the file's last byte, which is no sector's end)
    const size_t size = bytes - 1234;
    std::vector<uint8_t> data(size);
    for (size_t i = 0; i + 8 <= size; i += 8) { const uint64_t x = rng(); std::memcpy(&data[i], &x, 8); }
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr || std::fwrite(data.data(), 1, size, f) != size) { std::printf("cannot write %s\n", path.c_str()); g_bad++; return; }
    std::fclose(f);
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) { std::printf("cannot open %s\n", path.c_str()); g_bad++; return; }
    const int L = 3, E = 16;
    int ok_n = 0, bad_n = 0;
    for (int it = 0; it < 300; ++it) {
        before::FileExpertSource b;
        const bool past = it % 10 == 9, whole = it % 3 == 0;   // past: some role lies behind the end of the file
        b.n_layers_ = L; b.n_expert_ = E;
        b.direct_ = {h, h};
        b.maps_ = {{data.data()}, {data.data()}};   // two "files" with the same bytes
        uint64_t per[3] = {(uint64_t) pick(1, 200000), (uint64_t) pick(1, 200000), (uint64_t) pick(1, 5000)};
        const uint64_t blob = per[0] + per[1] + per[2];
        for (int l = 0; l < L; ++l) {
            b.layer_blob_bytes_.push_back(blob);
            b.layer_offsets_.push_back((uint64_t) pick(0, (int64_t) (size - blob * E)));
        }
        if (!whole)
            for (int l = 0; l < L; ++l)
                for (int r = 0; r < 3; ++r) {
                    const uint64_t room = size - per[r] * E;
                    const uint64_t off = rng() % 4 == 0 ? room : (uint64_t) pick(0, (int64_t) room);
                    b.role_ptr_.push_back(data.data() + off + (past && r == 1 && l == 1 ? per[r] * 3 + 5000 + (size - off - per[r] * E) : 0));
                    b.role_bytes_.push_back(per[r]);
                    b.role_file_.push_back((int) (rng() % 2));
                }
        now::FileExpertSource n;
        n.n_layers_ = L; n.n_expert_ = E; n.direct_ = b.direct_; n.maps_ = b.maps_; n.role_ptr_ = b.role_ptr_; n.role_bytes_ = b.role_bytes_;
        n.layer_blob_bytes_ = b.layer_blob_bytes_; n.layer_offsets_ = b.layer_offsets_; n.role_file_ = b.role_file_;
        const size_t k = (size_t) pick(1, 32);
        std::vector<uint8_t> out[2];
        std::vector<Fill> fills[2];
        for (int s = 0; s < 2; ++s) out[s].assign(blob * k + 64, 0x5A);
        for (size_t i = 0; i < k; ++i) {
            const int64_t l = pick(0, L - 1), e = pick(0, E - 1);
            for (int s = 0; s < 2; ++s) fills[s].push_back({0, l, e, out[s].data() + i * blob});
        }
        const bool rb = b.read_direct(fills[0].data(), k), rn = n.read_direct(fills[1].data(), k);
        check(rb == rn, "read_direct: the result");
        if (rb) check(out[0] == out[1], "read_direct: the bytes");
        if (rb && !whole) {   // and against the file itself
            const Fill& x = fills[1][k - 1];
            size_t at = 0;
            for (int r = 0; r < 3; ++r) { check(std::memcmp(x.dst + at, b.role_ptr_[(size_t) (3 * x.layer + r)] + x.e * per[r], per[r]) == 0, "read_direct: the file's bytes"); at += per[r]; }
        }
        (rb ? ok_n : bad_n)++;
    }
    CloseHandle(h);
    DeleteFileA(path.c_str());
    std::printf("read_direct: %d batches read, %d refused (behind the end of the file)\n", ok_n, bad_n);
    check(ok_n > 100 && bad_n > 3, "read_direct: both kinds met");
}

static void profiles(const std::string& dir) {
    const std::string path = dir + "\\nano_load_parity.prof";
    for (int it = 0; it < 400; ++it) {
        const uint32_t nl = it % 7 == 0 ? 1 : 40, ne = 512, nr = (uint32_t) (it % 50 == 0 ? 20480 : pick(0, 300)), want = nr + (uint32_t) pick(it % 11 == 0 ? -1 : 0, 5);
        const uint32_t hdr[5] = {it % 13 == 0 ? 2u : 1u, nl, ne, want, nr};
        std::vector<uint16_t> raw((size_t) nr * 2);
        for (uint32_t i = 0; i < nr; ++i) { raw[i * 2] = (uint16_t) pick(0, nl - 1); raw[i * 2 + 1] = (uint16_t) pick(0, ne - 1); }
        for (int c = (int) pick(0, 2); c > 0 && nr > 0 && it % 2; --c) raw[(size_t) pick(0, (int64_t) nr * 2 - 1)] = (uint16_t) (rng() % 2 ? 0xFFFF : pick(30, 600));
        std::FILE* f = std::fopen(path.c_str(), "wb");
        std::fwrite("STRP", 1, 4, f);
        std::fwrite(hdr, 4, 5, f);
        std::fwrite(raw.data(), 2, it % 17 == 0 && nr > 0 ? raw.size() - 1 : raw.size(), f);
        std::fclose(f);
        std::vector<std::pair<int32_t, int32_t>> a, b;
        int64_t sa = -5, sb = -5;
        std::string ea, eb;
        const bool ra = before::read_expert_profile(path, nl, ne, a, sa, ea), rb = now::read_expert_profile(path, nl, ne, b, sb, eb);
        check(ra == rb && sa == sb && ea == eb && (!ra || a == b), "read_expert_profile");
    }
    std::remove(path.c_str());
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    reads(dir);
    profiles(dir);
    std::printf(g_bad == 0 ? "ALL THE SAME\n" : "FAILED (%d)\n", g_bad);
    return g_bad != 0;
}
