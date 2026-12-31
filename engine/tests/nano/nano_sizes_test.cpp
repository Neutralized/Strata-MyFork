// tests/nano/nano_sizes_test.cpp - the sizes NemoChonk-Nano's buffers take from the start's parameters.  Host only.
#include "strata/nano/state.hpp"
#include "strata/nano/weight_slice.hpp"
#include "strata/nano/window_rows.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace strata::nano;

namespace {
int g_fail = 0;
#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            ++g_fail;                                                      \
        }                                                                  \
    } while (0)

// every window a start can run fits the rows its buffers got
void rows_of_a_window() {
    constexpr int most = strata::kernels::kWindowMaxT, narrow = strata::kernels::kVerifyNarrowT;
    for (int spec = 1; spec <= most + 4; ++spec) {
        CHECK(window_rows(true, spec, 0) == (spec < most ? spec : most));
        CHECK(window_rows(true, spec, 1) == (spec > narrow ? window_rows(true, spec, 0) : narrow));
        for (int batch = 1; batch <= most; ++batch) CHECK(window_rows(true, spec, batch) >= batch && window_rows(true, spec, batch) >= window_rows(true, spec, 0));
        CHECK(window_rows(true, spec, -1) == most);
        CHECK(window_rows(false, spec, 0) == most);
    }
    CHECK(window_rows(true, 0, 0) == 1);
    // the replay rows of a session (--pipeline-windows: two windows): 1.04 MiB a GDP layer with 32 rows, 0.26 with the 8 of --spec 2 and its lookup rows
    CHECK(32 * kGdpReplay.bytes_per_row() == 1093632);
    CHECK(2 * window_rows(true, 4, 0) * kGdpReplay.bytes_per_row() == 273408);
    CHECK(kGdpReplay.bytes_per_row() % 16 == 0);   // the replay kernels copy whole uint4
}

// Q8_0 rows [row0, row0 + rows) of a K-column weight as F32: a block is a 2-byte scale, then 32 int8 (dequant_bf16.cu's addressing)
void unpack(const std::vector<uint8_t>& w, int64_t row0, int64_t rows, int64_t K, float* out) {
    for (int64_t g = 0; g < rows * (K / 32); ++g) {
        const int64_t r = g / (K / 32), gi = g % (K / 32);
        const uint8_t* b = w.data() + (row0 + r) * (K / 32 * 34) + gi * 34;
        const float d = (float) (b[0] | b[1] << 8) * 0.0009765625f;
        for (int k = 0; k < 32; ++k) out[g * 32 + k] = d * (float) (int8_t) b[2 + k];
    }
}
// a weight unpacked slice by slice: every row once, in order, never past the buffer, the bytes of the whole
void slices() {
    const int64_t shapes[][2] = {{3072, 6144}, {640, 3072}, {1, 64}, {127, 64}, {128, 64}, {129, 64}, {1000, 256}};
    for (const auto& s : shapes) for (const size_t elems : {(size_t) 64, (size_t) 8192, (size_t) 50000, (size_t) (kKvSliceRows * 6144), (size_t) 3072 * 6144}) {
        const int64_t N = s[0], K = s[1], n = slice_rows(N, K, elems);
        if (elems < (size_t) K) { CHECK(n == 0); continue; }
        CHECK(n >= 1 && n <= N && (size_t) (n * K) <= elems);
        CHECK(n == N || n % kSliceTile == 0 || elems / (size_t) K < (size_t) kSliceTile);
        std::vector<uint8_t> w((size_t) (N * K / 32 * 34));
        uint32_t x = 1;
        for (auto& b : w) { x = x * 1664525u + 1013904223u; b = (uint8_t) (x >> 24); }
        std::vector<float> all((size_t) (N * K)), part(elems), got;
        unpack(w, 0, N, K, all.data());
        for (int64_t n0 = 0; n0 < N; n0 += n) {   // nano_q8_linear's loop
            const int64_t m = N - n0 < n ? N - n0 : n;
            unpack(w, n0, m, K, part.data());
            got.insert(got.end(), part.begin(), part.begin() + m * K);
        }
        CHECK(got.size() == all.size() && std::memcmp(got.data(), all.data(), all.size() * 4) == 0);
    }
    CHECK(slice_rows(3072, 6144, (size_t) (kKvSliceRows * 6144)) == 768);   // eh_proj: four slices
    CHECK(slice_rows(640, 3072, (size_t) (kKvSliceRows * 6144)) == 640);    // the K / V / key rows of the joined attention weight: whole
}
}  // namespace

int main() {
    rows_of_a_window();
    slices();
    std::printf(g_fail == 0 ? "nano_sizes_test: ok\n" : "nano_sizes_test: %d checks FAILED\n", g_fail);
    return g_fail != 0;
}
