// tests/nano/nano_sizes_test.cpp - the sizes NemoChonk-Nano's buffers take from the start's parameters.  Host only.
#include "strata/nano/state.hpp"
#include "strata/nano/window_rows.hpp"

#include <cstdint>
#include <cstdio>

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
}  // namespace

int main() {
    rows_of_a_window();
    std::printf(g_fail == 0 ? "nano_sizes_test: ok\n" : "nano_sizes_test: %d checks FAILED\n", g_fail);
    return g_fail != 0;
}
