// tests/nano/nano_upload_parity.cu - nano_bits_parity's part "step3upload": the prompt's uploads and the start's slot fill against the
// ones before, byte for byte, both timed.
//   rows:  a prompt call's CPU expert rows: every entry's row sent (before) against the computed ones packed and put to their places
//          (nano_rows.cu); the rows of the card's own experts stay as they were
//   embed: the token rows sent and spread in pieces of 512 against all at once (prefill.cpp nano_stage)
//   fill:  a cache slot filled through the bounce buffer in quarters against copy, then transfer (expert_cache.cpp fill_slot_blocking)
#include "nano_kernels.cuh"
#include "strata/nano/f32_mid.hpp"
#include "strata/nano/place_rows.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

namespace {
constexpr int kTop = 10, kIo = 768, kRow = kIo * 4;
std::mt19937_64 rng(20261222);
cudaStream_t st;
void noise(void* p, size_t n) {   // any bit pattern: NaN, infinities, denormals among them
    uint64_t* w = (uint64_t*) p;
    for (size_t i = 0; i < n / 8; ++i) w[i] = rng();
}
std::vector<uint8_t> back(const void* d, size_t n) {
    std::vector<uint8_t> h(n);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(h.data(), d, n, cudaMemcpyDeviceToHost));
    return h;
}
template <class F> double ms(F&& f) {   // the best of 5
    double best = 1e12;
    for (int r = 0; r < 5; ++r) {
        CK(cudaDeviceSynchronize());
        const auto t = std::chrono::steady_clock::now();
        f();
        CK(cudaDeviceSynchronize());
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
    }
    return best;
}

int rows() {
    int bad = 0;
    const int TM = 4096, NM = TM * kTop;
    uint8_t *y_h, *parts, *inter;
    int32_t *dst_h, *dst_d;
    CK(cudaHostAlloc((void**) &y_h, (size_t) NM * kRow, cudaHostAllocPortable));
    CK(cudaHostAlloc((void**) &dst_h, (size_t) NM * 4, cudaHostAllocPortable));
    CK(cudaMalloc((void**) &parts, (size_t) NM * kRow));
    CK(cudaMalloc((void**) &inter, (size_t) NM * kRow));
    CK(cudaMalloc((void**) &dst_d, (size_t) NM * 4));
    std::vector<uint8_t> full((size_t) NM * kRow);
    noise(full.data(), full.size());
    for (int T : {1, 3, 96, 600, 1000, 2000, 3000, 4096})
        for (int part : {0, 10, 25, 100}) {   // percent of the entries the CPU computes (0: one entry)
            const int ne = T * kTop, nc = part == 0 ? 1 : std::max(1, (int) ((int64_t) ne * part / 100));
            std::vector<int32_t> ent((size_t) ne);
            std::iota(ent.begin(), ent.end(), 0);
            std::shuffle(ent.begin(), ent.end(), rng);
            std::copy(ent.begin(), ent.end(), dst_h);   // the groups' entries first, then the CPU's
            const int at = ne - nc;
            const size_t all = (size_t) ne * kRow;
            std::vector<uint8_t> mine((size_t) ne, 0);
            for (int i = at; i < ne; ++i) mine[(size_t) dst_h[i]] = 1;
            // before: every row, from its entry's place
            std::memcpy(y_h, full.data(), all);
            const double t0 = ms([&] { CK(cudaMemcpyAsync(parts, y_h, all, cudaMemcpyHostToDevice, st)); });
            const auto a = back(parts, all);
            // now: packed
            for (int i = 0; i < nc; ++i) std::memcpy(y_h + (size_t) i * kRow, &full[(size_t) dst_h[at + i] * kRow], kRow);
            CK(cudaMemsetAsync(parts, 0xA5, all, st));
            CK(cudaMemcpyAsync(dst_d, dst_h, (size_t) ne * 4, cudaMemcpyHostToDevice, st));
            bool ok = true;
            const double t1 = ms([&] {
                CK(cudaMemcpyAsync(inter, y_h, (size_t) nc * kRow, cudaMemcpyHostToDevice, st));
                ok = ok && strata::nano::place_rows(inter, dst_d + at, parts, nc, kIo, st);
            });
            CK(cudaGetLastError());
            const auto b = back(parts, all);
            int wrong = 0, touched = 0;
            for (int e = 0; e < ne; ++e) {
                const uint8_t* p = &b[(size_t) e * kRow];
                if (mine[(size_t) e]) wrong += std::memcmp(p, &a[(size_t) e * kRow], kRow) != 0;
                else touched += !std::all_of(p, p + kRow, [](uint8_t v) { return v == 0xA5; });
            }
            bad += !ok || wrong != 0 || touched != 0;
            std::printf("rows T %4d, %5d of %5d entries on the CPU: %d wrong, %d others touched; %7.3f ms (%.1f MiB) -> %7.3f ms (%.1f MiB)\n", T, nc, ne, wrong,
                        touched, t0, (double) all / 1048576.0, t1, (double) nc * kRow / 1048576.0);
        }
    CK(cudaFreeHost(y_h)); CK(cudaFreeHost(dst_h)); CK(cudaFree(parts)); CK(cudaFree(inter)); CK(cudaFree(dst_d));
    return bad;
}

int embed() {
    using strata::nano::nk::nc_embed_to_wide_streams;
    int bad = 0;
    const int H = 3072, R = 3, TM = 4096, P = 512;
    uint16_t *h, *d;
    float* s;
    CK(cudaHostAlloc((void**) &h, (size_t) TM * H * 2, cudaHostAllocPortable));
    CK(cudaMalloc((void**) &d, (size_t) TM * H * 2));
    CK(cudaMalloc((void**) &s, (size_t) TM * H * R * 4));
    noise(h, (size_t) TM * H * 2);
    for (int f16 = 0; f16 < 2; ++f16) {
        strata::nano::g_act_f16 = f16 != 0;
        for (int T : {1, 511, 512, 513, 1400, 4096}) {
            std::vector<uint8_t> out[2];
            double t[2];
            for (int k = 0; k < 2; ++k) {
                CK(cudaMemset(s, 0x5A, (size_t) T * H * R * 4));
                CK(cudaMemset(d, 0, (size_t) T * H * 2));
                t[k] = ms([&] {
                    const int step = k ? P : T;
                    for (int a = 0; a < T; a += step) {
                        const int m = std::min(step, T - a);
                        CK(cudaMemcpyAsync(d + (size_t) a * H, h + (size_t) a * H, (size_t) m * H * 2, cudaMemcpyHostToDevice, st));
                        nc_embed_to_wide_streams((const __nv_bfloat16*) (d + (size_t) a * H), s + (size_t) a * H * R, m, H, R, st);
                    }
                });
                out[k] = back(s, (size_t) T * H * R * 4);
            }
            const bool same = out[0] == out[1];
            bad += !same;
            std::printf("embed %s T %4d: %s; the card's part %.3f ms -> %.3f ms\n", f16 ? "fp16" : "bf16", T, same ? "same" : "DIFFERENT", t[0], t[1]);
        }
    }
    strata::nano::g_act_f16 = false;
    CK(cudaFreeHost(h)); CK(cudaFree(d)); CK(cudaFree(s));
    return bad;
}

int fill() {
    int bad = 0;
    const size_t blob = 3342336, N = 64;   // 64 blobs in turn, as at start (their copies in RAM are not in the caches)
    std::vector<uint8_t> src(blob * N + 64);
    noise(src.data(), src.size());
    uint8_t *bounce, *dst;
    CK(cudaHostAlloc((void**) &bounce, blob, cudaHostAllocDefault));
    CK(cudaMalloc((void**) &dst, blob * N));
    auto before = [&](uint8_t* to, const uint8_t* from, size_t n) {
        std::memcpy(bounce, from, n);
        CK(cudaMemcpy(to, bounce, n, cudaMemcpyHostToDevice));
    };
    auto now = [&](uint8_t* to, const uint8_t* from, size_t n) {   // as fill_slot_blocking
        const size_t piece = std::max<size_t>((n / 4 + 4095) & ~(size_t) 4095, (size_t) 256 << 10);
        for (size_t at = 0; at < n; at += piece) {
            const size_t m = std::min(piece, n - at);
            std::memcpy(bounce + at, from + at, m);
            CK(cudaMemcpyAsync(to + at, bounce + at, m, cudaMemcpyHostToDevice, (cudaStream_t) 0));
            if (at + m < n && cudaStreamQuery((cudaStream_t) 0) == cudaErrorNotReady) (void) cudaGetLastError();
        }
        CK(cudaStreamSynchronize((cudaStream_t) 0));
    };
    for (size_t n : {(size_t) 1, (size_t) 4097, (size_t) (256 << 10), (size_t) (256 << 10) + 1, (size_t) 1048577, blob - 1, blob}) {
        CK(cudaMemset(dst, 0x77, blob * 2));
        now(dst, src.data() + 13, n);
        now(dst + blob, src.data() + blob, n);   // the buffer again at once
        const auto a = back(dst, blob * 2);
        const bool ok = std::memcmp(a.data(), src.data() + 13, n) == 0 && std::memcmp(a.data() + blob, src.data() + blob, n) == 0 &&
                        std::all_of(a.begin() + (std::ptrdiff_t) n, a.begin() + (std::ptrdiff_t) blob, [](uint8_t v) { return v == 0x77; });
        bad += !ok;
        std::printf("fill %7zu bytes: %s\n", n, ok ? "same" : "DIFFERENT");
    }
    const double t0 = ms([&] { for (size_t i = 0; i < N; ++i) before(dst + i * blob, src.data() + i * blob, blob); });
    const double t1 = ms([&] { for (size_t i = 0; i < N; ++i) now(dst + i * blob, src.data() + i * blob, blob); });
    bad += std::memcmp(back(dst, blob * N).data(), src.data(), blob * N) != 0;
    std::printf("fill: %.3f ms a slot -> %.3f ms\n", t0 / N, t1 / N);
    CK(cudaFreeHost(bounce)); CK(cudaFree(dst));
    return bad;
}
}  // namespace

int nano_upload_parity() {
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    int bad = rows();
    bad += embed();
    bad += fill();
    CK(cudaStreamDestroy(st));
    return bad;
}
