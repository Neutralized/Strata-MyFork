// tests/nano/nano_upload_parity.cu - nano_bits_parity's part "step3upload": the prompt's uploads against the ones before,
// byte for byte, both timed.
//   rows:  a prompt call's CPU expert rows: every entry's row sent (before) against the computed ones packed and put to their places
//          (nano_rows.cu); the rows of the card's own experts stay as they were
//   embed: the token rows converted, sent and spread in pieces (512, 1024, 2048) against all at once: as
//          prefill.cpp nano_stage did before the card took the rows as Q8_0 (nano_borders_parity.cu); a picture's rows still go this way
#include "nano_kernels.cuh"
#include "strata/nano/act16.hpp"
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

// prefill.cpp's conversion of a token row as it was, verbatim
float nano_half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {
            exp = 127 - 15 + 1;
            while ((man & 0x400u) == 0) { man <<= 1; --exp; }
            man &= 0x3FFu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) bits = sign | 0x7F800000u | (man << 13);
    else bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
uint16_t nano_float_to_bf16(float f) {   // round to nearest even (as __float2bfloat16); NaN kept quiet
    uint32_t b;
    std::memcpy(&b, &f, 4);
    if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x7FFFFFu) != 0) return (uint16_t) ((b >> 16) | 0x40u);
    b += 0x7FFFu + ((b >> 16) & 1u);
    return (uint16_t) (b >> 16);
}
void nano_q8_0_row_to_bf16(const uint8_t* row, int n, uint16_t* out) {   // (to fp16 with f32_mid.hpp g_act_f16)
    if (strata::nano::g_act_f16) { strata::nano::act16_q8_0_row(row, n, out); return; }
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 34;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float d = nano_half_to_float(dh);
        const int8_t* q = (const int8_t*) (blk + 2);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = nano_float_to_bf16(d * (float) q[j]);
    }
}

/// The whole path of nano_stage, host and card: T token rows from the Q8_0 table to the streams, in pieces of `piece` rows, until the
/// stream is done.  piece >= T: one piece, the path before.
void token_rows(const uint8_t* table, size_t row_bytes, const int32_t* ids, int T, int piece, uint16_t* h, uint16_t* d, float* s) {
    constexpr int H = 3072, R = 3;
    for (int a = 0; a < T; a += piece) {
        const int m = std::min(piece, T - a);
        uint16_t* const rows_h = h + (size_t) a * H;
        uint16_t* const rows_d = d + (size_t) a * H;
        for (int t = 0; t < m; ++t) nano_q8_0_row_to_bf16(table + (size_t) ids[a + t] * row_bytes, H, rows_h + (size_t) t * H);
        CK(cudaMemcpyAsync(rows_d, rows_h, (size_t) m * H * 2, cudaMemcpyHostToDevice, st));
        strata::nano::nk::nc_embed_to_wide_streams((const __nv_bfloat16*) rows_d, s + (size_t) a * H * R, m, H, R, st);
        CK(cudaPeekAtLastError());
        if (a + m < T && cudaStreamQuery(st) == cudaErrorNotReady) (void) cudaGetLastError();   // WDDM: submit now
    }
    CK(cudaStreamSynchronize(st));
}

int embed() {
    int bad = 0;
    constexpr int H = 3072, R = 3, TM = 4096, V = 65536, kReps = 21, kArms = 4;
    constexpr size_t RB = H / 32 * 34;
    const int pieces[kArms] = {TM, 512, 1024, 2048};   // the first: one piece
    uint16_t *h, *d;
    float* s;
    CK(cudaHostAlloc((void**) &h, (size_t) TM * H * 2, cudaHostAllocPortable));
    CK(cudaMalloc((void**) &d, (size_t) TM * H * 2));
    CK(cudaMalloc((void**) &s, (size_t) TM * H * R * 4));
    std::vector<uint8_t> table((size_t) V * RB);   // 204 MiB: a repeat's rows come from RAM, as a prompt's do
    noise(table.data(), table.size());
    for (size_t b = 0; b < table.size(); b += 34) {   // the blocks' scales: ordinary fp16 values
        const uint16_t sc = (uint16_t) (0x1000u + rng() % 0x1000u);
        std::memcpy(&table[b], &sc, 2);
    }
    std::vector<int32_t> ids((size_t) TM);
    auto draw = [&](int T) { for (int t = 0; t < T; ++t) ids[(size_t) t] = (int32_t) (rng() % V); };
    auto since = [](std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); };
    auto median = [](std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    for (int f16 = 0; f16 < 2; ++f16) {
        strata::nano::g_act_f16 = f16 != 0;
        const char* const kind = f16 ? "fp16" : "bf16";
        for (int T : {1, 129, 511, 512, 513, 600, 1025, 1400, 3000, 4096}) {
            draw(T);
            std::vector<uint8_t> first;
            bool same = true;
            for (int k = 0; k < kArms; ++k) {
                CK(cudaMemset(s, 0x5A, (size_t) T * H * R * 4));
                CK(cudaMemset(d, 0, (size_t) T * H * 2));
                std::memset(h, 0, (size_t) T * H * 2);
                token_rows(table.data(), RB, ids.data(), T, pieces[k], h, d, s);
                auto got = back(s, (size_t) T * H * R * 4);
                if (k == 0) first = std::move(got);
                else same = same && got == first;
            }
            bad += !same;
            std::printf("embed %s T %4d: %s", kind, T, same ? "same" : "DIFFERENT");
            if (T == 129 || T == 600 || T == 1400 || T == 3000 || T == 4096) {
                std::vector<double> ms_[kArms], host;
                for (int r = 0; r < kReps; ++r)
                    for (int i = 0; i < kArms; ++i) {   // each arm in every place in turn, each run with rows of its own
                        const int k = (r + i) % kArms;
                        draw(T);
                        CK(cudaDeviceSynchronize());
                        const auto t0 = std::chrono::steady_clock::now();
                        token_rows(table.data(), RB, ids.data(), T, pieces[k], h, d, s);
                        ms_[k].push_back(since(t0));
                    }
                for (int r = 0; r < kReps; ++r) {
                    draw(T);
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int t = 0; t < T; ++t) nano_q8_0_row_to_bf16(table.data() + (size_t) ids[(size_t) t] * RB, H, h + (size_t) t * H);
                    host.push_back(since(t0));
                }
                std::printf("; whole path, median of %d, ms: one piece %.3f", kReps, median(ms_[0]));
                for (int k = 1; k < kArms; ++k) {
                    if (pieces[k] < T) std::printf(", %d: %.3f", pieces[k], median(ms_[k]));
                    else std::printf(", %d: (one piece) %.3f", pieces[k], median(ms_[k]));
                }
                std::printf("; the host's conversion alone %.3f", median(host));
            }
            std::printf("\n");
        }
    }
    strata::nano::g_act_f16 = false;
    CK(cudaFreeHost(h)); CK(cudaFree(d)); CK(cudaFree(s));
    return bad;
}
}  // namespace

int nano_upload_parity() {
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    int bad = rows();
    bad += embed();
    CK(cudaStreamDestroy(st));
    return bad;
}
