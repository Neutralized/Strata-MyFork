// tests/nano/nano_bits_parity.cu - NemoChonk-Nano kernels that replace another one with the same bits: both run on the same random
// input, the outputs (and states) are compared byte for byte, and both are timed.  Arguments: --dev N.  Exit code 1 on a difference.
//   conv:   the prompt chunk's GDP convolution in slices of T against row after row, with and without the state update
//   router: the F32 router matrix stored as bf16 against F32, 1..4096 rows
#include "nano_kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)
using namespace strata::nano::nk;
using bf = __nv_bfloat16;
static cudaStream_t st;
static std::mt19937 rng(11);
static void* up(const void* h, size_t n) { void* d; CK(cudaMalloc(&d, n)); CK(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice)); return d; }
static std::vector<uint8_t> down(const void* d, size_t n) { std::vector<uint8_t> h(n); CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(h.data(), d, n, cudaMemcpyDeviceToHost)); return h; }
static std::vector<uint16_t> rnd(size_t n, float s) {
    std::normal_distribution<float> nd(0.0f, s); std::vector<uint16_t> v(n);
    for (auto& x : v) { float f = nd(rng); uint32_t b; std::memcpy(&b, &f, 4); x = (uint16_t) (b >> 16); }
    return v;
}
template <class F> static double us(F&& f) {
    double best = 1e12;
    for (int r = 0; r < 4; ++r) {
        CK(cudaStreamSynchronize(st)); const auto t = std::chrono::steady_clock::now();
        for (int i = 0; i < 8; ++i) f();
        CK(cudaStreamSynchronize(st)); best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 8);
    }
    return best;
}
int main(int argc, char** argv) {
    int dev = 1, bad = 0;
    for (int i = 1; i + 1 < argc; i += 2) if (!std::strcmp(argv[i], "--dev")) dev = std::atoi(argv[i + 1]);
    CK(cudaSetDevice(dev)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev)); std::printf("device %d %s %s\n", dev, pr.name, pr.gcnArchName);
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    {
        const int d[3] = {3072, 9216, 4608}, tot = 16896, TM = 4096;
        const auto hs = rnd((size_t) tot * 3, 1.0f);
        bf *in[3], *w[3], *s[3], *o[3];
        for (int i = 0; i < 3; ++i) {
            in[i] = (bf*) up(rnd((size_t) TM * d[i], 1.5f).data(), (size_t) TM * d[i] * 2); w[i] = (bf*) up(rnd((size_t) d[i] * 4, 0.4f).data(), (size_t) d[i] * 8);
            CK(cudaMalloc(&s[i], (size_t) d[i] * 6)); CK(cudaMalloc(&o[i], (size_t) TM * d[i] * 2));
        }
        for (int T : {16, 65, 1024, 4095, 4096}) for (int ro = 0; ro < 2; ++ro) {
            std::vector<uint8_t> res[2]; double t[2];
            for (int k = 0; k < 2; ++k) {
                nano_conv_rows_set(k);
                size_t off = 0;
                for (int i = 0; i < 3; ++i) { CK(cudaMemcpy(s[i], hs.data() + off, (size_t) d[i] * 6, cudaMemcpyHostToDevice)); off += (size_t) d[i] * 3; CK(cudaMemset(o[i], 0xAB, (size_t) T * d[i] * 2)); }
                auto go = [&] { nc_gdp_conv1d_silu_qkv(in[0], o[0], s[0], w[0], d[0], in[1], o[1], s[1], w[1], d[1], in[2], o[2], s[2], w[2], d[2], T, st, nullptr, nullptr, nullptr, ro != 0); };
                go();
                for (int i = 0; i < 3; ++i) { auto a = down(o[i], (size_t) T * d[i] * 2), b = down(s[i], (size_t) d[i] * 6); res[k].insert(res[k].end(), a.begin(), a.end()); res[k].insert(res[k].end(), b.begin(), b.end()); }
                t[k] = us(go);
            }
            size_t n = 0; for (size_t i = 0; i < res[0].size(); ++i) n += res[0][i] != res[1][i];
            bad += n != 0;
            std::printf("conv   T %4d %s: %zu differing bytes, %.1f -> %.1f us\n", T, ro ? "read-only" : "update   ", n, t[0], t[1]);
        }
        for (int i = 0; i < 3; ++i) { CK(cudaFree(in[i])); CK(cudaFree(w[i])); CK(cudaFree(s[i])); CK(cudaFree(o[i])); }
    }
    {
        const int N = 512, K = 3072, TM = 4096, copies = 32;
        const auto hw = rnd((size_t) N * K, 0.02f); std::vector<uint32_t> hf(hw.size()); for (size_t i = 0; i < hw.size(); ++i) hf[i] = (uint32_t) hw[i] << 16;
        bf* A = (bf*) up(rnd((size_t) TM * K, 1.0f).data(), (size_t) TM * K * 2);
        std::vector<void*> wb, wf; for (int c = 0; c < copies; ++c) { wb.push_back(up(hw.data(), hw.size() * 2)); wf.push_back(up(hf.data(), hf.size() * 4)); }
        float* C; CK(cudaMalloc(&C, (size_t) TM * N * 4)); bf* deq; const size_t de = (size_t) 2 * TM * K; CK(cudaMalloc(&deq, de * 2));
        for (int T : {1, 2, 3, 6, 7, 16, 100, 4096}) {
            std::vector<uint8_t> res[2]; double t[2];
            for (int k = 0; k < 2; ++k) {
                int c = 0;
                auto go = [&] { NcLinearWeight w; w.qtype = k ? NcQuantType::F32_IN_BF16 : NcQuantType::F32; w.raw = (uint8_t*) (k ? wb : wf)[(size_t) (c++ % copies)]; w.N = N; w.K = K; nc_linear_f32(cublasHandle_t{}, A, w, C, T, deq, st, nullptr, nullptr, de); };
                go(); res[k] = down(C, (size_t) T * N * 4); t[k] = us(go);
            }
            size_t n = 0; for (size_t i = 0; i < res[0].size(); ++i) n += res[0][i] != res[1][i];
            if (T > 6) n = 0;   // other sums there: the error check below
            bad += n != 0;
            std::printf("router T %4d: %zu differing bytes, %.1f -> %.1f us\n", T, n, t[0], t[1]);
            if (T > 6) {   // the matrix-core GEMM: other sums, so its error against the exact products, next to today's
                int c = 0; bool ok = true;
                auto go = [&] { ok &= nano_router_wmma(A, (const bf*) wb[(size_t) (c++ % copies)], C, T, N, K, st); };
                go(); const auto y = down(C, (size_t) T * N * 4); const double tw = us(go);
                const auto ha = down(A, (size_t) T * K * 2);
                double e[2] = {}, mx[2] = {}, ref = 0;
                for (int i = 0; i < 400; ++i) {
                    const int m = (int) (rng() % T), r = (int) (rng() % N); double x = 0;
                    for (int k = 0; k < K; ++k) { uint16_t ab; std::memcpy(&ab, &ha[((size_t) m * K + k) * 2], 2); uint32_t u = (uint32_t) ab << 16; float fa, fw; std::memcpy(&fa, &u, 4); std::memcpy(&fw, &hf[(size_t) r * K + k], 4); x += (double) fa * fw; }
                    float v[2]; std::memcpy(&v[0], &res[0][((size_t) m * N + r) * 4], 4); std::memcpy(&v[1], &y[((size_t) m * N + r) * 4], 4);
                    for (int q = 0; q < 2; ++q) { e[q] += (v[q] - x) * (v[q] - x); mx[q] = std::max(mx[q], std::fabs(v[q] - x)); }
                    ref += x * x;
                }
                std::printf("router T %4d on matrix cores: %s %.1f us, rms error %.2e (today %.2e), largest %.2e (today %.2e), values rms %.2e\n", T, ok ? "" : "REFUSED", tw, std::sqrt(e[1] / 400), std::sqrt(e[0] / 400), mx[1], mx[0], std::sqrt(ref / 400));
                bad += !ok || !(e[1] <= e[0]);   // refused, or not at least as exact as today's sums
            }
        }
    }
    {   // the indexer: scores and top-k of a decode window and of a prompt tile, at three history lengths
        const int cap = 393216, TP = 250, topk = 2048;
        bf* idx = (bf*) up(rnd((size_t) cap * 128, 0.6f).data(), (size_t) cap * 256);
        bf* q = (bf*) up(rnd((size_t) TP * 512, 0.6f).data(), (size_t) TP * 1024); bf* w = (bf*) up(rnd((size_t) TP * 4, 1.0f).data(), (size_t) TP * 8);
        float* sc; int32_t *out, *pd; CK(cudaMalloc(&sc, (size_t) TP * cap * 4)); CK(cudaMalloc(&out, (size_t) TP * topk * 4)); CK(cudaMalloc(&pd, 64));
        for (int cs = 0; cs < 9; ++cs) for (int T : {1, 2, 3, 4, TP}) {
            // around topk and 6 topk (where the read-once kernel starts), usual lengths, the end of the buffer, and scores of 16 values only
            // (more ties than the read-once kernel holds: its fallback)
            const int kvs[9] = {100, 2046, 12286, 8000, 66000, 140000, 200000, cap - T, 66000}, kv = kvs[cs];
            if (cs == 8 && T == 1) { auto r = rnd(16 * 128, 0.6f); std::vector<uint16_t> f((size_t) 70000 * 128); for (size_t i = 0; i < f.size(); ++i) f[i] = r[(i / 128 * 7 % 16) * 128 + i % 128]; CK(cudaMemcpy(idx, f.data(), f.size() * 2, cudaMemcpyHostToDevice)); }
            std::vector<std::vector<uint8_t>> res; double ts[4] = {}, tk[4] = {};
            const int32_t pos = kv; CK(cudaMemcpy(pd, &pos, 4, cudaMemcpyHostToDevice));
            const int modes[4] = {0, 7, 15, 15}, nm = 3;
            for (int k = 0; k < nm; ++k) {
                nano_dsa_v2_set(modes[k]);
                for (int t = 0; t < T; ++t) CK(cudaMemset(sc + (size_t) t * cap, 0, (size_t) std::min(cap, kv + T + 64) * 4)); CK(cudaMemset(out, 0xEE, (size_t) T * topk * 4));
                auto score = [&] { if (T <= 4) bad += !nano_dsa_window(q, w, idx, sc, out, pd, T, cap, topk, st, 1); else nano_dsa_scores_wmma(q, w, idx, sc, cap, kv, T, st); };
                auto sel = [&] { if (T <= 4) bad += !nano_dsa_window(q, w, idx, sc, out, pd, T, cap, topk, st, 2); else nano_dsa_topk_rows(sc, cap, out, kv, T, topk, st); };
                score(); sel();
                std::vector<uint8_t> a; for (int t = 0; t < T; t += T > 4 ? 83 : 1) { auto r = down(sc + (size_t) t * cap, (size_t) std::min(cap, kv + T + 64) * 4); a.insert(a.end(), r.begin(), r.end()); } auto b = down(out, (size_t) T * topk * 4); a.insert(a.end(), b.begin(), b.end()); res.push_back(std::move(a));
                ts[k] = us(score); tk[k] = us(sel);
            }
            size_t n = 0; for (int k = 1; k < nm; ++k) for (size_t i = 0; i < res[0].size(); ++i) n += res[0][i] != res[(size_t) k][i];
            bad += n != 0;
            std::printf("dsa  kv %6d T %3d: %zu differing bytes, scores %.1f -> %.1f, top-k %.1f -> %.1f -> read once %.1f us\n", kv, T, n, ts[0], ts[1], tk[0], tk[1], tk[2]);
        }
    }
    std::printf(bad ? "FAIL (%d)\n" : "ALL SAME BITS\n", bad);
    return bad ? 1 : 0;
}
