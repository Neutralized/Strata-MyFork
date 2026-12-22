// tests/nano/nano_bits_parity.cu - NemoChonk-Nano kernels that replace another one with the same bits: both run on the same random
// input, the outputs (and states) are compared byte for byte, and both are timed.  Arguments: --dev N.  Exit code 1 on a difference.
//   conv:   the prompt chunk's GDP convolution in slices of T against row after row, with and without the state update
//   router: the F32 router matrix stored as bf16 against F32, 1..4096 rows
#include "nano_kernels.cuh"
#include "strata/nano/state.hpp"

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
    {   // a decode window's attention: today's scalar kernel, matrix cores on bf16, matrix cores on fp16 (K/V rounded from the same floats).
        // Error against the double-precision result of the values each one reads (its own arithmetic), and of the unrounded floats (with storage)
        const int cells = 24576, topk = 2048, TM = 8, HD = 256, H = 16;
        auto gen = [&](size_t n, float s0) { std::normal_distribution<float> nd(0.0f, s0); std::vector<float> v(n); for (auto& x : v) x = nd(rng); return v; };
        auto tob = [](const std::vector<float>& f) { std::vector<uint16_t> r(f.size()); for (size_t i = 0; i < f.size(); ++i) { uint32_t b; std::memcpy(&b, &f[i], 4); r[i] = (uint16_t) ((b + ((b >> 16) & 1u) + 0x7FFFu) >> 16); } return r; };
        auto toh = [](const std::vector<float>& f) { std::vector<uint16_t> r(f.size()); for (size_t i = 0; i < f.size(); ++i) { _Float16 h = (_Float16) f[i]; std::memcpy(&r[i], &h, 2); } return r; };
        auto fb = [](uint16_t x) { uint32_t b = (uint32_t) x << 16; float f; std::memcpy(&f, &b, 4); return f; };
        auto fh = [](uint16_t x) { _Float16 h; std::memcpy(&h, &x, 2); return (float) h; };
        // the second round: scores four times as wide (most weights far under 2^-14, fp16's subnormals); the third: V values in the subnormals
        for (int wide = 0; wide < 3; ++wide) {
        const auto fk = gen((size_t) cells * HD, 0.35f), fv = gen((size_t) cells * HD, wide == 2 ? 2e-5f : 0.8f), fq = gen((size_t) TM * H * HD, wide == 1 ? 10.0f : 2.5f);
        std::vector<int32_t> pg((size_t) cells); for (int i = 0; i < cells; ++i) pg[(size_t) i] = (i * 5) % cells;   // cell i lives in slot pg[i]
        int32_t* page = (int32_t*) up(pg.data(), pg.size() * 4);
        const std::vector<uint16_t> hq[2] = {tob(fq), toh(fq)}, hk[2] = {tob(fk), toh(fk)}, hv[2] = {tob(fv), toh(fv)};
        bf *q[2], *k[2], *v[2];
        for (int f = 0; f < 2; ++f) { q[f] = (bf*) up(hq[f].data(), hq[f].size() * 2); k[f] = (bf*) up(hk[f].data(), hk[f].size() * 2); v[f] = (bf*) up(hv[f].data(), hv[f].size() * 2); }
        bf *kp[2], *vp[2];
        for (int f = 0; f < 2; ++f) { std::vector<uint16_t> a(hk[f].size()), b(hv[f].size()); for (int i = 0; i < cells; ++i) { std::memcpy(&a[(size_t) pg[(size_t) i] * HD], &hk[f][(size_t) i * HD], HD * 2); std::memcpy(&b[(size_t) pg[(size_t) i] * HD], &hv[f][(size_t) i * HD], HD * 2); } kp[f] = (bf*) up(a.data(), a.size() * 2); vp[f] = (bf*) up(b.data(), b.size() * 2); }
        bf* out; float *so, *sm; int32_t *pd, *sp; CK(cudaMalloc(&out, (size_t) TM * H * HD * 2)); CK(cudaMalloc(&so, (size_t) TM * H * 32 * HD * 4)); CK(cudaMalloc(&sm, (size_t) TM * H * 64 * 4)); CK(cudaMalloc(&pd, 64)); CK(cudaMalloc(&sp, (size_t) TM * topk * 4));
        for (int pos : {5, 100, 2044, 2047, 24000}) for (int T : {1, 2, 3, 4, 8}) {
            if (wide && T != 3) continue;
            std::vector<int32_t> ids((size_t) TM * topk, -1);
            for (int t = 0; t < T; ++t) { const int kv = pos + t + 1; if (kv <= topk) for (int i = 0; i < kv; ++i) ids[(size_t) t * topk + i] = i; else { std::vector<int32_t> all((size_t) kv); for (int i = 0; i < kv; ++i) all[(size_t) i] = i; std::shuffle(all.begin(), all.end(), rng); std::sort(all.begin(), all.begin() + topk); std::copy(all.begin(), all.begin() + topk, ids.begin() + (size_t) t * topk); } }
            CK(cudaMemcpy(sp, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice)); const int32_t p0 = pos; CK(cudaMemcpy(pd, &p0, 4, cudaMemcpyHostToDevice));
            double e_own[3] = {}, e_all[3] = {}, tm[3], ref = 0, e_row[2] = {}; bool ok = true; size_t pgd = 0;
            const int nh = 3; std::vector<double> ex[3];   // exact results of heads 0, 7, 15: from the floats, the bf16 values, the fp16 values
            for (int w = 0; w < 3; ++w) for (int t = 0; t < T; ++t) for (int hh : {0, 7, 15}) {
                std::vector<double> x; std::vector<int> c; double mx = -1e300;
                auto at = [&](const std::vector<float>& f, const std::vector<uint16_t>* z, size_t i) { return (double) (w == 0 ? f[i] : w == 1 ? fb(z[0][i]) : fh(z[1][i])); };
                for (int i = 0; i < topk; ++i) { const int j = ids[(size_t) t * topk + i]; if (j < 0) break; double d = 0; for (int n = 0; n < HD; ++n) d += at(fq, hq, ((size_t) t * H + hh) * HD + n) * at(fk, hk, (size_t) j * HD + n); d /= 16; x.push_back(d); c.push_back(j); mx = std::max(mx, d); }
                std::vector<double> o((size_t) HD, 0.0); double l = 0;
                for (size_t i = 0; i < x.size(); ++i) { const double p = std::exp(x[i] - mx); l += p; for (int n = 0; n < HD; ++n) o[(size_t) n] += p * at(fv, hv, (size_t) c[i] * HD + n); }
                for (double y : o) ex[w].push_back(y / l);
            }
            for (int m = 0; m < 3; ++m) {
                const int f = m == 2; strata::nano::g_kv_f16 = f != 0; nano_mqa_window_set(m > 0);
                auto go = [&] { if (m == 0) nc_mqa_attention(q[0], k[0], v[0], sp, topk, out, so, sm, 0, T, H, HD, st, nullptr, NcKvType::BF16, false, pd, nullptr); else ok &= nano_mqa_window(q[f], k[f], v[f], sp, topk, out, so, sm, pd, T, st, nullptr); };
                go(); const auto r = down(out, (size_t) T * H * HD * 2); tm[m] = us(go); size_t i = 0;
                for (int t = 0; t < T; ++t) for (int hh : {0, 7, 15}) for (int n = 0; n < HD; ++n, ++i) { uint16_t b; std::memcpy(&b, &r[(((size_t) t * H + hh) * HD + n) * 2], 2); const double y = fb(b); e_own[m] += (y - ex[1 + f][i]) * (y - ex[1 + f][i]); e_all[m] += (y - ex[0][i]) * (y - ex[0][i]); if (m == 0) ref += ex[0][i] * ex[0][i]; }
                if (m == 0) continue;
                CK(cudaMemset(out, 0, (size_t) T * H * HD * 2)); CK(cudaDeviceSynchronize()); ok &= nano_mqa_window(q[f], kp[f], vp[f], sp, topk, out, so, sm, pd, T, st, page); const auto r2 = down(out, (size_t) T * H * HD * 2);
                for (size_t b = 0; b < r.size(); ++b) pgd += r[b] != r2[b];   // through the page table: the same bits
                nano_mqa_wmma(q[f], k[f], v[f], sp, topk, out, pos, T, st, nullptr); const auto r3 = down(out, (size_t) T * H * HD * 2); i = 0;   // the prompt kernel on the same rows
                for (int t = 0; t < T; ++t) for (int hh : {0, 7, 15}) for (int n = 0; n < HD; ++n, ++i) { uint16_t b; std::memcpy(&b, &r3[(((size_t) t * H + hh) * HD + n) * 2], 2); const double y = fb(b); e_row[f] += (y - ex[1 + f][i]) * (y - ex[1 + f][i]); }
            }
            strata::nano::g_kv_f16 = false; nano_mqa_window_set(-1);
            for (int m = 0; m < 3; ++m) { e_own[m] = std::sqrt(e_own[m] / ref); e_all[m] = std::sqrt(e_all[m] / ref); }
            for (double& y : e_row) y = std::sqrt(y / ref);
            bad += !ok || pgd != 0 || !(e_own[1] <= e_own[0] * 1.01) || (wide < 2 && !(e_all[2] <= e_all[0])) || !(e_row[0] <= e_own[0] * 1.01) || !(e_row[1] <= e_own[2] * 1.01); (void) nh;
            std::printf("mqa%s pos %5d T %d: %sscalar bf16 %.1f us, matrix bf16 %.1f, matrix fp16 %.1f; own error %.3e %.3e %.3e; with storage %.3e %.3e %.3e; prompt kernel %.3e %.3e; page table %zu differing bytes\n", wide == 0 ? " " : wide == 1 ? " wide scores" : " tiny V", pos, T, ok ? "" : "REFUSED ", tm[0], tm[1], tm[2], e_own[0], e_own[1], e_own[2], e_all[0], e_all[1], e_all[2], e_row[0], e_row[1], pgd);
        }
        CK(cudaStreamSynchronize(st)); for (int f = 0; f < 2; ++f) for (bf* z : {q[f], k[f], v[f], kp[f], vp[f]}) CK(cudaFree(z));
        CK(cudaFree(page)); CK(cudaFree(out)); CK(cudaFree(so)); CK(cudaFree(sm)); CK(cudaFree(pd)); CK(cudaFree(sp));
        }
    }
    {   // the window's small launches in one: the same bytes in the caches (host copy, slots through a page table) and the query input
        const int cap = 4096, HX = 3072, TM = 8;
        bf *k = (bf*) up(rnd((size_t) TM * 256, 1.0f).data(), TM * 512), *v = (bf*) up(rnd((size_t) TM * 256, 1.0f).data(), TM * 512), *ik = (bf*) up(rnd((size_t) TM * 128, 1.0f).data(), TM * 256), *x = (bf*) up(rnd((size_t) TM * HX, 1.0f).data(), (size_t) TM * HX * 2);
        bf *w1 = (bf*) up(rnd(128, 1.0f).data(), 256), *b1 = (bf*) up(rnd(128, 0.1f).data(), 256), *w2 = (bf*) up(rnd(HX, 1.0f).data(), HX * 2), *b2 = (bf*) up(rnd(HX, 0.1f).data(), HX * 2);
        std::vector<int32_t> pt((size_t) cap); for (int i = 0; i < cap; ++i) pt[(size_t) i] = i % 3 == 0 ? -1 : (i * 7) % 1024;
        int32_t* page = (int32_t*) up(pt.data(), pt.size() * 4); int32_t* pd; CK(cudaMalloc(&pd, 64));
        uint8_t *c[5]; const size_t cb[5] = {(size_t) cap * 512, (size_t) cap * 512, (size_t) cap * 512, (size_t) cap * 512, (size_t) cap * 256}; for (int i = 0; i < 5; ++i) CK(cudaMalloc(&c[i], cb[i]));
        bf *kn, *qin; CK(cudaMalloc(&kn, TM * 256)); CK(cudaMalloc(&qin, (size_t) TM * HX * 2));
        for (int f = 0; f < 2; ++f) for (int str = 0; str < 2; ++str) for (int T : {1, 2, 3, 4, 8}) {
            const int32_t pos = 1021; CK(cudaMemcpy(pd, &pos, 4, cudaMemcpyHostToDevice)); std::vector<uint8_t> res[2]; double t[2];
            for (int m = 0; m < 2; ++m) {
                for (int i = 0; i < 5; ++i) CK(cudaMemset(c[i], 0x5A, cb[i])); CK(cudaMemset(qin, 0x5A, (size_t) TM * HX * 2));
                auto go = [&] {
                    if (m) { nano_dsa_window_pre(k, v, str ? c[0] : nullptr, str ? c[1] : nullptr, c[2], c[3], str ? page : nullptr, ik, w1, b1, (bf*) c[4], x, w2, b2, qin, pd, T, HX, 1e-5f, f != 0, st); return; }
                    if (str) nano_kv_append_stream(k, v, c[0], c[1], nullptr, nullptr, c[2], c[3], page, 0, T, 256, st, pd); else nc_kv_cache_append(k, v, c[2], c[3], 0, T, 256, st, NcKvType::BF16, pd);
                    nc_layernorm_bf16(ik, w1, b1, kn, T, 128, 1e-5f, st, nullptr, f != 0); nc_idx_k_cache_append(kn, (bf*) c[4], 0, T, 128, st, pd); nc_layernorm_bf16(x, w2, b2, qin, T, HX, 1e-5f, st);
                };
                go(); for (int i = 0; i < 5; ++i) { auto a = down(c[i], cb[i]); res[m].insert(res[m].end(), a.begin(), a.end()); } auto a = down(qin, (size_t) TM * HX * 2); res[m].insert(res[m].end(), a.begin(), a.end()); t[m] = us(go);
            }
            size_t n = 0; for (size_t i = 0; i < res[0].size(); ++i) n += res[0][i] != res[1][i];
            bad += n != 0;
            std::printf("pre  T %d %s %s: %zu differing bytes, %.1f -> %.1f us\n", T, f ? "fp16" : "bf16", str ? "streamed" : "resident", n, t[0], t[1]);
        }
    }
    {   // the indexer's scores on fp16 keys: speed next to bf16, and the error of both against the exact scores of the unrounded floats
        const int cap = 200064, T = 3; std::normal_distribution<float> nd(0.0f, 0.6f); std::vector<float> fk((size_t) cap * 128), fq((size_t) T * 512); for (auto& y : fk) y = nd(rng); for (auto& y : fq) y = nd(rng);
        std::vector<uint16_t> hw((size_t) T * 4, 0x3F00); bf* w = (bf*) up(hw.data(), hw.size() * 2); float* sc; int32_t *o, *pd; CK(cudaMalloc(&sc, (size_t) T * cap * 4)); CK(cudaMalloc(&o, (size_t) T * 8192)); CK(cudaMalloc(&pd, 64));
        const int32_t pos = 200000; CK(cudaMemcpy(pd, &pos, 4, cudaMemcpyHostToDevice)); double e[2] = {}, t[2];
        for (int f = 0; f < 2; ++f) {
            auto cv = [&](const std::vector<float>& a) { std::vector<uint16_t> r(a.size()); for (size_t i = 0; i < a.size(); ++i) { if (f) { _Float16 h = (_Float16) a[i]; std::memcpy(&r[i], &h, 2); } else { uint32_t b; std::memcpy(&b, &a[i], 4); r[i] = (uint16_t) ((b + ((b >> 16) & 1u) + 0x7FFFu) >> 16); } } return r; };
            bf *k = (bf*) up(cv(fk).data(), fk.size() * 2), *q = (bf*) up(cv(fq).data(), fq.size() * 2); strata::nano::g_kv_f16 = f != 0;
            auto go = [&] { bad += !nano_dsa_window(q, w, k, sc, o, pd, T, cap, 2048, st, 1); }; go(); const auto r = down(sc, (size_t) T * cap * 4); t[f] = us(go);
            for (int i = 0; i < 3000; ++i) { const int m = i % T, j = (int) ((i * 6151ll) % 200000); double x = 0; for (int h = 0; h < 4; ++h) { double d = 0; for (int n = 0; n < 128; ++n) d += (double) fq[((size_t) m * 4 + h) * 128 + n] * fk[(size_t) j * 128 + n]; if (d > 0) x += 0.5 * d; } x /= std::sqrt(512.0); float y; std::memcpy(&y, &r[((size_t) m * cap + j) * 4], 4); e[f] += (y - x) * (y - x); }
            strata::nano::g_kv_f16 = false; CK(cudaStreamSynchronize(st)); CK(cudaFree(k)); CK(cudaFree(q));
        }
        bad += !(e[1] <= e[0]);
        std::printf("idx  200K keys T 3: bf16 %.1f us, fp16 %.1f us; rms error with storage %.3e -> %.3e\n", t[0], t[1], std::sqrt(e[0] / 3000), std::sqrt(e[1] / 3000));
    }
    std::printf(bad ? "FAIL (%d)\n" : "ALL SAME BITS\n", bad);
    return bad ? 1 : 0;
}
