// qsa_prompt_select against the FP32 scores and the reference top-k: the same cells for every query, bit for bit, and nothing written beside them.
// The control is the matrix-core scorer (STRATA_SELECT_WMMA=1), whose rounding takes other cells here and there: the test must see that.
// Then the time of 8,192 queries against the calls the prompt path made before.
#include "strata/kernels/qsa_prompt_select.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels;

namespace {
constexpr int64_t kD = 128, kH = 4, kR = 4;
constexpr int32_t kMark = 0x5a5a5a5a;
constexpr size_t kGuard = 4096;
void ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::printf("%s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
template <class T> T* dev(size_t n) { T* p = nullptr; ok(cudaMalloc((void**) &p, n * sizeof(T)), "cudaMalloc"); return p; }

struct Data { std::vector<float> keys, q; };
void rms(float* v) { double s = 0; for (int i = 0; i < kD; ++i) s += (double) v[i] * v[i]; const float f = (float) (1.0 / std::sqrt(s / kD + 1e-30)); for (int i = 0; i < kD; ++i) v[i] *= f; }

/// what 0: as in a model (a common part and noise, normed).  1: hardly a key with a score.  2: 40 different keys.  3: scores that rise with the block.
/// 4: far past fp16.  5: one key is not a number.  6: scores in steps, many of the same.  7: neighbouring blocks alike
Data make(int what, int64_t blocks, int64_t nq, uint32_t seed) {
    Data d;
    d.keys.resize((size_t) (blocks * kD));
    d.q.resize((size_t) (nq * kH * kD));
    std::vector<float> dir(kD);
    std::mt19937 rng(seed);
    std::normal_distribution<float> g;
    for (float& x : dir) x = g(rng);
    rms(dir.data());
    std::vector<float> noise(1 << 20);
    for (float& x : noise) x = g(rng);
    const auto key = [&](float* k, int64_t b) {
        const size_t at = (size_t) (rng() % (noise.size() - kD));
        const float c = what == 1 ? 1.5f : what == 3 ? 0.2f + 2.0f * (float) b / (float) blocks : what == 7 ? 0.5f + 0.5f * std::sin((float) (b / 300)) : 0.4f;
        for (int i = 0; i < kD; ++i) k[i] = c * dir[(size_t) i] + noise[at + (size_t) i] * (what == 3 ? 0.02f : 0.7f);
        if (what != 3) { rms(k); for (int i = 0; i < kD; ++i) k[i] *= 0.8f; }
        if (what == 4) for (int i = 0; i < kD; ++i) k[i] *= 20000.0f;
        if (what == 6) for (int i = 0; i < kD; ++i) k[i] = std::round(k[i] * 0.6f);
    };
    for (int64_t b = 0; b < blocks; ++b) {
        if (what == 2 && b >= 40) { const int64_t of = (int64_t) (rng() % 40); std::copy_n(&d.keys[(size_t) (of * kD)], kD, &d.keys[(size_t) (b * kD)]); }
        else key(&d.keys[(size_t) (b * kD)], b);
    }
    if (what == 5) d.keys[(size_t) (blocks / 3 * kD + 7)] = std::nanf("");
    for (int64_t r = 0; r < nq * kH; ++r) {
        float* v = &d.q[(size_t) (r * kD)];
        const size_t at = (size_t) (rng() % (noise.size() - kD));
        const float c = what == 1 ? -3.0f : 0.5f;
        for (int i = 0; i < kD; ++i) v[i] = c * dir[(size_t) i] + noise[at + (size_t) i];
        if (what == 6) for (int i = 0; i < kD; ++i) v[i] = std::round(v[i]);
        else rms(v);
    }
    return d;
}
}  // namespace

int main() {
    const strata::core::ModelGeometry g;
    QsaShapes s{};
    s.idx_dim = kD; s.idx_n_head = kH; s.idx_block = kR; s.idx_top_k = strata::core::kCompiledGeometry.idx_top_k;
    const int64_t cap = s.idx_top_k + s.idx_block - 1, max_blocks = 65536 + 2;
    if (!qsa_prompt_select_on(max_blocks)) { std::printf("SKIP: not for these cards\n"); return 77; }
    cudaStream_t cs;
    ok(cudaStreamCreate(&cs), "cudaStreamCreate");
    float* keys = dev<float>((size_t) (max_blocks * kD));
    float* dead = dev<float>((size_t) kD);
    float* q = dev<float>((size_t) (kPromptSelectRows * kH * kD));
    int32_t* steps = dev<int32_t>((size_t) (kPromptSelectRows * kStepCount));
    int32_t* ids = dev<int32_t>((size_t) (kPromptSelectRows * cap) + kGuard / 4);
    const size_t scratch_most = (size_t) qsa_prompt_select_bytes(kPromptSelectRows);
    uint8_t* scratch = dev<uint8_t>(scratch_most + kGuard);
    float* table = dev<float>((size_t) (256 * max_blocks));
    std::vector<int32_t> st((size_t) (kPromptSelectRows * kStepCount)), got((size_t) (kPromptSelectRows * cap) + kGuard / 4), want(got.size()), count((size_t) kPromptSelectRows);
    std::vector<uint8_t> guard(kGuard);

    const auto set_steps = [&](int64_t p0, int64_t nq) {
        for (int64_t i = 0; i < nq; ++i) {
            int32_t* x = &st[(size_t) (i * kStepCount)];
            x[kStepPos] = (int32_t) (p0 + i); x[kStepNKv] = (int32_t) (p0 + i + 1); x[kStepNBid] = (int32_t) ((p0 + i + 1) / kR);
            x[kStepWidth] = (int32_t) std::min<int64_t>(p0 + i + 1, cap);
        }
        ok(cudaMemcpy(steps, st.data(), (size_t) (nq * kStepCount) * 4, cudaMemcpyHostToDevice), "steps");
        const int64_t last = st[(size_t) ((nq - 1) * kStepCount + kStepNBid)];
        if (last + 1 > max_blocks || nq > kPromptSelectRows || p0 < 0) { std::printf("the test's own ranges are wrong\n"); std::exit(2); }
        return last;
    };
    int bad = 0, cases = 0;
    int64_t queries = 0, searched = 0, control = 0, listed = 0, lists = 0;
    const int64_t at[] = {0, 1, 2030, 2047, 2051, 2052, 3000, 7100, 7168, 7172, 9000, 28600, 60000, 110000, 200000, 262144 - 2048};
    const int64_t rows[] = {1, 7, 16, 17, 300, 2048};
    for (int what = 0; what < 8; ++what) {
        const Data d = make(what, max_blocks, kPromptSelectRows, 11u + (uint32_t) what);
        ok(cudaMemcpy(keys, d.keys.data(), d.keys.size() * 4, cudaMemcpyHostToDevice), "keys");
        ok(cudaMemcpy(q, d.q.data(), d.q.size() * 4, cudaMemcpyHostToDevice), "q");
        ok(cudaMemcpy(dead, d.q.data(), kD * 4, cudaMemcpyHostToDevice), "dead");
        for (const int64_t p0 : at) for (const int64_t nq : rows) {
            if (p0 + nq > 262144) continue;
            if (what != 0 && (nq == 7 || nq == 16)) continue;
            if (what != 0 && nq == 2048 && p0 > 60000 && (what == 1 || what == 2 || what == 4 || what == 5 || what == 6)) continue;   // (every query in full: long)
            const int64_t last = set_steps(p0, nq);
            const size_t bytes = (size_t) qsa_prompt_select_bytes(nq);
            ok(cudaMemset(ids, 0x5a, got.size() * 4), "memset"); ok(cudaMemset(scratch, 0, bytes), "memset"); ok(cudaMemset(scratch + bytes, 0x5a, kGuard), "memset");
            ok(cudaDeviceSynchronize(), "sync");
            if (!qsa_prompt_select(keys, q, steps, nq, last, cap, s, ids, scratch, cs)) { std::printf("refused\n"); return 1; }
            ok(cudaStreamSynchronize(cs), "select");
            ok(cudaMemcpy(got.data(), ids, got.size() * 4, cudaMemcpyDeviceToHost), "ids");
            ok(cudaMemcpy(count.data(), scratch, (size_t) nq * 4, cudaMemcpyDeviceToHost), "count");
            ok(cudaMemcpy(guard.data(), scratch + bytes, kGuard, cudaMemcpyDeviceToHost), "guard");
            for (int64_t i = 0; i < nq; ++i) {
                const int32_t c = count[(size_t) i];
                const bool sel = st[(size_t) (i * kStepCount + kStepNKv)] > cap;
                searched += sel && c < 0;
                if (sel && c > 0) { listed += c; ++lists; }
            }
            for (const bool ctl : {false, true}) {
                if (ctl && (what != 0 || nq != 300)) continue;
                ok(cudaMemset(ids, 0x5a, got.size() * 4), "memset");
                ok(cudaDeviceSynchronize(), "sync");
                for (int64_t t0 = 0; t0 < nq; t0 += 256) {
                    const int64_t nb = std::min<int64_t>(256, nq - t0);
                    if (!ctl || !qsa_block_scores_tc(keys, dead, q + t0 * kH * kD, steps + t0 * kStepCount, nb, max_blocks, s, table, cs, last + 1))
                        qsa_block_scores(keys, dead, q + t0 * kH * kD, steps + t0 * kStepCount, nb, max_blocks, s, table, cs, last + 1);
                    qsa_block_topk_ref(table, steps + t0 * kStepCount, nb, max_blocks, cap, s, ids + t0 * cap, cs);
                }
                ok(cudaStreamSynchronize(cs), "reference");
                ok(cudaMemcpy(want.data(), ids, want.size() * 4, cudaMemcpyDeviceToHost), "ids");
                int64_t rows_off = 0, first = -1;
                for (int64_t i = 0; i < nq; ++i)
                    if (std::memcmp(&got[(size_t) (i * cap)], &want[(size_t) (i * cap)], (size_t) cap * 4) != 0) { ++rows_off; if (first < 0) first = i; }
                if (ctl) { control += rows_off; continue; }
                const bool past = !std::equal(got.begin() + nq * cap, got.end(), want.begin() + nq * cap) ||
                                  std::any_of(guard.begin(), guard.end(), [](uint8_t b) { return b != 0x5a; });
                if (rows_off != 0 || past) {
                    if (bad < 12) std::printf("  data %d, %lld queries from %lld: %lld differ, first %lld (count %d)%s\n", what, (long long) nq, (long long) p0,
                                              (long long) rows_off, (long long) first, first >= 0 ? count[(size_t) first] : 0, past ? ", WRITTEN PAST THE END" : "");
                    ++bad;
                }
                ++cases;
                queries += nq;
            }
        }
        std::printf("data %d: %d cases so far, %d bad, %lld queries searched in full\n", what, cases, bad, (long long) searched);
        std::fflush(stdout);
        if (what == 0 && searched * 50 > queries) { std::printf("  too many of the model-like queries were searched in full\n"); ++bad; }
        if (what == 0) std::printf("  a list holds %.0f blocks\n", (double) listed / (double) std::max<int64_t>(lists, 1));
    }
    const Data d = make(0, max_blocks, kPromptSelectRows, 5);
    ok(cudaMemcpy(keys, d.keys.data(), d.keys.size() * 4, cudaMemcpyHostToDevice), "keys");
    ok(cudaMemcpy(q, d.q.data(), d.q.size() * 4, cudaMemcpyHostToDevice), "q");
    for (const int64_t p0 : {(int64_t) 0, (int64_t) 8192, (int64_t) 20000, (int64_t) 30000, (int64_t) 110000, (int64_t) 200000}) for (const int64_t nq : {(int64_t) 300, (int64_t) 2048}) {
        const int64_t last = set_steps(p0, nq);
        double us[2] = {1e30, 1e30};
        for (int rep = 0; rep < 6; ++rep) for (int form = 0; form < 2; ++form) {
            ok(cudaStreamSynchronize(cs), "sync");
            const auto t = std::chrono::steady_clock::now();
            const int calls = nq == 2048 ? 4 : 1;
            for (int c = 0; c < calls; ++c) {
                if (form == 1) { qsa_prompt_select(keys, q, steps, nq, last, cap, s, ids, scratch, cs); continue; }
                for (int64_t t0 = 0; t0 < nq; t0 += 256) {   // as prefill.cpp: the matrix-core scorer from 28,672 tokens
                    const int64_t nb = std::min<int64_t>(256, nq - t0), active = st[(size_t) ((t0 + nb - 1) * kStepCount + kStepNBid)] + 1;
                    if (active * kR < 28672 || !qsa_block_scores_tc(keys, dead, q + t0 * kH * kD, steps + t0 * kStepCount, nb, max_blocks, s, table, cs, active))
                        qsa_block_scores(keys, dead, q + t0 * kH * kD, steps + t0 * kStepCount, nb, max_blocks, s, table, cs, active);
                    qsa_block_topk(table, steps + t0 * kStepCount, nb, max_blocks, cap, s, ids + t0 * cap, cs, active);
                }
            }
            ok(cudaStreamSynchronize(cs), "sync");
            us[form] = std::min(us[form], std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count());
        }
        std::printf("%lld queries after %lld tokens: %.0f -> %.0f us\n", (long long) (nq == 2048 ? 8192 : nq), (long long) p0, us[0], us[1]);
    }
    const bool blind = control == 0;
    std::printf("%s: %d cases, %lld queries, %d bad, %lld searched in full; control (matrix-core scores): %lld queries differ%s\n", bad || blind ? "FAIL" : "PASS", cases,
                (long long) queries, bad, (long long) searched, (long long) control, blind ? " - THE TEST SEES NOTHING" : "");
    return bad != 0 || blind;
}
