// tests/nano/nano_bits_parity.cu - NemoChonk-Nano kernels that replace another one with the same bits: both run on the same random
// input, the outputs (and states) are compared byte for byte, and both are timed.  Arguments: --dev N, --only with a list of head,window,end,rest or of step3kernels,step3probe, or step3 or pass2, borders, drafter, moe, shorthead, byneuron, q2, deckern, decsig, trunk, select alone (each group a process of its own: a first use fixes some modes); any other name or mix fails (none: only the --head part).  Exit code 1 on a difference.
//   conv:   the prompt chunk's GDP convolution in slices of T against row after row, with and without the state update
//   router: the F32 router matrix stored as bf16 against F32, 1..4096 rows
//   window: a decode window's exact expert kernels against the ones before (nano_experts_before.cu), the draft's probability split
//           over blocks against one block, and the end word: the host polls memory only and must never see the word before the data
//   head:   the output head in two halves: read from both, the Q8_0 head's bits; the drafter's read of the upper half against the host.
//           With --head GGUF --offset BYTES --h FILE also on a model's own head and activations
//   step3upload: the prompt's uploads (nano_upload_parity.cu)
//   step3launches: launches joined into one against the sequence they stand for (nano_step3b_launches.cu)
//   borders: a stage's first and last launches: the token rows as exact F32 against the double product, in the streams and in the
//           drafter's norm; the hand-off without its copies, bit for bit (nano_borders_parity.cu)
//   step3kernels, step3probe: the kernels with the live shapes as constants against the ones before; what the card's instructions give (nano_step3b_kernels.cu)
//   pass2:  kernels that compute the same with less work, against the ones before, and the time of both (nano_pass2_*.cu)
//   select: a prompt's selection without a table of the scores, against the one with it, and the time of both (nano_select_parity.cu)
//   flow: a prompt's up projections, weights in slices and experts in batches, against the ways they replace (nano_flow_parity.cu)
//   shorthead: the drafter's head over some rows only, against the whole one: bits, pick, probability, time (nano_short_head_parity.cu)
//   byneuron: the experts' down product with the weights by neuron against the GGUF rows: layout, bits, time (nano_byneuron_parity.cu)
//   q2: the drafter's experts in Q2_0 against the same weights as MXFP4 and against the host, and their time (nano_q2_parity.cu)
//   moe:    the steps of a window's MoE block against the launches they replace (nano_moe_parity.cu)
//   decsig: a window's doorbell, plan and expert rows against the launches they replace (nano_moe_parity.cu)
//   drafter: the drafter's block and its kernels against the ones before (nano_drafter_parity.cu)
//   trunk: the products of a trunk file's FP8 and BF16 matrices against the double product, and their times (nano_trunk_parity.cu)
//   deckern: a window's, a commit's and a draft's kernels with the live sizes as constants against the ones before (nano_deckern_parity.cu)
//   step3:  the kernels whose exchanges, barriers and selections were rewritten against the ones before (nano_step3_parity.cu)
#include "nano_kernels.cuh"
#include "nano_select_before.hpp"
#include "nano_planes.hpp"
#include "strata/nano/state.hpp"
#include "strata/nano/act16.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/nano_experts.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/nano/f32_mid.hpp"
#include "strata/platform/cpu_relax.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)
namespace nano_experts_before {   // nano_experts_before.cu
void grouped(const unsigned long long* grp_up, const unsigned long long* grp_down, size_t down_off, const int32_t* grp_start,
             const int32_t* n_groups, const int32_t* ent_tok, const int32_t* ent_dst, int64_t cap_groups, const uint16_t* x,
             uint16_t* inter, float* out, int n_in, int n_ff, int n_out, float clamp, cudaStream_t s);
}
int nano_pass2_topk();   // nano_pass2_topk.cu
int nano_pass2_sampler();   // nano_pass2_sampler.cu
int nano_pass2_gdp();   // nano_pass2_gdp.cu
int nano_select_parity();   // nano_select_parity.cu
int nano_flow_parity();     // nano_flow_parity.cu
int nano_step3_parity();   // nano_step3_parity.cu
int nano_upload_parity();   // nano_upload_parity.cu
int nano_step3b_launches();   // nano_step3b_launches.cu
int nano_borders_parity();   // nano_borders_parity.cu
int nano_moe_parity(), nano_decsig_parity();   // nano_moe_parity.cu
int nano_drafter_parity();   // nano_drafter_parity.cu
int nano_deckern_parity();   // nano_deckern_parity.cu
int nano_trunk_parity();     // nano_trunk_parity.cu
int nano_short_head_parity();   // nano_short_head_parity.cu
int nano_byneuron_parity();   // nano_byneuron_parity.cu
int nano_q2_parity();   // nano_q2_parity.cu
int nano_step3b_kernels(), nano_step3b_probe();   // nano_step3b_kernels.cu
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
// A decode window's experts in the real shape (768 -> 4096 -> 768): `sizes` = the groups' entry counts, over `EX` different experts
static int window_experts() {
    namespace sk = strata::kernels;
    const int IO = 768, FF = 4096, EX = 40, RT = 16; int bad = 0;
    const size_t ub = (size_t) FF * sk::mxfp4_row_bytes(IO), db = (size_t) IO * sk::mxfp4_row_bytes(FF), eb = ub + db;
    std::vector<uint8_t> w(eb * EX); for (size_t i = 0; i < w.size(); ++i) w[i] = i % 17 == 0 ? (uint8_t) (i % 1700 == 0 ? 0 : 114 + rng() % 8) : (uint8_t) rng();   // (eb is a multiple of 17)
    uint8_t* dw = (uint8_t*) up(w.data(), w.size());
    void *din, *dout, *dx; CK(cudaMalloc(&din, (size_t) 96 * FF * 2)); CK(cudaMalloc(&dout, (size_t) 96 * IO * 4));
    const int save_mid = strata::nano::g_f32_mid; const bool save_16 = strata::nano::g_act_f16;
    sk::nano_experts_force_path(sk::kNanoPathScalar);
    const std::vector<std::vector<int>> cases = {{1}, {1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, {2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 2, 1, 1, 1, 1, 1}, {3, 1, 2, 1, 3, 1, 1, 2, 1, 1, 1, 3, 1, 2, 2, 1, 2, 1, 1},
                                                 {1, 2, 3, 4, 5, 6, 7, 8}, {8, 8, 8, 8, 8, 8, 8, 8, 8, 8}, {11, 1, 9, 2}, {}};
    for (int f16 = 0; f16 < 2; ++f16) for (int mid = 0; mid < 2; ++mid) for (size_t cs = 0; cs < cases.size(); ++cs) {
        strata::nano::g_act_f16 = f16 != 0; strata::nano::g_f32_mid = mid;
        std::vector<float> xf((size_t) RT * IO); { std::normal_distribution<float> nd(0.0f, 1.0f); for (auto& v : xf) v = nd(rng); }
        std::vector<uint16_t> xh(xf.size()); for (size_t i = 0; i < xf.size(); ++i) { if (f16) { _Float16 h = (_Float16) xf[i]; std::memcpy(&xh[i], &h, 2); } else { uint32_t b; std::memcpy(&b, &xf[i], 4); xh[i] = (uint16_t) (b >> 16); } }
        dx = up(xh.data(), xh.size() * 2);
        std::vector<unsigned long long> gu, gd; std::vector<int32_t> gs, tok, dst; int ne = 0;
        for (size_t g = 0; g < cases[cs].size(); ++g) { const unsigned long long p = (unsigned long long) (uintptr_t) (dw + ((g * 7 + cs) % EX) * eb); gu.push_back(p); gd.push_back(p + ub); gs.push_back(ne); for (int e = 0; e < cases[cs][g]; ++e) { tok.push_back((int) (rng() % RT)); dst.push_back(ne++); } }
        gs.push_back(ne); std::shuffle(dst.begin(), dst.end(), rng);
        const int32_t ng = (int32_t) cases[cs].size(); const int64_t cap = std::max(ne, 1), wide = 96;
        gu.resize((size_t) wide + 1); gd.resize((size_t) wide + 1); gs.resize((size_t) wide + 2); tok.resize((size_t) wide); dst.resize((size_t) wide);
        auto *pu = (unsigned long long*) up(gu.data(), gu.size() * 8), *pd = (unsigned long long*) up(gd.data(), gd.size() * 8); auto *ps = (int32_t*) up(gs.data(), gs.size() * 4), *pn = (int32_t*) up(&ng, 4), *pt = (int32_t*) up(tok.data(), tok.size() * 4), *pe = (int32_t*) up(dst.data(), dst.size() * 4);
        std::vector<uint8_t> res[3]; double t[3];   // before (the widest launch); now (the window's own size); now with `down` given on its own
        for (int k = 0; k < 3; ++k) {
            auto go = [&] {
                if (k == 0) nano_experts_before::grouped(pu, nullptr, ub, ps, pn, pt, pe, wide, (uint16_t*) dx, (uint16_t*) din, (float*) dout, IO, FF, IO, 16.0f, st);
                else sk::nano_mxfp4_grouped(pu, k == 2 ? pd : nullptr, k == 2 ? 0 : ub, ps, pn, pt, pe, cap, (uint16_t*) dx, (uint16_t*) din, (float*) dout, IO, FF, IO, 16.0f, st, sk::NanoDown::Rows);
            };
            CK(cudaMemsetAsync(din, 0xAB, (size_t) 96 * FF * 2, st)); CK(cudaMemsetAsync(dout, 0xAB, (size_t) 96 * IO * 4, st)); go();
            res[k] = down(din, (size_t) 96 * FF * 2); const auto o = down(dout, (size_t) 96 * IO * 4); res[k].insert(res[k].end(), o.begin(), o.end()); t[k] = us(go);
        }
        size_t n = 0, live = 0; for (size_t i = 0; i < res[0].size(); ++i) { n += res[0][i] != res[1][i]; n += res[0][i] != res[2][i]; live += res[0][i] != 0xAB; }
        bad += n != 0 || (ne > 0 && live < (size_t) ne * IO);
        std::printf("window experts %s mid %d, %2d groups %2d rows: %zu differing bytes, %.1f -> %.1f us\n", f16 ? "fp16" : "bf16", mid, ng, ne, n, t[0], t[1]);
        for (void* p : {(void*) pu, (void*) pd, (void*) ps, (void*) pn, (void*) pt, (void*) pe, dx}) CK(cudaFree(p));
    }
    strata::nano::g_f32_mid = save_mid; strata::nano::g_act_f16 = save_16; sk::nano_experts_force_path(sk::kNanoPathAuto);
    CK(cudaFree(dw)); CK(cudaFree(din)); CK(cudaFree(dout));
    return bad;
}
static int draft_prob() {
    namespace sk = strata::kernels; const int V = 262144; int bad = 0; double t[2] = {};
    int32_t* id; float *p[2]; void *top, *amax; CK(cudaMalloc(&id, 16)); CK(cudaMalloc(&p[0], 16)); CK(cudaMalloc(&p[1], 16)); CK(cudaMalloc(&top, sk::row_top_prob_scratch_bytes(1))); CK(cudaMemsetAsync(top, 0, sk::row_top_prob_scratch_bytes(1), st));
    CK(cudaMalloc(&amax, sk::argmax_rows_scratch_bytes(1))); CK(cudaMemsetAsync(amax, 0, sk::argmax_rows_scratch_bytes(1), st));
    size_t n = 0; float lo = 2.0f, hi = -1.0f;
    for (int r = 0; r < 24; ++r) {
        std::normal_distribution<float> nd(0.0f, r % 3 == 0 ? 1.0f : r % 3 == 1 ? 3.0f : 12.0f); std::vector<float> l((size_t) V); for (auto& x : l) x = nd(rng); if (r & 1) l[rng() % V] += 10.0f + (float) r;
        float* d = (float*) up(l.data(), l.size() * 4); sk::argmax_rows(d, 1, V, amax, id, st);
        auto a = [&] { sk::row_top_prob(d, 1, V, id, p[0], st); }; auto b = [&] { sk::row_top_prob_split(d, 1, V, id, p[1], top, st); };
        a(); b(); const auto x = down(p[0], 4), y = down(p[1], 4); n += std::memcmp(x.data(), y.data(), 4) != 0; float v; std::memcpy(&v, y.data(), 4); lo = std::min(lo, v); hi = std::max(hi, v);
        if (r < 2) { t[0] = us(a); t[1] = us(b); } CK(cudaStreamSynchronize(st)); CK(cudaFree(d));
    }
    bad += n != 0 || !(lo > 0.0f) || !(hi <= 1.0f);
    std::printf("draft probability: %zu of 24 rows differ (values %.3g .. %.3g), %.1f -> %.1f us\n", n, lo, hi, t[0], t[1]);
    for (void* q : {(void*) id, (void*) p[0], (void*) p[1], top, amax}) CK(cudaFree(q));
    return bad;
}
__global__ void bare_mark_kernel(uint32_t* word, uint32_t value) { *(volatile uint32_t*) word = value; }   // end_mark without its fences
// A window's shape: the host writes mapped staging, launches ONE captured graph (staging -> device, a long kernel, device -> mapped
// hand-off, picks), then the mark as a launch of its own; at the word it checks the hand-off and the picks and at once writes the
// staging and launches the same graph again.  Sometimes the other card reads the hand-off, the driver copies the device buffer to the
// host, or another stream of this card copies it (as the drafter takes the window's last h).  The graph starts by waiting for a flag the
// host raises only when everything is enqueued behind it, as a window's expert layers do.
static int end_word_graph(int dev, bool fenced) {
    namespace sk = strata::kernels; const int N = 3 * 9216, V = 262144, R = 3, reps = fenced ? 20000 : 4000; int nd = 0; CK(cudaGetDeviceCount(&nd)); const int other = nd > 1 ? 1 - dev : -1;
    float *hs, *ds, *ho, *dho, *buf; uint32_t *wh, *wd; int32_t *ph, *pd; const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
    CK(cudaHostAlloc((void**) &hs, (size_t) N * 4, fl)); CK(cudaHostGetDevicePointer((void**) &ds, hs, 0)); CK(cudaHostAlloc((void**) &ho, (size_t) N * 4, fl)); CK(cudaHostGetDevicePointer((void**) &dho, ho, 0));
    CK(cudaHostAlloc((void**) &wh, 256, fl)); CK(cudaHostGetDevicePointer((void**) &wd, wh, 0)); CK(cudaHostAlloc((void**) &ph, 256, fl)); CK(cudaHostGetDevicePointer((void**) &pd, ph, 0)); std::memset(wh, 0, 256); std::memset(ph, 0, 256);
    CK(cudaMalloc(&buf, (size_t) N * 4)); std::vector<float> l((size_t) V, 0.0f); l[7] = 1.0f; float* dl = (float*) up(l.data(), l.size() * 4); const int32_t seven = 7; int32_t* id = (int32_t*) up(&seven, 4);
    float* prob; void *top, *amax; CK(cudaMalloc(&prob, 16)); CK(cudaMalloc(&top, sk::row_top_prob_scratch_bytes(1))); CK(cudaMemsetAsync(top, 0, sk::row_top_prob_scratch_bytes(1), st)); CK(cudaMalloc(&amax, sk::argmax_rows_scratch_bytes(R))); CK(cudaMemsetAsync(amax, 0, sk::argmax_rows_scratch_bytes(R), st));
    cudaStream_t so = nullptr; float *obuf = nullptr, *odho = nullptr;
    if (other >= 0) { CK(cudaSetDevice(other)); CK(cudaStreamCreateWithFlags(&so, cudaStreamNonBlocking)); CK(cudaMalloc(&obuf, (size_t) N * 4)); CK(cudaHostGetDevicePointer((void**) &odho, ho, 0)); CK(cudaSetDevice(dev)); }
    cudaStream_t s2; float* buf2; CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking)); CK(cudaMalloc(&buf2, (size_t) N * 4)); uint32_t *fh, *fd, *eh, *ed; CK(cudaHostAlloc((void**) &fh, 256, fl)); CK(cudaHostGetDevicePointer((void**) &fd, fh, 0)); CK(cudaHostAlloc((void**) &eh, 256, fl)); CK(cudaHostGetDevicePointer((void**) &ed, eh, 0)); std::memset(fh, 0, 256); std::memset(eh, 0, 256);
    cudaGraph_t g; cudaGraphExec_t ex; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    sk::wait_handoff(fd, 1, ed, 0ull, st); sk::copy_from_mapped(buf, ds, N, st); sk::row_top_prob_split(dl, 1, V, id, prob, top, st); sk::argmax_rows(buf, R, N / R, amax, pd, st); sk::copy_from_mapped(dho, buf, N, st);
    CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0)); CK(cudaGraphDestroy(g));
    int lost = 0, wrong = 0, picks = 0, copies = 0, others = 0, n_other = 0, n_copy = 0, n_dev = 0, devs = 0; std::vector<float> back((size_t) N);
    using C = std::chrono::steady_clock; auto secs = [](C::time_point a) { return std::chrono::duration<double>(C::now() - a).count(); };
    for (int i = 0; i < reps && lost < 3; ++i) {
        const int peak = (i * 37) % (N / R); auto val = [&](int j) { return j % (N / R) == peak ? 1e7f : (float) (j + i); };
        for (int j = 0; j < N; ++j) hs[j] = val(j);
        *(volatile uint32_t*) fh = 0; std::atomic_thread_fence(std::memory_order_seq_cst); strata_store_fence();
        CK(cudaGraphLaunch(ex, st)); (void) cudaStreamQuery(st);
        if (fenced) sk::end_mark(wd, (uint32_t) (i + 1), st); else bare_mark_kernel<<<1, 1, 0, st>>>(wd, (uint32_t) (i + 1));
        (void) cudaStreamQuery(st); *(volatile uint32_t*) fh = 1; strata_store_fence();
        const auto t = C::now(); bool in = true; while (*(volatile uint32_t*) wh != (uint32_t) (i + 1)) { strata_cpu_pause(); if (secs(t) > (fenced ? 1.0 : 0.05)) { in = false; break; } }
        if (!in) { ++lost; CK(cudaStreamSynchronize(st)); continue; }
        int late[3]; for (int r = 0; r < R; ++r) { late[r] = ((volatile int32_t*) ph)[r]; picks += late[r] != peak; }   // first: a late word would land during the long compare
        if (late[0] != peak || late[1] != peak || late[2] != peak) { const double d = secs(t); CK(cudaStreamSynchronize(st)); if (picks <= 36) std::printf("  window %d: picks %d %d %d, want %d; after the driver's wait %d %d %d; the word came after %.1f us\n", i, late[0], late[1], late[2], peak, ph[0], ph[1], ph[2], d * 1e6); }
        if (fenced && i % 8 == 5) CK(cudaMemcpyAsync(buf2, buf, (size_t) N * 4, cudaMemcpyDeviceToDevice, s2));
        int w = 0; for (int j = N; j-- > 0;) w += ho[j] != val(j); wrong += w != 0;
        if (fenced && i % 8 == 5) { ++n_dev; CK(cudaStreamSynchronize(s2)); CK(cudaMemcpy(back.data(), buf2, (size_t) N * 4, cudaMemcpyDeviceToHost)); w = 0; for (int j = 0; j < N; ++j) w += back[(size_t) j] != val(j); devs += w != 0; }
        if (fenced && i % 8 == 3 && other >= 0) { ++n_other; CK(cudaSetDevice(other)); sk::copy_from_mapped(obuf, odho, N, so); CK(cudaStreamSynchronize(so)); CK(cudaMemcpy(back.data(), obuf, (size_t) N * 4, cudaMemcpyDeviceToHost)); CK(cudaSetDevice(dev)); w = 0; for (int j = 0; j < N; ++j) w += back[(size_t) j] != val(j); others += w != 0; }
        if (fenced && i % 8 == 7) { ++n_copy; CK(cudaMemcpy(back.data(), buf, (size_t) N * 4, cudaMemcpyDeviceToHost)); w = 0; for (int j = 0; j < N; ++j) w += back[(size_t) j] != val(j); copies += w != 0; }
    }
    CK(cudaStreamSynchronize(st));
    if (fenced) std::printf("window graph + end word: %d windows, %d words never came, %d hand-offs and %d picks not there yet; read by the other card %d of %d wrong, copied by the driver %d of %d wrong, by another stream %d of %d wrong, waits given up %u\n", reps, lost, wrong, picks, others, n_other, copies, n_copy, devs, n_dev, eh[0]);
    else std::printf("  the same without the fences (for comparison, no verdict): %d windows, %d words late or lost, %d hand-offs and %d picks not there yet\n", reps, lost, wrong, picks);
    CK(cudaGraphExecDestroy(ex)); if (other >= 0) { CK(cudaSetDevice(other)); CK(cudaFree(obuf)); CK(cudaStreamDestroy(so)); CK(cudaSetDevice(dev)); }
    for (void* p : {(void*) buf, (void*) dl, (void*) id, (void*) prob, top, amax, (void*) buf2}) CK(cudaFree(p)); CK(cudaStreamDestroy(s2));
    const bool gave_up = eh[0] != 0; for (void* p : {(void*) hs, (void*) ho, (void*) wh, (void*) ph, (void*) fh, (void*) eh}) CK(cudaFreeHost(p));
    return fenced && (lost || wrong || picks || others || copies || devs || gave_up);
}
// The host spins on the end word and reads the data at once, with no driver call after the launch, as Verifier::done and the
// drafter's chain do.  Data: a hand-off's floats (copy_from_mapped's plain stores) and three picks; then mtp_select's own words.
static int end_word() {
    namespace sk = strata::kernels; const int N = 3 * 9216, K = 8, R = 3, V = 4096, reps = 20000; int bad = 0;
    float *h, *hd; uint32_t *wh, *wd; int32_t *ph, *pd; void *amax;
    CK(cudaHostAlloc((void**) &h, (size_t) N * 4, cudaHostAllocMapped | cudaHostAllocPortable)); CK(cudaHostGetDevicePointer((void**) &hd, h, 0));
    CK(cudaHostAlloc((void**) &wh, 256, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void**) &wd, wh, 0)); CK(cudaHostAlloc((void**) &ph, 256, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void**) &pd, ph, 0));
    CK(cudaMalloc(&amax, sk::argmax_rows_scratch_bytes(R))); CK(cudaMemsetAsync(amax, 0, sk::argmax_rows_scratch_bytes(R), st)); std::memset(h, 0, (size_t) N * 4); std::memset(wh, 0, 256); std::memset(ph, 0, 256);
    std::vector<std::vector<float>> src; float *ds[8], *dl[8]; int32_t want[8][3];
    for (int k = 0; k < K; ++k) {
        std::vector<float> v((size_t) N); for (int i = 0; i < N; ++i) v[(size_t) i] = (float) (i + 1) * (k + 1); ds[k] = (float*) up(v.data(), v.size() * 4); src.push_back(v);
        std::vector<float> l((size_t) R * V, 0.0f); for (int r = 0; r < R; ++r) { want[k][r] = (int32_t) (rng() % V); l[(size_t) r * V + want[k][r]] = 1.0f; } dl[k] = (float*) up(l.data(), l.size() * 4);
    }
    cudaEvent_t ev; CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); double late = 0; int lost = 0, wrong = 0, wrong_pick = 0;
    using C = std::chrono::steady_clock; auto secs = [](C::time_point a) { return std::chrono::duration<double>(C::now() - a).count(); };
    for (int i = 0; i < reps && lost < 3; ++i) {
        const int k = i % K; sk::argmax_rows(dl[k], R, V, amax, pd, st); sk::copy_from_mapped(hd, ds[k], N, st); sk::end_mark(wd, (uint32_t) (i + 1), st); CK(cudaEventRecord(ev, st)); (void) cudaStreamQuery(st);
        const auto t = C::now(); bool in = true; while (*(volatile uint32_t*) wh != (uint32_t) (i + 1)) { strata_cpu_pause(); if (secs(t) > 1.0) { in = false; break; } }
        if (!in) { ++lost; CK(cudaStreamSynchronize(st)); continue; }
        for (int r = 0; r < R; ++r) wrong_pick += ((volatile int32_t*) ph)[r] != want[k][r]; wrong += std::memcmp(h, src[(size_t) k].data(), (size_t) N * 4) != 0;
        if (i < 2000) { const auto e = C::now(); while (cudaEventQuery(ev) == cudaErrorNotReady) {} late += secs(e); }
    }
    bad += lost || wrong || wrong_pick;
    std::printf("end word: %d windows, %d words never came, %d hand-offs and %d picks not there yet; the driver's event came %.0f us after the word\n", reps, lost, wrong, wrong_pick, late / 2000 * 1e6);
    // the drafter's words: probability first, then the token
    float *phd, *hin, *ph2; int32_t *row, *tok; CK(cudaHostAlloc((void**) &ph2, 256, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void**) &phd, ph2, 0));
    CK(cudaMalloc(&row, 16)); CK(cudaMemset(row, 0, 16)); CK(cudaMalloc(&tok, 16)); CK(cudaMalloc(&hin, 1536 * 4)); int32_t* di[8]; float* dp[8];
    for (int k = 0; k < K; ++k) { const int32_t a = 100 + k; const float b = 0.1f * (float) (k + 1); di[k] = (int32_t*) up(&a, 4); dp[k] = (float*) up(&b, 4); }
    int lost2 = 0, wrong2 = 0; cudaGraphExec_t ex[8];   // each step a graph, relaunched as soon as its word is seen
    for (int k = 0; k < K; ++k) { cudaGraph_t g; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal)); sk::mtp_select(ds[k], 1536, di[k], row, hin, tok, pd, 1, st, dp[k], phd); CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ex[k], g, nullptr, nullptr, 0)); CK(cudaGraphDestroy(g)); }
    for (int i = 0; i < reps && lost2 < 3; ++i) {
        const int k = i / 2 % K; ((volatile int32_t*) ph)[1] = -1; ((volatile float*) ph2)[1] = -1.0f; std::atomic_thread_fence(std::memory_order_seq_cst);
        CK(cudaGraphLaunch(ex[k], st)); (void) cudaStreamQuery(st);
        const auto t = C::now(); bool in = true; while (((volatile int32_t*) ph)[1] < 0) { strata_cpu_pause(); if (secs(t) > 1.0) { in = false; break; } }
        if (!in) { ++lost2; CK(cudaStreamSynchronize(st)); continue; }
        wrong2 += ((volatile int32_t*) ph)[1] != 100 + k || ((volatile float*) ph2)[1] != 0.1f * (float) (k + 1);
    }
    bad += lost2 || wrong2; std::printf("draft words: %d steps, %d never came, %d with another token or probability\n", reps, lost2, wrong2);
    CK(cudaStreamSynchronize(st)); return bad;
}
// The whole output head's shape, 262,144 x 3,072.  Rows 1000..10999 are one row repeated (equal logits), row
// 20000 has scale 0, rows 30000.. have -128 / 127 only, 40000.. scales near fp16's smallest.
static int head_planes() {
    const int K = 3072, N = 262144, TM = 8, NB = K / 32; int bad = 0; const size_t rb = (size_t) NB * 34;
    std::vector<uint8_t> w(rb * N); uint64_t x = 88172645463325252ull; auto nx = [&] { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; };
    for (int r = 0; r < N; ++r) for (int b = 0; b < NB; ++b) {
        uint8_t* p = &w[r * rb + b * 34]; const uint16_t d = r == 20000 ? 0 : r >= 40000 && r < 40050 ? (uint16_t) (1 + nx() % 900) : (uint16_t) (0x0C00 + nx() % 0x0800); std::memcpy(p, &d, 2);
        for (int j = 0; j < 32; j += 8) { const uint64_t v = nx(), u = nx(); for (int k = 0; k < 8; ++k) { int q = ((int) (int8_t) (v >> (8 * k)) + (int) (int8_t) (u >> (8 * k))) / 2; if (r >= 30000 && r < 30050) q = q < 0 ? -128 : 127; p[2 + j + k] = (uint8_t) (int8_t) q; } }
    }
    for (int r = 1001; r < 11000; ++r) std::memcpy(&w[r * rb], &w[1000 * rb], rb);
    auto h2f = [](uint16_t h) { const int e = (h >> 10) & 31; const float m = (float) (h & 1023) / 1024.0f; const float v = e == 0 ? std::ldexp(m, -14) : std::ldexp(1.0f + m, e - 15); return h & 0x8000 ? -v : v; };
    auto row = [&](int r, std::vector<float>& o, float g) { double n2 = 0; std::vector<float> v((size_t) K); for (int k = 0; k < K; ++k) { const uint8_t* p = &w[r * rb + (size_t) (k / 32) * 34]; uint16_t d; std::memcpy(&d, p, 2); v[(size_t) k] = h2f(d) * (float) (int8_t) p[2 + k % 32]; n2 += (double) v[(size_t) k] * v[(size_t) k]; } const float c = g / (float) std::sqrt(n2 / K + 1e-30); for (int k = 0; k < K; ++k) o[(size_t) k] += c * v[(size_t) k]; };
    // the cases, 8 activation rows each: noise; noise + a little to much of some rows; the repeated row; zeros, one huge value, tiny values
    std::normal_distribution<float> nd(0.0f, 1.0f); std::vector<std::vector<float>> cs; const char* nm[4] = {"noise", "peaked", "10,000 equal rows", "zero / single / tiny"};
    for (int c = 0; c < 4; ++c) { std::vector<float> a((size_t) TM * K); for (int t = 0; t < TM; ++t) { std::vector<float> v((size_t) K); for (auto& y : v) y = nd(rng) * (c == 3 ? 0.0f : 1.0f); if (c == 1) for (int j = 0; j < 5; ++j) row((int) (nx() % N), v, 0.05f * (float) (t + 1) * (float) (j + 1)); if (c == 2) row(1000, v, 0.3f * (float) (t + 1));
        if (c == 3 && t > 0) { if (t < 4) v[(size_t) (nx() % K)] = 100.0f * (float) t; else for (auto& y : v) y = nd(rng) * std::ldexp(1.0f, -14 - 2 * t); } std::copy(v.begin(), v.end(), a.begin() + (size_t) t * K); } cs.push_back(a); }
    uint8_t* dw = (uint8_t*) up(w.data(), w.size()); float* lg; void* act; CK(cudaMalloc(&lg, (size_t) TM * N * 4)); CK(cudaMalloc(&act, nano_planes_act_bytes(TM)));
    std::vector<std::vector<uint8_t>> ref; std::vector<uint16_t*> da; double tq[6] = {};
    for (int f = 0; f < 2; ++f) for (auto& a : cs) { strata::nano::g_act_f16 = f != 0; std::vector<uint16_t> v(a.size()); for (size_t i = 0; i < a.size(); ++i) if (f) { const _Float16 y = (_Float16) a[i]; std::memcpy(&v[i], &y, 2); } else { uint32_t b; std::memcpy(&b, &a[i], 4); v[i] = (uint16_t) (b >> 16); }
        da.push_back((uint16_t*) up(v.data(), v.size() * 2)); bad += !nano_q8x_linear((const bf*) da.back(), dw, K, N, TM, nullptr, lg, nullptr, st, 0.0f); ref.push_back(down(lg, (size_t) TM * N * 4)); }
    strata::nano::g_act_f16 = true; for (int T = 1; T <= 5; ++T) tq[T] = us([&] { (void) nano_q8x_linear((const bf*) da[5], dw, K, N, T, nullptr, lg, nullptr, st, 0.0f); });
    { void* c; CK(cudaMalloc(&c, (size_t) N * 3264)); CK(cudaMemcpyAsync(c, dw, (size_t) N * 3264, cudaMemcpyDeviceToDevice, st)); for (int r = 0; r < N; r += 100000) bad += !nano_planes_make((uint8_t*) c + (size_t) r * 3264, dw, K, N, r, std::min(100000, N - r), st); CK(cudaStreamSynchronize(st)); CK(cudaFree(c)); }
    for (int f = 0; f < 2; ++f) for (int c = 0; c < 4; ++c) for (int T = 8; T >= 1; --T) { strata::nano::g_act_f16 = f != 0; const size_t i = (size_t) f * 4 + c; long long whole = 0; double worst = 0;
        bad += !nano_planes_full(dw, da[i], lg, K, N, T, st); { const auto o = down(lg, (size_t) T * N * 4); for (size_t j = 0; j < o.size(); j += 4) whole += std::memcmp(&o[j], &ref[i][j], 4) != 0; }
        bad += !nano_planes_upper(dw, da[i], lg, K, N, T, act, st); const auto o = down(lg, (size_t) T * N * 4); const auto av = down(da[i], (size_t) T * K * 2); const uint16_t* a = (const uint16_t*) av.data();
        for (int t = 0; t < T; ++t) { std::vector<float> h((size_t) K), sc((size_t) NB); std::vector<int> q((size_t) K); for (int k = 0; k < K; ++k) { const uint16_t u = a[(size_t) t * K + k]; if (f) h[(size_t) k] = h2f(u); else { const uint32_t b = (uint32_t) u << 16; std::memcpy(&h[(size_t) k], &b, 4); } }
            for (int b = 0; b < NB; ++b) { float m = 0; for (int k = 0; k < 32; ++k) m = std::max(m, std::fabs(h[(size_t) b * 32 + k])); sc[(size_t) b] = m * (1.0f / 127.0f); for (int k = 0; k < 32; ++k) q[(size_t) b * 32 + k] = m > 0 ? (int) std::nearbyintf(std::min(127.0f, std::max(-127.0f, h[(size_t) b * 32 + k] / sc[(size_t) b]))) : 0; }
            for (int r : {0, 1, 999, 1000, 5000, 20000, 30001, 40003, 131071, 262142, 262143}) { double v = 0, m = 1e-30; for (int b = 0; b < NB; ++b) { const uint8_t* p = &w[r * rb + (size_t) b * 34]; uint16_t d; std::memcpy(&d, p, 2); int z = 0; for (int k = 0; k < 32; ++k) z += ((((int) (int8_t) p[2 + k]) & ~15) + 8) * q[(size_t) b * 32 + k]; const double y = (double) h2f(d) * sc[(size_t) b] * z; v += y; m += std::fabs(y); } const double e = std::fabs(v - (double) ((const float*) o.data())[(size_t) t * N + r]) / m; worst = e <= worst ? worst : std::isfinite(e) ? e : 1e30; } }
        bad += whole != 0 || !(worst < 3e-6); std::printf("head %s %-20s T %d: both halves: %lld of %d logits differ; the upper half against the host: relative difference %.1e\n", f ? "fp16" : "bf16", nm[c], T, whole, T * N, worst); }
    // a NaN or an infinity in the activations: a row of non-finite logits from both reads, the row beside it untouched
    for (int f = 0; f < 2; ++f) for (int c = 0; c < 2; ++c) { strata::nano::g_act_f16 = f != 0; auto av = down(da[(size_t) f * 4], (size_t) 2 * K * 2); const uint16_t v = c ? (f ? 0x7C00 : 0x7F80) : (f ? 0x7E00 : 0x7FC0); std::memcpy(av.data() + 1717 * 2, &v, 2); uint16_t* x2 = (uint16_t*) up(av.data(), av.size()); int fin = 0, off = 0;
        for (int k = 0; k < 2; ++k) { bad += !(k ? nano_planes_upper(dw, x2, lg, K, N, 2, act, st) : nano_planes_full(dw, x2, lg, K, N, 2, st)); const auto o = down(lg, (size_t) 2 * N * 4); const float* g = (const float*) o.data(); for (int r = 0; r < N; ++r) { fin += std::isfinite(g[r]) && r != 20000; off += k == 0 ? std::memcmp(&g[N + r], &ref[(size_t) f * 4][((size_t) N + r) * 4], 4) != 0 : !std::isfinite(g[N + r]); } }
        bad += fin || off; std::printf("head %s with %s in the activations: %d finite logits in its row, %d wrong ones beside it\n", f ? "fp16" : "bf16", c ? "an infinity" : "a NaN", fin, off); CK(cudaFree(x2)); }
    // an odd number of rows
    { const int M = 32771; uint8_t *q = (uint8_t*) up(w.data(), rb * M), *z; CK(cudaMalloc(&z, rb * M)); bad += !nano_planes_make(q, z, K, M, 0, M, st); strata::nano::g_act_f16 = true; bad += !nano_planes_full(z, da[4], lg, K, M, 3, st); const auto o = down(lg, (size_t) 3 * M * 4); long long d = 0; for (int t = 0; t < 3; ++t) for (int r = 0; r < M; ++r) d += std::memcmp(&o[((size_t) t * M + r) * 4], &ref[4][((size_t) t * N + r) * 4], 4) != 0; bad += d != 0; std::printf("head with %d rows: %lld logits differ\n", M, d); CK(cudaFree(q)); CK(cudaFree(z)); }
    strata::nano::g_act_f16 = true; for (int T = 1; T <= 5; ++T) std::printf("head T %d: Q8_0 head %.0f us -> both halves %.0f us; the upper half %.0f us\n", T, tq[T], us([&] { (void) nano_planes_full(dw, da[5], lg, K, N, T, st); }), us([&] { (void) nano_planes_upper(dw, da[5], lg, K, N, T, act, st); }));
    strata::nano::g_act_f16 = false; CK(cudaStreamSynchronize(st)); for (auto* p : da) CK(cudaFree(p)); for (void* p : {(void*) dw, (void*) lg, act}) CK(cudaFree(p));
    return bad;
}

// A model's own head and activations: the drafts' choices from the upper half against those from a Q4_0 copy, both against the whole head.
// --head GGUF --offset BYTES (output.weight, Q8_0 262,144 x 3,072) --h FILE (fp16 rows of 3,072)
static int head_real(const char* gguf, long long off, const char* hf) {
    const int K = 3072, N = 262144; int bad = 0; const size_t wb = (size_t) N * 3264; std::vector<uint8_t> w(wb); std::vector<uint16_t> h;
    if (std::FILE* f = std::fopen(gguf, "rb")) { _fseeki64(f, off, SEEK_SET); if (std::fread(w.data(), 1, wb, f) != wb) return 1; std::fclose(f); } else return 1;
    if (std::FILE* f = std::fopen(hf, "rb")) { _fseeki64(f, 0, SEEK_END); h.resize((size_t) _ftelli64(f) / 2); _fseeki64(f, 0, SEEK_SET); if (std::fread(h.data(), 2, h.size(), f) != h.size()) return 1; std::fclose(f); } else return 1;
    const int R = (int) (h.size() / K); auto h2f = [](uint16_t v) { _Float16 y; std::memcpy(&y, &v, 2); return (float) y; };
    std::vector<uint8_t> w4((size_t) N * 96 * 18); for (size_t b = 0; b < (size_t) N * 96; ++b) { const uint8_t* p = &w[b * 34]; uint16_t d; std::memcpy(&d, p, 2); float v[32], mx = 0, am = 0; for (int k = 0; k < 32; ++k) { v[k] = h2f(d) * (float) (int8_t) p[2 + k]; if (std::fabs(v[k]) > am) { am = std::fabs(v[k]); mx = v[k]; } }   // quantize_row_q4_0_ref
        const float e = mx / -8.0f, ie = e != 0.0f ? 1.0f / e : 0.0f; const _Float16 eh = (_Float16) e; std::memcpy(&w4[b * 18], &eh, 2); for (int k = 0; k < 16; ++k) { const int x0 = std::min(15, (int) (int8_t) (v[k] * ie + 8.5f)), x1 = std::min(15, (int) (int8_t) (v[k + 16] * ie + 8.5f)); w4[b * 18 + 2 + k] = (uint8_t) (x0 | x1 << 4); } }
    uint8_t *dw = (uint8_t*) up(w.data(), wb), *dq = (uint8_t*) up(w4.data(), w4.size()); uint16_t* dh = (uint16_t*) up(h.data(), h.size() * 2); strata::nano::g_act_f16 = true;
    float *l8, *lg; void* act; CK(cudaMalloc(&l8, (size_t) 8 * N * 4)); CK(cudaMalloc(&lg, (size_t) 8 * N * 4)); CK(cudaMalloc(&act, 8 * 96 * 36)); std::vector<std::vector<uint8_t>> ref; double t[3] = {};
    const auto run = [&](int k, int a, int T) { const uint16_t* x = dh + (size_t) a * K; if (k == 0) return nano_planes_full(dw, x, l8, K, N, T, st); if (k == 1) return nano_planes_upper(dw, x, lg, K, N, T, act, st); nano_quant_q8_1((const bf*) x, act, T, K, st); strata::kernels::native_mmvq(2, dq, act, lg, K, N, T, st); return true; };
    for (int a = 0; a + 8 <= R; a += 8) { bad += !nano_q8x_linear((const bf*) (dh + (size_t) a * K), dw, K, N, 8, nullptr, l8, nullptr, st, 0.0f); ref.push_back(down(l8, (size_t) 8 * N * 4)); }
    { void* c; CK(cudaMalloc(&c, (size_t) N * 3264)); CK(cudaMemcpyAsync(c, dw, (size_t) N * 3264, cudaMemcpyDeviceToDevice, st)); for (int r = 0; r < N; r += 100000) bad += !nano_planes_make((uint8_t*) c + (size_t) r * 3264, dw, K, N, r, std::min(100000, N - r), st); CK(cudaStreamSynchronize(st)); CK(cudaFree(c)); } long long wrong = 0; int n = 0; int same[3] = {}, over[3] = {}, agree[3] = {}; double dp[3] = {}, own[3] = {};
    for (int a = 0; a + 8 <= R; a += 8) { bad += !run(0, a, 8); const auto z = down(l8, (size_t) 8 * N * 4); const float* p0 = (const float*) ref[(size_t) a / 8].data(); for (size_t j = 0; j < (size_t) 8 * N; ++j) wrong += std::memcmp(z.data() + j * 4, p0 + j, 4) != 0;
        for (int k = 1; k < 3; ++k) { bad += !run(k, a, 8); const auto y = down(lg, (size_t) 8 * N * 4); for (int i = 0; i < 8; ++i) { const float *p = p0 + (size_t) i * N, *q = (const float*) y.data() + (size_t) i * N; const int tp = (int) (std::max_element(p, p + N) - p), tq = (int) (std::max_element(q, q + N) - q); double sp = 0, sq = 0; for (int r = 0; r < N; ++r) { sp += std::exp((double) p[r] - p[tp]); sq += std::exp((double) q[r] - q[tq]); } const double pq = 1 / sq, pt = std::exp((double) p[tq] - p[tp]) / sp; same[k] += tp == tq; over[k] += pq >= 0.5; agree[k] += (pq >= 0.5) == (1 / sp >= 0.5); dp[k] += std::fabs(pq - pt); own[k] += pt; n += k == 1; } } }
    bad += wrong != 0; std::printf("head real: %d rows, both halves: %lld logits with other bits\n", n, wrong);
    for (int k = 1; k < 3; ++k) std::printf("head real, drafts from %s: the whole head's top token in %d, its probability there %.4f on average; own probability off by %.4f; %d at 0.5 or more, the same side of 0.5 in %d\n", k == 1 ? "the upper half" : "a Q4_0 copy   ", same[k], own[k] / n, dp[k] / n, over[k], agree[k]);
    for (int k = 0; k < 3; ++k) { CK(cudaDeviceSynchronize()); const auto t0 = std::chrono::steady_clock::now(); for (int a = 0; a < 560; ++a) (void) run(k, a % R, 1); CK(cudaStreamSynchronize(st)); t[k] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 560; }
    std::printf("head real T 1: both halves %.0f us; the drafts' read: a Q4_0 copy %.0f us -> the upper half %.0f us\n", t[0], t[2], t[1]);
    strata::nano::g_act_f16 = false; for (void* p : {(void*) dw, (void*) dq, (void*) dh, (void*) lg, (void*) l8, act}) CK(cudaFree(p)); return bad;
}
int main(int argc, char** argv) {
    int dev = 1, bad = 0; std::string only = "head,window,end,rest"; const char *hg = nullptr, *hh = nullptr; long long ho = 0;
    for (int i = 1; i + 1 < argc; i += 2) if (!std::strcmp(argv[i], "--dev")) dev = std::atoi(argv[i + 1]); else if (!std::strcmp(argv[i], "--only")) only = argv[i + 1];
        else if (!std::strcmp(argv[i], "--head")) hg = argv[i + 1]; else if (!std::strcmp(argv[i], "--offset")) ho = std::atoll(argv[i + 1]); else if (!std::strcmp(argv[i], "--h")) hh = argv[i + 1];
    std::vector<std::string> names(1);   // (cmd.exe may leave the quotes on)
    for (char c : only) if (c == ',') names.emplace_back(); else if (c != '"' && c != ' ') names.back() += c;
    auto part = [&](const char* p) { return std::find(names.begin(), names.end(), p) != names.end(); };
    int group = -1;
    for (const auto& n : names) {
        const int g = n == "head" || n == "window" || n == "end" || n == "rest" || (n == "none" && hg != nullptr && hh != nullptr) ? 0 : n == "step3kernels" || n == "step3probe" ? 1 : n == "step3" ? 2 : n == "step3upload" ? 3 : n == "step3launches" ? 4 : n == "pass2" ? 5 : n == "borders" ? 6 : n == "drafter" ? 7 : n == "moe" ? 8 : n == "shorthead" ? 9 : n == "byneuron" ? 10 : n == "q2" ? 12 : n == "deckern" ? 13 : n == "decsig" ? 14 : n == "trunk" ? 15 : n == "select" ? 16 : n == "flow" ? 17 : 11;
        if (g == 11 || (group >= 0 && g != group)) { std::printf("--only %s: %s\nFAILED\n", only.c_str(), g == 11 ? ("no part \"" + n + "\"").c_str() : "head,window,end,rest or step3kernels,step3probe or one of step3, step3upload, step3launches, pass2, borders, drafter, moe, shorthead, byneuron, q2, deckern, decsig, trunk, select, flow in one call"); return 1; }
        group = g;
    }
    CK(cudaSetDevice(dev)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev)); std::printf("device %d %s %s\n", dev, pr.name, pr.gcnArchName);
    if (group > 0) {
        if (part("step3kernels")) bad += nano_step3b_kernels();
        if (part("step3probe")) bad += nano_step3b_probe();
        if (part("step3")) bad += nano_step3_parity();
        if (part("step3upload")) bad += nano_upload_parity();
        if (part("step3launches")) bad += nano_step3b_launches();
        if (part("pass2")) bad += nano_pass2_topk();
        if (part("pass2")) bad += nano_pass2_sampler();
        if (part("pass2")) bad += nano_pass2_gdp();
        if (part("borders")) bad += nano_borders_parity();
        if (part("drafter")) bad += nano_drafter_parity();
        if (part("moe")) bad += nano_moe_parity();
        if (part("decsig")) bad += nano_decsig_parity();
        if (part("shorthead")) bad += nano_short_head_parity();
        if (part("byneuron")) bad += nano_byneuron_parity();
        if (part("q2")) bad += nano_q2_parity();
        if (part("deckern")) bad += nano_deckern_parity();
        if (part("trunk")) bad += nano_trunk_parity();
        if (part("select")) bad += nano_select_parity();
        if (part("flow")) bad += nano_flow_parity();
        std::printf(bad ? "FAIL (%d)\n" : part("q2") || part("trunk") ? "ALL PASSED\n" : "ALL SAME BITS\n", bad); return bad ? 1 : 0;
    }
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::printf("part step3 not run (the kernels before the rewrite against now): --only step3\n");
    if (part("head")) bad += head_planes();
    if (hg != nullptr && hh != nullptr) bad += head_real(hg, ho, hh);
    if (part("window")) { bad += window_experts(); bad += draft_prob(); }
    if (part("end")) { bad += end_word(); bad += end_word_graph(dev, true); (void) end_word_graph(dev, false); }
    if (!part("rest")) {
        std::printf(bad ? "FAILED\n" : "ALL SAME BITS\n");
        return bad != 0;
    }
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
        std::vector<float> fw((size_t) T * 4); for (auto& y : fw) y = 0.5f + nd(rng); float* sc; int32_t *o, *pd; CK(cudaMalloc(&sc, (size_t) T * cap * 4)); CK(cudaMalloc(&o, (size_t) T * 8192)); CK(cudaMalloc(&pd, 64));
        const int32_t pos = 200000; CK(cudaMemcpy(pd, &pos, 4, cudaMemcpyHostToDevice)); double e[2] = {}, t[2];
        for (int f = 0; f < 2; ++f) {
            auto cv = [&](const std::vector<float>& a) { std::vector<uint16_t> r(a.size()); for (size_t i = 0; i < a.size(); ++i) { if (f) { _Float16 h = (_Float16) a[i]; std::memcpy(&r[i], &h, 2); } else { uint32_t b; std::memcpy(&b, &a[i], 4); r[i] = (uint16_t) ((b + ((b >> 16) & 1u) + 0x7FFFu) >> 16); } } return r; };
            bf *k = (bf*) up(cv(fk).data(), fk.size() * 2), *q = (bf*) up(cv(fq).data(), fq.size() * 2), *w = (bf*) up(cv(fw).data(), fw.size() * 2); strata::nano::g_kv_f16 = f != 0;
            auto go = [&] { bad += !nano_dsa_window(q, w, k, sc, o, pd, T, cap, 2048, st, 1); }; go(); const auto r = down(sc, (size_t) T * cap * 4); t[f] = us(go);
            for (int i = 0; i < 3000; ++i) { const int m = i % T, j = (int) ((i * 6151ll) % 200000); double x = 0; for (int h = 0; h < 4; ++h) { double d = 0; for (int n = 0; n < 128; ++n) d += (double) fq[((size_t) m * 4 + h) * 128 + n] * fk[(size_t) j * 128 + n]; if (d > 0) x += (double) fw[(size_t) m * 4 + h] * d; } x /= std::sqrt(512.0); float y; std::memcpy(&y, &r[((size_t) m * cap + j) * 4], 4); e[f] += (y - x) * (y - x); }
            strata::nano::g_kv_f16 = false; CK(cudaStreamSynchronize(st)); CK(cudaFree(k)); CK(cudaFree(q)); CK(cudaFree(w));
        }
        bad += !(e[1] <= e[0]);
        std::printf("idx  200K keys T 3: bf16 %.1f us, fp16 %.1f us; rms error with storage %.3e -> %.3e\n", t[0], t[1], std::sqrt(e[0] / 3000), std::sqrt(e[1] / 3000));
    }
    {   // STRATA_NANO_F32_MID: each step without its inner bf16 rounding, against the same step in double precision next to today's
        const int H = 3072, T = 3; auto B2F = [](uint16_t x) { uint32_t b = (uint32_t) x << 16; float f; std::memcpy(&f, &b, 4); return f; };
        auto F2B = [](float f) { uint32_t b; std::memcpy(&b, &f, 4); return (uint16_t) ((b + ((b >> 16) & 1u) + 0x7FFFu) >> 16); };
        auto gen = [&](size_t n, float s0) { std::normal_distribution<float> nd(0.0f, s0); std::vector<float> v(n); for (auto& x : v) x = nd(rng); return v; };
        auto tob = [&](const std::vector<float>& f) { std::vector<uint16_t> r(f.size()); for (size_t i = 0; i < f.size(); ++i) r[i] = F2B(f[i]); return r; };
        auto rms = [](double e, double r) { return std::sqrt(e / r); };
        {   // the streams: a layer's update written, the next input read (mix, RMSNorm)
            const auto st0 = gen((size_t) T * 3 * H, 3.0f), u = gen((size_t) T * H, 1.0f), x = gen((size_t) T * H, 0.7f); const auto nw = rnd(H, 1.0f);
            const std::vector<float> wr = {0.9f, 1.1f, 0.4f}, ret = {0.97f, 0.99f, 0.95f}, rd = {0.8f, 0.3f, 0.6f};
            float *dst = (float*) up(st0.data(), st0.size() * 4), *dw = (float*) up(wr.data(), 12), *dr = (float*) up(ret.data(), 12), *drd = (float*) up(rd.data(), 12); bf* dn = (bf*) up(nw.data(), H * 2); bf* out; CK(cudaMalloc(&out, (size_t) T * H * 2));
            const auto ub = tob(u), xb = tob(x); void *du[2] = {up(ub.data(), ub.size() * 2), up(u.data(), u.size() * 4)}, *dx[2] = {up(xb.data(), xb.size() * 2), up(x.data(), x.size() * 4)};
            double es[2] = {}, eo[2] = {}, rs = 0, ro = 0, tm[2]; std::vector<uint8_t> sep;
            for (int m = 0; m < 2; ++m) for (int fused = 0; fused < 2; ++fused) {
                strata::nano::g_f32_mid = m; CK(cudaMemcpy(dst, st0.data(), st0.size() * 4, cudaMemcpyHostToDevice));
                auto go = [&] { if (fused) nc_wide_write_read(dst, (bf*) du[m], (bf*) dx[m], dw, dr, 1.0f, drd, dn, out, T, H, 1e-5f, st, true, m != 0); else { nc_wide_write(dst, (bf*) du[m], (bf*) dx[m], dw, dr, 1.0f, T, H, 3, st, true, m != 0); nc_wide_read_rmsnorm(dst, drd, dn, out, T, H, 3, 1e-5f, st, true); } };
                go(); auto a = down(dst, st0.size() * 4), b = down(out, (size_t) T * H * 2); if (fused) tm[m] = us(go);
                auto j = a; j.insert(j.end(), b.begin(), b.end()); if (!fused) { sep = j; continue; } if (sep != j) { ++bad; std::printf("mid  streams: the fused pass differs from the two passes\n"); }
                for (int t = 0; t < T; ++t) { std::vector<double> mix((size_t) H); double sq = 0; for (int h = 0; h < H; ++h) { double v = 0; for (int r = 0; r < 3; ++r) { const size_t i = ((size_t) t * 3 + r) * H + h; const double y = (double) st0[i] * ret[r] + (double) wr[r] * ((double) u[(size_t) t * H + h] + x[(size_t) t * H + h]); float g; std::memcpy(&g, &a[i * 4], 4); es[m] += (g - y) * (g - y); if (!m) rs += y * y; v += y * rd[r]; } mix[h] = v; sq += v * v; } const double inv = 1 / std::sqrt(sq / H + 1e-5); for (int h = 0; h < H; ++h) { const double y = mix[h] * inv * B2F(nw[h]); uint16_t g; std::memcpy(&g, &b[((size_t) t * H + h) * 2], 2); eo[m] += (B2F(g) - y) * (B2F(g) - y); if (!m) ro += y * y; } }
            }
            bad += !(es[1] < es[0]) || !(eo[1] < eo[0]);
            std::printf("mid  streams: error of the streams %.2e -> %.2e, of the next input %.2e -> %.2e, %.1f -> %.1f us\n", rms(es[0], rs), rms(es[1], rs), rms(eo[0], ro), rms(eo[1], ro), tm[0], tm[1]);
        }
        {   // up projection + clamped ReLU^2
            const int N = 4096, K = H; std::vector<uint8_t> w((size_t) N * (K / 32) * 34); for (size_t b = 0; b < w.size() / 34; ++b) { _Float16 d = (_Float16) (0.0002f * (1 + rng() % 8)); std::memcpy(&w[b * 34], &d, 2); for (int i = 0; i < 32; ++i) w[b * 34 + 2 + i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127); }
            const auto a = rnd((size_t) T * K, 1.0f); void* dw = up(w.data(), w.size()); bf* da = (bf*) up(a.data(), a.size() * 2); bf* c; CK(cudaMalloc(&c, (size_t) T * N * 2)); double e[2] = {}, r = 0, tm[2]; bool ok = true;
            for (int m = 0; m < 2; ++m) {
                auto go = [&] { if (m) ok &= nano_q8x_linear(da, dw, K, N, T, c, nullptr, nullptr, st, 16.0f); else { ok &= nano_q8x_linear(da, dw, K, N, T, c, nullptr, nullptr, st); nc_clamped_relu2_inplace(c, (int64_t) T * N, 16.0f, st, nullptr, N); } };
                go(); const auto g = down(c, (size_t) T * N * 2); tm[m] = us(go);
                for (int t = 0; t < T; ++t) for (int n = 0; n < N; n += 7) { double y = 0; for (int b = 0; b < K / 32; ++b) { const uint8_t* q = &w[((size_t) n * (K / 32) + b) * 34]; _Float16 d; std::memcpy(&d, q, 2); double z = 0; for (int i = 0; i < 32; ++i) z += (double) (int8_t) q[2 + i] * B2F(a[(size_t) t * K + b * 32 + i]); y += z * (double) (float) d; } y = y > 0 ? 16 * std::tanh(y / 16) : 0; y *= y; uint16_t v; std::memcpy(&v, &g[((size_t) t * N + n) * 2], 2); e[m] += (B2F(v) - y) * (B2F(v) - y); if (!m) r += y * y; }
            }
            bad += !ok || !(e[1] < e[0]); std::printf("mid  up projection + activation: %serror %.2e -> %.2e, %.1f -> %.1f us\n", ok ? "" : "REFUSED ", rms(e[0], r), rms(e[1], r), tm[0], tm[1]);
        }
        {   // the SSM: state and output with the gates and the output as F32; the commit's replay gives the update's state
            const int HD = 24, DK = 128, DV = 64, HH = 3; const auto q = rnd((size_t) T * HD * DK, 1.0f), k = rnd((size_t) T * HH * HD * DK, 1.0f), v = rnd((size_t) T * HH * HD * DV, 1.0f);
            const auto dc = gen((size_t) T * HD, 1.0f), be = gen((size_t) T * HH * HD, 1.0f), al = gen(HD, 0.3f), dt = gen(HD, 0.5f), s0 = gen((size_t) HD * DV * DK, 1.0f); std::vector<float> na(HD); for (int i = 0; i < HD; ++i) na[i] = -std::exp(al[i] - 3.0f);
            const auto dcb = tob(dc), beb = tob(be); bf *dq = (bf*) up(q.data(), q.size() * 2), *dk = (bf*) up(k.data(), k.size() * 2), *dv = (bf*) up(v.data(), v.size() * 2); void *dd[2] = {up(dcb.data(), dcb.size() * 2), up(dc.data(), dc.size() * 4)}, *db[2] = {up(beb.data(), beb.size() * 2), up(be.data(), be.size() * 4)};
            float *A = (float*) up(na.data(), HD * 4), *bias = (float*) up(dt.data(), HD * 4), *ss; void* out; CK(cudaMalloc(&ss, s0.size() * 4)); CK(cudaMalloc(&out, (size_t) T * HD * DV * 4));
            std::vector<double> S(s0.begin(), s0.end()), O((size_t) T * HD * DV); auto sp = [](double x) { return x > 0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); };
            for (int h = 0; h < HD; ++h) for (int t = 0; t < T; ++t) { double* Z = &S[(size_t) h * DV * DK]; const double g = std::exp((double) na[h] * sp((double) dc[(size_t) t * HD + h] + dt[h])); for (int i = 0; i < DV * DK; ++i) Z[i] *= g;
                for (int u = 0; u < HH; ++u) { const size_t ki = ((size_t) t * HH + u) * HD + h; double n2 = 1e-6; for (int i = 0; i < DK; ++i) { const double z = B2F(k[ki * DK + i]); n2 += z * z; } const double kin = 1 / std::sqrt(n2), bt = 1 / (1 + std::exp(-(double) be[ki])); for (int r = 0; r < DV; ++r) { double d = 0; for (int i = 0; i < DK; ++i) d += Z[r * DK + i] * B2F(k[ki * DK + i]) * kin; d = (B2F(v[ki * DV + r]) - d) * bt; for (int i = 0; i < DK; ++i) Z[r * DK + i] += d * B2F(k[ki * DK + i]) * kin; } }
                double n2 = 1e-6; for (int i = 0; i < DK; ++i) { const double z = B2F(q[((size_t) t * HD + h) * DK + i]); n2 += z * z; } const double qi = 1 / std::sqrt(n2) / std::sqrt(128.0); for (int r = 0; r < DV; ++r) { double d = 0; for (int i = 0; i < DK; ++i) d += Z[r * DK + i] * B2F(q[((size_t) t * HD + h) * DK + i]) * qi; O[((size_t) t * HD + h) * DV + r] = d; } }
            double es[2] = {}, eo[2] = {}, rs = 0, ro = 0, tm[2]; std::vector<uint8_t> upd;
            for (int m = 0; m < 2; ++m) {
                CK(cudaMemcpy(ss, s0.data(), s0.size() * 4, cudaMemcpyHostToDevice)); auto go = [&](bool rdonly) { nc_gdp_recurrence(dq, dk, dv, (bf*) dd[m], (bf*) db[m], A, bias, ss, (bf*) out, T, HD, DK, DV, HH, -1e30f, st, nullptr, true, true, rdonly, m ? 3u : 0u); };
                go(false); const auto a = down(ss, s0.size() * 4), b = down(out, (size_t) T * HD * DV * 4); tm[m] = us([&] { go(true); }); if (m) upd = a;
                for (size_t i = 0; i < S.size(); ++i) { float g; std::memcpy(&g, &a[i * 4], 4); es[m] += (g - S[i]) * (g - S[i]); if (!m) rs += S[i] * S[i]; }
                for (size_t i = 0; i < O.size(); ++i) { float g; if (m) std::memcpy(&g, &b[i * 4], 4); else { uint16_t z; std::memcpy(&z, &b[i * 2], 2); g = B2F(z); } eo[m] += (g - O[i]) * (g - O[i]); if (!m) ro += O[i] * O[i]; }
            }
            const int nq = HD * DK, nk = HH * HD * DK, nv = HH * HD * DV, nb = HH * HD; const size_t rb = (size_t) (nq + nk + nv) * 2 + (size_t) (HD + nb) * 4; void* rp; CK(cudaMalloc(&rp, rb * T)); bf *q2, *k2, *v2, *d2, *b2; CK(cudaMalloc(&q2, (size_t) T * nq * 2)); CK(cudaMalloc(&k2, (size_t) T * nk * 2)); CK(cudaMalloc(&v2, (size_t) T * nv * 2)); CK(cudaMalloc(&d2, (size_t) T * HD * 4)); CK(cudaMalloc(&b2, (size_t) T * nb * 4));
            nano_gdp_replay_pack(dq, dk, dv, (bf*) dd[1], (bf*) db[1], rp, 0, T, nq, nk, nv, HD, nb, rb, st, 1u); nano_gdp_replay_unpack(rp, 0, T, q2, k2, v2, d2, b2, nq, nk, nv, HD, nb, rb, st, 1u);
            CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(ss, s0.data(), s0.size() * 4, cudaMemcpyHostToDevice)); nc_gdp_recurrence(q2, k2, v2, d2, b2, A, bias, ss, (bf*) out, T, HD, DK, DV, HH, -1e30f, st, nullptr, true, true, false, 1u); const bool same = down(ss, s0.size() * 4) == upd;
            bad += !same || !(es[1] < es[0]) || !(eo[1] < eo[0]);
            std::printf("mid  SSM: error of the state %.2e -> %.2e, of the output %.2e -> %.2e, %.1f -> %.1f us; commit %s the update's state\n", rms(es[0], rs), rms(es[1], rs), rms(eo[0], ro), rms(eo[1], ro), tm[0], tm[1], same ? "gives" : "DIFFERS from");
        }
        strata::nano::g_f32_mid = -1;
    }
    {   // fp16 activations (g_act_f16) against bf16 ones: the same random floats stored in either format, both against double precision
        using namespace strata::nano;
        auto gen = [&](size_t n, float s0) { std::normal_distribution<float> nd(0.0f, s0); std::vector<float> v(n); for (auto& x : v) x = nd(rng); return v; };
        auto B2F = [](uint16_t x) { uint32_t b = (uint32_t) x << 16; float f; std::memcpy(&f, &b, 4); return f; };
        auto cv = [](const std::vector<float>& a, int f) { std::vector<uint16_t> r(a.size()); for (size_t i = 0; i < a.size(); ++i) { if (f) r[i] = float_to_half(a[i]); else { uint32_t b; std::memcpy(&b, &a[i], 4); r[i] = (uint16_t) ((b + ((b >> 16) & 1u) + 0x7FFFu) >> 16); } } return r; };
        auto ld = [&](uint16_t x, int f) { return f ? half_to_float(x) : B2F(x); };
        auto upv = [&](const auto& v) { return up(v.data(), v.size() * sizeof(v[0])); };
        auto alloc = [](size_t n) { void* d; CK(cudaMalloc(&d, n)); return d; };
        auto fl = [&](const void* d, size_t n) { const auto b = down(d, n * 4); std::vector<float> f(n); std::memcpy(f.data(), b.data(), n * 4); return f; };
        nano_linear_set_mode(1);
        {   // host and card round alike; widening is exact; the Q8_0 row's fast path is the plain one's
            size_t n1 = 0, n2 = 0, n3 = 0; std::vector<float> x((size_t) 1 << 20); for (size_t i = 0; i < x.size(); ++i) { uint32_t b = i < 200000 ? (uint32_t) rng() : (uint32_t) (((90u + rng() % 56u) << 23) | (rng() & 0x807FFFFFu)); if (i % 5 == 0) b &= ~0xFFFu; if ((b & 0x7F800000u) == 0x7F800000u) b &= 0xFF800000u; std::memcpy(&x[i], &b, 4); }
            uint16_t* o = (uint16_t*) alloc(x.size() * 2); g_act_f16 = true; act16_rows((float*) upv(x), o, (int64_t) x.size(), st); g_act_f16 = false; const auto g = down(o, x.size() * 2);
            for (size_t i = 0; i < x.size(); ++i) { uint16_t v; std::memcpy(&v, &g[i * 2], 2); n1 += v != float_to_half(x[i]); }
            std::vector<uint16_t> all; for (int i = 0; i < 65536; ++i) if ((i & 0x7C00) != 0x7C00) all.push_back((uint16_t) i); std::vector<float> w(all.size()); act16_widen(all.data(), all.size(), w.data()); for (size_t i = 0; i < all.size(); ++i) { _Float16 h; std::memcpy(&h, &all[i], 2); n2 += (float) h != w[i] || float_to_half(w[i]) != all[i]; }
            std::vector<uint8_t> row(96 * 34); std::vector<uint16_t> a(3072); for (int r = 0; r < 200; ++r) { for (auto& y : row) y = (uint8_t) rng(); for (int b = 0; b < 96; ++b) if ((row[(size_t) b * 34 + 1] & 0x7C) == 0x7C) row[(size_t) b * 34 + 1] &= 0x83; act16_q8_0_row(row.data(), 3072, a.data()); for (int i = 0; i < 3072; ++i) { uint16_t d; std::memcpy(&d, &row[(size_t) (i / 32) * 34], 2); n3 += a[i] != float_to_half(half_to_float(d) * (float) (int8_t) row[(size_t) (i / 32) * 34 + 2 + i % 32]); } }
            bad += (n1 + n2 + n3) != 0; std::printf("act  conversions: %zu card / host, %zu widening, %zu Q8_0 row differences\n", n1, n2, n3);
        }
        for (int T : {3, 8, 64, 1000}) {   // a Q8_0 product: a window's kernel and a prompt's
            const int N = 1536, K = 3072; std::vector<uint8_t> w((size_t) N * (K / 32) * 34); for (size_t b = 0; b < w.size() / 34; ++b) { _Float16 d = (_Float16) (0.00013f * (1 + rng() % 8)); std::memcpy(&w[b * 34], &d, 2); for (int i = 0; i < 32; ++i) w[b * 34 + 2 + i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127); }
            const auto x = gen((size_t) T * K, 1.0f); void* dw = upv(w); NanoLinBufs lb; lb.deq = (bf*) alloc((size_t) N * K * 2); lb.deq_elems = (size_t) N * K; lb.f32 = (float*) alloc((size_t) T * N * 4); lb.f32_elems = (size_t) T * N; float* c = (float*) alloc((size_t) T * N * 4); bf* c16 = (bf*) alloc((size_t) T * N * 2);
            NcLinearWeight W; W.qtype = NcQuantType::Q8_0; W.raw = (uint8_t*) dw; W.N = N; W.K = K; double e[2] = {}, ea[2] = {}, r = 0, ra = 0, tm[2]; bool ok = true;
            for (int f = 0; f < 2; ++f) {
                g_act_f16 = f != 0; bf* a = (bf*) upv(cv(x, f)); auto go = [&] { ok &= nano_q8_linear(a, W, nullptr, c, T, lb, st); }; go(); const auto y = fl(c, (size_t) T * N); tm[f] = us(go);
                ok &= nano_q8_linear(a, W, c16, nullptr, T, lb, st, false, nullptr, 16.0f); const auto z = down(c16, (size_t) T * N * 2);
                for (int t = 0; t < T; t += 1 + T / 16) for (int n = 0; n < N; n += 11) { double q = 0; for (int b = 0; b < K / 32; ++b) { const uint8_t* p = &w[((size_t) n * (K / 32) + b) * 34]; _Float16 d; std::memcpy(&d, p, 2); double s = 0; for (int i = 0; i < 32; ++i) s += (double) (int8_t) p[2 + i] * x[(size_t) t * K + b * 32 + i]; q += s * (double) (float) d; }
                    const double g = y[(size_t) t * N + n]; e[f] += (g - q) * (g - q); double u = q > 0 ? 16 * std::tanh(q / 16) : 0; u *= u; uint16_t v; std::memcpy(&v, &z[((size_t) t * N + n) * 2], 2); const double gu = ld(v, f); ea[f] += (gu - u) * (gu - u); if (!f) { r += q * q; ra += u * u; } }
            }
            g_act_f16 = false; bad += !ok || !(e[1] < e[0] * 0.25) || !(ea[1] < ea[0] * 0.25);
            std::printf("act  Q8_0 product T %4d: %serror %.2e -> %.2e, with the activation %.2e -> %.2e, %.1f -> %.1f us\n", T, ok ? "" : "REFUSED ", std::sqrt(e[0] / r), std::sqrt(e[1] / r), std::sqrt(ea[0] / ra), std::sqrt(ea[1] / ra), tm[0], tm[1]);
        }
        for (int T : {3, 7, 64, 1000}) {   // the router: an exact bf16 matrix, and the same as F32 on the general kernel
            const int N = 512, K = 3072; const auto hw = rnd((size_t) N * K, 0.02f); const auto x = gen((size_t) T * K, 1.0f); NcLinearWeight W; W.qtype = NcQuantType::F32_IN_BF16; W.raw = (uint8_t*) upv(hw); W.N = N; W.K = K; float* c = (float*) alloc((size_t) T * N * 4); const size_t de = (size_t) 2 * T * K; bf* deq = (bf*) alloc(de * 2);
            double e[2] = {}, g3 = 0, r = 0, tm[2];
            for (int f = 0; f < 2; ++f) { g_act_f16 = f != 0; const auto xs = cv(x, f); bf* a = (bf*) upv(xs); auto go = [&] { nc_linear_f32(nullptr, a, W, c, T, deq, st, nullptr, nullptr, de); }; go(); const auto y = fl(c, (size_t) T * N); tm[f] = us(go); std::vector<float> y2; if (f) { nano_linear_h16(a, W, nullptr, c, T, st); y2 = fl(c, (size_t) T * N); }
                for (int t = 0; t < T; t += 1 + T / 16) for (int n = 0; n < N; n += 5) { double q = 0, qs = 0; for (int k = 0; k < K; ++k) { const double wv = B2F(hw[(size_t) n * K + k]); q += wv * x[(size_t) t * K + k]; qs += wv * ld(xs[(size_t) t * K + k], f); } const double g = y[(size_t) t * N + n]; e[f] += (g - q) * (g - q); if (!f) r += q * q; if (f) { g3 = std::max(g3, std::fabs(g - qs)); g3 = std::max(g3, std::fabs(y2[(size_t) t * N + n] - qs)); } } }
            g_act_f16 = false; bad += !(e[1] < e[0] * 0.25) || !(g3 < 2e-5); std::printf("act  router T %4d: error %.2e -> %.2e, largest arithmetic error on the stored rows %.1e, %.1f -> %.1f us\n", T, std::sqrt(e[0] / r), std::sqrt(e[1] / r), g3, tm[0], tm[1]);
        }
        {   // a prompt's SSM: convolution, blocks of 32 rows with the gates and the output as F32, the gated norm
            const int T = 96, HD = 24, DK = 128, DV = 64, HH = 3, dq = HD * DK, dk = HH * dq, dv = HH * HD * DV, dn[3] = {dq, dk, dv}; std::vector<float> in[3], cw[3], cs[3]; std::vector<uint16_t> cwb[3];
            for (int i = 0; i < 3; ++i) { in[i] = gen((size_t) T * dn[i], 1.0f); cwb[i] = rnd((size_t) dn[i] * 4, 0.5f); cs[i] = gen((size_t) dn[i] * 3, 1.0f); }
            const auto dc = gen((size_t) T * HD, 1.0f), be = gen((size_t) T * HH * HD, 1.0f), al = gen(HD, 0.3f), dt = gen(HD, 0.5f), s0 = gen((size_t) HD * DV * DK, 1.0f), zg = gen((size_t) T * HD * DV, 1.0f); const auto nw = rnd((size_t) HD * DV, 1.0f); std::vector<float> na(HD); for (int i = 0; i < HD; ++i) na[i] = -std::exp(al[i] - 3.0f);
            std::vector<double> C[3]; for (int i = 0; i < 3; ++i) { C[i].resize((size_t) T * dn[i]); for (int c = 0; c < dn[i]; ++c) for (int t = 0; t < T; ++t) { double y = 0; for (int j = 0; j < 4; ++j) { const int u = t - 3 + j; y += (double) B2F(cwb[i][(size_t) c * 4 + j]) * (u < 0 ? cs[i][(size_t) c * 3 + 3 + u] : in[i][(size_t) u * dn[i] + c]); } C[i][(size_t) t * dn[i] + c] = y / (1 + std::exp(-y)); } }
            std::vector<double> S(s0.begin(), s0.end()), O((size_t) T * HD * DV), G(O.size()); auto sp = [](double x) { return x > 0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); };
            for (int h = 0; h < HD; ++h) for (int t = 0; t < T; ++t) { double* Z = &S[(size_t) h * DV * DK]; const double g = std::exp((double) na[h] * sp((double) dc[(size_t) t * HD + h] + dt[h])); for (int i = 0; i < DV * DK; ++i) Z[i] *= g;
                for (int u = 0; u < HH; ++u) { const size_t ki = ((size_t) t * HH + u) * HD + h; const double* kp = &C[1][ki * DK]; double n2 = 1e-6; for (int i = 0; i < DK; ++i) n2 += kp[i] * kp[i]; const double kin = 1 / std::sqrt(n2), bt = 1 / (1 + std::exp(-(double) be[ki])); for (int r = 0; r < DV; ++r) { double d = 0; for (int i = 0; i < DK; ++i) d += Z[r * DK + i] * kp[i] * kin; d = (C[2][ki * DV + r] - d) * bt; for (int i = 0; i < DK; ++i) Z[r * DK + i] += d * kp[i] * kin; } }
                const double* qp = &C[0][((size_t) t * HD + h) * DK]; double n2 = 1e-6; for (int i = 0; i < DK; ++i) n2 += qp[i] * qp[i]; const double qi = 1 / std::sqrt(n2) / std::sqrt(128.0); double* op = &O[((size_t) t * HD + h) * DV]; double sq = 0; double* gp = &G[((size_t) t * HD + h) * DV];
                for (int r = 0; r < DV; ++r) { double d = 0; for (int i = 0; i < DK; ++i) d += Z[r * DK + i] * qp[i] * qi; op[r] = d; const double zz = zg[((size_t) t * HD + h) * DV + r]; gp[r] = d * zz / (1 + std::exp(-zz)); sq += gp[r] * gp[r]; } const double iv = 1 / std::sqrt(sq / DV + 1e-5); for (int r = 0; r < DV; ++r) gp[r] *= iv * B2F(nw[(size_t) h * DV + r]); }
            float *A = (float*) upv(na), *bias = (float*) upv(dt), *ss = (float*) alloc(s0.size() * 4); void *out = alloc(O.size() * 4), *ws = alloc(nc_gdp_wy_workspace_bytes(T, HD)); bf* on = (bf*) alloc(O.size() * 2); double es[3] = {}, eg[3] = {}, ec[3] = {}, rs = 0, rg = 0, tm[3]; bool ok = true; cublasHandle_t blas; ok &= cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS;
            for (int m = 0; m < 3; ++m) {   // 0 bf16 on the blocks, 1 fp16 / F32 on them, 2 the same row after row
                const int f = m > 0; g_act_f16 = f != 0; bf *di[3], *dw[3], *ds[3], *dox[3]; for (int i = 0; i < 3; ++i) { di[i] = (bf*) upv(cv(in[i], f)); dw[i] = (bf*) upv(cwb[i]); ds[i] = (bf*) upv(cv(cs[i], f)); dox[i] = (bf*) alloc((size_t) T * dn[i] * 2); }
                bf *gd = (bf*) (f ? upv(dc) : upv(cv(dc, 0))), *gb = (bf*) (f ? upv(be) : upv(cv(be, 0))), *gz = (bf*) upv(cv(zg, f)), *dnw = (bf*) upv(nw); nano_conv_rows_set(m != 2);
                auto go = [&] { CK(cudaMemcpyAsync(ss, s0.data(), s0.size() * 4, cudaMemcpyHostToDevice, st)); nc_gdp_conv1d_silu_qkv(di[0], dox[0], ds[0], dw[0], dq, di[1], dox[1], ds[1], dw[1], dk, di[2], dox[2], ds[2], dw[2], dv, T, st, nullptr, nullptr, nullptr, true);
                    if (m < 2) ok &= nc_gdp_wy_prefill(blas, ws, nc_gdp_wy_workspace_bytes(T, HD), dox[0], dox[1], dox[2], gd, gb, A, bias, ss, (bf*) out, T, HD, -1e30f, st, true, true, f ? 3u : 0u); else nc_gdp_recurrence(dox[0], dox[1], dox[2], gd, gb, A, bias, ss, (bf*) out, T, HD, DK, DV, HH, -1e30f, st, nullptr, true, true, false, 3u);
                    nc_gdp_o_norm_gated((bf*) out, gz, dnw, on, T, HD, DV, 1e-5f, st, nullptr, f != 0); };
                go(); const auto a = fl(ss, S.size()); const auto b = down(on, O.size() * 2), q = down(dox[0], (size_t) T * dq * 2); tm[m] = us(go);
                double rc = 0; for (size_t i = 0; i < C[0].size(); ++i) { uint16_t v; std::memcpy(&v, &q[i * 2], 2); ec[m] += (ld(v, f) - C[0][i]) * (ld(v, f) - C[0][i]); rc += C[0][i] * C[0][i]; } ec[m] = std::sqrt(ec[m] / rc);
                for (size_t i = 0; i < S.size(); ++i) { es[m] += (a[i] - S[i]) * (a[i] - S[i]); if (!m) rs += S[i] * S[i]; } for (size_t i = 0; i < G.size(); ++i) { uint16_t v; std::memcpy(&v, &b[i * 2], 2); eg[m] += (ld(v, f) - G[i]) * (ld(v, f) - G[i]); if (!m) rg += G[i] * G[i]; }
                if (f) { nc_gdp_conv1d_silu_qkv(di[0], dox[0], ds[0], dw[0], dq, di[1], dox[1], ds[1], dw[1], dk, di[2], dox[2], ds[2], dw[2], dv, T, st, nullptr, nullptr, nullptr, false); const auto z = down(ds[1], (size_t) dk * 6); const auto w = cv(in[1], 1); size_t n = 0; for (int c = 0; c < dk; ++c) for (int j = 0; j < 3; ++j) { uint16_t v; std::memcpy(&v, &z[((size_t) c * 3 + j) * 2], 2); n += v != w[(size_t) (T - 3 + j) * dk + c]; } bad += n != 0; if (n) std::printf("act  SSM: %zu wrong values in the convolution's state\n", n); }
            }
            CK(cudaStreamSynchronize(st)); cublasDestroy(blas); nano_conv_rows_set(1); g_act_f16 = false; bad += !ok; for (int m = 1; m < 3; ++m) bad += !(es[m] < es[0] * 0.25) || !(eg[m] < eg[0] * 0.25);
            std::printf("act  SSM prompt T 96: %serror of the convolution %.2e -> %.2e, of the state %.2e -> %.2e (row after row %.2e), after the gated norm %.2e -> %.2e (%.2e), %.1f -> %.1f us\n", ok ? "" : "REFUSED ", ec[0], ec[1], std::sqrt(es[0] / rs), std::sqrt(es[1] / rs), std::sqrt(es[2] / rs), std::sqrt(eg[0] / rg), std::sqrt(eg[1] / rg), std::sqrt(eg[2] / rg), tm[0], tm[1]);
        }
        for (int T : {512, 4096}) for (float common : {0.0f, 0.99f}) {   // a long prompt's recurrence: blocks of 32 rows against row after row, F64 on three heads; keys and queries with a common part
            const int HD = 24, DK = 128, DV = 64, HH = 3, heads[3] = {0, 11, 23}; const float ca = std::sqrt(common), cb = std::sqrt(1 - common);
            auto rows = [&](size_t n, int D) { const auto c = gen((size_t) D, 1.0f); auto v = gen(n, 1.0f); for (size_t i = 0; i < n; ++i) v[i] = half_to_float(float_to_half(ca * c[i % (size_t) D] + cb * v[i])); return v; };
            const auto q = rows((size_t) T * HD * DK, DK), k = rows((size_t) T * HH * HD * DK, DK), v = rows((size_t) T * HH * HD * DV, DV), dc = gen((size_t) T * HD, 1.0f), be = gen((size_t) T * HH * HD, 1.5f), al = gen(HD, 0.3f), dt = gen(HD, 0.5f), s0 = gen((size_t) HD * DV * DK, 0.3f);
            std::vector<float> na(HD); for (int i = 0; i < HD; ++i) na[i] = -std::exp(al[i] - 3.0f);
            bf *dq = (bf*) upv(cv(q, 1)), *dk = (bf*) upv(cv(k, 1)), *dv = (bf*) upv(cv(v, 1)), *gd = (bf*) upv(dc), *gb = (bf*) upv(be); float *A = (float*) upv(na), *bias = (float*) upv(dt), *ss = (float*) alloc(s0.size() * 4), *out = (float*) alloc((size_t) T * HD * DV * 4);
            const bool was_f16 = g_act_f16; g_act_f16 = true;   // q, k, v are fp16
            const size_t wb = nc_gdp_wy_workspace_bytes(1024, HD); void* ws = alloc(wb); cublasHandle_t blas; bool ok = cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS; double es[2] = {}, eo[2] = {}, rs = 0, ro = 0, tm[2]; std::vector<float> a[2], b[2];
            for (int m = 0; m < 2; ++m) {
                auto go = [&] { CK(cudaMemcpyAsync(ss, s0.data(), s0.size() * 4, cudaMemcpyHostToDevice, st)); if (m == 0) ok &= nc_gdp_wy_prefill(blas, ws, wb, dq, dk, dv, gd, gb, A, bias, ss, (bf*) out, T, HD, -1e30f, st, true, true, 3u); else nc_gdp_recurrence(dq, dk, dv, gd, gb, A, bias, ss, (bf*) out, T, HD, DK, DV, HH, -1e30f, st, nullptr, true, true, false, 3u); };
                go(); a[m] = fl(ss, s0.size()); b[m] = fl(out, (size_t) T * HD * DV); tm[m] = us(go);
            }
            CK(cudaStreamSynchronize(st)); cublasDestroy(blas); g_act_f16 = was_f16; auto sp = [](double x) { return x > 0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); };
            for (int h : heads) {
                std::vector<double> S(s0.begin() + (long long) h * DV * DK, s0.begin() + (long long) (h + 1) * DV * DK), n(DK);
                auto unit = [&](const float* x, double by) { double n2 = 1e-6; for (int i = 0; i < DK; ++i) n2 += (double) x[i] * x[i]; for (int i = 0; i < DK; ++i) n[(size_t) i] = x[i] / std::sqrt(n2) * by; };
                for (int t = 0; t < T; ++t) {
                    const double g = std::exp((double) na[h] * sp((double) dc[(size_t) t * HD + h] + dt[h])); for (double& x : S) x *= g;
                    for (int u = 0; u < HH; ++u) { const size_t ki = ((size_t) t * HH + u) * HD + h; unit(&k[ki * DK], 1); const double bt = 1 / (1 + std::exp(-(double) be[ki])); for (int r = 0; r < DV; ++r) { double* Z = &S[(size_t) r * DK]; double d = 0; for (int i = 0; i < DK; ++i) d += Z[i] * n[i]; d = (v[ki * DV + r] - d) * bt; for (int i = 0; i < DK; ++i) Z[i] += d * n[i]; } }
                    unit(&q[((size_t) t * HD + h) * DK], 1 / std::sqrt(128.0)); for (int r = 0; r < DV; ++r) { double d = 0; for (int i = 0; i < DK; ++i) d += S[(size_t) r * DK + i] * n[i]; ro += d * d; for (int m = 0; m < 2; ++m) { const double e = b[m][((size_t) t * HD + h) * DV + r] - d; eo[m] += e * e; } }
                }
                for (size_t i = 0; i < S.size(); ++i) { rs += S[i] * S[i]; for (int m = 0; m < 2; ++m) { const double e = a[m][(size_t) h * DV * DK + i] - S[i]; es[m] += e * e; } }
            }
            // both are at rounding level (else the inputs are read wrongly); which one is nearer depends on the keys
            for (int m = 0; m < 2; ++m) ok &= std::sqrt(es[m] / rs) < 5e-6 && std::sqrt(eo[m] / ro) < 5e-6;
            bad += !ok;
            std::printf("act  SSM recurrence T %4d, common part %.2f: %serror of the state %.2e in blocks, %.2e row after row; of the output %.2e, %.2e; %.1f -> %.1f us\n", T, common, ok ? "" : "FAILED ", std::sqrt(es[0] / rs), std::sqrt(es[1] / rs), std::sqrt(eo[0] / ro), std::sqrt(eo[1] / ro), tm[0], tm[1]);
            for (void* p : {(void*) dq, (void*) dk, (void*) dv, (void*) gd, (void*) gb, (void*) A, (void*) bias, (void*) ss, (void*) out, ws}) CK(cudaFree(p));
        }
        {   // a layer's two updates written one after the other (the second without the mix) against both at once
            const int H = 3072, T = 5; const auto s0 = gen((size_t) T * 3 * H, 3.0f), u = gen((size_t) T * H, 1.0f), x = gen((size_t) T * H, 0.7f); const std::vector<float> wr = {0.9f, 1.1f, 0.4f}, ret = {0.97f, 0.99f, 0.95f}; bf *du = (bf*) upv(u), *dx = (bf*) upv(x); float *dw = (float*) upv(wr), *dr = (float*) upv(ret), *a = (float*) upv(s0), *b = (float*) upv(s0);
            nc_wide_write(a, du, dx, dw, dr, 1.0f, T, H, 3, st, true, true); nc_wide_write(b, dx, nullptr, dw, dr, 1.0f, T, H, 3, st, true, true); nc_wide_write(b, du, nullptr, dw, nullptr, 1.0f, T, H, 3, st, true, true); const auto p = fl(a, s0.size()), q = fl(b, s0.size()); double e = 0, r = 0; for (size_t i = 0; i < p.size(); ++i) { e += (double) (p[i] - q[i]) * (p[i] - q[i]); r += (double) p[i] * p[i]; }
            e = std::sqrt(e / r); bad += !(e < 1e-7); std::printf("act  the layer's update in two writes: relative difference %.1e\n", e);
        }
        {   // the experts, every kernel path
            namespace sk = strata::kernels; const int IO = 768, FF = 1536, T = 40; const size_t ub = (size_t) FF * sk::mxfp4_row_bytes(IO), db = (size_t) IO * sk::mxfp4_row_bytes(FF); std::vector<uint8_t> w(ub + db); for (size_t i = 0; i < w.size(); ++i) w[i] = i % 17 == 0 ? (uint8_t) ((i < ub ? 120 : 117) + rng() % 3) : (uint8_t) rng();
            void* dw = upv(w); std::vector<unsigned long long> gp; std::vector<int32_t> gs, tok; for (int g = 0; g < T / 8; ++g) { gp.push_back((unsigned long long) (uintptr_t) dw); gs.push_back(g * 8); } gs.push_back(T); for (int i = 0; i < T; ++i) tok.push_back(i); const std::vector<int32_t> ng = {T / 8};
            const auto x = gen((size_t) T * IO, 1.0f); auto *dg = (unsigned long long*) upv(gp); auto *dgs = (int32_t*) upv(gs), *dng = (int32_t*) upv(ng), *dt = (int32_t*) upv(tok); uint16_t* inter = (uint16_t*) alloc((size_t) T * FF * 2); float* out = (float*) alloc((size_t) T * IO * 4);
            auto wv = [&](size_t base, int K, int r, int k) { const uint8_t* b = &w[base + ((size_t) r * (K / 32) + k / 32) * 17]; const int j = k % 32; const uint32_t n = j < 16 ? b[1 + j] & 15u : b[1 + j - 16] >> 4; static const double m[8] = {0, .5, 1, 1.5, 2, 3, 4, 6}; const double v = m[n & 7] * std::ldexp(1.0, (int) b[0] - 127); return n & 8 ? -v : v; };
            std::vector<double> UW((size_t) FF * IO), DW((size_t) IO * FF), Y((size_t) T * IO); for (int r = 0; r < FF; ++r) for (int k = 0; k < IO; ++k) UW[(size_t) r * IO + k] = wv(0, IO, r, k); for (int r = 0; r < IO; ++r) for (int k = 0; k < FF; ++k) DW[(size_t) r * FF + k] = wv(ub, FF, r, k);
            for (int t = 0; t < T; ++t) { std::vector<double> h((size_t) FF); for (int r = 0; r < FF; ++r) { double s = 0; for (int k = 0; k < IO; ++k) s += UW[(size_t) r * IO + k] * x[(size_t) t * IO + k]; s = s > 0 ? 16 * std::tanh(s / 16) : 0; h[r] = s * s; } for (int r = 0; r < IO; ++r) { double s = 0; for (int k = 0; k < FF; ++k) s += DW[(size_t) r * FF + k] * h[k]; Y[(size_t) t * IO + r] = s; } }
            g_f32_mid = 1; for (int path : {(int) sk::kNanoPathScalar, (int) sk::kNanoPathWmmaSmall, (int) sk::kNanoPathWmma, (int) sk::kNanoPathDp4a}) { double e[2] = {}, r = 0, tm[2]; sk::nano_experts_force_path(path);
                for (int f = 0; f < 2; ++f) { g_act_f16 = f != 0; uint16_t* dx = (uint16_t*) upv(cv(x, f)); auto go = [&] { sk::nano_mxfp4_grouped(dg, nullptr, ub, dgs, dng, dt, dt, T / 8, dx, inter, out, IO, FF, IO, 16.0f, st, sk::NanoDown::Rows); }; CK(cudaMemsetAsync(out, 0x7F, (size_t) T * IO * 4, st)); go(); const auto y = fl(out, Y.size()); tm[f] = us(go); for (size_t i = 0; i < Y.size(); ++i) { e[f] += (y[i] - Y[i]) * (y[i] - Y[i]); if (!f) r += Y[i] * Y[i]; } }
                bad += !(e[1] < e[0] * 0.25); std::printf("act  experts, path %d: error %.2e -> %.2e, %.1f -> %.1f us\n", path, std::sqrt(e[0] / r), std::sqrt(e[1] / r), tm[0], tm[1]); }
            sk::nano_experts_force_path(sk::kNanoPathAuto); g_f32_mid = -1; g_act_f16 = false;
        }
        nano_linear_set_mode(-1);
    }
    std::printf(bad ? "FAIL (%d)\n" : "ALL SAME BITS\n", bad);
    return bad ? 1 : 0;
}
