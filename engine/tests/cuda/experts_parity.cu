// tests/cuda/experts_parity.cu - the grouped experts of a verify window on real weights: experts of one layer of a model file, plans as a
// window has them (T tokens x K experts, part of them shared between the tokens), activations with a few very large dimensions.
//
//   experts_parity combine
//   experts_parity <model.gguf> <layer> [layer ..]
//   experts_parity cpu <model.gguf> <layer>      (no card; while nothing else runs)
//
// combine: the end of the experts (the wait for the CPU's rows, the card's rows, the weighted sum) in one launch against the launches it
// stands for, bit for bit.  Per layer and token count: the decode-once kernels against the per-column ones (bit for bit), a hash of the output
// (to compare two builds) and microseconds a call.  Q8_0 experts also from F32 activations, on the card and on this CPU: the error of every way
// against double precision, the same bits for any grouping.  The plans follow each other so that a call finds none of its weights in the card's
// cache, as in a window.  cpu: the time of the CPU's rows, int8 and F32 activations in turn.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/q8_experts.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

namespace k = strata::kernels;
namespace cpu = strata::kernels::cpu;

namespace {
constexpr int KE = (int) strata::core::kCompiledGeometry.n_embd, KF = (int) strata::core::kCompiledGeometry.n_ff,
              K = (int) strata::core::kCompiledGeometry.n_expert_used;
constexpr int TM = 6, CAP = TM * K, NEXP = 200, NPLAN = 12, STRIDE = 128;   // plan q's records at q * STRIDE
static_assert(CAP + 1 <= STRIDE);
int g_fail = 0;

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("HIP error line %d: %s: %s\n", __LINE__, #x, cudaGetErrorString(e_)); std::exit(2); } } while (0)

struct Plan { int ng = 0, ne = 0; std::vector<int> gid, start, tok, dst; };
Plan route(std::mt19937& rng, int T, int share) {   // share % of a token's experts are the token's before
    std::vector<int> ids, prev;
    for (int t = 0; t < T; ++t) {
        std::vector<int> cur;
        if (t) { auto p = prev; std::shuffle(p.begin(), p.end(), rng); cur.assign(p.begin(), p.begin() + K * share / 100); }
        while ((int) cur.size() < K) { const int e = (int) (rng() % NEXP); if (std::find(cur.begin(), cur.end(), e) == cur.end()) cur.push_back(e); }
        std::shuffle(cur.begin(), cur.end(), rng);
        ids.insert(ids.end(), cur.begin(), cur.end());
        prev = cur;
    }
    Plan p;
    std::vector<int> seen;
    for (int e : ids) if (std::find(seen.begin(), seen.end(), e) == seen.end()) seen.push_back(e);
    for (int e : seen) {
        p.gid.push_back(e); p.start.push_back(p.ne);
        for (int j = 0; j < (int) ids.size(); ++j) if (ids[j] == e) { p.tok.push_back(j / K); p.dst.push_back(j); ++p.ne; }
    }
    p.start.push_back(p.ne);
    p.ng = (int) p.gid.size();
    return p;
}

template <typename T> T* dalloc(size_t n) { T* p = nullptr; CK(cudaMalloc((void**) &p, n * sizeof(T))); return p; }
template <typename T> void up(T* d, const T* h, size_t n) { CK(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice)); }
double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
unsigned long long fnv(const std::vector<float>& v) {
    unsigned long long h = 1469598103934665603ull;
    for (float f : v) { uint32_t u; std::memcpy(&u, &f, 4); h = (h ^ u) * 1099511628211ull; }
    return h;
}

struct Bench {
    cudaStream_t s;
    uint8_t* blobs = nullptr; float* x = nullptr; void* xq = nullptr; void* scr = nullptr; float* out = nullptr;
    unsigned long long* ptr; int32_t *start, *n, *dst, *tok;
    std::vector<uint8_t> hb; std::vector<float> hx;
    std::vector<Plan> plans;
    int at = 0;
    double mb = 0;
    template <typename T> T* rec(T* p) const { return p + (at % NPLAN) * STRIDE; }
    template <typename F> double time(const F& f) {   // microseconds a call, the best of three rounds
        double best = 1e30;
        const int iters = 20 * NPLAN;
        for (int r = 0; r < 3; ++r) {
            for (int i = 0; i < NPLAN; ++i, ++at) f();
            CK(cudaStreamSynchronize(s));
            const double t0 = now_us();
            for (int i = 0; i < iters; ++i, ++at) f();
            CK(cudaStreamSynchronize(s));
            best = std::min(best, (now_us() - t0) / iters);
        }
        return best;
    }
    std::vector<float> result() const {
        CK(cudaStreamSynchronize(s));
        std::vector<float> o((size_t) CAP * KE);
        CK(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost));
        return o;
    }
    void clear() { at = 0; CK(cudaMemsetAsync(out, 0xff, (size_t) CAP * KE * 4, s)); }
};

// ---- Q8_0 experts from F32 activations
double half_d(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    return (h & 0x8000 ? -1.0 : 1.0) * (e ? std::ldexp(1024.0 + m, e - 25) : std::ldexp((double) m, -24));
}
double dot_d(const uint8_t* w, const double* x, int n) {
    double a = 0;
    for (int q = 0; q < n / 32; ++q, w += 34, x += 32) {
        uint16_t h;
        std::memcpy(&h, w, 2);
        double t = 0;
        for (int i = 0; i < 32; ++i) t += (double) (int8_t) w[2 + i] * x[i];
        a += half_d(h) * t;
    }
    return a;
}
// the plan's rows in double precision, [cap][KE]
std::vector<double> reference(const Bench& b, const k::NativeExpertLayout& L, const Plan& p, int cap) {
    std::vector<double> ref((size_t) cap * KE), x(KE), h(KF);
    for (int g = 0; g < p.ng; ++g)
        for (int e = p.start[g]; e < p.start[g + 1]; ++e) {
            const uint8_t* w = &b.hb[(size_t) p.gid[g] * L.bytes];
            for (int i = 0; i < KE; ++i) x[i] = b.hx[(size_t) p.tok[e] * KE + i];
            for (int r = 0; r < KF; ++r) {
                const double gt = dot_d(w + r * L.gu_row, x.data(), KE), u = dot_d(w + L.up_off + r * L.gu_row, x.data(), KE);
                h[r] = gt / (1 + std::exp(-gt)) * u;
            }
            for (int r = 0; r < KE; ++r) ref[(size_t) p.dst[e] * KE + r] = dot_d(w + L.down_off + r * L.d_row, h.data(), KF);
        }
    return ref;
}
struct Err { double mean = 0, worst = 0; };
Err error(const std::vector<float>& o, const std::vector<double>& ref, int cap) {
    Err r;
    for (int e = 0; e < cap; ++e) {
        double a = 0, s = 0;
        for (int i = 0; i < KE; ++i) { const double v = ref[(size_t) e * KE + i], d = o[(size_t) e * KE + i] - v; a += d * d; s += v * v; }
        const double q = std::sqrt(a / s);
        r.mean += q / cap;
        if (!(q <= r.worst)) r.worst = q;
    }
    return r;
}
// one expert for nt tokens on this CPU, as the pool computes it
void cpu_expert(const cpu::NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, uint8_t* hq, float* const* out) {
    const void* h[8];
    cpu::native_gu_rows(f, blob, act, nt, ff, 0, KF);
    for (int t = 0; t < nt; ++t) {
        if (f.h_f32) h[t] = ff[t];
        else { cpu::native_quant_h(f, ff[t], hq + t * f.h_bytes); h[t] = hq + t * f.h_bytes; }
    }
    cpu::native_down_rows(f, blob, h, nt, out, 0, KE);
}
std::vector<float> cpu_rows(const Bench& b, const cpu::NativeFmt& f, const Plan& p, int cap, int most) {
    std::vector<uint8_t> act((size_t) TM * f.act_bytes), hq(8 * f.h_bytes);
    std::vector<float> ff((size_t) 8 * KF), o((size_t) cap * KE);
    for (int t = 0; t < TM; ++t) cpu::native_quant_act(f, &b.hx[(size_t) t * KE], &act[(size_t) t * f.act_bytes]);
    for (int g = 0; g < p.ng; ++g)
        for (int e = p.start[g]; e < p.start[g + 1]; e += most) {
            const int nt = std::min(most, p.start[g + 1] - e);
            const void* a[8]; float *fp[8], *op[8];
            for (int t = 0; t < nt; ++t) { a[t] = &act[(size_t) p.tok[e + t] * f.act_bytes]; fp[t] = &ff[(size_t) t * KF]; op[t] = &o[(size_t) p.dst[e + t] * KE]; }
            cpu_expert(f, &b.hb[(size_t) p.gid[g] * f.bytes], a, nt, fp, hq.data(), op);
        }
    return o;
}
// 8 threads, one a P-core, the experts `hb` from RAM: microseconds an expert (all threads together) of one pass over them
double cpu_pass(const std::vector<uint8_t>& hb, const std::vector<float>& hx, const cpu::NativeFmt& f, int nt) {
    std::atomic<int> next{0}, ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> th;
    for (int w = 0; w < 8; ++w)
        th.emplace_back([&, w] {
#ifdef _WIN32
            SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << (2 * w));
#endif
            std::vector<uint8_t> act((size_t) nt * f.act_bytes), hq((size_t) nt * f.h_bytes);
            std::vector<float> ff((size_t) nt * KF), o((size_t) nt * KE);
            const void* a[8]; float *fp[8], *op[8];
            for (int t = 0; t < nt; ++t) {
                cpu::native_quant_act(f, &hx[(size_t) t * KE], &act[(size_t) t * f.act_bytes]);
                a[t] = &act[(size_t) t * f.act_bytes]; fp[t] = &ff[(size_t) t * KF]; op[t] = &o[(size_t) t * KE];
            }
            ready.fetch_add(1);
            while (!go.load()) std::this_thread::yield();
            for (int e; (e = next.fetch_add(1)) < NEXP;) cpu_expert(f, &hb[(size_t) e * f.bytes], a, nt, fp, hq.data(), op);
        });
    while (ready.load() < 8) std::this_thread::yield();
    const double t0 = now_us();
    go = true;
    for (auto& t : th) t.join();
    return (now_us() - t0) / NEXP;
}
// int8 and F32 activations in turn, 40 passes each: median, and the tenth and ninetieth of a hundred
void cpu_times(const strata::GgufFile& f, int l, const std::vector<float>& hx) {
    const strata::TensorInfo* ti[3];
    const char* role[3] = {"gate", "up", "down"};
    for (int r = 0; r < 3; ++r) {
        ti[r] = f.find("blk." + std::to_string(l) + ".ffn_" + role[r] + "_exps.weight");
        if (!ti[r]) { std::printf("no %s experts in layer %d\n", role[r], l); ++g_fail; return; }
    }
    cpu::NativeFmt fc, fi;
    std::string err;
    if (!cpu::native_fmt((int) ti[0]->type, (int) ti[2]->type, KE, KF, fc, err) || !fc.h_f32) { std::printf("layer %d has no Q8_0 experts\n", l); ++g_fail; return; }
    fi = fc;
    cpu::q8_expert_acts_int8(fi);
    std::vector<uint8_t> hb((size_t) NEXP * fc.bytes);
    const auto L = k::native_expert_layout((int) ti[0]->type, (int) ti[2]->type, KE, KF);
    const size_t part[3] = {L.gu_row * KF, L.gu_row * KF, L.d_row * KE}, off[3] = {0, L.up_off, L.down_off};
    if (L.bytes != fc.bytes || off[2] + part[2] > L.bytes) { std::printf("layout\n"); std::exit(1); }
    for (int e = 0; e < NEXP; ++e)
        for (int r = 0; r < 3; ++r) std::memcpy(&hb[(size_t) e * L.bytes + off[r]], f.tensor_data(*ti[r]) + (size_t) e * part[r], part[r]);
    for (int nt = 1; nt <= 5; ++nt) {
        std::vector<double> t[2];
        for (int i = 0; i < 41; ++i) for (int m = 0; m < 2; ++m) { const double v = cpu_pass(hb, hx, m ? fc : fi, nt); if (i) t[m].push_back(v); }
        for (auto& v : t) std::sort(v.begin(), v.end());
        std::printf("CPU, 8 cores from RAM, %d tokens an expert: int8 %.1f us (%.1f to %.1f), F32 %.1f us (%.1f to %.1f)\n", nt, t[0][20], t[0][4], t[0][36], t[1][20], t[1][4], t[1][36]);
    }
}

void layer(Bench& b, const strata::GgufFile& f, int l, std::mt19937& rng) {
    const strata::TensorInfo* ti[3];
    const char* role[3] = {"gate", "up", "down"};
    for (int r = 0; r < 3; ++r) {
        ti[r] = f.find("blk." + std::to_string(l) + ".ffn_" + role[r] + "_exps.weight");
        if (!ti[r]) { std::printf("no %s experts in layer %d\n", role[r], l); ++g_fail; return; }
    }
    const int gu = (int) ti[0]->type, dt = (int) ti[2]->type;
    const auto L = k::native_expert_layout(gu, dt, KE, KF);
    const size_t part[3] = {L.gu_row * KF, L.gu_row * KF, L.d_row * KE}, off[3] = {0, L.up_off, L.down_off};
    if (off[2] + part[2] > L.bytes) { std::printf("layout\n"); std::exit(1); }
    b.hb.assign((size_t) NEXP * L.bytes, 0);
    for (int e = 0; e < NEXP; ++e)
        for (int r = 0; r < 3; ++r) std::memcpy(&b.hb[(size_t) e * L.bytes + off[r]], f.tensor_data(*ti[r]) + (size_t) e * part[r], part[r]);
    b.blobs = dalloc<uint8_t>(b.hb.size());
    up(b.blobs, b.hb.data(), b.hb.size());
    std::printf("layer %d: gate/up type %d, down type %d, %d x %d, %.2f MB an expert\n", l, gu, dt, KE, KF, L.bytes / 1e6);
    for (int T : {1, 2, 3, 5}) {
        const int cap = T * K;
        b.plans.clear();
        b.mb = 0;
        for (int q = 0; q < NPLAN; ++q) {
            b.plans.push_back(route(rng, T, 40));
            const Plan& p = b.plans.back();
            b.mb += p.ng * (double) L.bytes / 1e6 / NPLAN;
            std::vector<unsigned long long> hp;
            for (int id : p.gid) { if (id < 0 || id >= NEXP) std::exit(3); hp.push_back((unsigned long long) (b.blobs + (size_t) id * L.bytes)); }
            for (int e = 0; e < p.ne; ++e) if (p.tok[e] < 0 || p.tok[e] >= T || p.dst[e] < 0 || p.dst[e] >= cap) std::exit(3);
            up(b.ptr + q * STRIDE, hp.data(), hp.size()); up(b.start + q * STRIDE, p.start.data(), p.start.size());
            up(b.n + q * STRIDE, &p.ng, 1); up(b.dst + q * STRIDE, p.dst.data(), p.ne); up(b.tok + q * STRIDE, p.tok.data(), p.ne);
        }
        auto quant = [&] { k::quantize_q8_1_rows(b.x, T, KE, b.xq, b.s); };
        auto call = [&](bool old, int phase) {
            k::iq_set_old_kernels(old);
            k::native_expert_set_mode(-1, phase);
            k::native_expert_grouped(L, b.rec(b.ptr), b.rec(b.start), b.rec(b.n), b.rec(b.dst), b.rec(b.tok), cap, cap, b.xq, b.scr, b.out, b.s);
            k::iq_set_old_kernels(false);
            k::native_expert_set_mode(-1, 0);
        };
        quant();
        b.clear(); call(true, 0); const auto a = b.result();
        b.clear(); call(false, 0); const auto c = b.result();
        const bool same = std::memcmp(a.data(), c.data(), a.size() * 4) == 0;
        if (!same) ++g_fail;
        const double all = b.time([&] { quant(); call(false, 0); });
        std::printf("  T %d: %4.1f experts %5.1f MB  %s, hash %016llx;  %6.1f us a call = %3.0f GB/s (gate/up, SwiGLU %.1f, down %.1f); per column %.1f\n", T, b.mb * 1e6 / L.bytes, b.mb,
                    same ? "same bits as per column" : "FAIL: other bits", fnv(c), all, b.mb / all * 1e3, b.time([&] { call(false, 1); }), b.time([&] { call(false, 2); }),
                    b.time([&] { quant(); call(true, 0); }));
        k::NativeExpertLayout F = L;
        F.act_f32 = k::q8_experts_f32(L);
        if (!F.act_f32) continue;
        const Plan& p = b.plans[0];
        const auto ref = reference(b, L, p, cap);
        auto f32 = [&](int phase) {
            k::native_expert_set_mode(-1, phase);
            k::native_expert_grouped(F, b.rec(b.ptr), b.rec(b.start), b.rec(b.n), b.rec(b.dst), b.rec(b.tok), cap, cap, b.x, b.scr, b.out, b.s);
            k::native_expert_set_mode(-1, 0);
        };
        b.clear(); f32(0); const auto d = b.result();
        bool any = true;
        for (size_t i = (size_t) cap * KE; i < d.size(); ++i) { uint32_t u; std::memcpy(&u, &d[i], 4); any = any && u == 0xffffffffu; }   // nothing behind the rows
        {   // every entry alone: a group of its own, in place of plan 0
            std::vector<unsigned long long> hp; std::vector<int32_t> st;
            for (int g = 0; g < p.ng; ++g) for (int e = p.start[g]; e < p.start[g + 1]; ++e) { hp.push_back((unsigned long long) (b.blobs + (size_t) p.gid[g] * L.bytes)); st.push_back(e); }
            st.push_back(p.ne);
            up(b.ptr, hp.data(), hp.size()); up(b.start, st.data(), st.size()); up(b.n, &p.ne, 1);
            b.clear(); f32(0); const auto o = b.result();
            any = any && std::memcmp(o.data(), d.data(), d.size() * 4) == 0;
            std::vector<unsigned long long> hq;
            for (int id : p.gid) hq.push_back((unsigned long long) (b.blobs + (size_t) id * L.bytes));
            up(b.ptr, hq.data(), hq.size()); up(b.start, p.start.data(), p.start.size()); up(b.n, &p.ng, 1);
        }
        cpu::NativeFmt fc, fi;
        std::string err;
        if (!cpu::native_fmt(gu, dt, KE, KF, fc, err) || !fc.h_f32) { std::printf("native_fmt %s\n", err.c_str()); ++g_fail; return; }
        fi = fc;
        cpu::q8_expert_acts_int8(fi);
        const auto c8 = cpu_rows(b, fi, p, cap, 8), cf = cpu_rows(b, fc, p, cap, 8);
        for (int most : {1, 2, 3}) { const auto o = cpu_rows(b, fc, p, cap, most); any = any && std::memcmp(o.data(), cf.data(), cf.size() * 4) == 0; }
        const Err e8 = error(c, ref, cap), ef = error(d, ref, cap), h8 = error(c8, ref, cap), hf = error(cf, ref, cap);
        auto wrong = d;   // the control: two entries exchanged
        std::swap_ranges(wrong.begin(), wrong.begin() + KE, wrong.begin() + KE);
        const bool seen = error(wrong, ref, cap).worst > 1e-2, ok = any && seen && ef.worst < 1e-5 && hf.worst < 1e-5 && ef.worst < e8.mean && hf.worst < h8.mean;
        if (!ok) ++g_fail;
        std::printf("       from F32 rows: %s; error mean / worst: card int8 %.2e / %.2e, F32 %.2e / %.2e; CPU int8 %.2e / %.2e, F32 %.2e / %.2e\n",
                    ok ? "same bits for any grouping" : !any ? "FAIL: bits depend on the grouping" : !seen ? "FAIL: the control" : "FAIL: error", e8.mean, e8.worst, ef.mean, ef.worst, h8.mean, h8.worst, hf.mean, hf.worst);
        const double af = b.time([&] { f32(0); });
        std::printf("       %6.1f us a call = %3.0f GB/s (gate/up/SwiGLU %.1f, down %.1f)\n", af, b.mb / af * 1e3, b.time([&] { f32(1); }), b.time([&] { f32(2); }));
    }
    cudaFree(b.blobs);
}

// ---- the end of the experts
void combine_test() {
    constexpr int TX = k::kVerifyMaxT, R = TX * K;
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto fill = [&](std::vector<float>& v) {
        for (auto& f : v) { const uint32_t r = rng(); f = r % 16 == 0 ? -0.0f : r % 16 == 1 ? 0.0f : r % 97 == 2 ? nd(rng) * 1e30f : nd(rng); }
    };
    float *cpu = nullptr, *hits = dalloc<float>((size_t) R * KE), *parts = dalloc<float>((size_t) R * KE), *w = dalloc<float>(R), *sh = dalloc<float>((size_t) TX * KE),
          *out = dalloc<float>((size_t) (TX + 1) * KE);   // one row more: nothing may be written there
    uint32_t* flag = nullptr;
    CK(cudaHostAlloc((void**) &cpu, (size_t) R * KE * 4, cudaHostAllocMapped));
    CK(cudaHostAlloc((void**) &flag, 64, cudaHostAllocMapped));
    float* dcpu = nullptr; uint32_t* dflag = nullptr;
    CK(cudaHostGetDevicePointer((void**) &dcpu, cpu, 0));
    CK(cudaHostGetDevicePointer((void**) &dflag, flag, 0));
    int32_t *dst = dalloc<int32_t>(R), *count = dalloc<int32_t>(1);
    std::vector<float> hv((size_t) R * KE), cv(hv.size()), wv(R), sv((size_t) TX * KE);
    fill(hv); fill(cv); fill(sv);
    for (auto& f : wv) f = std::fabs(nd(rng));
    up(hits, hv.data(), hv.size()); up(w, wv.data(), wv.size()); up(sh, sv.data(), sv.size());
    std::memcpy(cpu, cv.data(), cv.size() * 4);
    uint32_t seq = 1;
    *flag = 0;
    auto old = [&](int n, uint32_t v) {
        k::copy_rows_from_mapped_after(dflag, v, parts, dcpu, (int64_t) n * K, KE, dst, count, s);
        if (n > 1) k::native_moe_combine_multi_hits_added(parts, hits, dst, count, w, sh, out, KE, K, n, s);
        else { k::moe_hit_add(parts, hits, dst, count, (int64_t) n * K, KE, s); k::native_moe_combine(parts, w, sh, out, KE, K, s); }
    };
    auto now = [&](int n, uint32_t v) { k::native_moe_combine_cpu_rows(dflag, v, dcpu, hits, dst, count, w, sh, out, KE, K, n, s); };
    auto get = [&](auto&& f, int n, bool late) {
        CK(cudaMemsetAsync(out, 0xff, (size_t) (TX + 1) * KE * 4, s));
        CK(cudaStreamSynchronize(s));
        if (late) std::memset(cpu, 0xff, cv.size() * 4);   // the CPU's rows and then the flag come after the launch
        else *flag = seq;
        f(n, seq);
        if (late) {
            CK(cudaStreamQuery(s) == cudaErrorNotReady ? cudaSuccess : cudaErrorInvalidValue);
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            std::memcpy(cpu, cv.data(), cv.size() * 4);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) flag = seq;
        }
        CK(cudaStreamSynchronize(s));
        ++seq;
        std::vector<float> o((size_t) (TX + 1) * KE);
        CK(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost));
        return o;
    };
    auto same = [](const std::vector<float>& a, const std::vector<float>& b) { return std::memcmp(a.data(), b.data(), a.size() * 4) == 0; };
    int cases = 0, bad = 0;
    for (int n = 1; n <= TX; ++n) {
        if (!k::native_moe_combine_cpu_rows_supported(dcpu, hits, sh, out, KE, K, n)) { std::printf("combine: not supported at n %d\n", n); ++g_fail; return; }
        for (int c = 0; c < 8; ++c) {
            std::vector<int32_t> rows(n * K), d(R, 0x7fffffff);   // what lies behind *count is not an entry
            for (int i = 0; i < n * K; ++i) rows[i] = i;
            std::shuffle(rows.begin(), rows.end(), rng);
            const int32_t nh = c == 0 ? 0 : c == 1 ? n * K : c == 2 ? 1 : c == 3 ? n * K - 1 : (int32_t) (rng() % (uint32_t) (n * K + 1));
            std::copy(rows.begin(), rows.begin() + nh, d.begin());
            up(dst, d.data(), d.size()); up(count, &nh, 1);
            const auto a = get(old, n, false), b = get(now, n, c % 2 == 0);
            ++cases;
            if (!same(a, b)) { ++bad; std::printf("  n %d, %d of %d rows on the card: other bits\n", n, nh, n * K); }
            for (int i = 0; i < KE; ++i) { uint32_t u; std::memcpy(&u, &b[(size_t) n * KE + i], 4); if (u != 0xffffffffu) { ++bad; std::printf("  n %d: wrote behind its rows\n", n); break; } }
        }
    }
    // the comparison sees one row taken from the other side
    int32_t d[K]; for (int i = 0; i < K; ++i) d[i] = i;
    int32_t nh = 4;
    up(dst, d, K); up(count, &nh, 1);
    const auto a = get(old, 1, false);
    nh = 5; up(count, &nh, 1);
    const bool seen = !same(a, get(now, 1, false));
    if (!seen) ++bad;
    std::printf("combine: %d cases, n 1 .. %d: %s; control %s\n", cases, TX, bad ? "FAIL" : "same bits", seen ? "seen" : "NOT SEEN");
    g_fail += bad;
    *flag = 0xffffffffu;
    for (int n : {1, 2, 3, 5}) {
        nh = n * K * 5 / 8;
        std::vector<int32_t> r(n * K);
        for (int i = 0; i < n * K; ++i) r[i] = i;
        std::shuffle(r.begin(), r.end(), rng);
        up(dst, r.data(), r.size()); up(count, &nh, 1);
        auto time = [&](auto&& f) {
            double best = 1e30;
            for (int q = 0; q < 4; ++q) {
                const double t0 = now_us();
                for (int i = 0; i < 200; ++i) f(n, 1);
                CK(cudaStreamSynchronize(s));
                best = std::min(best, (now_us() - t0) / 200);
            }
            return best;
        };
        std::printf("  n %d, %d of %d rows from the CPU: %.1f us before, %.1f us in one launch\n", n, n * K - nh, n * K, time(old), time(now));
    }
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc == 2 && std::string(argv[1]) == "combine") {
        combine_test();
        std::printf("experts_parity: %d failures\n", g_fail);
        return g_fail ? 1 : 0;
    }
    if (argc < 3) { std::printf("experts_parity combine | cpu <model.gguf> <layer> | <model.gguf> <layer> [layer ..]\n"); return 1; }
    const bool on_cpu = std::string(argv[1]) == "cpu" && argc == 4;
    strata::GgufFile f(argv[on_cpu ? 2 : 1]);
    Bench b;
    if (!on_cpu) CK(cudaStreamCreate(&b.s));
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> scale(KE);
    for (auto& v : scale) v = std::exp(0.6f * nd(rng));
    for (int i = 0; i < 6; ++i) scale[rng() % KE] = 25.f;   // the few very large dimensions of a hidden state
    b.hx.resize((size_t) TM * KE);
    for (int t = 0; t < TM; ++t) for (int i = 0; i < KE; ++i) b.hx[(size_t) t * KE + i] = nd(rng) * scale[i];
    if (on_cpu) { cpu_times(f, std::atoi(argv[3]), b.hx); return g_fail ? 1 : 0; }
    b.x = dalloc<float>(b.hx.size());
    up(b.x, b.hx.data(), b.hx.size());
    b.xq = dalloc<uint8_t>(b.hx.size() / 32 * 36);
    b.scr = dalloc<uint8_t>(k::native_expert_scratch_bytes(CAP, KF));
    b.out = dalloc<float>((size_t) CAP * KE);
    b.ptr = dalloc<unsigned long long>(NPLAN * STRIDE); b.start = dalloc<int32_t>(NPLAN * STRIDE); b.n = dalloc<int32_t>(NPLAN * STRIDE);
    b.dst = dalloc<int32_t>(NPLAN * STRIDE); b.tok = dalloc<int32_t>(NPLAN * STRIDE);
    for (int i = 2; i < argc; ++i) layer(b, f, std::atoi(argv[i]), rng);
    std::printf("experts_parity: %d failures\n", g_fail);
    return g_fail ? 1 : 0;
}
