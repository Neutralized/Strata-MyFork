// tests/nano/nano_byneuron_parity.cu - nano_bits_parity's part "byneuron": the experts' down product with the weights by neuron
// (kernels/mxfp4_by_neuron.hpp) against the GGUF rows, on the prompt's kernel (matrix cores) and the window's (nano_mxfp4_down).
//   layout: the permutation against its definition, there and back; the check of the scales
//   bits:   both forms' outputs bit for bit (a NaN equals a NaN): 1 .. 8, 9, 16, 32, 100 and 400 entries an expert, fp16 and bf16 rows, usual and
//           extreme scales; rows as sparse as live, full, almost empty, and with -0, denormals, huge values, infinities and NaN
//   whole:  nano_mxfp4_grouped, the engine's call, on blobs [up | down] of both forms, on every path it can take
//   time:   medians of both forms in turn, at the live activity and at 0.5 and 1.0; then the launches a real prompt and a real window have,
//           and from them the ms a prompt and a window (one card's MoE layers: 9 on the first, 19 on the second)
// Weights and rows are made up; 512 experts at addresses of their own in both forms, so that a round of launches reads more than the
// card's cache holds.  About 2.3 GiB on the card.
#include "nano_pass2.hpp"
#include "strata/kernels/mxfp4_by_neuron.hpp"
#include "strata/kernels/nano_experts.hpp"
#include "strata/nano/act16.hpp"

#include <array>
#include <numeric>

namespace {
namespace sk = strata::kernels;
constexpr int kFf = 4096, kOut = 768, kExp = 512, kMade = 16, kOdd = 4, kPool = 1216, kMaxEnt = 40960;
constexpr size_t kDown = (size_t) kOut * (kFf / 32) * sk::kMxfp4BlockBytes;
using Bytes = std::vector<uint8_t>;

struct Launch { unsigned long long* down[2]; int32_t *start, *n, *dst; int groups, entries; int64_t cap; };

struct Bench {
    nano_pass2::Rig g;
    cudaStream_t st = g.st;
    int bad = 0;
    uint8_t *w[2] = {}, *odd[2] = {};   // the experts' down halves as rows [0] and by neuron [1]
    float* out = nullptr;

    void ok(bool b, const char* what) { if (!b) { ++bad; std::printf("byneuron: %s\n", what); } }

    // ---- the layout
    Bytes weights(int rows, int width, bool extreme) {
        static const uint8_t far[8] = {0, 1, 119, 120, 121, 122, 140, 200};
        Bytes b((size_t) rows * (size_t) (width / 32) * 17);
        for (size_t i = 0; i < b.size(); ++i) b[i] = i % 17 != 0 ? (uint8_t) (g.rng() >> 11) : extreme ? (g.rng() % 2000 == 0 ? 252 : far[g.rng() % 8]) : (uint8_t) (118 + g.rng() % 5);
        return b;
    }
    Bytes by_neuron(const Bytes& r) { Bytes n(r.size()); sk::mxfp4_to_neuron(r.data(), n.data(), kOut, kFf); return n; }
    void layout() {
        const int before = bad;
        for (const auto& s : {std::array<int, 2>{32, 32}, {64, 96}, {96, 1024}, {768, 768}, {kOut, kFf}}) {
            Bytes a = weights(s[0], s[1], false), ref(a.size()), fast(a.size(), 0xAB), back(a.size(), 0xAB);
            for (size_t i = 0; i < a.size(); i += 17) a[i] = (uint8_t) g.rng();   // every scale byte there is
            sk::mxfp4_to_neuron_ref(a.data(), ref.data(), s[0], s[1]);
            sk::mxfp4_to_neuron(a.data(), fast.data(), s[0], s[1]);
            sk::mxfp4_from_neuron(fast.data(), back.data(), s[0], s[1]);
            ok(ref == fast, "the permutation differs from its definition");
            ok(back == a, "there and back gives other bytes");
        }
        Bytes a = weights(kOut, kFf, true);
        ok(sk::mxfp4_scales_finite(a.data(), kOut, kFf), "finite scales refused");
        for (const int e : {253, 254, 255}) for (const size_t at : {(size_t) 0, a.size() / 17 / 2, a.size() / 17 - 1}) {
            const uint8_t old = a[at * 17];
            a[at * 17] = (uint8_t) e;
            ok(!sk::mxfp4_scales_finite(a.data(), kOut, kFf), "a scale without finite weights passed");
            a[at * 17] = old;
        }
        std::printf("byneuron layout: %s\n", bad == before ? "there and back, definition and scale check ok" : "FAILED");
    }

    // ---- the rows.  8 consecutive ones belong together: a value can be active in them with probability p / q, and is in each with q; for
    // p = 0.155 (live, one token) two of them have 0.22 active together (live 0.218)
    enum Rows { SPARSE, FULL, EMPTY, NASTY };
    std::vector<float> rows(int n, float p, Rows kind) {
        const float q = p >= 1.0f ? 1.0f : std::max(0.58f, p), warm = p / q;
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        const std::vector<float> mag = g.gen(1 << 16, 1.0f);
        std::vector<float> v((size_t) n * kFf, 0.0f);
        std::vector<uint8_t> can((size_t) kFf);
        for (int r = 0; r < n; ++r) {
            if (r % 8 == 0) for (auto& c : can) c = u(g.rng) < warm;
            float* x = &v[(size_t) r * kFf];
            if (kind == EMPTY) {   // nothing, or one or two values
                if (r % 3 != 0) x[r % 3 == 1 ? 0 : kFf - 1] = 1.5f;
                if (r % 5 == 0) x[g.rng() % kFf] = 0.75f;
                continue;
            }
            size_t at = g.rng() % mag.size();
            for (int k = 0; k < kFf; ++k) if (can[(size_t) k] && (q >= 1.0f || u(g.rng) < q)) { const float m = mag[at++ % mag.size()]; x[k] = m * m + 1e-3f; }
            if (kind == NASTY) {
                for (int i = 0; i < 300; ++i) {
                    const float odd_v[6] = {-0.0f, 3e-6f, -4e-7f, 60000.0f, -60000.0f, -1.0f};
                    x[g.rng() % kFf] = odd_v[g.rng() % 6];
                }
                const float inf = std::numeric_limits<float>::infinity(), bad_v[3] = {inf, -inf, std::nanf("")};
                if (r % 8 == 5) x[g.rng() % kFf] = bad_v[r / 8 % 3];   // the other rows stay finite
            }
        }
        return v;
    }

    // ---- a launch: experts first, first + 1, .. with counts[i] entries, cut into groups of `cut`
    Launch make(const std::vector<int>& counts, int first, uint8_t* const (&from)[2], int n_from, int cut = 8, int64_t cap = 0) {
        std::vector<unsigned long long> d[2];
        std::vector<int32_t> start, dst;
        int e = 0;
        for (size_t i = 0; i < counts.size(); ++i)
            for (int a = 0; a < counts[i]; a += cut) {
                for (int f = 0; f < 2; ++f) d[f].push_back((unsigned long long) (uintptr_t) (from[f] + (size_t) ((first + (int) i) % n_from) * kDown));
                start.push_back(e);
                e += std::min(cut, counts[i] - a);
            }
        start.push_back(e);
        ok(e <= kMaxEnt, "too many entries");
        int step = 7919;
        while (std::gcd(step, e) != 1) ++step;
        for (int i = 0; i < e; ++i) dst.push_back((int32_t) ((int64_t) i * step % e));   // every output row once, scattered
        const int ng = (int) start.size() - 1;
        return {{g.up(d[0]), g.up(d[1])}, g.up(start), g.up(std::vector<int32_t>{ng}), g.up(dst), ng, e, std::max<int64_t>(cap, ng)};
    }
    void run(const Launch& l, bool prompt, int form, const uint16_t* inter) {
        ok(sk::nano_mxfp4_down(prompt, form != 0, l.down[form], l.start, l.n, l.dst, l.cap, inter, out, kFf, kOut, st), "a launch was refused");
    }

    void bits() {
        std::vector<std::vector<int>> shapes;
        for (const int c : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 32, 100, 400}) shapes.push_back({c, 1, c, c});
        shapes.push_back({13, 1, 12, 2, 11, 3, 10, 4, 9, 5, 8, 6, 7, 40});
        const char* names[4] = {"as sparse as live", "full", "almost empty", "with NaN, inf, -0"};
        for (const bool h16 : {true, false}) {
            strata::nano::g_act_f16 = h16;
            for (int k = 0; k < 4; ++k) {
                const uint16_t* inter = g.up(nano_pass2::Rig::to16(rows(kPool, k == FULL ? 1.0f : 0.155f, (Rows) k), h16));
                for (const bool prompt : {false, true}) {
                    for (const bool extreme : {false, true}) for (const auto& s : shapes) for (const int cut : {8, 1000}) {
                        if (cut != 8 && *std::max_element(s.begin(), s.end()) <= 8) continue;   // whole experts as one group too
                        const Launch l = make(s, 1, extreme ? odd : w, extreme ? kOdd : kMade, cut, prompt ? 0 : (int64_t) s.size() * 60);
                        g.same("byneuron", {{out, (size_t) (l.entries + 1) * kOut * 4, nano_pass2::Rig::F32, nullptr}}, [&] { run(l, prompt, 0, inter); }, [&] { run(l, prompt, 1, inter); });
                    }
                    g.report((std::string(prompt ? "prompt, " : "window, ") + (h16 ? "fp16, " : "bf16, ") + names[k]).c_str());
                }
            }
        }
        strata::nano::g_act_f16 = true;
    }

    /// the engine's call on whole blobs: 8 experts, groups of 1 .. 8 entries, the pointers of a window (one a blob) and of tables of their own
    void whole() {
        const size_t blob = 2 * kDown;   // up and down have the same size
        uint8_t* b[2];
        for (int f = 0; f < 2; ++f) {
            b[f] = static_cast<uint8_t*>(g.alloc(8 * blob));
            for (int e = 0; e < 8; ++e) {
                CK(cudaMemcpyAsync(b[f] + (size_t) e * blob, w[0] + (size_t) (e + 5) * kDown, kDown, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(b[f] + (size_t) e * blob + kDown, w[f] + (size_t) e * kDown, kDown, cudaMemcpyDeviceToDevice, st));
            }
        }
        uint16_t* inter = static_cast<uint16_t*>(g.alloc((size_t) 512 * kFf * 2));
        // the two paths the engine takes; wmma_small and dp4a (switches only) have no down kernel of their own by neuron and take the window's exact one: other bits
        const std::pair<int, const char*> paths[2] = {{sk::kNanoPathScalar, "scalar"}, {sk::kNanoPathWmma, "wmma"}};
        for (const bool h16 : {true, false}) {
            strata::nano::g_act_f16 = h16;
            const uint16_t* x = g.up(nano_pass2::Rig::to16(g.gen((size_t) 64 * kOut, 1.0f), h16));
            for (const auto& p : paths) {
                sk::nano_experts_force_path(p.first);
                for (int c = 0; c < 6; ++c) for (const bool own : {false, true}) {
                    std::vector<unsigned long long> ptr[2], dn[2];
                    std::vector<int32_t> start, tok, dst;
                    for (int i = 0; i < 8 + 4 * c; ++i) {
                        const int n = c == 0 ? 1 : c == 5 ? 8 : 1 + (int) (g.rng() % 8), e = i * 8 / (8 + 4 * c);   // an expert's groups lie side by side
                        for (int f = 0; f < 2; ++f) { ptr[f].push_back((unsigned long long) (uintptr_t) (b[f] + (size_t) e * blob)); dn[f].push_back(ptr[f].back() + kDown); }
                        start.push_back((int32_t) tok.size());
                        for (int k = 0; k < n; ++k) { tok.push_back((int32_t) (g.rng() % 64)); dst.push_back((int32_t) dst.size()); }
                    }
                    start.push_back((int32_t) tok.size());
                    const int ng = (int) ptr[0].size();
                    std::shuffle(dst.begin(), dst.end(), g.rng);
                    const unsigned long long *pp[2] = {g.up(ptr[0]), g.up(ptr[1])}, *pd[2] = {g.up(dn[0]), g.up(dn[1])};
                    const int32_t *ps = g.up(start), *pn = g.up(std::vector<int32_t>{ng}), *pt = g.up(tok), *pe = g.up(dst);
                    const auto go = [&](int f) {
                        ok(sk::nano_mxfp4_grouped(pp[f], own ? pd[f] : nullptr, own ? 0 : kDown, ps, pn, pt, pe, ng + 20 * (c & 1), x, inter, out, kOut, kFf, kOut, 16.0f, st,
                                                  f ? sk::NanoDown::Neuron : sk::NanoDown::Rows), "the engine's call was refused");
                    };
                    g.same("byneuron", {{out, (tok.size() + 1) * kOut * 4, nano_pass2::Rig::F32, nullptr}}, [&] { go(0); }, [&] { go(1); });
                }
                g.report((std::string("whole call, ") + p.second + (h16 ? ", fp16" : ", bf16")).c_str());
            }
        }
        sk::nano_experts_force_path(sk::kNanoPathAuto);
        strata::nano::g_act_f16 = true;
        ok(!sk::nano_down_by_neuron_supported(kFf + 32, kOut) && !sk::nano_down_by_neuron_supported(kFf, kOut + 4), "a shape without a kernel was taken");
    }

    // ---- times
    static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
    /// us a launch of both forms: a round is every launch of `ls` (at least 4), the forms in turn
    std::array<double, 2> time(const std::vector<Launch>& ls, bool prompt, const uint16_t* inter) {
        const int times = std::max(1, (int) ((3 + ls.size()) / ls.size()));
        std::vector<double> t[2];
        double all = 0;
        for (int r = -1; r < 9 && (r < 3 || all < 0.15e6); ++r) for (int i = 0; i < 2; ++i) {
            const int f = (r & 1) ^ i;
            CK(cudaStreamSynchronize(st));
            const auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < times; ++k) for (const Launch& l : ls) run(l, prompt, f, inter);
            CK(cudaStreamSynchronize(st));
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            if (r >= 0) { t[f].push_back(us / (double) (ls.size() * (size_t) times)); all += us; }
        }
        return {median(t[0]), median(t[1])};
    }
    /// the same shape over all experts in turn
    std::vector<Launch> turn(const std::vector<int>& counts, int64_t cap = 0) {
        std::vector<Launch> ls;
        for (int first = 0; first + (int) counts.size() <= kExp; first += (int) counts.size()) ls.push_back(make(counts, first, w, kExp, 8, cap));
        return ls;
    }
    static bool prompt_path(int64_t cap) { return cap >= sk::kNanoWmmaMinGroups; }   // the engine's choice

    void fill(uint16_t* inter, float p) {
        const auto h = nano_pass2::Rig::to16(rows(kPool, p, p >= 1.0f ? FULL : SPARSE), true);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(inter, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
        for (int r = kPool; r < kMaxEnt; r += kPool) CK(cudaMemcpyAsync(inter + (size_t) r * kFf, inter, (size_t) std::min(kPool, kMaxEnt - r) * kFf * 2, cudaMemcpyDeviceToDevice, st));
        CK(cudaStreamSynchronize(st));
    }

    /// entries an expert in a prompt call of T rows.  The picks' spread is the one of 600 decoded tokens (route log wp11/logs/route_F0_A.txt, mean of the
    /// 28 layers, experts ordered by use: 360 experts, 936 groups of 8)
    std::vector<int> prompt_counts(int T) {
        static const double at[9] = {0, 10, 30, 60, 100, 200, 300, 400, 511}, n[9] = {200, 78, 45.4, 28.7, 18, 6.4, 2.1, 0.6, 0.15};
        std::vector<double> p((size_t) kExp);
        double sum = 0;
        for (int e = 0, i = 0; e < kExp; ++e) {
            while (e > at[i + 1]) ++i;
            sum += p[(size_t) e] = n[i] * std::pow(n[i + 1] / n[i], (e - at[i]) / (at[i + 1] - at[i]));
        }
        std::discrete_distribution<int> pick(p.begin(), p.end());
        std::vector<int> c((size_t) kExp, 0);
        for (int i = 0; i < T * 10; ++i) ++c[(size_t) pick(g.rng)];
        std::erase(c, 0);
        std::shuffle(c.begin(), c.end(), g.rng);
        return c;
    }

    void times() {
        uint16_t* inter = static_cast<uint16_t*>(g.alloc((size_t) kMaxEnt * kFf * 2));
        std::printf("byneuron time: us a launch of the down kernel alone, GGUF rows -> by neuron, new time in %% of the old one; * = the kernel the engine takes for it (prompt from %d groups on)\n", sk::kNanoWmmaMinGroups);
        std::printf("%-8s %7s %7s %7s | %34s | %34s\n", "active", "experts", "entries", "groups", "window's kernel", "prompt's kernel");
        const float acts[3] = {0.155f, 0.5f, 1.0f};
        for (int a = 2; a >= 0; --a) {   // (the live activity last: its rows stay for the launches below)
            fill(inter, acts[a]);
            for (const int experts : {20, 40, 81, 400}) for (const int entries : {1, 2, 8, 32}) {
                const auto ls = turn(std::vector<int>((size_t) experts, entries));
                std::printf("%-8.3f %7d %7d %7d |", acts[a], experts, entries, ls[0].groups);
                for (const bool prompt : {false, true}) {
                    const auto t = time(ls, prompt, inter);
                    std::printf(" %9.1f -> %9.1f  %5.1f %% %s |", t[0], t[1], 100 * t[1] / t[0], prompt_path(ls[0].cap) == prompt ? "*" : " ");
                }
                std::printf("\n"); std::fflush(stdout);
            }
        }
        live(inter);
    }

    void live(const uint16_t* inter) {
        const auto line = [](const std::string& what, const Launch& l, std::array<double, 2> t) {
            std::printf("%-34s %5d %7d %7s | %9.1f -> %9.1f  %5.1f %%\n", what.c_str(), l.groups, l.entries, prompt_path(l.cap) ? "prompt" : "window", t[0], t[1], 100 * t[1] / t[0]);
            std::fflush(stdout);
        };
        std::printf("byneuron live launches, us each\n%-34s %5s %7s %7s\n", "a MoE layer's launch", "group", "entries", "kernel");
        // a window of T rows: cached experts and their entries a launch (the same route log: 1,383-3,534 launches a line)
        struct W { const char* what; int card, T, groups, entries; };
        const W win[6] = {{"window, 1 row, CUDA0", 0, 1, 9, 9}, {"window, 2 rows, CUDA0", 0, 2, 16, 19}, {"window, 3 rows, CUDA0", 0, 3, 23, 28},
                          {"window, 1 row, CUDA1", 1, 1, 7, 7}, {"window, 2 rows, CUDA1", 1, 2, 11, 14}, {"window, 3 rows, CUDA1", 1, 3, 15, 21}};
        std::array<double, 2> tw[2][3], tp[4];
        for (const W& x : win) {
            std::vector<int> c((size_t) x.groups, 1);
            for (int i = 0; i < x.entries - x.groups; ++i) ++c[(size_t) i % c.size()];   // the experts of two rows first
            const auto ls = turn(c, x.T * 10);
            line(x.what, ls[0], tw[x.card][x.T - 1] = time(ls, prompt_path(ls[0].cap), inter));
        }
        const int T[4] = {256, 600, 1024, 4096};
        for (int i = 0; i < 4; ++i) {
            std::vector<Launch> ls{make(prompt_counts(T[i]), 0, w, kExp)};
            line("prompt call of " + std::to_string(T[i]) + " rows", ls[0], tp[i] = time(ls, prompt_path(ls[0].cap), inter));
        }
        // the calls a MoE layer gets (prefill.cpp nano_run and nano_stage, --prefill 4096): super-chunks of up to 13,312 rows, cut at 4,096
        struct P { const char* what; int calls[4]; };
        const P pr[4] = {{"600 tokens", {0, 1, 0, 0}}, {"4K tokens", {0, 0, 0, 1}}, {"16.6K tokens", {1, 0, 0, 4}}, {"66K tokens", {0, 1, 4, 15}}};
        const int layers[2] = {9, 19};
        std::printf("byneuron sums if this card holds the MoE layers of CUDA0 (9) / CUDA1 (19): ms, down kernel only\n");
        for (const P& x : pr) {
            double s[2] = {};
            for (int i = 0; i < 4; ++i) for (int f = 0; f < 2; ++f) s[f] += x.calls[i] * tp[i][(size_t) f] / 1000;
            std::printf("  prompt of %-13s", x.what);
            for (const int l : layers) std::printf(" | %2d layers %8.2f -> %8.2f (%+.2f)", l, s[0] * l, s[1] * l, (s[1] - s[0]) * l);
            std::printf("\n");
        }
        for (int t = 0; t < 3; ++t) {
            std::printf("  window of %d row%-9s", t + 1, t ? "s" : "");
            for (int c = 0; c < 2; ++c) std::printf(" | %2d layers %8.3f -> %8.3f (%+.3f)", layers[c], tw[c][t][0] * layers[c] / 1000, tw[c][t][1] * layers[c] / 1000, (tw[c][t][1] - tw[c][t][0]) * layers[c] / 1000);
            std::printf("\n");
        }
    }

    bool make_weights() {
        for (int f = 0; f < 2; ++f) {
            w[f] = static_cast<uint8_t*>(g.alloc(kExp * kDown));
            odd[f] = static_cast<uint8_t*>(g.alloc(kOdd * kDown));
        }
        out = static_cast<float*>(g.alloc((size_t) (kMaxEnt + 1) * kOut * 4));
        CK(cudaStreamSynchronize(st));
        for (int e = 0; e < kMade + kOdd; ++e) {
            const bool x = e >= kMade;
            const Bytes r = weights(kOut, kFf, x), n = by_neuron(r);
            CK(cudaMemcpy((x ? odd : w)[0] + (size_t) (x ? e - kMade : e) * kDown, r.data(), kDown, cudaMemcpyHostToDevice));
            CK(cudaMemcpy((x ? odd : w)[1] + (size_t) (x ? e - kMade : e) * kDown, n.data(), kDown, cudaMemcpyHostToDevice));
        }
        for (int e = kMade; e < kExp; e += kMade) for (int f = 0; f < 2; ++f) CK(cudaMemcpyAsync(w[f] + (size_t) e * kDown, w[f], kMade * kDown, cudaMemcpyDeviceToDevice, st));
        CK(cudaStreamSynchronize(st));
        return bad == 0;
    }
};
}  // namespace

int nano_byneuron_parity() {
    const auto t0 = std::chrono::steady_clock::now();
    const bool f16 = strata::nano::g_act_f16;
    int bad;
    {
        Bench b;
        b.layout();
        if (b.make_weights()) {
            b.bits();
            b.whole();
            b.times();
        }
        bad = b.bad + b.g.bad;
    }
    strata::nano::g_act_f16 = f16;
    std::printf("byneuron: %s, %.1f s\n", bad ? "FAILED" : "ok", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return bad;
}
