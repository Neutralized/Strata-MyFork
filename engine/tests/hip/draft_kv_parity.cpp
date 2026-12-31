// tests/hip/draft_kv_parity.cpp - the MTP drafter's K/V of a prompt chunk: Prefill::draft_kv (large batches through the prompt path's
// products) and MtpDrafter::prefill (groups of max_t rows) against the same layer computed in double, on the drafter's own files with
// random residual rows and a random token table.  Its K/V is a ring over a host copy, as with --kv-resident.  Also: only the cells of
// the chunk are written, the VRAM slots hold what the host copy holds, and the time of both.
//   hip_draft_kv_parity [folder of dense.txt / dense.bin / experts.txt / experts.bin]     (~2.5 GiB of VRAM, 0.2 GiB of pinned RAM)
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "strata/core/mtp.hpp"
#define private public   // the pass under test with only the members it reads, set by hand
#include "strata/core/native_head.hpp"
#include "strata/core/weights.hpp"
#include "../../src/prefill/prefill.cpp"
#undef private

#include "strata/kernels/rope.hpp"

namespace {
using strata::core::MtpDrafter;
// the drafter's weight table, set by its bind(), and the entries of a table: the private members of classes of other object files
struct WtOf { using type = const strata::core::WeightTable* MtpDrafter::*; friend type member(WtOf); };
template <class Tag, typename Tag::type M> struct Reach { friend typename Tag::type member(Tag) { return M; } };
template struct Reach<WtOf, &MtpDrafter::wt_>;
struct Rows { using type = std::map<std::string, strata::core::WeightRef> strata::core::WeightTable::*; friend type member(Rows); };
template struct Reach<Rows, &strata::core::WeightTable::table_>;
using strata::core::QsaState;
int bad = 0;
std::mt19937_64 rng(7);
void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\nFAILED\n", what, cudaGetErrorString(e));
    std::fflush(stdout);
    std::_Exit(1);   // the first error of the card ends the program
}
double half(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp(m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(1024 + m, e - 25);
    return h & 0x8000 ? -v : v;
}
double bf(uint16_t h) { const uint32_t u = (uint32_t) h << 16; float f; std::memcpy(&f, &u, 4); return f; }

struct Rt {   // the drafter's dense tensors on the host
    std::vector<uint8_t> blob;
    struct T { std::string kind; int64_t rows, cols; uint64_t off, bytes; };
    std::map<std::string, T> t;
    std::vector<double> get(const std::string& n) const {   // [rows][cols]
        const T& x = t.at(n);
        const uint8_t* p = blob.data() + x.off;
        std::vector<double> v((size_t) (x.rows * x.cols));
        for (size_t i = 0; i < v.size(); ++i) {
            if (x.kind == "f32") { float f; std::memcpy(&f, p + 4 * i, 4); v[i] = f; }
            else if (x.kind == "bf16") { uint16_t h; std::memcpy(&h, p + 2 * i, 2); v[i] = bf(h); }
            else { const uint8_t* b = p + i / 32 * 34; uint16_t s; std::memcpy(&s, b, 2); v[i] = half(s) * (double) (int8_t) b[2 + i % 32]; }
        }
        return v;
    }
};
std::vector<double> times(const std::vector<double>& W, const double* x, int64_t n_out, int64_t k) {
    std::vector<double> y((size_t) n_out);
    for (int64_t o = 0; o < n_out; ++o) { double s = 0; const double* w = W.data() + o * k; for (int64_t i = 0; i < k; ++i) s += w[i] * x[i]; y[(size_t) o] = s; }
    return y;
}
void rms(double* x, const double* w, int64_t n) {
    double s = 0;
    for (int64_t i = 0; i < n; ++i) s += x[i] * x[i];
    s = 1.0 / std::sqrt(s / (double) n + 1e-6);
    for (int64_t i = 0; i < n; ++i) x[i] *= s * (w ? w[i] : 1.0);
}
}  // namespace

int main(int argc, char** argv) {
    using namespace strata;
    const std::string dir = argc > 1 ? argv[1] : "C:/Strata-data/mtp/qwen4-rt-1207";
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) { std::printf("no device\n"); return 77; }
    const core::ModelGeometry g = core::kCompiledGeometry;
    const int64_t Nn = g.n_embd, C = g.hc, HCN = C * Nn, KV = g.n_head_kv * g.head_dim, HDIM = g.head_dim;
    Rt rt;
    {
        std::ifstream idx(dir + "/dense.txt"), f(dir + "/dense.bin", std::ios::binary);
        if (!idx || !f) { std::printf("no drafter files in %s\n", dir.c_str()); return 77; }
        std::string name; Rt::T t;
        while (idx >> name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes) rt.t[name] = t;
        rt.blob.assign(std::istreambuf_iterator<char>(f), {});
    }
    // ---- a token table, a context's primary state and the drafter
    constexpr int64_t kVocab = 4096, kCells = 65536, kMaxRows = 8192;
    std::normal_distribution<float> gauss;
    std::vector<uint16_t> table((size_t) (kVocab * Nn));
    for (auto& h : table) { const float f = 0.02f * gauss(rng); uint32_t u; std::memcpy(&u, &f, 4); h = (uint16_t) (u >> 16); }
    void* d_table = nullptr;
    ck(cudaMalloc(&d_table, table.size() * 2), "token table"); ck(cudaMemcpy(d_table, table.data(), table.size() * 2, cudaMemcpyHostToDevice), "token table");
    core::NativeEmbed emb;
    emb.dev_ = d_table; emb.type_ = 30; emb.row_ = (size_t) Nn * 2; emb.n_embd_ = Nn; emb.n_vocab_ = kVocab; emb.bytes_ = table.size() * 2;
    core::set_native_embed(&emb);
    core::WeightTable wt;
    (wt.*member(Rows{}))["token_embd.weight"] = core::WeightRef{};
    core::qsa_set_kv_int8(false);
    core::SessionState ss;
    ss.max_cells = kCells; ss.k = g.n_expert_used; ss.qsa_alloc = 1;
    ss.qsa_states = new QsaState[1]();
    void* arena = nullptr;
    ck(cudaMalloc(&arena, core::qsa_state_bytes(g, kCells, true)), "state");
    if (core::qsa_state_init(g, kCells, arena, ss.qsa_states[0]) == 0) { std::printf("state init\nFAILED\n"); return 1; }
    core::qsa_set_kv_resident(32768);   // the drafter's K/V below is a ring over a host copy, as with --kv-resident
    MtpDrafter mtp;
    std::string err;
    if (!mtp.load(dir, g, ss, 8, err, 32768)) { std::printf("%s\nFAILED\n", err.c_str()); return 1; }
    mtp.*member(WtOf{}) = &wt;
    QsaState& st = mtp.kv_state_rw();
    std::printf("K/V mode %d (2: ring), %lld slots of %lld pages, fp16 %d\n", st.kv_mode, (long long) st.n_slots, (long long) st.n_pages, st.k_pool != nullptr);
    if (st.kv_mode != 2 || st.k_pool == nullptr || st.host.k_pool == nullptr) { std::printf("not the ring of the live setup\nFAILED\n"); return 1; }
    // ---- the prompt path's members that draft_kv reads
    prefill::Prefill pf;
    auto& m = *pf.impl_;
    ck(cudaStreamCreateWithFlags(&m.cs, cudaStreamNonBlocking), "stream");
    m.g = &g; m.wt = &wt; m.ss = &ss; m.device = mtp.device();
    m.region_bytes = (uint64_t) 640 << 20;
    ck(cudaMalloc((void**) &m.region, m.region_bytes), "scratch region");
    uint16_t* gs = nullptr; void* ws = nullptr;
    ck(cudaMalloc((void**) &gs, (size_t) prefill::GEMM_SCRATCH * 2), "gemm scratch"); ck(cudaMalloc(&ws, prefill::GEMM_WS), "gemm workspace");
    if (!m.gemm.init_external(m.cs, gs, prefill::GEMM_SCRATCH, ws, prefill::GEMM_WS, err)) { std::printf("%s\nFAILED\n", err.c_str()); return 1; }
    m.f16_io = prefill::prompt_f16(); m.gemm.set_f16_io(m.f16_io); prefill::set_act_f16(m.f16_io);
    // ---- the rows
    std::vector<float> rows((size_t) (kMaxRows * HCN));
    {
        std::vector<float> pool(1 << 20); for (auto& f : pool) f = gauss(rng);
        for (int64_t t = 0; t < kMaxRows; ++t) {
            const size_t o = rng() % (pool.size() - (size_t) HCN); const float s = std::exp(gauss(rng));   // (tokens of different size)
            for (int64_t i = 0; i < HCN; ++i) rows[(size_t) (t * HCN + i)] = s * pool[o + (size_t) i];
        }
    }
    float* d_rows = nullptr;
    ck(cudaMalloc((void**) &d_rows, rows.size() * 4), "rows"); ck(cudaMemcpy(d_rows, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice), "rows");
    std::vector<int32_t> next((size_t) kMaxRows);
    for (auto& t : next) t = (int32_t) (rng() % (uint64_t) kVocab);

    const auto w_ne = rt.get("pre_fc_norm_embedding.weight"), w_fe = rt.get("fc_embedding.weight"), w_nh = rt.get("pre_fc_norm_hidden.weight"), w_fh = rt.get("fc_hidden.weight"),
               w_hn = rt.get("attn_hyper_connection.hc_norm.weight"), w_dn = rt.get("attn_hyper_connection.input_mix_weight_down.weight"),
               w_up = rt.get("attn_hyper_connection.input_mix_weight_up.weight"), w_k = rt.get("self_attn.k_proj.weight"), w_v = rt.get("self_attn.v_proj.weight"), w_kn = rt.get("self_attn.k_norm.weight");
    const int64_t lr = rt.t.at("attn_hyper_connection.input_mix_weight_down.weight").rows;
    const int half_rot = (int) g.n_rot / 2;
    // the layer in double: K [KV] then V [KV] of row t at `cell`, its next token `tk`
    const auto reference = [&](int64_t t, int64_t cell, int32_t tk) {
        std::vector<double> e((size_t) Nn), h((size_t) HCN), x((size_t) HCN), mixed((size_t) Nn, 0.0);
        for (int64_t i = 0; i < Nn; ++i) e[(size_t) i] = bf(table[(size_t) (tk * Nn + i)]);
        rms(e.data(), w_ne.data(), Nn);
        const auto e2 = times(w_fe, e.data(), Nn, Nn);
        for (int64_t i = 0; i < HCN; ++i) h[(size_t) i] = rows[(size_t) (t * HCN + i)];
        rms(h.data(), w_nh.data(), HCN);
        for (int64_t c = 0; c < C; ++c) {
            const auto y = times(w_fh, h.data() + c * Nn, Nn, Nn);
            for (int64_t i = 0; i < Nn; ++i) x[(size_t) (c * Nn + i)] = y[(size_t) i] + e2[(size_t) i];
            rms(x.data() + c * Nn, w_hn.data() + c * Nn, Nn);
        }
        auto lo = times(w_dn, x.data(), lr, HCN);
        for (double& v : lo) { v /= (double) C; v = v / (1.0 + std::exp(-v)); }
        const auto gate = times(w_up, lo.data(), HCN, lr);
        for (int64_t c = 0; c < C; ++c)
            for (int64_t i = 0; i < Nn; ++i) mixed[(size_t) i] += x[(size_t) (c * Nn + i)] / (1.0 + std::exp(-gate[(size_t) (c * Nn + i)])) / (double) C;
        auto k = times(w_k, mixed.data(), KV, Nn);
        const auto v = times(w_v, mixed.data(), KV, Nn);
        for (int64_t q = 0; q < g.n_head_kv; ++q) {
            double* r = k.data() + q * HDIM;
            rms(r, w_kn.data(), HDIM);
            for (int i = 0; i < half_rot; ++i) {
                const double a = (double) cell * std::pow((double) kernels::rope_scaling().freq_base, -2.0 * i / (double) g.n_rot), cs = std::cos(a), sn = std::sin(a);
                const double u = r[i], w = r[i + half_rot];
                r[i] = u * cs - w * sn; r[i + half_rot] = u * sn + w * cs;
            }
        }
        k.insert(k.end(), v.begin(), v.end());
        return k;
    };
    // ---- the stored cells
    const int64_t ps = core::qsa_shapes(g).page_size, NK = g.n_head_kv, vals = st.n_pages * ps * NK * HDIM, slot_vals = st.n_slots * ps * NK * HDIM;
    const auto host = [&](const uint16_t* alias) { return (uint16_t*) (st.host_cpu_base + ((const uint8_t*) alias - st.host_device_base)); };
    uint16_t* const hp[2] = {host(st.host.k_pool), host(st.host.v_pool)};
    std::vector<int32_t> pages((size_t) st.n_pages);
    ck(cudaMemcpy(pages.data(), st.page_table, pages.size() * 4, cudaMemcpyDeviceToHost), "page table");
    constexpr uint16_t kMark = 0x5A5A;
    const auto clear = [&] {
        ck(cudaDeviceSynchronize(), "clear");
        for (int v = 0; v < 2; ++v) std::fill(hp[v], hp[v] + vals, kMark);
        ck(cudaMemset(st.k_pool, 0x5A, (size_t) slot_vals * 2), "clear"); ck(cudaMemset(st.v_pool, 0x5A, (size_t) slot_vals * 2), "clear");
    };
    const auto at = [&](int64_t cell, int64_t q) { return (size_t) (((cell / ps) * NK + q) * ps + cell % ps) * (size_t) HDIM; };
    const auto read = [&](int64_t cell) {   // a cell of the host copy: K then V
        std::vector<uint16_t> r;
        for (int v = 0; v < 2; ++v) for (int64_t q = 0; q < NK; ++q) r.insert(r.end(), hp[v] + at(cell, q), hp[v] + at(cell, q) + HDIM);
        return r;
    };
    // slots against the host copy for the written cells, and nothing else written: the host copy's other cells keep the mark
    const auto stray = [&](int64_t from, int64_t to) {
        std::vector<uint16_t> s[2] = {std::vector<uint16_t>((size_t) slot_vals), std::vector<uint16_t>((size_t) slot_vals)};
        ck(cudaMemcpy(s[0].data(), st.k_pool, (size_t) slot_vals * 2, cudaMemcpyDeviceToHost), "slots"); ck(cudaMemcpy(s[1].data(), st.v_pool, (size_t) slot_vals * 2, cudaMemcpyDeviceToHost), "slots");
        size_t wrong = 0;
        for (int64_t c = 0; c < kCells; ++c) for (int v = 0; v < 2; ++v) for (int64_t q = 0; q < NK; ++q) {
            const uint16_t* h = hp[v] + at(c, q);
            if (c < from || c >= to) { for (int64_t d = 0; d < HDIM; ++d) wrong += h[d] != kMark; continue; }
            const int64_t slot = pages[(size_t) (c / ps)];
            wrong += slot < 0 || slot >= st.n_slots || std::memcmp(h, s[v].data() + (size_t) ((slot * NK + q) * ps + c % ps) * (size_t) HDIM, (size_t) HDIM * 2) != 0;
        }
        size_t marks = 0;
        for (int v = 0; v < 2; ++v) for (uint16_t x : s[v]) marks += x == kMark;
        const size_t want_marks = (size_t) (2 * slot_vals - (to - from) * 2 * NK * HDIM);
        return wrong + (marks < want_marks ? want_marks - marks : 0);
    };
    struct Err { double k = 0, v = 0; };
    const auto error = [&](const std::vector<uint16_t>& got, const std::vector<double>& want) {   // root mean square over the reference's
        Err e;
        for (int p = 0; p < 2; ++p) {
            double d = 0, s = 0;
            for (int64_t i = p * KV; i < (p + 1) * KV; ++i) { const double x = half(got[(size_t) i]) - want[(size_t) i]; d += x * x; s += want[(size_t) i] * want[(size_t) i]; }
            (p ? e.v : e.k) = std::sqrt(d / s);
        }
        return e;
    };
    const auto chunk = [&](int64_t n, int64_t cell0, int64_t prompt) {
        if (cell0 + n > kCells || n > kMaxRows) { std::printf("a case out of range\nFAILED\n"); std::_Exit(1); }
        mtp.set_prompt_len(prompt);
        const int64_t r0 = std::max<int64_t>(0, mtp.first_needed() - cell0);
        std::vector<int64_t> pick;   // the rows compared: the ends and some between
        for (int64_t t : {r0, r0 + 1, n - 1, n - 2}) if (t >= r0 && t < n) pick.push_back(t);
        while (pick.size() < 24) pick.push_back(r0 + (int64_t) (rng() % (uint64_t) (n - r0)));
        std::vector<std::vector<double>> want(pick.size());
        {
            std::vector<std::thread> th;
            for (int w = 0; w < 4; ++w) th.emplace_back([&, w] { for (size_t i = (size_t) w; i < pick.size(); i += 4) want[i] = reference(pick[i], cell0 + pick[i], next[(size_t) pick[i]]); });
            for (auto& t : th) t.join();
        }
        double ms[2]; Err worst[2], mean[2]; size_t strays[2]; bool failed = false;
        for (int now = 0; now < 2; ++now) {
            for (int rep = 0; rep < 2; ++rep) {   // (the second run is timed: the first captures graphs and loads code)
                clear();
                const auto t0 = std::chrono::steady_clock::now();
                const char* why = nullptr;
                const bool ok = now ? pf.draft_kv(mtp, d_rows, next.data(), n, cell0, err, &why) : mtp.prefill(d_rows, next.data(), n, cell0, err);
                ms[now] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (!ok) { std::printf("n %lld: %s: %s\n", (long long) n, now ? "draft_kv declined" : "prefill failed", why ? why : err.c_str()); failed = true; break; }
            }
            ck(cudaDeviceSynchronize(), "the pass");
            if (failed) break;
            // (the drafter's own pass starts at a whole group: up to max_t - 1 cells more than needed)
            strays[now] = now || r0 == 0 ? stray(cell0 + r0, cell0 + n) : 0;
            for (size_t i = 0; i < pick.size(); ++i) {
                const Err e = error(read(cell0 + pick[i]), want[i]);
                worst[now].k = std::max(worst[now].k, e.k); worst[now].v = std::max(worst[now].v, e.v);
                mean[now].k += e.k / (double) pick.size(); mean[now].v += e.v / (double) pick.size();
            }
        }
        if (failed) { ++bad; return; }
        const bool ok = strays[0] == 0 && strays[1] == 0 && mean[1].k <= mean[0].k && mean[1].v <= mean[0].v && worst[1].k < 0.02 && worst[1].v < 0.02;
        bad += !ok;
        std::printf("n %lld at cell %lld, first row %lld: error of K %.2e -> %.2e (worst %.2e -> %.2e), of V %.2e -> %.2e (worst %.2e -> %.2e), values out of place %zu / %zu, %.1f -> %.1f ms%s\n",
                    (long long) n, (long long) cell0, (long long) r0, mean[0].k, mean[1].k, worst[0].k, worst[1].k, mean[0].v, mean[1].v, worst[0].v, worst[1].v, strays[0], strays[1], ms[0], ms[1], ok ? "" : "   FAILED");
        std::fflush(stdout);
    };
    chunk(64, 0, 64);           // the smallest batch first
    chunk(65, 3, 68);
    chunk(380, 50001, 50381);   // a follow-up's rows
    chunk(1000, 32760, 33760);  // over the ring's end
    chunk(8192, 0, 30000);
    chunk(8192, 24576, 60000);  // the first rows lie before the drafter's window
    chunk(8192, 57344, 65536);  // to the context's end
    {   // the control: a row's K/V against the reference of another next token, and at another cell
        const auto got = read(57344 + 5);
        const Err t = error(got, reference(5, 57344 + 5, next[5] ^ 1)), c = error(got, reference(5, 57344 + 6, next[5]));
        std::printf("control: with another token K %.2e V %.2e, one cell further K %.2e\n", t.k, t.v, c.k);
        if (t.k < 0.02 || t.v < 0.02 || c.k < 0.02) { std::printf("the control was not seen\n"); ++bad; }
    }
    {   // fewer rows than a batch, cells the window reaches: declined, the drafter's own pass runs
        const char* why = nullptr;
        if (pf.draft_kv(mtp, d_rows, next.data(), 40, 65000, err, &why) || !err.empty()) { std::printf("40 rows were not declined\n"); ++bad; }
    }
    std::printf("draft_kv_parity: %s\n", bad == 0 ? "ok" : "FAILED");
    std::fflush(stdout);
    std::_Exit(bad != 0);   // (nothing here is owned the way the engine's destructors expect)
}
