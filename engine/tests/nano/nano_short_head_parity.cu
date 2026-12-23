// tests/nano/nano_short_head_parity.cu - nano_bits_parity's part "shorthead": the drafter's head over the rows below an id and a list of ids
// (nano_planes_upper_short, nano_planes_short_pick) against the whole one (nano_planes_upper, argmax_rows, row_top_prob_split).
//   bits:  the listed rows' logits, bit for bit; nothing written behind the count; an id without a row gives -infinity
//   pick:  the whole head's token wherever it is listed, else the best listed one (host); equal rows: the lower id
//   prob:  the softmax over the listed rows (host, double); how far it lies above the whole head's, and what that does to --spec-min-p
//   graph: one captured graph, another count on the card for each launch
//   time:  both ways, medians, the variants in turn
// The rows are made up on the card: Q8_0 of the real shape, about 1 GiB with the outputs.  Random rows spread the probability of the
// unlikely tokens evenly over all ids, so the listed rows miss far more of it here than on text.
#include "nano_kernels.cuh"
#include "nano_pass2.hpp"
#include "nano_planes.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/nano/act16.hpp"

using namespace strata::nano::nk;
namespace sk = strata::kernels;

namespace {
constexpr int K = 3072, N = 262144, kFirst = 32768, kMaxList = 32768;

// ---- the made-up rows: value j of block b of row r, and the block's fp16 scale (2^-11 .. 1.5 * 2^-11)
__host__ __device__ inline uint32_t sh_mix(uint32_t h) { h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; return h ^ (h >> 16); }
__host__ __device__ inline int sh_source(int r) { return r == 40000 || r == 50000 || r == 200001 ? 5 : r; }   // rows equal to row 5
__host__ __device__ inline uint32_t sh_block(int r, int b) { return sh_mix((uint32_t) sh_source(r) * 97u + (uint32_t) b + 1u); }
__host__ __device__ inline uint16_t sh_scale(uint32_t h) { return (uint16_t) (0x1000u + h % 0x200u); }
__host__ __device__ inline int sh_value(uint32_t h, int j) {
    const uint32_t u = sh_mix(h + 2u * (uint32_t) (j >> 2) + 1u), v = sh_mix(h + 2u * (uint32_t) (j >> 2) + 2u);
    return ((int) (int8_t) (u >> (8 * (j & 3))) + (int) (int8_t) (v >> (8 * (j & 3)))) / 2;
}
__global__ void k_sh_rows(uint8_t* __restrict__ q, int row0, int rows) {
    if ((int) blockIdx.x >= rows) return;
    for (int b = threadIdx.x; b < K / 32; b += blockDim.x) {
        const uint32_t h = sh_block(row0 + (int) blockIdx.x, b);
        uint8_t* p = q + ((size_t) blockIdx.x * (K / 32) + b) * 34;
        *reinterpret_cast<uint16_t*>(p) = sh_scale(h);
        for (int j = 0; j < 32; ++j) p[2 + j] = (uint8_t) (int8_t) sh_value(h, j);
    }
}

struct Pick { int32_t id; float p; };
struct Config { int n_rows, first, max_list, count; };
bool same_float(float a, float b) { return std::memcmp(&a, &b, 4) == 0 || (std::isnan(a) && std::isnan(b)); }
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

struct Head {
    nano_pass2::Rig g;
    cudaStream_t st = g.st;
    int bad = 0;
    uint8_t* W = nullptr;
    void *act = nullptr, *amax = nullptr, *top = nullptr;
    float *full = nullptr, *part = nullptr, *pf = nullptr, *ps = nullptr;
    int32_t *idf = nullptr, *ids = nullptr, *list = nullptr, *count = nullptr;
    std::vector<int32_t> ids_h;   // the list: ids of 32,768 and up in no order

    void ok(bool b, const char* what) { if (!b) { ++bad; std::printf("shorthead: %s\n", what); } }
    template <class T> std::vector<T> read(const T* d, size_t n) { std::vector<T> h(n); CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
    void set_count(int c) { CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(count, &c, 4, cudaMemcpyHostToDevice)); }

    void whole(const uint16_t* A, bool ready) {
        ok(nano_planes_upper(W, A, full, K, N, 1, act, st, ready), "the whole head refused");
        sk::argmax_rows(full, 1, N, amax, idf, st);
        sk::row_top_prob_split(full, 1, N, idf, pf, top, st);
    }
    void some(const uint16_t* A, const Config& c, bool ready) {
        ok(nano_planes_upper_short(W, A, part, K, c.n_rows, c.first, list, count, c.max_list, act, st, ready), "the short head refused");
        ok(nano_planes_short_pick(part, c.first, list, count, c.max_list, ids, ps, st), "the short head's pick refused");
    }
    Pick got(const int32_t* id, const float* p) { return {read(id, 1)[0], read(p, 1)[0]}; }

    // noise and `gain` of row r's direction
    std::vector<uint16_t> towards(int r, float gain) {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> v((size_t) K);
        double n2 = 0;
        for (int k = 0; k < K; ++k) {
            const uint32_t h = sh_block(r, k / 32);
            v[(size_t) k] = strata::nano::half_to_float(sh_scale(h)) * (float) sh_value(h, k % 32);
            n2 += (double) v[(size_t) k] * v[(size_t) k];
        }
        const float c = gain / (float) std::sqrt(n2 / K);
        std::vector<uint16_t> a((size_t) K);
        for (int k = 0; k < K; ++k) a[(size_t) k] = strata::nano::float_to_half(nd(g.rng) + c * v[(size_t) k]);
        return a;
    }

    void make() {
        W = static_cast<uint8_t*>(g.alloc((size_t) N * (K / 32) * 34));
        act = g.alloc(nano_planes_act_bytes(1));
        amax = g.alloc(sk::argmax_rows_scratch_bytes(1));
        top = g.alloc(std::max<uint64_t>(sk::row_top_prob_scratch_bytes(1), 16));
        full = static_cast<float*>(g.alloc((size_t) N * 4));
        part = static_cast<float*>(g.alloc((size_t) nano_planes_short_slots(N, 0) * 4));
        pf = static_cast<float*>(g.alloc(16)); ps = static_cast<float*>(g.alloc(16));
        idf = static_cast<int32_t*>(g.alloc(16)); ids = static_cast<int32_t*>(g.alloc(16)); count = static_cast<int32_t*>(g.alloc(16));
        constexpr int kStep = 8192;
        void* q;
        CK(cudaMalloc(&q, (size_t) kStep * (K / 32) * 34));
        for (int r = 0; r < N; r += kStep) {
            k_sh_rows<<<kStep, 128, 0, st>>>(static_cast<uint8_t*>(q), r, kStep);
            ok(nano_planes_make(q, W, K, N, r, kStep, st), "nano_planes_make refused");
        }
        CK(cudaStreamSynchronize(st)); CK(cudaFree(q));
        std::vector<int32_t> all;
        for (int r = kFirst; r < N; ++r) if (r != 40000 && r != 50000 && r != 200001 && r != N - 1 && r != 150001 && r != 150002) all.push_back(r);
        std::shuffle(all.begin(), all.end(), g.rng);
        ids_h.assign(all.begin(), all.begin() + kMaxList);
        ids_h[3] = N - 1; ids_h[7] = 50000; ids_h[40] = 40000; ids_h[60] = 150001;   // equal rows: the higher id first.  150002 and 200001 are in no list
        list = g.up(ids_h);
        CK(cudaStreamSynchronize(st));
    }

    // one activation row, one configuration; the whole head has just run on A
    void check(const char* what, const uint16_t* A, const Config& c, const std::vector<float>& f, Pick wf, bool ready, bool print) {
        const int listed = std::min(std::max(c.count, 0), c.max_list), n = c.first + listed, room = nano_planes_short_slots(c.first, c.max_list);
        set_count(c.count);
        CK(cudaMemsetAsync(part, 0xAB, (size_t) room * 4, st));
        some(A, c, ready);
        const Pick s = got(ids, ps);
        const auto o = read(part, (size_t) room);
        const float inf = std::numeric_limits<float>::infinity();
        auto id_of = [&](int slot) { return slot < c.first ? slot : ids_h[(size_t) (slot - c.first)]; };
        size_t wrong = 0, behind = 0;
        float m = -inf;
        int best = 0;
        bool has = false, nan = false;
        for (int i = 0; i < n; ++i) {
            const int id = id_of(i);
            const float want = id < c.n_rows ? f[(size_t) id] : -inf;
            wrong += !same_float(o[(size_t) i], want);
            has |= id == wf.id && id < c.n_rows;
            nan |= std::isnan(want);
            if (want > m || (want == m && m > -inf && id < best)) { m = want; best = id; }
        }
        for (int i = n; i < room; ++i) { uint32_t u; std::memcpy(&u, &o[(size_t) i], 4); behind += u != 0xABABABABu; }
        double sum = 0, all = 0;
        if (!nan && n > 0) {
            for (int i = 0; i < n; ++i) if (id_of(i) < c.n_rows) sum += std::exp((double) f[(size_t) id_of(i)] - m);
            for (int i = 0; i < c.n_rows; ++i) all += std::exp((double) f[(size_t) i] - m);
        }
        const bool p_ok = n == 0 ? s.p == 0.0f : nan ? !(s.p == s.p) : std::fabs(s.p * sum - 1.0) < 2e-5;
        const bool same_pick = !has || c.n_rows != N || nan || s.id == wf.id;
        const bool above = !has || c.n_rows != N || nan || (double) s.p >= (double) wf.p * (1.0 - 2e-5);
        if (wrong != 0 || behind != 0 || s.id != best || !p_ok || !same_pick || !above) {
            ++bad;
            std::printf("shorthead %s, rows below %d + %d (room %d) of %d: DIFFERENT: %zu logits, %zu slots behind the count written, id %d (host %d, whole head %d), p %.6f (host %.6f)\n",
                        what, c.first, listed, c.max_list, c.n_rows, wrong, behind, s.id, best, wf.id, s.p, sum > 0 ? 1.0 / sum : 0.0);
        } else if (print)
            std::printf("shorthead %-28s below %d + %5d: %d logits the same bits; whole head: id %6d p %.4f; short: id %6d p %.4f; %.1f %% of the probability is not listed\n",
                        what, c.first, listed, n, wf.id, wf.p, s.id, s.p, all > 0 ? 100.0 * (1.0 - sum / all) : 0.0);
    }

    void cases() {
        std::vector<std::pair<const char*, std::vector<uint16_t>>> acts;
        acts.emplace_back("noise", towards(0, 0.0f));
        acts.emplace_back("a fixed row", towards(1234, 0.15f));
        acts.emplace_back("a listed row", towards(150001, 0.15f));
        acts.emplace_back("a listed row, clear", towards(150001, 0.25f));
        acts.emplace_back("the last row", towards(N - 1, 0.2f));
        acts.emplace_back("a row not listed", towards(150002, 0.2f));
        acts.emplace_back("four equal rows", towards(5, 0.2f));
        acts.emplace_back("zeros", std::vector<uint16_t>((size_t) K, 0));
        { auto a = towards(1234, 0.2f); a[1717] = 0x7E00; acts.emplace_back("a NaN", a); }
        const Config cs[] = {{N, kFirst, 16384, 16384}, {N, kFirst, kMaxList, 4096}, {N, kFirst, kMaxList, kMaxList}, {N, kFirst, kMaxList, 0}, {N, kFirst, 16384, 12345},
                             {N, 101, 77, 77}, {N, 101, 77, 1000}, {N, 0, 4096, 4096}, {N, 0, 41, 41}, {N, 0, 64, -5}, {N, N, 0, 0}, {60001, kFirst, 4096, 4095}};
        int n = 0;
        for (const auto& a : acts) {
            const uint16_t* A = g.up(a.second);
            whole(A, false);
            const auto f = read(full, (size_t) N);
            const Pick wf = got(idf, pf);
            for (const Config& c : cs) { check(a.first, A, c, f, wf, (n & 1) != 0, &c == cs); ++n; }
        }
        std::printf("shorthead: %d cases\n", n); std::fflush(stdout);
    }

    // the count on the card changes between the launches of one graph
    void graph() {
        const uint16_t* A = g.up(towards(150001, 0.15f));
        const Config c{N, kFirst, kMaxList, 0};
        cudaGraph_t gr;
        cudaGraphExec_t ex;
        CK(cudaStreamSynchronize(st));
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal)); some(A, c, false); CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0)); CK(cudaGraphDestroy(gr));
        size_t wrong = 0;
        for (const int k : {16384, 60, 61, 0, kMaxList, 4097}) {
            const size_t n = (size_t) (kFirst + k);
            set_count(k);
            some(A, c, false);
            const Pick e = got(ids, ps);
            const auto le = read(part, n);
            CK(cudaMemsetAsync(part, 0xAB, (size_t) nano_planes_short_slots(kFirst, kMaxList) * 4, st)); CK(cudaMemsetAsync(ids, 0xAB, 4, st)); CK(cudaMemsetAsync(ps, 0xAB, 4, st));
            CK(cudaGraphLaunch(ex, st));
            const Pick h = got(ids, ps);
            wrong += e.id != h.id || !same_float(e.p, h.p) || std::memcmp(le.data(), read(part, n).data(), n * 4) != 0;
        }
        CK(cudaGraphExecDestroy(ex));
        bad += wrong != 0;
        std::printf("shorthead graph: 6 counts, %zu launches differ from the ones without a graph\n", wrong);
    }

    // how the missing rows move the probability
    void probability() {
        const int R = 96;
        const float at[2] = {0.4f, 0.5f};
        for (const int k : {4096, 16384, kMaxList}) {
            const Config c{N, kFirst, kMaxList, k};
            int same = 0, over[2] = {}, flip[2] = {};
            double d = 0, worst = 0;
            set_count(k);
            for (int i = 0; i < R; ++i) {
                const int r = i & 1 ? ids_h[g.rng() % 4096] : (int) (g.rng() % kFirst);
                const uint16_t* A = g.up(towards(r, 0.11f + 0.08f * (float) i / R));
                whole(A, false); some(A, c, true);
                const Pick w = got(idf, pf), s = got(ids, ps);
                same += w.id == s.id;
                if (w.id == s.id) { d += s.p - w.p; worst = std::max(worst, (double) s.p - w.p); }
                for (int j = 0; j < 2; ++j) { over[j] += w.p >= at[j]; flip[j] += (w.p >= at[j]) != (s.p >= at[j]); }
            }
            std::printf("shorthead probability, below %d + %5d, %d made-up rows: the same token in %d; there p is %.3f higher on average, %.3f at most; p >= 0.4 in %d (other side in %d), p >= 0.5 in %d (other side in %d)\n",
                        kFirst, k, R, same, same ? d / same : 0.0, worst, over[0], flip[0], over[1], flip[1]);
        }
    }

    void times() {
        struct V { const char* what; std::function<void()> go; std::vector<double> t; };
        const uint16_t* A = g.up(towards(150001, 0.2f));
        whole(A, false);   // the activations stay in `act`: as behind the block, no launch for them below
        int32_t* counts[3];
        const int ks[3] = {4096, 16384, kMaxList};
        for (int i = 0; i < 3; ++i) counts[i] = g.up(std::vector<int32_t>{ks[i]});
        std::vector<V> v;
        v.push_back({"whole head + argmax + probability", [&] { whole(A, true); }, {}});
        v.push_back({"  the head alone", [&] { ok(nano_planes_upper(W, A, full, K, N, 1, act, st, true), "the whole head refused"); }, {}});
        const char* nm[3][2] = {{"below 32768 +  4096, with the pick", "  the rows alone"}, {"below 32768 + 16384, with the pick", "  the rows alone"}, {"below 32768 + 32768, with the pick", "  the rows alone"}};
        for (int i = 0; i < 3; ++i) {   // the graph has room for the longest list in all three
            const int32_t* c = counts[i];
            auto rows = [this, A, c] { ok(nano_planes_upper_short(W, A, part, K, N, kFirst, list, c, kMaxList, act, st, true), "the short head refused"); };
            v.push_back({nm[i][0], [this, rows, c] { rows(); ok(nano_planes_short_pick(part, kFirst, list, c, kMaxList, ids, ps, st), "the short head's pick refused"); }, {}});
            v.push_back({nm[i][1], rows, {}});
        }
        constexpr int kRounds = 41, kRow = 16;
        for (int r = -2; r < kRounds; ++r) for (V& x : v) {
            CK(cudaStreamSynchronize(st));
            const auto t = std::chrono::steady_clock::now();
            for (int i = 0; i < kRow; ++i) x.go();
            CK(cudaStreamSynchronize(st));
            if (r >= 0) x.t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / kRow);
        }
        const double w = median(v[0].t);
        for (V& x : v) std::printf("shorthead time %-36s median %6.1f us, best %6.1f us%s\n", x.what, median(x.t), *std::min_element(x.t.begin(), x.t.end()), &x == &v[0] ? "" : x.what[0] == ' ' ? "" : (" (" + std::to_string((int) std::lround(w - median(x.t))) + " us less)").c_str());
    }
};
}  // namespace

int nano_short_head_parity() {
    const auto t0 = std::chrono::steady_clock::now();
    const bool f16 = strata::nano::g_act_f16;
    strata::nano::g_act_f16 = true;   // fp16 rows, as the engine runs
    int bad;
    {
        Head h;
        h.make();
        h.cases();
        h.graph();
        h.probability();
        h.times();
        bad = h.bad;
    }
    strata::nano::g_act_f16 = f16;
    std::printf("shorthead: %s, %.1f s\n", bad ? "FAILED" : "ok", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return bad;
}
