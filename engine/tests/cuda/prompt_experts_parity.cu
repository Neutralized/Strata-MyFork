// tests/cuda/prompt_experts_parity.cu - the Q8_0 experts of a prompt chunk on real weights, as the prompt path launches them on gfx12: the error
// of 8-bit activations (experts_native) and of 16-bit ones (q8_experts) against double precision, and the milliseconds of a layer.
//
//   prompt_experts_parity <model.gguf> <layer> <tokens> [tokens ..]        one layer, chunks of so many tokens, smallest first
//
// Up to 512 tokens q8_experts_blobs (F32 activations, for few rows an expert) runs beside them.
// The routing tables are made on the card: they are copied back and checked before a kernel reads them, and every address range is checked
// against its buffer before a launch.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/q8_experts.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/moe_fused_q8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;
namespace fused = strata::prefill::fused;

namespace {
constexpr auto G = strata::core::kCompiledGeometry;
constexpr int N = (int) G.n_embd, F = (int) G.n_ff, K = (int) G.n_expert_used, NX = (int) G.n_expert;
cudaStream_t s;
int g_fail = 0;

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("HIP error line %d: %s: %s\n", __LINE__, #x, cudaGetErrorString(e_)); std::exit(2); } } while (0)
void stop(const char* why) { std::printf("not launched: %s\n", why); std::exit(3); }

struct Buf { uint8_t* p = nullptr; size_t n = 0; };   // 256 bytes behind it must stay 0xff
Buf make(size_t n) {
    Buf b;
    b.n = (n + 255) / 256 * 256;
    CK(cudaMalloc((void**) &b.p, b.n + 256));
    CK(cudaMemset(b.p + b.n, 0xff, 256));
    CK(cudaStreamSynchronize(nullptr));
    return b;
}
void drop(Buf& b) { if (b.p) CK(cudaFree(b.p)); b = {}; }
template <typename T> std::vector<T> down(const void* p, size_t n) { CK(cudaStreamSynchronize(s)); std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
bool guard(const Buf& b) { const auto v = down<uint8_t>(b.p + b.n, 256); return std::all_of(v.begin(), v.end(), [](uint8_t c) { return c == 0xff; }); }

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
std::vector<double> exact(const uint8_t* blob, const k::NativeExpertLayout& L, const float* xf) {   // one row through one expert
    std::vector<double> x(xf, xf + N), h(F), y(N);
    for (int r = 0; r < F; ++r) {
        const double g = dot_d(blob + r * L.gu_row, x.data(), N), u = dot_d(blob + L.up_off + r * L.gu_row, x.data(), N);
        h[r] = g / (1 + std::exp(-g)) * u;
    }
    for (int r = 0; r < N; ++r) y[r] = dot_d(blob + L.down_off + r * L.d_row, h.data(), F);
    return y;
}
double rel(const float* o, const std::vector<double>& ref) {
    double a = 0, b = 0;
    for (int i = 0; i < N; ++i) { a += (o[i] - ref[i]) * (o[i] - ref[i]); b += ref[i] * ref[i]; }
    return std::sqrt(a / b);
}

void run(const std::vector<uint8_t>& hb, const Buf& blobs, const k::NativeExpertLayout& L, int T) {
    std::mt19937 rng(1000 + T);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int64_t n = (int64_t) T * K;
    // activations with a few very large dimensions; a routing in which some experts get many rows and some few
    std::vector<float> hx((size_t) T * N);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < N; ++i) hx[(size_t) t * N + i] = nd(rng) * (i % 401 == 7 ? 30.f : i % 97 == 3 ? 6.f : 1.f);
    std::vector<double> weight(NX);
    for (auto& w : weight) w = std::exp(0.8 * nd(rng));
    std::vector<int32_t> ids;
    for (int t = 0; t < T; ++t) {   // K different experts a token, by weight
        std::vector<std::pair<double, int>> key(NX);
        for (int e = 0; e < NX; ++e) key[e] = {-std::log((rng() + 1.0) / 4294967297.0) / weight[e], e};
        std::partial_sort(key.begin(), key.begin() + K, key.end());
        for (int i = 0; i < K; ++i) ids.push_back(key[i].second);
    }
    Buf x = make(hx.size() * 4), id = make(ids.size() * 4), tab = make(fused::group_bytes(n, NX)), slot = make(n * 4), src = make(n * 4);
    CK(cudaMemcpy(x.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(id.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    // 1. the tables (group; a short chunk's from the experts' row bounds, as the engine makes them), then everything a kernel takes from them on the CPU: cnt | off | fill | ts, the tiles {expert, first row}
    fused::group((const int32_t*) id.p, n, K, NX, tab.p, (int32_t*) slot.p, (int32_t*) src.p, s);
    Buf wide = make(tab.n), bounds = make((NX + 1) * 4);
    const bool staged = T < 3072;
    CK(cudaMemcpyAsync(bounds.p, tab.p + NX * 4, bounds.n, cudaMemcpyDeviceToDevice, s));
    const auto hs = down<int32_t>(src.p, n), hslot = down<int32_t>(slot.p, n);
    std::vector<int32_t> t32;
    int n_tiles[2];
    for (int w = 0; w < 2; ++w) {   // 64 rows a tile, and the wide tiles of q8_tiles
        const int R = w ? fused::kQ8TileRows : fused::kTileRows;
        if (w) {
            if (staged) fused::group_bounds((const int32_t*) bounds.p, NX, wide.p, s);
            else CK(cudaMemcpyAsync(wide.p, tab.p, tab.n, cudaMemcpyDeviceToDevice, s));
            fused::q8_tiles(wide.p, NX, s);
        }
        t32 = down<int32_t>(w ? wide.p : tab.p, tab.n / 4);
        const int32_t *off = t32.data() + NX, *ts = t32.data() + 3 * NX + 1, *tiles = t32.data() + ((size_t) (4 * NX + 2) * 4 + 15) / 16 * 4;
        const int64_t room = (int64_t) (fused::group_bytes(n, NX) - ((size_t) (4 * NX + 2) * 4 + 15) / 16 * 16) / 8;
        if (off[0] != 0 || off[NX] != n || ts[0] != 0 || ts[NX] > room) stop("the tables' ends");
        for (int e = 0; e < NX; ++e) {
            if (off[e + 1] < off[e] || ts[e + 1] - ts[e] != (off[e + 1] - off[e] + R - 1) / R) stop("an expert's rows");
            for (int t = ts[e]; t < ts[e + 1]; ++t) if (tiles[2 * t] != e || tiles[2 * t + 1] != off[e] + (t - ts[e]) * R) stop("a tile");
        }
        n_tiles[w] = ts[NX];
    }
    const int32_t* off = t32.data() + NX;
    std::vector<int> expert((size_t) n);
    for (int e = 0; e < NX; ++e) for (int r = off[e]; r < off[e + 1]; ++r) expert[r] = e;
    for (int64_t i = 0; i < n; ++i) if (hs[i] < 0 || hs[i] >= T || hslot[i] < 0 || hslot[i] >= n || hs[hslot[i]] != i / K || expert[hslot[i]] != ids[i]) stop("a row's token");
    if (blobs.n < NX * L.bytes) stop("the weights");

    const fused::NativeGeom ng{L.gu_type, L.d_type, L.gu_row, L.d_row, L.up_off, L.down_off};
    Buf xa = make(std::max(fused::act_bytes(T, N), fused::q8_act_bytes(T, N))), ha = make(std::max(fused::act_bytes(n, F), fused::q8_act_bytes(n, F))),
        dm = make((size_t) n * N * 4);
    const int PER = staged ? 16 : 64;   // experts a launch: a batch of streamed experts of a short chunk, a third of the long chunk's ring
    auto layer = [&](int bits) {
        if (staged) fused::group_bounds((const int32_t*) bounds.p, NX, bits == 8 ? tab.p : wide.p, s);
        if (bits == 8) fused::quantize_act_native((const float*) x.p, T, N, xa.p, s);
        else { fused::q8_quantize_act((const float*) x.p, T, N, xa.p, s); fused::q8_tiles(wide.p, NX, s); }
        for (int e = 0; e < NX; e += PER) {
            fused::Batch b;
            b.e0 = e; b.e1 = std::min(NX, e + PER);
            for (int i = b.e0; i < b.e1; ++i) b.blob[i - b.e0] = blobs.p + (size_t) i * L.bytes;
            if (bits == 8) fused::experts_native(b, ng, NX, n, tab.p, xa.p, (const int32_t*) src.p, ha.p, (float*) dm.p, s);
            else fused::q8_experts(b, ng, NX, n, wide.p, xa.p, (const int32_t*) src.p, ha.p, (float*) dm.p, s);
        }
    };
    // 2. the F32 launches, for few rows an expert
    const bool f32 = T <= 512;
    if (f32 && !k::q8_experts_f32(L)) stop("no F32 launches for these experts");
    Buf h32 = make(f32 ? (size_t) n * F * 4 : 16);
    auto window = [&] {
        for (int e = 0; e < NX; e += PER) {
            const uint8_t* blob[fused::kMaxBatch];
            const int m = std::min(NX - e, PER);
            for (int i = 0; i < m; ++i) blob[i] = blobs.p + (size_t) (e + i) * L.bytes;
            k::q8_experts_blobs(blob, m, (const int32_t*) bounds.p + e, (const int32_t*) src.p, (const float*) x.p, (float*) h32.p, (float*) dm.p, s);
        }
    };
    // 3. the error over rows at the experts' and the tiles' ends and between them
    std::vector<int64_t> rows{0, n - 1};
    for (int i = 0; i < 46; ++i) {
        const int e = (int) (rng() % NX);
        if (off[e] == off[e + 1]) continue;
        const int c = off[e + 1] - off[e];
        rows.push_back(off[e] + (i % 4 == 0 ? 0 : i % 4 == 1 ? c - 1 : i % 4 == 2 ? std::min(c - 1, 63) : (int) (rng() % (unsigned) c)));
    }
    std::vector<std::vector<double>> ref;
    for (int64_t r : rows) ref.push_back(exact(&hb[(size_t) expert[r] * L.bytes], L, &hx[(size_t) hs[r] * N]));
    struct Err { double mean = 0, worst = 0, other = 1e30; };
    auto error = [&](const char* what) {
        Err e;
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto o = down<float>(dm.p + (size_t) rows[i] * N * 4, N);
            const double q = rel(o.data(), ref[i]);
            e.mean += q / rows.size();
            if (!(q <= e.worst)) e.worst = q;
            if (rows.size() > 1 && rows[(i + 1) % rows.size()] != rows[i]) e.other = std::min(e.other, rel(o.data(), ref[(i + 1) % rows.size()]));   // the control: another row's values
        }
        if (!guard(dm) || !guard(ha) || !guard(xa) || !guard(h32)) { ++g_fail; std::printf("  FAIL %s wrote behind a buffer\n", what); }
        if (!(e.other > 0.1)) { ++g_fail; std::printf("  FAIL %s: the control was not seen\n", what); }
        return e;
    };
    auto clear = [&] { CK(cudaMemsetAsync(dm.p, 0x7f, dm.n, s)); CK(cudaStreamSynchronize(s)); };
    struct Arm { const char* name; int bits; double limit; Err e; std::vector<double> ms; };
    std::vector<Arm> arms{{"8 bits", 8, 1, {}, {}}, {"16 bits", 16, 2e-4, {}, {}}};
    if (f32) arms.push_back({"F32 launches", 0, 1e-6, {}, {}});
    auto go = [&](int bits) { if (bits) layer(bits); else window(); };
    for (Arm& a : arms) {
        clear();
        go(a.bits);
        a.e = error(a.name);
        if (!(a.e.worst < a.limit)) { ++g_fail; std::printf("  FAIL %s: error %.2e\n", a.name, a.e.worst); }
    }
    // 4. milliseconds a layer, the arms in turn
    const int reps = T >= 2048 ? 4 : 8;
    for (int round = 0; round < 7; ++round)
        for (Arm& a : arms) {
            go(a.bits);
            CK(cudaStreamSynchronize(s));
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) go(a.bits);
            CK(cudaStreamSynchronize(s));
            a.ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps);
        }
    std::printf("%5d tokens, %.0f rows an expert, %d tiles, %d wide\n", T, (double) n / NX, n_tiles[0], n_tiles[1]);
    for (Arm& a : arms) {
        std::sort(a.ms.begin(), a.ms.end());
        const double m = a.ms[a.ms.size() / 2], base = arms[0].ms[arms[0].ms.size() / 2];
        std::printf("   %-13s error mean %.2e worst %.2e   %8.3f ms a layer (%.3f .. %.3f)  %+6.1f %%\n", a.name, a.e.mean, a.e.worst, m, a.ms.front(), a.ms.back(), (m / base - 1) * 100);
    }
    std::fflush(stdout);
    for (Buf* b : {&x, &id, &tab, &wide, &bounds, &slot, &src, &xa, &ha, &dm, &h32}) drop(*b);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) { std::printf("prompt_experts_parity <model.gguf> <layer> <tokens> ..\n"); return 1; }
    strata::GgufFile f(argv[1]);
    const std::string at = "blk." + std::string(argv[2]) + ".ffn_";
    const auto *g = f.find(at + "gate_exps.weight"), *u = f.find(at + "up_exps.weight"), *d = f.find(at + "down_exps.weight");
    if (!g || !u || !d) { std::printf("no experts at %s\n", at.c_str()); return 1; }
    const k::NativeExpertLayout L = k::native_expert_layout((int) g->type, (int) d->type, N, F);
    if ((int) g->type != 8 || (int) d->type != 8) { std::printf("not Q8_0\n"); return 1; }
    std::vector<uint8_t> hb(NX * L.bytes);
    for (int e = 0; e < NX; ++e) {
        std::memcpy(&hb[e * L.bytes], (const uint8_t*) f.tensor_data(*g) + e * L.up_off, L.up_off);
        std::memcpy(&hb[e * L.bytes + L.up_off], (const uint8_t*) f.tensor_data(*u) + e * L.up_off, L.up_off);
        std::memcpy(&hb[e * L.bytes + L.down_off], (const uint8_t*) f.tensor_data(*d) + e * (L.bytes - L.down_off), L.bytes - L.down_off);
    }
    for (const char* name : {"STRATA_PF_FUSED", "STRATA_PF_FUSED_Q8GU"})   // as the engine sets them (own_only_switches.hpp)
        if (!std::getenv(name)) _putenv_s(name, "1");
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    CK(cudaStreamCreate(&s));
    Buf blobs = make(hb.size());
    CK(cudaMemcpy(blobs.p, hb.data(), hb.size(), cudaMemcpyHostToDevice));
    std::printf("%s, layer %s, %d experts of %zu bytes, Q8_0\n", p.name, argv[2], NX, L.bytes);
    for (int i = 3; i < argc; ++i) { const int T = std::atoi(argv[i]); if (T < 1 || T > 8192) return 1; run(hb, blobs, L, T); }
    std::printf(g_fail ? "FAILED: %d\n" : "0 failures\n", g_fail);
    return g_fail ? 1 : 0;
}
