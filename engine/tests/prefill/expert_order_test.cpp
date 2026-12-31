// The staged prompt walk launches a layer's cached experts first and the streamed ones behind them in small groups (staged_copies.hpp).
// Every token must get the same down rows, bit for bit, as from the experts in id order in one launch.  One card, no model:
// 48 random Q8_0 experts (160 MB of VRAM), random routes.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <utility>
#include <vector>
#include <cuda_runtime.h>
#include "strata/prefill/moe_fused_iq.hpp"

namespace fused = strata::prefill::fused;

namespace {
constexpr int64_t N = 2048, FF = 512, K = 8, E = 48, kMaxT = 2048;
constexpr int64_t kGuRow = N / 32 * 34, kDRow = FF / 32 * 34, kUp = FF * kGuRow, kDown = 2 * FF * kGuRow, kBlob = kDown + N * kDRow;
constexpr int64_t kStep = (kBlob + 4095) / 4096 * 4096;

template <class T> struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) { if (cudaMalloc((void**) &p, count * sizeof(T)) != cudaSuccess) { std::printf("no VRAM\n"); std::exit(1); } }
    ~Dev() { (void) cudaFree(p); }
    void up(const std::vector<T>& v) const { if (v.size() > n || cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) std::exit(1); }
};
void need(bool ok, const char* what) { if (!ok) { std::printf("%s: %s\n", what, cudaGetErrorString(cudaGetLastError())); std::exit(1); } }
}  // namespace

int main() {
    static_assert(kBlob == 3342336);
    if (!fused::native_supported(8, 8)) { std::printf("Q8_0 experts are not on the fused kernels here (STRATA_PF_FUSED=1)\n"); return 77; }
    std::mt19937_64 rng(11);
    const int64_t kRows = kMaxT * K;
    constexpr size_t kPad = 4096;   // behind the tables, the tokens' int8 rows and H: no launch may write past the sizes the prompt path takes for them
    Dev<uint8_t> blobs((size_t) (E * kStep)), tables(fused::group_bytes(kRows, (int) E) + kPad), xa(fused::act_bytes(kMaxT, N) + kPad), ha(fused::act_bytes(kRows, FF) + kPad);
    size_t past = 0;
    Dev<float> x((size_t) (kMaxT * N)), dm((size_t) (kRows * N));
    Dev<int32_t> bounds((size_t) E + 1), src((size_t) kRows);
    {
        std::vector<uint8_t> b((size_t) (E * kStep));
        for (size_t i = 0; i + 8 <= b.size(); i += 8) { const uint64_t v = rng(); std::memcpy(b.data() + i, &v, 8); }
        for (int64_t e = 0; e < E; ++e)
            for (int64_t o = 0; o < kBlob; o += 34) {   // each block's scale: FP16 2^-9 .. 2^-5
                const uint16_t d = (uint16_t) ((6 + rng() % 4) << 10 | (rng() & 1023));
                std::memcpy(b.data() + e * kStep + o, &d, 2);
            }
        blobs.up(b);
        std::vector<float> v((size_t) (kMaxT * N));
        std::normal_distribution<float> g(0.0f, 1.0f);
        for (float& f : v) f = g(rng);
        x.up(v);
    }
    cudaStream_t s = nullptr;
    need(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess, "stream");
    const fused::NativeGeom geom{8, 8, (size_t) kGuRow, (size_t) kDRow, (size_t) kUp, (size_t) kDown};

    std::vector<float> host((size_t) (kRows * N));
    // The experts in `order`, the first `here` in launches of up to 128, the others in groups of 16.  `swap`: two experts' weights trade places
    // (a control).  Returns each (token, k) pair's row; `us`: the launches' time.
    auto run = [&](int64_t T, const std::vector<int32_t>& ids, const std::vector<int32_t>& order, size_t here, bool swap, double& us) {
        std::vector<int32_t> off((size_t) E, 0), cnt((size_t) E, 0), bnd(1, 0), sr((size_t) (T * K)), slot((size_t) (T * K));
        for (int32_t e : ids) ++cnt[(size_t) e];
        for (int32_t e : order) { off[(size_t) e] = bnd.back(); bnd.push_back(bnd.back() + cnt[(size_t) e]); }
        need(bnd.back() == T * K && order.size() <= (size_t) E && T * K <= kRows, "the rows do not fit");
        for (int64_t i = 0; i < T * K; ++i) { const int32_t r = off[(size_t) ids[(size_t) i]]++; slot[(size_t) i] = r; sr[(size_t) r] = (int32_t) (i / K); }
        for (int32_t r : sr) need(r >= 0 && r < T, "a row names no token");
        bounds.up(bnd);
        src.up(sr);
        const std::pair<uint8_t*, size_t> ends[3] = {{tables.p, fused::group_bytes(T * K, (int) order.size())}, {xa.p, fused::act_bytes(T, N)}, {ha.p, fused::act_bytes(T * K, FF)}};
        for (const auto& [p, n] : ends) need(cudaMemset(p + n, 0xA5, kPad) == cudaSuccess, "pad");
        need(cudaMemset(dm.p, 0xFF, (size_t) (T * K * N) * 4) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess, "clear");
        const auto t0 = std::chrono::steady_clock::now();
        fused::quantize_act_native(x.p, T, N, xa.p, s);
        fused::group_bounds(bounds.p, (int) order.size(), tables.p, s);
        for (size_t j = 0; j < order.size();) {
            const size_t n = j < here ? std::min<size_t>((size_t) fused::kMaxBatch, here - j) : std::min<size_t>(16, order.size() - j);
            fused::Batch b;
            b.e0 = (int) j;
            b.e1 = (int) (j + n);
            for (size_t i = 0; i < n; ++i) b.blob[i] = blobs.p + (int64_t) order[j + i] * kStep;
            if (swap && j == 0 && n > 1) std::swap(b.blob[0], b.blob[1]);
            fused::experts_native(b, geom, (int) order.size(), T * K, tables.p, xa.p, src.p, ha.p, dm.p, s);
            j += n;
        }
        need(cudaStreamSynchronize(s) == cudaSuccess, "launch");
        us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        need(cudaMemcpy(host.data(), dm.p, (size_t) (T * K * N) * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "read back");
        for (const auto& [p, n] : ends) {
            uint8_t pad[kPad];
            need(cudaMemcpy(pad, p + n, kPad, cudaMemcpyDeviceToHost) == cudaSuccess, "read the pad");
            for (uint8_t v : pad) past += v != 0xA5;
        }
        std::vector<float> out((size_t) (T * K * N));
        for (int64_t i = 0; i < T * K; ++i) std::memcpy(out.data() + i * N, host.data() + (int64_t) slot[(size_t) i] * N, (size_t) N * 4);
        return out;
    };
    int bad = 0, checks = 0;
    for (const int64_t T : {(int64_t) 1, (int64_t) 5, (int64_t) 63, (int64_t) 64, (int64_t) 65, (int64_t) 300, (int64_t) 1000, kMaxT}) {
        std::vector<int32_t> ids((size_t) (T * K)), all((size_t) E), routed;
        for (int64_t e = 0; e < E; ++e) all[(size_t) e] = (int32_t) e;
        for (int64_t t = 0; t < T; ++t) {
            std::shuffle(all.begin(), all.end(), rng);
            std::copy(all.begin(), all.begin() + K, ids.begin() + t * K);
        }
        for (int32_t e = 0; e < E; ++e) if (std::find(ids.begin(), ids.end(), e) != ids.end()) routed.push_back(e);
        double t_old = 0, t_new = 0, t_ctl = 0;
        const std::vector<float> want = run(T, ids, routed, routed.size(), false, t_old);
        size_t odd = 0;
        for (float f : want) odd += !(f == f) || f > 1e9f || f < -1e9f;
        for (int r = 0; r < 4; ++r) {
            std::vector<int32_t> order = routed;
            std::shuffle(order.begin(), order.end(), rng);
            const size_t here = r == 0 ? 0 : r == 1 ? order.size() : rng() % (order.size() + 1);
            const std::vector<float> got = run(T, ids, order, here, false, t_new);
            const bool same = std::memcmp(got.data(), want.data(), got.size() * 4) == 0;
            ++checks;
            bad += !same;
        }
        const std::vector<float> ctl = run(T, ids, routed, routed.size(), true, t_ctl);
        const bool told = std::memcmp(ctl.data(), want.data(), ctl.size() * 4) != 0;
        if (!told || odd != 0) ++bad;
        std::printf("T %5lld: %2zu experts, id order %6.0f us, another order in groups %6.0f us, control %s, %zu odd values\n", (long long) T, routed.size(), t_old,
                    t_new, told ? "differs" : "DOES NOT DIFFER", odd);
    }
    bad += past != 0;
    std::printf("%s: %d orders, %d bad, %zu bytes written past the buffers\n", bad == 0 ? "PASS" : "FAIL", checks, bad, past);
    return bad == 0 ? 0 : 1;
}
