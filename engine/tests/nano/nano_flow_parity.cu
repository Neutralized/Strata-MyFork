// tests/nano/nano_flow_parity.cu - nano_bits_parity's part "flow": what a prompt computes without parking it in memory first, byte for byte
// against the way it replaces, and the time of both: an FFN's up projection stored activated (F32 rows and a second launch before), weights
// unpacked in slices (whole before), a layer's experts in batches (all their neurons at once before).
#include "nano_pass2.hpp"
#include "nano_kernels.cuh"
#include "strata/core/expert_cache.hpp"
#include "strata/kernels/hip_unsloth_wmma.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/nano_experts.hpp"
#include "strata/nano/act16.hpp"
#include "strata/nano/prompt_experts.hpp"
#include "strata/nano/prompt_layout.hpp"
#include "strata/nano/trunk_format.hpp"
#include "../../src/kernels/cuda/fp8_inputs.cuh"
#include "../../src/prefill/wmma_gemm.h"

using namespace strata::nano;
using namespace strata::nano::nk;
namespace lanes = strata::kernels::lanes;
namespace {
using bf = __nv_bfloat16;
using nano_pass2::Rig;

// the second launch of an up projection before
template <bool FP8>
__global__ void __launch_bounds__(256) k_act_before(const float4* __restrict__ in, uint2* __restrict__ out, int ldo4, int cols4, float act, float inv_act) {
    const int c = (int) (blockIdx.x * 256 + threadIdx.x), r = (int) blockIdx.y;
    if (c >= cols4) return;
    const float4 x = in[(size_t) r * cols4 + c];
    float v[4] = {lanes::clamped_relu2(x.x, act, inv_act), lanes::clamped_relu2(x.y, act, inv_act), lanes::clamped_relu2(x.z, act, inv_act), lanes::clamped_relu2(x.w, act, inv_act)};
    if (FP8) lanes::fp8_round<4>(v);
    uint16_t h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) *reinterpret_cast<__half*>(&h[i]) = __float2half(lanes::clamp_half(v[i]));
    out[(size_t) r * ldo4 + c] = make_uint2(h[0] | (uint32_t) h[1] << 16, h[2] | (uint32_t) h[3] << 16);
}

struct Mat { int fp8, K, N; const char* what; };
size_t row_bytes(const Mat& m) { return m.fp8 ? trunk_fp8_row_bytes(m.K) : (size_t) m.K / 32 * 34; }
void unpack(const Mat& m, const uint8_t* w, int n0, int n, uint16_t* out, cudaStream_t st) {
    if (m.fp8) nano_trunk_widen(true, w, n0, n, m.K, out, st);
    else strata::kernels::dequant_f16(8, w, n0, n, m.K, out, st);
}
/// weights of a plausible size: FP8 codes with block exponents, or Q8_0 blocks
std::vector<uint8_t> weights(Rig& g, const Mat& m, int copies) {
    std::vector<uint8_t> b(row_bytes(m) * (size_t) m.N * (size_t) copies);
    std::vector<uint32_t> noise((1u << 20) + 3);
    for (auto& x : noise) x = (uint32_t) g.rng();
    for (size_t i = 0, k = 0; i + 4 <= b.size(); i += 4, k = k + 1 == noise.size() ? 0 : k + 1) std::memcpy(&b[i], &noise[k], 4);
    const size_t rb = row_bytes(m);
    for (size_t r = 0; r < (size_t) m.N * (size_t) copies; ++r) {
        uint8_t* p = &b[r * rb];
        if (m.fp8) for (int i = 0; i < m.K / 32; ++i) p[m.K + i] = (uint8_t) (int8_t) (-9 + p[m.K + i] % 4);
        else for (int i = 0; i < m.K / 32; ++i) { const _Float16 d = (_Float16) (1.5e-4f * (float) (1 + p[34 * i] % 5)); std::memcpy(p + 34 * i, &d, 2); }
    }
    return b;
}

void up_projection(Rig& g) {
    const Mat list[] = {{1, kHidden, kDenseFF, "dense up, FP8"}, {1, kHidden, kSharedFF, "shared up, FP8"}, {0, kHidden, kSharedFF, "shared up, Q8_0"}, {1, 256, 160, "small, FP8"}, {0, 256, 96, "small, Q8_0"}};
    for (const Mat& m : list) for (int T : {9, 40, 200, 512, 4096}) {
        const bool small = m.K < kHidden;
        if (small && T > 200) continue;
        const uint8_t* w = g.up(weights(g, m, 1));
        std::vector<uint16_t> a16 = Rig::to16(g.gen((size_t) T * m.K, small ? 3.0f : 0.8f, small ? 2 : 0), true);
        for (int r = 0; r < T; r += 7) std::fill_n(&a16[(size_t) r * m.K], 64, (uint16_t) 0);
        const bf* in = (const bf*) g.up(a16);
        if (m.fp8) nano_trunk_round_inputs((const uint16_t*) in, (uint16_t*) in, (int64_t) T * m.K, g.st);
        const size_t whole = (size_t) m.N * m.K;
        NanoLinBufs b;
        b.deq = (bf*) g.alloc(whole * 2); b.deq_elems = whole;
        b.f32_elems = (size_t) std::min(T, 1024) * m.N; b.f32 = (float*) g.alloc(b.f32_elems * 4);
        bf* out = (bf*) g.alloc((size_t) T * m.N * 2 + 4096);
        auto old = [&] {
            unpack(m, w, 0, m.N, (uint16_t*) b.deq, g.st);
            for (int t0 = 0; t0 < T; t0 += 1024) {
                const int tt = std::min(1024, T - t0);
                if (!strata_wmma_gemm_f16((const uint16_t*) in + (size_t) t0 * m.K, (const uint16_t*) b.deq, b.f32, tt, m.N, m.K, m.N, 0.0f, g.st)) { ++g.bad; std::printf("flow: the old product was refused\n"); }
                const dim3 grid((unsigned) ((m.N / 4 + 255) / 256), (unsigned) tt);
                uint2* o = (uint2*) (out + (size_t) t0 * m.N);
                if (m.fp8) k_act_before<true><<<grid, 256, 0, g.st>>>((const float4*) b.f32, o, m.N / 4, m.N / 4, kClamp, 1.0f / kClamp);
                else k_act_before<false><<<grid, 256, 0, g.st>>>((const float4*) b.f32, o, m.N / 4, m.N / 4, kClamp, 1.0f / kClamp);
            }
        };
        auto with = [&](size_t rows) {
            NanoLinBufs c = b; c.deq_elems = std::min(whole, rows * (size_t) m.K); c.f32_elems = 64;   // (no F32 rows)
            const NcLinearWeight q = [&] { NcLinearWeight l{}; l.qtype = NcQuantType::Q8_0; l.raw = const_cast<uint8_t*>(w); l.N = m.N; l.K = m.K; return l; }();
            const bool ok = m.fp8 ? nano_trunk_linear(true, in, w, m.K, m.N, T, out, nullptr, nullptr, c, g.st, kClamp, TrunkIn::done)
                                  : nano_q8_linear(in, q, out, nullptr, T, c, g.st, false, nullptr, kClamp);
            if (!ok) { ++g.bad; std::printf("flow: the new product was refused\n"); }
        };
        const std::vector<Rig::Out> o{{out, (size_t) T * m.N * 2 + 4096, g.HALF, nullptr}};
        g.same(m.what, o, old, [&] { with((size_t) m.N); });
        g.same(m.what, o, old, [&] { with(small ? 64 : 4096); });
        if (!small) {
            const double t0 = g.us([&](int) { old(); }, 3), t1 = g.us([&](int) { with((size_t) m.N); }, 3), t2 = g.us([&](int) { with(4096); }, 3);
            std::printf("flow us %-16s T %4d: %.0f -> %.0f, in slices %.0f\n", m.what, T, t0, t1, t2);
        }
        g.release();
    }
    g.report("up projections");
}

void slices(Rig& g) {   // every matrix in turn from the card's memory
    const Mat list[] = {{1, kHidden, kGdpFusedRows, "GDP in, FP8"}, {0, kHidden, kGdpFusedRows, "GDP in, Q8_0"}, {1, kDenseFF, kHidden, "dense down, FP8"}, {1, kSharedFF, kHidden, "shared down, FP8"}};
    for (const Mat& m : list) {
        const int copies = 6;
        const uint8_t* w = g.up(weights(g, m, copies));
        const size_t whole = (size_t) m.N * m.K;
        NanoLinBufs b;
        b.deq = (bf*) g.alloc(whole * 2);
        b.f32_elems = 64; b.f32 = (float*) g.alloc(256);
        const int TM = 4096;
        const bf* in = (const bf*) g.up(Rig::to16(g.gen((size_t) TM * m.K, 0.8f), true));
        if (m.fp8) nano_trunk_round_inputs((const uint16_t*) in, (uint16_t*) in, (int64_t) TM * m.K, g.st);
        bf* out = (bf*) g.alloc((size_t) TM * m.N * 2);
        auto go = [&](int i, int T, size_t elems) {
            NanoLinBufs c = b; c.deq_elems = std::min(whole, elems);
            const uint8_t* p = w + (size_t) (i % copies) * row_bytes(m) * (size_t) m.N;
            const NcLinearWeight q = [&] { NcLinearWeight l{}; l.qtype = NcQuantType::Q8_0; l.raw = const_cast<uint8_t*>(p); l.N = m.N; l.K = m.K; return l; }();
            if (!(m.fp8 ? nano_trunk_linear(true, in, p, m.K, m.N, T, out, nullptr, nullptr, c, g.st, 0.0f, TrunkIn::done) : nano_q8_linear(in, q, out, nullptr, T, c, g.st, false, nullptr, 0.0f))) { ++g.bad; std::printf("flow: a product was refused\n"); }
        };
        for (int T : {64, 300, 1024, TM}) {
            std::printf("flow us %-17s T %4d:", m.what, T);
            for (int mib : {0, 24, 7}) {
                const size_t e = mib == 0 ? whole : (size_t) mib << 19;
                g.same(m.what, {{out, (size_t) T * m.N * 2, g.HALF, nullptr}}, [&] { go(1, T, whole); }, [&] { go(1, T, e); });
                if (mib == 0) std::printf(" whole %.0f", g.us([&](int i) { go(i, T, e); }, 6)); else std::printf(", %d MiB %.0f", mib, g.us([&](int i) { go(i, T, e); }, 6));
            }
            std::printf("\n");
        }
        g.release();
    }
    g.report("weights in slices");
}

void batches(Rig& g) {
    constexpr int kE = 400, IO = kLatent, FF = kExpertFF;
    const size_t blob = (size_t) strata::core::kNanoBlobBytes, ub = (size_t) strata::core::kNanoUpBytes;
    uint8_t* cards = (uint8_t*) g.alloc(blob * kE);
    {   // up by rows (17-byte blocks: the scale first), down by neuron (a block of 32 columns: 768 scales, then the codes)
        std::vector<uint8_t> h(blob);
        for (int e = 0; e < kE; ++e) {
            for (size_t i = 0; i + 4 <= blob; i += 4) { const uint32_t x = e % 16 == 0 || i < 4096 ? (uint32_t) g.rng() : 0; if (e % 16 == 0 || i < 4096) std::memcpy(&h[i], &x, 4); }
            for (size_t i = 0; i < ub; i += 17) h[i] = (uint8_t) (118 + h[i] % 5);
            for (size_t i = ub; i < blob; i += (size_t) IO * 17) for (int r = 0; r < IO; ++r) h[i + r] = (uint8_t) (118 + h[i + r] % 5);
            CK(cudaMemcpy(cards + (size_t) e * blob, h.data(), blob, cudaMemcpyHostToDevice));
        }
    }
    const bool neuron = strata::kernels::nano_down_by_neuron_supported(FF, IO);
    for (int T : {40, 300, 1024, 2048, 4096}) {
        const int64_t ne = (int64_t) T * kTopK;
        std::vector<int32_t> order((size_t) ne), off(kE + 1), used, rnd(kE, 0), at;
        std::vector<int32_t> ids((size_t) ne);
        for (int t = 0; t < T; ++t) {   // ten different experts a token, some experts much oftener than others
            std::vector<char> in(kE, 0);
            for (int k = 0; k < kTopK;) { const double u = (double) (g.rng() >> 8) / (double) (1u << 24); const int e = std::min(kE - 1, (int) (u * u * u * kE)); if (in[(size_t) e]) continue; in[(size_t) e] = 1; ids[(size_t) t * kTopK + (size_t) k++] = e; }
        }
        for (int32_t e : ids) ++off[(size_t) e + 1];
        for (int e = 0; e < kE; ++e) { if (off[(size_t) e + 1]) used.push_back(e); off[(size_t) e + 1] += off[(size_t) e]; }
        at.assign(off.begin(), off.end() - 1);
        for (int64_t i = 0; i < ne; ++i) order[(size_t) at[(size_t) ids[(size_t) i]]++] = (int32_t) i;
        std::vector<int8_t> kind(kE, 1);
        std::vector<const uint8_t*> ptr(kE);
        for (int e = 0; e < kE; ++e) ptr[(size_t) e] = cards + (size_t) e * blob;
        const size_t cap = (size_t) ne + kE + 2;
        std::vector<unsigned long long> gp(cap);
        std::vector<int32_t> gs(cap), tok((size_t) ne), dst((size_t) ne), first, cut, of;
        const PromptGroups t{gp.data(), gs.data(), tok.data(), dst.data()};
        group_prompt_experts(used, kind.data(), rnd.data(), off.data(), order.data(), ptr.data(), 1, true, kTopK, t, first);
        const auto* dp = g.up(gp); const auto* ds = g.up(gs); const auto* dt = g.up(tok); const auto* dd = g.up(dst);
        const uint16_t* x = g.up(Rig::to16(g.gen((size_t) T * IO, 0.7f), true));
        uint16_t* inter = (uint16_t*) g.alloc((size_t) ne * FF * 2);
        float* parts = (float*) g.alloc((size_t) ne * IO * 4);
        const int groups = first.back(), path = strata::kernels::nano_experts_path_for(groups, IO, FF, IO);
        auto run = [&](const std::vector<int32_t>& c, const int32_t* counts) {
            for (size_t b = 0; b + 1 < c.size(); ++b) {
                uint16_t* in = reinterpret_cast<uint16_t*>(reinterpret_cast<uintptr_t>(inter) - (uintptr_t) gs[(size_t) c[b]] * FF * 2);
                if (!strata::kernels::nano_mxfp4_grouped_on(path, dp + c[b], nullptr, ub, ds + c[b], counts + b, dt, dd, c[b + 1] - c[b], x, in, parts, IO, FF, IO, kClamp, g.st,
                                                            neuron ? strata::kernels::NanoDown::Neuron : strata::kernels::NanoDown::Rows)) { ++g.bad; std::printf("flow: no kernel\n"); }
            }
        };
        const std::vector<int32_t> all{0, groups};
        const int32_t* one = g.up(std::vector<int32_t>{groups});
        std::printf("flow us experts T %4d (%d groups): all at once %.0f", T, groups, g.us([&](int) { run(all, one); }, 2));
        for (int64_t rows : {(int64_t) 8192, (int64_t) prompt::prompt_inter_rows(T)}) {
            if (rows < T || rows >= ne) continue;
            batch_prompt_groups(gp.data(), gs.data(), first, rows, cut, of);
            std::vector<int32_t> n;
            for (size_t b = 0; b + 1 < cut.size(); ++b) n.push_back(cut[b + 1] - cut[b]);
            const int32_t* counts = g.up(n);
            g.same("experts in batches", {{parts, (size_t) ne * IO * 4, g.F32, nullptr}}, [&] { run(all, one); }, [&] { run(cut, counts); });
            std::printf(", %lld rows (%zu batches) %.0f", (long long) rows, n.size(), g.us([&](int) { run(cut, counts); }, 2));
        }
        std::printf("\n");
        for (void* p : std::vector<void*>(g.held.begin() + 1, g.held.end())) { CK(cudaStreamSynchronize(g.st)); CK(cudaFree(p)); }
        g.held.resize(1);
    }
    g.report("experts in batches");
    g.release();
}
}  // namespace

int nano_flow_parity() {
    if (!nano_dsa_wmma_on()) { std::printf("flow: not a gfx120x card\n"); return 1; }
#ifdef _WIN32
    _putenv_s("STRATA_WMMA_GEMM", "1");   // the prompt's products on matrix cores, as the engine runs
#else
    setenv("STRATA_WMMA_GEMM", "1", 1);
#endif
    const bool was = g_act_f16;
    g_act_f16 = true;
    Rig g;
    up_projection(g); slices(g); batches(g);
    g_act_f16 = was;
    return g.bad;
}
