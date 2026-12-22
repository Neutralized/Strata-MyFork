// Native (GGUF-form) experts: ggml activation quantizers and format-specific CPU row kernels.
// Default keeps the existing dispatch. WindowInvariant preserves that dispatch's single-token arithmetic
// while retaining shared weight decoding where the grouped kernel gives the same result.
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/quant/dot_x4_policy.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/iq_avx1.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/cpu/kq_avx512.hpp"
#include "strata/kernels/cpu/nvfp4_avx2.hpp"
#include "strata/kernels/cpu/nvfp4_avx512.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/row_prefetch.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/cpu/tq_cpu.hpp"

// The weight types' dot products, the activation quantizers and the row geometry: the Strata quant layer (STRATA_OWN_CPU_QUANT, the default build, no
// ggml-cpu in the pool) or, as before, ggml-cpu's type traits (pool_quant.hpp).
#include "strata/kernels/cpu/pool_quant.hpp"

#include "strata/nano/f32_mid.hpp"
#include <algorithm>
#include <cmath>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace strata::kernels::cpu {
namespace {

using namespace pq;   // Tr, traits(), row_size_of(), blck_size_of(), flavour_*(), layer_init(), kTQ8_0 ... (pool_quant.hpp)

// Do the trellis rows take Strata's own kernels (tq_cpu.hpp)?  Always, unless STRATA_NO_TQ_KERNELS=1 asks for ggml-cpu's
// vec_dot AND this ggml has the type (the agentionai fork; an upstream ggml does not, and must never be asked about it).
bool tq_rows_own(int type) {
    if (!tq_supported(type)) return false;
    if (tq_kernels_enabled()) return true;
#if defined(STRATA_OWN_CPU_QUANT)
    return !traits(type).has_dot();   // the layer has no trellis dot: always the trellis kernels' own rows
#else
    return type >= (int) GGML_TYPE_COUNT || !traits(type).has_dot();
#endif
}

// Window-invariant arithmetic (NativeArithmetic::WindowInvariant): the reference rows below reproduce ggml-cpu's one-token dot bit for bit
// only if that ggml was built to sum the same way (contraction of the scalar tail into an FMA, for one, depends on the build). So each
// reference is checked once against the linked ggml on synthetic blocks, odd block counts included, and a mismatch sends the invariant
// path to ggml's own one-token dot per token (slower, never different).
bool iq4nl_reference_ok() {
    static const bool ok = [] {
        const Tr tr = traits(kTIq4nl);
        const Tr t8 = traits(kTQ8_0);
        if (!tr.has_dot() || !t8.has_from_float()) return false;
        uint32_t seed = 4242u;
        auto rnd = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
        for (const int n : {64, 96, 160, 640}) {   // even and odd numbers of blocks: the odd one ends in the scalar tail
            constexpr int rows = 16;
            const size_t rb = row_size_of(kTIq4nl, (int64_t) n), nb = (size_t) n / 32, bb = rb / nb;
            std::vector<uint8_t> w((size_t) rows * rb), act(row_size_of(kTQ8_0, (int64_t) n));
            for (auto& b : w) b = (uint8_t) rnd();
            for (int r = 0; r < rows; ++r)
                for (size_t k = 0; k < nb; ++k) { uint8_t* d = &w[(size_t) r * rb + k * bb]; d[0] = 0x66; d[1] = 0x2e; }
            std::vector<float> x((size_t) n);
            for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f;
            t8.from_float(x.data(), act.data(), n);
            std::vector<float> got((size_t) rows), want((size_t) rows);
            const void* hp[1] = {act.data()};
            float* op[1] = {got.data()};
            iq4nl_reference_rows(w.data(), rb, n, hp, 1, op, 0, rows);
            for (int r = 0; r < rows; ++r) tr.dot(n, &want[(size_t) r], w.data() + (size_t) r * rb, act.data());
            if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "strata: the window-invariant IQ4_NL rows differ from this ggml-cpu's dot (n=%d): its dot runs per token instead\n", n);
                return false;
            }
        }
        return true;
    }();
    return ok;
}

// The same check for the AVX-512 accumulation of IQ3_XXS / IQ3_S / IQ2_S gate/up rows (types 18, 21, 22), SwiGLU included.
bool iq512_reference_ok(int type) {
    static std::mutex mu;
    static std::map<int, bool> memo;
    std::lock_guard<std::mutex> lk(mu);
    if (const auto it = memo.find(type); it != memo.end()) return it->second;
    bool ok = false;
    const Tr tr = traits(type);
    const Tr t8 = traits(kTQ8_K);
    if (tr.has_dot() && t8.has_from_float()) {
        constexpr int n = 2560, rows = 24;
        const size_t rb = row_size_of(type, n), nb = (size_t) n / 256, bb = rb / nb;
        std::vector<uint8_t> w((size_t) 2 * rows * rb), act(row_size_of(kTQ8_K, n));
        uint32_t seed = 777u;
        auto rnd = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
        for (auto& b : w) b = (uint8_t) rnd();
        for (int r = 0; r < 2 * rows; ++r)
            for (size_t k = 0; k < nb; ++k) { uint8_t* d = &w[(size_t) r * rb + k * bb]; d[0] = 0x66; d[1] = 0x2e; }
        std::vector<float> x(n);
        for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f;
        t8.from_float(x.data(), act.data(), n);
        std::vector<float> got((size_t) rows), want((size_t) rows);
        const void* ap[1] = {act.data()};
        float* fp[1] = {got.data()};
        iq512_reference_gu_rows(type, w.data(), rb, (size_t) rows * rb, n, ap, 1, fp, 0, rows);
        for (int r = 0; r < rows; ++r) {
            float g = 0.f, u = 0.f;
            tr.dot(n, &g, w.data() + (size_t) r * rb, act.data());
            tr.dot(n, &u, w.data() + (size_t) rows * rb + (size_t) r * rb, act.data());
            want[(size_t) r] = (g / (1.f + std::exp(-g))) * u;
        }
        ok = std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0;
        if (!ok) std::fprintf(stderr, "strata: the window-invariant 512-bit rows of type %d differ from this ggml-cpu's dot: its dot runs per token instead\n", type);
    }
    memo[type] = ok;
    return ok;
}

// 0.2.5: the 512-bit exact rows (iq512x_rows) take one token of an IQ3_XXS / IQ3_S expert only if this build's ggml-cpu dot gives
// the same bits on synthetic blocks of that type (a ggml built for AVX-512 may carry another summation order): checked once a type.
bool x512_one_ok(int type) {
    static std::mutex mu;
    static std::map<int, bool> memo;
    std::lock_guard<std::mutex> lk(mu);
    if (const auto it = memo.find(type); it != memo.end()) return it->second;
    bool ok = false;
    const Tr tr = traits(type);
    const Tr t8 = traits(kTQ8_K);
    if (tr.has_dot() && t8.has_from_float() && iq512x_supported(type)) {
        constexpr int n = 2560, rows = 24;
        const size_t rb = row_size_of(type, n), nb = (size_t) n / 256, bb = rb / nb;
        std::vector<uint8_t> w((size_t) rows * rb), act(row_size_of(kTQ8_K, n));
        uint32_t seed = 12345u;
        auto rnd = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
        for (auto& b : w) b = (uint8_t) rnd();
        for (int r = 0; r < rows; ++r)
            for (size_t k = 0; k < nb; ++k) { uint8_t* d = &w[(size_t) r * rb + k * bb]; d[0] = 0x66; d[1] = 0x2e; }   // d = ~0.1 (f16)
        std::vector<float> x(n);
        for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f;
        t8.from_float(x.data(), act.data(), n);
        std::vector<float> got((size_t) rows), want((size_t) rows);
        const void* ap[1] = {act.data()};
        float* op[1] = {got.data()};
        iq512x_rows(type, w.data(), rb, n, ap, 1, op, 0, rows);
        for (int r = 0; r < rows; ++r) tr.dot(n, &want[(size_t) r], w.data() + (size_t) r * rb, act.data());
        ok = std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0;
        if (!ok) std::fprintf(stderr, "strata: the 512-bit exact one-token rows of type %d differ from this ggml-cpu's dot: not used\n", type);
    }
    memo[type] = ok;
    return ok;
}

// 0.2.12: the 512-bit Q5_0 down rows (q50_512_down_rows) take the type only if, on synthetic blocks (even and odd block counts, three tokens), they
// give the bits of ggml-cpu's dot on this build.
// The same check for the fused gate/up rows (iq512_fused_gu_rows) of an i-quant type: ggml-cpu's dot, SwiGLU included, bit for bit.
bool iq512f_ok(int type) {
    static std::mutex mu;
    static std::map<int, bool> memo;
    std::lock_guard<std::mutex> lk(mu);
    if (const auto it = memo.find(type); it != memo.end()) return it->second;
    bool ok = false;
    const Tr tr = traits(type);
    const Tr t8 = traits(kTQ8_K);
    if (tr.has_dot() && t8.has_from_float() && iq512f_supported(type)) {
        constexpr int n = 2560, rows = 24, nt = 3;
        const size_t rb = row_size_of(type, n), nb = (size_t) n / 256, bb = rb / nb;
        std::vector<uint8_t> w((size_t) 2 * rows * rb);
        uint32_t seed = 4711u + (uint32_t) type;
        auto rnd = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
        for (auto& b : w) b = (uint8_t) rnd();
        for (int r = 0; r < 2 * rows; ++r)
            for (size_t k = 0; k < nb; ++k) { uint8_t* d = &w[(size_t) r * rb + k * bb]; d[0] = 0x66; d[1] = 0x2e; }
        std::vector<std::vector<uint8_t>> act(nt, std::vector<uint8_t>(row_size_of(kTQ8_K, n)));
        const void* ap[nt];
        for (int t = 0; t < nt; ++t) {
            std::vector<float> x(n);
            for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f;
            t8.from_float(x.data(), act[(size_t) t].data(), n);
            ap[t] = act[(size_t) t].data();
        }
        std::vector<float> got((size_t) nt * rows), want((size_t) nt * rows);
        float* fp[nt];
        for (int t = 0; t < nt; ++t) fp[t] = &got[(size_t) t * rows];
        iq512_fused_gu_rows(type, w.data(), rb, (size_t) rows * rb, n, ap, nt, fp, 0, rows);
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < rows; ++r) {
                float g = 0.f, u = 0.f;
                tr.dot(n, &g, w.data() + (size_t) r * rb, ap[t]);
                tr.dot(n, &u, w.data() + (size_t) rows * rb + (size_t) r * rb, ap[t]);
                want[(size_t) t * rows + r] = (g / (1.f + std::exp(-g))) * u;
            }
        ok = std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0;
        if (!ok) std::fprintf(stderr, "strata: the fused 512-bit gate/up rows of type %d differ from this ggml-cpu's dot: not used\n", type);
    }
    memo[type] = ok;
    return ok;
}

bool q50_512_ok() {
    static const bool ok = [] {
        const Tr tr = traits(kTQ5_0);
        const Tr t8 = traits(kTQ8_0);
        if (!cpu_vnni_ok() || !tr.has_dot() || !t8.has_from_float()) return false;
        uint32_t seed = 31337u;
        auto rnd = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
        for (const int n : {96, 640}) {
            constexpr int rows = 16, nt = 3;
            const size_t rb = row_size_of(kTQ5_0, (int64_t) n), nb = (size_t) n / 32, bb = rb / nb;
            std::vector<uint8_t> w((size_t) rows * rb);
            for (auto& b : w) b = (uint8_t) rnd();
            for (int r = 0; r < rows; ++r)
                for (size_t k = 0; k < nb; ++k) { uint8_t* d = &w[(size_t) r * rb + k * bb]; d[0] = 0x66; d[1] = 0x2e; }
            std::vector<std::vector<uint8_t>> act(nt, std::vector<uint8_t>(row_size_of(kTQ8_0, n)));
            const void* hp[nt];
            for (int t = 0; t < nt; ++t) {
                std::vector<float> x((size_t) n);
                for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f;
                t8.from_float(x.data(), act[(size_t) t].data(), n);
                hp[t] = act[(size_t) t].data();
            }
            std::vector<float> got((size_t) nt * rows), want((size_t) nt * rows);
            float* gp[nt];
            for (int t = 0; t < nt; ++t) gp[t] = &got[(size_t) t * rows];
            q50_512_down_rows(w.data(), rb, n, hp, nt, gp, 0, rows);
            for (int r = 0; r < rows; ++r)
                for (int t = 0; t < nt; ++t) tr.dot(n, &want[(size_t) t * rows + r], w.data() + (size_t) r * rb, hp[t]);
            if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "strata: the 512-bit Q5_0 down rows differ from this ggml-cpu's dot: not used\n");
                return false;
            }
        }
        return true;
    }();
    return ok;
}

void init_once() {
    static std::once_flag once;
    std::call_once(once, [] { layer_init(); });
}

// BW-G: how many bytes ahead of the row being computed the row loops request the weights (row_prefetch.hpp).
int row_pf_setting() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_ROW_PF");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : 0;
    }();
    return v;
}
int row_pf_prologue() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_ROW_PF_PRO");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : 1;
    }();
    return v;
}

}  // namespace

int row_pf_bytes() noexcept { return row_pf_setting(); }
int row_pf_hint() noexcept {
    static const int v = [] {
        const char* e = std::getenv("STRATA_ROW_PF_HINT");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : 1;
    }();
    return v;
}

bool native_experts_available() noexcept { return true; }

// The "is this format handled by that kernel" questions, answered here and not next to the kernels: iq_avx512.cpp is
// compiled for AVX-512 and iq_avx2.cpp / kq_avx2.cpp for AVX2, and native_gu_rows asks these on every CPU before it
// has checked what the CPU can run.  A function in a wide-ISA file may use that ISA anywhere in its body, so an
// answer that is only a comparison must not come from one (#795).
bool iq512_supported(int type) noexcept {
    return type == 16 || type == 17 || type == 18 || type == 21 || type == 22;
}

bool iq256_supported(int type) noexcept {
    return type == 16 || type == 17 || type == 18 || type == 21 || type == 22 || type == 23;
}

bool kq256_supported(int type) noexcept { return type == 12 || type == 7 || type == 8; }
bool kq512_supported(int type) noexcept { return type == 12 || type == 7 || type == 8; }

namespace {
// BW-4 (0.2.17): the AVX-512 VNNI rows of UD-Q4_K_XL's Q4_K gate/up and Q5_1 / Q8_0 down (kq_avx512.cpp) are the AVX2 contract's one-token dot bit for bit.  They are
// checked once per type against this build's dot (the quant layer's, or ggml-cpu's) on synthetic blocks - odd and even block counts, 1 to 13 tokens, the SwiGLU of the gate/up
// rows included - and a mismatch sends the type back to the per-token dot (slower, never different).  STRATA_NO_KQ512=1 never takes them.
bool kq512_ok(int type) {
    static std::mutex mu;
    static std::map<int, bool> memo;
    std::lock_guard<std::mutex> lk(mu);
    if (const auto it = memo.find(type); it != memo.end()) return it->second;
    bool ok = false;
    const Tr tr = traits(type);
    if (cpu_avx512_ok() && kq512_supported(type) && tr.has_dot()) {
        const Tr ta = traits(tr.vec_dot_type);
        if (ta.has_from_float()) {
            ok = true;
            const size_t bb = type_size_of(type);
            uint32_t seed = 90210u + (uint32_t) type;
            auto rnd = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
            const std::vector<int> ns = type == 12 ? std::vector<int>{256, 512, 2560} : std::vector<int>{32, 96, 640};
            for (const int n : ns) {
                if (!ok) break;
                constexpr int rows = 16, kT = 13;
                const size_t rb = row_size_of(type, (int64_t) n), nb = rb / bb;
                std::vector<uint8_t> w((size_t) 2 * rows * rb);
                for (auto& b : w) b = (uint8_t) rnd();
                for (int r = 0; r < 2 * rows; ++r)
                    for (size_t k = 0; k < nb; ++k) {
                        uint8_t* d = &w[(size_t) r * rb + k * bb];
                        d[0] = 0x66; d[1] = 0x2e;                       // d ~ 0.1 (f16)
                        if (type == 12 || type == 7) { d[2] = 0x66; d[3] = 0x2e; }   // dmin / m
                    }
                const size_t ab = row_size_of(tr.vec_dot_type, (int64_t) n);
                std::vector<uint8_t> act((size_t) kT * ab);
                const void* ap[kT];
                for (int t = 0; t < kT; ++t) {
                    std::vector<float> x((size_t) n);
                    for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f * (t % 3 == 0 ? 4.f : 1.f);
                    ta.from_float(x.data(), act.data() + (size_t) t * ab, n);
                    ap[t] = act.data() + (size_t) t * ab;
                }
                for (const int nt : {1, 2, 5, 7, 13}) {
                    std::vector<float> got((size_t) nt * rows), want((size_t) nt * rows);
                    float* gp[kT];
                    for (int t = 0; t < nt; ++t) gp[t] = &got[(size_t) t * rows];
                    if (type == 12) {
                        kq512_gu_rows(type, w.data(), rb, (size_t) rows * rb, n, ap, nt, gp, 0, rows);
                        for (int t = 0; t < nt; ++t)
                            for (int r = 0; r < rows; ++r) {
                                float g = 0.f, u = 0.f;
                                tr.dot(n, &g, w.data() + (size_t) r * rb, ap[t]);
                                tr.dot(n, &u, w.data() + (size_t) rows * rb + (size_t) r * rb, ap[t]);
                                want[(size_t) t * rows + r] = (g / (1.f + std::exp(-g))) * u;
                            }
                    } else {
                        kq512_rows(type, w.data(), rb, n, ap, nt, gp, 0, rows);
                        for (int t = 0; t < nt; ++t)
                            for (int r = 0; r < rows; ++r) tr.dot(n, &want[(size_t) t * rows + r], w.data() + (size_t) r * rb, ap[t]);
                    }
                    if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) != 0) {
                        std::fprintf(stderr, "strata: the AVX-512 rows of type %d differ from this build's dot (n=%d, %d tokens): its dot runs per token instead\n", type, n, nt);
                        ok = false;
                        break;
                    }
                }
            }
        }
    }
    memo[type] = ok;
    return ok;
}
}  // namespace

bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err) {
    init_once();
    // Nano-only build: gate-less MXFP4 up [n_embd -> n_ff] and MXFP4 down [n_ff -> n_embd] (kExpertShape in
    // strata/nano/layer_api.hpp: 768 -> 4096 -> 768).  The blob is [up rows | down rows] unless a job's own fmt points
    // the offsets into the mapping.
    if (gu_type != kMxfp4Type || d_type != kMxfp4Type) {
        err = "native experts: the Nano build runs MXFP4 (type 39) up / down experts only, got types " +
              std::to_string(gu_type) + " / " + std::to_string(d_type);
        return false;
    }
    if (n_embd <= 0 || n_ff <= 0 || n_embd % 32 || n_ff % 32) {
        err = "native experts: expert geometry is not whole MXFP4 blocks";
        return false;
    }
    if (n_ff > FF) {   // the pool's ff rows (SplitBufMulti::ff, FF = the compiled n_ff) hold the intermediate
        err = "native experts: expert width " + std::to_string(n_ff) + " exceeds the pool's FF scratch " + std::to_string(FF);
        return false;
    }
    f.gu_type = gu_type;
    f.d_type = d_type;
    f.gu_act = kNativeActF32;
    f.d_act = kNativeActF32;
    f.n_embd = n_embd;
    f.n_ff = n_ff;
    f.gu_row = (size_t) (n_embd / 32) * kMxfp4BlockBytes;
    f.d_row = (size_t) (n_ff / 32) * kMxfp4BlockBytes;
    f.up_off = 0;
    f.down_off = f.gu_row * (size_t) n_ff;
    f.bytes = f.down_off + f.d_row * (size_t) n_embd;
    f.act_bytes = (size_t) n_embd * sizeof(float);
    f.h_bytes = (size_t) n_ff * sizeof(float);
    f.tail_off = 0;
    f.h_f32 = true;
    if (f.act_bytes > kNativeActBytes) {
        err = "native experts: activation larger than the pool's buffers";
        return false;
    }
    return true;
}

namespace {
// Q8_K (the activations of every i-quant row): ggml-cpu's x86 quantizer is the scalar reference, ~3 us per token
// and layer on the host before the pool can start; q8k_quant_avx2 writes the same bytes.  cpu_avx2_ok() too:
// iq_avx2.cpp is compiled for AVX2 (an AVX-only CPU, or STRATA_FORCE_ISA=avx, keeps ggml's).  STRATA_NO_Q8K_AVX2=1:
// ggml's on any CPU.
bool q8k_avx2(int type) {
    static const bool on = cpu_avx2_ok() && std::getenv("STRATA_NO_Q8K_AVX2") == nullptr;
    return on && type == (int) kTQ8_K;
}
// the older CPUs' copy (iq_avx1.cpp): byte-identical like the AVX-2 one, and only where AVX2 is absent (same
// policy as STRATA_NO_IQ128 above; STRATA_NO_Q8K_AVX1=1 keeps ggml's scalar reference on those CPUs).
bool q8k_avx1(int type) {
    static const bool on = !cpu_avx2_ok() && cpu_avx1_ok() && std::getenv("STRATA_NO_Q8K_AVX1") == nullptr;
    return on && type == (int) kTQ8_K;
}
}  // namespace

// STRATA_ACT_DUMP=<prefix> (research, off by default): the second moments of the vectors that enter the CPU experts, in the
// basis the experts use (after the Hadamard rotation of a folded layer): per layer the gate/up input (the token's hidden
// state, once per token) and the down input (the SwiGLU output, once per routed expert).  STRATA_ACT_DUMP_LAYERS=10,20 picks
// the layers (default none), STRATA_ACT_DUMP_COV=1 adds the full covariance.  Files <prefix>_L<l>_<gu|dn>.bin: int64 n,
// int64 count, double sum x^2 [n], (double sum x x^T [n*n]); rewritten every 2000 records and at exit.
namespace {
struct ActAcc {
    int64_t n = 0, count = 0;
    std::vector<double> sq, cov;
};
struct ActDump {
    bool on = false, cov = false;
    std::string prefix;
    std::vector<int> layers;
    std::map<std::pair<int, int>, ActAcc> acc;
    std::mutex mu;
    int64_t records = 0;
    ActDump() {
        const char* p = std::getenv("STRATA_ACT_DUMP");
        if (p == nullptr || *p == 0) return;
        prefix = p;
        cov = std::getenv("STRATA_ACT_DUMP_COV") != nullptr && std::atoi(std::getenv("STRATA_ACT_DUMP_COV")) != 0;
        if (const char* l = std::getenv("STRATA_ACT_DUMP_LAYERS")) {
            std::string s(l);
            size_t at = 0;
            while (at < s.size()) {
                layers.push_back(std::atoi(s.c_str() + at));
                const size_t c = s.find(',', at);
                if (c == std::string::npos) break;
                at = c + 1;
            }
        }
        on = !layers.empty();
        if (on) std::atexit([] { act_dump_flush(); });
    }
    static void act_dump_flush();
};
ActDump& act_dump() {
    static ActDump* d = new ActDump;   // never destroyed: the atexit flush must still find it
    return *d;
}
void ActDump::act_dump_flush() {
    ActDump& d = act_dump();
    std::lock_guard<std::mutex> lk(d.mu);
    for (auto& kv : d.acc) {
        const std::string path = d.prefix + "_L" + std::to_string(kv.first.first) + (kv.first.second ? "_dn.bin" : "_gu.bin");
        FILE* f = std::fopen((path + ".tmp").c_str(), "wb");
        if (!f) continue;
        std::fwrite(&kv.second.n, 8, 1, f);
        std::fwrite(&kv.second.count, 8, 1, f);
        std::fwrite(kv.second.sq.data(), 8, kv.second.sq.size(), f);
        if (!kv.second.cov.empty()) std::fwrite(kv.second.cov.data(), 8, kv.second.cov.size(), f);
        std::fclose(f);
        std::rename((path + ".tmp").c_str(), path.c_str());
    }
}
void act_dump_record(int layer, int kind, const float* v, int64_t n) {
    ActDump& d = act_dump();
    if (std::find(d.layers.begin(), d.layers.end(), layer) == d.layers.end()) return;
    std::lock_guard<std::mutex> lk(d.mu);
    ActAcc& a = d.acc[{layer, kind}];
    if (a.n == 0) {
        a.n = n;
        a.sq.assign((size_t) n, 0.0);
        if (d.cov) a.cov.assign((size_t) n * (size_t) n, 0.0);
    }
    for (int64_t i = 0; i < n; ++i) a.sq[(size_t) i] += (double) v[i] * v[i];
    if (d.cov)
        for (int64_t i = 0; i < n; ++i) {
            double* row = a.cov.data() + (size_t) i * (size_t) n;
            const double vi = v[i];
            for (int64_t j = 0; j < n; ++j) row[j] += vi * v[j];
        }
    ++a.count;
    if (++d.records % (d.cov ? 400000 : 2000) == 0) {
        d.mu.unlock();
        ActDump::act_dump_flush();
        d.mu.lock();
    }
}
}  // namespace

void native_quant_act(const NativeFmt& f, const float* x, void* dst) {
    if (f.gu_type == kMxfp4Type) {   // Nano: the F32 latent as it is
        std::memcpy(dst, x, (size_t) f.n_embd * sizeof(float));
        return;
    }
    if (f.had_gu) {   // Hadamard-folded gate/up: quantize H (s * x), never x itself (hadamard.hpp)
        thread_local std::vector<float> tmp;
        tmp.assign(x, x + f.n_embd);
        hadamard_rotate(tmp.data(), (int) f.n_embd, f.had_block, f.gu_signs);
        x = tmp.data();
    }
    if (act_dump().on) act_dump_record(f.layer, 0, x, f.n_embd);
    if (q8k_avx2(f.gu_act)) { q8k_quant_avx2(x, dst, f.n_embd); return; }
    if (q8k_avx1(f.gu_act)) { q8k_quant_avx1(x, dst, f.n_embd); return; }
    traits(f.gu_act).from_float(x, dst, f.n_embd);
}

void native_quant_h(const NativeFmt& f, const float* h, void* dst) {
    if (f.d_type == kMxfp4Type) {   // Nano: the F32 intermediate as it is (the pool passes its ff rows instead)
        if (dst != h) std::memcpy(dst, h, (size_t) f.n_ff * sizeof(float));
        return;
    }
    if (f.had_d) {
        thread_local std::vector<float> tmp;
        tmp.assign(h, h + f.n_ff);
        hadamard_rotate(tmp.data(), (int) f.n_ff, f.had_block, f.d_signs);
        h = tmp.data();
    }
    if (act_dump().on) act_dump_record(f.layer, 1, h, f.n_ff);
    if (q8k_avx2(f.d_act)) { q8k_quant_avx2(h, dst, f.n_ff); return; }
    if (q8k_avx1(f.d_act)) { q8k_quant_avx1(h, dst, f.n_ff); return; }
    traits(f.d_act).from_float(h, dst, f.n_ff);
}

int native_gu_mt_min(int gu_type) {
    // #152: from how many tokens the multi-token kernels run (ggml's vec_dot below that).  The default 2 is the
    // measured-fastest rule, but a token's expert rows then round differently alone than in a group, so greedy output
    // can depend on how many drafts a verify window held.  STRATA_IQ_MT_MIN=1 (opt-in, 0.1.30) uses the multi-token
    // kernels for every group: output independent of the drafting, at a measured -1..-3% decode on IQ3_S (AVX-512).
    static const char* env = std::getenv("STRATA_IQ_MT_MIN");
    static const int mt_min = env ? std::atoi(env) : 2;
    // IQ3_S where the AVX-2 kernel gathers its grid (cpu_gather_fast, unless STRATA_IQ256_GATHER=0) on a CPU without
    // AVX-512: there that kernel beats ggml's dot for ONE token too (14900KF P-core, an expert's gate/up rows: 0.34 ->
    // 0.19 ms; its E-cores, which keep the scalar decode: 0.71 -> 0.68), and in decode most CPU experts serve one token
    // of the window.  So IQ3_S takes it for every group, and those rows no longer depend on the drafting.  A machine-
    // wide rule, not a per-core one: every core rounds an expert the same.  Every probe here is in expert_layout.cpp
    // and cpu_avx2_ok() comes first, so no AVX2 code runs before the check.  STRATA_IQ_MT_MIN set keeps its rule.
    // Opt-in (STRATA_IQ3S_MT1=1): it changes a lone token's IQ3_S rounding on those CPUs, so the default stays 0.1.39's.
    static const bool iq3s_one = env == nullptr && std::getenv("STRATA_IQ3S_MT1") != nullptr && cpu_avx2_ok() && std::getenv("STRATA_NO_IQ256") == nullptr &&
                                 !cpu_avx512_ok() && iq256_gather_setting() != 0 && cpu_gather_fast();
    return iq3s_one && gu_type == 21 ? 1 : mt_min;
}


// ---- NemoChonk-Nano routed experts: MXFP4 up -> ClampedReLU2(16) -> MXFP4 down, F32 activations -------------------
// UP's arithmetic (src-nemochonk-base engine/src/nemochonk/nc_cpu_mxfp4_avx2.cpp / nc_cpu_mxfp4.cpp), read from the GGUF
// blocks in place.  UP repacks a type-39 block into OCP order first (convert_mxfp4_blk_to_ocp); its unpacklo / unpackhi
// of the low / high nibble lookups then hold values 0..15 / 16..31 - exactly the low / high nibble lookups of the GGUF
// block itself, so the same registers, the same FMA order and the same horizontal sum give UP's bits.
namespace {

inline float mx_e8m0(uint8_t e) noexcept {   // UP's e8m0_to_f32: 0 for e == 0 (the block is skipped)
    if (e == 0) return 0.0f;
    const uint32_t bits = (uint32_t) e << 23;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float mx_bf16_round(float x) noexcept {   // UP's bf16_round_f32
    uint32_t u;
    std::memcpy(&u, &x, sizeof(float));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    std::memcpy(&x, &u, sizeof(float));
    return x;
}

inline float mx_clamped_relu2(float x) noexcept {   // UP's clamped_relu2_scalar, clamp 16
    if (x <= 0.0f) return 0.0f;
    float c = kNanoActClamp * std::tanh(x / kNanoActClamp);
    if (!strata::nano::f32_mid()) c = mx_bf16_round(c);
    if (strata::nano::g_act_f16) return c * c;   // fp16 rows on the cards (f32_mid.hpp): here the row is F32 anyway, so it is not rounded
    return c > 0.0f ? mx_bf16_round(c * c) : 0.0f;
}

// Portable rows (a CPU without AVX2/FMA): same block order, scalar sums - not UP's bits, never taken on the target PCs.
constexpr float kMxE2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                               -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
float mx_dot_scalar(const uint8_t* row, const float* x, int K) noexcept {
    float total = 0.0f;
    for (int b = 0; b < K / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * kMxfp4BlockBytes;
        const float sc = mx_e8m0(blk[0]);
        if (sc == 0.0f) continue;
        const float* xb = x + b * 32;
        float bacc = 0.0f;
        for (int j = 0; j < 16; ++j)
            bacc += kMxE2M1[blk[1 + j] & 0x0F] * xb[j] + kMxE2M1[blk[1 + j] >> 4] * xb[j + 16];
        total += bacc * sc;
    }
    return total;
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
#define STRATA_MX_AVX2 1
#define MX_AVX2 __attribute__((target("avx2,fma")))

MX_AVX2 inline float mx_hsum(__m256 v) noexcept {   // UP's hsum256_ps_avx2
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// One block's 32 doubled E2M1 values in element order: q0 = values 0..15, q1 = values 16..31 (int8)
MX_AVX2 inline void mx_block_q(const uint8_t* blk, __m128i& q0, __m128i& q1) noexcept {
    const __m128i lut_2x = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
    q0 = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
    q1 = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
}

// The weights of an expert the cards do not hold come from RAM, and computing on one token takes about as long as reading it: the
// row kernels ask for the bytes kMxPrefetch ahead (every second 17-byte block: once a cache line), so the two overlap.  PF = false:
// the hardware prefetchers alone.  The values are the same either way.
constexpr size_t kMxPrefetch = 2048;

// UP's nc_mxfp4_dot_f32_avx2_impl (= each row of nc_mxfp4_gemv_4rows_avx2_impl): per block mul + 3 fmadd, then
// fmadd(block, 0.5 * scale, total); four rows interleaved for the loads, each row's arithmetic unchanged.
// `ahead`: the prefetch distance, at least the four rows read at once.
template <bool PF>
MX_AVX2 void mx_dot4_avx2(const uint8_t* const* rows, int nr, const float* x, int K, float* out, size_t ahead) noexcept {
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int b = 0; b < K / 32; ++b) {
        const float* xb = x + b * 32;
        const __m256 x0 = _mm256_loadu_ps(xb + 0), x1 = _mm256_loadu_ps(xb + 8);
        const __m256 x2 = _mm256_loadu_ps(xb + 16), x3 = _mm256_loadu_ps(xb + 24);
        for (int i = 0; i < nr; ++i) {
            const uint8_t* blk = rows[i] + (size_t) b * kMxfp4BlockBytes;
            if (PF && (b & 1) == 0) _mm_prefetch(reinterpret_cast<const char*>(blk) + ahead, _MM_HINT_T0);
            const uint8_t e = blk[0];
            if (e == 0) continue;
            const __m256 vs = _mm256_set1_ps(0.5f * mx_e8m0(e));
            __m128i q0, q1;
            mx_block_q(blk, q0, q1);
            __m256 ba = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), x0);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), x1, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), x2, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), x3, ba);
            acc[i] = _mm256_fmadd_ps(ba, vs, acc[i]);
        }
    }
    for (int i = 0; i < nr; ++i) out[i] = mx_hsum(acc[i]);
}

// UP's nc_mxfp4_row_multi_tok_avx2_impl: the block's weights scaled once (w = q * 0.5 scale), then per token 4 fmadd.
template <bool PF>
MX_AVX2 void mx_row_multi_avx2(const uint8_t* row, const float* const* x, int cnt, int K, float* out) noexcept {
    __m256 acc[8];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm256_setzero_ps();
    for (int b = 0; b < K / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * kMxfp4BlockBytes;
        if (PF && (b & 1) == 0) _mm_prefetch(reinterpret_cast<const char*>(blk) + kMxPrefetch, _MM_HINT_T0);
        const uint8_t e = blk[0];
        if (e == 0) continue;
        const __m256 vs = _mm256_set1_ps(0.5f * mx_e8m0(e));
        __m128i q0, q1;
        mx_block_q(blk, q0, q1);
        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vs);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), vs);
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vs);
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), vs);
        const int off = b * 32;
        for (int m = 0; m < cnt; ++m) {
            const float* xb = x[m] + off;
            __m256 a = acc[m];
            a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0), a);
            a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), a);
            a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), a);
            a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), a);
            acc[m] = a;
        }
    }
    for (int m = 0; m < cnt; ++m) out[m] = mx_hsum(acc[m]);
}
// WindowInvariant for 2..MAXT tokens: mx_dot4_avx2's per-token arithmetic bit for bit (mul + 3 fmadd per block, then
// fmadd(block, 0.5 * scale, total), same hsum), with the block's weights decoded once for all tokens.  A row's value
// is then the same in a 1-token decode window and in an N-token verify window (spec == no-spec).
template <bool PF>
MX_AVX2 void mx_row_multi_inv_avx2(const uint8_t* row, const float* const* x, int cnt, int K, float* out) noexcept {
    __m256 acc[MAXT];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm256_setzero_ps();
    for (int b = 0; b < K / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * kMxfp4BlockBytes;
        if (PF && (b & 1) == 0) _mm_prefetch(reinterpret_cast<const char*>(blk) + kMxPrefetch, _MM_HINT_T0);
        const uint8_t e = blk[0];
        if (e == 0) continue;
        const __m256 vs = _mm256_set1_ps(0.5f * mx_e8m0(e));
        __m128i q0, q1;
        mx_block_q(blk, q0, q1);
        const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
        const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
        const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
        const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));
        const int off = b * 32;
        for (int m = 0; m < cnt; ++m) {
            const float* xb = x[m] + off;
            __m256 ba = _mm256_mul_ps(w0, _mm256_loadu_ps(xb + 0));
            ba = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), ba);
            ba = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), ba);
            ba = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), ba);
            acc[m] = _mm256_fmadd_ps(ba, vs, acc[m]);
        }
    }
    for (int m = 0; m < cnt; ++m) out[m] = mx_hsum(acc[m]);
}

// mx_clamped_relu2 on n values in place, eight at a time, the same bits: tanh as the rational approximation P(x) / Q(x) of
// degree 13 / 6 (a few ulp off std::tanh), which the rounding to bf16 hides unless the 16 dropped bits lie within 64 of the
// tie - those values take the scalar function.  Checked against it on every positive float up to 1e6; above 7.9 * 16 tanh is 1.
MX_AVX2 void mx_clamped_relu2_avx2(float* v, int n) noexcept {
    const bool mid = strata::nano::f32_mid(), wide = strata::nano::g_act_f16;
    const __m256 zero = _mm256_setzero_ps();
    const __m256i one = _mm256_set1_epi32(1), half = _mm256_set1_epi32(0x7FFF), low = _mm256_set1_epi32(0xFFFF);
    const __m256i high = _mm256_set1_epi32((int) 0xFFFF0000u);
    auto round_bf16 = [&](__m256i u) MX_AVX2 {   // mx_bf16_round
        const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), one);
        return _mm256_and_si256(_mm256_add_epi32(u, _mm256_add_epi32(half, lsb)), high);
    };
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 in = _mm256_loadu_ps(v + i);
        const __m256 pos = _mm256_cmp_ps(in, zero, _CMP_GT_OQ);
        if (_mm256_testz_ps(pos, pos)) { _mm256_storeu_ps(v + i, zero); continue; }
        const __m256 x = _mm256_min_ps(_mm256_mul_ps(_mm256_and_ps(in, pos), _mm256_set1_ps(1.0f / kNanoActClamp)), _mm256_set1_ps(7.9f));
        const __m256 x2 = _mm256_mul_ps(x, x);
        __m256 p = _mm256_set1_ps(-2.76076847742355e-16f);
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(2.00018790482477e-13f));
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-8.60467152213735e-11f));
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(5.12229709037114e-08f));
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(1.48572235717979e-05f));
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(6.37261928875436e-04f));
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(4.89352455891786e-03f));
        p = _mm256_mul_ps(p, x);
        __m256 q = _mm256_set1_ps(1.19825839466702e-06f);
        q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(1.18534705686654e-04f));
        q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(2.26843463243900e-03f));
        q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(4.89352518554385e-03f));
        const __m256i u = _mm256_castps_si256(_mm256_mul_ps(_mm256_set1_ps(kNanoActClamp), _mm256_div_ps(p, q)));
        const __m256i off = _mm256_abs_epi32(_mm256_sub_epi32(_mm256_and_si256(u, low), _mm256_set1_epi32(0x8000)));
        int near_tie = _mm256_movemask_ps(_mm256_and_ps(pos, _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(64), off))));
        if (mid) near_tie = 0;   // one rounding, at the end: a value on its edge may take the other neighbour, as on the cards
        const __m256 c = _mm256_castsi256_ps(mid ? u : round_bf16(u));
        const __m256i sq0 = _mm256_castps_si256(_mm256_mul_ps(c, c)), sq = wide ? sq0 : round_bf16(sq0);
        alignas(32) float in_s[8];
        if (near_tie != 0) _mm256_store_ps(in_s, in);
        _mm256_storeu_ps(v + i, _mm256_and_ps(_mm256_castsi256_ps(sq), pos));
        for (int k = 0; near_tie != 0; ++k, near_tie >>= 1)
            if (near_tie & 1) v[i + k] = mx_clamped_relu2(in_s[k]);
    }
    if (mid && i < n) {   // the last n % 8 through the same eight lanes: a value must not depend on where the pool cut the rows
        alignas(32) float tail[8] = {};
        std::memcpy(tail, v + i, sizeof(float) * (size_t) (n - i));
        mx_clamped_relu2_avx2(tail, 8);
        std::memcpy(v + i, tail, sizeof(float) * (size_t) (n - i));
        return;
    }
    for (; i < n; ++i) v[i] = mx_clamped_relu2(v[i]);
}
#undef MX_AVX2
#endif

// STRATA_NANO_CPU_FAST=0: no software prefetch and the scalar activation (the same values, slower)
bool mx_fast() {
    static const bool on = [] { const char* e = std::getenv("STRATA_NANO_CPU_FAST"); return e == nullptr || e[0] != '0'; }();
    return on;
}

// Rows [r0, r1) of one MXFP4 matrix (row_bytes apart from `w`) against `nt` F32 inputs of K values: y[t][r - r0 + 0]
// via `put(t, r, value)`.  multi: UP's multi-token row for 2..8 tokens; otherwise every token takes the single-row dot.
template <class Put>
void mx_rows(const uint8_t* w, size_t row_bytes, int K, const float* const* x, int nt, int r0, int r1, bool multi,
             Put put) {
#if defined(STRATA_MX_AVX2)
    static const bool avx2 = cpu_avx2_ok(), fast = mx_fast();
    if (avx2) {
        if (multi && nt > 1) {
            const auto row = fast ? mx_row_multi_avx2<true> : mx_row_multi_avx2<false>;
            float om[MAXT];
            for (int r = r0; r < r1; ++r) {
                row(w + (size_t) r * row_bytes, x, nt, K, om);
                for (int t = 0; t < nt; ++t) put(t, r, om[t]);
            }
            return;
        }
        if (nt > 1) {   // WindowInvariant: the single-token arithmetic, weights decoded once per row
            const auto row = fast ? mx_row_multi_inv_avx2<true> : mx_row_multi_inv_avx2<false>;
            float om[MAXT];
            for (int r = r0; r < r1; ++r) {
                row(w + (size_t) r * row_bytes, x, nt, K, om);
                for (int t = 0; t < nt; ++t) put(t, r, om[t]);
            }
            return;
        }
        const auto dot4 = fast ? mx_dot4_avx2<true> : mx_dot4_avx2<false>;
        const size_t ahead = (std::max)(kMxPrefetch, 4 * row_bytes);
        for (int t = 0; t < nt; ++t)
            for (int r = r0; r < r1; r += 4) {
                const int nr = (std::min)(4, r1 - r);
                const uint8_t* rows[4];
                for (int i = 0; i < nr; ++i) rows[i] = w + (size_t) (r + i) * row_bytes;
                float o4[4];
                dot4(rows, nr, x[t], K, o4, ahead);
                for (int i = 0; i < nr; ++i) put(t, r + i, o4[i]);
            }
        return;
    }
#endif
    (void) multi;
    for (int t = 0; t < nt; ++t)
        for (int r = r0; r < r1; ++r) put(t, r, mx_dot_scalar(w + (size_t) r * row_bytes, x[t], K));
}

template <NativeArithmetic Arithmetic>
void nano_up_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0,
                  int r1) {
    const float* x[MAXT];
    for (int t = 0; t < nt; ++t) x[t] = static_cast<const float*>(act[t]);
#if defined(STRATA_MX_AVX2)
    static const bool vec = cpu_avx2_ok() && mx_fast();
    if (vec) {   // the rows first, then their activation eight at a time
        mx_rows(blob + f.up_off, f.gu_row, (int) f.n_embd, x, nt, r0, r1, Arithmetic == NativeArithmetic::Default,
                [ff](int t, int r, float v) { ff[t][r] = v; });
        for (int t = 0; t < nt; ++t) mx_clamped_relu2_avx2(ff[t] + r0, r1 - r0);
        return;
    }
#endif
    mx_rows(blob + f.up_off, f.gu_row, (int) f.n_embd, x, nt, r0, r1, Arithmetic == NativeArithmetic::Default,
            [ff](int t, int r, float v) { ff[t][r] = mx_clamped_relu2(v); });
}

template <NativeArithmetic Arithmetic>
void nano_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out, int r0,
                    int r1) {
    const float* h[MAXT];
    for (int t = 0; t < nt; ++t) h[t] = static_cast<const float*>(hq[t]);
    mx_rows(blob + f.down_off, f.d_row, (int) f.n_ff, h, nt, r0, r1, Arithmetic == NativeArithmetic::Default,
            [out](int t, int r, float v) { out[t][r] = v; });
}

}  // namespace

template <NativeArithmetic Arithmetic>
void native_gu_rows_impl(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1) {
    if (f.gu_type == kMxfp4Type) { nano_up_rows<Arithmetic>(f, blob, act, nt, ff, r0, r1); return; }
    // the multi-token kernels decode the weights once for all tokens: 2.0-2.4x ggml-cpu at three tokens, no faster
    // at one (all are bound by the codebook lookups, ~5 GB/s per core), measured by native_expert_parity.  AVX-512
    // first, then the AVX-2 one (Zen 2/3, Intel 12th-14th gen).  STRATA_NO_IQ512 drops an AVX-512 CPU to the
    // AVX-2 kernel, STRATA_NO_IQ256 drops the AVX-2 kernel; ggml-cpu's single-token vec_dot is reached only with
    // both set (and on a CPU without AVX-512, STRATA_NO_IQ512 changes nothing).
    // 0.2.12 (PR 5120): AVX-512 F/DQ/BW/VL + VNNI is what iq_avx512.cpp runs on (its object holds no VBMI instruction); VBMI is not required.
    static const bool avx512 = cpu_vnni_ok() && std::getenv("STRATA_NO_IQ512") == nullptr;
    // STRATA_NO_IQ256 drops the AVX-2 kernel.  cpu_avx2_ok() is ALSO required: iq_avx2.cpp and kq_avx2.cpp
    // are compiled /arch:AVX2 and use AVX2 and FMA3, so calling them on a CPU without either is an
    // illegal instruction, not a slow path.  The gate sat next to `avx512` above, which does test
    // cpu_avx512_ok(), and that asymmetry is what let a pre-Haswell CPU reach iq256_gu_rows.
    // Without it this falls through to ggml-cpu's vec_dot below, which is compiled for whatever
    // baseline the build selected (AVX1 here) and covers the same types - IQ2_XXS and IQ2_S among
    // them.  That path loops over tokens itself, so it is correct for any `nt`, not just one.
    static const bool avx2 = cpu_avx2_ok() && std::getenv("STRATA_NO_IQ256") == nullptr;
    // The older-CPU tier (STRATA_ISA_FLOOR=avx builds): without it every expert on such a CPU runs on ggml-cpu's
    // scalar _generic dots.  Only where AVX2 is absent, so a modern CPU's rounding never moves (and
    // STRATA_NO_IQ256=1 there still means ggml, as before).  iq_avx1.cpp is compiled for AVX and gated on
    // cpu_avx1_ok().  Measured on an E5-2470 v2 (iq_avx1_parity --bench): 1.2-3.1x ggml's dot from two tokens on,
    // at one token ggml's auto-vectorized generic loop matches the 128-bit kernel - so the same #152 mt_min rule
    // as the AVX-2 kernels, and STRATA_IQ_MT_MIN=1 takes the kernel for one token too (its rows are then
    // independent of the drafting: iq_avx1_parity checks every width bit for bit).
    static const bool avx1 = !cpu_avx2_ok() && cpu_avx1_ok() && std::getenv("STRATA_NO_IQ128") == nullptr;
    // The exact rows are ggml-cpu's AVX2 single-token dot bit for bit, so they need ggml-cpu itself built for AVX2 and
    // not AVX-512 (ggml_cpu_has_*): a STRATA_ISA_FLOOR build runs ggml's AVX1/SSE dots, a native build on an AVX-512 CPU
    // run with STRATA_FORCE_AVX2=1 runs its AVX-512 one, and both round differently (#2215's guard).
    static const bool exact_one = [] {
        const char* v = std::getenv("STRATA_CPU_IQ_ALL_EXACT1");
        return v && v[0] == '1' && v[1] == 0 && flavour_avx2() && !flavour_avx512();
    }();
    // only where ggml's dot runs today (below the #152 multi-token rule): with STRATA_IQ_MT_MIN=1 a lone token keeps the
    // multi-token kernel, so a token's rows still do not depend on how many tokens share its expert
    if (exact_one && nt == 1 && nt < native_gu_mt_min(f.gu_type) && avx2 && !cpu_avx512_ok() &&
        (f.gu_type == 16 || f.gu_type == 17 || f.gu_type == 18 || f.gu_type == 21 || f.gu_type == 22)) {
        static std::once_flag announced;
        std::call_once(announced, [] { std::fprintf(stderr, "strata ab: GATE=STRATA_CPU_IQ_ALL_EXACT1 active=1\n"); });
        iq256_gu_rows_exact_one(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act[0], ff[0], r0, r1);
        return;
    }
    // 0.2.5 (AVX-512 CPUs where a gather is cheap: Intel Sapphire Rapids and later): ONE token of an IQ3_XXS / IQ3_S expert on the
    // 512-bit exact rows, ggml-cpu's single-token AVX2 dot bit for bit with the grid words gathered: 1.3x ggml's dot on a Xeon 8468
    // (x512_bench), the same output.  Where the multi-token rule (#152) already sends one token to the multi-token kernel
    // (STRATA_IQ_MT_MIN=1) that stays; STRATA_NO_IQ512X1=1 turns this off; the first use checks the bits against this ggml.
    static const bool x512_one = avx512 && iq512_gather_on() && std::getenv("STRATA_NO_IQ512X1") == nullptr;
    if (x512_one && nt == 1 && nt < native_gu_mt_min(f.gu_type) && f.tail_off == 0 && (f.gu_type == 18 || f.gu_type == 21) &&
        x512_one_ok(f.gu_type)) {
        const int n1 = (int) f.n_embd;
        float g[64], u[64];
        float* gp[1] = {g};
        float* up[1] = {u};
        for (int c0 = r0; c0 < r1; c0 += 64) {
            const int c1 = std::min(r1, c0 + 64);
            iq512x_rows(f.gu_type, blob + (size_t) c0 * f.gu_row, f.gu_row, n1, act, 1, gp, 0, c1 - c0);
            iq512x_rows(f.gu_type, blob + f.up_off + (size_t) c0 * f.gu_row, f.gu_row, n1, act, 1, up, 0, c1 - c0);
            for (int r = c0; r < c1; ++r) ff[0][r] = (g[r - c0] / (1.f + std::exp(-g[r - c0]))) * u[r - c0];
        }
        return;
    }
    // 0.2.12: IQ4_XS on an AVX-512 CPU used to run on ggml-cpu's dot for every token (the 256-bit kernel below is AVX2-only).  The 512-bit rows sum
    // as that dot sums (the integer lanes, the f16 scale times y.d, eight float lanes, its hsum), so each token's row is ggml's bit for bit
    // at any number of tokens, checked once against this ggml.  STRATA_NO_IQ4XS512=1 keeps ggml's dot; STRATA_IQ4XS512_MIN=N: from N tokens on.
    static const bool iq4xs512 = avx512 && std::getenv("STRATA_NO_IQ4XS512") == nullptr;
    static const int iq4xs512_min = [] { const char* e = std::getenv("STRATA_IQ4XS512_MIN"); return e ? std::atoi(e) : 1; }();
    if (iq4xs512 && f.gu_type == 23 && nt >= iq4xs512_min && f.tail_off == 0 && iq512_reference_ok(23)) {
        iq512_reference_gu_rows(23, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    // 0.2.12, OPT-IN (N): STRATA_IQ512_FUSED_MAX=M (default 0 = off) sums the gate and up rows of an IQ3_XXS / IQ3_S / IQ2_S expert (types
    // STRATA_IQ512_FUSED_TYPES, default 18,21,22) for 2..M tokens in ggml-cpu's order, in one pass over the activations (iq512_fused_gu_rows, checked
    // once against this ggml).  Each token's rows are then what ggml's one-token dot gives it, whatever the group, instead of the 16-lane sums of the
    // default rows: different rounding (N), measured 1.27-1.34x the default rows at 2-3 tokens on Zen 4 and a loss at one token (so one token keeps ggml's dot).
    static const int fused_max = [] { const char* e = std::getenv("STRATA_IQ512_FUSED_MAX"); return e ? std::atoi(e) : 0; }();
    if (fused_max >= 2 && avx512 && nt >= 2 && nt <= fused_max && f.tail_off == 0 && f.gu_type > 0 && f.gu_type < 32) {
        static const unsigned fused_types = [] {
            unsigned m = 0;
            const char* e = std::getenv("STRATA_IQ512_FUSED_TYPES");
            const std::string v = e != nullptr && e[0] != '\0' ? e : "18,21,22";
            size_t at = 0;
            while (at < v.size()) {
                const int t = std::atoi(v.c_str() + at);
                if (t > 0 && t < 32) m |= 1u << t;
                const size_t c = v.find(',', at);
                if (c == std::string::npos) break;
                at = c + 1;
            }
            return m;
        }();
        if (((fused_types >> f.gu_type) & 1u) && iq512f_supported(f.gu_type) && iq512f_ok(f.gu_type)) {
            iq512_fused_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
    }
    const int mt_min = native_gu_mt_min(f.gu_type);   // #152
    const bool singleton_iq = Arithmetic == NativeArithmetic::WindowInvariant && mt_min > 1;
    // Unsloth UD-Q4_K_XL's Q4_K gate/up: the multi-token kernel is bit-exact against ggml's per-token dot (any group
    // size, no #152 rule).  Opt-in, STRATA_KQ256=1: measured no faster in the engine (a window's expert groups hold
    // ~1.4 tokens and the weights stay in L1 across ggml's per-token calls; 1.01-1.13x in native_expert_parity).
    static const bool kq = [] { const char* v = std::getenv("STRATA_KQ256"); return cpu_avx2_ok() && v != nullptr && std::atoi(v) != 0; }();
    // BW-4 (0.2.17): on an AVX-512 VNNI CPU the same rows in 512-bit lanes (kq_avx512.cpp): the integer part of a Q4_K block on vpdpbusd / vpdpwssd, the weights decoded once per row
    // for every token of the group.  Bit-exact against the per-token dot (kq512_ok checks that on first use, per build); STRATA_NO_KQ512=1 never takes them, STRATA_KQ512_MIN=N: from N tokens on (default 8 = the prompt share's jobs; the 2-7 token groups of a decode window ran 1-6% slower on the rows at floors 3 and 4 on a Xeon 8352V, level at 8).
    static const bool kq512 = cpu_avx512_ok() && std::getenv("STRATA_NO_KQ512") == nullptr;
    static const int kq512_min = [] { const char* e = std::getenv("STRATA_KQ512_MIN"); return e ? std::atoi(e) : 8; }();
    static const bool kq512_gu_ok = kq512 && kq512_ok(12);   // (checked once: the check takes a mutex, and this runs on every pool thread for every row range)
    if (kq512_gu_ok && f.gu_type == 12 && nt >= kq512_min && (Arithmetic == NativeArithmetic::Default || flavour_avx2())) {
        kq512_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    // KQ matches the ggml AVX2/FMA dot; other builds keep their own singleton arithmetic.
    if (kq && f.gu_type == 12 && nt >= 2 &&
        (Arithmetic == NativeArithmetic::Default || (flavour_avx2()))) {   // one token: ggml's own dot below (the same bits, less overhead)
        kq256_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    // The trellis types (TQ2_T / TQK6 / TQK7): Strata's own kernels (tq_cpu.hpp), for every group size - they decode
    // a block once for all the tokens and give each token the same bits whatever the group (no #152 rule needed).
    if (tq_rows_own(f.gu_type)) {
        tq_gu_rows(tq_isa(), f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    // A format with only an AVX-2 kernel (IQ4_XS, #415) takes it on AVX-2 CPUs only: an AVX-512 CPU keeps ggml-cpu for
    // it, as before (its rows would round differently).  Each kernel only for the formats it implements: falling
    // through an empty switch would leave ff unwritten instead of falling back to ggml-cpu.
    static const bool cpu512 = cpu_vnni_ok();
    if (nt >= mt_min && (iq512_supported(f.gu_type) || (!cpu512 && iq256_supported(f.gu_type)))) {
        if (singleton_iq) {
#if defined(__x86_64__) || defined(_M_X64)
            if (avx512 && flavour_avx2() &&
                (f.gu_type == 18 || f.gu_type == 21 || f.gu_type == 22) && iq512_reference_ok(f.gu_type)) {
                iq512_reference_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
                return;
            }
#endif
            // Otherwise use the singleton dot below, keeping its row-major weight reuse across tokens.
        } else {
            if (avx512 && iq512_supported(f.gu_type)) {
                iq512_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
                return;
            }
            if (avx2 && iq256_supported(f.gu_type)) {
                iq256_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
                return;
            }
        }
    }
    if (!singleton_iq && avx1 && nt >= mt_min && iq128_supported(f.gu_type)) {
        iq128_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    const int n = (int) f.n_embd;
    // NVFP4: the per-expert global scales from the blob's tail (1 and 1 otherwise). s_down goes on the down output:
    // folded into up it left the hidden near 1e-5, whose Q8_0 block scale is an FP16 subnormal (expert error 2-12%)
    float sg = 1.f, su = 1.f;
    if (f.tail_off) {
        float tail[4];
        std::memcpy(tail, blob + f.tail_off, sizeof tail);
        sg = tail[0];
        su = tail[1];
    }
    // NVFP4 in 512-bit lanes: ggml's arithmetic, blocks decoded once per window; 1.8x at one token, 3.7x at seven
    // (nvfp4_avx512_parity). STRATA_NO_NVFP4_512 falls back to ggml-cpu.
    static const bool nvfp4_512 = cpu_avx512_ok() && std::getenv("STRATA_NO_NVFP4_512") == nullptr;
    if (f.gu_type == kNvfp4Type && nvfp4_512 && nvfp4_512_fits(n)) {
        nvfp4_512_gu_rows(blob, f.gu_row, f.up_off, n, act, nt, ff, r0, r1, sg, su);
        return;
    }
    // Without AVX-512: the same rows in 256-bit lanes, bit-equal to ggml-cpu's AVX2 dot below; 2.0-2.4x it at 4-8
    // tokens, 2x under DRAM load with 6 threads (nvfp4_avx512_parity). STRATA_NO_NVFP4_256 falls back to ggml-cpu.
    static const bool nvfp4_256 = cpu_avx2_ok() && std::getenv("STRATA_NO_NVFP4_256") == nullptr;
    if (f.gu_type == kNvfp4Type && nvfp4_256 && nvfp4_256_fits(n)) {
        nvfp4_256_gu_rows(blob, f.gu_row, f.up_off, n, act, nt, ff, r0, r1, sg, su);
        return;
    }
    const Tr dot = traits(f.gu_type);
#if defined(STRATA_OWN_CPU_QUANT)
    static const int x4_mode = strata::quant::dot_x4_mode(std::getenv("STRATA_DOT_X4"), std::getenv("STRATA_NO_DOT_X4"));   // 0.2.23: on from 2 tokens, off for 1 (dot_x4_policy.hpp; #6552, #7075)
    const strata::quant::DotX4Kernel* x4 =
        (strata::quant::dot_x4_enabled(x4_mode, nt) && (Arithmetic == NativeArithmetic::Default || flavour_avx2()))
            ? strata::quant::dot_x4_kernel((strata::quant::Type) f.gu_type, strata::quant::Arith::Avx2)
            : nullptr;
#endif
    // BW-G: the weights a few rows ahead are requested while this row is computed (row_prefetch.hpp); the same bits
    const int pf_rows = row_pf_bytes() > 0 ? (int) ((size_t) (row_pf_bytes() + (int) f.gu_row - 1) / f.gu_row) : 0;
    const int pf_hint = row_pf_hint();
    if (pf_rows > 0 && row_pf_prologue() != 0)
        for (int k = 0; k < pf_rows && r0 + k < r1; ++k) {
            row_prefetch_range(blob + (size_t) (r0 + k) * f.gu_row, f.gu_row, pf_hint);
            row_prefetch_range(blob + f.up_off + (size_t) (r0 + k) * f.gu_row, f.gu_row, pf_hint);
        }
    int r = r0;
#if defined(STRATA_OWN_CPU_QUANT)
    if (x4 != nullptr) {
        for (; r + 4 <= r1; r += 4) {
            const uint8_t* gr = blob + (size_t) r * f.gu_row;
            const uint8_t* ur = blob + f.up_off + (size_t) r * f.gu_row;
            for (int t = 0; t < nt; ++t) {
                float g4[4], u4[4];
                x4->fn(n, g4, gr, f.gu_row, act[t]);
                x4->fn(n, u4, ur, f.gu_row, act[t]);
                for (int k = 0; k < 4; ++k) {
                    const float gs = g4[k] * sg;
                    const float us = u4[k] * su;
                    ff[t][r + k] = (gs / (1.f + std::exp(-gs))) * us;
                }
            }
        }
    }
#endif
    for (; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * f.gu_row;
        const uint8_t* ur = blob + f.up_off + (size_t) r * f.gu_row;
        if (pf_rows > 0 && r + pf_rows < r1) {
            row_prefetch_range(gr + (size_t) pf_rows * f.gu_row, f.gu_row, pf_hint);
            row_prefetch_range(ur + (size_t) pf_rows * f.gu_row, f.gu_row, pf_hint);
        }
        for (int t = 0; t < nt; ++t) {
            // g and u are read back after both calls (so the up row's dot starts while the gate row's result is still on its way)
            // and each with its own 4-byte load: GCC on arm64 put them side by side and read both with one 8-byte ldp, a load
            // that the two dots' separate 4-byte stores cannot forward to, so every row pair stalled until the stores drained
            // (OWN-2N2: 2% of the Spark's gate/up time with the quant layer's 4-argument dot).  A volatile access is never
            // paired.  The same arithmetic, the same bits.
            float g = 0.f, u = 0.f;
            dot.dot(n, &g, gr, act[t]);
            dot.dot(n, &u, ur, act[t]);
            const float gs = *static_cast<volatile const float*>(&g) * sg;
            const float us = *static_cast<volatile const float*>(&u) * su;
            ff[t][r] = (gs / (1.f + std::exp(-gs))) * us;
        }
    }
}

template <NativeArithmetic Arithmetic>
void native_down_rows_impl(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1) {
    if (f.d_type == kMxfp4Type) { nano_down_rows<Arithmetic>(f, blob, hq, nt, out, r0, r1); return; }
    // IQ4_NL down rows: the AVX-2 multi-token kernel decodes the nibbles and absolutises the weights once per
    // block instead of once per token; ggml-cpu's dot is single-token.  STRATA_NO_IQ4NL falls back to it.
    static const bool iq4nl_mt = std::getenv("STRATA_NO_IQ4NL") == nullptr;
    static const int mt_min = [] { const char* e = std::getenv("STRATA_IQ_MT_MIN"); return e ? std::atoi(e) : 2; }();
    static const bool kq = [] { const char* v = std::getenv("STRATA_KQ256"); return v != nullptr && std::atoi(v) != 0; }();
    // Both multi-token kernels below are /arch:AVX2 translation units (kq_avx2.cpp and iq_avx2.cpp),
    // so a CPU without AVX2 has to reach ggml-cpu's vec_dot instead - same reasoning as the gate/up
    // rows above, where `avx512` tested cpu_avx512_ok() and `avx2` did not.
    if (tq_rows_own(f.d_type)) {   // the trellis types, as in native_gu_rows
        tq_rows(tq_isa(), f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    // BW-4: Q5_1 / Q8_0 down rows in 256-bit VNNI lanes with the weights decoded once per row (kq_avx512.cpp), bit-exact (kq512_ok), as the Q4_K gate/up rows in native_gu_rows
    static const bool kq512 = cpu_avx512_ok() && std::getenv("STRATA_NO_KQ512") == nullptr;
    static const int kq512_min = [] { const char* e = std::getenv("STRATA_KQ512_MIN"); return e ? std::atoi(e) : 8; }();
    static const bool kq512_q51_ok = kq512 && kq512_ok(7), kq512_q80_ok = kq512 && kq512_ok(8);   // (checked once, see native_gu_rows)
    if (((f.d_type == 7 && kq512_q51_ok) || (f.d_type == 8 && kq512_q80_ok)) && nt >= kq512_min && (Arithmetic == NativeArithmetic::Default || flavour_avx2())) {
        kq512_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    if (cpu_avx2_ok() && kq && nt >= 2 && (f.d_type == 7 || f.d_type == 8) &&
        (Arithmetic == NativeArithmetic::Default || (flavour_avx2()))) {   // Q5_1 / Q8_0 down: bit-exact, any group size
        kq256_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    // 0.2.12: Q5_0 down rows (ggml-cpu's dot, once a token) in 512-bit lanes, the same bits (q50_512_ok checks that on first use): the weights
    // of a block pair are decoded once for all the tokens.  STRATA_NO_Q50_512=1 keeps ggml's dot; STRATA_Q50_512_MIN=N: from N tokens on (default 2).
    static const bool q50_512 = cpu_vnni_ok() && std::getenv("STRATA_NO_Q50_512") == nullptr;
    static const int q50_min = [] { const char* e = std::getenv("STRATA_Q50_512_MIN"); return e ? std::atoi(e) : 2; }();
    if (q50_512 && f.d_type == 6 && nt >= q50_min && f.tail_off == 0 && q50_512_ok()) {
        q50_512_down_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    if (cpu_avx2_ok() && nt >= mt_min && f.d_type == 20 && iq4nl_mt) {   // #152: the same rule as the gate/up rows
        if (Arithmetic == NativeArithmetic::Default || mt_min <= 1) {
            iq4nl256_down_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
            return;
        }
#if defined(__x86_64__) || defined(_M_X64)
        if (flavour_avx2() && iq4nl_reference_ok()) {
            iq4nl_reference_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
            return;
        }
#endif
    }
    // the older-CPU tier: IQ4_NL and Q2_0 down rows in 128-bit (ggml-cpu's dots for both are scalar here)
    static const bool avx1 = !cpu_avx2_ok() && cpu_avx1_ok() && std::getenv("STRATA_NO_IQ128") == nullptr;
    if (avx1 && iq128_down_supported(f.d_type)) {
        iq128_down_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    const int n = (int) f.n_ff;
    float sd = 1.f;                                   // NVFP4: the expert's s_down (see native_gu_rows)
    if (f.tail_off) std::memcpy(&sd, blob + f.tail_off + 2 * sizeof(float), sizeof sd);
    static const bool nvfp4_512 = cpu_avx512_ok() && std::getenv("STRATA_NO_NVFP4_512") == nullptr;
    if (f.d_type == kNvfp4Type && nvfp4_512 && nvfp4_512_fits(n)) {
        nvfp4_512_rows(blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1, sd);
        return;
    }
    static const bool nvfp4_256 = cpu_avx2_ok() && std::getenv("STRATA_NO_NVFP4_256") == nullptr;   // see above
    if (f.d_type == kNvfp4Type && nvfp4_256 && nvfp4_256_fits(n)) {
        nvfp4_256_rows(blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1, sd);
        return;
    }
    const Tr dot = traits(f.d_type);
#if defined(STRATA_OWN_CPU_QUANT)
    static const int x4_mode = strata::quant::dot_x4_mode(std::getenv("STRATA_DOT_X4"), std::getenv("STRATA_NO_DOT_X4"));   // see native_gu_rows_impl
    const strata::quant::DotX4Kernel* x4 =
        (strata::quant::dot_x4_enabled(x4_mode, nt) && (Arithmetic == NativeArithmetic::Default || flavour_avx2()))
            ? strata::quant::dot_x4_kernel((strata::quant::Type) f.d_type, strata::quant::Arith::Avx2)
            : nullptr;
#endif
    const int pf_rows = row_pf_bytes() > 0 ? (int) ((size_t) (row_pf_bytes() + (int) f.d_row - 1) / f.d_row) : 0;
    const int pf_hint = row_pf_hint();
    if (pf_rows > 0 && row_pf_prologue() != 0)
        for (int k = 0; k < pf_rows && r0 + k < r1; ++k)
            row_prefetch_range(blob + f.down_off + (size_t) (r0 + k) * f.d_row, f.d_row, pf_hint);
    int r = r0;
#if defined(STRATA_OWN_CPU_QUANT)
    if (x4 != nullptr) {
        for (; r + 4 <= r1; r += 4) {
            const uint8_t* dr = blob + f.down_off + (size_t) r * f.d_row;
            for (int t = 0; t < nt; ++t) {
                float s4[4];
                x4->fn(n, s4, dr, f.d_row, hq[t]);
                for (int k = 0; k < 4; ++k) out[t][r + k] = s4[k] * sd;
            }
        }
    }
#endif
    for (; r < r1; ++r) {
        const uint8_t* dr = blob + f.down_off + (size_t) r * f.d_row;
        if (pf_rows > 0 && r + pf_rows < r1) row_prefetch_range(dr + (size_t) pf_rows * f.d_row, f.d_row, pf_hint);
        for (int t = 0; t < nt; ++t) {
            float s = 0.f;
            dot.dot(n, &s, dr, hq[t]);
            out[t][r] = s * sd;
        }
    }
}

// Keep one dispatch implementation: only width-sensitive IQ kernels need a different arithmetic path.
// Already invariant kernels (including NVFP4) retain their shared decoding and scale handling.
void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt,
                    float* const* ff, int r0, int r1) {
    native_gu_rows_impl<NativeArithmetic::Default>(f, blob, act, nt, ff, r0, r1);
}

void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt,
                      float* const* out, int r0, int r1) {
    native_down_rows_impl<NativeArithmetic::Default>(f, blob, hq, nt, out, r0, r1);
}

void native_gu_rows_invariant(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt,
                              float* const* ff, int r0, int r1) {
    native_gu_rows_impl<NativeArithmetic::WindowInvariant>(f, blob, act, nt, ff, r0, r1);
}

void native_down_rows_invariant(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt,
                                float* const* out, int r0, int r1) {
    native_down_rows_impl<NativeArithmetic::WindowInvariant>(f, blob, hq, nt, out, r0, r1);
}

}  // namespace strata::kernels::cpu
