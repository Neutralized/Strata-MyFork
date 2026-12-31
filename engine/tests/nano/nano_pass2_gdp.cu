// tests/nano/nano_pass2_gdp.cu - nano_bits_parity's part "pass2": the SSM's recurrence, which requests a step's inputs during the step before,
// against the kernel before (0ddcef02a, copied verbatim), a window's recurrence with the gated norm in it against the two launches, and the
// time of all.  Compiled with the engine's options for these kernels
// (cmake/strata_gpu_engine.cmake).
#include "nano_kernels.cuh"
#include "nano_pass2.hpp"
#include "strata/nano/act16.hpp"
#include "strata/nano/f32_mid.hpp"
#include "../../src/kernels/cuda/lane_ops.cuh"

#pragma clang fp contract(fast) reciprocal(on)

namespace nano_pass2_before {
using namespace strata::nano::nk;
namespace lanes = strata::kernels::lanes;
__device__ __forceinline__ float nc_bf16_to_f32_dev(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    uint16_t raw;
    memcpy(&raw, &x, 2);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
#endif
}

__device__ __forceinline__ __nv_bfloat16 nc_f32_to_bf16_dev(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16(x);
#else
    uint32_t i = __float_as_uint(x);
    uint16_t raw = ((i & 0x7FFFFFFFu) > 0x7F800000u)
        ? static_cast<uint16_t>((i >> 16) | 64u)
        : static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, 2);
    return out;
#endif
}

__device__ __forceinline__ float2 nc_bf162_to_f32x2_dev(uint32_t pair_bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 b2;
    memcpy(&b2, &pair_bits, 4);
    return __bfloat1622float2(b2);
#else
    float2 r;
    r.x = __uint_as_float((pair_bits & 0xFFFFu) << 16);
    r.y = __uint_as_float(pair_bits & 0xFFFF0000u);
    return r;
#endif
}
__device__ __forceinline__ float nano_bits_half(uint32_t b) {
    const uint16_t r = (uint16_t) b;
    __half h;
    memcpy(&h, &r, 2);
    return __half2float(h);
}
__device__ __forceinline__ float2 nano_ld162(uint32_t pair, bool f16) {
    return f16 ? make_float2(nano_bits_half(pair & 0xFFFFu), nano_bits_half(pair >> 16)) : nc_bf162_to_f32x2_dev(pair);
}
__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float d_softplus(float x) {
    return (x <= 20.0f) ? log1pf(expf(x)) : x;
}
__device__ __forceinline__ float gdp_gate(const __nv_bfloat16* p, int64_t i, unsigned f32) {
    return (f32 & 1u) ? reinterpret_cast<const float*>(p)[i] : nc_bf16_to_f32_dev(p[i]);
}
template <int R, int FMT, bool OUT>   // OUT false (a commit): the state only, neither q nor out is touched
__global__ void __launch_bounds__(256 / R) k_gdp_recurrence_warp128x8(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, 3, 128] or [T, 3, H, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, 3, dv] or [T, 3, H, dv]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, 3] or [T, 3, H]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, dv, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, dv]
    int T, int H, int dv, float decay_lower_bound,
    float* __restrict__ ssm_hist, bool neg_exp_a_prebaked, bool hh_outer, bool ro, unsigned f32) {   // NANO: ro = state not written; f32: 1 = decay / beta are F32, 2 = out is F32, 4 = q / k / v are fp16
    constexpr int HH = 3, SH = lanes::tshift<4>(), SR = lanes::tshift<R>();
    const unsigned fmt = FMT >= 0 ? (unsigned) FMT : f32;
    const bool h16 = (fmt & 4u) != 0;
    const int h    = blockIdx.x;
    const int lane = threadIdx.x & 31;   // 0..31: each lane owns 4 consecutive dk elems
    const int dv0  = blockIdx.y * 8 + (threadIdx.x >> 5) * R;

    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (int64_t)h * dv * 128);
    float4 s[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) s[r] = head_state4[(int64_t)(dv0 + r) * 32 + lane];

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);
    const int64_t kh0 = hh_outer ? h : (int64_t)h * HH, kh_step = hh_outer ? H : 1;   // k, v, beta: a step's reflectors

    for (int t = 0; t < T; ++t) {
        const float d_raw = gdp_gate(decay_raw, (int64_t)t * H + h, fmt);
        uint2 xb[HH + 1];   // the step's vectors: reflectors 0 .. 2, then q
        uint32_t vb[HH][R / 2];
        float b_raw[HH];
        #pragma unroll
        for (int hh = 0; hh < HH; ++hh) {
            const int64_t kh_idx = (int64_t)t * HH * H + kh0 + hh * kh_step;
            xb[hh] = reinterpret_cast<const uint2*>(k + kh_idx * 128)[lane];
            b_raw[hh] = gdp_gate(beta_raw, kh_idx, fmt);
            const uint32_t* vp = reinterpret_cast<const uint32_t*>(v + kh_idx * dv + dv0);
            #pragma unroll
            for (int r = 0; r < R / 2; ++r) vb[hh][r] = vp[r];
        }
        if constexpr (OUT) xb[HH] = reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128)[lane];

        const float d_in = d_raw + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
        #pragma unroll
        for (int r = 0; r < R; ++r) { s[r].x *= decay_f; s[r].y *= decay_f; s[r].z *= decay_f; s[r].w *= decay_f; }

        float4 x[HH + 1];
        float nsq[HH + 1];
        nsq[HH] = 0.0f;
        #pragma unroll
        for (int hh = 0; hh < HH + (OUT ? 1 : 0); ++hh) {
            const float2 x01 = nano_ld162(xb[hh].x, h16), x23 = nano_ld162(xb[hh].y, h16);
            x[hh] = make_float4(x01.x, x01.y, x23.x, x23.y);
            nsq[hh] = x01.x * x01.x + x01.y * x01.y + x23.x * x23.x + x23.y * x23.y;
        }
        const float inv = rsqrtf(lanes::tsum<4>(nsq, lane) + 1e-6f);   // vector lane >> SH's

        #pragma unroll
        for (int hh = 0; hh < HH; ++hh) {
            const float kinv = lanes::lane_read(inv, hh << SH);
            const float kx = x[hh].x * kinv, ky = x[hh].y * kinv, kz = x[hh].z * kinv, kw = x[hh].w * kinv;
            float kv[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) kv[r] = s[r].x * kx + s[r].y * ky + s[r].z * kz + s[r].w * kw;
            const float kvs = lanes::tsum<R>(kv, lane);
            const float beta_f = d_sigmoid(b_raw[hh]);
            #pragma unroll
            for (int r = 0; r < R; r += 2) {
                const float2 vf = nano_ld162(vb[hh][r >> 1], h16);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float d = ((i ? vf.y : vf.x) - lanes::lane_read(kvs, (r + i) << SR)) * beta_f;
                    float4& y = s[r + i];
                    y.x = fmaf(d, kx, y.x); y.y = fmaf(d, ky, y.y); y.z = fmaf(d, kz, y.z); y.w = fmaf(d, kw, y.w);
                }
            }
        }

        if constexpr (OUT) {
            const float qinv = lanes::lane_read(inv, HH << SH) * q_scale;
            const float qx = x[HH].x * qinv, qy = x[HH].y * qinv, qz = x[HH].z * qinv, qw = x[HH].w * qinv;
            float o[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) o[r] = s[r].x * qx + s[r].y * qy + s[r].z * qz + s[r].w * qw;
            const float ov = lanes::tsum<R>(o, lane);
            if ((lane & ((1 << SR) - 1)) == 0) {
                const int64_t at = ((int64_t)t * H + h) * dv + dv0 + (lane >> SR);
                if (fmt & 2u) reinterpret_cast<float*>(out)[at] = ov;
                else out[at] = nc_f32_to_bf16_dev(ov);
            }
        }
        if (FMT < 0 && ssm_hist != nullptr) {
            float4* hist4 = reinterpret_cast<float4*>(ssm_hist + ((int64_t)t * H + h) * dv * 128);
            #pragma unroll
            for (int r = 0; r < R; ++r) hist4[(int64_t)(dv0 + r) * 32 + lane] = s[r];
        }
    }

    if (ro) return;   // NANO
    #pragma unroll
    for (int r = 0; r < R; ++r) head_state4[(int64_t)(dv0 + r) * 32 + lane] = s[r];
}
}  // namespace nano_pass2_before

using namespace strata::nano::nk;
namespace {
using bf = __nv_bfloat16;
constexpr int HD = 24, DK = 128, DV = 64, HH = 3;
struct Gdp {   // a layer's inputs, T rows
    bf *q, *k, *v; float *dec, *bet, *a, *bias, *state; bf *dec16, *bet16;
    bf *z, *w;   // the gate rows and the norm's weights
    const float* state0;
};
Gdp make(nano_pass2::Rig& g, int T, int kind, bool half, const std::vector<float>* st0 = nullptr) {
    Gdp d;
    const size_t t = (size_t) T;
    d.q = (bf*) g.up(g.to16(g.gen(t * HD * DK, 1.0f, kind), half)); d.k = (bf*) g.up(g.to16(g.gen(t * HH * HD * DK, 1.0f, kind), half)); d.v = (bf*) g.up(g.to16(g.gen(t * HH * HD * DV, 1.0f, kind), half));
    const auto dc = g.gen(t * HD, kind == 2 ? 30.0f : 1.0f, kind), be = g.gen(t * HH * HD, 1.0f, kind);
    d.dec = g.up(dc); d.bet = g.up(be); d.dec16 = (bf*) g.up(g.to16(dc, false)); d.bet16 = (bf*) g.up(g.to16(be, false));
    auto al = g.gen(HD, 0.3f); for (float& x : al) x = -std::exp(x - 3.0f);
    d.a = g.up(al); d.bias = g.up(g.gen(HD, 0.5f));
    const auto s = st0 ? *st0 : g.gen((size_t) HD * DV * DK, 1.0f, kind == 3 ? 2 : kind);
    d.state0 = g.up(s); d.state = g.up(s);
    d.z = (bf*) g.up(g.to16(g.gen(t * HD * DV, 1.0f, kind), half)); d.w = (bf*) g.up(g.to16(g.gen((size_t) HD * DV, 1.0f), false));
    return d;
}
template <int R, int FMT, bool OUT>
void before(const Gdp& d, bf* out, int T, float* hist, bool ro, unsigned f, cudaStream_t st) {
    const bool wide = (f & 1u) != 0;
    nano_pass2_before::k_gdp_recurrence_warp128x8<R, FMT, OUT><<<dim3(HD, DV / 8), 256 / R, 0, st>>>(OUT ? d.q : nullptr, d.k, d.v, wide ? (bf*) d.dec : d.dec16, wide ? (bf*) d.bet : d.bet16, d.a, d.bias,
        d.state, out, T, HD, DV, -1e30f, hist, true, true, ro, f | (nano_act_f16() ? 4u : 0u));
}
void now(const Gdp& d, bf* out, int T, float* hist, bool ro, unsigned f, cudaStream_t st) {
    const bool wide = (f & 1u) != 0;
    nc_gdp_recurrence(out ? d.q : nullptr, d.k, d.v, wide ? (bf*) d.dec : d.dec16, wide ? (bf*) d.bet : d.bet16, d.a, d.bias, d.state, out, T, HD, DK, DV, HH, -1e30f, st, hist, true, true, ro, f);
}
void norm(const Gdp& d, const float* o, bf* gated, int T, cudaStream_t st) { nc_gdp_o_norm_gated((const bf*) o, d.z, d.w, gated, T, HD, DV, 1e-5f, st, nullptr, true); }
bool joined(const Gdp& d, float* o, bf* gated, uint32_t* arrived, int T, cudaStream_t st) {
    return nano_gdp_recurrence_norm(d.q, d.k, d.v, d.dec, d.bet, d.a, d.bias, d.state, o, d.z, d.w, gated, arrived, T, HD, DK, DV, HH, -1e30f, 1e-5f, st);
}
}  // namespace
namespace nano_step3b_before::nk {   // nano_step3b_kernels_before.cu: the gated norm of an earlier build
void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z, const __nv_bfloat16* w, __nv_bfloat16* out, int T, int n_heads, int head_v_dim, float eps,
                         cudaStream_t stream, uint8_t* out_act_q8, bool x32);
}

int nano_pass2_gdp() {
    nano_pass2::Rig g;
    const bool act = strata::nano::g_act_f16; const int mid = strata::nano::g_f32_mid;
    const size_t SB = (size_t) HD * DV * DK * 4;
    for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 16, 33, 512, 4096}) for (int kind = 0; kind < 4; ++kind) {
        if (T == 4096 && kind != 0 && kind != 3) continue;
        strata::nano::g_act_f16 = true;
        Gdp d = make(g, T, kind, true);
        bf* out = (bf*) g.alloc((size_t) T * HD * DV * 4);
        const nano_pass2::Rig::Out st{d.state, SB, g.F32, d.state0}, o{out, (size_t) T * HD * DV * 4, g.F32, nullptr};
        const int n = T <= 8 ? 4 : 1;
        g.same("recurrence, window", {st, o}, [&] { before<4, 7, true>(d, out, T, nullptr, true, 3u, g.st); }, [&] { now(d, out, T, nullptr, true, 3u, g.st); }, n);
        g.same("recurrence, prompt", {st, o}, [&] { before<4, 7, true>(d, out, T, nullptr, false, 3u, g.st); }, [&] { now(d, out, T, nullptr, false, 3u, g.st); }, n);
        g.same("recurrence, commit", {st}, [&] { before<4, 5, false>(d, nullptr, T, nullptr, false, 1u, g.st); }, [&] { now(d, nullptr, T, nullptr, false, 1u, g.st); }, n);
        if (T > 33) { g.release(); continue; }
        nano_gdp_rows_set(2);
        g.same("recurrence, two rows a wave", {st, o}, [&] { before<2, 7, true>(d, out, T, nullptr, false, 3u, g.st); }, [&] { now(d, out, T, nullptr, false, 3u, g.st); });
        g.same("commit, two rows a wave", {st}, [&] { before<2, 5, false>(d, nullptr, T, nullptr, false, 1u, g.st); }, [&] { now(d, nullptr, T, nullptr, false, 1u, g.st); });
        nano_gdp_rows_set(0);
        float* hist = (float*) g.alloc(SB * T);
        const nano_pass2::Rig::Out h{hist, SB * T, g.F32, nullptr}, o16{out, (size_t) T * HD * DV * 2, g.BF16, nullptr};
        g.same("recurrence with its history", {st, o, h}, [&] { before<4, -1, true>(d, out, T, hist, false, 3u, g.st); }, [&] { now(d, out, T, hist, false, 3u, g.st); });
        strata::nano::g_act_f16 = false;   // the general kernel: bf16 rows and gates
        Gdp b = make(g, T, kind, false);
        const nano_pass2::Rig::Out sb{b.state, SB, g.F32, b.state0};
        g.same("recurrence, bf16", {sb, o16}, [&] { before<4, -1, true>(b, out, T, nullptr, false, 0u, g.st); }, [&] { now(b, out, T, nullptr, false, 0u, g.st); });
        g.same("commit, bf16", {sb}, [&] { before<4, -1, false>(b, nullptr, T, nullptr, false, 0u, g.st); }, [&] { now(b, nullptr, T, nullptr, false, 0u, g.st); });
        g.release();
    }
    g.report("recurrence");
    strata::nano::g_act_f16 = true;
    {   // the gated norm inside: one set of counters over all launches, close to where they wrap around
        uint32_t* arrived = g.up(std::vector<uint32_t>((size_t) HD, 0xffffff00u)); std::vector<void*> keep; keep.swap(g.held);
        for (int T = 1; T <= 15; ++T) for (int kind = 0; kind < 4; ++kind) {
            Gdp d = make(g, T, kind, true);
            float* o = (float*) g.alloc((size_t) T * HD * DV * 4); bf* gated = (bf*) g.alloc((size_t) T * HD * DV * 2);
            const std::vector<nano_pass2::Rig::Out> all = {{d.state, SB, g.F32, d.state0}, {o, (size_t) T * HD * DV * 4, g.F32, nullptr}, {gated, (size_t) T * HD * DV * 2, g.HALF, nullptr}};
            const auto one = [&] { if (!joined(d, o, gated, arrived, T, g.st)) ++g.bad; };
            g.same("recurrence and gated norm", all, [&] { before<4, 7, true>(d, (bf*) o, T, nullptr, true, 3u, g.st); nano_step3b_before::nk::nc_gdp_o_norm_gated((bf*) o, d.z, d.w, gated, T, HD, DV, 1e-5f, g.st, nullptr, true); }, one, T <= 4 ? 60 : 10);
            g.same("recurrence, then gated norm", all, [&] { now(d, (bf*) o, T, nullptr, true, 3u, g.st); norm(d, o, gated, T, g.st); }, one);
            g.release();
        }
        const auto c = g.result({{arrived, (size_t) HD * 4, g.RAW, nullptr}});
        for (int h = 0; h < HD; ++h) { uint32_t u; std::memcpy(&u, &c[(size_t) h * 4], 4); if (u % 16 != 0) { ++g.bad; std::printf("pass2 the counter of head %d stands at %u\n", h, u); } }
        g.held.swap(keep); g.release();
    }
    g.report("recurrence and gated norm");
    {   // us, over 32 layers' states and inputs in turn
        const int L = 32; std::vector<Gdp> w; for (int l = 0; l < L; ++l) w.push_back(make(g, 3, 0, true));
        bf* out = (bf*) g.alloc((size_t) 3 * HD * DV * 4);
        for (int T : {1, 2, 3}) {
            const double a0 = g.us([&](int l) { before<4, 7, true>(w[l], out, T, nullptr, true, 3u, g.st); }, L), a1 = g.us([&](int l) { now(w[l], out, T, nullptr, true, 3u, g.st); }, L);
            bf* gated = (bf*) g.alloc((size_t) T * HD * DV * 2); uint32_t* arrived = (uint32_t*) g.alloc((size_t) HD * 4);
            const double n0 = g.us([&](int l) { before<4, 7, true>(w[l], out, T, nullptr, true, 3u, g.st); norm(w[l], (float*) out, gated, T, g.st); }, L), n1 = g.us([&](int l) { now(w[l], out, T, nullptr, true, 3u, g.st); norm(w[l], (float*) out, gated, T, g.st); }, L),
                         n2 = g.us([&](int l) { (void) joined(w[l], (float*) out, gated, arrived, T, g.st); }, L);
            std::printf("pass2 recurrence and gated norm us, T %d: two launches %.2f, with the inputs ahead %.2f, one launch %.2f\n", T, n0, n1, n2);
            const double c0 = g.us([&](int l) { before<4, 5, false>(w[l], nullptr, T, nullptr, false, 1u, g.st); }, L), c1 = g.us([&](int l) { now(w[l], nullptr, T, nullptr, false, 1u, g.st); }, L);
            std::printf("pass2 recurrence us, T %d: window %.2f -> %.2f, commit %.2f -> %.2f\n", T, a0, a1, c0, c1);
        }
        g.release();
    }
    for (int T : {512, 4096}) {
        Gdp d = make(g, T, 0, true); bf* out = (bf*) g.alloc((size_t) T * HD * DV * 4);
        const double a = g.us([&](int) { before<4, 7, true>(d, out, T, nullptr, false, 3u, g.st); }, 2), b = g.us([&](int) { now(d, out, T, nullptr, false, 3u, g.st); }, 2);
        std::printf("pass2 recurrence us, a prompt's %d rows: %.0f -> %.0f\n", T, a, b);
        g.release();
    }
    strata::nano::g_act_f16 = act; strata::nano::g_f32_mid = mid;
    return g.bad;
}
