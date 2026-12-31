// dec_recurrent.cu - see dec_recurrent.hpp.
//
// A block is one value head of one state: 16 waves, 4 row groups (32 of the state's 128 rows each) of 128 columns.  Row group 0 / 1 / 2
// convolve the head's q / k / v channels of all rows at once into local memory; the state's 128 values a thread needs stay in registers
// from then on.  The rows follow each other with one local barrier a row.  The outputs of all rows are normed and gated together at the end.
#include "strata/kernels/dec_recurrent.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cstdio>
#include <cstdlib>

#include "dec_lanes.cuh"

namespace strata::kernels {

#if STRATA_DEC_AMD
#pragma clang fp contract(off)
namespace {
using namespace dec;

constexpr int S = 128, RG = 4, RPG = S / RG;
static_assert(S == strata::core::kCompiledGeometry.ssm_state_size, "dec_recurrent is compiled for a state of 128");
constexpr float kRsqrtS = 0.08838834764831844055f;   // 1 / sqrt(128)

struct RcArgs { DecRecurrentArgs a; DecRecurrent g[kDecRecurrentGroups]; };

// MT: rows of the state in this launch (n <= MT when not EXACT); OT: rows with an output
template <int MT, int OT, bool EXACT>
__global__ void __launch_bounds__(S * RG) dec_recurrent_kernel(const RcArgs p) {
    const DecRecurrentArgs& a = p.a;
    const DecRecurrent& g = p.g[blockIdx.y];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, lane = col & 31, w4 = col >> 5;
    const int n = EXACT ? MT : g.n, o0 = EXACT && MT == OT ? 0 : a.out_begin;
#if defined(STRATA_GDN_PAIR_GROUPED)
    const bool first_of_k = head % (a.h_v / a.h_k) == 0;   // of the value heads that share a k head
#else
    const bool first_of_k = head < a.h_k;
#endif
    const int qh = STRATA_GDN_QH(head, a.h_k, a.h_v), C = S * (2 * a.h_k + a.h_v), ZV = S * a.h_v;
    __shared__ __align__(16) float sk[MT][S], sq[OT][S];
    __shared__ float sv[MT][S];
    __shared__ float norm2[2][MT][RG], red[2][RG][S], so[OT][RG][S], out2[OT][RG];

    // the state's rows of this group, and what the outputs need later: in flight during the convolution
    const auto st = lanes::global_mem(g.state) + (size_t) head * S + col;
    float s[RPG];
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = st[(size_t) (rg * RPG + r) * ZV];
    const auto gate = lanes::global_mem(a.gate) + (size_t) g.first * a.h_v + head, beta = lanes::global_mem(a.beta) + (size_t) g.first * a.h_v + head;
    float gt[MT], bt[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) { gt[t] = 0.0f; bt[t] = 0.0f; if (EXACT || t < n) { gt[t] = gate[(size_t) t * a.h_v]; bt[t] = beta[(size_t) t * a.h_v]; } }
    constexpr int OG = (OT + RG - 1) / RG;   // the outputs a row group finishes: row rg, rg + 4
    const auto z = lanes::global_mem(a.z) + (size_t) g.first * ZV + (size_t) head * S + col;
    float zv[OG];
#pragma unroll
    for (int i = 0; i < OG; ++i) { const int t = o0 + rg + i * RG; zv[i] = rg + i * RG < OT && t < n ? z[(size_t) t * ZV] : 0.0f; }
    const float gamma = lanes::global_mem(a.gamma)[col];

    if (rg < 3) {
        const int c = rg == 0 ? qh * S + col : rg == 1 ? (a.h_k + qh) * S + col : (2 * a.h_k + head) * S + col;
        const auto hist = lanes::global_mem(g.history) + (size_t) c * 3;
        const auto in = lanes::global_mem(a.qkv) + (size_t) g.first * C + c;
        const F32x4 w = load<F32x4>(lanes::global_mem(a.conv) + (size_t) c * 4);
        float x[3 + MT];
#pragma unroll
        for (int j = 0; j < 3; ++j) x[j] = hist[j];
#pragma unroll
        for (int t = 0; t < MT; ++t) { x[3 + t] = 0.0f; if (EXACT || t < n) x[3 + t] = in[(size_t) t * C]; }
        float y[lanes::pow2_ceil(MT)] = {}, v[lanes::pow2_ceil(MT)] = {};
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            const float u = fmaf(x[t + 3], w.w, fmaf(x[t + 2], w.z, fmaf(x[t + 1], w.y, x[t] * w.x)));
            y[t] = u / (1.0f + __expf(-u));
            v[t] = y[t] * y[t];
        }
        if (rg < 2) {   // q and k: length 1 over the head's 128 channels
            constexpr int P = lanes::pow2_ceil(MT), SH = lanes::tshift<P>();
            const float mine = lanes::tsum<P>(v, lane);
            if ((lane & ((1 << SH) - 1)) == 0 && (lane >> SH) < MT) norm2[rg][lane >> SH][w4] = mine;
        }
        lanes::lds_barrier();
        const bool keeps = rg == 2 || (rg == 1 && first_of_k);
        const auto h = lanes::global_mem(a.h) + (size_t) g.first * C + c;
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (!EXACT && t >= n) break;
            float u = y[t];
            if (rg < 2) u *= rsqrtf(norm2[rg][t][0] + norm2[rg][t][1] + norm2[rg][t][2] + norm2[rg][t][3] + a.eps);
            if (rg == 0) { if (t >= o0) sq[t - o0][col] = u; }
            else if (rg == 1) sk[t][col] = u;
            else sv[t][col] = u;
            if (keeps && t >= o0) h[(size_t) t * C] = u;
        }
    } else {
        lanes::lds_barrier();
    }
    lanes::lds_barrier();

#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (!EXACT && t >= n) break;
        const float ge = __expf(gt[t]);
        float k[RPG], kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; r += 4) {
            const float4 f = *reinterpret_cast<const float4*>(&sk[t][rg * RPG + r]);
            k[r] = f.x; k[r + 1] = f.y; k[r + 2] = f.z; k[r + 3] = f.w;
        }
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], k[r], kv);
        red[t & 1][rg][col] = kv;
        lanes::lds_barrier();   // a thread writes red[t & 1] again only behind the next row's barrier
        const auto& e = red[t & 1];
        const float delta = fmaf(-ge, e[0][col] + e[1][col] + e[2][col] + e[3][col], sv[t][col]) * bt[t];
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = fmaf(ge, s[r], k[r] * delta);
        if (t >= o0) {
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; r += 4) {
                const float4 f = *reinterpret_cast<const float4*>(&sq[t - o0][rg * RPG + r]);
                o = fmaf(s[r + 3], f.w, fmaf(s[r + 2], f.z, fmaf(s[r + 1], f.y, fmaf(s[r], f.x, o))));
            }
            so[t - o0][rg][col] = o;
        }
    }
    lanes::lds_barrier();
    float oc[lanes::pow2_ceil(OG)] = {}, v[lanes::pow2_ceil(OG)] = {};
    const int no = n - o0;
#pragma unroll
    for (int i = 0; i < OG; ++i) {
        const int t = rg + i * RG;
        if (t < OT && t < no) oc[i] = (so[t][0][col] + so[t][1][col] + so[t][2][col] + so[t][3][col]) * kRsqrtS;
        v[i] = oc[i] * oc[i];
    }
    {
        constexpr int P = lanes::pow2_ceil(OG), SH = lanes::tshift<P>();
        const float mine = lanes::tsum<P>(v, lane);
        const int t = rg + (lane >> SH) * RG;
        if ((lane & ((1 << SH) - 1)) == 0 && t < OT) out2[t][w4] = mine;
    }
    lanes::lds_barrier();
    const auto y = lanes::global_mem(a.y) + (size_t) (g.first + o0) * ZV + (size_t) head * S + col;
#pragma unroll
    for (int i = 0; i < OG; ++i) {
        const int t = rg + i * RG;
        if (t >= OT || t >= no) continue;
        const float scale = rsqrtf((out2[t][0] + out2[t][1] + out2[t][2] + out2[t][3]) * (1.0f / S) + a.eps);
        y[(size_t) t * ZV] = oc[i] * scale * gamma * sigmoid(zv[i]);
    }
}

}  // namespace

bool dec_recurrent(const DecRecurrent* groups, int n_groups, const DecRecurrentArgs& a, void* stream) {
    if (groups == nullptr || n_groups < 1 || n_groups > kDecRecurrentGroups || !a.qkv || !a.conv || !a.h || !a.gate || !a.beta || !a.z || !a.gamma || !a.y ||
        a.h_k <= 0 || a.h_v % a.h_k != 0 || a.out_begin < 0 || (a.out_begin > 0 && n_groups > 1))
        return false;
    RcArgs p;
    p.a = a;
    int most = 0;
    bool same = true;
    for (int i = 0; i < n_groups; ++i) {
        const DecRecurrent& g = groups[i];
        if (!g.state || !g.history || g.first < 0 || g.n < 1 || g.n > 16 || g.n - a.out_begin < 1 || g.n - a.out_begin > 8) return false;
        p.g[i] = g;
        most = g.n > most ? g.n : most;
        same = same && g.n == groups[0].n;
    }
    const dim3 grid((unsigned) a.h_v, (unsigned) n_groups), block(S, RG);
    const cudaStream_t st = (cudaStream_t) stream;
    if (same && a.out_begin == 0) {
        switch (most) {
            case 1: dec_recurrent_kernel<1, 1, true><<<grid, block, 0, st>>>(p); break;
            case 2: dec_recurrent_kernel<2, 2, true><<<grid, block, 0, st>>>(p); break;
            case 3: dec_recurrent_kernel<3, 3, true><<<grid, block, 0, st>>>(p); break;
            case 4: dec_recurrent_kernel<4, 4, true><<<grid, block, 0, st>>>(p); break;
            case 5: dec_recurrent_kernel<5, 5, true><<<grid, block, 0, st>>>(p); break;
            case 6: dec_recurrent_kernel<6, 6, true><<<grid, block, 0, st>>>(p); break;
            case 7: dec_recurrent_kernel<7, 7, true><<<grid, block, 0, st>>>(p); break;
            default: dec_recurrent_kernel<8, 8, true><<<grid, block, 0, st>>>(p); break;
        }
    } else if (most <= 8) dec_recurrent_kernel<8, 8, false><<<grid, block, 0, st>>>(p);
    else dec_recurrent_kernel<16, 8, false><<<grid, block, 0, st>>>(p);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "dec_recurrent: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
#else
bool dec_recurrent(const DecRecurrent*, int, const DecRecurrentArgs&, void*) { return false; }
#endif

}  // namespace strata::kernels
