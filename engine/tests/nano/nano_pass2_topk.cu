// tests/nano/nano_pass2_topk.cu - nano_bits_parity's part "pass2": the selection that bounds a long row's keys with one sample pass
// (nano_dsa.cu) against the kernel with two, copied from before (0ddcef02a) but for STOP: where a timed launch ends (0: nowhere, the
// kernel as it was).
#include "nano_kernels.cuh"
#include "nano_pass2.hpp"
#include "nano_select_before.hpp"
#include "../../src/kernels/cuda/lane_ops.cuh"

using namespace strata::nano::nk;
namespace {
namespace lanes = strata::kernels::lanes;
__device__ __forceinline__ uint32_t nd_key(float f) {   // nano_kernels.cu float_to_ordered_u32
    const uint32_t u = __float_as_uint(f);
    return u ^ ((uint32_t) ((int32_t) u >> 31) | 0x80000000u);
}
template <int NW, int U, bool ONCE, int STOP>
__global__ void __launch_bounds__(NW * 32) k_nano_topk_rows(const float* __restrict__ scores, int stride, int32_t* __restrict__ out,
                                                            int pos_start, int topk, const int32_t* __restrict__ pos_d) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    constexpr int NT = NW * 32;
    if (pos_d) pos_start = pos_d[0];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int kv = pos_start + t + 1;
    int32_t* dst = out + (int64_t) t * topk;
    if (kv <= topk) {
        for (int i = tid; i < topk; i += NT) dst[i] = i < kv ? i : -1;
        return;
    }
    const float* row = scores + (int64_t) t * stride;
    __shared__ uint32_t hist[2048], s_a[NW], s_b[NW], s_prefix, s_rem;
    // the bin of `hist` holding the want-th largest key: its number in `at`, the rank left inside it returned (0: fewer keys than want)
    auto find = [&](int bins, uint32_t want, uint32_t& at) -> uint32_t {
        const int per = bins / NT, top = bins - 1 - tid * per;   // thread tid owns `per` bins, highest first
        uint32_t own = 0;
        for (int i = 0; i < per; ++i) own += hist[top - i];
        const uint32_t incl = lanes::lane_scan(own, lane);
        if (lane == 31) s_a[wave] = incl;
        if (tid == 0) s_rem = 0;
        lanes::lds_barrier();
        uint32_t before = incl - own;
        for (int i = 0; i < wave; ++i) before += s_a[i];
        if (before < want && want <= before + own) {   // one thread
            uint32_t r = want - before;
            int i = 0;
            while (hist[top - i] < r) r -= hist[top - i++];
            s_prefix = (uint32_t) (top - i);
            s_rem = r;
        }
        lanes::lds_barrier();
        at = s_prefix;
        const uint32_t got = s_rem;
        lanes::lds_barrier();
        return got;
    };
    // a histogram of the keys with (key & mask) == pref over every `skip`-th group of four keys of the row
    auto fill = [&](int bins, int shift, uint32_t mask, uint32_t pref, int skip) {
        for (int i = tid; i < bins; i += NT) hist[i] = 0;
        lanes::lds_barrier();
        const int step = NT * 4 * skip;
        for (int jj = tid * 4 * skip; jj < kv; jj += step * U) {
            float4 vv[U];
#pragma unroll
            for (int u = 0; u < U; ++u)
                if (jj + u * step < kv) vv[u] = *reinterpret_cast<const float4*>(row + jj + u * step);
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int j = jj + u * step;
                if (j >= kv) break;
                const uint32_t k[4] = {nd_key(vv[u].x), nd_key(vv[u].y), nd_key(vv[u].z), nd_key(vv[u].w)};
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    if (j + i < kv && (k[i] & mask) == pref) __atomic_fetch_add(&hist[(k[i] >> shift) & (uint32_t) (bins - 1)], 1u, __ATOMIC_RELAXED);
            }
        }
        lanes::lds_barrier();
    };
    uint32_t at = 0;
    if constexpr (ONCE) {
        // One read of a long row instead of five (they are what a row costs: the card's memory bandwidth).  Two histograms of one key
        // group in 8 give a bound with about topk * 4 / 3 + 256 keys above it; one pass collects those keys, in order within each group
        // of 128 positions; the exact threshold, the counts and the output then come from local memory.  Too many or too few keys above
        // the bound: the passes below, over all keys.  Either way the same rows, bit for bit.
        constexpr int CAP = 4096, GMAX = 4096;
        __shared__ uint32_t c_key[CAP], c_n;
        __shared__ uint16_t g_off[GMAX];
        __shared__ uint8_t c_idx[CAP], g_cnt[GMAX];
        const int groups = (kv + 127) / 128, gw = (groups + NW - 1) / NW, g0 = wave * gw, g1 = min(groups, g0 + gw);
        if (kv > 6 * topk && groups <= GMAX) {
            if constexpr (STOP == 1) return;
            uint32_t lo = 0;
            fill(2048, 21, 0u, 0u, 8);
            const uint32_t r1 = find(2048, (uint32_t) (topk / 8 + topk / 24 + 32), at);
            if constexpr (STOP == 2) { if (tid == 0) dst[0] = (int32_t) (at + r1); return; }
            if (r1 != 0) {
                lo = at << 21;
                fill(2048, 10, ~0u << 21, lo, 8);
                find(2048, r1, at);
                lo |= at << 10;
            }
            if constexpr (STOP == 3) { if (tid == 0) dst[0] = (int32_t) lo; return; }
            if (tid == 0) c_n = 0;
            lanes::lds_barrier();
            for (int gg = g0; gg < g1; gg += U) {
                float4 vv[U];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    vv[u] = float4{0.f, 0.f, 0.f, 0.f};
                    if (gg + u < g1 && (gg + u) * 128 + lane * 4 < kv) vv[u] = *reinterpret_cast<const float4*>(row + (gg + u) * 128 + lane * 4);
                }
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const int g = gg + u;
                    if (g >= g1) break;
                    const uint32_t k[4] = {nd_key(vv[u].x), nd_key(vv[u].y), nd_key(vv[u].z), nd_key(vv[u].w)};
                    uint32_t all = 0, mine = 0;
                    bool in[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        in[i] = g * 128 + lane * 4 + i < kv && k[i] >= lo;
                        const uint32_t m = __builtin_amdgcn_ballot_w32(in[i]);
                        all += __builtin_popcount(m);
                        mine = __builtin_amdgcn_mbcnt_lo(m, mine);
                    }
                    uint32_t off = 0;
                    if (all != 0) {
                        if (lane == 0) off = __atomic_fetch_add(&c_n, all, __ATOMIC_RELAXED);
                        off = lanes::lane_read(off, 0);
                    }
                    if (lane == 0) { g_cnt[g] = (uint8_t) all; g_off[g] = (uint16_t) min(off, 65535u); }
                    if (all == 0 || off + all > (uint32_t) CAP) continue;
                    mine += off;
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        if (in[i]) { c_key[mine] = k[i]; c_idx[mine] = (uint8_t) (lane * 4 + i); ++mine; }
                }
            }
            lanes::lds_barrier();
            const int n = (int) c_n;
            lanes::lds_barrier();
            if constexpr (STOP == 4) { if (tid < 32) dst[tid] = (int32_t) (n + c_key[tid] + c_idx[tid] + g_cnt[tid] + g_off[tid]); return; }
            if (n >= topk && n <= CAP) {
                uint32_t pref = 0, rem = (uint32_t) topk;
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    const int shift = p == 0 ? 21 : p == 1 ? 10 : 0, bins = p == 2 ? 1024 : 2048;
                    const uint32_t mask = p == 0 ? 0u : p == 1 ? ~0u << 21 : ~0u << 10;
                    for (int i = tid; i < bins; i += NT) hist[i] = 0;
                    lanes::lds_barrier();
                    for (int i = tid; i < n; i += NT)
                        if ((c_key[i] & mask) == pref) __atomic_fetch_add(&hist[(c_key[i] >> shift) & (uint32_t) (bins - 1)], 1u, __ATOMIC_RELAXED);
                    lanes::lds_barrier();
                    rem = find(bins, rem, at);
                    pref |= at << shift;
                }
                uint32_t gt = 0, eq = 0;
                for (int g = g0; g < g1; ++g) {
                    const int c = g_cnt[g], o = g_off[g];
                    for (int i = lane; i < c; i += 32) { gt += c_key[o + i] > pref; eq += c_key[o + i] == pref; }
                }
                gt = lanes::lane_sum(gt);
                eq = lanes::lane_sum(eq);
                if (lane == 0) { s_a[wave] = gt; s_b[wave] = eq; }
                lanes::lds_barrier();
                gt = eq = 0;
                for (int i = 0; i < wave; ++i) { gt += s_a[i]; eq += s_b[i]; }
                for (int g = g0; g < g1; ++g) {
                    const int c = g_cnt[g], o = g_off[g];
                    for (int b = 0; b < c; b += 32) {
                        const bool have = b + lane < c;
                        const uint32_t k = have ? c_key[o + b + lane] : 0u;
                        const uint32_t mg = __builtin_amdgcn_ballot_w32(have && k > pref), me = __builtin_amdgcn_ballot_w32(have && k == pref);
                        const uint32_t e = __builtin_amdgcn_mbcnt_lo(me, eq);
                        if (have && (k > pref || (k == pref && e < rem))) dst[__builtin_amdgcn_mbcnt_lo(mg, gt) + min(e, rem)] = g * 128 + c_idx[o + b + lane];
                        gt += __builtin_popcount(mg);
                        eq += __builtin_popcount(me);
                    }
                }
                return;
            }
        }
    }
    uint32_t pref = 0, rem = (uint32_t) topk;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int shift = p == 0 ? 21 : p == 1 ? 10 : 0, bins = p == 2 ? 1024 : 2048;
        fill(bins, shift, p == 0 ? 0u : p == 1 ? ~0u << 21 : ~0u << 10, pref, 1);
        rem = find(bins, rem, at);
        pref |= at << shift;
    }
    // wave w owns keys [w * run, (w + 1) * run): count, then write in order
    const int run = (kv + NT * 4 - 1) / (NT * 4) * 128, j0 = wave * run, j1 = min(kv, j0 + run);
    uint32_t gt = 0, eq = 0;
    for (int jj = j0 + lane * 4; jj < j1; jj += 128 * U) {
        float4 vv[U];
#pragma unroll
        for (int u = 0; u < U; ++u)
            if (jj + u * 128 < j1) vv[u] = *reinterpret_cast<const float4*>(row + jj + u * 128);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int j = jj + u * 128;
            if (j >= j1) break;
            const uint32_t k[4] = {nd_key(vv[u].x), nd_key(vv[u].y), nd_key(vv[u].z), nd_key(vv[u].w)};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                gt += j + i < j1 && k[i] > pref;
                eq += j + i < j1 && k[i] == pref;
            }
        }
    }
    gt = lanes::lane_sum(gt);
    eq = lanes::lane_sum(eq);
    if (lane == 0) { s_a[wave] = gt; s_b[wave] = eq; }
    lanes::lds_barrier();
    gt = eq = 0;
    for (int i = 0; i < wave; ++i) { gt += s_a[i]; eq += s_b[i]; }
    for (int bb = j0; bb < j1; bb += 128 * U) {
        float4 vv[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            vv[u] = float4{0.f, 0.f, 0.f, 0.f};
            if (bb + u * 128 + lane * 4 < j1) vv[u] = *reinterpret_cast<const float4*>(row + bb + u * 128 + lane * 4);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
        const int b = bb + u * 128, j = b + lane * 4;
        if (b >= j1) break;   // the whole wave
        const float4 v = vv[u];
        const uint32_t k[4] = {nd_key(v.x), nd_key(v.y), nd_key(v.z), nd_key(v.w)};
        uint32_t g_all = 0, e_all = 0, g_lt = 0, e_lt = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t mg = __builtin_amdgcn_ballot_w32(j + i < j1 && k[i] > pref);
            const uint32_t me = __builtin_amdgcn_ballot_w32(j + i < j1 && k[i] == pref);
            g_all += __builtin_popcount(mg);
            e_all += __builtin_popcount(me);
            g_lt = __builtin_amdgcn_mbcnt_lo(mg, g_lt);
            e_lt = __builtin_amdgcn_mbcnt_lo(me, e_lt);
        }
        uint32_t g = gt + g_lt, e = eq + e_lt;   // keys above / equal before this one
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (j + i >= j1) continue;
            const uint32_t at = g + min(e, rem);
            if (k[i] > pref) { dst[at] = j + i; ++g; }
            else if (k[i] == pref) { if (e < rem) dst[at] = j + i; ++e; }
        }
        gt += g_all;
        eq += e_all;
        }
    }
#endif
}

uint32_t host_key(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u ^ ((uint32_t) ((int32_t) u >> 31) | 0x80000000u); }
// how many keys lie above the bound that one or two sample passes give: outside topk .. 4096 the kernel reads the whole row five times
size_t above(const float* row, int kv, int topk, bool one) {
    std::vector<uint32_t> s;
    for (int j = 0; j < kv; j += 32) for (int i = j; i < std::min(kv, j + 4); ++i) s.push_back(host_key(row[i]));
    std::sort(s.begin(), s.end(), std::greater<>());
    const size_t want = (size_t) (topk / 8 + topk / 24 + 32);
    uint32_t lo = s[want - 1] >> 10 << 10;
    if (one) {
        const uint32_t base = 23488;
        auto bin = [&](uint32_t k) { return std::min(std::max(k >> 17, base) - base, 2047u); };
        const uint32_t at = bin(s[want - 1]);
        size_t before = 0, in = 0;
        for (uint32_t k : s) { before += bin(k) > at; in += bin(k) == at; }
        if (at != 0 && at != 2047 && in <= want) lo = ((base + at) << 17) + (uint32_t) ((float) (in - (want - before)) / (float) in * 131072.0f);
    }
    size_t n = 0;
    for (int j = 0; j < kv; ++j) n += host_key(row[j]) >= lo;
    return n;
}
}  // namespace

int nano_pass2_topk() {
    nano_pass2::Rig g;
    const int topk = 2048, cap = 300032, TP = 32;
    const float inf = std::numeric_limits<float>::infinity();
    const char* names[] = {"half normal", "normal", "narrow", "one value but 1 in 97", "16 values", "all equal", "zeros but 1 in 200", "all zero, both signs", "tiny", "huge", "NaN and infinities", "mostly NaN",
                           "neighbours alike", "negative", "-inf but 1 in 3000", "ties at the bound"};
    int32_t* out = (int32_t*) g.alloc((size_t) TP * topk * 4);
    nano_dsa_v2_set(15);
    for (int c = 0; c < (int) (sizeof names / sizeof names[0]); ++c) {
        std::vector<float> s = g.gen((size_t) TP * cap, 3.0f, 0);
        for (size_t i = 0; i < s.size(); ++i) {
            float& x = s[i]; const uint32_t r = g.rng();
            if (c == 0) x = std::fabs(x);
            if (c == 2) x = 10.0f + 0.002f * x;
            if (c == 3) x = r % 97 == 0 ? std::fabs(x) : 1.0f;
            if (c == 4) x = (float) (r % 16) * 0.5f;
            if (c == 5) x = 1.25f;
            if (c == 6) x = r % 200 == 0 ? std::fabs(x) : 0.0f;
            if (c == 7) x = r & 1 ? -0.0f : 0.0f;
            if (c == 8) x = std::fabs(x) * 1e-9f;
            if (c == 9) x = std::fabs(x) * 1e9f;
            if (c == 10) x = r % 500 == 0 ? inf : r % 500 == 1 ? -inf : r % 500 == 2 ? std::nanf("") : r % 500 == 3 ? -std::nanf("") : r % 500 == 4 ? 1e-41f : x;
            if (c == 11) x = r % 8 ? std::nanf("") : x;
            if (c == 12) x = std::fabs(s[i / 40 * 40]) + 0.1f * x;
            if (c == 13) x = -std::fabs(x) - 1.0f;
            if (c == 14) x = r % 3000 ? -inf : x;
            if (c == 15) x = r % 100 == 0 ? 4.0f + std::fabs(x) : r % 100 == 1 ? 4.0f : std::fabs(x) * 0.3f;
        }
        const float* sc = g.up(s);
        int rows = 0, fell[2] = {};
        for (int kv : {2048, 12288, 12289, 20001, 50000, 131073, 200000, 299999}) {
            int32_t* pd = g.up(std::vector<int32_t>{kv - 1});   // row t sees kv + t cells
            for (int T : {1, 3, 8}) {
                if (kv + T - 1 > cap) continue;
                const std::vector<nano_pass2::Rig::Out> o = {{out, (size_t) T * topk * 4, g.RAW, nullptr}};
                g.same(names[c], o, [&] { k_nano_topk_rows<32, 4, true, 0><<<T, 1024, 0, g.st>>>(sc, cap, out, 0, topk, pd); },
                       [&] { if (!nano_dsa_window(nullptr, nullptr, nullptr, const_cast<float*>(sc), out, pd, T, cap, topk, g.st, 2)) ++g.bad; });
            }
            if (kv > 131072) {   // a prompt's rows (one tile) are read once from here on
                const std::vector<nano_pass2::Rig::Out> o = {{out, (size_t) TP * topk * 4, g.RAW, nullptr}};
                g.same(names[c], o, [&] { k_nano_topk_rows<8, 4, true, 0><<<TP, 256, 0, g.st>>>(sc, cap, out, kv - 1, topk, nullptr); },
                       [&] { nano_dsa_topk_rows(sc, cap, out, kv - 1, TP, topk, g.st); });
            }
            if (kv > 6 * topk) for (int t = 0; t < 3; ++t) {
                ++rows;
                for (int one = 0; one < 2; ++one) { const size_t n = above(s.data() + (size_t) t * cap, std::min(kv + t, cap), topk, one != 0); fell[one] += n < (size_t) topk || n > 4096; }
            }
        }
        std::printf("pass2 top-k, %-22s rows read five times: %d before, %d now, of %d\n", names[c], fell[0], fell[1], rows);
        g.release();
        out = (int32_t*) g.alloc((size_t) TP * topk * 4);
    }
    g.report("top-k");
    {   // us: the passes of the kernel before (from where it ends early), and both whole
        auto s = g.gen((size_t) TP * cap, 3.0f, 0);
        for (float& x : s) x = std::fabs(x);
        float* sc = g.up(s);
        for (int kv : {50000, 200000, 300000}) for (int T : {1, 3, TP}) {
            if (T == TP && kv <= 131072) continue;
            int32_t* pd = g.up(std::vector<int32_t>{kv - T});
            auto old = [&]<int STOP>(std::integral_constant<int, STOP>) {
                return g.us([&](int) {
                    if (T == TP) k_nano_topk_rows<8, 4, true, STOP><<<T, 256, 0, g.st>>>(sc, cap, out, kv - T, topk, nullptr);
                    else k_nano_topk_rows<32, 4, true, STOP><<<T, 1024, 0, g.st>>>(sc, cap, out, 0, topk, pd);
                });
            };
            const double t0 = old(std::integral_constant<int, 1>{}), t1 = old(std::integral_constant<int, 2>{}), t2 = old(std::integral_constant<int, 3>{}), t3 = old(std::integral_constant<int, 4>{}),
                         all = old(std::integral_constant<int, 0>{});
            const double now = g.us([&](int) { if (T == TP) nano_dsa_topk_rows(sc, cap, out, kv - T, T, topk, g.st); else (void) nano_dsa_window(nullptr, nullptr, nullptr, sc, out, pd, T, cap, topk, g.st, 2); });
            std::printf("pass2 top-k us, %6d cells T %2d: launch %.1f, sample passes %.1f and %.1f, collecting %.1f, choice and output %.1f; whole %.1f -> %.1f\n", kv, T, t0, t1 - t0, t2 - t1, t3 - t2, all - t3, all, now);
        }
    }
    return g.bad;
}
