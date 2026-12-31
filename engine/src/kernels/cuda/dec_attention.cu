// dec_attention.cu - see dec_attention.hpp.
//
// Blocks of 256 threads (8 waves), a thread for each dimension of a head: block 0 appends the window's indexer keys in order; then a block for
// each query head, one for each K/V head, one for each two indexer query heads.  A part that is left out has no blocks.  A head's length is the
// sum of its waves' sums through local memory; a thread of a rotated dimension reads its partner's input itself, so the pair needs no second
// exchange.
#include "strata/kernels/dec_attention.hpp"
#include "strata/core/geometry.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#include "dec_lanes.cuh"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_q8.hpp"

namespace strata::kernels {
#if STRATA_DEC_AMD
#pragma clang fp contract(off)
namespace {
using namespace dec;
constexpr int HD = 256, ID = 128, ROT = 64, HR = ROT / 2, CELLS = 4;
static_assert(HD == strata::core::kCompiledGeometry.head_dim && ID == strata::core::kCompiledGeometry.idx_key_dim &&
              CELLS == strata::core::kCompiledGeometry.idx_block && ROT == strata::core::kCompiledGeometry.n_rot);

struct ApArgs {
    DecAttnPrepare a;
    int n, heads, kv_heads, idx_heads, page_size, max_cells;   // heads: 0 for a part that is left out
    float eps, theta_scale;
    RopeKernelArgs rope;
    const int32_t* mtab;
    RopeTab tab;
};

/// Dimension d of a rotated row: `mine` is its value, `other` that of its partner (d +- 32), both normed.
__device__ __forceinline__ float rotated(const ApArgs& p, int pos, int d, float mine, float other, bool spare = false) {
    if (d >= ROT) return mine;
    const int pair = d & (HR - 1);
    const int at = spare ? 0 : mrope_pos(p.mtab, pos, pair);
    float c, s;
    if (!rope_tab_cs(p.tab, at, pair, c, s))
        rope_scaled_angle((float) at * powf(p.theta_scale, float(pair)), p.rope.freq_scale, p.rope.corr_low, p.rope.corr_high, p.rope.ext_factor, p.rope.attn_factor, pair, c, s);
    return d < HR ? fmaf(mine, c, -(other * s)) : fmaf(mine, c, other * s);
}
__device__ __forceinline__ int partner(int d) { return d < HR ? d + HR : d < ROT ? d - HR : d; }
/// the waves' sums in the order of a shuffle reduction
__device__ __forceinline__ float sum4(const float* v) { return (v[0] + v[2]) + (v[1] + v[3]); }
__device__ __forceinline__ float sum8(const float* v) { return ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7])); }

__device__ __forceinline__ void append_keys(const ApArgs& p, float* sums) {
    const int d = threadIdx.x, lane = d & 31;
    const auto tail = lanes::global_mem(p.a.indexer.tail), dead = lanes::global_mem(p.a.indexer.dead), pooled = lanes::global_mem(p.a.indexer.pooled);
    const auto steps = lanes::global_mem(p.a.steps);
    __shared__ float value[ID];
    float held[CELLS - 1] = {};   // the tail's rows of this dimension, kept in registers over the window
    if (d < ID) {
#pragma unroll
        for (int j = 0; j < CELLS - 1; ++j) held[j] = tail[j * ID + d];
        if (p.a.tail_copy != nullptr) {
#pragma unroll
            for (int j = 0; j < CELLS - 1; ++j) lanes::global_mem(p.a.tail_copy)[j * ID + d] = held[j];
        }
    }
    const float gamma = d < ID ? lanes::global_mem(p.a.key_norm)[d] : 0.0f;
    float spare = d < ID ? dead[d] : 0.0f;
    for (int t = 0; t < p.n; ++t) {
        const int pos = steps[(size_t) t * kStepCount + kStepPos];
        if (pos < 0 || pos >= p.max_cells) continue;
        const int slot = pos % CELLS;
        const float in = d < ID ? __half2float(__float2half_rn(lanes::global_mem(p.a.key)[(size_t) t * ID + d])) : 0.0f;   // the cache's keys are fp16
        if (slot < CELLS - 1) {
            held[slot] = in;
            if (d < ID) tail[slot * ID + d] = in;
        }
        if (pos != 0 && slot != CELLS - 1) continue;
        // cell 0 is the mean of itself four times: the spare every unfinished block is scored by
        const float mean = pos == 0 ? 0.25f * (((in + in) + in) + in) : 0.25f * (((held[0] + held[1]) + held[2]) + in);
        const float mine = lanes::lane_sum(mean * mean);
        if (lane == 0) sums[d >> 5] = mine;
        lanes::lds_barrier();
        const float v = rsqrtf(sum4(sums) / ID + p.eps) * mean * gamma;
        if (d < ID) value[d] = v;
        lanes::lds_barrier();
        if (d < ID) {
            const int b = pos / CELLS;
            const float y = rotated(p, CELLS * b, d, v, value[partner(d)], pos == 0);
            pooled[(size_t) b * ID + d] = y;
            if (pos == 0) { dead[d] = y; spare = y; }
            else pooled[(size_t) (b + 1) * ID + d] = spare;
            if (d == 0 && pos != 0) *lanes::global_mem(p.a.indexer.block_pos) = CELLS * b;
        }
        lanes::lds_barrier();   // the next block writes sums and value again
    }
}

/// A cell's K (key) and V (value) of one head as int8: kv_append_q8_kernel's arithmetic, a scale for each two waves
constexpr int GROUPS = HD / KV_Q8_GROUP;
static_assert(KV_Q8_GROUP == 64);
__device__ __forceinline__ void store_int8(const ApArgs& p, long long page_row, long long host_row, float key, float value) {
    __shared__ float peak[2][HD / 32];
    const int d = threadIdx.x, w = d >> 5, g = d / KV_Q8_GROUP;
    const float x[2] = {key, value}, top[2] = {lanes::lane_fmax(fabsf(key)), lanes::lane_fmax(fabsf(value))};
    if ((d & 31) == 0) { peak[0][w] = top[0]; peak[1][w] = top[1]; }
    lanes::lds_barrier();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint16_t scale = f16_from_f32(fmaxf(peak[i][w & ~1], peak[i][w | 1]) / 127.0f);
        const float s = f32_from_f16(scale);   // the codes belong to the stored scale
        int q = 0;
        if (s > 0.0f) {
            q = __float2int_rn(x[i] / s);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
        }
        if (page_row >= 0) {
            lanes::global_mem(i ? p.a.v_q : p.a.k_q)[page_row * HD + d] = (int8_t) q;
            if (d % KV_Q8_GROUP == 0) lanes::global_mem(i ? p.a.v_scale : p.a.k_scale)[page_row * GROUPS + g] = scale;
        }
        if (p.a.host.k_q != nullptr) {
            lanes::global_mem(i ? p.a.host.v_q : p.a.host.k_q)[host_row * HD + d] = (int8_t) q;
            if (d % KV_Q8_GROUP == 0) lanes::global_mem(i ? p.a.host.v_scale : p.a.host.k_scale)[host_row * GROUPS + g] = scale;
        }
    }
}

template <bool INT8>
__global__ void __launch_bounds__(HD) dec_attn_prepare_kernel(const ApArgs p) {
    __shared__ float sums[HD / 32];
    const int d = threadIdx.x, lane = d & 31, w = d >> 5;
    int b = blockIdx.x;
    if (p.a.key != nullptr && b-- == 0) { append_keys(p, sums); return; }
    const auto steps = lanes::global_mem(p.a.steps);
    const int nq = p.n * p.heads, nkv = p.n * p.kv_heads;
    if (b >= nq + nkv) {   // two indexer query heads, in place
        const int row = (b - nq - nkv) * 2 + (d >> 7), e = d & (ID - 1);
        const bool on = row < p.n * p.idx_heads;
        const auto x = lanes::global_mem(p.a.qi) + (size_t) row * ID;
        const auto g = lanes::global_mem(p.a.qi_norm);
        const float mine = on ? x[e] : 0.0f, other = on ? x[partner(e)] : 0.0f;
        const float sum = lanes::lane_sum(mine * mine);
        if (lane == 0) sums[w] = sum;
        __syncthreads();   // the full one: a partner's input is read before it is overwritten
        if (!on) return;
        const float scale = rsqrtf(sum4(sums + (w & 4)) / ID + p.eps);
        x[e] = rotated(p, steps[(size_t) (row / p.idx_heads) * kStepCount + kStepPos], e, scale * mine * g[e], scale * other * g[partner(e)]);
        return;
    }
    const bool kv = b >= nq;
    const int row = kv ? b - nq : b, per = kv ? p.kv_heads : p.heads, t = row / per;
    const auto x = kv ? lanes::global_mem(p.a.k) + (size_t) row * HD : lanes::global_mem(p.a.q_full) + (size_t) row * 2 * HD;
    const auto g = lanes::global_mem(kv ? p.a.k_norm : p.a.q_norm);
    const float mine = x[d], other = d < ROT ? x[partner(d)] : 0.0f;
    const float sum = lanes::lane_sum(mine * mine);
    if (lane == 0) sums[w] = sum;
    lanes::lds_barrier();
    const float scale = rsqrtf(sum8(sums) / HD + p.eps);
    const int pos = steps[(size_t) t * kStepCount + kStepPos];
    const float y = rotated(p, pos, d, scale * mine * g[d], d < ROT ? scale * other * g[partner(d)] : 0.0f);
    if (!kv) { lanes::global_mem(p.a.q)[(size_t) row * HD + d] = y; return; }
    // the cell's K and V: its page of the card's pool when it has one, and the host's copy
    if constexpr (INT8) {
        const int h = row - t * per;
        const long long block = pos / p.page_size, cell = pos % p.page_size, page = lanes::global_mem(p.a.page_table)[block];
        store_int8(p, page < 0 ? -1 : (page * per + h) * p.page_size + cell, (block * per + h) * p.page_size + cell, y, lanes::global_mem(p.a.v)[(size_t) row * HD + d]);
        return;
    }
    const uint16_t kh = f16_from_f32(y), vh = f16_from_f32(lanes::global_mem(p.a.v)[(size_t) row * HD + d]);
    const int h = row - t * per;
    const long long block = pos / p.page_size, cell = pos % p.page_size, page = lanes::global_mem(p.a.page_table)[block];
    if (page >= 0) {
        const size_t at = (size_t) ((page * per + h) * p.page_size + cell) * HD + d;
        lanes::global_mem(p.a.k_pool)[at] = kh;
        lanes::global_mem(p.a.v_pool)[at] = vh;
    }
    if (p.a.host.k_pool != nullptr) {
        const size_t at = (size_t) ((block * per + h) * p.page_size + cell) * HD + d;
        lanes::global_mem(p.a.host.k_pool)[at] = kh;
        lanes::global_mem(p.a.host.v_pool)[at] = vh;
    }
}
}  // namespace

bool dec_attn_prepare(const DecAttnPrepare& a, int n, float eps, const QsaShapes& s, const RopeScaling& scaling, void* stream) {
    if (n < 1 || !stream || s.head_dim != HD || s.idx_dim != ID || s.idx_block != CELLS || s.n_rot != ROT || s.page_size < 1 || a.max_cells < 1 || a.max_cells > INT32_MAX ||
        !(eps > 0.0f) || rope_scaling_invalid(scaling) != nullptr)
        return false;
    auto all = [](std::initializer_list<const void*> l) { for (const void* x : l) if (x == nullptr) return false; return true; };
    const bool int8 = a.k != nullptr && a.k_pool == nullptr;
    if (!a.steps || !(a.q_full || a.k || a.qi || a.key) || (a.q_full && !all({a.q_norm, a.q})) || (a.k && !all({a.k_norm, a.v, a.page_table})) ||
        (a.k && !(int8 ? all({a.k_q, a.v_q, a.k_scale, a.v_scale}) && !kv_fp8_enabled() : a.v_pool != nullptr)) ||
        (a.qi && !a.qi_norm) || (a.key && !all({a.key_norm, a.indexer.tail, a.indexer.dead, a.indexer.pooled, a.indexer.block_pos})))
        return false;
    if (a.host.present() && !(int8 ? all({a.host.k_q, a.host.v_q, a.host.k_scale, a.host.v_scale}) : all({a.host.k_pool, a.host.v_pool}))) return false;   // another format's copy
    ApArgs p;
    p.a = a;
    p.n = n; p.page_size = (int) s.page_size; p.max_cells = (int) a.max_cells;
    p.heads = a.q_full ? (int) s.n_head : 0; p.kv_heads = a.k ? (int) s.n_head_kv : 0; p.idx_heads = a.qi ? (int) s.idx_n_head : 0;
    p.eps = eps;
    p.theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    p.rope = scaling.kernel_args(ROT);
    p.mtab = mrope_table();
    p.tab = rope_table_for(scaling);
    const unsigned blocks = (a.key ? 1u : 0u) + (unsigned) (n * (p.heads + p.kv_heads) + (n * p.idx_heads + 1) / 2);
    if (int8) dec_attn_prepare_kernel<true><<<blocks, HD, 0, (cudaStream_t) stream>>>(p);
    else dec_attn_prepare_kernel<false><<<blocks, HD, 0, (cudaStream_t) stream>>>(p);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "dec_attn_prepare: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
#else
bool dec_attn_prepare(const DecAttnPrepare&, int, float, const QsaShapes&, const RopeScaling&, void*) { return false; }
#endif
}  // namespace strata::kernels
