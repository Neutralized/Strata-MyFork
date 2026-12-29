// tests/nano/nano_step3_parity.cu - nano_bits_parity's part "step3": the kernels whose exchanges between lanes, barriers, address spaces
// and selections were rewritten, against the ones before (nano_step3_before*.cu): the same inputs, every output and state compared bit for
// bit (a NaN equals a NaN: which one a sum of two gives depends on the operands' order), both timed.
// Inputs: random; few distinct values (ties) with zeros of both signs; denormals, huge values, infinities and NaN.
#include "nano_kernels.cuh"
#include "nano_select_before.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/nano_experts.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/nano/act16.hpp"
#include "strata/nano/f32_mid.hpp"
#include "strata/nano/state.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace nano_step3_before {   // nano_step3_before.cu, nano_step3_before_std.cu
namespace nk {
using namespace strata::nano::nk;
void nc_wide_read_rmsnorm(const float* streams, const float* d_read_param, const __nv_bfloat16* norm_w, __nv_bfloat16* out, int T, int H, int R, float
    eps, cudaStream_t stream, bool prebaked, uint8_t* out_act_q8);
void nc_wide_read2_rmsnorm(const float* streams, const float* read_a, const __nv_bfloat16* norm_a, __nv_bfloat16* out_a, const float* read_b, const
    __nv_bfloat16* norm_b, __nv_bfloat16* out_b, int T, int H, float eps, cudaStream_t stream, bool prebaked);
void nc_wide_write_read(float* streams, const __nv_bfloat16* update, const __nv_bfloat16* extra_update, const float* d_write_param, const float*
    d_ret_param, float max_forget, const float* d_read_param, const __nv_bfloat16* norm_w, __nv_bfloat16* out, int T, int H, float eps, cudaStream_t
    stream, bool prebaked, bool u32);
void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w, __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream);
void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w, __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream, uint8_t*
    out_act_q8);
void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w, const __nv_bfloat16* b, __nv_bfloat16* out, int T, int H, float eps,
    cudaStream_t stream, uint8_t* out_act_q8, bool f16);
void nano_f32_gemv_b16(const __nv_bfloat16* A, const __nv_bfloat16* W, float* C, int M, int N, int K, cudaStream_t st);
void nano_linear_h16(const __nv_bfloat16* A, const NcLinearWeight& W, __nv_bfloat16* C, float* Cf, int M, cudaStream_t st);
void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq, const
    __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk, const __nv_bfloat16* v_in, __nv_bfloat16* v_out,
    __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv, int T, cudaStream_t stream, __nv_bfloat16* q_hist, __nv_bfloat16* k_hist, __nv_bfloat16*
    v_hist, bool ro);
void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* decay_raw, const __nv_bfloat16*
    beta_raw, const float* A_log, const float* dt_bias, float* ssm_state, __nv_bfloat16* out, int T, int n_heads, int dk, int dv, int n_hh, float
    decay_lower_bound, cudaStream_t stream, float* ssm_hist, bool neg_exp_a_prebaked, bool hh_outer, bool ro, unsigned f32);
bool nc_gdp_wy_prefill(cublasHandle_t cublas, void* workspace, size_t workspace_bytes, const __nv_bfloat16* q, const __nv_bfloat16* k, const
    __nv_bfloat16* v, const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw, const float* A_log, const float* dt_bias, float* ssm_state,
    __nv_bfloat16* out, int T, int n_heads, float decay_lower_bound, cudaStream_t stream, bool neg_exp_a_prebaked, bool hh_outer, unsigned f32);
void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z, const __nv_bfloat16* w, __nv_bfloat16* out, int T, int n_heads, int
    head_v_dim, float eps, cudaStream_t stream, uint8_t* out_act_q8, bool x32);
void nano_dsa_window_pre(const __nv_bfloat16* k, const __nv_bfloat16* v, void* host_k, void* host_v, void* slot_k, void* slot_v, const int32_t*
    page_table, const __nv_bfloat16* ik, const __nv_bfloat16* ikw, const __nv_bfloat16* ikb, __nv_bfloat16* idx_k_cache, const __nv_bfloat16* x, const
    __nv_bfloat16* xw, const __nv_bfloat16* xb, __nv_bfloat16* qin, const int32_t* pos_d, int T, int H, float eps, bool f16, cudaStream_t st);
void nc_moe_router_topk(const float* router_logits, const float* router_biases, int32_t* topk_ids, float* topk_weights, int T, int E, int K, float
    routed_scale, bool bias_in_score_space, cudaStream_t stream);
}
namespace dsa {
using namespace strata::nano::nk;
void nano_dsa_topk_rows(const float* scores, int stride, int32_t* out, int pos_start, int T, int topk, cudaStream_t st);
bool nano_dsa_window(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k, float* scores, int32_t* out, const int32_t*
    pos_d, int T, int capacity, int topk, cudaStream_t st, int parts);
bool nano_router_wmma(const __nv_bfloat16* A, const __nv_bfloat16* W, float* C, int M, int N, int K, cudaStream_t st);
void nano_mqa_wmma(const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const int32_t* sparse, int topk, __nv_bfloat16*
    out, int pos_start, int T, cudaStream_t st, const int32_t* page_table);
bool nano_mqa_window(const __nv_bfloat16* q, const void* k_cache, const void* v_cache, const int32_t* sparse, int topk, __nv_bfloat16* out, float*
    split_o, float* split_ml, const int32_t* pos_d, int T, cudaStream_t st, const int32_t* page_table);
}
namespace q8x {
using namespace strata::nano::nk;
bool nano_q8x_linear(const __nv_bfloat16* A, const void* W, int K, int N, int T, __nv_bfloat16* C, float* Cf, const NanoSplit6* split, cudaStream_t
    st, float act_clamp);
}
namespace nx {
using namespace strata::kernels;
void nano_mxfp4_grouped(const unsigned long long* grp_up, const unsigned long long* grp_down, size_t down_off, const int32_t* grp_start, const
    int32_t* n_groups, const int32_t* ent_tok, const int32_t* ent_dst, int64_t cap_groups, const uint16_t* x, uint16_t* inter, float* out, int n_in,
    int n_ff, int n_out, float clamp, void* stream);
void nano_experts_force_path(int path);
void nano_expert_plan(const int32_t* ids, int T, int k, int n_expert, const uint8_t* up_base, size_t up_stride, const uint8_t* down_base, size_t
    down_stride, unsigned long long* grp_up, unsigned long long* grp_down, int32_t* grp_start, int32_t* n_groups, int32_t* ent_tok, int32_t* ent_dst,
    int64_t cap_groups, void* stream);
}
namespace kvs {
using namespace strata::kernels;
void kv_stream_resolve_nano(const KvStreamMap& m, uint16_t* slot_k, uint16_t* slot_v, const uint16_t* host_k, const uint16_t* host_v, int row_bf16,
    const int32_t* ids, int topk, const int32_t* pos_d, int pos, int T, void* stream);
}
namespace smp {
using namespace strata::kernels;
void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len, const SamplerParams& p_in, int* out, void*
    stream);
}
namespace vk {
using namespace strata::kernels;
void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream);
void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* scratch, void* stream);
void logits_nonfinite_rows(const float* logits, int n_rows, int n, uint32_t* flags, void* stream);
}
}
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)
namespace {
using namespace strata::nano::nk;
namespace before = nano_step3_before;
namespace sk = strata::kernels;
using bf = __nv_bfloat16;
using strata::nano::g_act_f16;
using strata::nano::g_f32_mid;
using strata::nano::g_kv_f16;

cudaStream_t st;
std::mt19937 rng(37);
int bad = 0;
std::vector<void*> held;   // the case's buffers

void* alloc(size_t n) { void* d; CK(cudaMalloc(&d, n)); CK(cudaMemset(d, 0, n)); CK(cudaDeviceSynchronize()); held.push_back(d); return d; }
template <class T> T* up(const std::vector<T>& v) { T* d = static_cast<T*>(alloc(std::max<size_t>(1, v.size()) * sizeof(T))); if (!v.empty()) CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
void release() { CK(cudaStreamSynchronize(st)); for (void* p : held) CK(cudaFree(p)); held.clear(); }

// kind 0: normal; 1: 13 distinct values, -0 and +0 among them; 2: one value in 97 a denormal (of F32 or fp16), a huge or a tiny one; 3: also
// infinities and NaN
std::vector<float> gen(size_t n, float s, int kind = 0) {
    std::normal_distribution<float> nd(0.0f, s);
    std::vector<float> v(n);
    const float inf = std::numeric_limits<float>::infinity(), odd[10] = {1e-40f, -3e-42f, 60000.0f * s, -60000.0f * s, 1e-30f, 3e-6f, -4e-7f, inf, -inf, std::nanf("")};
    for (auto& x : v) {
        if (kind == 1) { const int k = (int) (rng() % 13); x = k == 0 ? -0.0f : k == 1 ? 0.0f : (float) (k - 7) * 0.25f * s; }
        else { x = nd(rng); if (kind >= 2 && rng() % 97 == 0) x = odd[rng() % (kind == 3 ? 10 : 7)]; }
    }
    return v;
}
std::vector<uint16_t> to16(const std::vector<float>& f, bool half) {
    std::vector<uint16_t> r(f.size());
    for (size_t i = 0; i < f.size(); ++i) {
        if (half) { const _Float16 h = (_Float16) f[i]; std::memcpy(&r[i], &h, 2); }
        else { uint32_t b; std::memcpy(&b, &f[i], 4); r[i] = (b & 0x7fffffffu) > 0x7f800000u ? 0x7fc0 : (uint16_t) ((b + ((b >> 16) & 1u) + 0x7FFFu) >> 16); }
    }
    return r;
}
bf* up16(const std::vector<float>& f, bool half) { return reinterpret_cast<bf*>(up(to16(f, half))); }

// ---- one comparison: what a launch writes, put back to the same content before each run
enum Kind { RAW, F32, HALF, BF16 };
struct Out { void* p; size_t bytes; Kind kind; std::vector<uint8_t> start; };   // start empty: 0xAB
Out out(void* p, size_t bytes, Kind k = RAW) { return {p, bytes, k, {}}; }
template <class T> Out state(T* p, const std::vector<T>& v, Kind k) { Out o{p, v.size() * sizeof(T), k, {}}; o.start.resize(o.bytes); std::memcpy(o.start.data(), v.data(), o.bytes); return o; }
void canon(std::vector<uint8_t>& b, Kind k) {
    if (k == F32) for (size_t i = 0; i + 4 <= b.size(); i += 4) { uint32_t u; std::memcpy(&u, &b[i], 4); if ((u & 0x7fffffffu) > 0x7f800000u) { u = 0x7fc00000u; std::memcpy(&b[i], &u, 4); } }
    if (k == HALF || k == BF16) for (size_t i = 0; i + 2 <= b.size(); i += 2) { uint16_t u; std::memcpy(&u, &b[i], 2); if ((u & 0x7fffu) > (k == HALF ? 0x7c00u : 0x7f80u)) { u = 0x7fff; std::memcpy(&b[i], &u, 2); } }
}
using Go = std::function<void()>;
struct Sum { size_t diff = 0, bytes = 0; int cases = 0; std::string times; };
std::map<std::string, Sum> sums;
std::vector<std::string> order;

void prepare(const std::vector<Out>& o) {
    for (const Out& x : o) {
        if (x.start.empty()) CK(cudaMemsetAsync(x.p, 0xAB, x.bytes, st));
        else CK(cudaMemcpyAsync(x.p, x.start.data(), x.bytes, cudaMemcpyHostToDevice, st));
    }
    CK(cudaStreamSynchronize(st));
}
std::vector<uint8_t> result(const std::vector<Out>& o) {
    std::vector<uint8_t> all;
    CK(cudaStreamSynchronize(st));
    for (const Out& x : o) {
        std::vector<uint8_t> h(x.bytes);
        CK(cudaMemcpy(h.data(), x.p, x.bytes, cudaMemcpyDeviceToHost));
        canon(h, x.kind);
        all.insert(all.end(), h.begin(), h.end());
    }
    return all;
}
double us(const Go& f) {
    double best = 1e12;
    for (int r = 0; r < 4; ++r) {
        CK(cudaStreamSynchronize(st));
        const auto t = std::chrono::steady_clock::now();
        for (int i = 0; i < 6; ++i) f();
        CK(cudaStreamSynchronize(st));
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 6);
    }
    return best;
}
void add(const std::string& name, size_t diff, size_t bytes) {
    if (sums.find(name) == sums.end()) order.push_back(name);
    Sum& s = sums[name];
    s.diff += diff; s.bytes += bytes; ++s.cases;
    bad += diff != 0;
}
void timed(const std::string& name, const char* at, const Go& a, const Go& b) {
    char t[96];
    const double ta = us(a), tb = us(b);
    std::snprintf(t, sizeof t, "  %s %.1f -> %.1f", at, ta, tb);
    sums[name].times += t;
}
double again_until = 0; size_t again = 0;   // a part's end of repeats (s of `clock_s`), how many it made
double clock_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
/// both on the same start, the new one a few times more while the part has time for it (a race need not show the first time); `at` (not
/// null): timed under that label
void check(const std::string& name, const std::vector<Out>& o, const Go& a, const Go& b, const char* at = nullptr) {
    prepare(o); a(); const auto ra = result(o);
    size_t n = 0;
    for (int k = 0; k < 5; ++k) {
        const double t = clock_s();
        if (k > 0 && t > again_until) break;
        prepare(o); b(); const auto rb = result(o);
        const size_t was = n;
        if (std::memcmp(ra.data(), rb.data(), ra.size()) != 0) for (size_t i = 0; i < ra.size(); ++i) n += ra[i] != rb[i];
        if (k > 0) { ++again; if (n != was && was == 0) std::printf("step3 %s: differs in run %d, not in the first\n", name.c_str(), k + 1); }
        if (clock_s() - t > 0.008) break;   // a long case: once
    }
    size_t live = 0;
    for (size_t i = 0; i < ra.size(); ++i) live += ra[i] != 0xAB;
    if (live == 0) { std::printf("step3 %s: nothing was written\n", name.c_str()); ++n; }
    if (n) std::printf("step3 %s, case %d: %zu bytes differ (of %zu a run)\n", name.c_str(), sums[name].cases + 1, n, ra.size());
    add(name, n, ra.size());
    if (at) timed(name, at, a, b);
}
void report() {
    for (const auto& n : order) { const Sum& s = sums[n]; std::printf("step3 %-28s %3d cases, %zu differing bytes of %zu; us%s\n", n.c_str(), s.cases, s.diff, s.bytes, s.times.c_str()); }
    std::fflush(stdout);
    order.clear(); sums.clear();
}
std::string label(const char* k, int v) { return std::string(k) + std::to_string(v); }

void norms() {
    const int H = 3072;
    for (int wide = 0; wide < 2; ++wide) for (int kind = 0; kind < 4; ++kind) for (int T : {1, 2, 3, 8, 40}) {
        g_act_f16 = wide != 0; g_f32_mid = wide;
        const Kind o16 = wide ? HALF : BF16;
        const std::string at = label("T", T); const char* tm = wide && kind == 0 ? at.c_str() : nullptr;
        const auto s0 = gen((size_t) T * 3 * H, 2.0f, kind);
        float *s = up(s0), *ra = up(std::vector<float>{0.9f, 0.4f, 0.7f}), *rb = up(std::vector<float>{0.2f, 1.1f, 0.5f}), *keep = up(std::vector<float>{0.97f, 0.99f, 0.95f});
        bf *na = up16(gen(H, 1.0f), false), *nb = up16(gen(H, 1.0f), false), *ba = up16(gen(H, 0.3f), false);
        bf *oa = (bf*) alloc((size_t) T * H * 2), *ob = (bf*) alloc((size_t) T * H * 2), *in = up16(gen((size_t) T * H, 1.0f, kind), wide != 0);
        float* inf32 = up(gen((size_t) T * H, 1.0f, kind));
        const size_t n = (size_t) T * H * 2;
        check("read", {out(oa, n, o16)}, [&] { before::nk::nc_wide_read_rmsnorm(s, ra, na, oa, T, H, 3, 1e-5f, st, true, nullptr); },
              [&] { nc_wide_read_rmsnorm(s, ra, na, oa, T, H, 3, 1e-5f, st, true, nullptr); }, tm);
        check("two reads", {out(oa, n, o16), out(ob, n, o16)}, [&] { before::nk::nc_wide_read2_rmsnorm(s, ra, na, oa, rb, nb, ob, T, H, 1e-5f, st, true); },
              [&] { nc_wide_read2_rmsnorm(s, ra, na, oa, rb, nb, ob, T, H, 1e-5f, st, true); }, tm);
        const bf* upd = wide ? (const bf*) inf32 : in;
        check("write and read", {state(s, s0, F32), out(oa, n, o16)}, [&] { before::nk::nc_wide_write_read(s, upd, nullptr, rb, keep, 1.0f, ra, na, oa, T, H, 1e-5f, st, true, wide != 0); },
              [&] { nc_wide_write_read(s, upd, nullptr, rb, keep, 1.0f, ra, na, oa, T, H, 1e-5f, st, true, wide != 0); }, tm);
        const bf* ext = wide ? (const bf*) up(gen((size_t) T * H, 0.5f, kind)) : up16(gen((size_t) T * H, 0.5f, kind), false);
        check("two updates and read", {state(s, s0, F32), out(oa, n, o16)}, [&] { before::nk::nc_wide_write_read(s, upd, ext, rb, keep, 1.0f, ra, na, oa, T, H, 1e-5f, st, true, wide != 0); },
              [&] { nc_wide_write_read(s, upd, ext, rb, keep, 1.0f, ra, na, oa, T, H, 1e-5f, st, true, wide != 0); }, tm);
        check("RMSNorm", {out(oa, n, o16)}, [&] { before::nk::nc_rmsnorm_bf16(in, na, oa, T, H, 1e-5f, st); }, [&] { nc_rmsnorm_bf16(in, na, oa, T, H, 1e-5f, st); }, tm);
        check("RMSNorm of F32", {out(oa, n, o16)}, [&] { before::nk::nc_rmsnorm_f32_to_bf16(inf32, na, oa, T, H, 1e-5f, st, nullptr); },
              [&] { nc_rmsnorm_f32_to_bf16(inf32, na, oa, T, H, 1e-5f, st, nullptr); }, tm);
        for (int w : {H, 128})
            check("LayerNorm", {out(oa, (size_t) T * w * 2, o16)}, [&] { before::nk::nc_layernorm_bf16(in, na, ba, oa, T, w, 1e-6f, st, nullptr, wide != 0); },
                  [&] { nc_layernorm_bf16(in, na, ba, oa, T, w, 1e-6f, st, nullptr, wide != 0); }, w == H ? tm : nullptr);
        if (T <= 8) {   // a window's K/V rows and its two LayerNorms
            const int pos = 5, cells = 32;
            bf *k = up16(gen((size_t) T * 256, 1.0f), wide != 0), *v = up16(gen((size_t) T * 256, 1.0f), wide != 0), *ik = up16(gen((size_t) T * 128, 1.0f, kind), wide != 0);
            void *hk = alloc(cells * 512), *hv = alloc(cells * 512), *sk_ = alloc(cells * 512), *sv = alloc(cells * 512); bf* cache = (bf*) alloc(cells * 256);
            int32_t* pd = up(std::vector<int32_t>{pos});
            std::vector<int32_t> pt(cells); for (int i = 0; i < cells; ++i) pt[(size_t) i] = i == pos ? -1 : (i * 5) % cells;
            const int32_t* table = kind & 1 ? up(pt) : nullptr;
            const std::vector<Out> o = {out(hk, cells * 512), out(hv, cells * 512), out(sk_, cells * 512), out(sv, cells * 512), out(cache, cells * 256, o16), out(oa, n, o16)};
            check("window's rows", o, [&] { before::nk::nano_dsa_window_pre(k, v, hk, hv, sk_, sv, table, ik, na, ba, cache, in, nb, ba, oa, pd, T, H, 1e-6f, wide != 0, st); },
                  [&] { nano_dsa_window_pre(k, v, hk, hv, sk_, sv, table, ik, na, ba, cache, in, nb, ba, oa, pd, T, H, 1e-6f, wide != 0, st); }, tm);
        }
        release();
    }
    report();
}

void ssm() {
    const int HD = 24, DQ = 3072, DK = 9216, DV = 4608;
    cublasHandle_t blas; if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) std::exit(2);
    for (int wide = 0; wide < 2; ++wide) for (int kind = 0; kind < 4; ++kind) for (int T : {1, 2, 3, 5, 8, 40, 96}) {
        if (T >= 16 && kind == 1) continue;
        g_act_f16 = wide != 0; g_f32_mid = wide;
        const unsigned f = wide ? 3u : 0u;
        const Kind o16 = wide ? HALF : BF16;
        const std::string at = label("T", T); const char* tm = wide && kind == 0 ? at.c_str() : nullptr;
        const int d[3] = {DQ, DK, DV};
        bf *in[3], *w[3], *o[3], *sp[3]; std::vector<uint16_t> s0[3];
        for (int i = 0; i < 3; ++i) {
            in[i] = up16(gen((size_t) T * d[i], 1.0f, kind), wide != 0); w[i] = up16(gen((size_t) 4 * d[i], 0.5f), false);
            s0[i] = to16(gen((size_t) 3 * d[i], 1.0f, kind), wide != 0); sp[i] = (bf*) up(s0[i]); o[i] = (bf*) alloc((size_t) T * d[i] * 2);
        }
        auto conv = [&](bool old, bf* q_out, bool ro) {
            (old ? before::nk::nc_gdp_conv1d_silu_qkv : nc_gdp_conv1d_silu_qkv)(in[0], q_out, sp[0], w[0], DQ, in[1], o[1], sp[1], w[1], DK, in[2], o[2], sp[2], w[2], DV, T, st, nullptr, nullptr, nullptr, ro);
        };
        const Out sq = state((uint16_t*) sp[0], s0[0], o16), sk_ = state((uint16_t*) sp[1], s0[1], o16), sv = state((uint16_t*) sp[2], s0[2], o16);
        const Out ok = out(o[1], (size_t) T * DK * 2, o16), ov = out(o[2], (size_t) T * DV * 2, o16);
        if (T <= 8) check("commit's convolution", {sq, sk_, sv, ok, ov}, [&] { conv(true, o[0], false); }, [&] { conv(false, nullptr, false); }, tm);

        // the recurrence on inputs of its own
        bf *q = up16(gen((size_t) T * HD * 128, 1.0f, kind), wide != 0), *k = up16(gen((size_t) T * 3 * HD * 128, 1.0f, kind), wide != 0), *v = up16(gen((size_t) T * 3 * HD * 64, 1.0f, kind), wide != 0);
        const auto fd = gen((size_t) T * HD, 1.0f, kind == 3 ? 2 : kind), fb = gen((size_t) T * 3 * HD, 1.0f, kind == 3 ? 2 : kind);
        bf *dec = wide ? (bf*) up(fd) : up16(fd, false), *bet = wide ? (bf*) up(fb) : up16(fb, false);
        std::vector<float> a((size_t) HD); for (auto& x : a) x = -0.5f - (float) (rng() % 1000) * 0.002f;
        float *A = up(a), *bias = up(gen(HD, 0.5f));
        const auto m0 = gen((size_t) HD * 64 * 128, 0.3f, kind == 3 ? 2 : kind);
        float *m = up(m0), *hist = T <= 3 ? (float*) alloc((size_t) T * HD * 64 * 128 * 4) : nullptr;
        const size_t on = (size_t) T * HD * 64 * (wide ? 4 : 2);
        bf* y = (bf*) alloc(on);
        const Out om = state(m, m0, F32), oy = out(y, on, wide ? F32 : BF16);
        auto rec = [&](bool old, const bf* qq, bf* yy, float* h, bool ro) {
            (old ? before::nk::nc_gdp_recurrence : nc_gdp_recurrence)(qq, k, v, dec, bet, A, bias, m, yy, T, HD, 128, 64, 3, -1e30f, st, h, true, true, ro, f);
        };
        if (T <= 40) for (int rows : {2, 4}) {   // the value rows a wave takes: both widths, timed, to choose from
            nano_gdp_rows_set(rows);
            const std::string rw = label(", rows ", rows);
            check("recurrence" + rw, {om, oy}, [&] { rec(true, q, y, nullptr, false); }, [&] { rec(false, q, y, nullptr, false); }, tm);
            check("read-only recurrence" + rw, {om, oy}, [&] { rec(true, q, y, nullptr, true); }, [&] { rec(false, q, y, nullptr, true); }, tm);
            check("commit's recurrence" + rw, {om}, [&] { rec(true, q, y, nullptr, false); }, [&] { rec(false, nullptr, nullptr, nullptr, false); }, tm);
            if (hist) check("recurrence with history", {om, oy, out(hist, (size_t) T * HD * 64 * 128 * 4, F32)}, [&] { rec(true, q, y, hist, true); }, [&] { rec(false, q, y, hist, true); });
        }
        nano_gdp_rows_set(0);
        if (T >= 16) {
            const size_t wb = nc_gdp_wy_workspace_bytes(T, HD); void* ws = alloc(wb);
            auto wy = [&](bool old) {
                const bool r = (old ? before::nk::nc_gdp_wy_prefill : nc_gdp_wy_prefill)(blas, ws, wb, q, k, v, dec, bet, A, bias, m, y, T, HD, -1e30f, st, true, true, f);
                if (!r) { std::printf("step3 the prompt's SSM was refused\n"); ++bad; }
            };
            check("prompt's SSM", {om, oy}, [&] { wy(true); }, [&] { wy(false); }, tm);
        }
        bf *z = up16(gen((size_t) T * HD * 64, 1.5f, kind), wide != 0), *nw = up16(gen((size_t) HD * 64, 1.0f), false), *g = (bf*) alloc((size_t) T * HD * 64 * 2);
        const bf* x = wide ? (const bf*) up(gen((size_t) T * HD * 64, 1.0f, kind)) : up16(gen((size_t) T * HD * 64, 1.0f, kind), false);
        check("gated norm", {out(g, (size_t) T * HD * 64 * 2, o16)}, [&] { before::nk::nc_gdp_o_norm_gated(x, z, nw, g, T, HD, 64, 1e-5f, st, nullptr, wide != 0); },
              [&] { nc_gdp_o_norm_gated(x, z, nw, g, T, HD, 64, 1e-5f, st, nullptr, wide != 0); }, tm);
        release();
    }
    CK(cudaStreamSynchronize(st)); cublasDestroy(blas);
    report();
}

// The shapes nc_gdp_recurrence takes besides the model's: other value widths, both orders of k / v / beta, A not yet -exp(A), every
// combination of the formats; and the 128-lane kernel (unaligned buffers, or not three reflectors), which only knows 64 value rows.
void shapes() {
    const int HD = 5;
    for (int dv : {8, 16, 32, 64, 128}) for (int T : {1, 3}) for (int kind : {0, 2, 3}) for (unsigned f = 0; f < 4; ++f) for (int half = 0; half < 2; ++half) for (int o = 0; o < 4; ++o) {
        g_act_f16 = half != 0;
        const bool outer = (o & 1) != 0, prebaked = (o & 2) != 0; const int k2 = kind == 3 ? 2 : kind;
        bf *q = up16(gen((size_t) T * HD * 128, 1.0f, kind), half != 0), *k = up16(gen((size_t) T * 3 * HD * 128, 1.0f, kind), half != 0), *v = up16(gen((size_t) T * 3 * HD * dv, 1.0f, kind), half != 0);
        const auto fd = gen((size_t) T * HD, 1.0f, k2), fb = gen((size_t) T * 3 * HD, 1.0f, k2);
        bf *dec = f & 1u ? (bf*) up(fd) : up16(fd, false), *bet = f & 1u ? (bf*) up(fb) : up16(fb, false);
        std::vector<float> a((size_t) HD); for (auto& x : a) x = (prebaked ? -0.5f : 0.1f) - (float) (rng() % 1000) * 0.002f;
        float *A = up(a), *bias = up(gen(HD, 0.5f));
        const auto m0 = gen((size_t) HD * dv * 128, 0.3f, k2); float* m = up(m0);
        const size_t on = (size_t) T * HD * dv * (f & 2u ? 4 : 2); bf* y = (bf*) alloc(on);
        for (int rows : {2, 4}) {
            nano_gdp_rows_set(rows);
            auto rec = [&](bool old, bool commit) { (old ? before::nk::nc_gdp_recurrence : nc_gdp_recurrence)(commit && !old ? nullptr : q, k, v, dec, bet, A, bias, m, commit && !old ? nullptr : y, T, HD, 128, dv, 3, -1e30f, st, nullptr, prebaked, outer, false, f); };
            check("recurrence, other shapes", {state(m, m0, F32), out(y, on, f & 2u ? F32 : BF16)}, [&] { rec(true, false); }, [&] { rec(false, false); });
            if (rows == 4 || dv == 64) check("commit, other shapes", {state(m, m0, F32)}, [&] { rec(true, true); }, [&] { rec(false, true); });
        }
        nano_gdp_rows_set(0);
        release();
    }
    g_act_f16 = false;
    for (int hh : {1, 2, 3, 4}) for (int T : {1, 3}) for (int kind = 0; kind < 4; ++kind) for (int outer = 0; outer < 2; ++outer) {
        const auto vf = gen((size_t) T * hh * HD * 64, 1.0f, kind); auto vs = vf; vs.insert(vs.begin(), 0.0f);
        bf *q = up16(gen((size_t) T * HD * 128, 1.0f, kind), false), *k = up16(gen((size_t) T * hh * HD * 128, 1.0f, kind), false), *v = up16(vf, false), *off = up16(vs, false) + 1;   // off: not on 4 bytes
        bf *dec = up16(gen((size_t) T * HD, 1.0f), false), *bet = up16(gen((size_t) T * hh * HD, 1.0f), false);
        float *A = up(gen(HD, 0.3f)), *bias = up(gen(HD, 0.5f)); const auto m0 = gen((size_t) HD * 64 * 128, 0.3f, kind == 3 ? 2 : kind); float* m = up(m0);
        const size_t on = (size_t) T * HD * 64 * 2; bf* y = (bf*) alloc(on);
        auto rec = [&](bool old) { (old ? before::nk::nc_gdp_recurrence : nc_gdp_recurrence)(q, k, old || hh == 3 ? off : v, dec, bet, A, bias, m, y, T, HD, 128, 64, hh, -1e30f, st, nullptr, false, outer != 0, false, 0u); };
        check("recurrence, 128 lanes", {state(m, m0, F32), out(y, on, BF16)}, [&] { rec(true); }, [&] { rec(false); });
        release();
    }
    report();
}

void products() {
    const int N = 512, K = 768;
    for (int half = 0; half < 2; ++half) for (int kind = 0; kind < 4; ++kind) {
        g_act_f16 = half != 0; g_f32_mid = half;
        const int TM = 96;
        const auto wf = gen((size_t) N * K, 0.05f);
        bf *wb = up16(wf, false), *a = up16(gen((size_t) TM * K, 1.0f, kind), half != 0); float *w32 = up(wf), *c = (float*) alloc((size_t) TM * N * 4);
        NcLinearWeight S; S.qtype = NcQuantType::F32_IN_BF16; S.raw = (uint8_t*) wb; S.N = N; S.K = K; bf* deq = (bf*) alloc((size_t) 2 * TM * K * 2);
        for (int T : {1, 2, 3, 4, 5, 6}) {
            const std::string at = label("T", T); const char* tm = half && kind == 0 ? at.c_str() : nullptr;
            check("router's scalar product", {out(c, (size_t) T * N * 4, F32)}, [&] { before::nk::nano_f32_gemv_b16(a, wb, c, T, N, K, st); }, [&] { nc_linear_f32(cublasHandle_t{}, a, S, c, T, deq, st, nullptr, nullptr, (size_t) 2 * TM * K); }, tm);
        }
        for (int T : {1, 3, 8, 65, TM}) {
            const std::string at = label("T", T); const char* tm = half && kind == 0 ? at.c_str() : nullptr;
            check("router's product", {out(c, (size_t) T * N * 4, F32)}, [&] { bad += !before::dsa::nano_router_wmma(a, wb, c, T, N, K, st); }, [&] { bad += !nano_router_wmma(a, wb, c, T, N, K, st); }, tm);
            if (half) for (int k = 0; k < 2; ++k) {
                NcLinearWeight W; W.qtype = k ? NcQuantType::F32_IN_BF16 : NcQuantType::F32; W.raw = (uint8_t*) (k ? (void*) wb : (void*) w32); W.N = N; W.K = K;
                check("F32 product", {out(c, (size_t) T * N * 4, F32)}, [&] { before::nk::nano_linear_h16(a, W, nullptr, c, T, st); }, [&] { nano_linear_h16(a, W, nullptr, c, T, st); }, k ? tm : nullptr);
            }
        }
        // the Q8_0 products of a window; 1,030 rows: a tail
        const int QN = 1030, QK = 3072;
        std::vector<uint8_t> q((size_t) QN * (QK / 32) * 34);
        for (size_t b = 0; b < q.size(); b += 34) { const _Float16 s = (_Float16) (0.0005f + 0.0001f * (float) (rng() % 16)); std::memcpy(&q[b], &s, 2); for (int j = 2; j < 34; ++j) q[b + (size_t) j] = (uint8_t) rng(); }
        const uint8_t* W = up(q); bf* x = up16(gen((size_t) 8 * QK, 1.0f, kind), half != 0); float* y = (float*) alloc((size_t) 8 * QN * 4);
        for (int T = 1; T <= 8; ++T) for (int act = 0; act < 2; ++act) {
            const std::string at = label("T", T); const char* tm = half && kind == 0 && act == 0 ? at.c_str() : nullptr;
            const float cl = act ? 16.0f : 0.0f;
            check("Q8_0 product", {out(y, (size_t) T * QN * 4, F32)}, [&] { bad += !before::q8x::nano_q8x_linear(x, W, QK, QN, T, nullptr, y, nullptr, st, cl); },
                  [&] { bad += !nano_q8x_linear(x, W, QK, QN, T, nullptr, y, nullptr, st, cl); }, tm);
            if (act) check("Q8_0 product, 16 bits", {out(y, (size_t) T * QN * 2, half ? HALF : BF16)}, [&] { bad += !before::q8x::nano_q8x_linear(x, W, QK, QN, T, (bf*) y, nullptr, nullptr, st, cl); },
                           [&] { bad += !nano_q8x_linear(x, W, QK, QN, T, (bf*) y, nullptr, nullptr, st, cl); });
        }
        release();
    }
    report();
}

void attention() {
    const int topk = 2048, cap = 204800;
    for (int kind = 0; kind < 5; ++kind) {   // 4: all equal but the zeros' signs
        auto sf = gen((size_t) 8 * cap, 1.0f, kind == 4 ? 0 : kind);
        if (kind == 4) for (auto& x : sf) x = rng() & 1 ? 0.0f : -0.0f;
        float* sc = up(sf); int32_t* o = (int32_t*) alloc((size_t) 8 * topk * 4);
        for (int pos : {100, 2046, 5000, 12287, 60001, cap - 8}) for (int T : {1, 3, 8}) {
            const std::string at = label("kv", pos) + label(" T", T); const char* tm = kind == 0 && pos > 100 && T != 8 ? at.c_str() : nullptr;
            check("top-k of a prompt's rows", {out(o, (size_t) T * topk * 4)}, [&] { before::dsa::nano_dsa_topk_rows(sc, cap, o, pos, T, topk, st); }, [&] { nano_dsa_topk_rows(sc, cap, o, pos, T, topk, st); }, tm);
            int32_t* pd = up(std::vector<int32_t>{pos});
            check("top-k of a window", {out(o, (size_t) T * topk * 4)}, [&] { bad += !before::dsa::nano_dsa_window(nullptr, nullptr, nullptr, sc, o, pd, T, cap, topk, st, 2); },
                  [&] { bad += !nano_dsa_window(nullptr, nullptr, nullptr, sc, o, pd, T, cap, topk, st, 2); }, tm);
        }
        release();
    }
    const int cells = 6000, HD = 256, H = 16;
    for (int f = 0; f < 4; ++f) for (int kind = 0; kind < 4; ++kind) {
        g_kv_f16 = (f & 1) != 0; g_act_f16 = (f & 2) != 0;
        bf *q = up16(gen((size_t) 8 * H * HD, kind == 2 ? 10.0f : 2.0f, kind == 3 ? 3 : 0), g_kv_f16), *k = up16(gen((size_t) cells * HD, 0.35f, kind == 3 ? 2 : 0), g_kv_f16), *v = up16(gen((size_t) cells * HD, 0.8f, kind), g_kv_f16);
        std::vector<int32_t> ids((size_t) 8 * topk), pt((size_t) cells);
        for (int t = 0; t < 8; ++t) for (int i = 0; i < topk; ++i) ids[(size_t) t * topk + i] = t == 2 && i > topk - 40 ? -1 : (int32_t) (rng() % (unsigned) cells);
        for (int i = 0; i < cells; ++i) pt[(size_t) i] = i % 1000 == 999 ? -1 : (i * 7) % cells;
        int32_t *di = up(ids), *dp = up(pt); bf* o = (bf*) alloc((size_t) 8 * H * HD * 2);
        float *so = (float*) alloc((size_t) 8 * 16 * H * HD * 4), *sl = (float*) alloc((size_t) 8 * 16 * H * 2 * 4);
        for (int pos : {30, 5000}) for (int T : {1, 3, 8}) {
            const std::string at = label("kv", pos) + label(" T", T); const char* tm = f == 3 && kind == 0 && T != 8 ? at.c_str() : nullptr;
            const int32_t *sp = pos > topk ? di : nullptr, *table = kind & 1 ? dp : nullptr; int32_t* pd = up(std::vector<int32_t>{pos});
            const Out oo = out(o, (size_t) T * H * HD * 2, g_act_f16 ? HALF : BF16);
            check("attention of a prompt's rows", {oo}, [&] { before::dsa::nano_mqa_wmma(q, k, v, sp, topk, o, pos, T, st, table); }, [&] { nano_mqa_wmma(q, k, v, sp, topk, o, pos, T, st, table); }, tm);
            check("attention of a window", {oo}, [&] { bad += !before::dsa::nano_mqa_window(q, k, v, sp, topk, o, so, sl, pd, T, st, table); }, [&] { bad += !nano_mqa_window(q, k, v, sp, topk, o, so, sl, pd, T, st, table); }, tm);
        }
        release();
    }
    g_kv_f16 = false;
    report();
}

void experts() {
    const int IO = 768, FF = 4096, EX = 24, RT = 96, E = 512, KK = 10;
    // the router's selection
    for (int kind = 0; kind < 4; ++kind) for (int e : {E, 300, 33, 7}) for (int T : {1, 3, 8, 64}) for (int b = 0; b < 2; ++b) for (int space = 0; space < 2; ++space) {
        float *l = up(gen((size_t) T * e, 3.0f, kind)), *bi = b ? up(gen((size_t) e, 0.2f, kind)) : nullptr, *wt = (float*) alloc((size_t) T * KK * 4); int32_t* id = (int32_t*) alloc((size_t) T * KK * 4);
        const std::string at = label("T", T); const char* tm = kind == 0 && e == E && b && space ? at.c_str() : nullptr;
        check("router's selection", {out(id, (size_t) T * KK * 4), out(wt, (size_t) T * KK * 4, F32)}, [&] { before::nk::nc_moe_router_topk(l, bi, id, wt, T, e, KK, 2.5f, space != 0, st); },
              [&] { nc_moe_router_topk(l, bi, id, wt, T, e, KK, 2.5f, space != 0, st); }, tm);
        release();
    }
    // the grouping: an expert's entries come in any order (atomics), so they are compared sorted
    for (int T : {1, 3, 8, 96, 1000}) for (int some : {E, 40, 1}) {
        const int n = T * KK;
        std::vector<int32_t> ids((size_t) n); for (auto& x : ids) x = (int32_t) (rng() % (unsigned) some); if (some == E) { ids[0] = -3; ids[(size_t) n - 1] = E + 5; ids[(size_t) n / 2] = E - 1; }
        int32_t *di = up(ids), *gs = (int32_t*) alloc((size_t) (n + 1) * 4), *ng = (int32_t*) alloc(4), *tok = (int32_t*) alloc((size_t) n * 4), *dst = (int32_t*) alloc((size_t) n * 4);
        auto *gu = (unsigned long long*) alloc((size_t) n * 8), *gd = (unsigned long long*) alloc((size_t) n * 8);
        const uint8_t *ub = (const uint8_t*) (uintptr_t) 0x100000000ull, *db = (const uint8_t*) (uintptr_t) 0x200000000ull;
        const std::vector<Out> o = {out(gs, (size_t) (n + 1) * 4), out(ng, 4), out(gu, (size_t) n * 8), out(gd, (size_t) n * 8), out(tok, (size_t) n * 4), out(dst, (size_t) n * 4)};
        auto go = [&](bool old) { (old ? before::nx::nano_expert_plan : sk::nano_expert_plan)(di, T, KK, E, ub, 4096, db, 8192, gu, gd, gs, ng, tok, dst, n, st); };
        std::vector<uint8_t> r[2];
        for (int k = 0; k < 2; ++k) {
            prepare(o); go(k == 0); r[k] = result(o);
            int32_t* p = reinterpret_cast<int32_t*>(r[k].data()); const int groups = p[n + 1]; const auto* u = reinterpret_cast<const unsigned long long*>(p + n + 2);
            int32_t *pt = p + n + 2 + 4 * n, *pd = pt + n;
            if (groups < 1 || groups > n) { ++bad; std::printf("step3 the grouping: %d groups\n", groups); continue; }
            for (int g = 0; g < groups;) {
                int e = g + 1; while (e < groups && !std::memcmp(&u[g], &u[e], 8)) ++e;
                const int a = std::clamp(p[g], 0, n), z = std::clamp(p[e], a, n);
                for (int i = a; i < z; ++i) if (pd[i] < 0 || pd[i] >= n || pt[i] != pd[i] / KK) { ++bad; std::printf("step3 the grouping: entry %d\n", i); break; }
                std::sort(pt + a, pt + z); std::sort(pd + a, pd + z); g = e;
            }
        }
        size_t d = 0; for (size_t i = 0; i < r[0].size(); ++i) d += r[0][i] != r[1][i];
        if (d) std::printf("step3 the grouping, T %d: %zu bytes differ\n", T, d);
        add("grouping", d, r[0].size());
        const std::string at = label("T", T); if (some == E) timed("grouping", at.c_str(), [&] { go(true); }, [&] { go(false); });
        release();
    }
    // the experts, every path
    const size_t ub = (size_t) FF * sk::mxfp4_row_bytes(IO), db = (size_t) IO * sk::mxfp4_row_bytes(FF), eb = ub + db;
    std::vector<uint8_t> w(eb * EX); for (size_t i = 0; i < w.size(); ++i) w[i] = i % 17 == 0 ? (uint8_t) (i % 1700 == 0 ? 0 : 114 + rng() % 8) : (uint8_t) rng();
    uint8_t* dw; CK(cudaMalloc(&dw, w.size())); CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
    const std::vector<std::vector<int>> cases = {{1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, {2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 2, 1, 1, 1, 1, 1}, {1, 2, 3, 4, 5, 6, 7, 8}, {8, 8, 8, 8, 8, 8, 3}};
    const std::pair<int, const char*> paths[] = {{sk::kNanoPathScalar, "experts"}, {sk::kNanoPathWmmaSmall, "experts, small tiles"}, {sk::kNanoPathWmma, "experts, tiles"}, {sk::kNanoPathDp4a, "experts, integer"}};
    for (int f16 = 0; f16 < 2; ++f16) for (int kind : {0, 1, 3}) for (size_t cs = 0; cs < cases.size(); ++cs) {
        g_act_f16 = f16 != 0; g_f32_mid = f16;
        std::vector<unsigned long long> gu, gd; std::vector<int32_t> gs, tok, dst; int ne = 0;
        // (the last case: one expert's groups side by side, which the tiles read together)
        for (size_t g = 0; g < cases[cs].size(); ++g) { const auto p = (unsigned long long) (uintptr_t) (dw + ((cs == 3 ? g / 3 : g * 7 + cs) % EX) * eb); gu.push_back(p); gd.push_back(p + ub); gs.push_back(ne); for (int e = 0; e < cases[cs][g]; ++e) { tok.push_back((int) (rng() % RT)); dst.push_back(ne++); } }
        gs.push_back(ne); std::shuffle(dst.begin(), dst.end(), rng);
        const int ng = (int) cases[cs].size(); const int64_t cap = ne;
        gu.resize((size_t) ne + 1); gd.resize((size_t) ne + 1); gs.resize((size_t) ne + 2);
        auto *pu = up(gu), *pd = up(gd); int32_t *ps = up(gs), *pn = up(std::vector<int32_t>{ng}), *pt = up(tok), *pe = up(dst);
        uint16_t *x = up(to16(gen((size_t) RT * IO, 1.0f, kind), f16 != 0)), *in = (uint16_t*) alloc((size_t) ne * FF * 2); float* o = (float*) alloc((size_t) ne * IO * 4);
        for (const auto& p : paths) for (int own = 0; own < 2; ++own) {
            const std::string at = label("rows", ne); const char* tm = f16 && kind == 0 && !own ? at.c_str() : nullptr;
            before::nx::nano_experts_force_path(p.first); sk::nano_experts_force_path(p.first);
            auto go = [&](bool old) { if (old) before::nx::nano_mxfp4_grouped(pu, own ? pd : nullptr, own ? 0 : ub, ps, pn, pt, pe, cap, x, in, o, IO, FF, IO, 16.0f, st); else sk::nano_mxfp4_grouped(pu, own ? pd : nullptr, own ? 0 : ub, ps, pn, pt, pe, cap, x, in, o, IO, FF, IO, 16.0f, st, sk::NanoDown::Rows); };
            check(p.second, {out(in, (size_t) ne * FF * 2, f16 ? HALF : BF16), out(o, (size_t) ne * IO * 4, F32)}, [&] { go(true); }, [&] { go(false); }, tm);
        }
        release();
    }
    before::nx::nano_experts_force_path(sk::kNanoPathAuto); sk::nano_experts_force_path(sk::kNanoPathAuto);
    CK(cudaFree(dw));
    report();
}

// K/V streaming: 300 windows, each resolved by both kernels from the state the old one left.  The order of the misses is the atomics', so
// which missed cell gets which victim slot may differ; the misses, the victims in their order, the marks, the hand and the counters may not.
void streaming() {
    const int cells = 6000, slots = 1200, topk = 380, T = 3;
    int32_t *arr[2][7]; const size_t len[7] = {(size_t) cells, (size_t) slots, (size_t) slots, (size_t) slots, (size_t) sk::kKvCtlInts, (size_t) slots, (size_t) slots};
    sk::KvStreamMap m[2];
    for (int k = 0; k < 2; ++k) {
        for (int i = 0; i < 7; ++i) arr[k][i] = (int32_t*) alloc(len[i] * 4);
        m[k].page_table = arr[k][0]; m[k].slot_block = arr[k][1]; m[k].slot_stamp = arr[k][2]; m[k].slot_ref = arr[k][3]; m[k].ctl = arr[k][4]; m[k].miss_block = arr[k][5]; m[k].miss_slot = arr[k][6];
        m[k].n_blocks = cells; m[k].n_slots = slots; sk::kv_stream_reset(m[k], st);
    }
    uint16_t* hk = up(to16(gen((size_t) cells * 256, 1.0f), false)); uint16_t *sk_[2] = {(uint16_t*) alloc((size_t) slots * 512), (uint16_t*) alloc((size_t) slots * 512)}, *sv[2] = {(uint16_t*) alloc((size_t) slots * 512), (uint16_t*) alloc((size_t) slots * 512)};
    int32_t* di = (int32_t*) alloc((size_t) T * topk * 4);
    size_t d = 0, misses = 0; int centre = 0;
    auto rd = [&](const int32_t* p, size_t n) { std::vector<int32_t> h(n); CK(cudaMemcpy(h.data(), p, n * 4, cudaMemcpyDeviceToHost)); return h; };
    for (int it = 0; it < 300; ++it) {
        std::vector<int32_t> ids((size_t) T * topk);
        centre = (centre + (it % 50 == 49 ? 2500 : (int) (rng() % 60))) % cells;
        for (int t = 0; t < T; ++t) for (int i = 0; i < topk; ++i) ids[(size_t) t * topk + i] = i % 97 == 96 ? -1 : (centre + (int) (rng() % (it % 7 == 6 ? 5000u : 500u))) % cells;
        CK(cudaMemcpy(di, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        for (int i = 0; i < 7; ++i) CK(cudaMemcpyAsync(arr[1][i], arr[0][i], len[i] * 4, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(sk_[1], sk_[0], (size_t) slots * 512, cudaMemcpyDeviceToDevice, st)); CK(cudaMemcpyAsync(sv[1], sv[0], (size_t) slots * 512, cudaMemcpyDeviceToDevice, st));
        before::kvs::kv_stream_resolve_nano(m[0], sk_[0], sv[0], hk, hk, 256, di, topk, nullptr, 5900, T, st);
        sk::kv_stream_resolve_nano(m[1], sk_[1], sv[1], hk, hk, 256, di, topk, nullptr, 5900, T, st);
        CK(cudaStreamSynchronize(st));
        std::vector<int32_t> h[2][7]; for (int k = 0; k < 2; ++k) for (int i = 0; i < 7; ++i) h[k][i] = rd(arr[k][i], len[i]);
        const size_t n = (size_t) std::clamp(h[0][4][2], 0, slots); misses += n;
        size_t now = 0;
        for (int k = 0; k < 2; ++k) {
            std::sort(h[k][5].begin(), h[k][5].begin() + (long) n);
            for (int c = 0; c < cells; ++c) { const int s = h[k][0][(size_t) c]; now += s < -1 || s >= slots || (s >= 0 && h[k][1][(size_t) s] != c); h[k][0][(size_t) c] = s >= 0; }   // resident, and the two tables agree
            std::sort(h[k][1].begin(), h[k][1].end());
        }
        for (int i = 0; i < 7; ++i) for (size_t j = 0; j < (i >= 5 ? n : len[i]); ++j) now += h[0][i][j] != h[1][i][j];
        if (now) std::printf("step3 streaming, window %d: %zu words differ\n", it, now);
        d += now;
    }
    if (misses < 1000) { std::printf("step3 streaming: only %zu misses\n", misses); ++bad; }
    add("K/V streaming", d, misses);
    auto go = [&](bool old) { return [&, old] { if (old) before::kvs::kv_stream_resolve_nano(m[0], sk_[0], sv[0], hk, hk, 256, di, topk, nullptr, 5900, T, st); else sk::kv_stream_resolve_nano(m[1], sk_[1], sv[1], hk, hk, 256, di, topk, nullptr, 5900, T, st); }; };
    timed("K/V streaming", "all resident", go(true), go(false));
    auto cold = [&](bool old) { return [&, old] { sk::kv_stream_reset(m[old ? 0 : 1], st); go(old)(); }; };
    timed("K/V streaming", "all missing", cold(true), cold(false));
    release();
    report();
}

void sampling() {
    const int R = 48;
    for (int nv : {262144, 100003, 5000, 40}) for (int kind = 0; kind < 4; ++kind) {
        auto lf = gen((size_t) R * nv, 2.0f, kind);
        if (kind == 3) for (int i = 0; i < nv; ++i) lf[(size_t) i] = i == nv / 2 ? 1.0f : i % 3 ? std::nanf("") : -std::numeric_limits<float>::infinity();   // a row with one candidate
        if (kind == 1) for (size_t i = 0; i < lf.size(); ++i) lf[i] = i / (size_t) nv % 2 ? std::min(lf[i], 0.0f) : lf[i];                                 // rows whose largest value is a zero of either sign
        const float* l = up(lf); const int HL = 64;
        std::vector<int> hist((size_t) R * HL); for (auto& x : hist) x = (int) (rng() % (unsigned) nv);
        const int* h = up(hist); int* o = (int*) alloc((size_t) R * 4); const float* bias = up(gen((size_t) nv, 0.5f));
        for (int c = 0; c < 8; ++c) {
            sk::SamplerParams p; const int ks[4] = {20, 64, 1, 0};
            p.top_k = ks[c & 3]; p.top_p = c & 4 ? 1.0f : 0.95f; p.temperature = c & 4 ? 40.0f : 1.0f; p.seed = rng(); p.counter = rng(); p.min_p = c == 3 ? 0.05f : 0.0f;
            const bool pen = c == 1 || c == 6; if (pen) { p.penalty_last_n = 64; p.penalty_repeat = 1.3f; p.penalty_freq = 0.2f; p.penalty_present = 0.1f; }
            if (c == 5) p.logit_bias = bias;
            for (int rows : {1, 3, R}) {
                const std::string at = label("rows", rows) + label(" k", p.top_k); const char* tm = nv == 262144 && kind == 0 && (c == 0 || c == 5) && rows <= 3 ? at.c_str() : nullptr;
                check("sampler", {out(o, (size_t) rows * 4)}, [&] { before::smp::sample_tokens(l, rows, nv, pen ? h : nullptr, pen ? HL : 0, p, o, st); }, [&] { sk::sample_tokens(l, rows, nv, pen ? h : nullptr, pen ? HL : 0, p, o, st); }, tm);
            }
        }
        // the draft's probability and the check for a value that is not finite
        std::vector<int32_t> ids((size_t) R); for (int r = 0; r < R; ++r) ids[(size_t) r] = (int32_t) (std::max_element(lf.begin() + (long) r * nv, lf.begin() + (long) (r + 1) * nv, [](float a, float b) { return !(a != a) && (b == b) && a < b; }) - (lf.begin() + (long) r * nv));
        const int32_t* di = up(ids); float* pr = (float*) alloc((size_t) R * 4); void* ws = alloc(sk::row_top_prob_scratch_bytes(R)); uint32_t* fl = (uint32_t*) alloc((size_t) R * sk::kNonfiniteBlocks * 4);
        for (int rows : {1, 3, 16}) {
            const std::string at = label("rows", rows); const char* tm = nv == 262144 && kind == 0 ? at.c_str() : nullptr;
            const Out op = out(pr, (size_t) rows * 4, F32);
            check("draft's probability", {op}, [&] { before::vk::row_top_prob(l, rows, nv, di, pr, st); }, [&] { sk::row_top_prob(l, rows, nv, di, pr, st); }, tm);
            check("the same over blocks", {op}, [&] { before::vk::row_top_prob_split(l, rows, nv, di, pr, ws, st); }, [&] { sk::row_top_prob_split(l, rows, nv, di, pr, ws, st); }, tm);
            check("finite check", {out(fl, (size_t) rows * sk::kNonfiniteBlocks * 4)}, [&] { before::vk::logits_nonfinite_rows(l, rows, nv, fl, st); }, [&] { sk::logits_nonfinite_rows(l, rows, nv, fl, st); }, tm);
        }
        release();
    }
    report();
}
}  // namespace

/// Differences found (0: all the same bits).  The current device.  A part repeats its short cases during its first 3 s.
int nano_step3_parity() {
    const int mid = g_f32_mid; const bool act = g_act_f16, kv = g_kv_f16;
    CK(cudaStreamCreate(&st));
    const auto t0 = std::chrono::steady_clock::now();
    const std::pair<const char*, void (*)()> parts[] = {{"norms", norms}, {"ssm", ssm}, {"shapes", shapes}, {"products", products}, {"attention", attention}, {"experts", experts}, {"streaming", streaming}, {"sampling", sampling}};
    for (const auto& p : parts) {
        const auto t = std::chrono::steady_clock::now();
        again_until = clock_s() + 3.0;
        p.second();
        g_f32_mid = mid; g_act_f16 = act; g_kv_f16 = kv;
        std::printf("step3 %s: %.1f s\n", p.first, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
    }
    std::printf("step3: %s, %zu repeats, %.1f s\n", bad ? "DIFFERENCES" : "all the same bits", again, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    CK(cudaStreamDestroy(st));
    return bad;
}
