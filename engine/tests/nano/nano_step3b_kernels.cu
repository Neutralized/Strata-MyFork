// tests/nano/nano_step3b_kernels.cu - nano_bits_parity's part "step3kernels": the kernels whose live shapes and formats became constants and
// whose rows are read and written 16 bytes at a time, against the ones before (nano_step3b_kernels_before*.cu): the same inputs, every output
// and state compared bit for bit (a NaN equals a NaN), both timed.  Each kernel at the model's shape and format (the constants) and beside it
// (the general code).  Inputs: random; few distinct values (ties) with zeros of both signs; denormals, huge values, infinities and NaN.
// Part "step3probe" (nano_step3b_probe): what this card's instructions give, for decisions about kernels (prints; fails only where the engine
// relies on the answer).  Its kernels: nano_step3b_probe.cuh, compiled in both F32 denormal modes.
#include "nano_kernels.cuh"
#include "nano_select_before.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/hip_unsloth_wmma.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/nano_experts.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/nano/act16.hpp"
#include "strata/nano/f32_mid.hpp"
#include "strata/nano/state.hpp"
#include "nano_step3b_probe.hpp"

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

namespace nano_step3b_before {   // nano_step3b_kernels_before.cu, nano_step3b_kernels_before_std.cu
namespace nk {
using namespace strata::nano::nk;
void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams, int T, int H, int R, cudaStream_t stream);
void nc_wide_read_rmsnorm(const float* streams, const float* d_read_param, const __nv_bfloat16* norm_w, __nv_bfloat16* out, int T, int H, int R, float
    eps, cudaStream_t stream, bool prebaked, uint8_t* out_act_q8);
void nc_wide_read2_rmsnorm(const float* streams, const float* read_a, const __nv_bfloat16* norm_a, __nv_bfloat16* out_a, const float* read_b, const
    __nv_bfloat16* norm_b, __nv_bfloat16* out_b, int T, int H, float eps, cudaStream_t stream, bool prebaked);
void nc_wide_write_read(float* streams, const __nv_bfloat16* update, const __nv_bfloat16* extra_update, const float* d_write_param, const float*
    d_ret_param, float max_forget, const float* d_read_param, const __nv_bfloat16* norm_w, __nv_bfloat16* out, int T, int H, float eps, cudaStream_t
    stream, bool prebaked, bool u32);
void nc_wide_write(float* streams, const __nv_bfloat16* update, const __nv_bfloat16* extra_update, const float* d_write_param, const float*
    d_ret_param, float max_forget, int T, int H, int R, cudaStream_t stream, bool prebaked, bool u32);
void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w, __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream);
void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w, __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream, uint8_t*
    out_act_q8);
void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w, const __nv_bfloat16* b, __nv_bfloat16* out, int T, int H, float eps,
    cudaStream_t stream, uint8_t* out_act_q8, bool f16);
void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream, uint8_t* out_act_q8, int K_per_tok);
void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n, cudaStream_t stream);
void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int T, int H, cudaStream_t stream);
void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq, const
    __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk, const __nv_bfloat16* v_in, __nv_bfloat16* v_out,
    __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv, int T, cudaStream_t stream, __nv_bfloat16* q_hist, __nv_bfloat16* k_hist, __nv_bfloat16*
    v_hist, bool ro);
bool nc_gdp_wy_prefill(cublasHandle_t cublas, void* workspace, size_t workspace_bytes, const __nv_bfloat16* q, const __nv_bfloat16* k, const
    __nv_bfloat16* v, const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw, const float* A_log, const float* dt_bias, float* ssm_state,
    __nv_bfloat16* out, int T, int n_heads, float decay_lower_bound, cudaStream_t stream, bool neg_exp_a_prebaked, bool hh_outer, unsigned f32);
void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z, const __nv_bfloat16* w, __nv_bfloat16* out, int T, int n_heads, int
    head_v_dim, float eps, cudaStream_t stream, uint8_t* out_act_q8, bool x32);
void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v, void* k_cache, void* v_cache, int pos_start, int T, int head_dim, cudaStream_t
    stream, NcKvType kv_type, const int32_t* pos_d);
void nano_kv_append_stream(const __nv_bfloat16* k, const __nv_bfloat16* v, void* host_k, void* host_v, void* stage_k, void* stage_v, void* slot_k,
    void* slot_v, const int32_t* page_table, int pos_start, int T, int head_dim, cudaStream_t stream, const int32_t* pos_d);
void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, __nv_bfloat16* idx_k_cache, int pos_start, int T, int idx_dim, cudaStream_t stream, const
    int32_t* pos_d);
void nano_dsa_window_pre(const __nv_bfloat16* k, const __nv_bfloat16* v, void* host_k, void* host_v, void* slot_k, void* slot_v, const int32_t*
    page_table, const __nv_bfloat16* ik, const __nv_bfloat16* ikw, const __nv_bfloat16* ikb, __nv_bfloat16* idx_k_cache, const __nv_bfloat16* x, const
    __nv_bfloat16* xw, const __nv_bfloat16* xb, __nv_bfloat16* qin, const int32_t* pos_d, int T, int H, float eps, bool f16, cudaStream_t st);
void nc_moe_router_topk(const float* router_logits, const float* router_biases, int32_t* topk_ids, float* topk_weights, int T, int E, int K, float
    routed_scale, bool bias_in_score_space, cudaStream_t stream);
void nano_gdp_replay_pack(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* decay, const __nv_bfloat16*
    beta, void* replay, int row0, int T, int dq, int dk, int dv, int dd, int db, size_t row_bytes, cudaStream_t stream, unsigned f32);
void nano_gdp_replay_unpack(const void* replay, int row0, int T, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v, __nv_bfloat16* decay,
    __nv_bfloat16* beta, int dq, int dk, int dv, int dd, int db, size_t row_bytes, cudaStream_t stream, unsigned f32);
void nano_bf16_to_f16(__nv_bfloat16* x, int64_t n, cudaStream_t st);
void nano_quant_q8_1(const __nv_bfloat16* x, void* xq, int T, int K, cudaStream_t stream);
void nano_linear_h16(const __nv_bfloat16* A, const NcLinearWeight& W, __nv_bfloat16* C, float* Cf, int M, cudaStream_t st);
bool nano_q8_linear(const __nv_bfloat16* A, const NcLinearWeight& W, __nv_bfloat16* C, float* Cf, int T, const NanoLinBufs& b, cudaStream_t stream,
    bool xq_ready, const NanoSplit6* split, float act);
void act16_rows(const float* in, uint16_t* out, int64_t n, void* stream);
}
namespace dsa {
using namespace strata::nano::nk;
void nano_dsa_scores_wmma(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k, float* scores, int stride, int
    pos_start, int T, cudaStream_t st);
bool nano_dsa_window(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k, float* scores, int32_t* out, const int32_t*
    pos_d, int T, int capacity, int topk, cudaStream_t st, int parts);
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
void nano_expert_combine(const float* parts, const float* weights, float* out, int T, int k, int n_out, void* stream);
}
namespace kvs {
using namespace strata::kernels;
void kv_stream_resolve_nano(const KvStreamMap& m, uint16_t* slot_k, uint16_t* slot_v, const uint16_t* host_k, const uint16_t* host_v, int row_bf16,
    const int32_t* ids, int topk, const int32_t* pos_d, int pos, int T, void* stream);
int64_t kv_stream_warm_nano(const KvStreamMap& m, uint16_t* slot_k, uint16_t* slot_v, const uint16_t* stage_k, const uint16_t* stage_v, int row_bf16,
    int64_t end, void* stream);
}
namespace smp {
using namespace strata::kernels;
void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len, const SamplerParams& p_in, int* out, void*
    stream);
bool sample_tokens_spec(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len, const SamplerParams& p, const int32_t*
    dtok, const int32_t* qbuf, int n_q, int* out, void* stream);
}
namespace vk {
using namespace strata::kernels;
void logits_nonfinite_rows(const float* logits, int n_rows, int n, uint32_t* flags, void* stream);
void argmax_rows(const float* logits, int n_rows, int n, void* scratch, int32_t* out, void* stream);
void argmax_rows_val_idx(const float* logits, int n_rows, int n, int idx_offset, void* scratch, float* out_val, int32_t* out_idx, void* stream);
void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst, int32_t* tok_dst, int32_t* out, int j,
    void* stream, const float* probs, float* out_p);
void copy_row_to_first(const int32_t* row_dev, float* a, int64_t a_n, float* b, int64_t b_n, float* c, int64_t c_n, void* stream);
}
namespace el {
using namespace strata::kernels;
void doorbell_publish(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k, float* x_out, int32_t* ids_out, float*
    weights_out, uint32_t* d_seq, void* stream);
void doorbell_publish_res(const float* x, const int32_t* ids, const int32_t* d_res, int n_expert, int64_t n, int64_t k, float* x_out, int32_t*
    ids_out, uint32_t* d_seq, void* stream);
void doorbell_publish_value(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k, float* x_out, int32_t* ids_out, float*
    weights_out, uint32_t* d_seq, uint32_t value, void* stream);
void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, void* stream);
void copy_from_mapped_multi(const MappedCopy* copies, int n, void* stream);
}
namespace deq {
using namespace strata::kernels;
void dequant_bf16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out, void* stream);
void dequant_f16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out, void* stream);
void dequant_f32(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, float* out, void* stream);
}
namespace gemm {
using namespace strata::kernels::hip_unsloth;
bool hip_unsloth_wmma_gemm_f16(const uint16_t* X, int64_t ldx, const uint16_t* W, int64_t ldw, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
    float beta, void* stream);
bool hip_unsloth_wmma_gemm_bf16(const uint16_t* X, int64_t ldx, const uint16_t* W, int64_t ldw, float* Y, int64_t T, int64_t N, int64_t K, int64_t
    ldy, float beta, void* stream);
}
}
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)
namespace {
using namespace strata::nano::nk;
namespace before = nano_step3b_before;
namespace sk = strata::kernels;
using bf = __nv_bfloat16;
using strata::nano::g_act_f16;
using strata::nano::g_f32_mid;
using strata::nano::g_kv_f16;

cudaStream_t st;
std::mt19937 rng(73);
int bad = 0;
std::vector<void*> held;   // the case's buffers

void* alloc(size_t n) { void* d; CK(cudaMalloc(&d, n)); CK(cudaMemset(d, 0, n)); CK(cudaDeviceSynchronize()); held.push_back(d); return d; }
template <class T> T* up(const std::vector<T>& v) { T* d = static_cast<T*>(alloc(std::max<size_t>(1, v.size()) * sizeof(T))); if (!v.empty()) CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
void release() { CK(cudaStreamSynchronize(st)); for (void* p : held) CK(cudaFree(p)); held.clear(); }

// kind 0: normal; 1: 13 distinct values, -0 and +0 among them; 2: one value in 97 a denormal (of F32 or fp16), a huge or a tiny one; 3: also
// infinities and NaN
std::vector<float> gen(size_t n, float s, int kind = 0) {
    static const std::vector<float> pool = [] { std::normal_distribution<float> nd(0.0f, 1.0f); std::vector<float> p((1u << 20) + 7); for (auto& x : p) x = nd(rng); return p; }();   // (one call a value would be most of the test's time)
    size_t at = rng() % pool.size();
    auto next = [&] { if (++at >= pool.size()) at = rng() % 1000; return pool[at] * s; };
    std::vector<float> v(n);
    const float inf = std::numeric_limits<float>::infinity(), odd[10] = {1e-40f, -3e-42f, 60000.0f * s, -60000.0f * s, 1e-30f, 3e-6f, -4e-7f, inf, -inf, std::nanf("")};
    for (auto& x : v) {
        if (kind == 1) { const int k = (int) (rng() % 13); x = k == 0 ? -0.0f : k == 1 ? 0.0f : (float) (k - 7) * 0.25f * s; }
        else { x = next(); if (kind >= 2 && rng() % 97 == 0) x = odd[rng() % (kind == 3 ? 10 : 7)]; }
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
enum Kind { RAW, F32, HALF, BF16, F32Z, SCRATCH };   // F32Z: a zero of either sign is the same; SCRATCH: refilled before each run, not compared
struct Out { void* p; size_t bytes; Kind kind; std::vector<uint8_t> start; };   // start empty: 0xFF, a NaN no kernel makes; 0xAB where it is no float (-1 is a result there)
Out out(void* p, size_t bytes, Kind k = RAW) { return {p, bytes, k, {}}; }
template <class T> Out state(T* p, const std::vector<T>& v, Kind k) { Out o{p, v.size() * sizeof(T), k, {}}; o.start.resize(o.bytes); std::memcpy(o.start.data(), v.data(), o.bytes); return o; }
void canon(std::vector<uint8_t>& b, Kind k) {
    if (k == F32Z) for (size_t i = 0; i + 4 <= b.size(); i += 4) { uint32_t u; std::memcpy(&u, &b[i], 4); if (u == 0x80000000u) std::memset(&b[i], 0, 4); }
    if (k == F32 || k == F32Z) for (size_t i = 0; i + 4 <= b.size(); i += 4) { uint32_t u; std::memcpy(&u, &b[i], 4); if (u != 0xffffffffu && (u & 0x7fffffffu) > 0x7f800000u) { u = 0x7fc00000u; std::memcpy(&b[i], &u, 4); } }
    if (k == HALF || k == BF16) for (size_t i = 0; i + 2 <= b.size(); i += 2) { uint16_t u; std::memcpy(&u, &b[i], 2); if (u != 0xffffu && (u & 0x7fffu) > (k == HALF ? 0x7c00u : 0x7f80u)) { u = 0x7fff; std::memcpy(&b[i], &u, 2); } }
}
using Go = std::function<void()>;
struct Sum { size_t diff = 0, bytes = 0; int cases = 0; std::string times; };
std::map<std::string, Sum> sums;
std::vector<std::string> order;

void prepare(const std::vector<Out>& o) {
    for (const Out& x : o) {
        if (x.bytes == 0) continue;
        if (x.start.empty()) CK(cudaMemsetAsync(x.p, x.kind == RAW ? 0xAB : 0xFF, x.bytes, st));
        else CK(cudaMemcpyAsync(x.p, x.start.data(), x.bytes, cudaMemcpyHostToDevice, st));
    }
    CK(cudaStreamSynchronize(st));
}
void launched() { const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess && e != cudaErrorNotReady) { std::fprintf(stderr, "step3b: a launch failed: %s\n", cudaGetErrorString(e)); std::exit(2); } }
std::vector<uint8_t> result(const std::vector<Out>& o) {
    std::vector<uint8_t> all;
    launched();
    CK(cudaStreamSynchronize(st));
    for (const Out& x : o) {
        if (x.kind == SCRATCH || x.bytes == 0) continue;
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
        launched();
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
        if (k > 0) { ++again; if (n != was && was == 0) std::printf("step3b %s: differs in run %d, not in the first\n", name.c_str(), k + 1); }
        if (clock_s() - t > 0.008) break;   // a long case: once
    }
    size_t live = 0;
    size_t at0 = 0;
    for (const Out& x : o) if (x.kind != SCRATCH) { const uint8_t fill = x.kind == RAW ? 0xAB : 0xFF; for (size_t i = 0; i < x.bytes; ++i) live += !x.start.empty() || ra[at0 + i] != fill; at0 += x.bytes; }
    if (live == 0) { std::printf("step3b %s: nothing was written\n", name.c_str()); ++n; }
    if (n) std::printf("step3b %s, case %d: %zu bytes differ (of %zu a run)\n", name.c_str(), sums[name].cases + 1, n, ra.size());
    add(name, n, ra.size());
    if (at) timed(name, at, a, b);
}
void report() {
    for (const auto& n : order) { const Sum& s = sums[n]; std::printf("step3b %-28s %3d cases, %zu differing bytes of %zu; us%s\n", n.c_str(), s.cases, s.diff, s.bytes, s.times.c_str()); }
    std::fflush(stdout);
    order.clear(); sums.clear();
}
std::string label(const char* k, int v) { return std::string(k) + std::to_string(v); }

const char* at_if(bool on, const std::string& s) { return on ? s.c_str() : nullptr; }

void streams() {
    const std::vector<int> all = {1, 2, 3, 4, 5, 6, 7, 8, 40, 513}, few = {1, 3, 40};
    for (int H : {3072, 1536, 768}) for (int wide = 0; wide < 2; ++wide) for (int kind = 0; kind < 4; ++kind) for (int T : H == 3072 ? all : few) {
        if (T > 40 && kind == 1) continue;
        g_act_f16 = wide != 0; g_f32_mid = wide;
        const Kind o16 = wide ? HALF : BF16;
        const std::string at = label("T", T); const char* tm = at_if(H == 3072 && wide && kind == 0 && (T <= 3 || T == 513), at);
        const size_t N = (size_t) T * H, n = N * 2;
        const auto s0 = gen(N * 3, 2.0f, kind);
        float *s = up(s0), *ra = up(std::vector<float>{0.9f, 0.4f, 0.7f}), *rb = up(std::vector<float>{0.2f, 1.1f, 0.5f}), *keep = up(std::vector<float>{0.97f, 0.99f, 0.95f});
        bf *na = up16(gen((size_t) H, 1.0f), false), *nb = up16(gen((size_t) H, 1.0f), false), *ba = up16(gen((size_t) H, 0.3f), false);
        const auto x16 = to16(gen(N, 1.0f, kind), wide != 0);
        bf *oa = (bf*) alloc(n), *ob = (bf*) alloc(n), *in = (bf*) up(x16), *in2 = up16(gen(N, 1.0f, kind), wide != 0);
        float* f32 = up(gen(N, 1.0f, kind));
        check("token rows to streams", {out(s, N * 12, F32)}, [&] { before::nk::nc_embed_to_wide_streams(in, s, T, H, 3, st); }, [&] { nc_embed_to_wide_streams(in, s, T, H, 3, st); }, tm);
        const std::vector<Out> start = {state(s, s0, F32)}; prepare(start);
        check("read", {out(oa, n, o16)}, [&] { before::nk::nc_wide_read_rmsnorm(s, ra, na, oa, T, H, 3, 1e-5f, st, true, nullptr); }, [&] { nc_wide_read_rmsnorm(s, ra, na, oa, T, H, 3, 1e-5f, st, true, nullptr); }, tm);
        check("two reads", {out(oa, n, o16), out(ob, n, o16)}, [&] { before::nk::nc_wide_read2_rmsnorm(s, ra, na, oa, rb, nb, ob, T, H, 1e-5f, st, true); },
              [&] { nc_wide_read2_rmsnorm(s, ra, na, oa, rb, nb, ob, T, H, 1e-5f, st, true); }, tm);
        const bf *upd = wide ? (const bf*) f32 : in, *ext = wide ? (const bf*) up(gen(N, 0.5f, kind)) : up16(gen(N, 0.5f, kind), false);
        for (int e = 0; e < 2; ++e) for (int baked = 0; baked < 2; ++baked) {
            const bf* x = e ? ext : nullptr; const char* t2 = baked ? tm : nullptr;
            check(e ? "two updates and read" : "write and read", {state(s, s0, F32), out(oa, n, o16)}, [&] { before::nk::nc_wide_write_read(s, upd, x, rb, keep, 1.0f, ra, na, oa, T, H, 1e-5f, st, baked != 0, wide != 0); },
                  [&] { nc_wide_write_read(s, upd, x, rb, keep, 1.0f, ra, na, oa, T, H, 1e-5f, st, baked != 0, wide != 0); }, t2);
            check(e ? "write of two updates" : "write", {state(s, s0, F32)}, [&] { before::nk::nc_wide_write(s, upd, x, rb, keep, 1.0f, T, H, 3, st, baked != 0, wide != 0); },
                  [&] { nc_wide_write(s, upd, x, rb, keep, 1.0f, T, H, 3, st, baked != 0, wide != 0); }, t2);
        }
        check("RMSNorm", {out(oa, n, o16)}, [&] { before::nk::nc_rmsnorm_bf16(in, na, oa, T, H, 1e-5f, st); }, [&] { nc_rmsnorm_bf16(in, na, oa, T, H, 1e-5f, st); }, tm);
        check("RMSNorm of F32", {out(oa, n, o16)}, [&] { before::nk::nc_rmsnorm_f32_to_bf16(f32, na, oa, T, H, 1e-5f, st, nullptr); }, [&] { nc_rmsnorm_f32_to_bf16(f32, na, oa, T, H, 1e-5f, st, nullptr); }, tm);
        for (int w : {H, 128})
            check(w == 128 ? "LayerNorm of 128" : "LayerNorm", {out(oa, (size_t) T * w * 2, o16)}, [&] { before::nk::nc_layernorm_bf16(in, na, ba, oa, T, w, 1e-6f, st, nullptr, wide != 0); },
                  [&] { nc_layernorm_bf16(in, na, ba, oa, T, w, 1e-6f, st, nullptr, wide != 0); }, tm);
        const Out relu = state((uint16_t*) in, x16, o16);
        check("clamped ReLU^2", {relu}, [&] { before::nk::nc_clamped_relu2_inplace(in, (int64_t) N, 16.0f, st, nullptr, 0); }, [&] { nc_clamped_relu2_inplace(in, (int64_t) N, 16.0f, st, nullptr, 0); }, tm);
        check("clamped ReLU^2", {relu}, [&] { before::nk::nc_clamped_relu2_inplace(in, (int64_t) N - 3, 16.0f, st, nullptr, 0); }, [&] { nc_clamped_relu2_inplace(in, (int64_t) N - 3, 16.0f, st, nullptr, 0); });
        prepare({relu});
        for (int cut : {0, 5}) check("sum of rows", {out(oa, n - (size_t) cut * 2, o16)}, [&] { before::nk::nc_add_bf16(in, in2, oa, (int64_t) N - cut, st); }, [&] { nc_add_bf16(in, in2, oa, (int64_t) N - cut, st); }, cut ? nullptr : tm);
        bf* two = (bf*) alloc(n * 2);
        check("rows side by side", {out(two, n * 2, o16)}, [&] { before::nk::nc_concat_bf16(in, in2, two, T, H, st); }, [&] { nc_concat_bf16(in, in2, two, T, H, st); }, tm);
        // F32 rows to 16 bits, bf16 to fp16, the int8 blocks of an activation
        for (int cut : {0, 1, 8}) check("F32 to 16 bits", {out(oa, n - (size_t) cut * 2, o16)}, [&] { before::nk::act16_rows(f32, (uint16_t*) oa, (int64_t) N - cut, st); }, [&] { strata::nano::act16_rows(f32, (uint16_t*) oa, (int64_t) N - cut, st); }, cut ? nullptr : tm);
        const auto b16 = to16(gen(N, 1.0f, kind), false); bf* bh = (bf*) up(b16);
        for (int cut : {0, 3}) { Out o = state((uint16_t*) bh, b16, HALF); check("bf16 to fp16", {o}, [&] { before::nk::nano_bf16_to_f16(bh, (int64_t) N - cut, st); }, [&] { nano_bf16_to_f16(bh, (int64_t) N - cut, st); }, cut ? nullptr : tm); }
        {
            void* q8 = alloc((size_t) T * (H / 32) * 64);
            check("int8 blocks", {out(q8, (size_t) T * (H / 32) * 36)}, [&] { before::nk::nano_quant_q8_1(in, q8, T, H, st); }, [&] { nano_quant_q8_1(in, q8, T, H, st); }, tm);
        }
        release();
    }
    // the norms' quotients: one row, its sum driven over many sizes
    g_act_f16 = true; g_f32_mid = 1;
    for (int k = 0; k < 16; ++k) {
        const int T = 256, H = 3072; std::vector<float> v((size_t) T * H); std::uniform_real_distribution<float> e(-14.0f, 13.0f);
        for (int t = 0; t < T; ++t) { const float s = std::exp2(e(rng)); std::normal_distribution<float> nd(0.0f, s); for (int i = 0; i < H; ++i) v[(size_t) t * H + i] = nd(rng); }
        float* f = up(v); bf *w = up16(gen(H, 1.0f), false), *b = up16(gen(H, 1.0f), false), *h = up16(v, true), *o = (bf*) alloc((size_t) T * H * 2);
        const Out oo = out(o, (size_t) T * H * 2, HALF);
        check("RMSNorm, sizes", {oo}, [&] { before::nk::nc_rmsnorm_f32_to_bf16(f, w, o, T, H, 1e-5f, st, nullptr); }, [&] { nc_rmsnorm_f32_to_bf16(f, w, o, T, H, 1e-5f, st, nullptr); });
        check("LayerNorm, sizes", {oo}, [&] { before::nk::nc_layernorm_bf16(h, w, b, o, T, H, 1e-6f, st, nullptr, true); }, [&] { nc_layernorm_bf16(h, w, b, o, T, H, 1e-6f, st, nullptr, true); });
        check("LayerNorm of 128, sizes", {oo}, [&] { before::nk::nc_layernorm_bf16(h, w, b, o, T * 24, 128, 1e-6f, st, nullptr, true); }, [&] { nc_layernorm_bf16(h, w, b, o, T * 24, 128, 1e-6f, st, nullptr, true); });
        release();
    }
    report();
}

void ssm() {
    const int HD = 24, d[3] = {3072, 9216, 4608};
    cublasHandle_t blas; if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) std::exit(2);
    for (int wide = 0; wide < 2; ++wide) for (int kind = 0; kind < 4; ++kind) for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 40, 512, 4096}) {
        if (T >= 512 && (kind == 1 || (T == 4096 && (kind != 0 || !wide)))) continue;
        g_act_f16 = wide != 0; g_f32_mid = wide;
        const Kind o16 = wide ? HALF : BF16;
        const std::string at = label("T", T); const char* tm = at_if(wide && kind == 0 && (T <= 3 || T >= 512), at);
        for (int odd = 0; odd < (T <= 9 ? 2 : 1); ++odd) {   // odd: widths the general code takes
            const int w3[3] = {d[0] - odd * 256, d[1], d[2] - odd * 8};
            bf *in[3], *w[3], *o[3], *sp[3]; std::vector<uint16_t> s0[3];
            for (int i = 0; i < 3; ++i) {
                in[i] = up16(gen((size_t) T * w3[i], 1.0f, kind), wide != 0); w[i] = up16(gen((size_t) 4 * w3[i], 0.5f), false);
                s0[i] = to16(gen((size_t) 3 * w3[i], 1.0f, kind), wide != 0); sp[i] = (bf*) up(s0[i]); o[i] = (bf*) alloc((size_t) T * w3[i] * 2);
            }
            auto conv = [&](bool old, bf* q_out, bool ro) {
                (old ? before::nk::nc_gdp_conv1d_silu_qkv : nc_gdp_conv1d_silu_qkv)(in[0], q_out, sp[0], w[0], w3[0], in[1], o[1], sp[1], w[1], w3[1], in[2], o[2], sp[2], w[2], w3[2], T, st, nullptr, nullptr, nullptr, ro);
            };
            std::vector<Out> os; for (int i = 0; i < 3; ++i) os.push_back(state((uint16_t*) sp[i], s0[i], o16));
            for (int i = 2; i >= 0; --i) os.push_back(out(o[i], (size_t) T * w3[i] * 2, o16));
            for (int ro = 0; ro < 2; ++ro) check(ro ? "convolution, read-only" : "convolution", os, [&] { conv(true, o[0], ro != 0); }, [&] { conv(false, o[0], ro != 0); }, odd ? nullptr : tm);
            os.pop_back();
            if (T <= 8) check("commit's convolution", os, [&] { conv(true, nullptr, false); }, [&] { conv(false, nullptr, false); }, odd ? nullptr : tm);
        }
        if (T <= 40) {   // the output over the input
            bf *x[3], *w[3], *sp[3]; std::vector<Out> os;
            for (int i = 0; i < 3; ++i) {
                const auto x0 = to16(gen((size_t) T * d[i], 1.0f, kind), wide != 0), s0 = to16(gen((size_t) 3 * d[i], 1.0f, kind), wide != 0);
                x[i] = (bf*) up(x0); sp[i] = (bf*) up(s0); w[i] = up16(gen((size_t) 4 * d[i], 0.5f), false); os.push_back(state((uint16_t*) x[i], x0, o16)); os.push_back(state((uint16_t*) sp[i], s0, o16));
            }
            auto conv = [&](bool old) { (old ? before::nk::nc_gdp_conv1d_silu_qkv : nc_gdp_conv1d_silu_qkv)(x[0], x[0], sp[0], w[0], d[0], x[1], x[1], sp[1], w[1], d[1], x[2], x[2], sp[2], w[2], d[2], T, st, nullptr, nullptr, nullptr, false); };
            check("convolution in place", os, [&] { conv(true); }, [&] { conv(false); });
        }
        // the gated norm; 23 heads or bf16 x: the general code
        for (int heads : {HD, 23}) for (int x32 = 0; x32 < 2; ++x32) {
            const size_t n = (size_t) T * heads * 64;
            bf *z = up16(gen(n, 1.5f, kind), wide != 0), *nw = up16(gen((size_t) heads * 64, 1.0f), false), *g = (bf*) alloc(n * 2);
            const bf* x = x32 ? (const bf*) up(gen(n, 1.0f, kind)) : up16(gen(n, 1.0f, kind), false);
            check("gated norm", {out(g, n * 2, o16)}, [&] { before::nk::nc_gdp_o_norm_gated(x, z, nw, g, T, heads, 64, 1e-5f, st, nullptr, x32 != 0); },
                  [&] { nc_gdp_o_norm_gated(x, z, nw, g, T, heads, 64, 1e-5f, st, nullptr, x32 != 0); }, heads == HD && x32 ? tm : nullptr);
        }
        release();
    }
    // the prompt's SSM: finite inputs (its triangular products leave out 0 x value), every format and order
    for (int kind = 0; kind < 3; ++kind) for (int T : {1, 31, 32, 33, 64, 200, 512, 4096}) for (unsigned f = 0; f < 4; ++f) for (int half = 0; half < 2; ++half) for (int o = 0; o < 4; ++o) {
        const bool live = f == 3 && half == 1 && o == 3;
        if (T != 33 && !live && !(T == 200 && o == 3)) continue;
        if (T == 4096 && kind != 0) continue;
        g_act_f16 = half != 0; g_f32_mid = 1;
        const bool prebaked = (o & 1) != 0, outer = (o & 2) != 0;
        const std::string at = label("T", T); const char* tm = at_if(live && kind == 0 && T >= 512, at);
        bf *q = up16(gen((size_t) T * HD * 128, 1.0f, kind), half != 0), *k = up16(gen((size_t) T * 3 * HD * 128, 1.0f, kind), half != 0), *v = up16(gen((size_t) T * 3 * HD * 64, 1.0f, kind), half != 0);
        const auto fd = gen((size_t) T * HD, 1.0f, kind), fb = gen((size_t) T * 3 * HD, 1.0f, kind);
        bf *dec = f & 1u ? (bf*) up(fd) : up16(fd, false), *bet = f & 1u ? (bf*) up(fb) : up16(fb, false);
        std::vector<float> a((size_t) HD); for (auto& x : a) x = (prebaked ? -0.5f : 0.1f) - (float) (rng() % 1000) * 0.002f;
        float *A = up(a), *bias = up(gen(HD, 0.5f));
        const auto m0 = gen((size_t) HD * 64 * 128, 0.3f, kind); float* m = up(m0);
        const size_t on = (size_t) T * HD * 64 * (f & 2u ? 4 : 2); bf* y = (bf*) alloc(on);
        const size_t wb = nc_gdp_wy_workspace_bytes(T == 200 ? 96 : std::min(T, 1024), HD); void* ws = alloc(wb);   // (200 and 4096: in several pieces)
        auto wy = [&](bool old) {
            if (!(old ? before::nk::nc_gdp_wy_prefill : nc_gdp_wy_prefill)(blas, ws, wb, q, k, v, dec, bet, A, bias, m, y, T, HD, -1e30f, st, prebaked, outer, f)) { std::printf("step3b the prompt's SSM was refused\n"); ++bad; }
        };
        check("prompt's SSM", {state(m, m0, F32), out(y, on, f & 2u ? F32 : BF16), out(ws, wb, SCRATCH)}, [&] { wy(true); }, [&] { wy(false); }, tm);
        release();
    }
    // the live form where the products left out as zeros show: strong decays (sums that underflow: a zero's sign may differ), then a NaN in the
    // key (head 3), the value (head 11) and the beta (head 7) of a token.  Rows before that token in its block of 32 were NaN by 0 x NaN and may
    // be the finite values now: those of the same input without the NaN; from the token on, and in the state, nothing changes.
    g_act_f16 = true; g_f32_mid = 1;
    for (int nan = 0; nan < 2; ++nan) for (int tok : nan ? std::vector<int>{0, 9, 20, 47} : std::vector<int>{0, 1, 2, 3}) {
        const int T = 96;
        auto kf = gen((size_t) T * 3 * HD * 128, 1.0f), vf = gen((size_t) T * 3 * HD * 64, 1.0f), bf_ = gen((size_t) T * 3 * HD, 1.0f), df = gen((size_t) T * HD, 1.0f);
        const auto k0 = kf, v0 = vf, b0 = bf_;
        if (nan) { const float q = std::nanf(""); kf[(((size_t) tok * 3 + 1) * HD + 3) * 128 + 5] = q; vf[(((size_t) tok * 3 + 2) * HD + 11) * 64 + 17] = q; bf_[((size_t) tok * 3) * HD + 7] = q; }
        else for (auto& x : df) x = (float) (rng() % 3001) * 0.01f;   // gates e^-0 .. e^-30
        bf *q = up16(gen((size_t) T * HD * 128, 1.0f), true), *k = up16(kf, true), *v = up16(vf, true), *dec = (bf*) up(df), *bet = (bf*) up(bf_);
        float *A = up(std::vector<float>((size_t) HD, -1.0f)), *bias = up(std::vector<float>((size_t) HD, 0.0f));
        const auto m0 = gen((size_t) HD * 64 * 128, 0.3f); float* m = up(m0); float* y = (float*) alloc((size_t) T * HD * 64 * 4);
        const size_t wb = nc_gdp_wy_workspace_bytes(T, HD); void* ws = alloc(wb);
        const std::vector<Out> os = {state(m, m0, F32Z), out(y, (size_t) T * HD * 64 * 4, F32Z), out(ws, wb, SCRATCH)};
        auto wy = [&](bool old) { if (!(old ? before::nk::nc_gdp_wy_prefill : nc_gdp_wy_prefill)(blas, ws, wb, q, k, v, dec, bet, A, bias, m, (bf*) y, T, HD, -1e30f, st, true, true, 3u)) { std::printf("step3b the prompt's SSM was refused\n"); ++bad; } };
        if (!nan) check("prompt's SSM, underflow", os, [&] { wy(true); }, [&] { wy(false); });
        else {
            prepare(os); wy(true); const auto a = result(os); prepare(os); wy(false); const auto b = result(os);
            k = up16(k0, true); v = up16(v0, true); bet = (bf*) up(b0); prepare(os); wy(true); const auto c = result(os);   // without the NaN
            const size_t ms = m0.size(); size_t d = 0, freed = 0, nans = 0, off = 0;
            for (size_t i = 0; i * 4 < a.size(); ++i) {
                uint32_t x, z; std::memcpy(&x, &a[i * 4], 4); std::memcpy(&z, &b[i * 4], 4);
                const bool xn = (x & 0x7f800000u) == 0x7f800000u, zn = (z & 0x7f800000u) == 0x7f800000u; nans += xn;
                const bool earlier = i >= ms && (int) ((i - ms) / (HD * 64)) < tok;
                if (earlier && !zn) off += std::memcmp(&b[i * 4], &c[i * 4], 4) != 0;
                if (x == z) continue;
                if (earlier && xn && !zn) ++freed; else ++d;
            }
            if (d) std::printf("step3b the prompt's SSM with a NaN at token %d: %zu values differ\n", tok, d);
            if (off) { std::printf("step3b the prompt's SSM with a NaN at token %d: %zu finite values of earlier rows are not those without the NaN\n", tok, off); d += off; }
            if (nans == 0) { std::printf("step3b the prompt's SSM: the NaN did not arrive\n"); ++d; }
            add("prompt's SSM, a NaN", d, a.size()); std::printf("step3b the prompt's SSM with a NaN at token %d: %zu values not finite before, %zu of them, all in earlier rows, finite now\n", tok, nans, freed);
        }
        release();
    }
    CK(cudaStreamSynchronize(st)); cublasDestroy(blas);
    report();
}

// a layer's K/V rows, the indexer's key, the replay ring
void rows() {
    const int H = 3072;
    for (int half = 0; half < 2; ++half) for (int kind : {0, 2, 3}) for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 40, 512, 4096}) {
        if (T >= 512 && kind == 2) continue;
        g_act_f16 = half != 0;
        const int pos = 5, cells = T + 27; const Kind o16 = half ? HALF : BF16;
        const std::string at = label("T", T); const char* tm = at_if(half && kind == 0 && (T <= 3 || T >= 512), at);
        const size_t kb = (size_t) cells * 512, ib = (size_t) cells * 256;
        bf *k = up16(gen((size_t) T * 256, 1.0f, kind), half != 0), *v = up16(gen((size_t) T * 256, 1.0f, kind), half != 0), *ik = up16(gen((size_t) T * 128, 1.0f, kind), half != 0);
        bf *wn = up16(gen(H, 1.0f), false), *bn = up16(gen(H, 0.3f), false), *wq = up16(gen(H, 1.0f), false);
        void *hk = alloc(kb), *hv = alloc(kb), *gk = alloc(kb), *gv = alloc(kb), *sk_ = alloc(kb), *sv = alloc(kb); bf *cache = (bf*) alloc(ib), *kn = (bf*) alloc((size_t) T * 256);
        int32_t* pd = up(std::vector<int32_t>{pos});
        std::vector<int32_t> pt((size_t) cells); for (int i = 0; i < cells; ++i) pt[(size_t) i] = i % 11 == 7 ? -1 : cells - 1 - i;
        const int32_t* table = up(pt);
        const Out ok = out(sk_, kb), ov = out(sv, kb), oh = out(hk, kb), ohv = out(hv, kb), og = out(gk, kb), ogv = out(gv, kb), oi = out(cache, ib, o16);
        for (int dev = 0; dev < 2; ++dev) {
            const int32_t* p = dev ? pd : nullptr; const int ps = dev ? 0 : pos; const char* t2 = dev ? tm : nullptr;
            check("K/V rows", {ok, ov}, [&] { before::nk::nc_kv_cache_append(k, v, sk_, sv, ps, T, 256, st, NcKvType::BF16, p); }, [&] { nc_kv_cache_append(k, v, sk_, sv, ps, T, 256, st, NcKvType::BF16, p); }, t2);
            check("indexer key's rows", {oi}, [&] { before::nk::nc_idx_k_cache_append(ik, cache, ps, T, 128, st, p); }, [&] { nc_idx_k_cache_append(ik, cache, ps, T, 128, st, p); }, t2);
            for (int c = 0; c < 4; ++c) {   // with and without the host copy, the staging pool
                void *a = c & 1 ? hk : nullptr, *b = c & 1 ? hv : nullptr, *e = c & 2 ? gk : nullptr, *g = c & 2 ? gv : nullptr;
                check("streamed K/V rows", {ok, ov, oh, ohv, og, ogv}, [&] { before::nk::nano_kv_append_stream(k, v, a, b, e, g, sk_, sv, table, ps, T, 256, st, p); }, [&] { nano_kv_append_stream(k, v, a, b, e, g, sk_, sv, table, ps, T, 256, st, p); }, c == 1 ? t2 : nullptr);
            }
        }
        // a prompt's three launches in one
        for (int c = 0; c < 5; ++c) {   // 4: every cell resident
            void *a = c < 4 && c & 1 ? hk : nullptr, *b = c < 4 && c & 1 ? hv : nullptr, *e = c < 4 && c & 2 ? gk : nullptr, *g = c < 4 && c & 2 ? gv : nullptr;
            check("a prompt's rows and key norm", {ok, ov, oh, ohv, og, ogv, oi, out(kn, (size_t) T * 256, SCRATCH)}, [&] {
                if (c < 4) before::nk::nano_kv_append_stream(k, v, a, b, e, g, sk_, sv, table, pos, T, 256, st, nullptr);
                else before::nk::nc_kv_cache_append(k, v, sk_, sv, pos, T, 256, st, NcKvType::BF16, nullptr);
                before::nk::nc_layernorm_bf16(ik, wn, bn, kn, T, 128, 1e-6f, st, nullptr, half != 0);
                before::nk::nc_idx_k_cache_append(kn, cache, pos, T, 128, st, nullptr);
            }, [&] { nano_dsa_prompt_pre(k, v, a, b, e, g, sk_, sv, c < 4 ? table : nullptr, ik, wn, bn, cache, pos, T, 1e-6f, half != 0, st); }, c == 1 || c == 4 ? tm : nullptr);
        }
        if (T <= 8) for (int hh : {H, 1536}) for (int c = 0; c < 2; ++c) {
            bf *x = up16(gen((size_t) T * hh, 1.0f, kind), half != 0), *q = (bf*) alloc((size_t) T * hh * 2);
            check("a window's rows and norms", {ok, ov, oh, ohv, oi, out(q, (size_t) T * hh * 2, o16)}, [&] { before::nk::nano_dsa_window_pre(k, v, c ? hk : nullptr, c ? hv : nullptr, sk_, sv, c ? table : nullptr, ik, wn, bn, cache, x, wq, bn, q, pd, T, hh, 1e-6f, half != 0, st); },
                  [&] { nano_dsa_window_pre(k, v, c ? hk : nullptr, c ? hv : nullptr, sk_, sv, c ? table : nullptr, ik, wn, bn, cache, x, wq, bn, q, pd, T, hh, 1e-6f, half != 0, st); }, c && hh == H ? tm : nullptr);
        }
        // the replay ring
        if (T <= 40) for (unsigned f = 0; f < 2; ++f) {
            const int d[5] = {3072, 9216, 4608, 24, 72}; const int e[5] = {2, 2, 2, f ? 4 : 2, f ? 4 : 2};
            size_t rb = 0; for (int i = 0; i < 5; ++i) rb += (size_t) d[i] * (i < 3 ? 2 : 4);   // (a row of the ring holds the gates as F32 in both formats)
            rb = (rb + 255) / 256 * 256; const int row0 = 3; const size_t all = rb * (size_t) (T + row0);
            bf *p[5], *o[5]; std::vector<Out> os;
            for (int i = 0; i < 5; ++i) { const size_t n = (size_t) T * d[i] * e[i] / 2; std::vector<uint16_t> r(n); for (auto& y : r) y = (uint16_t) rng(); p[i] = (bf*) up(r); o[i] = (bf*) alloc(n * 2); os.push_back(out(o[i], n * 2)); }
            void* ring = alloc(all);
            check("replay, in", {out(ring, all)}, [&] { before::nk::nano_gdp_replay_pack(p[0], p[1], p[2], p[3], p[4], ring, row0, T, d[0], d[1], d[2], d[3], d[4], rb, st, f); },
                  [&] { nano_gdp_replay_pack(p[0], p[1], p[2], p[3], p[4], ring, row0, T, d[0], d[1], d[2], d[3], d[4], rb, st, f); }, f ? tm : nullptr);
            check("replay, out", os, [&] { before::nk::nano_gdp_replay_unpack(ring, row0, T, o[0], o[1], o[2], o[3], o[4], d[0], d[1], d[2], d[3], d[4], rb, st, f); },
                  [&] { nano_gdp_replay_unpack(ring, row0, T, o[0], o[1], o[2], o[3], o[4], d[0], d[1], d[2], d[3], d[4], rb, st, f); }, f ? tm : nullptr);
        }
        release();
    }
    report();
}

std::vector<uint8_t> q8_rows(int N, int K, bool odd_scales) {
    std::vector<uint8_t> q((size_t) N * (K / 32) * 34);
    for (size_t b = 0; b < q.size(); b += 34) {
        const _Float16 s = (_Float16) (0.0005f + 0.0001f * (float) (rng() % 16)); std::memcpy(&q[b], &s, 2);
        if (odd_scales && b % (34 * 7) == 0) { const uint16_t z = (uint16_t) (rng() % 3 == 0 ? 0 : rng() % 0x400); std::memcpy(&q[b], &z, 2); }   // zero, denormals
        for (int j = 2; j < 34; ++j) q[b + (size_t) j] = (uint8_t) rng();
    }
    return q;
}

void products() {
    // Q8_0 products of a window and of a prompt, every form of the output
    struct Shape { int K, N; std::vector<int> split; };
    const std::vector<Shape> shapes = {{3072, 1030, {}}, {3072, 16896, {3072, 9216, 4608}}, {1536, 3072, {1024, 1024, 1024}}, {3072, 768, {}}, {4608, 512, {256, 128, 128}}, {768, 3072, {}}};
    for (int half = 0; half < 2; ++half) for (int kind = 0; kind < 4; ++kind) for (const Shape& s : shapes) {
        g_act_f16 = half != 0; g_f32_mid = half;
        const int N = s.N, K = s.K; const Kind o16 = half ? HALF : BF16; const bool big = N > 4000;
        if (big && kind == 1) continue;
        const uint8_t* W = up(q8_rows(N, K, kind == 2)); NcLinearWeight L; L.qtype = NcQuantType::Q8_0; L.raw = (uint8_t*) W; L.N = N; L.K = K;
        const int TM = big ? 40 : 200;
        bf* x = up16(gen((size_t) TM * K, 1.0f, kind), half != 0); void* y = alloc((size_t) TM * N * 4);
        NanoLinBufs b; b.deq_elems = (size_t) N * K; b.deq = (bf*) alloc(b.deq_elems * 2); b.f32_elems = (size_t) 64 * N; b.f32 = (float*) alloc(b.f32_elems * 4); b.xq_bytes = (size_t) 8 * (K / 32) * 36; b.xq = alloc(b.xq_bytes);
        for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 20, 40, TM}) {
            const std::string at = label("N", N) + label(" T", T); const char* tm = at_if(half && kind == 0 && (T <= 3 || T == TM), at);
            const std::string nm = T <= 8 ? "Q8_0 product" : "Q8_0 product, prompt";
            auto go = [&](bool old, bf* c, float* cf, const NanoSplit6* sp, float act) {
                if (T <= 8) bad += !(old ? before::q8x::nano_q8x_linear : nano_q8x_linear)(x, W, K, N, T, c, cf, sp, st, act);
                else bad += !(old ? before::nk::nano_q8_linear : nano_q8_linear)(x, L, c, cf, T, b, st, false, sp, act);
            };
            const size_t n = (size_t) T * N; const Out s1 = out(b.deq, T > 8 ? b.deq_elems * 2 : 0, SCRATCH), s2 = out(b.f32, T > 8 ? b.f32_elems * 4 : 0, SCRATCH), s3 = out(b.xq, T > 8 ? b.xq_bytes : 0, SCRATCH);
            check(nm, {out(y, n * 4, F32), s1, s2, s3}, [&] { go(true, nullptr, (float*) y, nullptr, 0.0f); }, [&] { go(false, nullptr, (float*) y, nullptr, 0.0f); }, tm);
            check(nm + ", 16 bits", {out(y, n * 2, o16), s1, s2, s3}, [&] { go(true, (bf*) y, nullptr, nullptr, 0.0f); }, [&] { go(false, (bf*) y, nullptr, nullptr, 0.0f); }, tm);
            check(nm + ", ReLU^2", {out(y, n * 2, o16), s1, s2, s3}, [&] { go(true, (bf*) y, nullptr, nullptr, 16.0f); }, [&] { go(false, (bf*) y, nullptr, nullptr, 16.0f); }, tm);
            if (!s.split.empty()) for (unsigned f = 0; f < 4; ++f) {
                const unsigned p = (unsigned) s.split.size();
                NanoSplit6 sp{}; sp.half = f & 1 ? (1u << p) - 1 : half ? 1u : 0u; sp.wide = f & 2 ? 1u << (p - 1) : 0u;
                std::vector<Out> os;
                for (unsigned i = 0; i < 6; ++i) { sp.o[i] = nullptr; sp.d[i] = 0; }
                for (unsigned i = 0; i < p; ++i) { const bool wd = sp.wide >> i & 1u; const size_t bytes = (size_t) T * s.split[i] * (wd ? 4 : 2); sp.o[i] = (bf*) alloc(bytes); sp.d[i] = s.split[i]; os.push_back(out(sp.o[i], bytes, wd ? F32 : (sp.half >> i & 1u) ? HALF : BF16)); }
                os.push_back(s1); os.push_back(s2); os.push_back(s3);
                check(nm + ", split", os, [&] { go(true, nullptr, nullptr, &sp, 0.0f); }, [&] { go(false, nullptr, nullptr, &sp, 0.0f); }, f == 1 ? tm : nullptr);
            }
        }
        // the weights in 16 and 32 bits
        for (int rows : {1, 7, std::min(N, 512)}) for (int r0 : {0, N - rows}) {
            const size_t n = (size_t) rows * K; void* o = alloc(n * 4);
            const std::string at = label("rows", rows); const char* tm = at_if(half && kind == 0 && rows > 7 && r0 == 0, at);
            check("Q8_0 rows to bf16", {out(o, n * 2, BF16)}, [&] { before::deq::dequant_bf16(8, W, r0, rows, K, (uint16_t*) o, st); }, [&] { sk::dequant_bf16(8, W, r0, rows, K, (uint16_t*) o, st); });
            check("Q8_0 rows to fp16", {out(o, n * 2, HALF)}, [&] { before::deq::dequant_f16(8, W, r0, rows, K, (uint16_t*) o, st); }, [&] { sk::dequant_f16(8, W, r0, rows, K, (uint16_t*) o, st); }, tm);
            check("Q8_0 rows to F32", {out(o, n * 4, F32)}, [&] { before::deq::dequant_f32(8, W, r0, rows, K, (float*) o, st); }, [&] { sk::dequant_f32(8, W, r0, rows, K, (float*) o, st); });
        }
        release();
    }
    // the prompt's widest linear as the engine runs it: weights to 16 bits, then the product, both old against both new
    for (int half = 0; half < 2; ++half) {
        const int T = 1100, N = 16896, K = 3072;
        const uint8_t* W = up(q8_rows(N, K, false)); uint16_t *x = up(to16(gen((size_t) T * K, 1.0f), half != 0)), *w = (uint16_t*) alloc((size_t) N * K * 2); float* y = (float*) alloc((size_t) T * N * 4);
        check("prompt's widest product", {out(y, (size_t) T * N * 4, F32), out(w, (size_t) N * K * 2, SCRATCH)},
              [&] { if (half) before::deq::dequant_f16(8, W, 0, N, K, w, st); else before::deq::dequant_bf16(8, W, 0, N, K, w, st); bad += !(half ? before::gemm::hip_unsloth_wmma_gemm_f16 : before::gemm::hip_unsloth_wmma_gemm_bf16)(x, K, w, K, y, T, N, K, N, 0.0f, st); },
              [&] { if (half) sk::dequant_f16(8, W, 0, N, K, w, st); else sk::dequant_bf16(8, W, 0, N, K, w, st); bad += !(half ? sk::hip_unsloth::hip_unsloth_wmma_gemm_f16 : sk::hip_unsloth::hip_unsloth_wmma_gemm_bf16)(x, K, w, K, y, T, N, K, N, 0.0f, st); }, half ? "T1100" : nullptr);
        release();
    }
    // the SSM's product of a prompt with the engine's parts and scratch (1024 F32 rows before): q, k, v and the gate in 16 bits, decay and beta F32
    for (int half = 0; half < 2; ++half) for (int kind : {0, 3}) {
        g_act_f16 = half != 0; g_f32_mid = half;
        const int d[6] = {3072, 9216, 4608, 1536, 24, 72}, N = 18528, K = 3072, TM = kind ? 1100 : 4096;
        const uint8_t* W = up(q8_rows(N, K, kind != 0)); NcLinearWeight L; L.qtype = NcQuantType::Q8_0; L.raw = (uint8_t*) W; L.N = N; L.K = K;
        bf* x = up16(gen((size_t) TM * K, 1.0f, kind), half != 0); NanoSplit6 sp{}; for (int i = 0; i < 6; ++i) { sp.d[i] = d[i]; sp.o[i] = (bf*) alloc((size_t) TM * d[i] * (i > 3 ? 4 : 2)); } sp.half = half ? 15u : 0u; sp.wide = 48u;
        for (int slices = 1; slices < 3; ++slices) {   // (two slices of the weights: a part that begins in one and ends in the other)
          NanoLinBufs b; b.deq_elems = (size_t) (slices == 2 ? 10001 : N) * K; b.deq = (bf*) alloc(b.deq_elems * 2); b.f32_elems = (size_t) 1024 * N; b.f32 = (float*) alloc(b.f32_elems * 4);
          for (int T : {9, 31, 63, 1025, 1100, TM}) {
            if (slices == 2 && T == 4096) continue;
            std::vector<Out> os; for (int i = 0; i < 6; ++i) os.push_back(out(sp.o[i], (size_t) T * d[i] * (i > 3 ? 4 : 2), i > 3 ? F32 : half ? HALF : BF16)); os.push_back(out(b.deq, b.deq_elems * 2, SCRATCH)); os.push_back(out(b.f32, b.f32_elems * 4, SCRATCH));
            const std::string at = label("T", T); const char* tm = at_if(half && kind == 0 && slices == 1 && T > 1000, at);
            check("the SSM's product, in its parts", os, [&] { bad += !before::nk::nano_q8_linear(x, L, nullptr, nullptr, T, b, st, false, &sp, 0.0f); }, [&] { bad += !nano_q8_linear(x, L, nullptr, nullptr, T, b, st, false, &sp, 0.0f); }, tm);
            CK(cudaStreamSynchronize(st));
          }
        }
        release();
    }
    // the dense products: the three sizes, whole tiles and tails, added to the output or not
    namespace hu = sk::hip_unsloth;
    for (int half = 0; half < 2; ++half) for (int kind = 0; kind < 4; ++kind) for (int T : {9, 16, 31, 33, 64, 127, 128, 1100}) for (int N : {17, 32, 100, 128, 700}) for (int K : {64, 128, 80}) for (int add_ = 0; add_ < 2; ++add_) {
        if (T > 1000 && (N != 700 || kind == 1)) continue;
        uint16_t *x = up(to16(gen((size_t) T * K, 1.0f, kind), half != 0)), *w = up(to16(gen((size_t) N * K, 0.3f, kind == 3 ? 3 : 0), half != 0));
        const int ldy = N + (kind == 1 ? 5 : 0); const auto y0 = gen((size_t) T * ldy, 1.0f, kind); float* y = up(y0);
        const std::string at = label("T", T); const char* tm = at_if(half && kind == 0 && N == 700 && K == 128 && !add_, at);
        const auto a = half ? before::gemm::hip_unsloth_wmma_gemm_f16 : before::gemm::hip_unsloth_wmma_gemm_bf16; const auto b = half ? hu::hip_unsloth_wmma_gemm_f16 : hu::hip_unsloth_wmma_gemm_bf16;
        check("dense product", {state(y, y0, F32)}, [&] { bad += !a(x, K, w, K, y, T, N, K, ldy, (float) add_, st); }, [&] { bad += !b(x, K, w, K, y, T, N, K, ldy, (float) add_, st); }, tm);
        release();
    }
    report();
}

void attention() {
    const int topk = 2048, cells = 6000, HD = 256, H = 16;
    // the indexer's scores: 4 heads of 128 weights over keys, prompt rows and windows
    const int cap = 9000, IH = 4;
    for (int f = 0; f < 2; ++f) for (int kind = 0; kind < 4; ++kind) {
        g_kv_f16 = f != 0;
        bf *q = up16(gen((size_t) 40 * IH * 128, 1.0f, kind), g_kv_f16), *w = up16(gen((size_t) 40 * IH, 1.0f, kind), g_kv_f16), *ik = up16(gen((size_t) cap * 128, 1.0f, kind), g_kv_f16);
        float* sc = (float*) alloc((size_t) 40 * cap * 4); int32_t* o = (int32_t*) alloc((size_t) 8 * topk * 4);
        for (int pos : {0, 100, 2047, 5000, cap - 40}) for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 16, 40}) {
            const std::string at = label("kv", pos) + label(" T", T); const char* tm = at_if(f && kind == 0 && pos >= 5000 && (T == 1 || T == 3 || T == 8 || T == 40), at);
            // (only the causal part of a row is defined: the start is the same in both)
            check("indexer's scores", {out(sc, (size_t) T * cap * 4, F32)}, [&] { before::dsa::nano_dsa_scores_wmma(q, w, ik, sc, cap, pos, T, st); }, [&] { nano_dsa_scores_wmma(q, w, ik, sc, cap, pos, T, st); }, tm);
            if (T > 8 || pos + T > cap) continue;
            int32_t* pd = up(std::vector<int32_t>{pos});
            check("a window's selection", {out(o, (size_t) T * topk * 4), out(sc, (size_t) T * cap * 4, SCRATCH)}, [&] { bad += !before::dsa::nano_dsa_window(q, w, ik, sc, o, pd, T, cap, topk, st, 3); }, [&] { bad += !nano_dsa_window(q, w, ik, sc, o, pd, T, cap, topk, st, 3); }, tm);
        }
        release();
    }
    for (int f = 0; f < 2; ++f) {   // more than 98,304 positions: the prompt's tiles walk the keys side by side
        const int cp = 100000, T = 40, pos = cp - T; g_kv_f16 = f != 0;
        bf *q = up16(gen((size_t) T * IH * 128, 1.0f), g_kv_f16), *w = up16(gen((size_t) T * IH, 1.0f), g_kv_f16), *ik = up16(gen((size_t) cp * 128, 1.0f), g_kv_f16); float* sc = (float*) alloc((size_t) T * cp * 4);
        check("indexer's scores, side by side", {out(sc, (size_t) T * cp * 4, F32)}, [&] { before::dsa::nano_dsa_scores_wmma(q, w, ik, sc, cp, pos, T, st); }, [&] { nano_dsa_scores_wmma(q, w, ik, sc, cp, pos, T, st); }, f ? "kv100000 T40" : nullptr);
        release();
    }
    for (int f = 0; f < 4; ++f) for (int kind = 0; kind < 6; ++kind) {   // 4: rows with few or no cells at all; 5: scores far apart (one cell takes it all)
        g_kv_f16 = (f & 1) != 0; g_act_f16 = (f & 2) != 0;
        const float qs = kind == 2 ? 10.0f : kind == 5 ? 60.0f : 2.0f;
        bf *q = up16(gen((size_t) 40 * H * HD, qs, kind == 3 ? 3 : 0), g_kv_f16), *k = up16(gen((size_t) cells * HD, kind == 5 ? 2.0f : 0.35f, kind == 3 ? 2 : kind == 1 ? 1 : 0), g_kv_f16), *v = up16(gen((size_t) cells * HD, 0.8f, kind < 4 ? kind : 0), g_kv_f16);
        std::vector<int32_t> ids((size_t) 40 * topk), pt((size_t) cells);
        for (int t = 0; t < 40; ++t) for (int i = 0; i < topk; ++i) {
            int32_t c = t % 5 == 2 && i > topk - 40 ? -1 : (int32_t) (rng() % (unsigned) cells);
            if (kind == 4 && (t % 3 == 0 ? true : t % 3 == 1 ? i > 0 : i % 128 != 0)) c = -1;   // no cell, one, one in each split
            ids[(size_t) t * topk + i] = c;
        }
        for (int i = 0; i < cells; ++i) pt[(size_t) i] = i % 1000 == 999 ? -1 : (i * 7) % cells;
        int32_t *di = up(ids), *dp = up(pt); bf* o = (bf*) alloc((size_t) 40 * H * HD * 2);
        float *so = (float*) alloc((size_t) 8 * 16 * H * HD * 4), *sl = (float*) alloc((size_t) 8 * 16 * H * 2 * 4);
        for (int pos : {0, 30, 1000, 5000}) for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 40}) {
            if (kind == 4 && pos <= topk) continue;
            const std::string at = label("kv", pos) + label(" T", T); const char* tm = at_if(f == 3 && kind == 0 && pos >= 1000 && (T == 1 || T == 3 || T == 40), at);
            const int32_t *sp = pos > topk ? di : nullptr, *table = kind & 1 ? dp : nullptr; int32_t* pd = up(std::vector<int32_t>{pos});
            const Out oo = out(o, (size_t) T * H * HD * 2, g_act_f16 ? HALF : BF16);
            check("attention of a prompt", {oo}, [&] { before::dsa::nano_mqa_wmma(q, k, v, sp, topk, o, pos, T, st, table); }, [&] { nano_mqa_wmma(q, k, v, sp, topk, o, pos, T, st, table); }, tm);
            if (T <= 8) check("attention of a window", {oo, out(so, (size_t) T * 16 * H * HD * 4, SCRATCH), out(sl, (size_t) T * 16 * H * 2 * 4, SCRATCH)}, [&] { bad += !before::dsa::nano_mqa_window(q, k, v, sp, topk, o, so, sl, pd, T, st, table); }, [&] { bad += !nano_mqa_window(q, k, v, sp, topk, o, so, sl, pd, T, st, table); }, tm);
        }
        release();
    }
    g_kv_f16 = false;
    report();
}

void experts() {
    const int IO = 768, FF = 4096, EX = 24, RT = 96, KK = 10;
    // the router's selection
    for (int kind = 0; kind < 4; ++kind) for (int e : {512, 300, 33}) for (int K : {KK, 8, 1}) for (int T : {1, 2, 3, 8, 64, 1000}) for (int b = 0; b < 2; ++b) for (int space = 0; space < 2; ++space) {
        if (T == 1000 && (e != 512 || K != KK)) continue;
        auto lf = gen((size_t) T * e, 3.0f, kind); if (kind == 1 && T > 1) for (int i = 0; i < e; ++i) lf[(size_t) i] = i & 1 ? 0.0f : -0.0f;   // a row of one value
        float *l = up(lf), *bi = b ? up(gen((size_t) e, 0.2f, kind)) : nullptr, *wt = (float*) alloc((size_t) T * K * 4); int32_t* id = (int32_t*) alloc((size_t) T * K * 4);
        const std::string at = label("T", T); const char* tm = at_if(kind == 0 && e == 512 && K == KK && b && space, at);
        check("router's selection", {out(id, (size_t) T * K * 4), out(wt, (size_t) T * K * 4, F32)}, [&] { before::nk::nc_moe_router_topk(l, bi, id, wt, T, e, K, 2.5f, space != 0, st); },
              [&] { nc_moe_router_topk(l, bi, id, wt, T, e, K, 2.5f, space != 0, st); }, tm);
        release();
    }
    for (int kind = 0; kind < 4; ++kind) for (int n : {IO, 3072, 770}) for (int T : {1, 2, 3, 8, 64}) {
        float *p = up(gen((size_t) T * KK * n, 1.0f, kind)), *w = up(gen((size_t) T * KK, 0.3f, kind)), *o = (float*) alloc((size_t) T * n * 4);
        const std::string at = label("T", T); const char* tm = at_if(kind == 0 && n == IO, at);
        check("experts' sum", {out(o, (size_t) T * n * 4, F32)}, [&] { before::nx::nano_expert_combine(p, w, o, T, KK, n, st); }, [&] { sk::nano_expert_combine(p, w, o, T, KK, n, st); }, tm);
        release();
    }
    // the experts, every path: every code byte, every scale byte (0, 1, 254 and 255 among them)
    const size_t ub = (size_t) FF * sk::mxfp4_row_bytes(IO), db = (size_t) IO * sk::mxfp4_row_bytes(FF), eb = ub + db;
    const std::pair<int, const char*> paths[] = {{sk::kNanoPathScalar, "experts"}, {sk::kNanoPathWmmaSmall, "experts, small tiles"}, {sk::kNanoPathWmma, "experts, tiles"}, {sk::kNanoPathDp4a, "experts, integer"}};
    const std::vector<std::vector<int>> cases = {{1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, {2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 2, 1, 1, 1, 1, 1}, {1, 2, 3, 4, 5, 6, 7, 8}, {8, 8, 8, 8, 8, 8, 3}, {40, 1, 17}};
    for (int scales = 0; scales < 2; ++scales) {
        std::vector<uint8_t> w(eb * EX);
        for (size_t i = 0; i < w.size(); ++i) w[i] = i % 17 == 0 ? (uint8_t) (scales ? (i / 17) % 256 : i % 1700 == 0 ? 0 : 114 + rng() % 8) : (uint8_t) rng();
        uint8_t* dw; CK(cudaMalloc(&dw, w.size())); CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        for (int f16 = 0; f16 < 2; ++f16) for (int kind = 0; kind < 4; ++kind) for (size_t cs = 0; cs < cases.size(); ++cs) {
            g_act_f16 = f16 != 0; g_f32_mid = f16;
            std::vector<unsigned long long> gu, gd; std::vector<int32_t> gs, tok, dst; int ne = 0;
            for (size_t g = 0; g < cases[cs].size(); ++g) {
                const auto p = (unsigned long long) (uintptr_t) (dw + ((cs == 3 ? g / 3 : g * 7 + cs) % EX) * eb);
                gu.push_back(p); gd.push_back(p + ub); gs.push_back(ne);
                for (int e = 0; e < cases[cs][g]; ++e) { tok.push_back((int32_t) (rng() % RT)); dst.push_back(ne++); }
            }
            gs.push_back(ne); std::shuffle(dst.begin(), dst.end(), rng);
            const int ng = (int) cases[cs].size(); const int64_t cap = ne;
            gu.resize((size_t) ne + 1); gd.resize((size_t) ne + 1); gs.resize((size_t) ne + 2);
            auto* pu = up(gu); int32_t *ps = up(gs), *pn = up(std::vector<int32_t>{ng}), *pt = up(tok), *pe = up(dst);
            uint16_t *x = up(to16(gen((size_t) RT * IO, 1.0f, kind), f16 != 0)), *in = (uint16_t*) alloc((size_t) ne * FF * 2); float* o = (float*) alloc((size_t) ne * IO * 4);
            for (const auto& p : paths) {
                const std::string at = label("rows", ne); const char* tm = at_if(f16 && kind == 0 && !scales, at);
                before::nx::nano_experts_force_path(p.first); sk::nano_experts_force_path(p.first);
                auto go = [&](bool old) { if (old) before::nx::nano_mxfp4_grouped(pu, nullptr, ub, ps, pn, pt, pe, cap, x, in, o, IO, FF, IO, 16.0f, st); else sk::nano_mxfp4_grouped(pu, nullptr, ub, ps, pn, pt, pe, cap, x, in, o, IO, FF, IO, 16.0f, st, sk::NanoDown::Rows); };
                check(p.second, {out(in, (size_t) ne * FF * 2, f16 ? HALF : BF16), out(o, (size_t) ne * IO * 4, F32)}, [&] { go(true); }, [&] { go(false); }, tm);
            }
            release();
        }
        before::nx::nano_experts_force_path(sk::kNanoPathAuto); sk::nano_experts_force_path(sk::kNanoPathAuto);
        // a prompt's round in one launch against the same groups in two, some experts first, both on the whole round's path (81 groups and more: tiles)
        for (int f16 = 0; f16 < 2; ++f16) for (int kind = 0; kind < 4; ++kind) for (int groups : {2, 60, 80, 81, 82, 100, 300}) for (int share : {1, 30, 50, 99}) {
            g_act_f16 = f16 != 0; g_f32_mid = f16;
            struct G { int e; std::vector<int32_t> tok, dst; };
            std::vector<G> a, b; std::vector<char> first((size_t) EX); for (auto& f : first) f = (int) (rng() % 100) < share; first[0] = 1; first[1] = 0;
            int ne = 0; for (int g = 0, e = 0; g < groups; ++e) { const int m = std::min(groups - g, e < 2 ? 1 : 1 + (int) (rng() % (unsigned) (2 * groups / EX + 1))); for (int k = 0; k < m; ++k, ++g) { G x{e % EX, {}, {}}; const int n = k + 1 < m ? 8 : 1 + (int) (rng() % 8); for (int i = 0; i < n; ++i) { x.tok.push_back((int32_t) (rng() % RT)); x.dst.push_back(ne++); } a.push_back(x); } }
            std::vector<int32_t> pl((size_t) ne); for (int i = 0; i < ne; ++i) pl[(size_t) i] = i; std::shuffle(pl.begin(), pl.end(), rng); for (auto& x : a) for (auto& d : x.dst) d = pl[(size_t) d];
            for (int w1 = 1; w1 >= 0; --w1) for (const auto& x : a) if (first[(size_t) x.e] == w1) b.push_back(x);
            int early = 0; for (const auto& x : a) early += first[(size_t) x.e];
            struct T { unsigned long long* p; int32_t *s, *t, *d; };
            auto table = [&](const std::vector<G>& v) { std::vector<unsigned long long> p; std::vector<int32_t> s, t, d; for (const auto& x : v) { p.push_back((unsigned long long) (uintptr_t) (dw + (size_t) x.e * eb)); s.push_back((int32_t) t.size()); t.insert(t.end(), x.tok.begin(), x.tok.end()); d.insert(d.end(), x.dst.begin(), x.dst.end()); } s.push_back((int32_t) t.size()); return T{up(p), up(s), up(t), up(d)}; };
            const T ta = table(a), tb = table(b); int32_t* pn = up(std::vector<int32_t>{groups, early, groups - early});
            uint16_t *x = up(to16(gen((size_t) RT * IO, 1.0f, kind), f16 != 0)), *in = (uint16_t*) alloc((size_t) ne * FF * 2); float* o = (float*) alloc((size_t) ne * IO * 4);
            const int path = sk::nano_experts_path_for(groups, IO, FF, IO); const std::string at = label("groups", groups); const char* tm = at_if(f16 && kind == 0 && !scales && share == 50, at);
            check("experts, a round in two launches", {out(o, (size_t) ne * IO * 4, F32)}, [&] { before::nx::nano_mxfp4_grouped(ta.p, nullptr, ub, ta.s, pn, ta.t, ta.d, groups, x, in, o, IO, FF, IO, 16.0f, st); },
                  [&] { sk::nano_mxfp4_grouped_on(path, tb.p, nullptr, ub, tb.s, pn + 1, tb.t, tb.d, early, x, in, o, IO, FF, IO, 16.0f, st, sk::NanoDown::Rows); sk::nano_mxfp4_grouped_on(path, tb.p + early, nullptr, ub, tb.s + early, pn + 2, tb.t, tb.d, groups - early, x, in, o, IO, FF, IO, 16.0f, st, sk::NanoDown::Rows); }, tm);
            release();
        }
        CK(cudaFree(dw));
    }
    report();
}

// the kernels all models share: the head's rows, the sampler, the doorbells and mapped copies, the K/V slots, the token rows
void shared() {
    const int R = 16;
    for (int nv : {262144, 131072, 100003, 5000, 4100, 40}) for (int kind = 0; kind < 4; ++kind) {
        auto lf = gen((size_t) R * nv + 1, 2.0f, kind);
        if (kind == 3) for (int i = 0; i < nv; ++i) lf[(size_t) i] = i == nv / 2 ? 1.0f : i % 3 ? std::nanf("") : -std::numeric_limits<float>::infinity();   // a row with one candidate
        if (kind == 3) for (int i = 0; i < nv; ++i) lf[(size_t) nv + (size_t) i] = -std::numeric_limits<float>::infinity();                                       // a row with none
        if (kind == 1) for (size_t i = 0; i < lf.size(); ++i) lf[i] = i / (size_t) nv % 2 ? std::min(lf[i], 0.0f) : lf[i];                                       // rows whose largest value is a zero of either sign
        const float* base = up(lf); const int HL = 64;
        std::vector<int> hist((size_t) R * HL); for (auto& x : hist) x = (int) (rng() % (unsigned) nv);
        const int* h = up(hist); int32_t* o = (int32_t*) alloc((size_t) R * 4); const float* bias = up(gen((size_t) nv, 0.5f)); float* ov = (float*) alloc((size_t) R * 4);
        void* ws = alloc(sk::argmax_rows_scratch_bytes(R)); uint32_t* fl = (uint32_t*) alloc((size_t) R * sk::kNonfiniteBlocks * 4);
        for (int off = 0; off < 2; ++off) {   // 1: rows not on 16 bytes
            const float* l = base + off; const int most = off ? R - 1 : R;
            for (int rows : {1, 3, most}) {
                const std::string at = label("rows", rows); const char* tm = at_if(nv == 131072 && kind == 0 && !off, at);
                check("largest logit", {out(o, (size_t) rows * 4)}, [&] { before::vk::argmax_rows(l, rows, nv, ws, o, st); }, [&] { sk::argmax_rows(l, rows, nv, ws, o, st); }, tm);
                check("largest logit and its value", {out(o, (size_t) rows * 4), out(ov, (size_t) rows * 4, F32)}, [&] { before::vk::argmax_rows_val_idx(l, rows, nv, 77, ws, ov, o, st); }, [&] { sk::argmax_rows_val_idx(l, rows, nv, 77, ws, ov, o, st); });
                check("finite check", {out(fl, (size_t) rows * sk::kNonfiniteBlocks * 4)}, [&] { before::vk::logits_nonfinite_rows(l, rows, nv, fl, st); }, [&] { sk::logits_nonfinite_rows(l, rows, nv, fl, st); }, tm);
                for (int c = 0; c < 8; ++c) {
                    if (kind == 3 && rows > 1) continue;   // (a row without a candidate has no pick to compare)
                    sk::SamplerParams p; const int ks[4] = {20, 64, 1, 7};
                    p.top_k = ks[c & 3]; p.top_p = c & 4 ? 1.0f : 0.95f; p.temperature = c == 2 ? 0.7f : c & 4 ? 40.0f : 1.0f; p.seed = rng(); p.counter = rng(); p.min_p = c == 3 ? 0.05f : 0.0f;
                    const bool pen = c == 1 || c == 6; if (pen) { p.penalty_last_n = 64; p.penalty_repeat = 1.3f; p.penalty_freq = 0.2f; p.penalty_present = 0.1f; }
                    if (c == 5 || c == 6) p.logit_bias = bias;
                    check("sampler", {out(o, (size_t) rows * 4)}, [&] { before::smp::sample_tokens(l, rows, nv, pen ? h : nullptr, pen ? HL : 0, p, o, st); }, [&] { sk::sample_tokens(l, rows, nv, pen ? h : nullptr, pen ? HL : 0, p, o, st); }, c == 0 ? tm : nullptr);
                }
            }
        }
        // one single non-finite value, everywhere it can sit in a load
        if (kind == 0 && nv >= 4100) for (int i : {0, 1, 2, 3, nv / 2 + 1, nv - 1}) {
            auto v = std::vector<float>(lf.begin(), lf.begin() + nv); v[(size_t) i] = i & 1 ? std::nanf("") : -std::numeric_limits<float>::infinity(); const float* l = up(v);
            check("finite check", {out(fl, sk::kNonfiniteBlocks * 4)}, [&] { before::vk::logits_nonfinite_rows(l, 1, nv, fl, st); }, [&] { sk::logits_nonfinite_rows(l, 1, nv, fl, st); });
        }
        release();
    }
    // a drafted window's tokens: every row judges its draft (the last one draws), with the drafter's list or without
    size_t kept = 0, not_kept = 0;
    for (int nv : {131072, 100003, 5000}) for (int kind = 0; kind < 3; ++kind) for (int off = 0; off < 2; ++off) {
        const auto lf = gen((size_t) 3 * nv + 1, 2.0f, kind); const float* l = up(lf) + off; const int HL = 64, Q = strata::core::kSpecQEntries;
        std::vector<int> best(3 * 4);   // a row's four largest
        for (int t = 0; t < 3; ++t) { std::vector<int> i((size_t) nv); for (int j = 0; j < nv; ++j) i[(size_t) j] = j; const float* row = lf.data() + off + (size_t) t * nv; std::partial_sort(i.begin(), i.begin() + 4, i.end(), [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); }); std::copy(i.begin(), i.begin() + 4, best.begin() + t * 4); }
        std::vector<int> hist((size_t) 3 * HL); for (size_t i = 0; i < hist.size(); ++i) hist[i] = i % 9 == 0 ? best[i / HL * 4 + rng() % 4] : i % 9 == 1 ? -1 : (int) (rng() % (unsigned) nv);
        const int* h = up(hist); int32_t* o = (int32_t*) alloc(3 * 4);
        for (int c = 0; c < 3; ++c) for (int pen = 0; pen < 2; ++pen) for (int rows = 1; rows <= 3; ++rows) for (int it = 0; it < 6; ++it) {
            sk::SamplerParams p; p.top_k = c == 0 ? 20 : c == 1 ? 0 : 7; p.top_p = c == 1 ? 1.0f : 0.95f; p.min_p = c == 1 ? 0.005f : 0.0f; p.seed = rng(); p.counter = rng();   // c 0, 1: as the engine is run; 7: an odd list
            if (pen) { p.penalty_last_n = 64; p.penalty_repeat = 1.3f; p.penalty_freq = 0.2f; p.penalty_present = 0.1f; }
            std::vector<int32_t> dt(2), q((size_t) 3 * strata::core::kSpecQStride, -1);
            for (int t = 0; t < 2; ++t) {
                dt[(size_t) t] = it == 5 ? (int32_t) (rng() % (unsigned) nv) : best[(size_t) (t * 4) + rng() % 4];
                int32_t* r = &q[(size_t) t * strata::core::kSpecQStride]; const float pr[4] = {0.4f, 0.3f, 0.2f, 0.1f};
                for (int j = 0; j < 4; ++j) { r[j] = best[(size_t) (t * 4 + (j + it) % 4)]; std::memcpy(&r[Q + j], &pr[j], 4); }   // (the random draft is not in it)
            }
            const int32_t *dd = up(dt), *dq = up(q); const int n_q = it % 3 == 0 ? 0 : it % 3 == 1 ? rows - 1 : std::min(rows - 1, 1);
            auto go = [&](bool old) { if (!(old ? before::smp::sample_tokens_spec : sk::sample_tokens_spec)(l, rows, nv, pen ? h : nullptr, pen ? HL : 0, p, dd, n_q ? dq : nullptr, n_q, o, st)) { std::printf("step3b the window's sampler was refused\n"); ++bad; } };
            const std::string at = label("rows", rows); const bool tm = nv == 131072 && kind == 0 && !off && c < 2 && !pen && it == 1;
            check(c == 1 ? "drafted window's tokens, k 0" : "drafted window's tokens", {out(o, (size_t) rows * 4)}, [&] { go(true); }, [&] { go(false); }, at_if(tm, at));
            int32_t got[3]; CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(got, o, (size_t) rows * 4, cudaMemcpyDeviceToHost));
            for (int t = 0; t + 1 < rows; ++t) ++(got[t] == dt[(size_t) t] ? kept : not_kept);
        }
        release();
    }
    std::printf("step3b drafted windows: %zu drafts kept, %zu not\n", kept, not_kept); bad += kept < 50 || not_kept < 50;
    // rows copied whole; a doorbell's payload; mapped copies.  n: whole 16 bytes, tails; off: not on 16 bytes
    for (int n : {3072, 9216, 3074, 4, 1}) for (int off = 0; off < 2; ++off) for (int row : {0, 2}) {
        const std::string at = label("n", n); const char* tm = at_if(!off && row == 2 && (n == 3072 || n == 9216), at);
        const auto a0 = gen((size_t) 3 * n + 1, 1.0f, 3), b0 = gen((size_t) 3 * (n + 4) + 1, 1.0f), c0 = gen((size_t) 3 * n + 1, 1.0f); float *a = up(a0), *b = up(b0), *c = up(c0);
        int32_t *rd = up(std::vector<int32_t>{row}), *ids = up(std::vector<int32_t>{5, 6, 7}), *tok = (int32_t*) alloc(4), *oi = (int32_t*) alloc(16); float *dst = (float*) alloc((size_t) (n + 1) * 4), *pr = up(std::vector<float>{0.1f, 0.2f, 0.3f}), *op = (float*) alloc(16);
        check("row to the front", {state(a, a0, RAW), state(b, b0, RAW), state(c, c0, RAW)}, [&] { before::vk::copy_row_to_first(rd, a + off, n, b + off, n + 4, c + off, n, st); }, [&] { sk::copy_row_to_first(rd, a + off, n, b + off, n + 4, c + off, n, st); }, tm);
        check("the picked row", {out(dst, (size_t) (n + 1) * 4), out(tok, 4), out(oi, 16), out(op, 16)}, [&] { before::vk::mtp_select(a + off, n, ids, rd, dst + off, tok, oi, 1, st, pr, op); }, [&] { sk::mtp_select(a + off, n, ids, rd, dst + off, tok, oi, 1, st, pr, op); }, tm);
        void *hx; CK(cudaHostAlloc(&hx, (size_t) (n + 1) * 4, cudaHostAllocMapped)); void* mx; CK(cudaHostGetDevicePointer(&mx, hx, 0)); std::memset(hx, 0, (size_t) (n + 1) * 4);
        uint32_t* seq = up(std::vector<uint32_t>{41}); int32_t *io = (int32_t*) alloc(64); float *wo = (float*) alloc(64), *wt = up(gen(10, 1.0f)); int32_t* i10 = up(std::vector<int32_t>{9, 8, 7, 6, 5, 4, 3, 2, 1, 0}), *res = up(std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, row ? -1 : 9});
        const std::vector<Out> bell = {out(dst, (size_t) (n + 1) * 4), out(io, 40), out(wo, 40), state(seq, std::vector<uint32_t>{41}, RAW)};
        float *mf = (float*) mx + off, *xs = a + off;
        check("doorbell", bell, [&] { before::el::doorbell_publish(xs, i10, wt, n, 10, dst + off, io, wo, seq, st); }, [&] { sk::doorbell_publish(xs, i10, wt, n, 10, dst + off, io, wo, seq, st); }, tm);
        check("doorbell with the resident table", bell, [&] { before::el::doorbell_publish_res(xs, i10, res, 10, n, 10, dst + off, io, seq, st); }, [&] { sk::doorbell_publish_res(xs, i10, res, 10, n, 10, dst + off, io, seq, st); });
        check("doorbell, value stored", bell, [&] { before::el::doorbell_publish_value(xs, i10, wt, n, 10, dst + off, io, wo, seq, 7u, st); }, [&] { sk::doorbell_publish_value(xs, i10, wt, n, 10, dst + off, io, wo, seq, 7u, st); });
        // through host memory: out by the doorbell, back by the mapped copy, seen fresh each time
        size_t wrong = 0;
        for (int it = 0; it < 20; ++it) {
            std::vector<float> v = gen((size_t) n + 1, 1.0f); CK(cudaMemcpy(a, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
            sk::doorbell_publish(xs, i10, wt, n, 10, mf, io, wo, seq, st); CK(cudaStreamSynchronize(st));
            wrong += std::memcmp((float*) hx + off, v.data() + off, (size_t) n * 4) != 0;
            for (int i = 0; i < n; ++i) ((int32_t*) hx + off)[i] = (int32_t) rng();
            sk::copy_i32_from_mapped((int32_t*) dst + off, (const int32_t*) mf, n, st); CK(cudaStreamSynchronize(st));
            std::vector<int32_t> r((size_t) n); CK(cudaMemcpy(r.data(), dst + off, r.size() * 4, cudaMemcpyDeviceToHost)); wrong += std::memcmp(r.data(), (int32_t*) hx + off, r.size() * 4) != 0;
        }
        add("through host memory", wrong, (size_t) n * 160);
        if (tm) timed("through host memory", tm, [&] { before::el::copy_i32_from_mapped((int32_t*) dst, (const int32_t*) mx, n, st); }, [&] { sk::copy_i32_from_mapped((int32_t*) dst, (const int32_t*) mx, n, st); });
        for (int i = 0; i <= n; ++i) ((uint32_t*) hx)[i] = rng();
        int32_t* d2 = (int32_t*) alloc(64);
        const sk::MappedCopy cp[3] = {{dst + off, (const float*) mx + off, n}, {d2, mx, std::min(n, 7)}, {d2 + 9, (const int32_t*) mx + (n > 4 ? 1 : 0), std::min(n, 3)}};
        check("several mapped copies", {out(dst, (size_t) (n + 1) * 4), out(d2, 64)}, [&] { before::el::copy_from_mapped_multi(cp, 3, st); }, [&] { sk::copy_from_mapped_multi(cp, 3, st); }, tm);
        CK(cudaStreamSynchronize(st)); CK(cudaFreeHost(hx));
        release();
    }
    // the token rows of a Q8_0 table: the general type switch (iq_dequant_f32) row by row
    for (int E : {3072, 256}) {
        const int V = 50; const size_t rb = (size_t) (E / 32) * 34; const uint8_t* W = up(q8_rows(V, E, true)); std::vector<int32_t> t((size_t) 9); for (auto& x : t) x = (int32_t) (rng() % V); t[0] = 0; t[8] = V - 1; const int32_t* dt = up(t); float* o = (float*) alloc((size_t) 9 * E * 4);
        check("token rows", {out(o, (size_t) 9 * E * 4, F32)}, [&] { for (int i = 0; i < 9; ++i) sk::iq_dequant_f32(8, W + (size_t) t[(size_t) i] * rb, E, o + (size_t) i * E, st); }, [&] { sk::iq_embed_rows(8, W, rb, dt, 9, E, o, st); });
        release();
    }
    report();
}

// K/V streaming, exactly RT and a few more slots, the hand wrapping round; then the warm fill.  The order of the misses is the atomics', so
// which missed cell gets which victim may differ; the misses, the victims in their order, the marks, the hand and the counters may not.
void streaming() {
    for (int slots : {1024, 1025, 1300, 2047}) {
        const int cells = 6000, topk = 300, T = 3;
        const size_t len[7] = {(size_t) cells, (size_t) slots, (size_t) slots, (size_t) slots, (size_t) sk::kKvCtlInts, (size_t) slots, (size_t) slots}; int32_t* arr[2][7]; sk::KvStreamMap m[2]; uint16_t *a[2], *b[2];
        for (int k = 0; k < 2; ++k) {
            for (int i = 0; i < 7; ++i) arr[k][i] = (int32_t*) alloc(len[i] * 4);
            m[k].page_table = arr[k][0]; m[k].slot_block = arr[k][1]; m[k].slot_stamp = arr[k][2]; m[k].slot_ref = arr[k][3]; m[k].ctl = arr[k][4]; m[k].miss_block = arr[k][5]; m[k].miss_slot = arr[k][6];
            m[k].n_blocks = cells; m[k].n_slots = slots; sk::kv_stream_reset(m[k], st); a[k] = (uint16_t*) alloc((size_t) slots * 512); b[k] = (uint16_t*) alloc((size_t) slots * 512);
        }
        const uint16_t *hk = up(to16(gen((size_t) cells * 256, 1.0f), false)), *hv = up(to16(gen((size_t) cells * 256, 1.0f), false)); int32_t* di = (int32_t*) alloc((size_t) T * topk * 4);
        auto rd = [&](const void* p, size_t n) { std::vector<int32_t> h(n); CK(cudaMemcpy(h.data(), p, n * 4, cudaMemcpyDeviceToHost)); return h; };
        size_t d = 0, misses = 0, wraps = 0; int centre = 0, hand = 0;
        for (int it = 0; it < 120; ++it) {
            std::vector<int32_t> ids((size_t) T * topk); centre = (centre + (it % 40 == 39 ? 2500 : (int) (rng() % 60))) % cells;
            for (auto& x : ids) x = rng() % 97 == 0 ? -1 : (centre + (int) (rng() % (it % 7 == 6 ? 5000u : 400u))) % cells;
            CK(cudaMemcpy(di, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
            for (int i = 0; i < 7; ++i) CK(cudaMemcpyAsync(arr[1][i], arr[0][i], len[i] * 4, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(a[1], a[0], (size_t) slots * 512, cudaMemcpyDeviceToDevice, st)); CK(cudaMemcpyAsync(b[1], b[0], (size_t) slots * 512, cudaMemcpyDeviceToDevice, st));
            size_t now = 0; const bool warm = it % 40 == 25; const int64_t end = 1000 + it * 20;
            if (warm) now += before::kvs::kv_stream_warm_nano(m[0], a[0], b[0], hk, hv, 256, end, st) != sk::kv_stream_warm_nano(m[1], a[1], b[1], hk, hv, 256, end, st);
            else { before::kvs::kv_stream_resolve_nano(m[0], a[0], b[0], hk, hv, 256, di, topk, nullptr, 5900, T, st); sk::kv_stream_resolve_nano(m[1], a[1], b[1], hk, hv, 256, di, topk, nullptr, 5900, T, st); }
            CK(cudaStreamSynchronize(st));
            std::vector<int32_t> h[2][7], va[2], vb[2]; for (int k = 0; k < 2; ++k) { for (int i = 0; i < 7; ++i) h[k][i] = rd(arr[k][i], len[i]); va[k] = rd(a[k], (size_t) slots * 128); vb[k] = rd(b[k], (size_t) slots * 128); }
            const size_t n = warm ? 0 : (size_t) std::clamp(h[0][4][2], 0, slots); misses += n; wraps += h[0][4][1] < hand; hand = h[0][4][1];
            for (int c = 0; c < cells; ++c) {   // resident in both or in neither, with the same rows
                const int s = h[0][0][(size_t) c], r = h[1][0][(size_t) c];
                if ((s >= 0) != (r >= 0) || s < -1 || s >= slots || r < -1 || r >= slots) { ++now; continue; }
                if (s >= 0) now += h[0][1][(size_t) s] != c || h[1][1][(size_t) r] != c || std::memcmp(&va[0][(size_t) s * 128], &va[1][(size_t) r * 128], 512) != 0 || std::memcmp(&vb[0][(size_t) s * 128], &vb[1][(size_t) r * 128], 512) != 0;
            }
            for (int k = 0; k < 2; ++k) { std::sort(h[k][5].begin(), h[k][5].begin() + (long) n); std::sort(h[k][1].begin(), h[k][1].end()); }
            for (int i = 1; i < 7; ++i) for (size_t j = 0; j < (i >= 5 ? n : len[i]); ++j) now += h[0][i][j] != h[1][i][j];
            if (now) std::printf("step3b streaming, %d slots, window %d: %zu differ\n", slots, it, now);
            d += now;
        }
        if (misses < 1000 || wraps < 3) { std::printf("step3b streaming: only %zu misses, %zu turns\n", misses, wraps); ++bad; }
        add("K/V streaming", d, misses);
        auto go = [&](bool old) { return [&, old] { if (old) before::kvs::kv_stream_resolve_nano(m[0], a[0], b[0], hk, hv, 256, di, topk, nullptr, 5900, T, st); else sk::kv_stream_resolve_nano(m[1], a[1], b[1], hk, hv, 256, di, topk, nullptr, 5900, T, st); }; };
        auto cold = [&](bool old) { return [&, old] { sk::kv_stream_reset(m[old ? 0 : 1], st); go(old)(); }; };
        if (slots == 1300) { timed("K/V streaming", "all resident", go(true), go(false)); timed("K/V streaming", "all missing", cold(true), cold(false)); }
        release();
    }
    report();
}

// ---- the probe (kernels: nano_step3b_probe.cuh), each answer in the mode of the engine's Nano kernels and in the default one
struct Mode { const char* name; decltype(&nano_probe_kept::all) all; decltype(&nano_probe_kept::quotient) quotient; decltype(&nano_probe_kept::dot2) dot2; decltype(&nano_probe_kept::few) few; };
const Mode modes[2] = {{"Nano kernels' mode (F32 denormals flushed)", nano_probe_flushed::all, nano_probe_flushed::quotient, nano_probe_flushed::dot2, nano_probe_flushed::few},
                       {"default mode (F32 denormals kept)", nano_probe_kept::all, nano_probe_kept::quotient, nano_probe_kept::dot2, nano_probe_kept::few}};
template <class T> std::vector<T> down(const T* p, size_t n) { launched(); CK(cudaStreamSynchronize(st)); std::vector<T> h(n); CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

void all_inputs(const Mode& m, int f, const char* what, bool must) {
    size_t left = 0; unsigned long long* n = (unsigned long long*) alloc(16); std::string at;
    struct Range { unsigned from, blocks; const char* name; };
    for (const Range& r : {Range{0x0080u, 0x7f00u, "positive normal"}, Range{0x8080u, 0x7f00u, "negative normal"}, Range{0x0000u, 0x80u, "+0 and denormals"}, Range{0x8000u, 0x80u, "-0 and denormals"}, Range{0x7f80u, 0x80u, "+inf and NaN"}, Range{0xff80u, 0x80u, "-inf and NaN"}}) {
        CK(cudaMemsetAsync(n, 0, 16, st)); m.all(f, r.from, r.blocks, n, st); const auto h = down(n, 2);
        left += h[0]; if (h[0]) { char t[128]; std::snprintf(t, sizeof t, "; %s: %llu (as 0x%08llx)", r.name, h[0], h[1]); at += t; }
    }
    std::printf("  %s: %s%s\n", what, left ? "other bits" : "all the same", at.c_str()); release();
    bad += must && left != 0;
}
void constants() {   // what the engine's kernels rely on
    for (const Mode& m : modes) {
        std::printf("probe, %s\n", m.name);
        all_inputs(m, 0, "clamp to fp16 in one instruction, all 2^32", true);
        for (int H : {48, 96, 127, 192, 768, 3072}) {
            unsigned long long* n = (unsigned long long*) alloc(16); CK(cudaMemsetAsync(n, 0, 16, st)); m.quotient(H, n, st); const auto h = down(n, 2);
            std::printf("  x / %d as a corrected product, x from 1e-30 on: %llu other bits", H, h[0]); if (h[0]) std::printf(", as 0x%08llx", h[1]); std::printf("\n");
            bad += h[0] != 0; release();
        }
    }
}

// The ways to compute a0 b0 + a1 b1 + c, exact in integers but for the roundings named: independent of any mode.  A finite value: m 2^e, and a
// zero's sign.  (Products are 0 or 2^-48 and more in every set, so a denormal F32 comes in only as c and out only as c.)
struct Fx { __int128 m; int e; bool neg; };
Fx part16(uint32_t h, bool bf16, bool flush) {
    h &= 0xffffu; const int mb = bf16 ? 7 : 10, bias = bf16 ? 127 : 15; const uint32_t ex = h >> mb & (bf16 ? 255u : 31u); int32_t m = (int32_t) (h & ((1u << mb) - 1));
    if (ex) m |= 1 << mb; else if (flush) m = 0;
    return {h >> 15 ? -m : m, (int) std::max(ex, 1u) - bias - mb, (h >> 15) != 0};
}
Fx part32(float f, bool flush) {
    uint32_t u; std::memcpy(&u, &f, 4); const uint32_t ex = u >> 23 & 255u; int32_t m = (int32_t) (u & 0x7fffffu);
    if (ex) m |= 1 << 23; else if (flush) m = 0;
    return {u >> 31 ? -m : m, (int) std::max(ex, 1u) - 150, (u >> 31) != 0};
}
Fx times(const Fx& a, const Fx& b) { return {a.m * b.m, a.e + b.e, a.neg != b.neg}; }
Fx plus(Fx a, Fx b) {   // exact, or with a last bit that stands for everything below (far under any F32's rounding)
    if (a.m == 0 && b.m == 0) return {0, 0, a.neg && b.neg};
    if (a.m == 0) return b;
    if (b.m == 0) return a;
    if (a.e < b.e) std::swap(a, b);
    auto bits = [](__int128 m) { unsigned __int128 u = m < 0 ? -(unsigned __int128) m : (unsigned __int128) m; int n = 0; while (u) { u >>= 1; ++n; } return n; };
    const int room = std::min(a.e - b.e, 124 - bits(a.m)); a.m <<= room; a.e -= room;
    if (const int cut = a.e - b.e; cut > 0) {
        const __int128 q = cut > 126 ? (b.m < 0 ? -1 : 0) : b.m >> cut;   // the floor, its last bit set if anything was cut
        const bool rest = cut > 126 ? true : (q << cut) != b.m; b.m = rest ? q | 1 : q;
    }
    a.m += b.m; a.neg = a.m < 0; return a;   // (x + -x: +0)
}
float rounded(const Fx& a) {   // to the nearest F32, ties to even; no result here is out of range
    if (a.m == 0) return a.neg ? -0.0f : 0.0f;
    unsigned __int128 u = a.m < 0 ? -(unsigned __int128) a.m : (unsigned __int128) a.m; int e = a.e, n = 0;
    for (unsigned __int128 t = u; t; t >>= 1) ++n;
    const int cut = std::max(n - 24, -149 - e);
    if (cut > 0) { const unsigned __int128 q = u >> cut, rest = u - (q << cut), h = (unsigned __int128) 1 << (cut - 1); u = q + (rest > h || (rest == h && (q & 1))); e += cut; }
    const float f = std::ldexp((float) (uint32_t) u, e); return a.m < 0 ? -f : f;
}
void dot2(const Mode& m, bool bf) {
    struct Set { const char* name; int k; };
    const std::vector<Set> f16 = {{"random", 0}, {"near ties", 1}, {"all exponent gaps", 2}, {"fp16 denormals", 3}, {"zeros and cancelling", 4}, {"c denormal", 5}, {"infinities and NaN", 6}}, b16 = {{"random", 0}, {"near ties", 1}, {"bf16 denormals", 3}, {"zeros and cancelling", 4}, {"c denormal", 5}, {"infinities and NaN", 6}};
    const int mb = bf ? 7 : 10, bias = bf ? 127 : 15; const uint32_t mm = (1u << mb) - 1, inf = (bf ? 255u : 31u) << mb;
    auto val = [&](int e, uint32_t r) { return (r >> 31) << 15 | (uint32_t) (e + bias) << mb | (r & mm); };   // +- 1.r 2^e
    const char* ways[4] = {"low pair then high, 2 fma", "high pair then low, 2 fma", "the products' sum, then c", "rounded once"};
    size_t total[4][4] = {};
    std::printf("  %s, differing of 2^19 a set from [16-bit denormals kept, F32 kept | kept, F32 flushed | as 0, kept | as 0, flushed]\n", bf ? "V_DOT2_F32_BF16" : "V_DOT2_F32_F16");
    for (const Set& s : bf ? b16 : f16) {
        const int cnt = 1 << 19; std::vector<Dot2> v((size_t) cnt);
        for (auto& d : v) {
            uint32_t p[4]; for (auto& x : p) { const uint32_t r = rng(); x = val((int) (r >> 12 & 15u) - 7, r); }   // a0, b0, a1, b1
            auto sg = [&] { return rng() & 1 ? 1.0f : -1.0f; };
            d.c = std::ldexp((float) (int32_t) rng(), -31 + (int) (rng() % 16) - 8);
            if (s.k == 1) {   // c about as large as a pair or far below it, the other pair a single far bit
                const Fx t = times(part16(p[0], bf, false), part16(p[1], bf, false)); int e; (void) std::frexp(std::ldexp((float) (int64_t) t.m, t.e), &e);
                d.c = std::ldexp((float) (0x800000u | (rng() & 0x7fffffu)), e - 23 - (int) (rng() % 28) + 14) * sg(); p[2] = val((int) (rng() % 20) - 14, (rng() & 0x80000000u) | (rng() & 3u ? 0u : 1u << (rng() % (unsigned) mb))); p[3] = val(-(int) (rng() % 13), rng() & 0x80000000u);
            }
            if (s.k == 2) { for (auto& x : p) x = val((int) (rng() % 30) - 14, rng()); d.c = std::ldexp(1.0f + (float) (rng() & 0x7fffffu) * 0x1p-23f, (int) (rng() % 120) - 60) * sg(); }
            if (s.k == 3) for (int k = 0; k < 4; k += 2) if (k == 0 || (rng() & 1)) { p[k] = rng() & (0x8000u | mm); if (bf) p[k + 1] = val(100 + (int) (rng() % 20), rng()); }   // (bf16: times 2^100 and more, a normal product)
            if (s.k == 4) { const uint32_t r = rng(); if (r & 1) { p[2] = p[0] ^ 0x8000u; p[3] = p[1]; } if (r & 2) d.c = r & 4 ? 0.0f : -0.0f; if (r & 8) p[0] &= 0x8000u; if (r & 16) p[3] &= 0x8000u; if (r & 32) d.c = -rounded(times(part16(p[0], bf, false), part16(p[1], bf, false))); }
            if (s.k == 5) { const uint32_t r = rng(), u = (rng() & 0x807fffffu) | 1u; std::memcpy(&d.c, &u, 4); if (r & 3) { p[0] &= 0x8000u; p[2] &= 0x8000u; } }
            if (s.k == 6) { const uint32_t r = rng(); p[r & 3] = r & 4 ? inf | (r >> 16 & 0x8000u) : inf | 1u << (mb - 1); if (r & 8) p[r >> 4 & 3] = inf | (r >> 17 & 0x8000u); if (r & 64) d.c = r & 128 ? INFINITY : -INFINITY; if ((r >> 8 & 15) == 0) p[(r & 3) ^ 1] = 0; }
            d.a = p[0] | p[2] << 16; d.b = p[1] | p[3] << 16;
        }
        const Dot2* in = up(v); float* o = (float*) alloc((size_t) cnt * 4); CK(cudaMemsetAsync(o, 0xFF, (size_t) cnt * 4, st)); m.dot2(bf, in, cnt, o, st); const auto got = down(o, (size_t) cnt); release();
        size_t n[4][4] = {}; long long first = -1;
        for (int i = 0; i < cnt; ++i) {
            const Dot2& d = v[(size_t) i]; uint32_t g; std::memcpy(&g, &got[(size_t) i], 4); bool any = false;
            for (int fl = 0; fl < 4; ++fl) {
                float w[4];
                if (s.k == 6) {   // the class alone: the same in every order
                    auto f = [&](uint32_t h) { h &= 0xffffu; if ((h & inf) == inf) return h & mm ? std::nan("") : h >> 15 ? -(double) INFINITY : (double) INFINITY; const Fx x = part16(h, bf, fl & 2); return std::ldexp((double) (int64_t) x.m, x.e); };
                    w[0] = w[1] = w[2] = w[3] = (float) (f(d.a) * f(d.b) + f(d.a >> 16) * f(d.b >> 16) + (double) d.c);
                } else {
                    const Fx p0 = times(part16(d.a, bf, fl & 2), part16(d.b, bf, fl & 2)), p1 = times(part16(d.a >> 16, bf, fl & 2), part16(d.b >> 16, bf, fl & 2)), c = part32(d.c, fl & 1);
                    auto again32 = [&](const Fx& x) { return part32(rounded(x), fl & 1); };
                    w[0] = rounded(plus(again32(plus(p0, c)), p1)); w[1] = rounded(plus(again32(plus(p1, c)), p0)); w[2] = rounded(plus(again32(plus(p0, p1)), c));
                    Fx t = plus(p0, p1); if (p0.m != 0 && p1.m != 0 && t.m == 0) t.neg = false; w[3] = rounded(plus(t, c));
                }
                for (int k = 0; k < 4; ++k) { uint32_t u; std::memcpy(&u, &w[k], 4); const bool nn = (u & 0x7fffffffu) > 0x7f800000u && (g & 0x7fffffffu) > 0x7f800000u && g != 0xffffffffu; if (u != g && !nn) ++n[k][fl]; else any = true; }
            }
            if (!any && first < 0) first = i;
        }
        std::printf("    %s:", s.name);
        for (int k = 0; k < 4; ++k) { std::printf("%s %s [%zu | %zu | %zu | %zu]", k ? ";" : "", ways[k], n[k][0], n[k][1], n[k][2], n[k][3]); for (int f = 0; f < 4; ++f) total[k][f] += n[k][f]; }
        std::printf("\n");
        if (first >= 0) { const Dot2& d = v[(size_t) first]; std::printf("      none of them for one: a 0x%08x b 0x%08x c %a gives %a\n", d.a, d.b, (double) d.c, (double) got[(size_t) first]); }
    }
    const char* fl[4] = {"all denormals kept", "F32 denormals flushed", "16-bit denormals as 0", "both flushed"}; bool found = false;
    for (int k = 0; k < 4; ++k) for (int f = 0; f < 4; ++f) if (total[k][f] == 0) { std::printf("    -> it computes: %s, %s\n", ways[k], fl[f]); found = true; }
    if (!found) std::printf("    -> none of these ways\n");
}
void probe() {
    for (const Mode& m : modes) {
        std::printf("probe, %s\n", m.name);
        all_inputs(m, 1, "V_S_EXP_F32 against V_EXP_F32, all 2^32", false);
        all_inputs(m, 2, "V_S_RSQ_F32 against V_RSQ_F32, all 2^32", false);
        dot2(m, false); dot2(m, true);
        const std::vector<float> x = {128.0f, 0.005f, 0.7f, 0.6f}; float* o = (float*) alloc(16); m.few(o, up(x), st); const auto h = down(o, 4);
        const float host[4] = {0.0883883461f, std::log(0.005f), 1.0f / 0.7f, 1.0f / 0.6f}; const char* nm[4] = {"rsqrtf(128)", "logf(0.005)", "1 / 0.7", "1 / 0.6"};
        for (int i = 0; i < 4; ++i) std::printf("  %s: card %a, host %a%s\n", nm[i], (double) h[(size_t) i], (double) host[i], std::memcmp(&h[(size_t) i], &host[i], 4) ? " (other bits)" : "");
        release(); std::fflush(stdout);
    }
}
}  // namespace

static int run(const std::vector<std::pair<const char*, void (*)()>>& parts) {
    const int mid = g_f32_mid; const bool act = g_act_f16, kv = g_kv_f16;
    CK(cudaStreamCreate(&st));
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& p : parts) {
        const auto t = std::chrono::steady_clock::now();
        again_until = clock_s() + 1.5;
        p.second();
        g_f32_mid = mid; g_act_f16 = act; g_kv_f16 = kv;
        std::printf("step3b %s: %.1f s\n", p.first, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count()); std::fflush(stdout);
    }
    std::printf("step3b: %s, %zu repeats, %.1f s\n", bad ? "DIFFERENCES" : "all the same bits", again, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    CK(cudaStreamDestroy(st));
    return bad;
}
/// Differences found (0: all the same bits).  The current device.  A part repeats its short cases during its first 1.5 s.
int nano_step3b_kernels() {
#if defined(_WIN32)
    _putenv_s("STRATA_WMMA_GEMM", "1");   // the prompt's products on matrix cores, as the engine runs
#else
    setenv("STRATA_WMMA_GEMM", "1", 1);
#endif
    return run({{"constants", constants}, {"streams", streams}, {"ssm", ssm}, {"rows", rows}, {"products", products}, {"attention", attention}, {"experts", experts}, {"shared", shared}, {"streaming", streaming}});
}
int nano_step3b_probe() { return run({{"constants", constants}, {"probe", probe}}); }
