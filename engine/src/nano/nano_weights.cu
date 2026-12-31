// src/nano/nano_weights.cu - WP2: NemoChonk-Nano's dense weights from the GGUF to the two GPUs, in UP's loaded forms
// (include/strata/nano/weights.hpp says which).  UP = src-nemochonk-base engine/src/nemochonk/nc_engine.cu:
//   gguf_upload_linear (raw block bytes), gguf_try_upload_linear_stacked (same-type rows one after another),
//   gguf_upload_bf16 (F32 -> bf16 RNE), gguf_upload_f32, gguf_upload_hc_mix_diag, gguf_load_gdp (conv -> bf16 split
//   q / k / v), gguf_load_dsa, gguf_load_moe_dense_only, the trunk loop ~3600-3700 and the MTP block 3723+.
#include "strata/nano/weights.hpp"
#include "strata/nano/embed_head.hpp"
#include "strata/nano/act16.hpp"
#include "strata/nano/load_convert.hpp"
#include "strata/nano/retention.hpp"
#include "strata/nano/scratch.hpp"
#include "strata/nano/trunk_format.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <thread>
#include <vector>

namespace strata::nano {
namespace {

size_t row_bytes_of(uint32_t type, int cols) {
    int be = 0, bb = 0;
    if (!strata::block_geometry(type, be, bb) || cols % be) return 0;
    return (size_t) (cols / be) * (size_t) bb;
}

/// Bytes of a row in the form a matrix has on the card
size_t loaded_row_bytes(uint32_t type, int cols) { return type == kTrunkFp8 ? trunk_fp8_row_bytes(cols) : row_bytes_of(type, cols); }

/// Whether the model is served with this matrix of block `layer` in FP8 (the official weights carry FP8 scales for these only)
bool served_in_fp8(int layer, const std::string& s) {
    if (s == "ffn_up.weight" || s == "ffn_down.weight" || s == "ffn_up_shexp.weight" || s == "ffn_down_shexp.weight") return true;
    return is_dsa(layer) && (s == "attn_q.weight" || s == "attn_k.weight" || s == "attn_v.weight" || s == "attn_output.weight" || s == "indexer.attn_q_b.weight");
}

/// The matrices of block `layer` a trunk file has: the FP8 ones and, in BF16, the indexer's two that are multiplied in one launch with q, k, v
bool trunk_file_has(int layer, const std::string& s) {
    return served_in_fp8(layer, s) || (is_dsa(layer) && (s == "indexer.attn_k.weight" || s == "indexer.proj.weight"));
}

/// A matrix as it goes to the card: its rows in the file, or packed to FP8
struct Loaded {
    const uint8_t* p = nullptr;
    uint32_t type = 0;
    std::vector<uint8_t> own;
};

/// The upload context: one GGUF model (trunk or MTP file), the target slot, the weights' bookkeeping.
struct Up {
    ModelWeights& w;
    const strata::GgufModel& m;
    int slot = 0;
    std::string& err;
    int layer = -1;                                      ///< the block being loaded
    const strata::GgufModel* over = nullptr;             ///< a trunk file: its matrices come before m's

    bool set_device() {
        const cudaError_t e = cudaSetDevice(w.devices[slot]);
        if (e != cudaSuccess) { err = std::string("cudaSetDevice: ") + cudaGetErrorString(e); return false; }
        return true;
    }
    void* alloc(size_t bytes) {
        void* d = nullptr;
        const cudaError_t e = cudaMalloc(&d, bytes);
        if (e != cudaSuccess) {
            err = "cudaMalloc " + std::to_string(bytes) + " B on GPU " + std::to_string(w.devices[slot]) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        w.allocs.push_back({slot, d});
        w.device_bytes[slot] += bytes;
        return d;
    }
    bool h2d(void* dst, const void* src, size_t bytes) {
        const cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = std::string("cudaMemcpy: ") + cudaGetErrorString(e); return false; }
        return true;
    }
    const strata::TensorInfo* find(const std::string& name, const uint8_t*& data) {
        size_t s = 0;
        const strata::GgufModel& f = over != nullptr && over->find(name) != nullptr ? *over : m;
        const strata::TensorInfo* t = f.find(name, &s);
        if (t == nullptr) { err = "missing " + name; return nullptr; }
        data = f.shard(s).tensor_data(*t);
        return t;
    }
    /// The matrix `name` in the form it has on the card
    bool matrix(const std::string& name, int rows, int cols, Loaded& l) {
        const strata::TensorInfo* t = find(name, l.p);
        if (t == nullptr) return false;
        l.type = t->type;
        const size_t rb = row_bytes_of(t->type, cols);
        if (rb == 0 || strata::tensor_payload_bytes(*t) != (size_t) rows * rb) { err = name + ": not [" + std::to_string(rows) + " x " + std::to_string(cols) + "]"; return false; }
        const std::string bp = "blk." + std::to_string(layer) + ".";
        if (over == nullptr || over->find(name) == nullptr || name.compare(0, bp.size(), bp) != 0 || !served_in_fp8(layer, name.substr(bp.size()))) return true;
        const size_t to = trunk_fp8_row_bytes(cols);
        l.own.resize((size_t) rows * to);
        std::atomic<bool> exact{true};
        std::vector<std::thread> pool;
        constexpr int kThreads = 8;
        for (int i = 0; i < kThreads; ++i)
            pool.emplace_back([&, i] {
                for (int r = (int) ((int64_t) rows * i / kThreads); r < (int) ((int64_t) rows * (i + 1) / kThreads); ++r)
                    if (!trunk_fp8_pack_row(l.p + (size_t) r * rb, cols, l.own.data() + (size_t) r * to)) exact = false;
            });
        for (std::thread& t1 : pool) t1.join();
        if (!exact) { err = name + ": the trunk file's values are not FP8 (E4M3 with a power of two for 32 inputs)"; return false; }
        l.p = l.own.data();
        l.type = kTrunkFp8;
        return true;
    }
    /// F32 values of a F32 / F16 tensor (UP read_tensor_f32 for these types).
    bool f32_values(const std::string& name, size_t n, std::vector<float>& out) {
        const uint8_t* p = nullptr;
        const strata::TensorInfo* t = find(name, p);
        if (t == nullptr) return false;
        if (strata::tensor_payload_bytes(*t) != n * (t->type == kGgufF32 ? 4u : 2u) || (t->type != kGgufF32 && t->type != kGgufF16)) {
            err = name + ": expected " + std::to_string(n) + " F32 / F16 values";
            return false;
        }
        out.resize(n);
        if (t->type == kGgufF32) std::memcpy(out.data(), p, n * 4);
        else load::fp16_rows(p, n, out.data());
        return true;
    }

    /// UP gguf_upload_linear's raw path: the block bytes unchanged (`at`: into memory the caller has).
    bool raw(const std::string& name, int rows, int cols, QMat& q, uint8_t* at = nullptr) {
        Loaded l;
        if (!matrix(name, rows, cols, l)) return false;
        q = QMat{};
        q.type = l.type;
        q.rows = rows;
        q.cols = cols;
        q.row_bytes = loaded_row_bytes(l.type, cols);
        void* d = at != nullptr ? at : alloc(q.bytes());
        if (d == nullptr || !h2d(d, l.p, q.bytes())) return false;
        q.d = (const uint8_t*) d;
        return true;
    }
    /// Two matrices in one allocation.  AMD's runtime rounds a request below 4 MiB up to a power of two, so two of 2.39 MiB take 8 MiB
    /// apart and 4.8 together.
    bool raw_pair(const std::string& an, int arows, int acols, QMat& a, const std::string& bn, int brows, int bcols, QMat& b) {
        const uint8_t* p = nullptr;
        const strata::TensorInfo* const ta = find(an, p);
        const strata::TensorInfo* const tb = ta != nullptr ? find(bn, p) : nullptr;
        if (tb == nullptr) return false;
        const size_t b_at = ((size_t) strata::tensor_payload_bytes(*ta) + 255) & ~(size_t) 255;
        uint8_t* const d = (uint8_t*) alloc(b_at + (size_t) strata::tensor_payload_bytes(*tb));
        return d != nullptr && raw(an, arows, acols, a, d) && raw(bn, brows, bcols, b, d + b_at);
    }
    /// The router: a F32 matrix whose values are all exact bf16 goes up as bf16 (half the VRAM and half the reads per token; the
    /// kernels widen it back, so every product has the same bits).  Any other matrix, or STRATA_NANO_ROUTER_BF16=0: raw.
    bool router(const std::string& name, int rows, int cols, QMat& q) {
        static const bool on = [] {
            const char* e = std::getenv("STRATA_NANO_ROUTER_BF16");
            const char* t = std::getenv("STRATA_NANO_F32_BLAS");   // its test kernels read F32
            return (e == nullptr || e[0] != '0') && (t == nullptr || t[0] == 0);
        }();
        const uint8_t* p = nullptr;
        const strata::TensorInfo* t = find(name, p);
        if (t == nullptr) return false;
        const size_t n = (size_t) rows * (size_t) cols;
        if (!on || t->type != kGgufF32 || strata::tensor_payload_bytes(*t) != n * 4) return raw(name, rows, cols, q);
        std::vector<uint16_t> b(n);
        if (!load::bf16_exact_rows(p, n, b.data())) return raw(name, rows, cols, q);
        q = QMat{};
        q.type = kGgufBF16;
        q.rows = rows;
        q.cols = cols;
        q.row_bytes = (size_t) cols * 2;
        void* d = alloc(q.bytes());
        if (d == nullptr || !h2d(d, b.data(), q.bytes())) return false;
        q.d = (const uint8_t*) d;
        return true;
    }
    /// UP gguf_try_upload_linear_stacked: same-type matrices' rows one buffer; `views[i]` points at matrix i's rows.
    /// `stacked` false (nothing allocated) when the types differ, as UP falls back.
    bool stack(const std::vector<std::pair<std::string, int>>& items, int cols, QMat& fused, QMat* const* views, bool& stacked) {
        stacked = false;
        std::vector<Loaded> src(items.size());
        uint32_t type = 0;
        int total = 0;
        for (size_t i = 0; i < items.size(); ++i) {
            if (!matrix(items[i].first, items[i].second, cols, src[i])) return false;
            if (i == 0) type = src[i].type;
            else if (src[i].type != type) return true;
            total += items[i].second;
        }
        fused = QMat{};
        fused.type = type;
        fused.rows = total;
        fused.cols = cols;
        fused.row_bytes = loaded_row_bytes(type, cols);
        uint8_t* d = (uint8_t*) alloc(fused.bytes());
        if (d == nullptr) return false;
        size_t off = 0;
        for (size_t i = 0; i < items.size(); ++i) {
            const size_t nb = (size_t) items[i].second * fused.row_bytes;
            if (!h2d(d + off, src[i].p, nb)) return false;
            QMat& v = *views[i];
            v = fused;
            v.rows = items[i].second;
            v.d = d + off;
            off += nb;
        }
        fused.d = d;
        stacked = true;
        return true;
    }
    /// UP gguf_upload_bf16: F32 -> bf16 round-to-nearest-even.
    bool bf16(const std::string& name, size_t n, const uint16_t*& out) {
        std::vector<float> v;
        if (!f32_values(name, n, v)) return false;
        std::vector<uint16_t> b(n);
        load::bf16_rows(v.data(), n, b.data());
        void* d = alloc(n * 2);
        if (d == nullptr || !h2d(d, b.data(), n * 2)) return false;
        out = (const uint16_t*) d;
        return true;
    }
    /// UP gguf_upload_f32.
    bool f32(const std::string& name, size_t n, const float*& out) {
        std::vector<float> v;
        if (!f32_values(name, n, v)) return false;
        void* d = alloc(n * 4);
        if (d == nullptr || !h2d(d, v.data(), n * 4)) return false;
        out = (const float*) d;
        return true;
    }
    /// UP gguf_upload_hc_mix_diag: the diagonal mat[r * R + r] of the [R, R] mix.
    /// `exact` (retention.hpp, F32) for a value the GGUF's fp16 is the rounding of.
    bool mix_diag(const std::string& name, const float* exact, const float*& out) {
        std::vector<float> v;
        if (!f32_values(name, (size_t) kStreams * kStreams, v)) return false;
        float diag[kStreams];
        for (int r = 0; r < kStreams; ++r) {
            diag[r] = v[(size_t) (r * kStreams + r)];
            const bool same = load::fp16_to_f32(float_to_half(exact[r])) == diag[r];
            if (same) diag[r] = exact[r];
            ++(same ? w.ret_exact : w.ret_file);
        }
        void* d = alloc(sizeof diag);
        if (d == nullptr || !h2d(d, diag, sizeof diag)) return false;
        out = (const float*) d;
        return true;
    }
    bool conn(int layer, bool ffn, WideConn& c) {
        const std::string p = "blk." + std::to_string(layer) + (ffn ? ".hc_ffn" : ".hc_attn");
        return f32(p + "_read.weight", kStreams, c.read) && f32(p + "_write.weight", kStreams, c.write) &&
               mix_diag(p + "_mix.weight", kRetention[layer][ffn ? 1 : 0], c.mix_diag);
    }

    /// UP gguf_load_gdp.
    bool gdp(const std::string& bp, GdpWeights& g) {
        const int H = kHidden;
        QMat* views[6] = {&g.wq, &g.wk, &g.wv, &g.wgate, &g.walpha, &g.wbeta};
        bool stacked = false;
        if (!stack({{bp + ".attn_q.weight", kGdpQ}, {bp + ".attn_k.weight", kGdpK}, {bp + ".attn_v.weight", kGdpV},
                    {bp + ".attn_gate.weight", kGdpO}, {bp + ".ssm_alpha.weight", kGdpVHeads}, {bp + ".ssm_beta.weight", kGdpBeta}},
                   H, g.in_fused, views, stacked))
            return false;
        if (!stacked) { err = bp + ": the GDP input projections are not all one type (Nano's are Q8_0)"; return false; }
        std::vector<float> conv;
        if (!f32_values(bp + ".ssm_conv1d.weight", (size_t) kGdpConvCh * kGdpConvK, conv)) return false;
        std::vector<uint16_t> cb(conv.size());
        load::bf16_rows(conv.data(), conv.size(), cb.data());
        const size_t nq = (size_t) kGdpQ * kGdpConvK, nk = (size_t) kGdpK * kGdpConvK, nv = (size_t) kGdpV * kGdpConvK;
        uint16_t* d = (uint16_t*) alloc(cb.size() * 2);
        if (d == nullptr || !h2d(d, cb.data(), cb.size() * 2)) return false;
        g.conv_q = d;
        g.conv_k = d + nq;
        g.conv_v = d + nq + nk;
        (void) nv;
        return f32(bp + ".ssm_a.weight", kGdpVHeads, g.ssm_a) && f32(bp + ".ssm_dt.bias", kGdpVHeads, g.dt_bias) &&
               bf16(bp + ".ssm_norm.weight", kGdpO, g.ssm_norm) && raw(bp + ".attn_output.weight", H, kGdpO, g.wo);
    }

    /// UP gguf_load_dsa: fused (mode 5) when the five input matrices share a type, else each on its own (mode 0).
    bool dsa(const std::string& bp, DsaWeights& a) {
        const int H = kHidden;
        QMat* views[5] = {&a.wq, &a.wk, &a.wv, &a.idx_wk, &a.idx_proj};
        bool stacked = false;
        if (over != nullptr) {   // a trunk file: q, k, v in FP8, the indexer's two in BF16
            bool two = false;
            if (!stack({{bp + ".attn_q.weight", kDsaQ}, {bp + ".attn_k.weight", kDsaHeadDim}, {bp + ".attn_v.weight", kDsaHeadDim}}, H, a.in_fp8, views, stacked) ||
                !stack({{bp + ".indexer.attn_k.weight", kIdxDim}, {bp + ".indexer.proj.weight", kIdxHeads}}, H, a.in_bf16, views + 3, two))
                return false;
            if (!stacked || !two || a.in_fp8.type != kTrunkFp8 || a.in_bf16.type != kGgufBF16) { err = bp + ": the DSA inputs are not a trunk file's FP8 and BF16"; return false; }
        } else if (!stack({{bp + ".attn_q.weight", kDsaQ}, {bp + ".attn_k.weight", kDsaHeadDim}, {bp + ".attn_v.weight", kDsaHeadDim},
                    {bp + ".indexer.attn_k.weight", kIdxDim}, {bp + ".indexer.proj.weight", kIdxHeads}},
                   H, a.in_fused, views, stacked))
            return false;
        bool four = false;   // NANO: proj on its own (UP's 4-item stack keeps the F32 proj, so UP ends in mode 0)
        if (!stacked && !stack({{bp + ".attn_q.weight", kDsaQ}, {bp + ".attn_k.weight", kDsaHeadDim}, {bp + ".attn_v.weight", kDsaHeadDim},
                                {bp + ".indexer.attn_k.weight", kIdxDim}}, H, a.in_four, views, four))
            return false;
        if (four) {
            if (!raw(bp + ".indexer.proj.weight", kIdxHeads, H, a.idx_proj)) return false;
        } else if (!stacked) {
            a.in_four = QMat{};
            if (!raw(bp + ".attn_q.weight", kDsaQ, H, a.wq) || !raw(bp + ".attn_k.weight", kDsaHeadDim, H, a.wk) ||
                !raw(bp + ".attn_v.weight", kDsaHeadDim, H, a.wv) || !raw(bp + ".indexer.attn_k.weight", kIdxDim, H, a.idx_wk) ||
                !raw(bp + ".indexer.proj.weight", kIdxHeads, H, a.idx_proj))
                return false;
        }
        return raw(bp + ".attn_output.weight", H, kDsaQ, a.wo) && bf16(bp + ".indexer.q_norm.weight", H, a.idx_q_norm_w) &&
               bf16(bp + ".indexer.q_norm.bias", H, a.idx_q_norm_b) &&
               raw(bp + ".indexer.attn_q_b.weight", kIdxHeads * kIdxDim, H, a.idx_wq_b) &&
               bf16(bp + ".indexer.k_norm.weight", kIdxDim, a.idx_k_norm_w) && bf16(bp + ".indexer.k_norm.bias", kIdxDim, a.idx_k_norm_b);
    }

    /// UP gguf_load_moe_dense_only (wide_shortcut = the trunk; the MTP block has no hc_moe_read).
    bool moe(const std::string& bp, bool wide, MoeWeights& o) {
        const int H = kHidden;
        if (wide && !f32(bp + ".hc_moe_read.weight", kStreams, o.hc_moe_read)) return false;
        return bf16(bp + ".ffn_pre_exp_norm.weight", H, o.pre_exp_norm) && router(bp + ".ffn_gate_inp.weight", kExperts, H, o.router) &&
               f32(bp + ".exp_probs_b.bias", kExperts, o.exp_probs_b) &&
               raw_pair(bp + ".ffn_latent_down.weight", kLatent, H, o.latent_down, bp + ".ffn_latent_up.weight", H, kLatent, o.latent_up) &&
               bf16(bp + ".ffn_routed_norm.weight", kLatent, o.routed_norm) &&
               raw(bp + ".ffn_up_shexp.weight", kSharedFF, H, o.shared_up) && raw(bp + ".ffn_down_shexp.weight", H, kSharedFF, o.shared_down);
    }
};

/// A trunk file has exactly the matrices trunk_file_has names, in BF16 and the trunk's shapes
bool check_trunk_file(const strata::GgufModel& m, const strata::GgufModel& trunk, std::string& err) {
    const auto dims = [](std::vector<uint64_t> d) { while (d.size() > 1 && d.back() == 1) d.pop_back(); return d; };
    size_t want = 0, have = 0;
    for (int l = 0; l < kLayers; ++l) {
        const std::string bp = "blk." + std::to_string(l) + ".";
        for (size_t s = 0; s < trunk.size(); ++s)
            for (const strata::TensorInfo& t : trunk.shard(s).tensors()) {
                if (t.name.compare(0, bp.size(), bp) != 0 || !trunk_file_has(l, t.name.substr(bp.size()))) continue;
                ++want;
                size_t at = 0;
                const strata::TensorInfo* o = m.find(t.name, &at);
                if (o == nullptr || o->type != kGgufBF16 || dims(o->shape) != dims(t.shape) || !m.in_bounds(*o, at)) {
                    err = m.meta().path() + ": " + t.name + (o == nullptr ? " is missing" : " is not BF16 of the trunk's shape");
                    return false;
                }
            }
    }
    for (size_t s = 0; s < m.size(); ++s) have += m.shard(s).tensors().size();
    if (have != want) { err = m.meta().path() + ": " + std::to_string(have) + " tensors, a trunk file has " + std::to_string(want); return false; }
    return true;
}

bool check_file(const strata::GgufModel& m, bool mtp, std::string& err) {
    strata::core::ModelGeometry g;
    int64_t top_k = 0;
    if (!strata::core::geometry_from_gguf(m.meta(), g, top_k, err)) return false;
    if ((g.n_mtp_layers > 0) != mtp) {
        err = m.meta().path() + (mtp ? " is not an MTP head (nextn_predict_layers 1)" : " is the MTP head, not the trunk");
        return false;
    }
    size_t n = 0;
    if (!strata::core::check_gguf_layout(m, g, err, &n)) { err = m.meta().path() + ": " + err; return false; }
    return true;
}

}  // namespace

bool load_weights(const std::string& trunk_shard, const LoadOptions& opt, ModelWeights& w, std::string& err) {
    w = ModelWeights{};
    w.split_layer = opt.split_layer;
    w.devices[0] = opt.devices[0];
    w.devices[1] = opt.devices[1];
    std::unique_ptr<strata::GgufModel> trunk_file;   // closed again once its matrices are on the cards
    try {
        w.trunk = std::make_shared<strata::GgufModel>(strata::gguf_split_paths(trunk_shard));
        if (!opt.mtp_path.empty()) w.mtp_file = std::make_shared<strata::GgufModel>(std::vector<std::string>{opt.mtp_path});
        if (!opt.trunk_path.empty()) trunk_file = std::make_unique<strata::GgufModel>(std::vector<std::string>{opt.trunk_path});
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (!check_file(*w.trunk, false, err)) return false;
    if (w.mtp_file && !check_file(*w.mtp_file, true, err)) return false;
    if (trunk_file && !check_trunk_file(*trunk_file, *w.trunk, err)) return false;
    for (int i = 0; trunk_file && i < 2; ++i) {
        cudaSetDevice(w.devices[i]);
        if (!trunk_file_ready(err)) return false;
    }

    const NanoLayerTable& table = kLayerTable;
    for (int l = 0; l < kLayers; ++l) {
        LayerWeights& L = w.layers[(size_t) l];
        L.layer = l;
        L.row = table[l];
        L.device = l < w.split_layer ? 0 : 1;
        Up u{w, *w.trunk, L.device, err, l, trunk_file.get()};
        if (!u.set_device()) return false;
        const std::string bp = "blk." + std::to_string(l);
        if (!u.bf16(bp + ".attn_norm.weight", kHidden, L.attn_norm) || !u.conn(l, false, L.attn)) return false;
        if (L.row.mixer == Mixer::GDP ? !u.gdp(bp, L.gdp) : !u.dsa(bp, L.dsa)) return false;
        if (L.row.ffn != Ffn::None && (!u.bf16(bp + ".ffn_norm.weight", kHidden, L.ffn_norm) || !u.conn(l, true, L.ffn))) return false;
        if (L.row.ffn == Ffn::Dense && (!u.raw(bp + ".ffn_up.weight", kDenseFF, kHidden, L.dense.up) ||
                                        !u.raw(bp + ".ffn_down.weight", kHidden, kDenseFF, L.dense.down)))
            return false;
        if (L.row.ffn == Ffn::MoE) {
            if (!u.moe(bp, true, L.moe)) return false;
            L.moe.expert_row = l;
        }
    }
    trunk_file.reset();
    std::fprintf(stderr, "strata nano: retention constants: %d in F32 from the official release, %d as the GGUF has them (fp16)\n", w.ret_exact, w.ret_file);
    {   // the head on the last device (UP: gl = gpus[n_gpus - 1])
        Up u{w, *w.trunk, 1, err};
        if (!u.set_device()) return false;
        w.head.device = 1;
        if (!u.f32("hc_head_read.weight", kStreams, w.head.hc_head_read) || !u.bf16("output_norm.weight", kHidden, w.head.output_norm) ||
            !u.raw("output.weight", kVocab, kHidden, w.head.output))
            return false;
    }
    {   // token_embd: the mapped rows (UP keeps them on the host), and a raw copy on device 0
        const uint8_t* p = nullptr;
        Up u{w, *w.trunk, 0, err};
        if (u.find("token_embd.weight", p) == nullptr) return false;
        w.embd.host = p;
        w.embd.row_bytes = row_bytes_of(kGgufQ8_0, kHidden);
        w.embd.device = 0;
        if (opt.embd_on_device && (!u.set_device() || !u.raw("token_embd.weight", kVocab, kHidden, w.embd.dev))) return false;
    }
    if (w.mtp_file) {   // UP 3723+: the MTP block (blk.40 of the MTP GGUF) on the last device
        LayerWeights& M = w.mtp;
        M.layer = kLayers;
        M.device = 1;
        M.row = NanoLayer{};
        M.row.layer = (int16_t) kLayers;
        M.row.mixer = Mixer::DSA;
        M.row.ffn = Ffn::MoE;
        M.row.moe_ord = (int16_t) kMoeLayers;
        Up u{w, *w.mtp_file, 1, err};
        if (!u.set_device()) return false;
        const std::string bp = "blk." + std::to_string(kLayers);
        if (!u.bf16(bp + ".nextn.enorm.weight", kHidden, M.enorm) || !u.bf16(bp + ".nextn.hnorm.weight", kHidden, M.hnorm) ||
            !u.raw(bp + ".nextn.eh_proj.weight", kHidden, kMtpEhIn, M.eh_proj) ||
            !u.bf16(bp + ".nextn.shared_head_norm.weight", kHidden, M.shared_head_norm) ||
            !u.bf16(bp + ".attn_norm.weight", kHidden, M.attn_norm) || !u.dsa(bp, M.dsa) ||
            !u.bf16(bp + ".ffn_norm.weight", kHidden, M.ffn_norm) || !u.moe(bp, false, M.moe))
            return false;
        M.moe.expert_row = kLayers;
        w.has_mtp = true;
    }
    for (int s = 0; s < 2; ++s) {
        cudaSetDevice(w.devices[s]);
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { err = std::string("upload: ") + cudaGetErrorString(e); return false; }
    }
    if (opt.head_planes) {
        cudaSetDevice(w.devices[1]);
        if (!head_planes_make(nullptr, w.head, err)) return false;
    }
    return true;
}

void free_weights(ModelWeights& w) {
    for (auto& [slot, p] : w.allocs) {
        cudaSetDevice(w.devices[slot]);
        cudaFree(p);
    }
    w.allocs.clear();
    w.device_bytes[0] = w.device_bytes[1] = 0;
}

bool dump_weight_samples(const ModelWeights& w, const std::string& dir, std::string& err) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    std::ofstream index(dir + "/index.txt");
    if (!index) { err = "cannot write " + dir + "/index.txt"; return false; }
    int n = 0;
    // one sample: `bytes` from device pointer `d` (slot) at byte `off` of the loaded form `form` of file `src`
    auto sample = [&](int slot, const void* d, size_t off, size_t bytes, const std::string& src, const std::string& form) {
        std::vector<uint8_t> h(bytes);
        cudaSetDevice(w.devices[slot]);
        if (cudaMemcpy(h.data(), (const uint8_t*) d + off, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "download of " + form + " failed";
            return false;
        }
        const std::string file = "s" + std::to_string(n++) + ".bin";
        std::ofstream o(dir + "/" + file, std::ios::binary);
        o.write((const char*) h.data(), (std::streamsize) bytes);
        index << file << ' ' << src << ' ' << form << ' ' << off << ' ' << bytes << '\n';
        return (bool) o;
    };
    auto whole = [&](int slot, const QMat& q, const std::string& src, const std::string& form) {
        return sample(slot, q.d, 0, q.bytes(), src, form);
    };
    auto ends = [&](int slot, const QMat& q, const std::string& src, const std::string& form) {   // first and last 8 rows
        const size_t rb = q.row_bytes * 8;
        return sample(slot, q.d, 0, rb, src, form) && sample(slot, q.d, q.bytes() - rb, rb, src, form);
    };
    const LayerWeights& g0 = w.layers[0];      // GDP + Dense, device 0
    const LayerWeights& d3 = w.layers[3];      // DSA + MoE, device 0
    const LayerWeights& g23 = w.layers[23];    // GDP + MoE, device 1 (its router / exp_probs_b straddle the shards)
    const LayerWeights& d36 = w.layers[36];    // DSA + MoE, device 1
    const LayerWeights& g39 = w.layers[39];    // GDP + Dense, device 1
    bool ok =
        whole(0, g0.gdp.in_fused, "trunk", "stack:blk.0.attn_q.weight,blk.0.attn_k.weight,blk.0.attn_v.weight,blk.0.attn_gate.weight,blk.0.ssm_alpha.weight,blk.0.ssm_beta.weight") &&
        whole(0, g0.gdp.wo, "trunk", "raw:blk.0.attn_output.weight") &&
        sample(0, g0.gdp.conv_q, 0, (size_t) kGdpQ * kGdpConvK * 2, "trunk", "convq:blk.0.ssm_conv1d.weight") &&
        sample(0, g0.gdp.conv_k, 0, (size_t) kGdpK * kGdpConvK * 2, "trunk", "convk:blk.0.ssm_conv1d.weight") &&
        sample(0, g0.gdp.conv_v, 0, (size_t) kGdpV * kGdpConvK * 2, "trunk", "convv:blk.0.ssm_conv1d.weight") &&
        sample(0, g0.gdp.ssm_a, 0, kGdpVHeads * 4, "trunk", "f32:blk.0.ssm_a.weight") &&
        sample(0, g0.gdp.dt_bias, 0, kGdpVHeads * 4, "trunk", "f32:blk.0.ssm_dt.bias") &&
        sample(0, g0.gdp.ssm_norm, 0, kGdpO * 2, "trunk", "bf16:blk.0.ssm_norm.weight") &&
        sample(0, g0.attn_norm, 0, kHidden * 2, "trunk", "bf16:blk.0.attn_norm.weight") &&
        sample(0, g0.attn.read, 0, 12, "trunk", "f32:blk.0.hc_attn_read.weight") &&
        sample(0, g0.attn.write, 0, 12, "trunk", "f32:blk.0.hc_attn_write.weight") &&
        sample(0, g0.attn.mix_diag, 0, 12, "trunk", "diag:blk.0.hc_attn_mix.weight") &&
        sample(0, g0.ffn.mix_diag, 0, 12, "trunk", "diag:blk.0.hc_ffn_mix.weight") &&
        sample(0, g0.ffn_norm, 0, kHidden * 2, "trunk", "bf16:blk.0.ffn_norm.weight") &&
        ends(0, g0.dense.up, "trunk", "raw:blk.0.ffn_up.weight") &&
        whole(0, d3.dsa.in_fused, "trunk", "stack:blk.3.attn_q.weight,blk.3.attn_k.weight,blk.3.attn_v.weight,blk.3.indexer.attn_k.weight,blk.3.indexer.proj.weight") &&
        whole(0, d3.dsa.idx_wq_b, "trunk", "raw:blk.3.indexer.attn_q_b.weight") &&
        sample(0, d3.dsa.idx_q_norm_b, 0, kHidden * 2, "trunk", "bf16:blk.3.indexer.q_norm.bias") &&
        sample(0, d3.dsa.idx_k_norm_w, 0, kIdxDim * 2, "trunk", "bf16:blk.3.indexer.k_norm.weight") &&
        whole(0, d3.moe.router, "trunk", (d3.moe.router.type == kGgufBF16 ? "bf16:" : "raw:") + std::string("blk.3.ffn_gate_inp.weight")) &&
        sample(0, d3.moe.exp_probs_b, 0, kExperts * 4, "trunk", "f32:blk.3.exp_probs_b.bias") &&
        sample(0, d3.moe.hc_moe_read, 0, 12, "trunk", "f32:blk.3.hc_moe_read.weight") &&
        sample(0, d3.moe.pre_exp_norm, 0, kHidden * 2, "trunk", "bf16:blk.3.ffn_pre_exp_norm.weight") &&
        sample(0, d3.moe.routed_norm, 0, kLatent * 2, "trunk", "bf16:blk.3.ffn_routed_norm.weight") &&
        whole(0, d3.moe.latent_down, "trunk", "raw:blk.3.ffn_latent_down.weight") &&
        whole(0, d3.moe.latent_up, "trunk", "raw:blk.3.ffn_latent_up.weight") &&
        whole(0, d3.moe.shared_down, "trunk", "raw:blk.3.ffn_down_shexp.weight") &&
        whole(1, g23.moe.router, "trunk", (g23.moe.router.type == kGgufBF16 ? "bf16:" : "raw:") + std::string("blk.23.ffn_gate_inp.weight")) &&
        sample(1, g23.moe.exp_probs_b, 0, kExperts * 4, "trunk", "f32:blk.23.exp_probs_b.bias") &&
        whole(1, g23.gdp.in_fused, "trunk", "stack:blk.23.attn_q.weight,blk.23.attn_k.weight,blk.23.attn_v.weight,blk.23.attn_gate.weight,blk.23.ssm_alpha.weight,blk.23.ssm_beta.weight") &&
        whole(1, d36.dsa.wo, "trunk", "raw:blk.36.attn_output.weight") &&
        ends(1, g39.dense.down, "trunk", "raw:blk.39.ffn_down.weight") &&
        sample(1, w.head.hc_head_read, 0, 12, "trunk", "f32:hc_head_read.weight") &&
        sample(1, w.head.output_norm, 0, kHidden * 2, "trunk", "bf16:output_norm.weight") &&
        ends(1, w.head.output, "trunk", "raw:output.weight") &&
        (!w.embd.dev || ends(0, w.embd.dev, "trunk", "raw:token_embd.weight"));
    if (ok && w.has_mtp) {
        const LayerWeights& M = w.mtp;
        ok = whole(1, M.dsa.wq, "mtp", "raw:blk.40.attn_q.weight") && whole(1, M.dsa.idx_proj, "mtp", "raw:blk.40.indexer.proj.weight") &&
             whole(1, M.dsa.wv, "mtp", "raw:blk.40.attn_v.weight") && whole(1, M.eh_proj, "mtp", "raw:blk.40.nextn.eh_proj.weight") &&
             sample(1, M.enorm, 0, kHidden * 2, "mtp", "bf16:blk.40.nextn.enorm.weight") &&
             sample(1, M.hnorm, 0, kHidden * 2, "mtp", "bf16:blk.40.nextn.hnorm.weight") &&
             sample(1, M.shared_head_norm, 0, kHidden * 2, "mtp", "bf16:blk.40.nextn.shared_head_norm.weight") &&
             whole(1, M.moe.router, "mtp", (M.moe.router.type == kGgufBF16 ? "bf16:" : "raw:") + std::string("blk.40.ffn_gate_inp.weight")) &&
             sample(1, M.moe.exp_probs_b, 0, kExperts * 4, "mtp", "f32:blk.40.exp_probs_b.bias") &&
             sample(1, M.dsa.idx_q_norm_w, 0, kHidden * 2, "mtp", "bf16:blk.40.indexer.q_norm.weight");
    }
    if (!ok) { if (err.empty()) err = "a sample could not be written"; return false; }
    // the expert table: row, role, absolute offset, file, bytes per expert
    std::ofstream ex(dir + "/experts.txt");
    const auto& lay = strata::kernels::cpu::expert_layout();
    for (int64_t l = 0; l < lay.n_layers; ++l) {
        if (lay.bytes[(size_t) l] == 0) continue;
        const auto& f = lay.fmt[(size_t) l];
        ex << l << " up " << lay.gguf_off[(size_t) (3 * l + 1)] << ' ' << lay.gguf_file[(size_t) (3 * l + 1)] << ' ' << (f.down_off - f.up_off) << '\n';
        ex << l << " down " << lay.gguf_off[(size_t) (3 * l + 2)] << ' ' << lay.gguf_file[(size_t) (3 * l + 2)] << ' '
           << (lay.bytes[(size_t) l] - f.down_off) << '\n';
    }
    return (bool) ex;
}

bool write_neutral_profile(const std::string& path, bool mtp, std::string& err) {
    const int rows = kLayers + (mtp ? 1 : 0);
    std::vector<int> moe;
    for (int l = 0; l < kLayers; ++l)
        if (has_moe(l)) moe.push_back(l);
    if (mtp) moe.push_back(kLayers);
    std::vector<std::pair<int32_t, int32_t>> ranked;
    ranked.reserve(moe.size() * (size_t) kExperts);
    for (int e = 0; e < kExperts; ++e)
        for (int l : moe) ranked.push_back({l, e});
    // STRP v1, written by the engine's own writer (src/core/expert_cache.cpp, tools/make_profile.py's format)
    return strata::core::write_expert_profile(path, rows, kExperts, ranked, err);
}

}  // namespace strata::nano
