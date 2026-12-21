// tools/vision/own/pixtral_gpu.cu - see pixtral_gpu.h.  Compiled as HIP only (STRATA_VIT_HIP).
#include "pixtral_gpu.h"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata_vit {

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

__device__ float block_reduce(float v, bool is_max) {   // over the block's threads (blockDim.x a multiple of 32, at most 1024)
    __shared__ float red[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int o = 16; o > 0; o >>= 1) { const float w = __shfl_xor(v, o, 32); v = is_max ? fmaxf(v, w) : v + w; }
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    v = lane < nw ? red[lane] : (is_max ? -1e30f : 0.0f);
    for (int o = 16; o > 0; o >>= 1) { const float w = __shfl_xor(v, o, 32); v = is_max ? fmaxf(v, w) : v + w; }
    __syncthreads();
    return v;
}

// RMS norm of each row times w (`out` may be `x`)
__global__ void k_rmsnorm(const float* x, const float* __restrict__ w, float* out, int D, float eps) {
    const float* r = x + (size_t) blockIdx.x * D;
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += r[i] * r[i];
    s = block_reduce(s, false);
    const float inv = 1.0f / sqrtf(s / (float) D + eps);
    float* o = out + (size_t) blockIdx.x * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) o[i] = r[i] * inv * w[i];
}

// rows [..][heads * hd] -> rows `at`.. of [heads][n][hd]; with `rc` the 2-D rotary position of token row0 + row (cos / sin per pair, [N][hd / 2])
__global__ void k_split_heads(const float* __restrict__ in, float* __restrict__ out, int n, int at, int heads, int hd,
                              const float* __restrict__ rc, const float* __restrict__ rs, int row0) {
    const int t = blockIdx.x, half = hd / 2;
    for (int i = threadIdx.x; i < heads * half; i += blockDim.x) {
        const int h = i / half, p = i % half;
        const float* v = in + ((size_t) t * heads + h) * hd + 2 * p;
        float a = v[0], b = v[1];
        if (rc != nullptr) {
            const float c = rc[(size_t) (row0 + t) * half + p], s = rs[(size_t) (row0 + t) * half + p];
            const float x = a * c - b * s, y = a * s + b * c;
            a = x; b = y;
        }
        float* o = out + ((size_t) h * n + at + t) * hd + 2 * p;
        o[0] = a; o[1] = b;
    }
}
__global__ void k_join_heads(const float* __restrict__ in, float* __restrict__ out, int n, int heads, int hd) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < heads * hd; i += blockDim.x) {
        const int h = i / hd, j = i % hd;
        out[(size_t) t * heads * hd + i] = in[((size_t) h * n + t) * hd + j];
    }
}
__global__ void k_softmax(float* __restrict__ s, int N, float scale) {
    float* r = s + (size_t) blockIdx.x * N;
    float mx = -1e30f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) { r[j] *= scale; mx = fmaxf(mx, r[j]); }
    mx = block_reduce(mx, true);
    float e = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) { r[j] = expf(r[j] - mx); e += r[j]; }
    e = 1.0f / fmaxf(block_reduce(e, false), 1e-12f);
    for (int j = threadIdx.x; j < N; j += blockDim.x) r[j] *= e;
}
__global__ void k_add(float* __restrict__ x, const float* __restrict__ y, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) x[i] += y[i];
}
__global__ void k_silu_gate(float* __restrict__ gate, const float* __restrict__ up, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}
__global__ void k_gelu(float* x, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}
__global__ void k_bf16_to_f32(const uint16_t* __restrict__ x, float* __restrict__ y, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) y[i] = __uint_as_float((uint32_t) x[i] << 16);
}
// the merger's input: token (my, mx) = for each channel c the sm x sm patches' values, [c][dy][dx]
__global__ void k_merge_cat(const float* __restrict__ x, float* __restrict__ out, int nw, int mw, int H, int sm) {
    const int m = blockIdx.x, my = m / mw, mx = m % mw, in = sm * sm * H;
    for (int i = threadIdx.x; i < in; i += blockDim.x) {
        const int c = i / (sm * sm), k = i % (sm * sm), dy = k / sm, dx = k % sm;
        out[(size_t) m * in + i] = x[((size_t) (my * sm + dy) * nw + (mx * sm + dx)) * H + c];
    }
}

struct File {   // positioned reads of whole 4 KiB pages; unbuffered on Windows unless STRATA_VISION_BUFFERED=1 (the file then stays out of the
                // Windows file cache, where it would push out the text engine's expert files)
#if defined(_WIN32)
    HANDLE h = INVALID_HANDLE_VALUE;
    ~File() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
    bool open(const std::string& p, bool buffered) {
        const int n = MultiByteToWideChar(CP_UTF8, 0, p.c_str(), -1, nullptr, 0);
        std::wstring w((size_t) std::max(n, 1), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, p.c_str(), -1, &w[0], n);
        h = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, buffered ? FILE_FLAG_SEQUENTIAL_SCAN : FILE_FLAG_NO_BUFFERING, nullptr);
        return h != INVALID_HANDLE_VALUE;
    }
    size_t read(uint64_t pos, void* dst, size_t n) {   // the bytes read (fewer at the file's end)
        OVERLAPPED o{};
        o.Offset = (DWORD) pos;
        o.OffsetHigh = (DWORD) (pos >> 32);
        DWORD got = 0;
        return ReadFile(h, dst, (DWORD) n, &got, &o) ? (size_t) got : 0;
    }
#else
    std::FILE* f = nullptr;
    ~File() { if (f) std::fclose(f); }
    bool open(const std::string& p, bool) { return (f = std::fopen(p.c_str(), "rb")) != nullptr; }
    size_t read(uint64_t pos, void* dst, size_t n) { return fseeko(f, (off_t) pos, SEEK_SET) == 0 ? std::fread(dst, 1, n, f) : 0; }
#endif
};

constexpr const char* kBlockTensors[7] = {"attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down"};
constexpr size_t kPage = 4096, kStage = 8u << 20;
constexpr int kStages = 4;      // 32 MiB of pinned staging, for the time of one picture

// The blocks' weights, file -> pinned staging -> one of two device slots, on a thread of its own.  Block kLast is mm.1 and mm.2.
struct Streamer {
    const Gguf* gg = nullptr;
    std::vector<std::vector<const GgufTensorInfo*>> groups;
    uint8_t* slot[2] = {};
    uint8_t* stage = nullptr;
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    int ready = 0, freed = 0;    // blocks on the card so far; blocks the compute side is done with
    bool stop = false;
    std::string err;
    double ms_read = 0, ms_upload = 0;
    int ahead = 2;               // blocks on the card at once; 1 with STRATA_VISION_SERIAL=1: read, upload and compute one after another, to time each

    static size_t offset(const std::vector<const GgufTensorInfo*>& g, int k) {
        size_t o = 0;
        for (int i = 0; i < k; ++i) o += (size_t) (g[(size_t) i]->nbytes + 255) / 256 * 256;
        return o;
    }
    void run() {
        File f;
        const char* b = std::getenv("STRATA_VISION_BUFFERED");
        std::string e;
        hipStream_t st = nullptr;
        hipEvent_t ev[kStages] = {};
        bool used[kStages] = {};
        if (hipSetDevice(0) != hipSuccess || hipStreamCreate(&st) != hipSuccess) e = "no stream for the weights";
        for (auto& x : ev) if (e.empty() && hipEventCreate(&x) != hipSuccess) e = "no event for the weights";
        if (e.empty() && !f.open(gg->path(), b != nullptr && b[0] == '1')) e = "cannot open " + gg->path();
        int si = 0;
        for (int g = 0; e.empty() && g < (int) groups.size(); ++g) {
            {
                std::unique_lock<std::mutex> l(mu);
                cv.wait(l, [&] { return stop || g < freed + ahead; });
                if (stop) break;
            }
            for (int k = 0; e.empty() && k < (int) groups[(size_t) g].size(); ++k) {
                const GgufTensorInfo& t = *groups[(size_t) g][(size_t) k];
                uint8_t* dst = slot[g & 1] + offset(groups[(size_t) g], k);
                uint64_t pos = gg->data_offset() + t.offset;
                const uint64_t end = pos + t.nbytes;
                while (pos < end) {
                    Clock::time_point c = Clock::now();
                    if (used[si] && hipEventSynchronize(ev[si]) != hipSuccess) { e = "a weight copy failed"; break; }
                    ms_upload += ms_since(c);
                    const uint64_t a = pos / kPage * kPage;
                    const size_t want = (size_t) std::min<uint64_t>(kStage, (end - a + kPage - 1) / kPage * kPage);
                    uint8_t* s = stage + (size_t) si * kStage;
                    c = Clock::now();
                    const size_t got = f.read(a, s, want);
                    ms_read += ms_since(c);
                    const uint64_t to = std::min<uint64_t>(end, a + got);
                    if (to <= pos) { e = "the projector file could not be read"; break; }
                    if (hipMemcpyAsync(dst, s + (pos - a), (size_t) (to - pos), hipMemcpyHostToDevice, st) != hipSuccess ||
                        hipEventRecord(ev[si], st) != hipSuccess) { e = "a weight copy failed"; break; }
                    used[si] = true;
                    dst += to - pos;
                    pos = to;
                    si = (si + 1) % kStages;
                }
            }
            const Clock::time_point c = Clock::now();
            if (e.empty() && hipStreamSynchronize(st) != hipSuccess) e = "a weight copy failed";
            ms_upload += ms_since(c);
            { std::lock_guard<std::mutex> l(mu); if (e.empty()) ready = g + 1; }
            cv.notify_all();
        }
        if (st) hipStreamSynchronize(st);
        for (auto& x : ev) if (x) hipEventDestroy(x);
        if (st) hipStreamDestroy(st);
        { std::lock_guard<std::mutex> l(mu); err = e; if (!e.empty()) stop = true; }
        cv.notify_all();
    }
    bool wait_ready(int g, std::string& e) {
        std::unique_lock<std::mutex> l(mu);
        cv.wait(l, [&] { return stop || ready > g; });
        if (ready > g) return true;
        e = err.empty() ? "the weights stopped" : err;
        return false;
    }
    void release(int g) { { std::lock_guard<std::mutex> l(mu); freed = g + 1; } cv.notify_all(); }
    void end() {
        { std::lock_guard<std::mutex> l(mu); stop = true; }
        cv.notify_all();
        if (th.joinable()) th.join();
    }
};

struct Memory {   // the picture's device memory, all of it freed on return
    std::vector<void*> dev;
    void* host = nullptr;
    size_t bytes = 0;
    ~Memory() { for (void* p : dev) hipFree(p); if (host) hipHostFree(host); }
    template <class T> T* get(size_t n, std::string& err) {
        void* p = nullptr;
        if (!err.empty()) return nullptr;
        if (hipMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)) != hipSuccess) {
            err = "out of GPU memory: " + std::to_string((bytes + n * sizeof(T)) >> 20) + " MiB needed so far for the picture";
            return nullptr;
        }
        dev.push_back(p);
        bytes += n * sizeof(T);
        return (T*) p;
    }
};

struct Blas {
    hipblasHandle_t h = nullptr;
    ~Blas() { if (h) hipblasDestroy(h); }
};

bool shape(const Gguf& gg, const std::string& name, int64_t in, int64_t out, uint32_t type, const GgufTensorInfo*& t, std::string& err) {
    t = gg.tensor(name);
    if (!t || t->nelem() != in * out || t->ne[0] != in || t->type != type) {
        err = "the Pixtral projector's tensor " + name + " is missing or not " + std::to_string(in) + " x " + std::to_string(out) + " in " +
              (type == GT_BF16 ? "BF16" : "F32");
        return false;
    }
    return true;
}

// Upstream's preparation: the longest side at most `side`, both rounded up to `unit`, bicubic (a = -0.75, half-pixel centres), unclipped, normalised.
struct Tap { int p[4]; float w[4]; };
std::vector<Tap> taps(int n, int m) {
    std::vector<Tap> t((size_t) m);
    constexpr float A = -0.75f;
    for (int i = 0; i < m; ++i) {
        const double z = (i + 0.5) * ((double) n / m) - 0.5;
        const int b0 = (int) std::floor(z);
        const float x = (float) (z - b0), y = 1.0f - x;
        for (int j = 0; j < 4; ++j) t[(size_t) i].p[j] = std::clamp(b0 + j - 1, 0, n - 1);
        float* w = t[(size_t) i].w;
        w[0] = A * x * y * y;
        w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
        w[2] = ((A + 2) * y - (A + 3)) * y * y + 1;
        w[3] = 1 - w[0] - w[1] - w[2];
    }
    return t;
}

}  // namespace

bool gguf_is_pixtral(const Gguf& gg) {
    std::string p;
    return gg.get_str("clip.projector_type", p) && p == "pixtral";
}

bool PixtralGpu::open(const Gguf& gg, std::string& err) {
    gg_ = &gg;
    auto u = [&](const char* k, int& v) {
        uint32_t x = 0;
        if (!gg.get_u32(k, x) || x == 0 || x > (1u << 20)) { err = std::string("the Pixtral projector has no usable ") + k; return false; }
        v = (int) x;
        return true;
    };
    if (!u("clip.vision.embedding_length", H_) || !u("clip.vision.feed_forward_length", F_) || !u("clip.vision.block_count", layers_) ||
        !u("clip.vision.attention.head_count", heads_) || !u("clip.vision.patch_size", patch_) || !u("clip.vision.projection_dim", out_) ||
        !u("clip.vision.spatial_merge_size", merge_) || !u("clip.vision.image_size", max_side_)) return false;
    uint32_t p = 0;
    if (gg.get_u32("clip.vision.preproc_image_size", p) && p > 0) max_side_ = (int) p;
    gg.get_f32("clip.vision.attention.layer_norm_epsilon", eps_);
    gg.get_f32("clip.rope.freq_base", base_);
    std::vector<float> m, s;
    if (!gg.get_f32_array("clip.vision.image_mean", m) || !gg.get_f32_array("clip.vision.image_std", s) || m.size() != 3 || s.size() != 3) {
        err = "the Pixtral projector has no image mean / std";
        return false;
    }
    for (int i = 0; i < 3; ++i) { mean_[i] = m[(size_t) i]; std_[i] = s[(size_t) i]; }
    if (H_ % heads_ != 0 || (H_ / heads_) % 4 != 0) { err = "the Pixtral projector's width does not fit its heads"; return false; }
    hd_ = H_ / heads_;
    const GgufTensorInfo* t = nullptr;
    for (int i = 0; i < layers_; ++i)
        for (int k = 0; k < 7; ++k)
            if (!shape(gg, "v.blk." + std::to_string(i) + "." + kBlockTensors[k] + ".weight", k == 6 ? F_ : H_, k == 4 || k == 5 ? F_ : H_, GT_BF16, t, err)) return false;
    return shape(gg, "mm.1.weight", H_, out_, GT_BF16, t, err) && shape(gg, "mm.2.weight", out_, out_, GT_BF16, t, err) &&
           shape(gg, "mm.patch_merger.weight", (int64_t) merge_ * merge_ * H_, H_, GT_F32, t, err) && shape(gg, "v.token_embd.img_break", out_, 1, GT_F32, t, err);
}

bool PixtralGpu::encode(const ImageU8& src, int max_tokens, std::vector<float>& rows, int& n, int& nx, int& ny, PixtralTimes& tm, std::string& err) {
    tm = {};
    err.clear();
    const Clock::time_point t0 = Clock::now();
    if (src.w <= 0 || src.h <= 0) { err = "the picture is empty"; return false; }
    const Gguf& gg = *gg_;
    const int unit = patch_ * merge_, H = H_, F = F_, hd = hd_;
    double ratio = std::max(1.0, (double) std::max(src.w, src.h) / (double) max_side_);
    auto align_up = [&](int v) { return (std::max(1, (int) std::nearbyint((double) v / ratio)) + unit - 1) / unit * unit; };
    int W = align_up(src.w), Hh = align_up(src.h);
    while (max_tokens > 0 && (int64_t) (W / unit + 1) * (Hh / unit) - 1 > max_tokens && (W > unit || Hh > unit)) { ratio *= 1.02; W = align_up(src.w); Hh = align_up(src.h); }

    // the patches [N][3 * p * p], in the patch convolution's order [c][y][x]
    const int P = patch_, nh = Hh / P, nw = W / P, N = nh * nw, pe = 3 * P * P;
    std::vector<float> patches((size_t) N * pe);
    {
        const std::vector<Tap> TX = taps(src.w, W), TY = taps(src.h, Hh);
        const int nt = (int) std::max(1u, std::min(8u, std::thread::hardware_concurrency() / 2));
        std::atomic<int> next{0};
        auto work = [&] {
            for (int py; (py = next.fetch_add(1)) < nh;)
                for (int y = py * P; y < (py + 1) * P; ++y)
                    for (int x = 0; x < W; ++x) {
                        const Tap &ty = TY[(size_t) y], &tx = TX[(size_t) x];
                        float* d = patches.data() + (size_t) (py * nw + x / P) * pe + (size_t) (y - py * P) * P + x % P;
                        for (int c = 0; c < 3; ++c) {
                            float v = 0.0f;
                            for (int j = 0; j < 4; ++j)
                                for (int i = 0; i < 4; ++i)
                                    v += (float) src.rgb[((size_t) ty.p[j] * src.w + tx.p[i]) * 3 + c] * (tx.w[i] * ty.w[j]);
                            d[(size_t) c * P * P] = (v / 255.0f - mean_[c]) / std_[c];
                        }
                    }
        };
        std::vector<std::thread> team;
        for (int i = 1; i < nt; ++i) team.emplace_back(work);
        work();
        for (auto& x : team) x.join();
    }
    // the rotary table, one angle per pair: the first half of a head turns with the patch row, the second with its column
    const int half = hd / 2, qtr = half / 2;
    std::vector<float> rc((size_t) N * half), rs((size_t) N * half);
    for (int t = 0; t < N; ++t)
        for (int i = 0; i < qtr; ++i) {
            const float th = (float) (t / nw) * (1.0f / std::pow(base_, (4.0f * i) / (float) hd));
            const float tw = (float) (t % nw) * (1.0f / std::pow(base_, (4.0f * i + 2.0f) / (float) hd));
            rc[(size_t) t * half + i] = std::cos(th); rs[(size_t) t * half + i] = std::sin(th);
            rc[(size_t) t * half + qtr + i] = std::cos(tw); rs[(size_t) t * half + qtr + i] = std::sin(tw);
        }
    // the small float32 tensors
    std::vector<float> small;      // pre_ln, input_norm, then ln1 / ln2 of each block
    auto load = [&](const std::string& name, size_t want, std::vector<float>& v, bool append) {
        const GgufTensorInfo* t = gg.tensor(name);
        if (!t || (size_t) t->nelem() != want) { err = "the Pixtral projector's tensor " + name + " is missing or has another size"; return false; }
        const size_t at = append ? v.size() : 0;
        v.resize(at + want);
        return gg.read_f32(*t, v.data() + at, err);
    };
    std::vector<float> w_patch, w_merge, brk;
    if (!load("v.pre_ln.weight", (size_t) H, small, true) || !load("mm.input_norm.weight", (size_t) H, small, true)) return false;
    for (int i = 0; i < layers_; ++i)
        if (!load("v.blk." + std::to_string(i) + ".ln1.weight", (size_t) H, small, true) || !load("v.blk." + std::to_string(i) + ".ln2.weight", (size_t) H, small, true)) return false;
    const int sm = merge_, mh = nh / sm, mw = nw / sm, M = mh * mw, cat = sm * sm * H;
    if (!load("v.patch_embd.weight", (size_t) H * pe, w_patch, false) || !load("mm.patch_merger.weight", (size_t) H * cat, w_merge, false) ||
        !load("v.token_embd.img_break", (size_t) out_, brk, false)) return false;
    tm.prepare = ms_since(t0);

    // ---- the card
    if (hipSetDevice(0) != hipSuccess) { err = "no GPU"; return false; }
    Memory mem;
    Streamer w;
    w.gg = &gg;
    if (const char* v = std::getenv("STRATA_VISION_SERIAL"); v != nullptr && v[0] == '1') w.ahead = 1;
    for (int i = 0; i < layers_; ++i) {
        std::vector<const GgufTensorInfo*> g;
        for (const char* k : kBlockTensors) g.push_back(gg.tensor("v.blk." + std::to_string(i) + "." + k + ".weight"));
        w.groups.push_back(g);
    }
    w.groups.push_back({gg.tensor("mm.1.weight"), gg.tensor("mm.2.weight")});
    size_t slot_bytes = 0;
    for (const auto& g : w.groups) slot_bytes = std::max(slot_bytes, Streamer::offset(g, (int) g.size()));
    const int Q = std::min(N, 1024), FT = std::min(N, 1024);     // rows of an attention tile, of a feed-forward tile
    const size_t NH = (size_t) N * H;
    w.slot[0] = mem.get<uint8_t>(slot_bytes, err);
    w.slot[1] = mem.get<uint8_t>(slot_bytes, err);
    float* x = mem.get<float>(NH, err);
    float* hn = mem.get<float>(NH, err);
    float* wf = mem.get<float>((size_t) std::max(H * F, out_ * out_), err);   // the weight of the product that runs, float32
    float* kh = mem.get<float>(NH, err);
    float* vh = mem.get<float>(NH, err);
    float* qh = mem.get<float>((size_t) Q * H, err);
    float* oh = mem.get<float>((size_t) Q * H, err);
    float* sc = mem.get<float>((size_t) Q * N, err);
    float* gate = mem.get<float>((size_t) FT * F, err);
    float* up = mem.get<float>((size_t) FT * F, err);
    float* d_small = mem.get<float>(small.size(), err);
    float* d_rc = mem.get<float>(rc.size(), err);
    float* d_rs = mem.get<float>(rs.size(), err);
    if (!err.empty()) return false;
    if (hipHostMalloc(&mem.host, (size_t) kStages * kStage, hipHostMallocDefault) != hipSuccess) { err = "no staging memory for the weights"; return false; }
    w.stage = (uint8_t*) mem.host;
    Blas blas;
    if (hipblasCreate(&blas.h) != HIPBLAS_STATUS_SUCCESS) { err = "hipBLAS did not start"; return false; }
    hipStream_t st = nullptr;                                      // (the device's default stream, as hipBLAS's handle uses)
    auto put = [&](void* d, const std::vector<float>& v) { if (err.empty() && hipMemcpy(d, v.data(), v.size() * 4, hipMemcpyHostToDevice) != hipSuccess) err = "an upload failed"; };
    put(d_small, small); put(d_rc, rc); put(d_rs, rs);
    // y [n][o] = x [n][i] * W [o][i]^T, all of it float32
    auto product = [&](const float* W_, const float* in, float* o_, int n_, int in_d, int out_d) {
        const float one = 1.0f, zero = 0.0f;
        const hipDataType ty = HIP_R_32F;
        if (err.empty() && hipblasGemmEx(blas.h, HIPBLAS_OP_T, HIPBLAS_OP_N, out_d, n_, in_d, &one, W_, ty, in_d, in, ty, in_d, &zero, o_, ty, out_d,
                                         HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) err = "a matrix product failed on the card";
    };
    const int TB = 256;
    auto grid = [&](size_t e) { return (int) std::min<size_t>((e + TB - 1) / TB, 1u << 16); };
    auto widen = [&](const uint8_t* w16, size_t e) { k_bf16_to_f32<<<grid(e), TB, 0, st>>>((const uint16_t*) w16, wf, e); return (const float*) wf; };
    {   // the patches in (upstream sums in double)
        float* d_p = mem.get<float>(patches.size(), err);
        float* d_wp = mem.get<float>(w_patch.size(), err);
        if (!err.empty()) return false;
        put(d_p, patches); put(d_wp, w_patch);
        product(d_wp, d_p, x, N, pe, H);
        k_rmsnorm<<<N, TB, 0, st>>>(x, d_small, x, H, eps_);
        hipDeviceSynchronize();
        hipFree(d_p); hipFree(d_wp);
        mem.dev.resize(mem.dev.size() - 2);
    }
    if (!err.empty()) return false;
    w.th = std::thread([&w] { w.run(); });
    const float inv = 1.0f / std::sqrt((float) hd);
    for (int bi = 0; bi < layers_ && err.empty(); ++bi) {
        Clock::time_point c = Clock::now();
        if (!w.wait_ready(bi, err)) break;
        tm.wait += ms_since(c);
        const uint8_t* s = w.slot[bi & 1];
        const auto& g = w.groups[(size_t) bi];
        auto W_ = [&](int k) { return widen(s + Streamer::offset(g, k), (size_t) g[(size_t) k]->nelem()); };
        k_rmsnorm<<<N, TB, 0, st>>>(x, d_small + (size_t) (2 + 2 * bi) * H, hn, H, eps_);
        for (int k = 1; k <= 2; ++k) {                             // the keys (turned), then the values
            const float* wk = W_(k);
            for (int a = 0; a < N; a += Q) {
                const int q = std::min(Q, N - a);
                product(wk, hn + (size_t) a * H, up, q, H, H);
                if (k == 1) k_split_heads<<<q, TB, 0, st>>>(up, kh, N, a, heads_, hd, d_rc, d_rs, a);
                else k_split_heads<<<q, TB, 0, st>>>(up, vh, N, a, heads_, hd, nullptr, nullptr, 0);
            }
        }
        for (int a = 0; a < N && err.empty(); a += Q) {
            const int q = std::min(Q, N - a);
            product(W_(0), hn + (size_t) a * H, up, q, H, H);
            k_split_heads<<<q, TB, 0, st>>>(up, qh, q, 0, heads_, hd, d_rc, d_rs, a);
            for (int h = 0; h < heads_ && err.empty(); ++h) {
                const float one = 1.0f, zero = 0.0f;
                product(kh + (size_t) h * N * hd, qh + (size_t) h * q * hd, sc, q, hd, N);     // [q][N]
                k_softmax<<<q, TB, 0, st>>>(sc, N, inv);
                if (err.empty() && hipblasGemmEx(blas.h, HIPBLAS_OP_N, HIPBLAS_OP_N, hd, q, N, &one, vh + (size_t) h * N * hd, HIP_R_32F, hd, sc, HIP_R_32F, N, &zero,
                                                 oh + (size_t) h * q * hd, HIP_R_32F, hd, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS)
                    err = "a matrix product failed on the card";
            }
            // (gate / up are free here: the tile's joined heads and its output)
            k_join_heads<<<q, TB, 0, st>>>(oh, gate, q, heads_, hd);
            product(W_(3), gate, up, q, H, H);
            k_add<<<grid((size_t) q * H), TB, 0, st>>>(x + (size_t) a * H, up, (size_t) q * H);
        }
        k_rmsnorm<<<N, TB, 0, st>>>(x, d_small + (size_t) (3 + 2 * bi) * H, hn, H, eps_);
        for (int a = 0; a < N && err.empty(); a += FT) {
            const int q = std::min(FT, N - a);
            product(W_(4), hn + (size_t) a * H, gate, q, H, F);
            product(W_(5), hn + (size_t) a * H, up, q, H, F);
            k_silu_gate<<<grid((size_t) q * F), TB, 0, st>>>(gate, up, (size_t) q * F);
            product(W_(6), gate, up, q, F, H);
            k_add<<<grid((size_t) q * H), TB, 0, st>>>(x + (size_t) a * H, up, (size_t) q * H);
        }
        if (hipDeviceSynchronize() != hipSuccess && err.empty()) err = "the card failed";
        w.release(bi);
    }
    if (err.empty()) {
        k_rmsnorm<<<N, TB, 0, st>>>(x, d_small + H, x, H, eps_);
        // the merger's input is as large as x: kh holds it, vh the merged rows
        k_merge_cat<<<M, TB, 0, st>>>(x, kh, nw, mw, H, sm);
        float* d_wm = mem.get<float>(w_merge.size(), err);
        if (d_wm) put(d_wm, w_merge);
        product(d_wm, kh, vh, M, cat, H);
        const Clock::time_point c = Clock::now();
        std::string e;
        if (err.empty() && !w.wait_ready(layers_, e)) err = e;
        tm.wait += ms_since(c);
    }
    std::vector<float> out;
    if (err.empty()) {
        const auto& g = w.groups[(size_t) layers_];
        const uint8_t* s = w.slot[layers_ & 1];
        float *p1 = x, *p2 = hn;                                   // (M x out_ floats fit x and hn: N = 4 M rows of H)
        product(widen(s, (size_t) g[0]->nelem()), vh, p1, M, H, out_);
        k_gelu<<<grid((size_t) M * out_), TB, 0, st>>>(p1, (size_t) M * out_);
        product(widen(s + Streamer::offset(g, 1), (size_t) g[1]->nelem()), p1, p2, M, out_, out_);
        out.resize((size_t) M * out_);
        if (hipDeviceSynchronize() != hipSuccess || hipMemcpy(out.data(), p2, out.size() * 4, hipMemcpyDeviceToHost) != hipSuccess) err = "the card failed";
    }
    w.end();
    tm.read = w.ms_read;
    tm.upload = w.ms_upload;
    tm.peak_mib = (double) mem.bytes / 1048576.0;
    if (!err.empty()) return false;

    // the rows, a break row between two of them (rounded to bf16, as upstream)
    nx = mw; ny = mh; n = M + mh - 1;
    rows.resize((size_t) n * out_);
    float* d = rows.data();
    bool finite = true;
    auto bf16 = [](float v) {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        return gguf_bf16_to_f32((uint16_t) (u >> 16));
    };
    for (int y = 0; y < mh; ++y) {
        for (int64_t i = 0; i < (int64_t) mw * out_; ++i) { const float v = out[(size_t) y * mw * out_ + (size_t) i]; finite = finite && std::isfinite(v); *d++ = bf16(v); }
        if (y + 1 < mh)
            for (int i = 0; i < out_; ++i) *d++ = bf16(brk[(size_t) i]);
    }
    if (!finite) { err = "the picture reader's output is not finite"; return false; }
    tm.total = ms_since(t0);
    tm.compute = tm.total - tm.prepare - tm.wait;
    return true;
}

}  // namespace strata_vit
