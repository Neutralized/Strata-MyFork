// src/kernels/kv_stream_parity.cpp - KV streaming (kv_stream.hpp) against a fully resident pool (GPU, no model).
//
// Decodes a synthetic sequence twice: into a fully resident pool with the identity page table, and into a streamed
// layer (host copy + a small VRAM slot pool that must evict constantly). Every few cells a batch of 1-8 queries
// with selections shaped like the indexer's (whole 4-cell blocks, a partial threshold block, the tail block, half of
// them recent) is attended in both; `kv_stream_resolve` runs before the streamed attention. Checks:
//   1. the attention outputs are BITWISE equal (the streamed readers see exactly the resident values);
//   2. the residency map is consistent after every call (slot_block and page_table invert each other);
//   3. no call overflowed, and the hit/miss counters add up;
//   4. a ring (the MTP drafter's layout) restored from the host copy reads the same values as the resident pool.
// Then the prompt path's short batched reads (prefill.cpp, kv_resolve: the append through a pool of the chunk's own blocks, the rows attending
// in groups through the slots) against the staged history, for FP16 and INT8, and the selection with a shorter score table.
// INT8, FP16, Q4_0 (PR #21) and hybrid K8V4 pools; K8V4's appends are the engine's folded calls (layer.cpp), its host
// copy written through kv_hybrid_k_half / kv_hybrid_v_half.
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

namespace k = strata::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
std::vector<void*> g_dev, g_host;   // every allocation, in order
void free_to(size_t dev, size_t host) {   // gives back those made since the marks
    ck(cudaDeviceSynchronize(), "free");
    while (g_dev.size() > dev) { ck(cudaFree(g_dev.back()), "free"); g_dev.pop_back(); }
    while (g_host.size() > host) { ck(cudaFreeHost(g_host.back()), "free host"); g_host.pop_back(); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    g_dev.push_back(p);
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}
template <typename T> T* halloc(size_t n) {   // pinned, mapped; returns the device pointer
    void* h = nullptr;
    void* d = nullptr;
    ck(cudaHostAlloc(&h, n * sizeof(T) + 64, cudaHostAllocMapped), "hostalloc");
    g_host.push_back(h);
    std::memset(h, 0, n * sizeof(T) + 64);
    ck(cudaHostGetDevicePointer(&d, h, 0), "devptr");
    return (T*) d;
}

struct Pools {   // one K/V pool set of `pages` pages
    k::KvHostPools p;   // reused as a plain pointer bundle
    void alloc(int64_t pages, const k::QsaShapes& s, int fmt, bool host) {
        const size_t rows = (size_t) pages * s.n_head_kv * s.page_size;
        if (fmt == k::kKvHybrid) {
            const size_t b = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
            p.k_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.k_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
            p.v_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
        } else if (fmt == k::kKvQ4) {
            const size_t b = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
            p.k_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
            p.v_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
        } else if (fmt == k::kKvInt8) {
            p.k_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.v_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.k_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
            p.v_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
        } else {
            p.k_pool = host ? halloc<uint16_t>(rows * s.head_dim) : dalloc<uint16_t>(rows * s.head_dim);
            p.v_pool = host ? halloc<uint16_t>(rows * s.head_dim) : dalloc<uint16_t>(rows * s.head_dim);
        }
    }
    k::QsaAttnPools attn(const int32_t* table) const {
        k::QsaAttnPools a;
        a.k_pool = p.k_pool; a.v_pool = p.v_pool; a.k_q = p.k_q; a.v_q = p.v_q; a.k_scale = p.k_scale;
        a.v_scale = p.v_scale; a.k_q4 = p.k_q4; a.v_q4 = p.v_q4; a.page_table = table;
        return a;
    }
};

void append(const Pools& pl, const int32_t* table, const int32_t* step, const float* kc, const float* vc,
            const k::QsaShapes& s, int fmt, const k::KvHostPools* host) {
    if (fmt == k::kKvHybrid) {   // exactly as qsa_layer: each half folded onto its own pool, host copy by halves
        const k::KvHostPools hk = host ? k::kv_hybrid_k_half(*host) : k::KvHostPools{},
                             hv = host ? k::kv_hybrid_v_half(*host) : k::KvHostPools{};
        k::kv_append_q8_step(pl.p.k_q, pl.p.k_q, pl.p.k_scale, pl.p.k_scale, table, step, kc, kc, s, nullptr,
                             host ? &hk : nullptr);
        k::kv_append_q4_step(pl.p.v_q4, pl.p.v_q4, table, step, vc, vc, s, nullptr, host ? &hv : nullptr);
    } else if (fmt == k::kKvQ4) k::kv_append_q4_step(pl.p.k_q4, pl.p.v_q4, table, step, kc, vc, s, nullptr, host);
    else if (fmt == k::kKvInt8) k::kv_append_q8_step(pl.p.k_q, pl.p.v_q, pl.p.k_scale, pl.p.v_scale, table, step, kc, vc, s, nullptr, host);
    else k::kv_append_step(pl.p.k_pool, pl.p.v_pool, table, step, kc, vc, s, nullptr, host);
}

// A selection like qsa_block_topk's: ascending cells, whole blocks, the tail block's cells, and one partial block.
std::vector<int32_t> selection(int64_t n_kv, int64_t width, std::mt19937& rng) {
    std::vector<int32_t> ids;
    if (n_kv <= width) {
        for (int64_t c = 0; c < n_kv; ++c) ids.push_back((int32_t) c);
        return ids;
    }
    const int64_t n_bid = n_kv / 4, tail = n_kv - n_bid * 4;
    std::set<int64_t> blocks;
    const int64_t want_full = (width - tail) / 4, part = (width - tail) % 4;
    std::uniform_int_distribution<int64_t> any(0, n_bid - 1), recent(std::max<int64_t>(0, n_bid - 2048), n_bid - 1);
    while ((int64_t) blocks.size() < want_full + (part ? 1 : 0)) blocks.insert(rng() % 2 ? recent(rng) : any(rng));
    int64_t partial_block = part ? *std::next(blocks.begin(), (long) (rng() % blocks.size())) : -1;
    for (int64_t b : blocks) {
        const int64_t take = b == partial_block ? part : 4;
        for (int64_t i = 0; i < take; ++i) ids.push_back((int32_t) (b * 4 + i));
    }
    for (int64_t c = n_bid * 4; c < n_kv; ++c) ids.push_back((int32_t) c);
    std::sort(ids.begin(), ids.end());
    return ids;
}

bool run(int fmt) {
    const char* name = fmt == k::kKvHybrid ? "k8v4" : fmt == k::kKvQ4 ? "q4_0" : fmt == k::kKvInt8 ? "int8" : "fp16";
    k::QsaShapes s = k::qsa_real_shapes();
    const int64_t N = 40000, n_blocks = (N + 3) / 4, n_slots = 8 * 516 + 700;   // must evict: slots < blocks
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 8;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    std::mt19937 rng(7 + 4 * fmt);
    std::normal_distribution<float> nd(0.f, 1.f);

    Pools ref, slots, host;
    ref.alloc(n_blocks, s, fmt, false);
    slots.alloc(n_slots, s, fmt, false);
    host.alloc(n_blocks, s, fmt, true);
    int32_t* ident = dalloc<int32_t>(n_blocks);
    {
        std::vector<int32_t> t(n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), n_blocks * 4, cudaMemcpyHostToDevice), "ident");
    }
    k::KvStreamMap m;
    m.page_table = dalloc<int32_t>(n_blocks);
    m.slot_block = dalloc<int32_t>(n_slots); m.slot_stamp = dalloc<int32_t>(n_slots); m.slot_ref = dalloc<int32_t>(n_slots);
    m.miss_block = dalloc<int32_t>(n_slots); m.miss_slot = dalloc<int32_t>(n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks; m.n_slots = n_slots;
    k::kv_stream_reset(m, nullptr);

    float* kc = dalloc<float>(H * D);
    float* vc = dalloc<float>(H * D);
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>(NQ * k::kStepCount);
    int32_t* ids = dalloc<int32_t>(NQ * cap);
    float* q = dalloc<float>(NQ * NH * D);
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>(NQ * scr);
    float* out_ref = dalloc<float>(NQ * NH * D);
    float* out_str = dalloc<float>(NQ * NH * D);
    std::vector<float> hk(H * D), hv(H * D), hq(NQ * NH * D), a((size_t) NQ * NH * D), b2((size_t) NQ * NH * D);
    std::vector<int32_t> pt(n_blocks), sb(n_slots);

    int batches = 0, bad = 0;
    for (int64_t pos = 0; pos < N; ++pos) {
        for (auto& x : hk) x = nd(rng) * ((pos % 17 == 0) ? 30.f : 1.f);
        for (auto& x : hv) x = nd(rng);
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
        ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "k");
        ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "v");
        ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "step");
        append(ref, ident, step, kc, vc, s, fmt, nullptr);
        append(slots, m.page_table, step, kc, vc, s, fmt, &host.p);
        if (pos % 131 != 130 && pos != N - 1) continue;
        // a batch: n_q queries at the last n_q positions (as a verify window), each with its own selection
        const int n_q = 1 + (int) (rng() % NQ);
        std::vector<int32_t> hids((size_t) NQ * cap, 0), hst(NQ * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const int64_t p = std::max<int64_t>(0, pos - (n_q - 1 - t)), n_kv = p + 1;
            const int64_t width = std::min<int64_t>(n_kv, cap);
            const std::vector<int32_t> sel = selection(n_kv, width, rng);
            if ((int64_t) sel.size() != width) { std::fprintf(stderr, "selection size %zu != %lld\n", sel.size(), (long long) width); return false; }
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * cap);
            hst[t * 4 + 0] = (int32_t) p; hst[t * 4 + 1] = (int32_t) n_kv; hst[t * 4 + 2] = (int32_t) (n_kv / 4);
            hst[t * 4 + 3] = (int32_t) width;
        }
        for (auto& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, nullptr);
        k::kv_stream_resolve(m, slots.attn(m.page_table), host.p, fmt, ids, steps, n_q, cap, s, nullptr);
        k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, n_q, nullptr);
        ck(cudaDeviceSynchronize(), "batch");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "b");
        if (std::memcmp(a.data(), b2.data(), (size_t) n_q * NH * D * 4) != 0) {
            if (bad++ < 5) std::fprintf(stderr, "  %s pos %lld n_q %d: streamed attention differs\n", name, (long long) pos, n_q);
        }
        // the map inverts itself
        ck(cudaMemcpy(pt.data(), m.page_table, n_blocks * 4, cudaMemcpyDeviceToHost), "pt");
        ck(cudaMemcpy(sb.data(), m.slot_block, n_slots * 4, cudaMemcpyDeviceToHost), "sb");
        int64_t resident = 0;
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            if (pt[bk] < -1 || pt[bk] >= n_slots || (pt[bk] >= 0 && sb[pt[bk]] != bk)) {
                if (bad++ < 5) std::fprintf(stderr, "  map broken at block %lld (table %d)\n", (long long) bk, pt[bk]);
                break;
            }
            resident += pt[bk] >= 0;
        }
        for (int64_t sl = 0; sl < n_slots; ++sl)
            if (sb[sl] >= 0 && pt[sb[sl]] != sl) { if (bad++ < 5) std::fprintf(stderr, "  slot %lld not in the table\n", (long long) sl); break; }
        ++batches;
    }
    const k::KvStreamCounters c = k::kv_stream_counters(m);
    std::printf("  %s: %d batches, %llu block lookups, %llu misses (%.1f%% hit), overflow %d, %d failures\n",
                name, batches, (unsigned long long) c.lookups, (unsigned long long) c.misses,
                c.lookups ? 100.0 * (double) (c.lookups - c.misses) / (double) c.lookups : 0.0, (int) c.overflow, bad);
    if (c.overflow || c.overflow_count != 0 || c.calls != (uint64_t) batches || c.misses == 0 || c.misses >= c.lookups) ++bad;

    // 4. a ring over the same host copy: blocks [b1 - R, b1) restored, read through `b % R`
    {
        const int64_t R = 1500, b1 = n_blocks, b0 = b1 - R;
        Pools ring;
        ring.alloc(R, s, fmt, false);
        int32_t* rt = dalloc<int32_t>(n_blocks);
        k::kv_ring_table(rt, n_blocks, R, nullptr);
        k::kv_ring_restore(ring.attn(rt), host.p, fmt, b0, b1, R, s, nullptr);
        const int64_t width = cap;
        std::vector<int32_t> hids((size_t) cap), hst = {(int32_t) (N - 1), (int32_t) N, (int32_t) (N / 4), (int32_t) width};
        for (int64_t i = 0; i < width; ++i) hids[i] = (int32_t) (N - width + i);   // the window's last cells
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), 16, cudaMemcpyHostToDevice), "steps");
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, 1, nullptr);
        k::qsa_decode_attn_batch(q, ring.attn(rt), ids, steps, cap, s, scratch, out_str, 1, nullptr);
        ck(cudaDeviceSynchronize(), "ring");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) NH * D * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) NH * D * 4, cudaMemcpyDeviceToHost), "b");
        const bool ok = std::memcmp(a.data(), b2.data(), (size_t) NH * D * 4) == 0;
        std::printf("  %s ring restore: %s\n", name, ok ? "identical" : "DIFFERS");
        if (!ok) ++bad;
    }
    return bad == 0;
}
// ---- a short batched read of the prompt path (prefill.cpp, kv_resolve) against today's staged form -------------------------------------
//
// Today: the layer's whole history is copied from the host copy into an identity pool, the chunk's cells are appended there and go to the
// host copy by DMA, and all rows attend through that pool.  The short read: the append goes through a pool of the chunk's own blocks
// (kv_pool_from_block) and into the resident slots, and the rows attend in groups through the slots, each group resolved first.

// A wrong address in a kernel is a GPU page fault, and one of those can take the whole PC down: every index the launches below use is checked
// here on the CPU, for exactly their inputs, and nothing is launched when one is outside its buffer.
#define LEGAL(cond) do { if (!(cond)) { std::fprintf(stderr, "  NOT LAUNCHED, an index is out of its buffer: %s (line %d)\n", #cond, __LINE__); return false; } } while (0)

bool legal_rows(const std::vector<int32_t>& ids, const std::vector<int32_t>& steps, int64_t rows, int64_t cap, int64_t group, int64_t n_blocks,
                int64_t n_slots, const k::QsaShapes& s) {
    LEGAL(rows > 0 && cap > 0 && group > 0 && n_slots >= 1024);
    LEGAL((int64_t) ids.size() == rows * cap && (int64_t) steps.size() == rows * k::kStepCount);
    const int64_t row_blocks = cap / s.page_size + 2;
    std::vector<int32_t> seen((size_t) n_blocks, -1);
    for (int64_t r0 = 0, g = 0; r0 < rows; r0 += group, ++g) {
        int64_t in_group = 0;
        for (int64_t r = r0; r < std::min(rows, r0 + group); ++r) {
            const int32_t* st = steps.data() + r * k::kStepCount;
            const int64_t width = st[k::kStepWidth], n_kv = st[k::kStepNKv];
            LEGAL(width >= 1 && width <= cap && width <= n_kv && n_kv <= n_blocks * s.page_size);
            int64_t in_row = 0;
            for (int64_t i = 0; i < width; ++i) {
                const int64_t c = ids[(size_t) (r * cap + i)];
                LEGAL(c >= 0 && c < n_kv && c / s.page_size < n_blocks);
                LEGAL(i == 0 || c > ids[(size_t) (r * cap + i - 1)]);
                in_row += i == 0 || c / s.page_size != ids[(size_t) (r * cap + i - 1)] / s.page_size;
                if (seen[(size_t) (c / s.page_size)] != g) { seen[(size_t) (c / s.page_size)] = (int32_t) g; ++in_group; }
            }
            LEGAL(in_row <= row_blocks);
        }
        LEGAL(in_group <= n_slots);
    }
    return true;
}

// a pool's bytes on the CPU, and the comparison of one cell (both KV heads, K and V, scales) between two of them
struct Bytes {
    std::vector<uint8_t> a[4];
    int len[4] = {};   // bytes of one KV-head row of each array
    int n = 0;
    void read(const Pools& p, int64_t pages, const k::QsaShapes& s, int fmt) {
        const size_t rows = (size_t) (pages * s.n_head_kv * s.page_size);
        const void* src[4] = {fmt == k::kKvInt8 ? (const void*) p.p.k_q : p.p.k_pool, fmt == k::kKvInt8 ? (const void*) p.p.v_q : p.p.v_pool,
                              p.p.k_scale, p.p.v_scale};
        n = fmt == k::kKvInt8 ? 4 : 2;
        for (int i = 0; i < n; ++i) {
            len[i] = fmt == k::kKvInt8 ? (i < 2 ? (int) s.head_dim : 8) : (int) s.head_dim * 2;
            a[i].resize(rows * (size_t) len[i]);
            ck(cudaMemcpy(a[i].data(), src[i], a[i].size(), cudaMemcpyDefault), "read pool");
        }
    }
    bool cell_equal(int64_t block, const Bytes& o, int64_t oblock, int64_t in_block, const k::QsaShapes& s) const {
        for (int i = 0; i < n; ++i)
            for (int64_t h = 0; h < s.n_head_kv; ++h) {
                const size_t r = (size_t) ((block * s.n_head_kv + h) * s.page_size + in_block), q = (size_t) ((oblock * s.n_head_kv + h) * s.page_size + in_block);
                if (std::memcmp(a[i].data() + r * (size_t) len[i], o.a[i].data() + q * (size_t) len[i], (size_t) len[i]) != 0) return false;
            }
        return true;
    }
};

bool prompt_case(int fmt, int64_t p0, int64_t T, int64_t n_slots) {
    const char* name = fmt == k::kKvInt8 ? "int8" : "fp16";
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t ps = s.page_size, H = s.n_head_kv, D = s.head_dim, NH = s.n_head, W = NH * D, LD = W + 64;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), end = p0 + T;
    const int64_t b0 = p0 / ps, b1 = (end + ps - 1) / ps, n_blocks = b1 + 64;   // past the chunk: cells of an abandoned continuation
    const int64_t group = k::kv_resolve_chunk_rows(n_slots, cap, T, b1, s), own = T / ps + 2, G = 4;   // G guard pages on either side of the chunk's pool
    std::printf("  prompt %s: %lld history cells, %lld rows, %lld slots, groups of %lld rows\n", name, (long long) p0, (long long) T,
                (long long) n_slots, (long long) group);
    LEGAL(b1 <= n_slots || group * (cap / ps + 2) <= n_slots);
    LEGAL(p0 >= 0 && T >= 1 && group >= 1 && n_slots >= 1024 && b1 - b0 <= own && b1 <= n_blocks && b0 * ps <= p0 && b1 * ps >= end);
    std::mt19937 rng((unsigned) (31 + fmt + p0 * 7 + T));
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t dev_mark = g_dev.size(), host_mark = g_host.size();

    Pools full, slots, mini, host_a, host_b;
    full.alloc(n_blocks, s, fmt, false);
    slots.alloc(n_slots, s, fmt, false);
    mini.alloc(own + 2 * G, s, fmt, false);
    host_a.alloc(n_blocks, s, fmt, true);
    host_b.alloc(n_blocks, s, fmt, true);
    int32_t* ident = dalloc<int32_t>(n_blocks);
    int32_t* none = dalloc<int32_t>(n_blocks);
    std::vector<int32_t> t((size_t) n_blocks);
    for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
    ck(cudaMemcpy(ident, t.data(), t.size() * 4, cudaMemcpyHostToDevice), "ident");
    ck(cudaMemset(none, 0xff, t.size() * 4), "none");
    k::KvStreamMap m;
    m.page_table = dalloc<int32_t>(n_blocks);
    m.slot_block = dalloc<int32_t>(n_slots); m.slot_stamp = dalloc<int32_t>(n_slots); m.slot_ref = dalloc<int32_t>(n_slots);
    m.miss_block = dalloc<int32_t>(n_slots); m.miss_slot = dalloc<int32_t>(n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks; m.n_slots = n_slots;
    k::kv_stream_reset(m, nullptr);

    auto append = [&](const float* kc, const float* vc, int64_t rows, int64_t pos, const int32_t* table, const Pools& to, const k::KvHostPools* stage) {
        strata::prefill::kv_append(kc, vc, rows, pos, table, ps, to.p.k_pool, to.p.v_pool, to.p.k_q, to.p.v_q, to.p.k_scale, to.p.v_scale, nullptr,
                                   nullptr, stage);
    };
    // the history (and what an abandoned continuation left behind it), the same bytes in both host copies
    const int64_t FILL = 2048;
    float* kc = dalloc<float>((size_t) (std::max(FILL, T) * H * D));
    float* vc = dalloc<float>((size_t) (std::max(FILL, T) * H * D));
    std::vector<float> hk((size_t) (std::max(FILL, T) * H * D)), hv(hk.size());
    for (int64_t c = 0; c < n_blocks * ps; c += FILL) {
        const int64_t rows = std::min(FILL, n_blocks * ps - c);
        LEGAL(c + rows <= n_blocks * ps && (size_t) (rows * H * D) <= hk.size());
        for (int64_t i = 0; i < rows * H * D; ++i) { hk[(size_t) i] = nd(rng); hv[(size_t) i] = nd(rng); }
        ck(cudaMemcpy(kc, hk.data(), (size_t) (rows * H * D) * 4, cudaMemcpyHostToDevice), "k");
        ck(cudaMemcpy(vc, hv.data(), (size_t) (rows * H * D) * 4, cudaMemcpyHostToDevice), "v");
        append(kc, vc, rows, c, ident, full, nullptr);
        ck(cudaDeviceSynchronize(), "fill");
    }
    k::kv_unstage_to_host(full.attn(ident), host_a.p, fmt, 0, n_blocks, s, nullptr);
    k::kv_unstage_to_host(full.attn(ident), host_b.p, fmt, 0, n_blocks, s, nullptr);
    ck(cudaDeviceSynchronize(), "history");

    // the chunk's K, V, queries and selections
    for (int64_t i = 0; i < T * H * D; ++i) { hk[(size_t) i] = nd(rng) * (i / (H * D) % 17 == 0 ? 30.f : 1.f); hv[(size_t) i] = nd(rng); }
    ck(cudaMemcpy(kc, hk.data(), (size_t) (T * H * D) * 4, cudaMemcpyHostToDevice), "k");
    ck(cudaMemcpy(vc, hv.data(), (size_t) (T * H * D) * 4, cudaMemcpyHostToDevice), "v");
    std::vector<int32_t> hids((size_t) (T * cap), 0), hst((size_t) (T * k::kStepCount), 0);
    auto row = [&](std::vector<int32_t>& ids, std::vector<int32_t>& st, int64_t r, int64_t p) {
        const int64_t n_kv = p + 1, width = std::min(n_kv, cap);
        const std::vector<int32_t> sel = selection(n_kv, width, rng);
        if ((int64_t) sel.size() != width) return false;
        std::copy(sel.begin(), sel.end(), ids.begin() + (size_t) (r * cap));
        const int32_t v[4] = {(int32_t) p, (int32_t) n_kv, (int32_t) (n_kv / s.idx_block), (int32_t) width};
        std::copy(v, v + 4, st.begin() + (size_t) (r * k::kStepCount));
        return true;
    };
    for (int64_t r = 0; r < T; ++r) LEGAL(row(hids, hst, r, p0 + r));
    LEGAL(legal_rows(hids, hst, T, cap, group, n_blocks, n_slots, s));
    std::vector<float> hq((size_t) (T * W)), hqf((size_t) (T * W * 2));
    for (auto& x : hq) x = nd(rng);
    for (auto& x : hqf) x = nd(rng);
    int32_t* ids = dalloc<int32_t>(hids.size());
    int32_t* steps = dalloc<int32_t>(hst.size());
    float* q = dalloc<float>(hq.size());
    float* qf = dalloc<float>(hqf.size());
    ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
    ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
    ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
    ck(cudaMemcpy(qf, hqf.data(), hqf.size() * 4, cudaMemcpyHostToDevice), "qf");
    const int64_t BATCH = 32;
    float* scratch = dalloc<float>((size_t) BATCH * k::qsa_decode_attn_scratch_floats(cap, s));

    // the attention of rows [r0, r0 + nr) as the prompt path calls it: 0 the gated matrix-core kernel (padded rows), 1 the matrix-core kernel and
    // the gate after it, 2 the decode kernel in batches and the gate after it.  False: this build or card has not that kernel.
    float* attn = dalloc<float>((size_t) (T * W));
    auto attend = [&](int kind, const k::QsaAttnPools& pools, int64_t r0, int64_t nr, uint16_t* o16) {
        const float* qr = q + r0 * W;
        const int32_t *ir = ids + r0 * cap, *sr = steps + r0 * k::kStepCount;
        if (kind == 0) return k::qsa_prompt_attn_batch_gated(qr, pools, ir, sr, cap, s, qf + r0 * 2 * W, o16 + r0 * LD, LD, nr, nullptr);
        if (kind == 1 && !k::qsa_prompt_attn_batch(qr, pools, ir, sr, cap, s, attn + r0 * W, nr, nullptr)) return false;
        if (kind == 2)
            for (int64_t i = 0; i < nr; i += BATCH)
                k::qsa_decode_attn_batch(qr + i * W, pools, ir + i * cap, sr + i * k::kStepCount, cap, s, scratch, attn + (r0 + i) * W,
                                         std::min(BATCH, nr - i), nullptr);
        strata::prefill::gate_attn(attn + r0 * W, qf + r0 * 2 * W, o16 + r0 * LD, nr, nullptr, LD);
        return true;
    };

    // ---- today
    LEGAL(b1 <= n_blocks && (p0 + ps - 1) / ps <= n_blocks);
    for (void* p : {(void*) full.p.k_pool, (void*) full.p.v_pool})
        if (p) ck(cudaMemset(p, 0x5a, (size_t) (n_blocks * H * ps * D) * 2), "clear");
    for (void* p : {(void*) full.p.k_q, (void*) full.p.v_q})
        if (p) ck(cudaMemset(p, 0x5a, (size_t) (n_blocks * H * ps * D)), "clear");
    k::kv_stage_from_host(full.attn(ident), host_a.p, fmt, (p0 + ps - 1) / ps, s, nullptr);
    append(kc, vc, T, p0, none, slots, &full.p);
    k::kv_unstage_to_host(full.attn(ident), host_a.p, fmt, b0, b1, s, nullptr);
    uint16_t* out[3] = {};
    bool ran[3] = {};
    for (int kind = 0; kind < 3; ++kind) {
        out[kind] = dalloc<uint16_t>((size_t) (T * LD));
        ran[kind] = attend(kind, full.attn(ident), 0, T, out[kind]);
        ck(cudaDeviceSynchronize(), "staged attention");
    }

    // ---- the short read.  Some blocks are resident before it, among them blocks the chunk writes (the abandoned continuation's)
    {
        const int64_t R = std::min<int64_t>(group, 4);
        std::vector<int32_t> wids((size_t) (R * cap), 0), wst((size_t) (R * k::kStepCount), 0);
        for (int64_t r = 0; r < R; ++r) LEGAL(row(wids, wst, r, n_blocks * ps - R + r));
        LEGAL(legal_rows(wids, wst, R, cap, group, n_blocks, n_slots, s));
        int32_t* di = dalloc<int32_t>(wids.size());
        int32_t* ds = dalloc<int32_t>(wst.size());
        ck(cudaMemcpy(di, wids.data(), wids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(ds, wst.data(), wst.size() * 4, cudaMemcpyHostToDevice), "steps");
        k::kv_stream_resolve(m, slots.attn(m.page_table), host_b.p, fmt, di, ds, R, cap, s, nullptr);
        ck(cudaDeviceSynchronize(), "warm");
    }
    std::vector<int32_t> pt((size_t) n_blocks), sb((size_t) n_slots);
    int bad = 0;
    int64_t in_chunk = 0;
    auto map_ok = [&]() {   // the table names slots only, and the two tables invert each other
        ck(cudaMemcpy(pt.data(), m.page_table, pt.size() * 4, cudaMemcpyDeviceToHost), "pt");
        ck(cudaMemcpy(sb.data(), m.slot_block, sb.size() * 4, cudaMemcpyDeviceToHost), "sb");
        for (int64_t b = 0; b < n_blocks; ++b)
            if (pt[(size_t) b] < -1 || pt[(size_t) b] >= n_slots || (pt[(size_t) b] >= 0 && sb[(size_t) pt[(size_t) b]] != b)) return false;
        for (int64_t i = 0; i < n_slots; ++i)
            if (sb[(size_t) i] < -1 || sb[(size_t) i] >= n_blocks || (sb[(size_t) i] >= 0 && pt[(size_t) sb[(size_t) i]] != i)) return false;
        return true;
    };
    LEGAL(map_ok());
    k::KvStreamCounters c = k::kv_stream_counters(m);
    for (int64_t b = b0; b < b1; ++b) in_chunk += pt[(size_t) b] >= 0;
    const size_t mini_values = (size_t) ((own + 2 * G) * H * ps * D);
    if (mini.p.k_pool) { ck(cudaMemset(mini.p.k_pool, 0xa5, mini_values * 2), "guard"); ck(cudaMemset(mini.p.v_pool, 0xa5, mini_values * 2), "guard"); }
    if (mini.p.k_q) {
        ck(cudaMemset(mini.p.k_q, 0xa5, mini_values), "guard"); ck(cudaMemset(mini.p.v_q, 0xa5, mini_values), "guard");
        ck(cudaMemset(mini.p.k_scale, 0xa5, mini_values / 32), "guard"); ck(cudaMemset(mini.p.v_scale, 0xa5, mini_values / 32), "guard");
    }
    LEGAL(b0 - (b0 - G) >= 0 && (b1 - 1) - (b0 - G) < own + 2 * G);   // block b lies at page b - b0 + G of the mini pool
    const k::KvHostPools shifted = k::kv_pool_from_block(mini.p, b0 - G, s);
    Pools sh;
    sh.p = shifted;
    k::kv_stage_blocks_from_host(sh.attn(ident), host_b.p, fmt, b0, (p0 + ps - 1) / ps, s, nullptr);
    append(kc, vc, T, p0, m.page_table, slots, &shifted);
    k::kv_unstage_to_host(sh.attn(ident), host_b.p, fmt, b0, b1, s, nullptr);
    // (no wait here: the engine's first group follows the DMA to the host copy on the same stream)
    uint64_t missed[3] = {};
    uint64_t calls = 1;
    for (int kind = 0; kind < 3; ++kind) {
        if (!ran[kind]) continue;
        const uint64_t before = c.misses;
        uint16_t* o = dalloc<uint16_t>((size_t) (T * LD));
        for (int64_t r0 = 0; r0 < T; r0 += group) {
            const int64_t nr = std::min(group, T - r0);
            k::kv_stream_resolve(m, slots.attn(m.page_table), host_b.p, fmt, ids + r0 * cap, steps + r0 * k::kStepCount, nr, cap, s, nullptr);
            if (!attend(kind, slots.attn(m.page_table), r0, nr, o)) { std::fprintf(stderr, "  a group's attention did not run\n"); ++bad; }
            ++calls;
        }
        ck(cudaDeviceSynchronize(), "groups");
        std::vector<uint16_t> x((size_t) (T * LD)), y(x.size());
        ck(cudaMemcpy(x.data(), out[kind], x.size() * 2, cudaMemcpyDeviceToHost), "x");
        ck(cudaMemcpy(y.data(), o, y.size() * 2, cudaMemcpyDeviceToHost), "y");
        int64_t rows_bad = 0, zero = 0;
        for (int64_t r = 0; r < T; ++r) {
            rows_bad += std::memcmp(x.data() + r * LD, y.data() + r * LD, (size_t) LD * 2) != 0;
            zero += std::all_of(x.begin() + (long) (r * LD), x.begin() + (long) (r * LD + W), [](uint16_t v) { return (v & 0x7fff) == 0; });
        }
        c = k::kv_stream_counters(m);
        missed[kind] = c.misses - before;
        std::printf("    %s: %lld of %lld rows differ, %lld rows are all zero, %llu blocks read from RAM\n",
                    kind == 0 ? "gated matrix-core attention" : kind == 1 ? "matrix-core attention + gate" : "decode attention + gate     ",
                    (long long) rows_bad, (long long) T, (long long) zero, (unsigned long long) missed[kind]);
        bad += rows_bad != 0 || zero != 0;
    }
    for (int kind = 0; kind < 2; ++kind)
        if (!ran[kind]) std::printf("    %s: not available here, NOT TESTED\n", kind == 0 ? "gated matrix-core attention" : "matrix-core attention + gate");
    // the comparison can fail: the first group attended once more without its resolve must differ as soon as one of its blocks was evicted since
    {
        LEGAL(map_ok());
        const int64_t nr = std::min(group, T);
        int64_t gone = 0, differ = 0;
        for (int64_t i = 0; i < nr * cap; ++i)
            gone += i % cap < hst[(size_t) (i / cap * k::kStepCount + k::kStepWidth)] && pt[(size_t) (hids[(size_t) i] / ps)] < 0;
        const int kind = ran[0] ? 0 : 2;
        uint16_t* o = dalloc<uint16_t>((size_t) (T * LD));
        (void) attend(kind, slots.attn(m.page_table), 0, nr, o);
        ck(cudaDeviceSynchronize(), "control");
        std::vector<uint16_t> x((size_t) (nr * LD)), y(x.size());
        ck(cudaMemcpy(x.data(), out[kind], x.size() * 2, cudaMemcpyDeviceToHost), "x");
        ck(cudaMemcpy(y.data(), o, y.size() * 2, cudaMemcpyDeviceToHost), "y");
        for (int64_t i = 0; i < nr; ++i) differ += std::memcmp(x.data() + i * LD, y.data() + i * LD, (size_t) LD * 2) != 0;
        std::printf("    control, the first group without its resolve: %lld of its cells are not resident, %lld of %lld rows differ\n", (long long) gone,
                    (long long) differ, (long long) nr);
        bad += (gone > 0) != (differ > 0);
    }
    if (c.overflow_count != 0 || c.calls != calls) { std::fprintf(stderr, "  overflow %u, %llu resolves for %llu\n", c.overflow_count, (unsigned long long) c.calls, (unsigned long long) calls); ++bad; }
    if (!map_ok()) { std::fprintf(stderr, "  the residency map is broken\n"); ++bad; }

    // the two host copies hold the same cells, every resident slot its block's cells, and the guard pages are untouched
    Bytes a, b, sl, mi;
    a.read(host_a, n_blocks, s, fmt);
    b.read(host_b, n_blocks, s, fmt);
    sl.read(slots, n_slots, s, fmt);
    mi.read(mini, own + 2 * G, s, fmt);
    int64_t cells_bad = 0, slots_bad = 0, resident = 0, guard_bad = 0;
    for (int64_t i = 0; i < end; ++i) cells_bad += !a.cell_equal(i / ps, b, i / ps, i % ps, s);
    for (int64_t i = 0; i < n_slots; ++i) {
        if (sb[(size_t) i] < 0) continue;
        ++resident;
        for (int64_t j = 0; j < ps; ++j)
            if (sb[(size_t) i] * ps + j < end) slots_bad += !sl.cell_equal(i, b, sb[(size_t) i], j, s);
    }
    for (int i = 0; i < mi.n; ++i) {
        const size_t g = (size_t) (G * H * ps) * (size_t) mi.len[i];
        for (size_t j = 0; j < g; ++j) guard_bad += mi.a[i][j] != 0xa5 || mi.a[i][mi.a[i].size() - 1 - j] != 0xa5;
    }
    std::printf("    host copy: %lld of %lld cells differ; %lld resident slots (%lld in the chunk before it), %lld cells differ; guard bytes changed: %lld\n",
                (long long) cells_bad, (long long) end, (long long) resident, (long long) in_chunk, (long long) slots_bad, (long long) guard_bad);
    bad += cells_bad != 0 || slots_bad != 0 || guard_bad != 0;
    free_to(dev_mark, host_mark);
    return bad == 0;
}

// The selection of a read that ends at `end` with a score table for `end` cells against one for the whole context (`ctx` cells): the same ids.
bool score_case(int64_t end, int64_t T, int64_t ctx) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), BATCH = 256, QW = s.idx_n_head * s.idx_dim;
    const int64_t small = k::qsa_score_blocks(end, s), large = k::qsa_score_blocks(ctx, s), rows = large;   // (the keys of the whole context, as a session has them)
    std::printf("  score table: %lld rows that end at cell %lld, %lld blocks against %lld\n", (long long) T, (long long) end, (long long) small, (long long) large);
    LEGAL(T >= 1 && T <= end && end <= ctx && small <= large);
    std::mt19937 rng((unsigned) (end + T));
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t dev_mark = g_dev.size(), host_mark = g_host.size();
    std::vector<float> hp((size_t) (rows * s.idx_dim)), hd((size_t) s.idx_dim), hq((size_t) (T * QW));
    for (auto* v : {&hp, &hd, &hq}) for (auto& x : *v) x = nd(rng);
    std::vector<int32_t> hst((size_t) (T * k::kStepCount));
    for (int64_t r = 0; r < T; ++r) {
        const int64_t p = end - T + r, n_kv = p + 1;
        const int32_t v[4] = {(int32_t) p, (int32_t) n_kv, (int32_t) (n_kv / s.idx_block), (int32_t) std::min(n_kv, cap)};
        std::copy(v, v + 4, hst.begin() + (size_t) (r * k::kStepCount));
        LEGAL(v[2] < rows && v[2] + 1 < small);   // the completed blocks have keys, the tail block a place in the shorter row
    }
    float *pooled = dalloc<float>(hp.size()), *dead = dalloc<float>(hd.size()), *q = dalloc<float>(hq.size());
    int32_t* steps = dalloc<int32_t>(hst.size());
    ck(cudaMemcpy(pooled, hp.data(), hp.size() * 4, cudaMemcpyHostToDevice), "pooled");
    ck(cudaMemcpy(dead, hd.data(), hd.size() * 4, cudaMemcpyHostToDevice), "dead");
    ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
    ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
    std::vector<int32_t> got[2];
    bool matrix = false;
    for (int w = 0; w < 2; ++w) {
        const int64_t mb = w == 0 ? large : small;
        float* scores = dalloc<float>((size_t) (BATCH * mb));
        int32_t* ids = dalloc<int32_t>((size_t) (T * cap));
        for (int64_t r0 = 0; r0 < T; r0 += BATCH) {   // as run_impl's loop
            const int64_t nb = std::min(BATCH, T - r0), active = (int64_t) hst[(size_t) ((r0 + nb - 1) * k::kStepCount + k::kStepNBid)] + 1;
            LEGAL(active >= 1 && active < mb && nb <= BATCH && r0 + nb <= T);
            const int32_t* st = steps + r0 * k::kStepCount;
            matrix = k::qsa_block_scores_tc(pooled, dead, q + r0 * QW, st, nb, mb, s, scores, nullptr, active);
            if (!matrix) k::qsa_block_scores(pooled, dead, q + r0 * QW, st, nb, mb, s, scores, nullptr, active);
            k::qsa_block_topk(scores, st, nb, mb, cap, s, ids + r0 * cap, nullptr, active);
            ck(cudaDeviceSynchronize(), "selection");
        }
        got[w].resize((size_t) (T * cap));
        ck(cudaMemcpy(got[w].data(), ids, got[w].size() * 4, cudaMemcpyDeviceToHost), "ids");
    }
    const bool same = got[0] == got[1];
    // the real selection keeps the rule the groups are sized by
    const bool legal = legal_rows(got[1], hst, T, cap, k::kv_resolve_group_rows(8192, cap, s), end / s.page_size + 1, 8192, s);
    std::printf("    ids %s (%s scores); the rows' blocks %s the group rule\n", same ? "identical" : "DIFFER", matrix ? "matrix-core" : "FP32", legal ? "keep" : "BREAK");
    free_to(dev_mark, host_mark);
    return same && legal;
}
}  // namespace

int main(int argc, char** argv) {
    // the prompt path's matrix-core attention for both K/V formats, as the live configurations run it
#if defined(_WIN32)
    if (!std::getenv("STRATA_HIP_WMMA")) _putenv_s("STRATA_HIP_WMMA", "1");
    if (!std::getenv("STRATA_HIP_WMMA_FP16")) _putenv_s("STRATA_HIP_WMMA_FP16", "1");
#else
    setenv("STRATA_HIP_WMMA", "1", 0);
    setenv("STRATA_HIP_WMMA_FP16", "1", 0);
#endif
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // one case: "prompt <fp16|int8> <history cells> <rows> <slots>" or "scores <end> <rows> <context>"
    if (argc == 6 && std::strcmp(argv[1], "prompt") == 0) {
        const bool ok = prompt_case(std::strcmp(argv[2], "int8") == 0 ? k::kKvInt8 : k::kKvF16, std::atoll(argv[3]), std::atoll(argv[4]), std::atoll(argv[5]));
        std::printf(ok ? "PASS\n" : "FAIL\n");
        return ok ? 0 : 1;
    }
    if (argc == 5 && std::strcmp(argv[1], "scores") == 0) {
        const bool ok = score_case(std::atoll(argv[2]), std::atoll(argv[3]), std::atoll(argv[4]));
        std::printf(ok ? "PASS\n" : "FAIL\n");
        return ok ? 0 : 1;
    }
    std::printf("kv_stream_parity: streamed vs resident KV, bitwise\n");
    const bool a = run(k::kKvInt8), b = run(k::kKvF16), c = run(k::kKvQ4), d = run(k::kKvHybrid);
    if (!a || !b || !c || !d) ++g_fail;
    std::printf("a short batched read by selection vs the staged history, bitwise\n");
    for (int fmt : {(int) k::kKvF16, (int) k::kKvInt8}) {
        g_fail += !prompt_case(fmt, 130, 70, 1100);        // every row takes all its cells
        g_fail += !prompt_case(fmt, 40003, 300, 1100);     // 2 rows a group, the chunk starts inside a block
        g_fail += !prompt_case(fmt, 40000, 301, 8192);
        g_fail += !prompt_case(fmt, 32469, 299, 8192);     // the last read whose blocks all fit the slots: one group
        g_fail += !prompt_case(fmt, 32469, 300, 8192);     // one cell more: groups
    }
    g_fail += !score_case(40300, 300, 262144);
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
