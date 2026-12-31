// src/kernels/cuda/kv_stream.cu - see include/strata/kernels/kv_stream.hpp.
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "lane_ops.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_stream: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int RT = 1024;   // the resolve block

// The per-block byte runs of the (up to four) pool arrays: block b of array i is bytes [b * len, (b + 1) * len).
struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
};

Runs runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    Runs r{};
    if (fmt == kKvHybrid) {   // K8V4: int8 K codes, their scales, rotated q4_0 V
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        const int v = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.k_scale; r.dst[1] = (uint8_t*) slots.k_scale; r.len[1] = scales;
        r.src[2] = (const uint8_t*) host.v_q4;    r.dst[2] = (uint8_t*) slots.v_q4;    r.len[2] = v;
        r.n = 3;
    } else if (fmt == kKvQ4) {
        const int bytes = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q4; r.dst[0] = (uint8_t*) slots.k_q4; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_q4; r.dst[1] = (uint8_t*) slots.v_q4; r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == kKvInt8) {
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.v_q;     r.dst[1] = (uint8_t*) slots.v_q;     r.len[1] = codes;
        r.src[2] = (const uint8_t*) host.k_scale; r.dst[2] = (uint8_t*) slots.k_scale; r.len[2] = scales;
        r.src[3] = (const uint8_t*) host.v_scale; r.dst[3] = (uint8_t*) slots.v_scale; r.len[3] = scales;
        r.n = 4;
    } else {
        const int bytes = rows * (int) s.head_dim * 2;
        r.src[0] = (const uint8_t*) host.k_pool; r.dst[0] = (uint8_t*) slots.k_pool; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_pool; r.dst[1] = (uint8_t*) slots.v_pool; r.len[1] = bytes;
        r.n = 2;
    }
    return r;
}

// How many threads before this one have v set, over the block (RT threads); `total`: how many of all.
__device__ int block_scan(bool v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int all;
    const int before = lanes::lane_count(v, lane, all);
    if (lane == 0) warp_sums[w] = all;
    lanes::lds_barrier();
    const uint32_t t = lanes::lane_scan((uint32_t) warp_sums[lane], lane);   // (the caller's next barrier comes before the next scan)
    total = (int) lanes::lane_read(t, 31);
    return before + (w > 0 ? (int) lanes::lane_read(t, w - 1) : 0);
}

// Step 1 of a resolve for one block id `b`: a hit takes this epoch and its reference bit; a missing block is claimed
// exactly once (-1 -> -2) into the miss list.  (NemoChonk-Nano: shared by the QSA front end below and the DSA one,
// resolve_nano_kernel, which differ only in where the block ids come from.)
__device__ __forceinline__ void resolve_lookup(const KvStreamMap& m, int b, int epoch, int* s_nmiss) {
    const int sl = m.page_table[b];
    if (sl >= 0) {
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
    } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
        m.miss_block[atomicAdd(s_nmiss, 1)] = b;
    }
}

// Steps 2 and 3 of a resolve (after every lookup of the call and a __syncthreads): victims by the clock sweep, the
// page table re-pointed, the control words.  `s_nmiss` / `s_lookups`: the shared counters step 1 filled.
__device__ __forceinline__ void resolve_place(KvStreamMap m, int epoch, const int* s_nmiss, const int* s_lookups);

__device__ __forceinline__ void resolve_body(KvStreamMap m, const int32_t* __restrict__ ids,
                                             const int32_t* __restrict__ steps, int n_q, int cap, int page_size) {
    __shared__ int s_nmiss, s_lookups;
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    __syncthreads();
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2)
    int lookups = 0;
    for (int q = 0; q < n_q; ++q) {
        const int width = steps[q * kStepCount + kStepWidth];
        const int32_t* qi = ids + (long long) q * cap;
        for (int i = threadIdx.x; i < width; i += RT) {
            const int b = qi[i] / page_size;
            if (i > 0 && qi[i - 1] / page_size == b) continue;   // ids are ascending: one lookup per block
            ++lookups;
            resolve_lookup(m, b, epoch, &s_nmiss);
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);   // (#783, stuchapin909) most threads see none: skip the shared atomic
    __syncthreads();
    resolve_place(m, epoch, &s_nmiss, &s_lookups);
}

__device__ __forceinline__ void resolve_place(KvStreamMap m, int epoch, const int* s_nmiss, const int* s_lookups) {
    __shared__ int s_cut;
    __shared__ int warp_sums[32];
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken;
    //    a referenced one loses its bit as the hand passes it and is taken on the next pass.
    const int need = *s_nmiss, n = (int) m.n_slots;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        int j = hand + (int) threadIdx.x;   // hand < n, and RT <= n (checked by the callers)
        if (j >= n) j -= n;
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        if (threadIdx.x == 0) s_cut = RT;   // (read in the step before, in front of its last barrier)
        const int rank = block_scan(cand, warp_sums, total);
        const int want = need - got;
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;   // the hand stops just past the last slot taken
        lanes::lds_barrier();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand += cut;
        if (hand >= n) hand -= n;
        __syncthreads();
    }
    // 3. re-point the table; the copy kernel fills the slots
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }   // overflow: never happens with a legal n_slots
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] += 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) *s_lookups;
        c[2] += 1ull;
    }
}

__global__ void __launch_bounds__(RT) resolve_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                     const int32_t* __restrict__ steps, int n_q, int cap,
                                                     int page_size) {
    resolve_body(m, ids, steps, n_q, cap, page_size);
}

// Lean per-kernel parameter structs to stay well within CUDA's 4 KB pass-by-value kernel argument limit.
struct KvResolveMapGroups {
    KvStreamMap map[kKvResolveMaxGroups];
    int first[kKvResolveMaxGroups];
    int ntok[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvResolveMapGroups) <= 2048, "sm_86 4KB kernel param limit");

struct KvCopyGroups {
    int32_t* ctl[kKvResolveMaxGroups];
    int32_t* miss_block[kKvResolveMaxGroups];
    int32_t* miss_slot[kKvResolveMaxGroups];
    Runs runs[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvCopyGroups) <= 2048, "sm_86 4KB kernel param limit");

// One block per distinct streamed slot: resolves all ntok[g] contiguous rows of slot g in a single epoch.
__global__ void __launch_bounds__(RT) resolve_groups_kernel(KvResolveMapGroups mg, const int32_t* __restrict__ ids,
                                                            const int32_t* __restrict__ steps, int cap, int page_size) {
    const unsigned g = blockIdx.x;
    if ((int) g >= mg.ng) return;
    const KvStreamMap m = mg.map[g];
    const int first = mg.first[g];
    const int n_q = mg.ntok[g];
    resolve_body(m, ids + (long long) first * cap, steps + (long long) first * kStepCount, n_q, cap, page_size);
}

#if defined(STRATA_NANO)
constexpr int kCopyThreads = 128;
#else
// A missed block's runs taken as one list of 16-byte pieces.  A thread asks for two pieces before it stores the first, so a block of
// fp16 rows (8 KB, 256 threads x 2) and every smaller format waits for the bus once, where a run after the other waited once each pass.
constexpr int kCopyThreads = 256;
struct Piece {
    const STRATA_GLOBAL_MEM uint4* src;
    STRATA_GLOBAL_MEM uint4* dst;
};
__device__ __forceinline__ Piece piece_of(const Runs& r, int i, long long b, long long sl) {
    for (int a = 0; a < r.n; ++a) {
        const int n = r.len[a] / 16;
        if (i < n) return {(const STRATA_GLOBAL_MEM uint4*) (r.src[a] + b * r.len[a]) + i, (STRATA_GLOBAL_MEM uint4*) (r.dst[a] + sl * r.len[a]) + i};
        i -= n;
    }
    return {nullptr, nullptr};
}
__device__ __forceinline__ void copy_block(const Runs& r, long long b, long long sl) {
    int n = 0;
    for (int a = 0; a < r.n; ++a) n += r.len[a] / 16;
    for (int i = threadIdx.x; i < n; i += 2 * kCopyThreads) {
        const Piece p = piece_of(r, i, b, sl), q = piece_of(r, i + kCopyThreads, b, sl);
        const uint4 x = *p.src;
        if (q.src != nullptr) {
            const uint4 y = *q.src;
            *q.dst = y;
        }
        *p.dst = x;
    }
}
#endif

// One block-row per distinct streamed slot (blockIdx.y = g): copies that slot's missed blocks from host into VRAM.
__global__ void copy_groups_kernel(KvCopyGroups cg) {
    const unsigned g = blockIdx.y;
    if ((int) g >= cg.ng) return;
    const int need = cg.ctl[g][2];
    if (need <= 0) return;
    const int32_t* miss_block = cg.miss_block[g];
    const int32_t* miss_slot = cg.miss_slot[g];
    const Runs r = cg.runs[g];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = miss_block[k], sl = miss_slot[k];
#if defined(STRATA_NANO)
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
#else
        copy_block(r, b, sl);
#endif
    }
}

// One block per missed block (grid-stride): copy its runs from the host copy into its slot.
__global__ void copy_kernel(KvStreamMap m, Runs r) {
    const int need = m.ctl[2];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
#if defined(STRATA_NANO)
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
#else
        copy_block(r, b, sl);
#endif
    }
}

// NemoChonk-Nano DSA (kv_stream_resolve_nano): the same resolve with the DSA attention's ids as the front end.  A page
// is one cell (the DSA selects single tokens, so a 4-cell page would bring three unselected cells per selected one).
// Row t of the window reads what k_mqa_attn_mqa16 reads: the ordered top-k row `ids + t * topk` (entries < 0 skipped)
// when pos + T > topk, else the dense prefix [0, pos + t].  The position comes from pos_d[0] when given (captured
// windows), else `pos` - the same rule as the attention kernel, so the resolve names exactly the cells it reads.
// No ascending-id dedupe: with one cell a page every id of a row is its own block; the rows of a window share many,
// which step 1's -1 -> -2 claim already handles (as for the QSA rows of a verify window).
__global__ void __launch_bounds__(RT) resolve_nano_kernel(KvStreamMap m, const int32_t* __restrict__ ids, int topk,
                                                          const int32_t* __restrict__ pos_d, int pos, int T) {
    __shared__ int s_nmiss, s_lookups;
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    lanes::lds_barrier();
    if (pos_d) pos = pos_d[0];
    const bool sparse = ids != nullptr && pos + T > topk;
    int lookups = 0;
    for (int q = 0; q < T; ++q) {
        const int width = sparse ? topk : min(pos + q + 1, (int) m.n_blocks);
        const int32_t* qi = sparse ? ids + (long long) q * topk : nullptr;
        for (int i = threadIdx.x; i < width; i += RT) {
            const int b = qi ? qi[i] : i;
            if (b < 0 || b >= (int) m.n_blocks) continue;   // an empty top-k entry (the attention skips it too)
            ++lookups;
            resolve_lookup(m, b, epoch, &s_nmiss);
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();
    resolve_place(m, epoch, &s_nmiss, &s_lookups);
}

// copy_kernel for that resolve, a cell a block: its K and its V row (`n` uint4 each) are requested together, so a block waits for the bus once.
// 32 threads: a cell's run is 512 B = 32 lanes x 16 B (a QSA block's 4,224 B fill 128 threads), and more blocks keep more PCIe reads in
// flight for a cold window's thousands of cells.
__global__ void __launch_bounds__(32) copy_cells_kernel(KvStreamMap m, const uint4* __restrict__ host_k, const uint4* __restrict__ host_v,
                                                        uint4* __restrict__ slot_k, uint4* __restrict__ slot_v, int n) {
    const int need = m.ctl[2];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        for (int i = threadIdx.x; i < n; i += 32) {
            const uint4 kv = host_k[b * n + i], vv = host_v[b * n + i];
            slot_k[sl * n + i] = kv;
            slot_v[sl * n + i] = vv;
        }
    }
}

// kv_stream_warm_nano: (1) every slot evicted (its cell's table entry -1, the slot free), (2) slot i <- cell c0 + i.  Two
// launches so no cell's new entry is cleared by (1).  The control words stay (epoch, counters); the hand goes to slot w: the
// free slots past the warmed ones are taken first, then (wrapping) slot 0, the oldest warmed cell.
__global__ void warm_evict_kernel(KvStreamMap m) {
    const unsigned n = (unsigned) m.n_slots, st = gridDim.x * blockDim.x;   // (a slot is an int32)
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += st) {
        const int b = m.slot_block[i];
        if (b >= 0) m.page_table[b] = -1;
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
}
__global__ void warm_place_kernel(KvStreamMap m, long long c0, long long w) {
    const unsigned n = (unsigned) w, st = gridDim.x * blockDim.x;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += st) {
        m.page_table[c0 + i] = (int32_t) i;
        m.slot_block[i] = (int32_t) (c0 + i);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) m.ctl[1] = (int32_t) (w % m.n_slots);   // the free slots first, then the oldest warmed
}

__global__ void reset_kernel(KvStreamMap m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    for (long long i = i0; i < m.n_blocks; i += st) m.page_table[i] = -1;
    for (long long i = i0; i < m.n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < kKvCtlInts) m.ctl[i0] = 0;
}

__global__ void ring_kernel(int32_t* table, long long n_blocks, long long n_slots) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks;
         i += (long long) gridDim.x * blockDim.x)
        table[i] = (int32_t) (i % n_slots);
}

}  // namespace

uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvHybrid)
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 +
               rows * kv_q4_bytes_per_head((int) s.head_dim);
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                : rows * (uint64_t) s.head_dim * 2 * 2;
}

void kv_stream_reset(const KvStreamMap& m, void* stream) {
    reset_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
    check("reset");
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    // one sweep step looks at RT consecutive slots `(hand + thread) % n_slots`; with fewer slots than RT two
    // threads see the same slot and may both take it for two different misses.  The engine never streams with fewer
    // than qsa_kv_resident_min() / page_size = 5,120 slots, so this is a guard, not a limit.
    if (m.n_slots < RT) {
        std::fprintf(stderr, "kv_stream: %lld slots is fewer than the resolve block (%d): the clock sweep would take a "
                             "slot twice\n", (long long) m.n_slots, RT);
        std::exit(1);
    }
    resolve_kernel<<<1, RT, 0, (cudaStream_t) stream>>>(m, ids, steps, (int) n_q, (int) cap, (int) s.page_size);
    check("resolve");
    copy_kernel<<<96, kCopyThreads, 0, (cudaStream_t) stream>>>(m, runs_of(slots, host, fmt, s));
    check("copy");
}

void kv_stream_resolve_groups(const KvResolveGroups& g, const int32_t* ids, const int32_t* steps, int64_t cap,
                              const QsaShapes& s, void* stream) {
    if (g.ng <= 0) return;
    if (g.ng > kKvResolveMaxGroups) {
        std::fprintf(stderr, "kv_stream_resolve_groups: ng %d exceeds %d\n", g.ng, kKvResolveMaxGroups);
        std::exit(1);
    }
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream_resolve_groups: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    KvResolveMapGroups mg{};
    KvCopyGroups cg{};
    mg.ng = cg.ng = g.ng;
    for (int i = 0; i < g.ng; ++i) {
        if (g.ntok[i] < 1 || g.map[i].n_slots < RT || !g.map[i].page_table || !g.map[i].ctl) {
            std::fprintf(stderr, "kv_stream_resolve_groups: invalid group %d (ntok=%d, n_slots=%lld)\n", i, g.ntok[i],
                         (long long) g.map[i].n_slots);
            std::exit(1);
        }
        // Hard invariant: every group MUST target a physically distinct KvStreamMap so CTAs never race on one map.
        for (int j = 0; j < i; ++j) {
            if (g.map[i].page_table == g.map[j].page_table || g.map[i].ctl == g.map[j].ctl) {
                std::fprintf(stderr, "kv_stream_resolve_groups: duplicate KvStreamMap between groups %d and %d\n", j, i);
                std::exit(1);
            }
        }
        mg.map[i] = g.map[i];
        mg.first[i] = g.first[i];
        mg.ntok[i] = g.ntok[i];
        cg.ctl[i] = g.map[i].ctl;
        cg.miss_block[i] = g.map[i].miss_block;
        cg.miss_slot[i] = g.map[i].miss_slot;
        cg.runs[i] = runs_of(g.slots[i], g.host[i], g.fmt[i], s);
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    resolve_groups_kernel<<<(unsigned) g.ng, RT, 0, cs>>>(mg, ids, steps, (int) cap, (int) s.page_size);
    check("resolve groups");
    const unsigned copy_x = g.ng <= 1 ? 96u : (g.ng == 2 ? 48u : 32u);
    copy_groups_kernel<<<dim3(copy_x, (unsigned) g.ng), kCopyThreads, 0, cs>>>(cg);
    check("copy groups");
}

void kv_stream_resolve_nano(const KvStreamMap& m, uint16_t* slot_k, uint16_t* slot_v, const uint16_t* host_k,
                            const uint16_t* host_v, int row_bf16, const int32_t* ids, int topk, const int32_t* pos_d, int pos,
                            int T, void* stream) {
    if (T <= 0) return;
    // (QSA's check that a block's int8 scale run is a multiple of 16 bytes does not apply: bf16 K and V only)
    // the distinct cells one call can name: T rows of topk, and never more than the pos + T cells that exist (pos_d calls
    // are bounded by T x topk only: the host does not know the position)
    const int64_t most = pos_d ? (int64_t) T * topk : std::min<int64_t>((int64_t) T * topk, (int64_t) pos + T);
    if (m.n_slots < RT || m.n_slots < most) {
        std::fprintf(stderr, "kv_stream: %lld DSA slots cannot hold the %lld cells one call can name (and must be >= %d)\n",
                     (long long) m.n_slots, (long long) most, RT);
        std::exit(1);
    }
    resolve_nano_kernel<<<1, RT, 0, (cudaStream_t) stream>>>(m, ids, topk, pos_d, pos, T);
    check("resolve nano");
    // K and V rows of `row_bf16` values (Nano: 256, 512 B)
    copy_cells_kernel<<<512, 32, 0, (cudaStream_t) stream>>>(m, reinterpret_cast<const uint4*>(host_k), reinterpret_cast<const uint4*>(host_v),
                                                             reinterpret_cast<uint4*>(slot_k), reinterpret_cast<uint4*>(slot_v), row_bf16 / 8);
    check("copy nano");
}

int64_t kv_stream_warm_nano(const KvStreamMap& m, uint16_t* slot_k, uint16_t* slot_v, const uint16_t* stage_k,
                            const uint16_t* stage_v, int row_bf16, int64_t end, void* stream) {
    const int64_t w = std::min<int64_t>(m.n_slots, std::max<int64_t>(end, 0));
    const cudaStream_t cs = (cudaStream_t) stream;
    warm_evict_kernel<<<64, 256, 0, cs>>>(m);
    check("warm evict");
    if (w <= 0) return 0;
    const int64_t c0 = end - w;
    warm_place_kernel<<<64, 256, 0, cs>>>(m, (long long) c0, (long long) w);
    check("warm place");
    const size_t row = (size_t) row_bf16 * 2;
    if (cudaMemcpyAsync(slot_k, stage_k + c0 * row_bf16, (size_t) w * row, cudaMemcpyDeviceToDevice, cs) != cudaSuccess ||
        cudaMemcpyAsync(slot_v, stage_v + c0 * row_bf16, (size_t) w * row, cudaMemcpyDeviceToDevice, cs) != cudaSuccess)
        check("warm copy");
    return w;
}

void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream) {
    ring_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(page_table, n_blocks, n_slots);
    check("ring table");
}

void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync(r.dst[a] + sl * r.len[a], r.src[a] + b * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("ring restore");
        b += run;
    }
}

void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream) {
    kv_stage_blocks_from_host(stage, host, fmt, 0, n_blocks, s, stream);
}

void kv_stage_blocks_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                               const QsaShapes& s, void* stream) {
    if (b1 <= b0) return;
    const Runs r = runs_of(stage, host, fmt, s);
    for (int a = 0; a < r.n; ++a)
        if (cudaMemcpyAsync(r.dst[a] + b0 * r.len[a], r.src[a] + b0 * r.len[a], (size_t) ((b1 - b0) * r.len[a]),
                            cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
            check("stage");
}

void kv_unstage_to_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                        const QsaShapes& s, void* stream) {
    if (b1 <= b0) return;
    const Runs r = runs_of(stage, host, fmt, s);   // src: the host copy, dst: the staging pool (identity layout both)
    for (int a = 0; a < r.n; ++a)
        if (cudaMemcpyAsync((void*) (r.src[a] + b0 * r.len[a]), r.dst[a] + b0 * r.len[a], (size_t) ((b1 - b0) * r.len[a]),
                            cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
            check("unstage");
}

KvStreamCounters kv_stream_counters(const KvStreamMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || cudaMemcpy(c, m.ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    r.overflow_count = (uint32_t) c[3];
    return r;
}

}  // namespace strata::kernels
