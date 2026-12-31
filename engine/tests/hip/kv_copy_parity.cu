// tests/hip/kv_copy_parity.cu - K/V streaming: the missed blocks' copy from the host into their slots, byte for byte against the host copy
// in the four storage formats, for one missed block up to a full map, and its time against the copy that went run by run (128 threads,
// each run waited for before the next).  Uses 34 MiB of pinned RAM.
#include "../../src/kernels/cuda/kv_stream.cu"   // (its kernels, beside the one kept here)

#include <chrono>
#include <cstring>
#include <random>
#include <vector>

namespace strata::kernels {
namespace {

__global__ void run_by_run_kernel(KvStreamMap m, Runs r) {
    const int need = m.ctl[2];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\nFAILED\n", what, cudaGetErrorString(e));
    std::fflush(stdout);
    std::_Exit(1);   // the first error of the card ends the program
}

int run() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) { std::printf("no device\n"); return 77; }
    const QsaShapes s = qsa_real_shapes();
    constexpr int64_t kBlocks = 4096, kSlots = 1088;   // (slots: not a multiple of the resolve's 1024 threads)
    const size_t most = kv_block_bytes(s, kKvF16);
    uint8_t* host = nullptr;
    ck(cudaHostAlloc((void**) &host, kBlocks * most + 4096, cudaHostAllocMapped), "pinned RAM");
    std::mt19937_64 rng(11);
    for (size_t i = 0; i + 8 <= kBlocks * most; i += 8) { const uint64_t v = rng(); std::memcpy(host + i, &v, 8); }
    uint8_t* slots = nullptr; int32_t* ints = nullptr;
    ck(cudaMalloc((void**) &slots, kSlots * most + 4096), "slots");
    const size_t n_ints = (size_t) (kBlocks + 5 * kSlots + kKvCtlInts);
    ck(cudaMalloc((void**) &ints, n_ints * 4), "map");
    KvStreamMap m;
    m.n_blocks = kBlocks; m.n_slots = kSlots;
    m.page_table = ints; m.slot_block = ints + kBlocks; m.slot_stamp = m.slot_block + kSlots; m.slot_ref = m.slot_stamp + kSlots;
    m.miss_block = m.slot_ref + kSlots; m.miss_slot = m.miss_block + kSlots; m.ctl = m.miss_slot + kSlots;
    const int64_t ps = s.page_size, cap = kSlots * ps;
    int32_t *d_ids = nullptr, *d_steps = nullptr;
    ck(cudaMalloc((void**) &d_ids, (size_t) cap * 4), "ids"); ck(cudaMalloc((void**) &d_steps, kStepCount * 4), "steps");
    int bad = 0;
    std::vector<uint8_t> got(kSlots * most);
    std::vector<int32_t> h(n_ints);
    for (const int fmt : {(int) kKvF16, (int) kKvInt8, (int) kKvQ4, (int) kKvHybrid}) {
        // the arrays of a format one behind the other, in the host copy and in the slots
        const int64_t rows = s.n_head_kv * ps, codes = rows * s.head_dim, scales = rows * (s.head_dim / KV_Q8_GROUP) * 2, q4 = rows * (int64_t) kv_q4_bytes_per_head((int) s.head_dim);
        KvHostPools hp; QsaAttnPools sp;
        if (fmt == kKvF16) {
            hp.k_pool = (uint16_t*) host; hp.v_pool = (uint16_t*) (host + kBlocks * codes * 2);
            sp.k_pool = (uint16_t*) slots; sp.v_pool = (uint16_t*) (slots + kSlots * codes * 2);
        } else if (fmt == kKvInt8) {
            hp.k_q = (int8_t*) host; hp.v_q = hp.k_q + kBlocks * codes; hp.k_scale = (uint16_t*) (hp.v_q + kBlocks * codes); hp.v_scale = hp.k_scale + kBlocks * scales / 2;
            int8_t* q = (int8_t*) slots;
            sp.k_q = q; sp.v_q = q + kSlots * codes; sp.k_scale = (uint16_t*) (q + 2 * kSlots * codes); sp.v_scale = sp.k_scale + kSlots * scales / 2;
        } else if (fmt == kKvQ4) {
            hp.k_q4 = host; hp.v_q4 = host + kBlocks * q4;
            sp.k_q4 = slots; sp.v_q4 = slots + kSlots * q4;
        } else {
            hp.k_q = (int8_t*) host; hp.k_scale = (uint16_t*) (host + kBlocks * codes); hp.v_q4 = host + kBlocks * (codes + scales);
            sp.k_q = (int8_t*) slots; sp.k_scale = (uint16_t*) (slots + kSlots * codes); sp.v_q4 = slots + kSlots * (codes + scales);
        }
        const Runs r = runs_of(sp, hp, fmt, s);
        int64_t bytes = 0;
        for (int a = 0; a < r.n; ++a) bytes += r.len[a];
        if (bytes != (int64_t) kv_block_bytes(s, fmt) || (size_t) bytes > most) { std::printf("format %d: %lld bytes a block\nFAILED\n", fmt, (long long) bytes); return 1; }
        for (const int miss : {1, 2, 7, 95, 96, 97, 300, 1024, (int) kSlots}) {
            std::vector<int32_t> all((size_t) kBlocks), ids;
            for (int i = 0; i < kBlocks; ++i) all[(size_t) i] = i;
            std::shuffle(all.begin(), all.end(), rng);
            all.resize((size_t) miss);
            if (miss > 1) { all[0] = 0; all[1] = kBlocks - 1; }   // the ends of the host copy
            std::sort(all.begin(), all.end());
            all.erase(std::unique(all.begin(), all.end()), all.end());
            for (int32_t b : all) for (int64_t c = 0; c < ps; ++c) ids.push_back((int32_t) (b * ps + c));
            const int32_t steps[kStepCount] = {0, 0, 0, (int32_t) ids.size()};
            if ((int64_t) ids.size() > cap || steps[kStepWidth] != (int32_t) ids.size()) { std::printf("a case out of range\nFAILED\n"); return 1; }
            ck(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids"); ck(cudaMemcpy(d_steps, steps, sizeof steps, cudaMemcpyHostToDevice), "steps");
            ck(cudaMemset(slots, 0x5A, kSlots * most), "clear");
            kv_stream_reset(m, nullptr);
            kv_stream_resolve(m, sp, hp, fmt, d_ids, d_steps, 1, cap, s, nullptr);
            ck(cudaDeviceSynchronize(), "resolve");
            ck(cudaMemcpy(got.data(), slots, got.size(), cudaMemcpyDeviceToHost), "slots"); ck(cudaMemcpy(h.data(), ints, n_ints * 4, cudaMemcpyDeviceToHost), "map");
            const int32_t *table = h.data(), *slot_block = table + kBlocks;
            size_t wrong = 0, control = 0, stray = 0;
            for (int32_t b : all) {
                const int32_t sl = table[b];
                if (sl < 0 || sl >= kSlots || slot_block[sl] != b) { ++wrong; continue; }
                for (int a = 0; a < r.n; ++a) {
                    const uint8_t* at = got.data() + (r.dst[a] - slots) + (size_t) sl * r.len[a];
                    wrong += std::memcmp(at, r.src[a] + (size_t) b * r.len[a], (size_t) r.len[a]) != 0;
                    control += std::memcmp(at, r.src[a] + (size_t) (b ^ 1) * r.len[a], (size_t) r.len[a]) != 0;   // (another block's bytes)
                }
            }
            for (int64_t sl = 0; sl < kSlots; ++sl)
                if (slot_block[sl] < 0)
                    for (int a = 0; a < r.n; ++a)
                        for (int i = 0; i < r.len[a]; ++i) stray += got[(size_t) (r.dst[a] - slots) + (size_t) sl * r.len[a] + (size_t) i] != 0x5A;
            const auto time = [&](bool now) {
                constexpr int reps = 200;
                for (int k = 0; k < 2; ++k) now ? copy_kernel<<<96, kCopyThreads, 0, (cudaStream_t) nullptr>>>(m, r) : run_by_run_kernel<<<96, 128, 0, (cudaStream_t) nullptr>>>(m, r);
                ck(cudaDeviceSynchronize(), "copy");
                const auto t0 = std::chrono::steady_clock::now();
                for (int k = 0; k < reps; ++k) now ? copy_kernel<<<96, kCopyThreads, 0, (cudaStream_t) nullptr>>>(m, r) : run_by_run_kernel<<<96, 128, 0, (cudaStream_t) nullptr>>>(m, r);
                ck(cudaDeviceSynchronize(), "copy");
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
            };
            const double a0 = time(false), b0 = time(true), a1 = time(false), b1 = time(true);
            const bool ok = wrong == 0 && stray == 0 && control == all.size() * (size_t) r.n;
            bad += !ok;
            std::printf("format %d, %4zu missed blocks of %lld bytes: %zu wrong, %zu bytes elsewhere (control: %zu of %zu differ); %.1f -> %.1f us a launch%s\n", fmt, all.size(),
                        (long long) bytes, wrong, stray, control, all.size() * (size_t) r.n, std::min(a0, a1), std::min(b0, b1), ok ? "" : "   FAILED");
            std::fflush(stdout);
        }
    }
    std::printf("kv_copy_parity: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad != 0;
}
}  // namespace
}  // namespace strata::kernels

int main() { return strata::kernels::run(); }
