// tests/hip/kv_prefetch_parity.cpp - a prompt's streamed K/V: the next layer's history copied on a stream of its own while the current
// layer computes, against the copy on the compute stream.  The order of copies and events is Prefill::run's (kv_prefetch_after): stage
// or wait, append, copy to the host, read, release, prefetch.  Compared byte for byte: what every layer's reader sees and the host
// copies.  Prints milliseconds a chunk.  Uses 0.4 GiB of pinned RAM.
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\nFAILED\n", what, cudaGetErrorString(e));
    std::fflush(stdout);
    std::_Exit(1);   // the first error of the card ends the program
}
enum Mode { kSerial, kPrefetch, kNoWait };   // kNoWait: the control, a reader that does not wait for the copy
}  // namespace

int main() {
    using namespace strata::kernels;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) { std::printf("no device\n"); return 77; }
    const QsaShapes s = qsa_real_shapes();
    constexpr int64_t kLayers = 3, kCells = 65536, kChunk = 8192, kLoad = 128 << 20;
    const int64_t ps = s.page_size, blocks = kCells / ps, rows = s.n_head_kv * ps;
    uint8_t *host = nullptr, *stage = nullptr, *fresh = nullptr, *seen = nullptr, *load = nullptr;
    const size_t most = kv_block_bytes(s, kKvF16), layer = (size_t) blocks * most, chunk = (size_t) (kChunk / ps + 1) * most;
    ck(cudaHostAlloc((void**) &host, kLayers * layer, cudaHostAllocMapped), "pinned RAM");
    ck(cudaMalloc((void**) &stage, layer), "staging pool"); ck(cudaMalloc((void**) &fresh, kLayers * chunk), "new cells");
    ck(cudaMalloc((void**) &seen, kLayers * layer), "readers' copies"); ck(cudaMalloc((void**) &load, 2 * kLoad), "load");
    std::mt19937_64 rng(3);
    std::vector<uint64_t> first(kLayers * layer / 8), cells(kLayers * chunk / 8);
    for (auto& v : first) v = rng();
    for (auto& v : cells) v = rng();
    ck(cudaMemcpy(fresh, cells.data(), kLayers * chunk, cudaMemcpyHostToDevice), "new cells");
    cudaStream_t cs = nullptr, copy = nullptr;
    cudaEvent_t released = nullptr, ready = nullptr;
    ck(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "stream"); ck(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking), "stream");
    ck(cudaEventCreateWithFlags(&released, cudaEventDisableTiming), "event"); ck(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), "event");
    int bad = 0;
    for (const int fmt : {(int) kKvF16, (int) kKvInt8}) {
        // the arrays of a format one behind the other, as in the engine's pools
        const int64_t codes = rows * s.head_dim, scales = rows * (s.head_dim / KV_Q8_GROUP) * 2;
        const auto hosts = [&](int64_t l) {
            KvHostPools h;
            uint8_t* p = host + (size_t) l * layer;
            if (fmt == kKvF16) { h.k_pool = (uint16_t*) p; h.v_pool = (uint16_t*) (p + blocks * codes * 2); }
            else { h.k_q = (int8_t*) p; h.v_q = h.k_q + blocks * codes; h.k_scale = (uint16_t*) (h.v_q + blocks * codes); h.v_scale = h.k_scale + blocks * scales / 2; }
            return h;
        };
        QsaAttnPools pool;
        std::vector<std::pair<uint8_t*, int64_t>> runs;   // the staging pool's arrays: start, bytes a block
        if (fmt == kKvF16) {
            pool.k_pool = (uint16_t*) stage; pool.v_pool = (uint16_t*) (stage + blocks * codes * 2);
            runs = {{stage, codes * 2}, {stage + blocks * codes * 2, codes * 2}};
        } else {
            pool.k_q = (int8_t*) stage; pool.v_q = pool.k_q + blocks * codes; pool.k_scale = (uint16_t*) (stage + 2 * blocks * codes); pool.v_scale = pool.k_scale + blocks * scales / 2;
            runs = {{stage, codes}, {stage + blocks * codes, codes}, {stage + 2 * blocks * codes, scales}, {stage + 2 * blocks * codes + blocks * scales, scales}};
        }
        int64_t block = 0;
        for (const auto& r : runs) block += r.second;
        if (block * blocks > (int64_t) layer || (size_t) block != kv_block_bytes(s, fmt)) { std::printf("the pools do not fit\nFAILED\n"); return 1; }
        // one chunk [p0, p0 + n) of the prompt over the layers; `work` copies of 128 MiB on the card stand for a layer's kernels
        const auto run = [&](Mode mode, int64_t p0, int64_t n, int work) {
            int64_t pending = -1;
            const int64_t have = (p0 + ps - 1) / ps, b0 = p0 / ps, b1 = (p0 + n + ps - 1) / ps;
            const auto prefetch_after = [&](int64_t l) {
                if (mode == kSerial || l >= kLayers) return;
                if (mode != kNoWait) { ck(cudaEventRecord(released, cs), "record"); ck(cudaStreamWaitEvent(copy, released, 0), "wait"); }
                kv_stage_from_host(pool, hosts(l), fmt, have, s, copy);
                ck(cudaEventRecord(ready, copy), "record");
                pending = l;
            };
            prefetch_after(0);
            for (int64_t l = 0; l < kLayers; ++l) {
                if (pending == l) { if (mode != kNoWait) ck(cudaStreamWaitEvent(cs, ready, 0), "wait"); }
                else kv_stage_from_host(pool, hosts(l), fmt, have, s, cs);
                // the append: the first block keeps its cells before p0, so only whole new blocks are written, and a part of that one
                uint8_t* from = fresh + (size_t) l * chunk;
                int64_t before = 0;
                for (const auto& [start, len] : runs) {
                    const int64_t part = p0 % ps * len / ps / 16 * 16;
                    ck(cudaMemcpyAsync(start + b0 * len + part, from + before + part, (size_t) ((b1 - b0) * len - part), cudaMemcpyDeviceToDevice, cs), "append");
                    before += (b1 - b0) * len;
                }
                kv_unstage_to_host(pool, hosts(l), fmt, b0, b1, s, cs);
                before = 0;
                for (const auto& [start, len] : runs) { ck(cudaMemcpyAsync(seen + (size_t) l * layer + before, start, (size_t) (b1 * len), cudaMemcpyDeviceToDevice, cs), "read"); before += b1 * len; }
                prefetch_after(l + 1);
                for (int w = 0; w < work; ++w) ck(cudaMemcpyAsync(load + (w & 1 ? 0 : kLoad), load + (w & 1 ? kLoad : 0), (size_t) kLoad, cudaMemcpyDeviceToDevice, cs), "load");
            }
            ck(cudaStreamSynchronize(cs), "chunk"); ck(cudaStreamSynchronize(copy), "copies");
        };
        struct Part { int64_t p0, n; };
        for (const Part c : {Part{16, 700}, Part{8192, 8192}, Part{8193, 5003}, Part{30011, 8192}, Part{57344, 8192}}) {
            if ((c.p0 + c.n + ps - 1) / ps > blocks || (size_t) (((c.p0 + c.n + ps - 1) / ps - c.p0 / ps) * block) > chunk) { std::printf("the chunk does not fit\nFAILED\n"); return 1; }
            const size_t read = (size_t) ((c.p0 + c.n + ps - 1) / ps * block);
            std::vector<uint8_t> got[3], back[3];
            for (const Mode m : {kSerial, kPrefetch, kNoWait}) {
                std::memcpy(host, first.data(), kLayers * layer);
                ck(cudaMemset(stage, 0, layer), "clear"); ck(cudaMemset(seen, 0, kLayers * layer), "clear"); ck(cudaDeviceSynchronize(), "clear");
                run(m, c.p0, c.n, 12);
                back[m].assign(host, host + kLayers * layer); got[m].resize(kLayers * read);
                for (int64_t l = 0; l < kLayers; ++l) ck(cudaMemcpy(got[m].data() + (size_t) l * read, seen + (size_t) l * layer, read, cudaMemcpyDeviceToHost), "read back");
            }
            // against the bytes themselves as well: the history of every layer as the host held it
            size_t wrong = 0;
            for (int64_t l = 0; l < kLayers; ++l) {
                int64_t at = 0, in = 0;
                for (const auto& r : runs) {
                    wrong += std::memcmp(got[kPrefetch].data() + (size_t) l * read + at, (const uint8_t*) first.data() + (size_t) l * layer + in, (size_t) (c.p0 / ps * r.second)) != 0;
                    at += (int64_t) (read / (size_t) block) * r.second; in += blocks * r.second;
                }
            }
            const bool same = got[kSerial] == got[kPrefetch] && back[kSerial] == back[kPrefetch], control = got[kSerial] != got[kNoWait];
            const auto time = [&](Mode m) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 8; ++i) run(m, c.p0, c.n, 12);
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 8;
            };
            const double a0 = time(kSerial), b = time(kPrefetch), a1 = time(kSerial), d = time(kPrefetch);
            const bool ok = same && wrong == 0 && (control || c.p0 < 8192);   // (a short history can arrive in time without the wait)
            bad += !ok;
            std::printf("format %d, chunk of %5lld at %5lld: readers and host copies %s, %zu wrong histories (control without the waits: %s); %.2f -> %.2f ms a chunk of %lld layers%s\n",
                        fmt, (long long) c.n, (long long) c.p0, same ? "the same" : "DIFFER", wrong, control ? "differs" : "the same", std::min(a0, a1), std::min(b, d), (long long) kLayers, ok ? "" : "   FAILED");
            std::fflush(stdout);
        }
    }
    std::printf("kv_prefetch_parity: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad != 0;
}
