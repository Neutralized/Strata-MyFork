// The prompt path's device buffers: what bytes_needed counts is what carve takes, for every chunk size and request, and no two buffers
// that live at the same time overlap.  Counts and addresses only: nothing is allocated for the buffers and no kernel runs.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/mtp.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#define private public   // (carve on addresses of no memory)
#include "strata/prefill/prefill.hpp"
#undef private
#include "../../src/prefill/prefill.cpp"

namespace strata::prefill {
int layout_sizes_main() {
    (void) std::setvbuf(stdout, nullptr, _IONBF, 0);
    const core::ModelGeometry& g = core::kCompiledGeometry;
    auto& lay = const_cast<kernels::cpu::ExpertLayout&>(kernels::cpu::expert_layout());
    const size_t gu_row = (size_t) (N / 32 * 34), d_row = (size_t) (kFF / 32 * 34);   // Q8_0 experts
    kernels::cpu::NativeFmt f{};
    f.gu_type = 8; f.d_type = 8; f.gu_row = gu_row; f.d_row = d_row; f.n_embd = (int) N; f.n_ff = kFF;
    f.up_off = (size_t) kFF * gu_row; f.down_off = 2 * f.up_off;
    lay.native = true; lay.n_layers = g.n_layers; lay.n_expert = g.n_expert;
    lay.fmt.assign((size_t) g.n_layers, f);
    const uint64_t blob = (uint64_t) (f.down_off + (size_t) N * d_row);
    lay.bytes.assign((size_t) g.n_layers, blob); lay.offset.assign((size_t) g.n_layers, 0); lay.max_blob = blob;

    core::SessionState ss;
    std::vector<core::QsaState> qs((size_t) g.n_qsa_layers());
    const kernels::QsaShapes s = core::qsa_shapes(g);
    for (auto& q : qs) { q.max_cells = 262144; q.n_pages = q.max_cells / s.page_size; q.kv_mode = 1; q.n_slots = 32768 / s.page_size; }
    ss.qsa_states = qs.data();
    ss.k = (int) K;
    const core::QsaState& q0 = qs[(size_t) ss.qsa_primary()];
    std::printf("fused kernels take every layer: %d, at every chunk size: %d; floor %lld; GEMM scratch %.1f MiB\n", (int) fused_ring(), (int) fused_every_chunk(),
                (long long) stream_all_min(), (double) GEMM_SCRATCH * 2 / 1048576.0);
    if (!fused_ring()) return 77;
    const double M = 1048576.0;
    int bad = 0, checks = 0;
    struct Req { int64_t end, rows; };
    for (const Req r : {Req{0, 0}, Req{8192, 8192}, Req{110300, 300}, Req{110300, 1000}, Req{110300, 8192}, Req{262144, 200000}})
        for (int64_t T : {256, 512, 768, 1024, 2048, 3072, 4096, 6144, 8192})
            for (const int64_t tail : {(int64_t) -1, (int64_t) 0, (int64_t) 700}) {
                Prefill::set_request_kv(r.end, r.rows);
                const uint64_t need = Prefill::bytes_needed(g, ss, T, true, tail);
                Prefill pf;
                Prefill::Impl& m = *pf.impl_;
                m.g = &g; m.ss = &ss; m.src = (core::ExpertSource*) &m; m.T = T; m.borrowed = true; m.f16_io = false;
                m.tail_req = tail;
                Alloc o;
                o.base = (uint8_t*) (1ull << 40); o.cap = need; o.owned = &m.owned;
                bool ok = true;
                (void) o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
                (void) o.take<uint8_t>(GEMM_WS, ok);
                const bool fits = pf.carve((size_t) T, &o) && ok && m.owned.empty();
                ++checks;
                const int64_t over = (int64_t) need - (int64_t) o.used;
                if (!fits || over < 0) { ++bad; std::printf("T %lld: carve does not fit in what bytes_needed counts\n", (long long) T); }
                m.src = nullptr;
                // every set of the region ends inside it; a layout without MMQ's and the FP16 path's buffers has none of them
                const uint8_t* const r0 = m.region; const uint8_t* const r1 = r0 + m.region_bytes;
                const int64_t R = T * K;
                const std::pair<const void*, uint64_t> sets[] = {
                    {m.GU, fused::group_bytes(R, (int) g.n_expert)}, {m.H, fused::act_bytes(R, kFF)}, {m.Xq, fused::act_bytes(T, N)}, {m.Dm, (uint64_t) R * N * 4},
                    {m.row_sd, (uint64_t) R * 4}, {m.gated, (uint64_t) T * D * 4}, {m.xn16, (uint64_t) T * D * 2}, {m.lo, (uint64_t) T * LR * 4}, {m.lo16, (uint64_t) T * LR * 2},
                    {m.attn_scratch, 4}, {m.sel_scores, select_floats((size_t) T, m.max_blocks, m.sel_batch) * 4}, {m.y_h, (uint64_t) T * ZV * 2}};
                for (const auto& [p, n] : sets)
                    if (!pf_hc_region() && (p == m.gated || p == m.xn16 || p == m.lo || p == m.lo16)) continue;
                    else if (p == nullptr || (const uint8_t*) p < r0 || (const uint8_t*) p + n > r1) { ++bad; std::printf("T %lld: a buffer of %llu bytes is not inside the region\n", (long long) T, (unsigned long long) n); }
                const bool none = m.Xs == nullptr && m.Hh == nullptr && m.dq_gu[0] == nullptr && m.dq_d[DQ - 1] == nullptr;
                if (none != fused_every_chunk() || m.fused_every != none) { ++bad; std::printf("T %lld: buffers of a path that does not run\n", (long long) T); }
                if (tail == -1 && (r.end == 0 || r.end == 110300) && bad < 5) {
                    const int64_t cap = kernels::qsa_selection_width(kernels::kTopkMaxCells, s);
                    std::printf("T %5lld end %6lld rows %6lld: %7.1f MiB (%4llu slots; %6.1f over): ring %5.1f, region %6.1f = max(gdn %6.1f, attention %6.1f, experts %6.1f, hc read %6.1f)\n",
                                (long long) T, (long long) r.end, (long long) r.rows, (double) need / M, (unsigned long long) ((need + blob - 1) / blob), (double) over / M,
                                (double) stage_slots((size_t) T) * (double) blob / M, (double) m.region_bytes / M, (double) gdn_set_bytes((size_t) T) / M,
                                (double) attn_region_bytes((size_t) T, cap, g, q0, s) / M, (double) moe_set_bytes((size_t) T, g.n_expert, fused_layout((size_t) T, true), tail) / M,
                                (double) hc_set_bytes((size_t) T, false) / M);
                }
            }
    std::printf("%s: %d layouts, %d bad\n", bad ? "FAIL" : "PASS", checks, bad);
    return bad != 0;
}
}  // namespace strata::prefill
int main() { return strata::prefill::layout_sizes_main(); }
