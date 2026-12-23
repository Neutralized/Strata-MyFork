// tests/nano/nano_byneuron_pool.cpp - ExpertPool on Nano's experts with the down weights by neuron against the same calls on the GGUF's
// rows, bit for bit: 1..100 experts a call, 1..8 tokens an expert, both arithmetics, sleeping workers.  STRATA_POOL_DEP=0: the two-phase
// batches.  CMake target nano_byneuron_pool; alone:
//   g++ -O2 -std=c++20 -DNANO_ROWS_STANDALONE -DSTRATA_NATIVE_EXPERTS=1 -Iinclude -I<geometry> tests/nano/nano_byneuron_pool.cpp src/kernels/cpu/pool.cpp -lpthread
//   nano_byneuron_pool [seconds] | --mixed   (--mixed: one call with blobs of both forms; the pool must end the program)
#if defined(NANO_ROWS_STANDALONE)
#include "nano_cpu_rows_standalone.hpp"
#endif
#include "nano_cpu_rows_data.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/mxfp4_by_neuron.hpp"

#include <chrono>
#include <cstdlib>
#include <thread>

#if defined(NANO_ROWS_STANDALONE)
namespace strata::kernels::cpu {
void s2_expert_vnni_q(const uint8_t*, const ActQ&, float*, ExpertScratch&) { std::abort(); }
bool cpu_avx1_ok() { return false; }
// not reached by this test
void native_quant_h(const NativeFmt&, const float*, void*) { std::abort(); }
bool expert_oracle_q8_0_enabled() { return false; }
void q2_rows_any(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) { std::abort(); }
void act_quant_any(const float*, int, ActQ&) { std::abort(); }
void act_quant_q8_1(const float*, int, ActQ&) { std::abort(); }
void s2_expert_gu_rows(const uint8_t*, const ActQ&, float*, int, int) { std::abort(); }
void s2_expert_down_rows(const uint8_t*, const ActQ&, float*, int, int) { std::abort(); }
void s2_expert_gu_rows_multi(const uint8_t*, const ActQ* const*, int, float* const*, int, int) { std::abort(); }
void s2_expert_down_rows_multi(const uint8_t*, const ActQ* const*, int, float* const*, int, int) { std::abort(); }
void bf16_rows_dot_multi(const uint16_t*, int, int, const float*, int, float*) { std::abort(); }
}  // namespace strata::kernels::cpu
#endif

namespace cpu = strata::kernels::cpu;

int main(int argc, char** argv) {
    using namespace nano_rows;
    if (!cpu::cpu_avx2_ok()) { std::printf("nano_byneuron_pool: no AVX2/FMA on this CPU - skipped\n"); return 77; }
    const bool mixed = argc > 1 && std::strcmp(argv[1], "--mixed") == 0;
    const double seconds = argc > 1 && !mixed ? std::atof(argv[1]) : 5.0;
    constexpr int kExperts = 12, kJobs = 100, kActs = 16;
    const cpu::NativeFmt rows = fmt();
    cpu::NativeFmt neuron = rows;
    neuron.down_by_neuron = true;
    std::mt19937 g(5);
    std::vector<std::vector<uint8_t>> br, bn;
    for (int e = 0; e < kExperts; ++e) {
        std::vector<uint8_t> b(rows.bytes);
        for (size_t i = 0; i < b.size(); ++i) b[i] = (uint8_t) (i % kBlk != 0 ? g() : g() % 50 ? 118 + g() % 6 : 0);
        br.push_back(b);
        strata::kernels::mxfp4_to_neuron(br.back().data() + kUp, b.data() + kUp, kH, kI);
        bn.push_back(std::move(b));
    }
    std::vector<float> x((size_t) kActs * kH), out[2];
    for (int t = 0; t < kActs; ++t) fill_x(&x[(size_t) t * kH], t % 4, g);
    for (auto& o : out) o.resize((size_t) kJobs * cpu::MAXT * kH);
    cpu::ExpertPool pool(7, false);
    std::vector<cpu::ExpertJobMulti> jobs[2];
    long calls = 0, experts = 0, bad = 0;
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::duration<double>(seconds)) {
        const int n = calls % 40 == 39 ? kJobs : 1 + (int) (g() % 10);
        const int most = 1 + (int) (g() % cpu::MAXT);
        for (int f = 0; f < 2; ++f) { jobs[f].assign((size_t) n, {}); std::fill(out[f].begin(), out[f].end(), -77.25f); }
        for (int e = 0; e < n; ++e) {
            const int id = (int) (g() % kExperts), nt = 1 + (int) (g() % (unsigned) most);
            for (int f = 0; f < 2; ++f) { jobs[f][(size_t) e].blob = (f ? bn : br)[(size_t) id].data(); jobs[f][(size_t) e].nt = nt; }
            for (int t = 0; t < nt; ++t) {
                const float* const a = &x[(size_t) (g() % kActs) * kH];
                for (int f = 0; f < 2; ++f) { jobs[f][(size_t) e].nact[t] = a; jobs[f][(size_t) e].out[t] = &out[f][((size_t) e * cpu::MAXT + (size_t) t) * kH]; }
            }
        }
        const auto ar = calls % 2 ? cpu::NativeArithmetic::Default : cpu::NativeArithmetic::WindowInvariant;
        if (mixed) {
            jobs[1][0].fmt = &rows;
            pool.run_split_multi_native(neuron, jobs[1].data(), n, ar);
            std::printf("FAILED: a call with blobs of both forms went through\n");
            return 1;
        }
        pool.run_split_multi_native(rows, jobs[0].data(), n, ar);
        if (calls % 60 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(22));
        pool.run_split_multi_native(neuron, jobs[1].data(), n, ar);
        if (std::memcmp(out[0].data(), out[1].data(), out[0].size() * 4) != 0 && bad++ < 5) std::printf("FAILED: call %ld, %d experts, at most %d tokens\n", calls, n, most);
        ++calls;
        experts += n;
    }
    std::printf("nano_byneuron_pool: %ld calls, %ld experts, %ld calls with other bits  %s\n", calls, experts, bad, bad == 0 && calls > 0 ? "PASS" : "FAIL");
    return bad == 0 && calls > 0 ? 0 : 1;
}
