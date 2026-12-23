// tests/nano/nano_pass2_sampler.cu - nano_bits_parity's part "pass2": the sampler that leaves out what min_p cuts, by the block maxima of the
// arg-max launch before it (sample_tokens_known_max), against sample_tokens: the same picks, and the time of both.
#include "nano_pass2.hpp"
#include "nano_joined.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"

namespace sk = strata::kernels;
using namespace strata::nano::nk;

int nano_pass2_sampler() {
    nano_pass2::Rig g;
    const int R = 16;
    const float inf = std::numeric_limits<float>::infinity();
    const char* names[] = {"normal", "flat (hundreds survive)", "peaks", "few values", "all equal", "largest is a zero", "all negative", "odd values", "infinities and NaN", "one candidate, none", "at the cut", "huge"};
    int cut_runs = 0;
    for (int nv : {262144, 131072, 262140, 100003, 5000, 40}) {
        const size_t N = (size_t) R * nv;
        void* ws = g.alloc(sk::argmax_rows_scratch_bytes(R)); uint32_t* fl = (uint32_t*) g.alloc((size_t) R * sk::kNonfiniteBlocks * 4);
        int32_t *o = (int32_t*) g.alloc((size_t) R * 4), *am = (int32_t*) g.alloc((size_t) R * 4);
        for (int c = 0; c < (int) (sizeof names / sizeof names[0]); ++c) {
            auto v = g.gen(N, 2.0f, c == 3 ? 1 : c == 7 ? 2 : c == 8 ? 3 : 0);
            for (size_t i = 0; i < N; ++i) {
                float& x = v[i]; const uint32_t r = g.rng(); const size_t row = i / nv, n = i % nv;
                if (c == 1) x *= 0.2f;
                if (c == 2 && r % (row < 8 ? 20000u : 3000u) == 0) x += 9.0f;
                if (c == 4) x = -3.5f;
                if (c == 5) x = r % 50 == 0 ? (r & 256 ? 0.0f : -0.0f) : -std::fabs(x);
                if (c == 6) x = -std::fabs(x) - 20.0f;
                if (c == 8 && row % 2) x = std::isinf(x) && x > 0 ? 3.0f : x;   // (+inf left in the even rows)
                if (c == 9) x = row % 2 ? (r & 1 ? -inf : std::nanf("")) : n == (size_t) nv / 3 ? -7.0f : r & 1 ? -inf : std::nanf("");
                if (c == 10) x = n == (size_t) (row * 977 % nv) ? 12.5f : 12.5f + std::log(0.005f) + (float) ((int) (r % 9) - 4) * 4.8e-7f - (r % 512 ? 4.0f : 0.0f);
                if (c == 11) x *= 1e36f;
            }
            const float* l = g.up(v);
            const sk::RowBlockMaxima mx = nano_argmax_finite_maxima(ws, nv);
            for (int rows : {1, 3, R}) for (int p_ = 0; p_ < 12; ++p_) {
                sk::SamplerParams p;
                const float mp[12] = {0.005f, 0.005f, 0.005f, 0.05f, 1.0f, 0.5f, 1e-30f, 1e-39f, 0.0f, 0.005f, 1.5f, 0.005f};
                p.min_p = mp[p_]; p.top_p = p_ == 9 ? 0.95f : 1.0f; p.top_k = p_ == 1 ? 20 : p_ == 3 ? 1 : p_ == 5 ? 64 : 0; p.temperature = p_ == 2 ? 30.0f : p_ == 5 ? 0.6f : 1.0f; p.gumbel = p_ == 11;
                p.seed = g.rng(); p.counter = g.rng();
                nano_argmax_finite_rows(l, rows, nv, fl, ws, am, g.st);   // as a window: its maxima, then the sampler, on one stream
                g.same(names[c], {{o, (size_t) rows * 4, g.RAW, nullptr}}, [&] { sk::sample_tokens(l, rows, nv, nullptr, 0, p, o, g.st); }, [&] { sk::sample_tokens_known_max(l, rows, nv, mx, p, o, g.st); });
                cut_runs += mx.keys != nullptr;
            }
            {   // many draws of one row set: every survivor is drawn some time
                sk::SamplerParams p; p.min_p = 0.005f; p.top_p = 1.0f; p.top_k = 0; p.seed = 7;
                nano_argmax_finite_rows(l, R, nv, fl, ws, am, g.st);
                const int D = 40; int32_t *a = (int32_t*) g.alloc((size_t) R * D * 4), *b = (int32_t*) g.alloc((size_t) R * D * 4);
                for (int d = 0; d < D; ++d) { p.counter = (uint64_t) d * R; sk::sample_tokens(l, R, nv, nullptr, 0, p, a + d * R, g.st); sk::sample_tokens_known_max(l, R, nv, mx, p, b + d * R, g.st); }
                const auto x = g.result({{a, (size_t) R * D * 4, g.RAW, nullptr}}), y = g.result({{b, (size_t) R * D * 4, g.RAW, nullptr}});
                if (x != y) { ++g.bad; std::printf("pass2 sampler, %s, %d logits: draws differ\n", names[c], nv); }
            }
            if (nv == 262144 && c <= 2) for (int rows : {1, 2, 3}) {
                sk::SamplerParams p; p.min_p = 0.005f; p.top_p = 1.0f; p.top_k = 0;
                nano_argmax_finite_rows(l, rows, nv, fl, ws, am, g.st);
                const double t0 = g.us([&](int) { sk::sample_tokens(l, rows, nv, nullptr, 0, p, o, g.st); }), t1 = g.us([&](int) { sk::sample_tokens_known_max(l, rows, nv, mx, p, o, g.st); });
                std::printf("pass2 sampler us, %-24s T %d: %.1f -> %.1f\n", names[c], rows, t0, t1);
            }
        }
        g.release();
    }
    g.report("sampler");
    if (cut_runs == 0) { ++g.bad; std::printf("pass2 sampler: no shape had its maxima\n"); }
    return g.bad;
}
