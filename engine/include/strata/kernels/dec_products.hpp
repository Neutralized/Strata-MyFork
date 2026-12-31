// dec_products.hpp - BF16 matrices times the F32 rows of a decode window, several matrices of one input in one launch.
//
// Generic: any width of whole 128-weight pieces (2,048 / 4,096 / 512 of Qwen4-35B; 2,560 / 6,144 / 640 of Flash-Next).  For RDNA's
// 32-lane waves; elsewhere (CUDA, gfx906) and in the Nano shape dec_products_ok is false and the callers keep their kernels.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// What becomes of a part's sum s (row r, token t) before it is stored in y[t * ldy + r].
enum DecOut : int {
    kDecPlain = 0,   ///< s
    kDecSigmoid,     ///< 1 / (1 + exp(-s))
    kDecSoftplus,    ///< softplus(s + a[r]) * b[r]: the recurrence's gate
    kDecSwiglu,      ///< silu(s) * (row r of w2 times the input): the activated row of a gated expert
    kDecScaled,      ///< s * sigmoid(a[t])
};

struct DecPart {
    const uint16_t* w = nullptr;    ///< [n_out][k] bf16
    const uint16_t* w2 = nullptr;   ///< kDecSwiglu only
    float* y = nullptr;
    int64_t ldy = 0;
    int n_out = 0;
    int out = kDecPlain;
    const float* a = nullptr;
    const float* b = nullptr;
};

inline constexpr int kDecParts = 6;

/// A width these kernels have.  The order in which a sum is added follows from the width alone: a token's result is the same bits in a
/// window of any size, in a launch of its own or beside other parts.
bool dec_products_ok(int64_t k);
/// parts[0 .. n) of the T rows x[t * ldx], one launch.  T: 1 .. kWindowMaxT (above 8 in slices).  y must not overlap x.
void dec_products(const DecPart* parts, int n, const float* x, int64_t ldx, int64_t k, int T, void* stream);

/// A router of 512 experts and its top 10 in one launch: logits [T][512] = w x, then ids and weights [T][10] as native_router_top10_multi
/// makes them, bit for bit.  The last block to finish its rows takes the top 10; *count (on the card) is 0 before and after.
struct DecRoute {
    const uint16_t* w = nullptr;   ///< [512][k] bf16
    const float* x = nullptr;      ///< [T][ldx]
    int64_t ldx = 0;
    float* logits = nullptr;
    int32_t* ids = nullptr;
    float* weights = nullptr;
    uint32_t* count = nullptr;
};
inline constexpr int kDecRouteMaxT = 5;   ///< from 6 tokens on the two launches are faster
bool dec_route_ok(int64_t k, int64_t n_expert, int64_t top);
void dec_route(const DecRoute& a, int64_t k, int T, void* stream);

}  // namespace strata::kernels
