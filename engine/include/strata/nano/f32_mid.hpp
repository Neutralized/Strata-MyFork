// strata/nano/f32_mid.hpp - STRATA_NANO_F32_MID: NemoChonk-Nano without the bf16 roundings in the middle of a computation (default on;
// 0: every step rounds as UP does, the old bits).
//   everywhere: the mix of the three residual streams goes into its norm as the F32 sum; an expert's clamped ReLU^2 squares the F32 value
//               (cards and CPU alike), rounded once at the end
//   windows and prompts (matrix cores): the layers' updates of the residual streams, the SSM's decay / beta inputs and its output stay F32, and the
//               shared expert's activation runs inside its up projection
//   windows (up to 8 rows): the inner rows of the shared expert and the dense layer stay F32 between their two products
#pragma once
#include <cstdlib>

namespace strata::nano {
inline int g_f32_mid = -1;   ///< tests: -1 the switch, 0 / 1
inline bool f32_mid() {
    static const bool on = [] { const char* e = std::getenv("STRATA_NANO_F32_MID"); return e == nullptr || e[0] != '0'; }();
    return g_f32_mid < 0 ? on : g_f32_mid != 0;
}
/// STRATA_NANO_ACT_F16: the 16-bit rows between the kernels (the inputs of every matrix product, the convolution's state, a picture's embeddings, the
/// final h) hold fp16 instead of bf16 - the same bytes, 11 bits of mantissa instead of 8 - and a prompt's Q8_0 weights are dequantized to fp16.
/// Set once by set_act_f16 (nano_dsa.cu) before anything is allocated; false: bf16, the old bits.
inline bool g_act_f16 = false;
bool set_act_f16(bool on);   ///< false: a card or a switch here leaves a kernel that reads bf16 only (nothing is changed then)
}  // namespace strata::nano
