// include/strata/nano/trunk_format.hpp - the FP8 form of a trunk file's matrices (--trunk-gguf): NemoChonk-Nano's official dense weights.
//
// The file holds, in BF16 and under the trunk's own tensor names, the matrices the model is served with in FP8 (E4M3, a power of two as the
// scale of every 32 inputs, as it was trained); these are packed when they are loaded, without any loss.  The two small matrices of the DSA
// layers' indexer that are multiplied in one launch with FP8 ones are in it too and stay BF16.
//
//   a row of K values (a multiple of 128): K bytes E4M3  s eeee mmm  |  K / 32 signed bytes e
//   weight = h * 2^e with h the fp16 number  s 0 eeee mmm 0000000  (its denormals are E4M3's: they count)
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_TRUNK_HD __host__ __device__ __forceinline__
#else
#define STRATA_TRUNK_HD inline
#endif

namespace strata::nano {

inline constexpr uint32_t kTrunkFp8 = 0x5046;   ///< QMat::type; not a GGUF type, raw readers refuse it

STRATA_TRUNK_HD constexpr size_t trunk_fp8_row_bytes(int K) { return (size_t) K + (size_t) K / 32; }

/// Two E4M3 bytes (bits 0-7 and 8-15) as two fp16 numbers h
STRATA_TRUNK_HD uint32_t trunk_fp8_pair(uint32_t a) {
    const uint32_t two = (a & 0xFFu) | (a & 0xFF00u) << 8;
    return (two & 0x00800080u) << 8 | (two & 0x007F007Fu) << 7;
}

/// One row of K BF16 values into the FP8 form at `out` (trunk_fp8_row_bytes(K) bytes).  False: a value is not E4M3 in its block
inline bool trunk_fp8_pack_row(const uint8_t* in, int K, uint8_t* out) {
    bool exact = true;
    for (int b = 0; b < K / 32; ++b) {
        uint16_t v[32];
        std::memcpy(v, in + (size_t) b * 64, 64);
        uint32_t top = 0;
        for (uint16_t x : v) top = (x & 0x7FFFu) > top ? (x & 0x7FFFu) : top;
        const int e = (int) (top >> 7);                             // the block's largest exponent gets the code 15
        const bool plain = e >= 1 && e <= 254;                      // no BF16 denormal as the largest, no infinity, no NaN
        for (int i = 0; i < 32; ++i) {
            const uint32_t mag = v[i] & 0x7FFFu, sign = (uint32_t) v[i] >> 8 & 0x80u;
            uint32_t code = 0;
            if (mag != 0) {
                const int c = 15 - (e - (int) (mag >> 7));          // its code of the exponent
                const uint32_t m = 128u | (mag & 127u);             // 1.7 bits
                const int cut = c >= 1 ? 4 : 5 - c;                 // bits below the mantissa's last
                exact = exact && plain && mag >= 128u && cut < 9 && (m & ((1u << cut) - 1u)) == 0;
                code = cut >= 9 ? 0 : c >= 1 ? (uint32_t) c << 3 | (m >> 4 & 7u) : m >> cut;
            }
            out[b * 32 + i] = (uint8_t) (sign | code);
        }
        out[K + b] = (uint8_t) (int8_t) (top == 0 ? 0 : e - 127);
    }
    return exact;
}

}  // namespace strata::nano
