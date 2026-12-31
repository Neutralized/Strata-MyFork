// tests/nano/nano_cpu_rows_standalone.hpp - the few engine functions the CPU row test and benchmark call, for a build from
// their one source file (NANO_ROWS_STANDALONE): the rows are those of src/kernels/cpu/nano_mx_rows.hpp, as in native_expert.cpp.
#pragma once
#include "../../src/kernels/cpu/nano_mx_rows.hpp"

#include <cpuid.h>

namespace strata::kernels::cpu {
bool cpu_avx2_ok() {
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d) || !((c >> 12) & 1u)) return false;   // FMA
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && ((b >> 5) & 1u);        // AVX2
}
void native_gu_rows(const NativeFmt& f, const uint8_t* b, const void* const* x, int nt, float* const* ff, int r0, int r1) {
    mx::nano_up_rows<NativeArithmetic::Default>(f, b, x, nt, ff, r0, r1);
}
void native_gu_rows_invariant(const NativeFmt& f, const uint8_t* b, const void* const* x, int nt, float* const* ff, int r0, int r1) {
    mx::nano_up_rows<NativeArithmetic::WindowInvariant>(f, b, x, nt, ff, r0, r1);
}
void native_down_rows(const NativeFmt& f, const uint8_t* b, const void* const* h, int nt, float* const* out, int r0, int r1) {
    mx::nano_down_rows<NativeArithmetic::Default>(f, b, h, nt, out, r0, r1);
}
void native_down_rows_invariant(const NativeFmt& f, const uint8_t* b, const void* const* h, int nt, float* const* out, int r0, int r1) {
    mx::nano_down_rows<NativeArithmetic::WindowInvariant>(f, b, h, nt, out, r0, r1);
}
void native_active(const NativeFmt& f, const void* const* h, int nt, NativeActive& a) { mx::nano_active(f, h, nt, a); }
void native_down_rows_active(const NativeFmt& f, const uint8_t* b, const void* const* h, int nt, const NativeActive& a, NativeArithmetic ar, float* const* out, int r0, int r1) {
    mx::nano_down_rows_active(f, b, h, nt, a, ar == NativeArithmetic::Default, out, r0, r1);
}
}  // namespace strata::kernels::cpu
