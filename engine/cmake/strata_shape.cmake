# -DSTRATA_SHAPE=<name>: this build is one part of the common strata.exe (one/CMakeLists.txt), not a program of its own.
#
# The kernels are compiled for fixed sizes, so every model shape is a whole engine.  To lie in one program next to the others it gets its own
# name for `namespace strata` (every symbol of the engine is in it) and for main(), and `strata` becomes a static library.
# Empty (the default): the program of its own, as before.
set(STRATA_SHAPE "" CACHE STRING "part of the common strata.exe: nano, q4_lite or flash_next (empty: a program of its own)")
if(STRATA_SHAPE)
  if(NOT STRATA_SHAPE STREQUAL STRATA_GEOMETRY)
    message(FATAL_ERROR "STRATA_SHAPE=${STRATA_SHAPE} but the geometry is ${STRATA_GEOMETRY}")
  endif()
  add_compile_definitions(strata=strata_${STRATA_SHAPE})
  # The prompt GEMMs' entry points (src/prefill/wmma_gemm.h) are global functions: without a name per shape the linker would take one
  # shape's code for all three without a word.  one/check_shapes.py looks for any other name that two shapes share.
  foreach(_fn strata_pf_gemm_f16 strata_pf_gemm_f16_ld strata_pf_hcdown_bf16 strata_pf_hcdown_exact_bf16 strata_pf_padded_gemm_available
              strata_wmma_gemm_bf16 strata_wmma_gemm_f16 strata_wmma_gemm_parts strata_wmma_gemm_relu2)
    add_compile_definitions(${_fn}=${_fn}_${STRATA_SHAPE})
  endforeach()
endif()
