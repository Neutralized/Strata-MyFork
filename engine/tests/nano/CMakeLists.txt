# tests/nano/CMakeLists.txt - WP1 parity harness for NemoChonk-Nano's layer math (src/nano) against the unmodified upstream
# kernels (UP, src-nemochonk-base, linked from its prebuilt HIP library build-nemochonk-hip-base/nemochonk_core.lib).
# Standalone project (the engine build has STRATA_BUILD_TESTS=OFF): tests/nano/build_nano_parity.bat configures and builds it.
#
# Both sides are compiled with UP's HIP flags (hip/CMakeLists.txt), so code that is the same must give the same bits.
cmake_minimum_required(VERSION 3.24)
project(nano_parity LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_ARCHITECTURES "gfx1200;gfx1201" CACHE STRING "")
enable_language(HIP)
find_package(hip CONFIG REQUIRED)
find_package(hipblas CONFIG REQUIRED)

get_filename_component(_engine "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(UP_ROOT "E:/Strata-build/src-nemochonk-base/engine" CACHE PATH "unmodified upstream engine")
set(UP_LIB "E:/Strata-build/build-nemochonk-hip-base/nemochonk_core.lib" CACHE FILEPATH "UP nemochonk_core (HIP, gfx1200;gfx1201)")

set(_up_flags -w -O3 -freciprocal-math -ffp-contract=fast -fno-math-errno -fgpu-flush-denormals-to-zero)

# ---- ours: src/nano kernels + blocks, main engine include tree and hip_compat
file(TO_CMAKE_PATH "${_engine}/include/strata/hip_compat/cuda_runtime.h" _nano_force)
set(_nano_srcs ${_engine}/src/nano/nano_kernels.cu ${_engine}/src/nano/nano_block.cu ${_engine}/src/nano/nano_dsa.cu ${_engine}/src/nano/nano_q8x.cu ${_engine}/src/nano/nano_trunk.cu ${_engine}/src/nano/nano_planes.cu ${_engine}/src/nano/nano_rows.cu ${_engine}/src/nano/nano_joined.cu ${_engine}/tests/nano/nano_select_before.cu)
set_source_files_properties(${_nano_srcs} PROPERTIES LANGUAGE HIP)
add_library(nano_layers STATIC ${_nano_srcs})
target_include_directories(nano_layers BEFORE PUBLIC "${_engine}/include/strata/hip_compat")
target_include_directories(nano_layers PUBLIC "${_engine}/include" "${_engine}/src/nano")
target_compile_definitions(nano_layers PUBLIC STRATA_USE_HIP=1 STRATA_NANO=1 NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
target_compile_options(nano_layers PUBLIC "$<$<COMPILE_LANGUAGE:HIP>:-include>" "$<$<COMPILE_LANGUAGE:HIP>:${_nano_force}>"
                                          "$<$<COMPILE_LANGUAGE:CXX>:-include>" "$<$<COMPILE_LANGUAGE:CXX>:${_nano_force}>")
target_compile_options(nano_layers PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:${_up_flags}>")
target_link_libraries(nano_layers PUBLIC hip::host roc::hipblas)
# the Qwen4 engine's linear kernels nano_q8_linear calls (native_mmvq, dequant_bf16, strata_wmma_gemm_bf16), from the engine
# build of this tree (build_nano_hip.bat): build the engine first
set(STRATA_LIB_DIR "E:/Strata-build/build-hip-nano" CACHE PATH "engine build of src-nano (strata_*.lib)")
target_link_libraries(nano_layers PUBLIC "${STRATA_LIB_DIR}/strata_prefill.lib" "${STRATA_LIB_DIR}/strata_kernels.lib"
                                         "${STRATA_LIB_DIR}/strata_core.lib" "${STRATA_LIB_DIR}/strata_quant.lib")

# ---- UP side: a reference block built from UP's own kernels (nc_kernels.cuh), compiled against UP's include tree
file(TO_CMAKE_PATH "${UP_ROOT}/include/strata/hip_compat/cuda_runtime.h" _up_force)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/up_ref.cu PROPERTIES LANGUAGE HIP)
add_library(nano_up_ref STATIC ${CMAKE_CURRENT_SOURCE_DIR}/up_ref.cu)
target_include_directories(nano_up_ref BEFORE PRIVATE "${UP_ROOT}/include/strata/hip_compat")
target_include_directories(nano_up_ref PRIVATE "${UP_ROOT}/src/nemochonk" "${UP_ROOT}/include" "${UP_ROOT}")
target_compile_definitions(nano_up_ref PRIVATE STRATA_USE_HIP=1 STRATA_WMMA_GFX11=1 NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
target_compile_options(nano_up_ref PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:-include>" "$<$<COMPILE_LANGUAGE:HIP>:${_up_force}>"
                                           "$<$<COMPILE_LANGUAGE:HIP>:${_up_flags}>")
target_link_libraries(nano_up_ref PUBLIC "${UP_LIB}" hip::host roc::hipblas)

# ---- the harness
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/nano_parity.cu PROPERTIES LANGUAGE HIP)
add_executable(nano_parity ${CMAKE_CURRENT_SOURCE_DIR}/nano_parity.cu)
target_compile_options(nano_parity PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:${_up_flags}>")
target_link_libraries(nano_parity PRIVATE nano_layers nano_up_ref)
if(WIN32)
  target_link_libraries(nano_parity PRIVATE dxgi ws2_32)
endif()
