# The common strata.exe: one/launcher.cpp and one build of the engine per model shape (-DSTRATA_SHAPE, cmake/strata_shape.cmake).
# -DSTRATA_SHAPE_BUILDS=<folder>: holds the finished builds nano, q4_lite and flash_next.  E:\Strata-build\build.bat myfork does all of it.
cmake_minimum_required(VERSION 3.24)
project(strata_one LANGUAGES CXX)
set(STRATA_SHAPE_BUILDS "" CACHE PATH "folder with the builds nano, q4_lite, flash_next")
set(ROCM "" CACHE PATH "the ROCm the shapes were built with")
add_executable(strata launcher.cpp)
target_compile_features(strata PRIVATE cxx_std_17)
target_sources(strata PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/strata-utf8.manifest)
foreach(shape nano q4_lite flash_next)
  set(dir "${STRATA_SHAPE_BUILDS}/${shape}")
  set(libs strata strata_engine strata_prefill strata_spec strata_kernels strata_core strata_kernels_cpu strata_pf_own strata_quant)
  foreach(lib ${libs})
    target_link_libraries(strata PRIVATE "${dir}/${lib}.lib")
  endforeach()
endforeach()
target_link_libraries(strata PRIVATE "${ROCM}/lib/hipblas.lib" "${ROCM}/lib/rocblas.lib" "${ROCM}/lib/libhipblaslt.dll.a" "${ROCM}/lib/amdhip64.lib")
file(GLOB _builtins "${ROCM}/lib/llvm/lib/clang/*/lib/windows/clang_rt.builtins-x86_64.lib")
target_link_libraries(strata PRIVATE ${_builtins} delayimp)
# the ROCm math libraries lie in <package>\rocm\bin and are loaded on first use (cmake/strata_gpu_engine.cmake)
target_link_options(strata PRIVATE "LINKER:/DELAYLOAD:hipblas.dll" "LINKER:/DELAYLOAD:libhipblaslt.dll" "LINKER:/DELAYLOAD:rocblas.dll")
# two shapes with the same global name: the linker would take one of them without a word
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_custom_command(TARGET strata PRE_LINK VERBATIM
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_shapes.py ${ROCM}/lib/llvm/bin/llvm-nm.exe
          ${STRATA_SHAPE_BUILDS}/nano ${STRATA_SHAPE_BUILDS}/q4_lite ${STRATA_SHAPE_BUILDS}/flash_next)
