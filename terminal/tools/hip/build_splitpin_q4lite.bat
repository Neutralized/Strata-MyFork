@echo off
rem 2026-12-04: q4_lite (Qwen4-35B-A3B) build of the split-pin tree on 0.2.26 (branch master-qwen4), own build dir. 2026-11-26: minimal build of strata.exe with the split-pin patch, steps 1-3 of build_windows.bat unchanged except:
rem   vswhere also finds a prerelease Visual Studio (VS 2026 Insiders on this PC); ROCm venv is used as installed (no pip);
rem   only the strata target, archs gfx1200;gfx1201, no vision, no split engine, no packaging.
setlocal EnableDelayedExpansion
for %%I in ("%~dp0..\..\..") do set "SRC=%%~fI"
set "STRATA_HIP_ARCHS=gfx1200;gfx1201"
set "ROCM_VENV=E:\Strata-build\.rocm-win"
set "BUILD_DIR=E:\Strata-build\build-hip-master-q4lite"
if not exist "%ROCM_VENV%\Scripts\rocm-sdk.exe" (echo ROCm venv not found in %ROCM_VENV% - install the TheRock wheels first & exit /b 1)
for /f "delims=" %%R in ('"%ROCM_VENV%\Scripts\rocm-sdk.exe" path --root') do set "ROCM=%%R"
if not exist "%ROCM%\lib\llvm\bin\clang++.exe" (echo ROCm has no compiler in "%ROCM%" & exit /b 1)
set "ROCM_F=%ROCM:\=/%"
set "BITCODE=%ROCM_F%/lib/llvm/amdgcn/bitcode"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VS="
if exist "%VSWHERE%" for /f "delims=" %%V in ('"%VSWHERE%" -latest -prerelease -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath') do set "VS=%%V"
if not defined VS (echo Visual Studio with the C++ workload is needed & exit /b 1)
echo Visual Studio: %VS%
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "HIP_PLATFORM=amd"
set "HIP_PATH=%ROCM%"
set "ROCM_PATH=%ROCM%"
set "PATH=%ROCM%\bin;%ROCM%\lib\llvm\bin;%PATH%"
if not exist "%BUILD_DIR%\build.ninja" (
  cmake -G Ninja -S "%SRC%\engine" -B "%BUILD_DIR%" -DCMAKE_BUILD_TYPE=Release ^
    -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF ^
    -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_GEOMETRY=q4_lite ^
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON "-DCMAKE_HIP_ARCHITECTURES=%STRATA_HIP_ARCHS%" ^
    "-DCMAKE_C_COMPILER=%ROCM_F%/lib/llvm/bin/clang.exe" "-DCMAKE_CXX_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" ^
    "-DCMAKE_HIP_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=%ROCM_F%" ^
    "-DCMAKE_PREFIX_PATH=%ROCM_F%" "-DCMAKE_HIP_FLAGS=--rocm-path=%ROCM_F% --rocm-device-lib-path=%BITCODE%" || exit /b 1
)
cmake --build "%BUILD_DIR%" --target strata || exit /b 1
echo BUILD OK
