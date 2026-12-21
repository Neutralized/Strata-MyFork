@echo off
rem WP1 parity harness (tests/nano): builds nano_parity.exe into E:\Strata-build\build-nano-parity with the ROCm toolchain of
rem build_nano_hip.bat.  Optional argument: a target (default nano_parity).
setlocal EnableDelayedExpansion
set "SRC=E:\Strata-build\src-nano\engine\tests\nano"
set "ROCM_VENV=E:\Strata-build\.rocm-win"
set "BUILD_DIR=E:\Strata-build\build-nano-parity"
set "TARGET=nano_parity"
if not "%~1"=="" set "TARGET=%~1"
for /f "delims=" %%R in ('"%ROCM_VENV%\Scripts\rocm-sdk.exe" path --root') do set "ROCM=%%R"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "delims=" %%V in ('"%VSWHERE%" -latest -prerelease -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath') do set "VS=%%V"
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "ROCM_F=%ROCM:\=/%"
set "HIP_PLATFORM=amd"
set "HIP_PATH=%ROCM%"
set "ROCM_PATH=%ROCM%"
set "PATH=%ROCM%\bin;%ROCM%\lib\llvm\bin;%PATH%"
if not exist "%BUILD_DIR%\build.ninja" (
  cmake -G Ninja -S "%SRC%" -B "%BUILD_DIR%" -DCMAKE_BUILD_TYPE=Release ^
    "-DCMAKE_C_COMPILER=%ROCM_F%/lib/llvm/bin/clang.exe" "-DCMAKE_CXX_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" ^
    "-DCMAKE_HIP_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=%ROCM_F%" ^
    "-DCMAKE_PREFIX_PATH=%ROCM_F%" "-DCMAKE_HIP_FLAGS=--rocm-path=%ROCM_F% --rocm-device-lib-path=%ROCM_F%/lib/llvm/amdgcn/bitcode" || exit /b 1
)
cmake --build "%BUILD_DIR%" --target %TARGET%
if errorlevel 1 (echo NANO PARITY BUILD FAILED & exit /b 1)
echo NANO PARITY BUILD OK
