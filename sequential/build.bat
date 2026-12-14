@echo off
rem build.bat -- build the sequential histogram equalization tools with MSVC.
rem Output: build\seq.exe and build\test_seq.exe
setlocal enabledelayedexpansion
cd /d "%~dp0"

rem ---- Locate a Visual Studio C++ toolchain --------------------------------
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo error: vswhere.exe not found. Install Visual Studio with the C++ workload.
    exit /b 1
)

set "VSDIR="
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (
    echo error: no Visual Studio C++ toolchain found.
    exit /b 1
)

call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (
    echo error: failed to initialise the MSVC environment.
    exit /b 1
)

if not exist build mkdir build
if not exist build\obj_seq mkdir build\obj_seq
if not exist build\obj_test mkdir build\obj_test

set "CFLAGS=/nologo /O2 /std:c++17 /EHsc /W3 /I include /I third_party"

echo Building build\seq.exe ...
cl %CFLAGS% /Fo:build\obj_seq\ /Fd:build\obj_seq\vc.pdb ^
   src\histeq_common.cpp src\image_io.cpp src\seq_main.cpp /Fe:build\seq.exe
if errorlevel 1 goto :fail

echo Building build\test_seq.exe ...
cl %CFLAGS% /Fo:build\obj_test\ /Fd:build\obj_test\vc.pdb ^
   tests\test_seq.cpp src\histeq_common.cpp src\image_io.cpp /Fe:build\test_seq.exe
if errorlevel 1 goto :fail

echo.
echo Build finished:
echo   build\seq.exe       sequential equalization
echo   build\test_seq.exe  unit tests
exit /b 0

:fail
echo.
echo Build failed.
exit /b 1
