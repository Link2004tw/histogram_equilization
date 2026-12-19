@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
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
echo Building build\omp.exe ...
cl /nologo /O2 /MD /D_CRT_SECURE_NO_WARNINGS /Fo:build\ /Fe:build\omp.exe /clr Source.cpp
if errorlevel 1 (
    echo.
    echo Build failed.
    exit /b 1
)
echo Build finished: build\omp.exe
exit /b 0