@echo off
rem run_tests.bat -- build if needed, then run the unit and CLI tests.
setlocal
cd /d "%~dp0.."

if not exist build\seq.exe goto :build
if not exist build\test_seq.exe goto :build
goto :tests

:build
call build.bat
if errorlevel 1 exit /b 1

:tests
echo.
echo === Unit tests ===
pushd build
test_seq.exe
set "UNIT=%errorlevel%"
popd
if not "%UNIT%"=="0" goto :fail

echo.
echo === Brief 4x4 example through the command line ===
build\seq.exe tests\data\4x4_in.pgm build\4x4_out.pgm --max-level 20 --quiet
if errorlevel 1 goto :fail
fc /b build\4x4_out.pgm tests\expected\4x4.expected.pgm >nul
if errorlevel 1 (
    echo FAIL: 4x4 CLI output differs from the expected PGM.
    goto :fail
)
echo PASS: 4x4 CLI output is byte-identical to the expected PGM.

echo.
echo === Determinism: two runs must produce the same checksum ===
build\seq.exe "..\Data\Input\Albert Einstein.jpg" build\run_a.png --quiet
if errorlevel 1 goto :fail
build\seq.exe "..\Data\Input\Albert Einstein.jpg" build\run_b.png --compare build\run_a.png --quiet
if errorlevel 1 goto :fail
echo PASS: repeated runs match.

echo.
echo All tests passed.
exit /b 0

:fail
echo.
echo TESTS FAILED.
exit /b 1
