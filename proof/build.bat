@echo off
REM Builds the prover, the checker and the training tools with MSVC (VS 2022 Build Tools).
REM Usage: build.bat [board size]          default 11, results go to build\
REM VCVARS defaults to the standard location; set VCVARS=... to override.

setlocal
set "SIZE=%~1"
if "%SIZE%"=="" set "SIZE=11"
if not defined VCVARS set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "PATH=C:\Program Files (x86)\Microsoft Visual Studio\Installer;%PATH%"
call "%VCVARS%"
if errorlevel 1 (
    echo ERROR: vcvars64.bat not found or failed: %VCVARS%
    exit /b 1
)
cd /d "%~dp0"
if not exist build mkdir build

REM /arch:AVX2 is needed for speed (any Intel CPU since 2013, any AMD Ryzen).
set "FLAGS=/nologo /std:c++20 /O2 /arch:AVX2 /EHsc /W3 /D_CRT_SECURE_NO_WARNINGS /DBN=%SIZE%"
cl %FLAGS% src\prove.cpp /Fo:build\ /Fe:build\prove%SIZE%.exe || exit /b 1
cl %FLAGS% src\batch.cpp /Fo:build\ /Fe:build\batch%SIZE%.exe || exit /b 1
cl %FLAGS% src\lessons.cpp /Fo:build\ /Fe:build\lessons%SIZE%.exe || exit /b 1
cl %FLAGS% /fp:fast src\train.cpp /Fo:build\ /Fe:build\train%SIZE%.exe || exit /b 1
cl %FLAGS% /fp:fast src\train_guide.cpp /Fo:build\ /Fe:build\train_guide%SIZE%.exe || exit /b 1
cl %FLAGS% tests\test_core.cpp /Fo:build\ /Fe:build\test_core%SIZE%.exe || exit /b 1
cl %FLAGS% src\check.cpp /Fo:build\ /Fe:build\check.exe || exit /b 1
echo.
echo === Build succeeded: build\prove%SIZE%.exe, build\check.exe ===
endlocal
