@echo off
rem Builds xLamina with Visual Studio 2022 Build Tools (or a full VS) and the CUDA toolkit.
rem Override the locations with the VS and CUDA_PATH environment variables. XL_BUILD names the build folder
rem (default build; tools\package.cmd builds the release in build-release).
setlocal
if "%VS%"=="" (
  if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VS=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools"
  if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set "VS=%ProgramFiles%\Microsoft Visual Studio\2022\Community"
  if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" set "VS=%ProgramFiles%\Microsoft Visual Studio\2022\Professional"
)
if "%CUDA_PATH%"=="" (
  for /d %%d in ("%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v13.*") do set "CUDA_PATH=%%d"
)
if "%VS%"=="" ( echo Visual Studio 2022 not found; set VS & exit /b 10 )
if "%CUDA_PATH%"=="" ( echo CUDA toolkit not found; set CUDA_PATH & exit /b 11 )
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 10
set "PATH=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%CUDA_PATH%\bin;%PATH%"
if "%QT_DIR%"=="" (
  rem the newest installed Qt 6, by version number (by name 6.11 would sort before 6.8)
  for /f "delims=" %%d in ('powershell -NoProfile -Command "Get-ChildItem C:\Qt -Directory -Filter 6.* | Where-Object { Test-Path ($_.FullName + '\msvc2022_64\lib\cmake\Qt6') } | Sort-Object { [version]$_.Name } | Select-Object -Last 1 -ExpandProperty FullName"') do set "QT_DIR=%%d\msvc2022_64"
)
cd /d "%~dp0.."
rem extra arguments go to the configure step, e.g. tools\build.cmd -DXLAMINA_RAW=OFF
if "%XL_BUILD%"=="" set "XL_BUILD=build"
cmake -S . -B %XL_BUILD% -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="%QT_DIR%" %*
if errorlevel 1 exit /b 20
cmake --build %XL_BUILD%
