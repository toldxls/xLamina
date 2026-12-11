@echo off
rem Builds xLamina and runs its automated tests (tests\xltest.cpp): the frame flags, then a whole job on a stack the
rem test makes itself (alignment, B and C, Check frames), about half a minute on one GPU.
rem   tools\test.cmd            run the tests; the outputs' hashes are compared with tests\reference.txt
rem   tools\test.cmd --update   accept the outputs as they are now: write their hashes to tests\reference.txt
rem   tools\test.cmd --no-gpu   the frame flags only
setlocal
cd /d "%~dp0.."
call tools\build.cmd
if errorlevel 1 exit /b 1
build\tests\xltest.exe --ref tests\reference.txt %*
