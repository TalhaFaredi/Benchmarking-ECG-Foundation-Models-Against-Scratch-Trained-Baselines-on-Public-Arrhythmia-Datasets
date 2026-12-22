@echo off
rem Unit and integration tests of the study code (about 1 minute; uses the GPU and the data cache).
rem Output is also written to logs\tests.log.
title ECG study - tests
cd /d "%~dp0"
set PYTHONUTF8=1
set CUBLAS_WORKSPACE_CONFIG=:4096:8
".venv\Scripts\python.exe" tests\run_all.py
set RC=%ERRORLEVEL%
echo.
if "%RC%"=="0" (echo ALL TESTS PASSED) else (echo TESTS FAILED, exit code %RC% - see above or logs\tests.log)
pause
