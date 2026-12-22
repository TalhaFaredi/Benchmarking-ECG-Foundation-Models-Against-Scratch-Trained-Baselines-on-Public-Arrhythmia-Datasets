@echo off
rem Pilot: every dataset x model trains 3 epochs of 8 steps and is evaluated on small subsets
rem (about 5 minutes), then every model's speed and memory is measured. The full study only
rem starts after a pilot has passed with exactly the current code and data (runs\pilot\PASSED.json).
title ECG study - PILOT
cd /d "%~dp0"
set PYTHONUTF8=1
set CUBLAS_WORKSPACE_CONFIG=:4096:8
".venv\Scripts\python.exe" -u -m study.run pilot
set RC=%ERRORLEVEL%
echo.
if "%RC%"=="0" (echo PILOT PASSED) else (echo PILOT FAILED, exit code %RC% - see runs\pilot\FAILED.json and runs\pilot\logs)
pause
