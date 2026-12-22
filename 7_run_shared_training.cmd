@echo off
rem Shared models: one model per architecture for all 6 datasets. 5 models x 3 seeds = 15 fits.
rem   * Progress:             8_show_shared_progress.cmd   (read-only, open and close it any time)
rem   * Logs:                 logs\shared_runner.log and runs\shared\logs\worker*.log
rem   * Stop after the current fits: create an empty file runs\shared\STOP
rem   * Closing this window stops the training at once. Starting this file again resumes every
rem     unfinished fit from its last completed epoch.
rem   * At the end the tables are written to results_shared\ (RESULTS_SHARED.md).
title ECG shared models - TRAINING (closing this window stops training; start again to resume)
cd /d "%~dp0"
set PYTHONUTF8=1
set CUBLAS_WORKSPACE_CONFIG=:4096:8
if not exist "runs\shared_pilot\PASSED.json" (
  echo Short pilot first...
  ".venv\Scripts\python.exe" -u -m shared.run pilot
)
echo Training 15 shared fits (5 models x 3 seeds, each on all 6 datasets).
echo Watch progress with 8_show_shared_progress.cmd. Closing this window stops training; start again to resume.
echo.
".venv\Scripts\python.exe" -u -m shared.run full
set RC=%ERRORLEVEL%
echo.
if "%RC%"=="0" (echo ALL 15 SHARED FITS FINISHED. Results: results_shared\RESULTS_SHARED.md) else (echo Runner ended with exit code %RC%: not every fit finished. Start this file again to resume.)
pause
