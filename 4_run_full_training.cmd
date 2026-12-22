@echo off
rem The full study: 5 models x 6 datasets x 3 seeds = 90 fits, two at a time on the GPU.
rem   * Progress:             5_show_progress.cmd   (read-only, open and close it any time)
rem   * Logs:                 logs\full_runner.log and runs\full\logs\worker*.log
rem   * Stop after the current fits: create an empty file runs\full\STOP
rem   * Closing this window stops the training at once. Starting this file again resumes every
rem     unfinished fit from its last completed epoch, with identical results.
rem   * At the end the paper tables are written to results\ (RESULTS.md).
title ECG study - TRAINING (closing this window stops training; start again to resume)
cd /d "%~dp0"
set PYTHONUTF8=1
set CUBLAS_WORKSPACE_CONFIG=:4096:8
echo ECG study: training 90 fits (5 models x 6 datasets x 3 seeds).
echo Watch progress with 5_show_progress.cmd. Closing this window stops training; start again to resume.
echo.
".venv\Scripts\python.exe" -u -m study.run full
set RC=%ERRORLEVEL%
echo.
if "%RC%"=="0" (echo ALL 90 FITS FINISHED. Results: results\RESULTS.md) else (echo Runner ended with exit code %RC%: not every fit finished. Start this file again to resume.)
pause
