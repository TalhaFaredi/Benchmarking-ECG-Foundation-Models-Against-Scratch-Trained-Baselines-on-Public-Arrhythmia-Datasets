@echo off
rem Paper tables (Markdown, LaTeX, CSV), figures and results\RESULTS.md from the finished fits.
rem Runs automatically at the end of training; can be run at any time (also on partial results).
title ECG study - report
cd /d "%~dp0"
set PYTHONUTF8=1
set CUBLAS_WORKSPACE_CONFIG=:4096:8
".venv\Scripts\python.exe" -m study.report %*
echo.
echo Report: results\RESULTS.md   tables: results\tables\   figures: results\figures\
pause
