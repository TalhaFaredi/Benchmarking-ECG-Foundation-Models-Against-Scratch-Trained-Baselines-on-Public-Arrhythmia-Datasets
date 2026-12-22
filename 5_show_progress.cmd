@echo off
rem Live progress of the study (read-only: it never changes or slows the training).
rem Shows: runner alive or not, jobs done / running / failed, GPU and RAM use, what every worker is
rem doing (job, epoch, step, loss, validation score), a seed x dataset x model grid with the test
rem macro-F1 of finished fits, and the latest events. Add "pilot" to watch the pilot instead.
title ECG study - progress (closing this window does NOT stop training)
cd /d "%~dp0"
mode con: cols=165 lines=56 >nul 2>&1
set PYTHONUTF8=1
".venv\Scripts\python.exe" -m study.monitor %*
