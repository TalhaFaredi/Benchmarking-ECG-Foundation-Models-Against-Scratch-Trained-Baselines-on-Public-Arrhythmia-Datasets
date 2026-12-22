@echo off
rem Live progress of the shared-model training (read-only: it never changes the training).
title ECG shared models - progress (closing this window does NOT stop training)
cd /d "%~dp0"
mode con: cols=150 lines=42 >nul 2>&1
set PYTHONUTF8=1
".venv\Scripts\python.exe" -m shared.monitor %*
