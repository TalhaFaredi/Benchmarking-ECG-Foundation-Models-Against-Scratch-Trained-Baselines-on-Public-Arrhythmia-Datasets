@echo off
rem Builds the preprocessed 10 s windows in cache\<dataset>\ from the raw PhysioNet files in datasets\.
rem Already done for all six datasets; run again only to rebuild (optionally name datasets: mitdb svdb ...).
rem Rebuilding changes the data fingerprint, so the pilot must be run again afterwards.
title ECG study - prepare data
cd /d "%~dp0"
set PYTHONUTF8=1
".venv\Scripts\python.exe" -u -m study.prepare %*
echo.
echo Data preparation ended with exit code %ERRORLEVEL%. Summary: cache\summary.json
pause
