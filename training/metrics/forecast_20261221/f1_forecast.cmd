@echo off
rem The forecast of the sixth leg (f1_forecast.py): Idle priority, one thread, the repository's CPU venv.
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set PYTHONIOENCODING=utf-8
set PYTHONDONTWRITEBYTECODE=1
cd /d "%~dp0"
start "" /b /low /wait "C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe" -u "%~dp0f1_forecast.py" > "%~dp0f1_forecast.txt" 2>&1
