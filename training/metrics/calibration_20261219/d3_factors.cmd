@echo off
rem D3 from the calibration rows (d3_factors.py, numpy only): Idle priority, 4 threads, the repository's CPU venv.
rem Its output: d3_factors.txt and .json (d3_factors_game.* with --mode game), and the log d3_factors.log, appended.
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
set OPENBLAS_NUM_THREADS=4
set PYTHONIOENCODING=utf-8
set PYTHONDONTWRITEBYTECODE=1
cd /d "%~dp0"
start "" /b /low /wait "C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe" -u "%~dp0d3_factors.py" %* >> "%~dp0d3_factors.log" 2>&1
