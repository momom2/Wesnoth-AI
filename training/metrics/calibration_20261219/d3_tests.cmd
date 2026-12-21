@echo off
rem The tests of d3_factors.py (d3_factorstest.py, numpy only): Idle priority, 4 threads; the output in d3_factorstest.log.
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
set OPENBLAS_NUM_THREADS=4
set PYTHONIOENCODING=utf-8
set PYTHONDONTWRITEBYTECODE=1
cd /d "%~dp0"
start "" /b /low /wait "C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe" -u "%~dp0d3_factorstest.py" > "%~dp0d3_factorstest.log" 2>&1
