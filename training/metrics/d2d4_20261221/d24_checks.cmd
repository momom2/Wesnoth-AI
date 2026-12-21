@echo off
rem The checks of d24_guard.py, d24_math.py and d24_read.py (d24_checks.py, torch on the CPU), on the code of the checkout this file is in: Idle priority, 4 threads; the output in d24_checks.log.
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
set OPENBLAS_NUM_THREADS=4
set PYTHONIOENCODING=utf-8
set PYTHONDONTWRITEBYTECODE=1
for %%I in ("%~dp0..\..\..") do set "D24_REPO=%%~fI"
cd /d "%~dp0"
start "" /b /low /wait "C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe" -u "%~dp0d24_checks.py" > "%~dp0d24_checks.log" 2>&1
