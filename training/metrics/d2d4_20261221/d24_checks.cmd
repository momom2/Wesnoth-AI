@echo off
rem The tests of d24_guard.py and d24_math.py (d24_checks.py, torch on the CPU): Idle priority, 4 threads; the output in d24_checks.log.
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
set OPENBLAS_NUM_THREADS=4
set PYTHONIOENCODING=utf-8
set PYTHONDONTWRITEBYTECODE=1
set D24_REPO=C:\Users\momom2\Desktop\perso\projects\wesnoth_ai
cd /d "%~dp0"
start "" /b /low /wait "C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe" -u "%~dp0d24_checks.py" > "%~dp0d24_checks.log" 2>&1
