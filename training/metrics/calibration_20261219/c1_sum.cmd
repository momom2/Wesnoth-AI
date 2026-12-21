@echo off
rem The calibration reading's summary (c1_sum.py, numpy, no torch): Idle priority, 4 threads.
rem It waits while a reading holds c1_read.lock or the guard's summary reading is not GO (K1_RUNS).
rem Its output: c1_sum.txt, or c1_sum_<the arguments>.txt (e.g. --mode game).
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
set OPENBLAS_NUM_THREADS=4
set PYTHONIOENCODING=utf-8
set PYTHONDONTWRITEBYTECODE=1
set K1_REPO=C:\Users\momom2\wt\c1code
set K1_RUNS=C:\Users\momom2\wesnoth_runs
cd /d "%~dp0"
set C1OUT=%~dp0c1_sum.txt
set C1ARGS=%*
if not defined C1ARGS goto run
set C1ARGS=%C1ARGS: =_%
set C1ARGS=%C1ARGS::=_%
set C1ARGS=%C1ARGS:\=_%
set C1ARGS=%C1ARGS:/=_%
set C1OUT=%~dp0c1_sum_%C1ARGS%.txt
:run
start "" /b /low /wait "C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe" -u "%~dp0c1_sum.py" %* > "%C1OUT%" 2>&1
