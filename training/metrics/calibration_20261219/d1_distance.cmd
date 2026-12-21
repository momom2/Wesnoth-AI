@echo off
rem D1 (d1_distance.py): the distance between the legs' checkpoints. Idle priority, 4 threads, the repository's CPU venv.
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
set OPENBLAS_NUM_THREADS=4
set RAYON_NUM_THREADS=4
set PYTHONIOENCODING=utf-8
set PYTHONDONTWRITEBYTECODE=1
set K1_REPO=C:\Users\momom2\wt\c1code
set K1_RUNS=C:\Users\momom2\wesnoth_runs
cd /d "%~dp0"
start "" /b /low /wait "C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe" -u "%~dp0d1_distance.py" >> "%~dp0d1_distance.log" 2>&1
