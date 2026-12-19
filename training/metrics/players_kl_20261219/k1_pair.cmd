@echo off
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
set OPENBLAS_NUM_THREADS=4
set RAYON_NUM_THREADS=4
set PYTHONIOENCODING=utf-8
set PYTHONDONTWRITEBYTECODE=1
set K1_REPO=C:\Users\momom2\Desktop\perso\projects\wesnoth_ai
set K1_RUNS=C:\Users\momom2\wesnoth_runs
cd /d "%~dp0"
set K1ARGS=%*
set K1ARGS=%K1ARGS: =_%
set K1LOG=%~dp0k1_pair_%K1ARGS%.log
start "" /b /low /wait "C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe" -u "%~dp0k1_pair.py" %* > "%K1LOG%" 2>&1
