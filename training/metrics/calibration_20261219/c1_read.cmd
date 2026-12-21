@echo off
rem The calibration reading (c1_read.py): Idle priority, 4 threads, the repository's CPU venv.
rem Its log, appended, beside it: c1_read_<the arguments, spaces, colons and slashes as _>.log.
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
set OPENBLAS_NUM_THREADS=4
set RAYON_NUM_THREADS=4
set PYTHONIOENCODING=utf-8
set PYTHONDONTWRITEBYTECODE=1
set K1_REPO=C:\Users\momom2\wt\c1code
set K1_RUNS=C:\Users\momom2\wesnoth_runs
cd /d "%~dp0"
set C1ARGS=%*
if not defined C1ARGS set C1ARGS=probe
set C1ARGS=%C1ARGS: =_%
set C1ARGS=%C1ARGS::=_%
set C1ARGS=%C1ARGS:\=_%
set C1ARGS=%C1ARGS:/=_%
set C1LOG=%~dp0c1_read_%C1ARGS%.log
start "" /b /low /wait "C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe" -u "%~dp0c1_read.py" %* >> "%C1LOG%" 2>&1
