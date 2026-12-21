@echo off
rem The torch-free tests: the gates on stand-in folders and the reading's torch-free half on made-up data.
rem Outputs: c1_guardtest.log, c1_posttest.log. Neither imports torch (each checks it).
rem The gates' test also reads the code's identity in K1_REPO (git, read only) and the guard's reading of
rem the real run in K1_RUNS (read only, by the guard's safe reads).
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
set OPENBLAS_NUM_THREADS=4
set PYTHONIOENCODING=utf-8
set PYTHONDONTWRITEBYTECODE=1
set K1_REPO=C:\Users\momom2\wt\c1code
set K1_RUNS=C:\Users\momom2\wesnoth_runs
cd /d "%~dp0"
start "" /b /low /wait "C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe" -u "%~dp0c1_guardtest.py" --repo "%K1_REPO%" --runs "%K1_RUNS%" > "%~dp0c1_guardtest.log" 2>&1
start "" /b /low /wait "C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe" -u "%~dp0c1_posttest.py" --repo "%K1_REPO%" > "%~dp0c1_posttest.log" 2>&1
