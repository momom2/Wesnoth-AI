@echo off
rem D2 and D4 at the step-6,000 stop (d24_read.py, prereg.md): waits on its guard, then reads. Launch this file in the pinned worktree wt\d24code only (d24_read.py refuses a copy outside D24_REPO); Idle priority, 4 threads, the main checkout's CPU venv; the output (d24.json, d24.txt, d24_read.log) beside this file.
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
set OPENBLAS_NUM_THREADS=4
set PYTHONIOENCODING=utf-8
set PYTHONDONTWRITEBYTECODE=1
set D24_REPO=C:\Users\momom2\wt\d24code
set D24_RUN=C:\Users\momom2\wesnoth_runs\large_network\teaching
set D24_SCRATCH=C:\Users\momom2\wt\d24_state
cd /d "%~dp0"
start "" /b /low /wait "C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe" -u "%~dp0d24_read.py" >> "%~dp0d24_read.log" 2>&1
