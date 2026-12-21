@echo off
rem D2 and D4 at the step-6,000 stop (d24_read.py, prereg.md): waits on its guard, then reads. Idle priority, 4 threads, the repository's CPU venv; the output in d24_read.log.
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
set OPENBLAS_NUM_THREADS=4
set PYTHONIOENCODING=utf-8
set PYTHONDONTWRITEBYTECODE=1
set D24_REPO=C:\Users\momom2\Desktop\perso\projects\wesnoth_ai
set D24_RUN=C:\Users\momom2\wesnoth_runs\large_network\teaching
set D24_SCRATCH=C:\Users\momom2\wt\d24_state
cd /d "%~dp0"
start "" /b /low /wait "C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe" -u "%~dp0d24_read.py" >> "%~dp0d24_read.log" 2>&1
