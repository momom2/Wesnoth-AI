@echo off
rem One verification script at Idle priority on one thread, the repository's CPU venv.
rem Usage: run_idle.cmd <script.py> <output.txt>
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set PYTHONIOENCODING=utf-8
start "" /b /low /wait "C:/Users/momom2/Desktop/perso/projects/wesnoth_ai/.venv/Scripts/python.exe" -u "%~dp0%1" > "%~dp0%2" 2>&1
