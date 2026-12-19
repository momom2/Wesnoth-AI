@echo off
rem Runs one script of this folder at Idle priority on one thread.
rem Usage: run_low.cmd <script.py> <output.txt> [one argument]
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set PYTHONIOENCODING=utf-8
start "" /b /low /wait "C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe" -u "%~dp0%1" %3 > "%~dp0%2" 2>&1
