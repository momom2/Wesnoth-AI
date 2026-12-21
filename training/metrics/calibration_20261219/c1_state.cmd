@echo off
rem The guard's reading of the real run, once (c1_guard.py run as a script; stdlib only, no torch, under a second).
rem It prints one line to stdout: the reading's state (go, wait or end) and why, the summary's, and the run's
rem last logged step. It opens log.jsonl only by the guard's safe reads.
set PYTHONIOENCODING=utf-8
set PYTHONDONTWRITEBYTECODE=1
set K1_REPO=C:\Users\momom2\wt\c1code
set K1_RUNS=C:\Users\momom2\wesnoth_runs
cd /d "%~dp0"
start "" /b /low /wait "C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe" -u "%~dp0c1_guard.py"
