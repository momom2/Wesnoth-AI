#!/bin/bash
# Runs one a1_*.py of this folder at Idle priority on one thread (run_low.cmd)
# and appends its start time and duration to jobs.log.
# Usage: bash run.sh a1_x.py a1_x.txt
D=C:/Users/momom2/wt/audit_20261218/gap_levers_20261219
st=$(date +%H:%M:%S); t0=$(date +%s%N)
cmd //c "C:\\Users\\momom2\\wt\\audit_20261218\\gap_levers_20261219\\run_low.cmd" "$1" "$2"
rc=$?
t1=$(date +%s%N)
echo "$st  $(( (t1-t0)/1000000 )) ms  rc=$rc  $1 -> $2" >> $D/jobs.log
cat "$D/$2"
