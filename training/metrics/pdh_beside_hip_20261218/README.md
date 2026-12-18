# Windows' in-process readings beside the card (2026-12-18)

Since 0.53.1 the teaching reads Windows' GPU memory counters in its own
process before every step (`tools/pg_teach.py`, `card_memory`; PDH through
`scripts/windows_api.py`), and counts the display resets through the event
log's API after every step's gradient (`scripts/teach_local.py`,
`display_resets`). A PowerShell child read both before. The reading was
compared with Get-Counter's and Get-WinEvent's on the desktop, but never in
a process that holds a context on the card: the lane that built it had no
card, and its review asked for this check before the pin moves to it.

`pdh_beside_hip.py` holds a context and 1,024 MB on the card, takes 2,000
memory readings, every other one with a burst of kernels queued and not
waited for, and reads the resets every 50th. About a minute of the card.

    set HIP_VISIBLE_DEVICES=1
    set AMD_SERIALIZE_COPY=3
    <the ROCm venv>\python training\metrics\pdh_beside_hip_20261218\pdh_beside_hip.py --out <a new folder>

It runs with the teaching stopped (a STOP file in its directory, its tool
gone), in the pause before the restart that moves the pin to 0.53.1 or
later. Before it takes the card it reads whether the user's programs hold
it, by the runners' policy at the teaching's levels (25% of an engine,
5,100 MB), and while they do it exits with 2 and does not run.

**What decides:** every memory reading answers, none takes 1 s (the
teaching gives one 30 s), each finds this process's own memory on the
card, and no reset is counted: exit 0. Otherwise exit 1, and the in-process
readings do not go into the run until the cause is found.

**Result: passed (exit 0), 2026-12-18 at 18:45:33, 12 s,** right after
pause A and before the run went on (registered on `main` at 124af4a9),
from 62120b1f, with `HIP_VISIBLE_DEVICES=1` and `AMD_SERIALIZE_COPY=3`
under torch 2.14.0+rocm10.1.0:
- 2,000 memory readings, none missing: 0.35 ms at the median idle and
  0.31 ms with kernels queued, 0.82 ms at most;
- the process's own memory found in every one (1,203 to 1,310 MB; torch
  reserved 1,096 MB), the other programs' at 1,070 MB;
- 40 readings of the resets, 10.5 ms at the median and 11.2 ms at most,
  none counted.

The figures are in
`training/metrics/pause_a_20261218/result/pdh_beside_hip.json`. On a
reading that answers, this branch's calls are main's at b4717c21, so the
pass stands for departure 12's move too.
