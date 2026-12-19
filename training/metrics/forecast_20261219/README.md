# A forecast of the fifth leg's match (2026-12-19, before it plays)

The arithmetic behind the prereg's entry "2026-12-19, 11:10: a forecast
of the fifth leg's match, written before it plays"
(`docs/large_network_prereg_20261204.md`). Information, not a stopping
rule: nothing ends the teaching.

- `kl_rows.csv`: a frozen copy of the teaching's `log.jsonl` (step,
  decisions, `teacher_kl`, time) for steps 1 to 4,530, written by
  `s1_windows.py` at 10:38. Every other script reads it, so they
  reproduce whatever the run logs later.
- `s1_windows.py` to `s7_fixes.py`: the windows, the reproduction of the
  2026-12-18 16:00 forecast, the curves, their checks, the entry's
  numbers, details, and the fixes after the check below. Each `.txt` is
  its output.
- `verify/`: an independent re-derivation (its own code, `vdata.py`),
  including the hindcast at the forecast's own horizon that moved the
  central value from +23 to +8.

Run each from its folder with the repository's CPU venv, at Idle
priority (`start /low /wait`), one thread: numpy and scipy only, a few
seconds each. Re-run on 2026-12-19 at 11:09 after lint fixes: every
output the same to the byte as the `.txt` beside it.
