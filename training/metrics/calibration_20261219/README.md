# The calibration reading (2026-12-19 to 2026-12-21)

How much of each network's KL to the players on the probe's held-out games
is calibration (a temperature fixes it) and how much is ranking (none
does), how often its greedy decode picks the players' action, and, from
the same rows, which factor of an action holds the student's gap to s1040
(D3 of `training/metrics/gap_levers_20261219/levers.md`). D1 of the same
file (how far the weights moved between legs) ran here too. Information
for the run session only: nothing here is a strength claim or changes the
run.

**Result (2026-12-21; `prereg.md`, "Result"):**
- The students' gap is ranking, not calibration: no temperature lowers
  their KL (C 0.000 ± 0.001 at step 4,000 and 0.001 ± 0.002 at step
  5,000, best tau 1.01 to 1.02). Their laws are twice as spread as the
  players', and sharpening them raises the KL.
- Their greedy decode picks the players' action 0.14 to 0.15 less often
  than s1040's, between the registered lines. No PURE match at the
  reference's decode is recommended from it.
- D3: 83% of the student's gap lies in moves, 57% of that in which hex
  and 41% in which unit. Not heavy on the hex as registered, so lever 4
  gets no reason from it.
- D1 (2026-12-20): the weights moved about 22 over each 1,000 steps,
  under the 30 to 32 of pure jitter (`d1_distance.json`; levers.md, D1).

**Files:**
- `prereg.md`: the registration, written before any reading and amended
  before each reading it changes (each section says when, and the run's
  step), then the result. It was kept outside git until 2026-12-20,
  23:40, and committed then, before the probe's rows of the students
  existed.
- The code (`c1_*.py`, `d1_distance.py`, `d3_factors.py`, the `.cmd`
  wrappers), its tests and their logs, the readings, the summaries, the
  per-decision rows (`c1_rows/`), and `jobs.log` (each job's times).
  The stored laws (`.npz`) are not tracked; `prereg.md` lists their
  sha256.
