# Where the time goes, and what a step learns: five readings of 2026-12-28

Made for the work while the user is away (`docs/work_plan_20261228.md`). Each
read the project's own code, logs and records, at main 0.64.0, beside the run
and without the card. In every report a number is marked as measured, computed
or estimated.

| report | what it answers |
|---|---|
| `pass-time.md` | where the backward pass and the teaching's step spend the card's time, and what each lever would give with the same gradient |
| `play-time.md` | the play, the matches and the pauses of a round; a turn read as one sequence; reading progress for less |
| `kernels.md` | what the kernels reach of the card's peak, why, and the designs that would do better, with the two-minute readings that decide between them |
| `earlier-designs.md` | what was tried in the project for self-play's lesson, and what is still open |
| `algorithm.md` | what self-play's step computes, its signal and its noise over the small network's 1,040 rounds, why those rounds levelled off, and the levers in order |

Their programs and data (scripts, disassembled kernels, two prototypes of the
attention) are on the desktop, in `C:/Users/momom2/wesnoth_runs/surveys_20261228/`,
with the six surveys of the literature that `docs/literature_20261228.md`
summarises.

**Corrections to earlier records,** found by these readings:

- The products' rates of 2026-12-15 (`docs/large_network_prereg_20261204.md`,
  "6.4 forward, 9.6 backward, 7.7 together") left out 66 rows a decision: they
  are 7.7, 11.5 and 9.2 TFLOP/s.
- The gradient norms of the trial round of 2026-12-25 are 95% the win
  estimate's head, so they say little of the policy's lesson.
- The fused loop's gain for its norms is 0.45 ms for each add-and-norm, of which
  a layer has two (`local_gpu_20261028`, line 177, has it as 0.52 ms a layer).
