# D2 and D4 at the step-6,000 stop: registration (2026-12-21)

Written on 2026-12-21 at about 07:45 local, with the run at step 5,610,
before any file these readings open exists: the step-6,000 checkpoint, its
averages' kept copies, and `state.pt` as the tool leaves it at step 6,000.
Both readings are in `training/metrics/gap_levers_20261219/levers.md`
("Cheap readings": D2 "from step 6,000", D4 "at a stop"). This file fixes
what each reads, how it is computed, its sanity bars and the words its
numbers get. Nothing here changes the run. Both are the improving
session's, on the CPU at Idle priority on 4 threads, through this folder's
guard (`d24_guard.py`) and wrapper (`d24_read.cmd`).

## When, and what is opened

**The stop.** At the sixth leg's end the tool writes `state.pt`, `pi.pt`,
`ema.pt` and the averages' `pi_ema_<decay>.pt` and their copies in
`ema/step_006000/`, and ends. The legs' runner then removes `LEG_OPEN`,
copies `pi.pt` to `legs/step_006000/pi.pt` and starts the leg's match in
`matches/step_006000/` (`scripts/teach_legs_local.py:439`, `:459-466`,
`:578-581`). Pause G's STOP is written once the match has started, and the
run stands through that match and the averages' match (item 17 of
`docs/large_network_prereg_20261204.md`).

**The guard's GO**, read every 60 s from files' standing and times only
(no file of the run's is opened to decide):
1. `matches/step_006000/` is a folder;
2. `legs/step_006000/pi.pt` and `ema/step_006000/pi_ema_0.99.pt` stand;
3. `LEG_OPEN` does not stand (the tool has ended);
4. `STOP` stands (the run cannot start a leg; it is never opened);
5. `log.jsonl`, `state.pt` and `pi.pt` were last written no later than
   `legs/step_006000/pi.pt` (the tool wrote nothing after the leg's end).

**END** (nothing more is read, and the output says why): `LEG_OPEN`
stands again after `matches/step_006000/` appeared, or `log.jsonl` was
written after `legs/step_006000/pi.pt` (a later leg has started), or the
deadline passes (2026-12-22, 12:00).

**At GO:** `log.jsonl` is read once (D2's and D4's rows). `state.pt` is
copied to a folder outside the run's (`%USERPROFILE%\wt\d24_state\`), and
the five conditions are read again after the copy, with `state.pt`'s size
and time unchanged. The copy is read, then deleted. The kept copies
`legs/step_006000/pi.pt`, `ema/step_006000/pi_ema_0.99.pt` and
`pi_ema_0.998.pt` are read in place: nothing writes them again. No file
in the run's folder is opened at any other time. Every load is
`weights_only=True`.

## D2. The distance from the weights to their average

**What.** D2 = ‖`legs/step_006000/pi.pt` − `ema/step_006000/pi_ema_0.99.pt`‖
over the trained parameters, the 188 tensors of D1
(`wesnoth_ai.param_groups.named_model_parameters` of the network built
from the first checkpoint; the buffers are left out), summed in float64 as
`tools/pg_adam_step.py`'s `squares` and `norm`, with its `group_norms`.

**The scale.** X = D2 / u × 0.229, where u is the root mean square of
`log.jsonl`'s `update_norm` over steps 5,801 to 6,000. This is D1's
scaling (`training/metrics/calibration_20261219/d1_distance.py`,
`at_step_norm_0229_over_1000`) at the averages' span, and the scale of the
references' column "X(0.99 avg) at run's step"
(`training/metrics/gap_levers_20261219/v3_walk.txt`).

**The references** (levers.md, D2), for a flat loss:
- pure noise: 6.5 to 6.7 (6.2 with successive gradients cancelling at
  0.35, `v3_walk.txt`);
- a constant part of 0.001 of the whitened gradient's energy: 7.3;
- of 0.01: about 11;
- of 0.04: about 16;
- every step one way: 22.7.

**The words, by X:**
- **under 6.0:** shorter than every simulated case. The weights come back
  toward their average within about 100 steps (curvature or cancellation
  at that span).
- **6.0 to 7.0:** the jitter about the average is pure noise's, as D1 read
  over 1,000 steps.
- **7.0 to 11:** a small persistent part beside the jitter, between 0.001
  and 0.01 of the energy.
- **11 or more:** a constant part of 0.01 or more. That is at odds with
  D1's 22 (under pure noise's 30 to 32), and is said so and not explained
  away.

**Also reported, no words:** the groups' norms and the trunk's share of
D2²; the same distance to `pi_ema_0.998.pt` and its X. The 0.998 average
is not at its steady state at step 6,000: it started at step 5,200, and
0.998^800 = 0.20 of its weight is still on its start.

**Sanity bars** (a failed bar is said first, and the reading is not given
its words):
- both checkpoints' `teaching.step` is 6,000;
- the 188 names hold in both, with equal shapes;
- 200 of 200 rows 5,801 to 6,000 stand in `log.jsonl`.

## D4. Adam's second moments

**What.** From the copy of `state.pt` at step 6,000: for each trained
tensor i, its state's `exp_avg` m, `exp_avg_sq` v and `step` t_i, with
β1 = 0.9, β2 = 0.999 and ε = 1e-8 (`tools/pg_adam_step.py:49`; the tool's
optimizer is `torch.optim.Adam` over the 188 tensors in `names`' order,
`tools/pg_teach.py:343-344`). Per coordinate:
- v̂ = v / (1 − β2^t_i);
- the update the state gives, in learning rates: û = (m / (1 − β1^t_i)) /
  (√v̂ + ε). This is torch's Adam step divided by the learning rate.

The counts, each over the 159,959,355 trained coordinates, overall and
per group (`wesnoth_ai.param_groups.group_of`):
1. **No state:** tensors the optimizer never stepped (their gradient was
   always none).
2. **Never a gradient:** v = 0 exactly.
3. **ε at 10% of the denominator or more:** v > 0 and √v̂ < 10 ε.
4. **Idle:** |û| < 1e-3. Counts 1 and 2 are in it (û is 0 there); count 3
   is not, since a small v can carry a large û. An active coordinate's û
   has a root mean square near 0.2. One with no gradient for k steps keeps
   about 0.9^k of its m and 0.999^k of its v, so it reads idle after about
   50 steps without one. The share an active coordinate falls there by
   chance (the floor) is reported beside it: 2 × 1e-3 × 0.3989 / s, with
   s the group's root mean square of û over its coordinates with
   |û| ≥ 1e-3, as for a normal law.
5. **The root mean squares of û:** over all coordinates (r_all), and over
   those with |û| ≥ 1e-3 (r_active), against pure noise's 0.229.

**The words:**
- **ε (A2 §C, "Adam's ε is not large against the second moments").** If
  count 3 is under 1% of every group's coordinates that have a gradient
  (outside count 2), A2's finding is confirmed. Otherwise the groups past
  1% are named, with their shares.
- **Idle coordinates (levers.md, D4).** f = count 4's share of all
  coordinates, less the floor:
  - **f of 5% or more:** idle coordinates are a material part of r's
    shortfall below 0.229 (the simulation's "8% dead" case, with v's lag,
    gives 0.193);
  - **2% to 5%:** a minor part;
  - **under 2%:** not a part. r's shortfall is then v's lag or
    cancellation, which D5's cosine would separate.

**Sanity bars:**
- the copy's size equals `state.pt`'s, and `state.pt`'s size and time did
  not change across the copy;
- the state's `step` is 6,000, and its `names` are D2's 188 names in order;
- no t_i exceeds 6,000;
- **the state gives the logged step.** For every group whose tensors all
  have t_i = 6,000, the learning rate times ‖û‖ over the group equals
  `log.jsonl`'s `update_norms` for that group at step 6,000 within a
  relative 1e-3, and so does the whole when every tensor has
  t_i = 6,000. The logged update is the float32 difference of the weights
  across the step (`tools/pg_teach.py:532-546`), so the two differ only by
  rounding. Groups with a tensor below 6,000 are listed beside, with both
  numbers and no bar.

## Cost, and what is not done

- D2 loads three checkpoints of 640 MB and D4 one state of 1.9 GB, on the
  CPU at Idle on 4 threads, during the leg's match. D1 took 0.3 to 0.5 s a
  pair after its loads, so both should take a minute or two.
- If the guard ENDs, nothing is read at this stop. D4 then waits for a
  later stop, and D2 can be read from a later leg's kept copies.
- Neither reading changes anything in the run. They feed levers.md's
  order (levers 1 and 2: an average of the weights and a lowered rate),
  which is the user's to act on.

## Files

- `d24_guard.py`: the guard (standard library only).
- `d24_math.py`: D2's distance and D4's counts on tensors.
- `d24_read.py`: waits on the guard, reads, writes `d24.json` and
  `d24.txt`.
- `d24_read.cmd`: Idle priority, 4 threads, the repository's CPU venv.
- `d24_checks.py` and `d24_checks.cmd`: the guard and the counts on a
  fake run folder and a small Adam; their output is `d24_checks.log`.

## Changes before any reading

1. 2026-12-21, 0.57.12: `d24_test.py` and `d24_tests.cmd` became
   `d24_checks.py` and `d24_checks.cmd`. The old name matched pytest's
   `*_test.py`, so CI's suite collected the script, which exits when
   `D24_REPO` is not set, and main's run 50743725909 failed. Nothing
   read, computed or decided changes.
