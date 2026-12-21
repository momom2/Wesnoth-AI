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
`:578-581`). Pause G's STOP is written once the match has started. At the
match's end the runner writes its line in `legs.json`, logs the match's
line in `runner.log` (`:532-540`), finds the STOP at its next start of a
part, logs "STOP found" (`:553-555`) and ends. The run stands through the
averages' match (item 17 of `docs/large_network_prereg_20261204.md`).

**The guard's GO**, read every 60 s from files' standing and times, from
`runner.log` (which the runner only appends to and nothing replaces) and,
once the runner has ended, from `legs.json`:
1. `runner.log` holds the step-6,000 match's own line (`:534`, "match at
   step 6000: ... Elo against the reference", or `:539`'s WARNING for a
   match without all its games; run_match's lines, which share the prefix
   "match at step 6000:", do not count), then "STOP found: not starting
   the next part" (`:554`), and no leg's line ("leg to step N:") after it;
2. `matches/step_006000/` is a folder, and `legs/step_006000/pi.pt` stands;
3. `LEG_OPEN` does not stand (with condition 2 met, a `LEG_OPEN` is an
   END, below, so this condition is enforced as one);
4. `STOP` stands (it is never opened);
5. `log.jsonl`, `state.pt` and `pi.pt` were last written no later than
   `legs/step_006000/pi.pt` (the tool wrote nothing after the leg's end);
6. `legs.json`'s last line is the step-6,000 match's.

**END** (nothing more is read, and the output says why): a leg's line in
`runner.log` after the step-6,000 match's line, `LEG_OPEN` standing with
`matches/step_006000/`, or `log.jsonl` written after
`legs/step_006000/pi.pt` (a tool started after the leg's end), or the
deadline (2026-12-22, 12:00).

**Before the wait,** the reader imports everything it reads with, from
the pinned worktree, and refuses to start from a copy of itself outside it
or when a file it imports, or the run's `runner.log`, does not stand: a
bad setup fails at once, not after hours of waiting.

**At GO:** `log.jsonl` is read once (D2's and D4's rows). The four inputs,
`state.pt` first, then `legs/step_006000/pi.pt`,
`ema/step_006000/pi_ema_0.99.pt` and `pi_ema_0.998.pt`, are copied to a
folder outside the run's (`%USERPROFILE%\wt\d24_state\`), each to a
temporary name and then renamed. Each is copied in chunks of 64 MB, and
the guard is read before every chunk: at the first reading that is not GO,
or one that fails, the source is closed and nothing is read. The guard is
read again after the copies, and each input's size and time must be
unchanged; otherwise nothing is read. Only the copies are read. They are
deleted at the end on every path the process lives through, and their
folder with them once empty; a kill or a restart of the machine skips
that, and the reader's next start removes such stale copies before it
copies.

**What could write the inputs next.** GO's condition 1 comes only after
`legs.json` holds the step-6,000 match's line, so the runner's next leg
targets step 7,000. Its first act is to remove the STOP (the session's,
by hand or by pause G's fallbacks), which the next chunk's reading sees.
Then the runner writes `LEG_OPEN` and logs "leg to step 7000:" before
the tool starts; the tool loads `state.pt` and its games, and can write
only after its first gradient: a halt then saves `state.pt` and exports
`pi.pt` and the averages at step 6,000, rewriting
`ema/step_006000/pi_ema_*.pt` (`tools/pg_teach.py:598-605`,
`tools/pg_ema.py:379-382`); after step 6,001 a STOP, a room exit or the
30-minute save write `state.pt`. On Windows a file open for reading
cannot be replaced by a rename, so a copy under way when such a write
comes would fail it. The guard read before each chunk keeps the source
open for one chunk at most after the first sign of a relaunch, against
the minutes before a relaunched tool can write. No file in the run's
folder is opened at any other time. Every load is `weights_only=True`.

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
- pure noise: 6.7; with successive gradients cancelling, 6.5 at 0.2 and
  6.2 at 0.35 (`v3_walk.txt`);
- a constant part of 0.001 of the whitened gradient's energy: 7.3
  (this line and the next two are `lv_adam_walk.txt`'s, rescaled);
- of 0.01: about 10.8;
- of 0.04: about 16;
- every step one way: 22.7.

**The words, by X:**
- **under 6.0:** shorter than every case in `v3_walk.txt`. The weights
  come back toward their average within about 100 steps (curvature or
  cancellation at that span).
- **6.0 to 6.6:** at or below pure noise's 6.7, as mild cancellation
  (6.5 at 0.2, 6.2 at 0.35) or a restoring force at this span would
  give. The references had a flat loss, so they do not say which.
- **6.6 to 7.0:** at pure noise's level (6.7), consistent with no
  curvature at this span.
- **7.0 to 11:** a persistent part beside the jitter, up to about 0.01 of
  the energy (0.001 reads 7.3, 0.01 about 10.8, pure noise 6.7).
- **11 or more:** a constant part of 0.01 or more. That is at odds with
  D1's 22 (under pure noise's 30 to 32), and is said so and not explained
  away.

X is one reading with no standard error, and the references are single
simulations. An X within 0.2 of a line (6.0, 7.0 or 11; 0.2 itself
included) is read at the line, its words say so, and D2 is read again at
the step-7,000 stop before anything is acted on. 6.6 only splits the
words between two readings of the same level; it is no line.

**Also reported, no words:** the groups' norms and the trunk's share of
D2²; the same distance to `pi_ema_0.998.pt` and its X; each average's
updates, start step and mean age (`teaching.ema` of its kept copy). The
0.998 average is not at its steady state at step 6,000: with the warm-up
(`tools/pg_ema.py`, `WARMUP` 2) it was a plain mean for its first 498
updates, so after 800 its mean age is about 362 steps, against 499 at its
steady state.

**Sanity bars** (a failed bar is said first, and the reading is not given
its words):
- both checkpoints' `teaching.step` is 6,000;
- the 0.99 average is at its steady state: its kept copy's mean age is at
  least 98 steps (99 at steady state; an average started again late in the
  leg would sit closer to the weights and read short);
- the 188 names hold in both, with equal shapes (a shape that differs is a
  failed bar, written as one);
- 200 of 200 rows 5,801 to 6,000 stand in `log.jsonl`;
- the 0.998 average's step, names and shapes are bars too: a fault there
  is a fault in what the run wrote at the stop, so D2 gets no words, its
  0.99 distance still reported; a missing 0.998 copy is only reported.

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
3. **ε at 1/11 of the denominator or more:** v > 0 and √v̂ < 10 ε
   (levers.md's "exp_avg_sq under 10 ε" is read as √v̂ < 10 ε: v itself
   under 1e-7 would count ordinary coordinates).
4. **Idle:** |û| < 1e-3. Counts 1 and 2 are in it (û is 0 there); count 3
   is in it only where its û is under 1e-3, since a small v can carry a
   large û. A moving coordinate is one with |û| ≥ 1e-3. An active coordinate's û
   has a root mean square near 0.2. One with no gradient for k steps keeps
   about 0.9^k of its m and 0.999^k of its v, so it reads idle after about
   50 steps without one. The share an active coordinate falls there by
   chance (the floor) is reported beside it: 2 × 1e-3 × 0.3989 / s, with
   s the group's root mean square of û over its coordinates with
   |û| ≥ 1e-3, as for a normal law.
5. **The root mean squares of û at step 6,000:** over all coordinates
   (r_all), and over the moving ones (r_active), against pure noise's
   0.229. They are one step's, which moves a lot from step to step (r
   from 0.148 to 0.216 over 60 steps near step 4,900), so they are
   reported with no words. The words' r is the window's: r̄ = the root
   mean square of `log.jsonl`'s `update_norm` over steps 5,801 to 6,000
   (D2's u) over lr × √N, N the trained coordinates.
6. **Steps not taken:** per group, Σ n_i (1 − t_i / 6,000) over its
   coordinates, a tensor with no state counting all its steps. Torch's
   Adam leaves a tensor with no gradient untouched, so a tensor that
   skipped steps may hold an earlier step's û, and counts 3 and 4 and the
   root mean squares read it as it stands.

**The words:**
- **ε (A2 §C, "Adam's ε is not large against the second moments").** The
  words are on count 3 among the moving coordinates, the ones whose step
  ε could damp: A2 itself expects idle rows under ε. If that count is
  under 1% of every group's moving coordinates, A2's finding is confirmed.
  Otherwise the groups past 1% are named, with their shares. Count 3 in
  all, and its share of the coordinates with a gradient, are reported.
- **Idle coordinates (levers.md, D4).** f = count 4's share of all
  coordinates, less the floor, is reported. The words are on the idle
  coordinates' part of r̄'s shortfall below 0.229. An idle coordinate's û
  is about 0, so r̄² ≈ (1 − f) r_M², with r_M the moving coordinates' r,
  r_M = r̄ / √(1 − f) (f taken as 0 if negative; the floor's coordinates
  count as moving). The shortfall 0.229 − r̄ splits into r_M − r̄ (the
  idle coordinates' part) and 0.229 − r_M (the moving coordinates' part).
  With p the idle part's share of the shortfall:
  - **p of 50% or more:** idle coordinates carry most of it;
  - **20% to 50%:** a material part;
  - **5% to 20%:** a minor part;
  - **under 5%:** not a part. The shortfall is then in the coordinates
    that move: v's lag, cancellation (D5's cosine would separate it),
    gradients that lapsed for under about 50 steps, or ε's damping.

  With r̄ at or above 0.229 there is no shortfall to split; within 0.01
  under it, the shortfall is too small to split; with r_M above 0.229,
  the idle coordinates carry all of it and the moving ones read above
  pure noise. The words say which. When the steps not taken (count 6) are
  1% or more of the whole, the words add it. The printed shares are
  truncated, not rounded (49.96% prints 49%), so a printed share never
  sits past a threshold its words are under.

**Sanity bars:**
- the copy's size equals `state.pt`'s, and `state.pt`'s size and time did
  not change across the copy;
- the state's `step` is 6,000, and its `names` are D2's 188 names in order
  (when D2 could not build its names, the state's own are used, and that
  is a failed bar: the names were not checked);
- the state's learning rate is the row's at step 6,000;
- 200 of 200 rows 5,801 to 6,000 stand in `log.jsonl` (r̄'s window), each
  with the state's learning rate (r̄ divides by one learning rate);
- no t_i exceeds 6,000;
- **the state gives the logged step.** For every group whose tensors all
  have t_i = 6,000, the learning rate times ‖û‖ over the group equals
  `log.jsonl`'s `update_norms` for that group at step 6,000 within a
  relative 1e-3, and so does the whole when every tensor has
  t_i = 6,000. The logged update is the float32 difference of the weights
  across the step (`tools/pg_teach.py:532-546`), so the two differ only by
  rounding. Groups with a tensor whose t_i is under 6,000 are listed
  beside, with no bar: the state's number there is lr × ‖û‖ over the
  group, which may hold an earlier step's update, and is not compared. A
  tensor with no state has no t_i; its û and its logged update are both
  0, so its group stays in the bar. When no group qualifies, the bar
  fails.

## Cost, and what is not done

- The copies take about 3.8 GB of `C:` for the reading's length (1.5 TB
  free on 2026-12-21). D2 loads three checkpoints of 640 MB and D4 one
  state of 1.9 GB, on the CPU at Idle on 4 threads, after the leg's match.
  D1 took 0.3 to 0.5 s a pair after its loads, so both should take a
  minute or two after the copies.
- If the guard ENDs, nothing is read at this stop. D4 then waits for a
  later stop, and D2 can be read from a later leg's kept copies.
- A reading that fails is written as such in `d24.json` and `d24.txt`
  (its error, or the bar that failed), beside the other reading.
- Neither reading changes anything in the run. They feed levers.md's
  order (levers 1 and 2: an average of the weights and a lowered rate),
  which is the user's to act on.

## Files

- `d24_guard.py`: the guard (standard library only).
- `d24_math.py`: D2's distance and D4's counts on tensors.
- `d24_read.py`: waits on the guard, reads, writes `d24.json` and
  `d24.txt`.
- `d24_read.cmd`: Idle priority, 4 threads, the main checkout's CPU venv.
  It is launched from a worktree of its own at the commit that armed it
  (`%USERPROFILE%\wt\d24code`), so the reader's own files and the code it
  imports are that commit's, whatever `main` does; its output
  (`d24.json`, `d24.txt`, `d24_read.log`) lands beside it there and is
  copied here when recorded.
- `d24_checks.py` and `d24_checks.cmd`: the guard on a fake run folder,
  the counts on a small Adam, the guarded copy and the start's refusals,
  and four dry runs of `d24_read.py` on a fake run folder whose
  checkpoints are a tiny network's in the run's layout, on the code of the
  checkout the wrapper is in; their output is `d24_checks.log` (the one
  tracked here is from `main`'s checkout; the same checks pass in the
  worktree before the reader is armed).

## Changes before any reading

1. 2026-12-21, 0.57.12: `d24_test.py` and `d24_tests.cmd` became
   `d24_checks.py` and `d24_checks.cmd`. The old name matched pytest's
   `*_test.py`, so CI's suite collected the script, which exits when
   `D24_REPO` is not set, and main's run 50743725909 failed. Nothing
   read, computed or decided changes.
2. 2026-12-21, 0.57.15, from a read-only review of the code and this file
   (run safety, and the math against torch's Adam), at step 5,721, before
   any file these readings open exists:
   - GO comes once the runner has ended after the leg's match (condition
     1, read from `runner.log`, and condition 6, `legs.json`), not once
     `LEG_OPEN` is gone. `LEG_OPEN` stands only while a tool runs in the
     copies-in-queue mode, so a tool run serialized could have met the old
     conditions; and a relaunch for step 6,000 again (a match stopped
     while waiting for the card) rewrites the kept copies, which this
     file had said nothing writes again.
   - All four inputs are copied out before anything is read, and only the
     copies are read. GO no longer needs the 0.99 average's copy: without
     it D2 fails its bar and gets no words, and D4 is read.
   - END also on a leg's line in `runner.log` after the step-6,000
     match's line.
   - A reading that fails (an error, or a shape that differs) is written
     as such, beside the other reading; the copies are deleted on every
     path; an error outside the readings is written and the reader returns
     1.
   - D2: the 0.99 average's mean age is a bar (at least 98 steps); each
     average's updates, start step and mean age are reported; an X within
     0.2 of a line is read at the line; the words' text and the
     references' sources are corrected; the 0.998 average's sentence is
     corrected (its warm-up, not 0.998^800).
   - D4: the idle words are on the idle coordinates' part of r's
     shortfall, not on f (f = 5% lowers r by only about 2.5%, about 10% of
     the shortfall from 0.229 to 0.18); count 6, the steps not taken, is
     added; count 3 is worded as 1/11 of the denominator; groups beside
     the bar get the state's number, marked not comparable; when D2 could
     not build its names, D4 uses the state's own, as a failed bar.
   - The code the reader imports comes from a worktree of its own at the
     commit that armed it.
3. 2026-12-21, 0.57.15, from a second read-only review (run safety; the
   math and this file against the code), with the run at step 5,744,
   before any file these readings open exists:
   - D4's idle words are on r̄, the window's r (the root mean square of
     `update_norm` over 5,801-6,000 over lr √N), not on step 6,000's own
     r_all: one step's r ran from 0.148 to 0.216 over 60 steps near step
     4,900, which alone moves the same idle share across three of the
     four bands (at f = 5%, from about 5% to 43%). The
     split uses the floor-corrected f (r_M = r̄ / √(1 − f)), so that the
     floor's coordinates no longer add about 4e-4 to the idle part. A
     shortfall under 0.01 is not split; a negative moving part has its
     own words; the moving part's other causes are named. r_all and
     r_active are reported with no words.
   - D4's ε words are on count 3 among the moving coordinates; count 3
     in all is reported. Count 4's text says count 3 is in it where its û
     is under 1e-3. The beside label reads "may hold an earlier step's
     update; not compared", and the steps-not-taken words name tensors
     that skipped steps or never stepped.
   - D2's words: 6.0 to 7.0 is split at 6.6 (at or below pure noise, as
     cancellation or a restoring force would give; then at pure noise's
     level), and "no curvature" is no longer claimed below 6.6; 7.0 to 11
     says "up to about 0.01 of the energy", since 7.0 to 7.3 is under the
     0.001 case; "within 0.2" includes 0.2. The 0.01 reference reads 10.8.
   - The copies are made in chunks of 64 MB with the guard read before
     each, so a relaunch soon after the runner's end (a match that ended
     without all its games, so no pause G, then the STOP removed) finds
     its inputs held for one chunk at most; the paragraph on what could
     write them next is corrected (it had named only a relaunch for step
     6,000).
   - The reader imports everything before it waits and refuses to start
     from a copy of itself outside `D24_REPO` or when a file it needs does
     not stand; it is launched from the pinned worktree's own folder,
     where its output lands. The guard reads a failed file check as a
     WAIT and reads again; its unreachable WAIT on `LEG_OPEN` is removed
     (condition 3 is an END). The bars the code applies are listed (the
     learning rate, the names not checked, the 0.998's faults, no-state
     tensors in the logged bar, no qualifying group).
   - `d24_checks.cmd` checks the code of the checkout it is in. The checks
     add the guarded copy, the start's refusals, the guard's retry, the
     two WAITs not covered, pg_ema's own mean ages (487 updates fail, 488
     pass), a window whose mean and root mean square differ with rows
     outside it unlike it, D4's split against a direct computation, and
     the new words' bands.
4. 2026-12-21, 0.57.16, from a third read-only review (of item 3's code),
   with the run at step 5,756, before any file these readings open
   exists:
   - A guard reading that raises during or after the copies voids the
     reading (nothing is read, "ended"), instead of counting as that
     input's failed copy or as an error.
   - The reader's next start removes stale copies a killed reader left,
     and the copies' folder is removed once empty; "whatever happens" is
     narrowed to the paths the process lives through.
   - D4: a bar that every row of r̄'s window carries the state's learning
     rate; the printed shares are truncated.
   - `tools.pg_adam_step` is imported before the wait (at `d24_math`'s
     top), as the text above already said.
   - The guard's text says legs.json is replaced at a match's end, and
     why reading it after the runner's end is safe; its unused
     `ema_copies` is removed. Item 3's reason now says three of the four
     bands, not every band.
   - The checks give the dry run a positive f (5% of the coordinates
     never get a gradient), so that D4's split is checked on a non-zero
     idle part and its band's words, and add a dry run with another
     learning rate in the window, a stale copy, a raising guard during a
     copy and the truncation.

   The reader armed at 0.57.15 was stopped before any reading and armed
   again from the worktree moved to 0.57.16.

## Result (2026-12-21, read at 18:49)

The reader ran from the worktree at 0.57.16 (edce21d4). Its guard gave
GO at 18:49:03, once the runner had ended after the step-6,000 leg's
match and the run stood for pause G. It copied its four inputs in 2.7 s,
read the guard again after the copies (GO), read the copies on the CPU
at Idle priority on 4 threads, deleted them, and ended at 18:49:08. No
bar failed. Its output is `d24.json`, `d24.txt` and `d24_read.log` in
this folder. `d24_read_0.57.15.log` is the reader armed at 0.57.15, which
was stopped while it waited, before any reading (item 4 above).

**D2: X = 5.01, "under 6.0".**
- u, the root mean square of `update_norm` over steps 5,801 to 6,000:
  0.2316 (200 of 200 rows).
- The distance to the 0.99 average: 5.067, so X = 5.067 / 0.2316 ×
  0.229 = 5.01. The trunk holds 0.963 of its square. The average has
  taken 800 updates since step 5,200, with a mean age of 99.0 steps
  (at its steady state).
- **The words, as registered:** shorter than every case in
  `v3_walk.txt`. The weights come back toward their average within
  about 100 steps (curvature or cancellation at that span).
- X is 0.99 from the nearest line (6.0), so it is not read at a line,
  and the rule does not call for a second reading at step 7,000.
- **Reported, with no words:** the distance to the 0.998 average is
  10.642, X 10.52, with a mean age of 362.4 steps after 800 updates (not
  at its steady state), and the trunk holds 0.959 of its square. The
  references are for the 0.99 average's span only.

**D4: ε is not a cap, and idle coordinates are a minor part of the
shortfall.**
- **Counts,** over 159,959,355 trained coordinates:
  - No state: 1,025. This is the belief head, which the teaching never
    gives a gradient.
  - v = 0: 348,225.
  - √v̂ < 10 ε: 75,724, of which 15,676 are moving.
  - Idle (|û| < 1e-3): 10,096,880 (6.31%). The floor is 674,956, so
    f = 5.89%.
  - Steps not taken: 0.00% of the whole. The encoder's `sight_feat_proj`
    weight and bias took 5,965 of the 6,000 steps (35 skipped each), and
    the belief head's tensors took none.
- **The bar "the state gives the logged step": PASS.** Every group in
  the bar matches `log.jsonl`'s `update_norms` at step 6,000 within a
  relative 2.7e-6, against the bar's 1e-3. These are the groups whose
  tensors all took step 6,000, and the belief head, which stays in as
  the registration's no-state case (its update and its logged one are
  both 0). The encoder, which holds the two tensors that skipped steps,
  is listed beside, as registered.
- **ε:** count 3 is under 1% of every group's moving coordinates. The
  largest share is the weapon head's, at 0.061%. **A2's finding (ε is
  not a cap) is confirmed.**
- **Idle coordinates:**
  - r̄ = 0.1831 over steps 5,801 to 6,000, and r_M = r̄ / √(1 − f) =
    0.1888.
  - Of the shortfall 0.229 − r̄ = 0.0459, the idle coordinates carry
    12.2% (r_M − r̄) and the moving ones 87.7% (0.229 − r_M).
  - **The words, as registered:** idle coordinates are a minor part of
    it (the band from 5% to 20%).
  - Step 6,000 alone reads r_all 0.1725 and r_active 0.1782, with no
    words.
- **Reported, with no words:**
  - The encoder's coordinates are 37.2% idle (36.96% less its floor),
    against 6.4% for the trunk and under 6% for every other group that
    gets a gradient (the belief head gets none and is all idle). Of
    those with a gradient, 1.03% are under 10 ε, but none of its moving
    ones are.
  - Of the encoder's 347,006 idle coordinates, 281,600 (30% of the
    encoder) never had a gradient in 6,000 steps (v = 0). Why was not
    examined.

**What the two bear on (the session's reading, not registered).** These
are levers.md's levers 1 and 2: an average of the weights, and a lowered
learning rate. Both are the user's to act on.
- D2 reads the jitter's size directly at the averages' span:
  - At the 1,000-step span, D1's 22 is less than every simulated walk
    with no curvature (30 to 32 for noise, about 25 with strongly
    cancelling gradients).
  - At the 100-step span, D2's 5.01 is less than every case in
    `v3_walk.txt`. It is about as far as `lv_adam_walk.txt`'s strongly
    cancelling walk, which reads about 5.0 at this scale (2.9 × 0.1812
    / 0.104).
  - That walk's r of 0.104 is far below this window's r̄ of 0.183. That
    is levers.md's reason (D1) for reading the shortfall as curvature
    rather than cancellation.
  - D2's registered words leave curvature or cancellation open, and D5's
    cosine would read the cancellation.
- D4 finds no large cause among those it counts:
  - ε is at least 1/11 of the denominator for under 1% of every group's
    moving coordinates (15,676 in all; at most 0.061%, in the weapon
    head);
  - the idle coordinates, including those that never had a gradient,
    carry 12.2% of the update's shortfall from pure noise's size, a
    minor part;
  - the state reproduces the logged step.
- The rest of the shortfall is in the coordinates that move. This
  reading does not split it among v's lag behind a falling gradient
  scale, cancellation between successive gradients, and gradients that
  lapsed for under about 50 steps. D5's cosine of successive updates
  would read the cancellation.
- Neither reading had a registered rule for levers.md's order, and
  neither points against it: an average of the weights first, then a
  lowered learning rate.
- Next come the result of pause G's match of the 0.998 average (playing
  since 18:49:40), then departure 15's verdict at step 8,400 at decay
  0.99. levers.md's 8,200 predated the stop at step 5,200 and is
  corrected there.
