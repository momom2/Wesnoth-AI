# Why the larger network's win estimate stopped improving (2026-12-22)

The larger network copies the small network's stored games
(`docs/large_network_prereg_20261204.md`, step 5). Its win estimate has
stood at a squared error of 0.70 to 0.76 since step 3,000 (read to step
10,000), where the players' own estimates read 0.52 to 0.55 and an estimate
that says nothing reads 1. Self-play weighs every decision by this estimate,
so the cause is wanted before self-play starts.

Diagnosis only: the card is not used and the run is not touched. The
programs read kept copies of the network (`legs/step_006000/pi.pt` first) on
the CPU, on 4 threads. One of them teaches a copy of its head there
(`head_lesson.py`). They were meant to run at idle priority and ran at the
normal one until 2026-12-23 at 03:22: the call that lowers it failed without
a word. The training's steps beside them, 249 from 18:01 on, took 2.4 ± 0.9%
longer than others their size, about ten minutes in all. No figure here
hangs on it.

## In short (as of 2026-12-27)

- **The estimate improves with copying, but slowly.** Until 2026-12-27 this
  said that it is stuck and that more copying shows no sign of mending it:
  too strong. Its gap to the players in the run's log, about 0.19, has
  fallen by 0.0042 ± 0.0015 per 1,000 steps from step 3,001 to 10,000
  (`log_gap_10000.txt`; to step 9,000, 0.0034 ± 0.0020), while the moves'
  KL fell by a third. The averages of steps 7,000 to 10,000 read a pace of
  0.733, 0.752, 0.739 and 0.773 (reading 2).
- **The probable cause, not shown:** no loss trains the row its head reads.
- **What it costs, by a first-order model no match has tested:** a round of
  self-play teaches about 0.70 (0.60 to 0.80) of what it would with the
  small network's estimates. That was read at steps 4,000 and 6,000; on the
  same games step 10,000's average stands 0.03 above step 6,000's.
- **The averages of the weights steady it** and close about a quarter of
  its gap to the players, not the rest.
- **Proposed, for the user's word:** (1) teach its head the odds the small
  network logged, not the results: +0.04 expected, between 0 and +0.08.
  Three legs of plain copying may have brought as much by themselves.
  On the network's own games the lesson carries (reading 5).
  (2) Let a tenth of that lesson into the rest of the network: very likely
  needed, its gain not known. Nothing is in force.

## What is read, and what each outcome means

Written on 2026-12-22 at 18:09, before any reading of `value_probe.py`'s
output.

`value_probe.py` runs whole stored game-sides forward, one side a game, from
the 160 games that stand last in the teaching's order, which it has not been
taught (320 stood here until 2026-12-23; the command is `value_probe.py
--sides 160 --bf16`, with `--groups 7` for the first 56 game-sides and
`--groups 14` for all 112). At every decision it keeps the network's own
output rows: the global row, which the win estimate's head reads, and the
means of the unit rows, the hex rows and the memory's, and the end-of-turn
row.

`read_probe.py` then fits a straight line (a ridge) from each of those rows
to the estimate the player logged, on some game-sides, and reads it on
others. The players' estimate is the target because it changes at every
decision, where a game's result is one number a game-side.

- **The head is at fault** if the line from the global row alone comes
  within 0.05 of the players' error: the row says who is winning, and the
  head, taught on 4 results a step, does not read it. Then only the head's
  target has to change.
- **The row is at fault** if that line stays near the head's own error and
  a line from another row is better by more than 0.05 and two standard
  errors: the network knows, and the row the head reads does not say it.
- **The network does not know** if no row comes near the players' error:
  copying the moves has not taught it who is winning, and only a loss that
  reaches the shared layers can.

The control is the small network of round 1024 on the same games: the same
fit from its global row has to come out near the players' error, or the fit
is not to be trusted with this many games.

## Result (2026-12-22): most of what it misses was not found in its rows, and its estimate is noisy

56 game-sides, 10,295 decisions, the same games for both networks. "Error"
is the squared error against the game's result; "explains" is the share of
the variance of the players' logged estimate, always read on game-sides the
fit has not seen. The players' own error on these games is 0.484, and an
estimate that says nothing reads 1.

| Read from | Larger network (step 6,000): error | explains | Small network (round 1024): error | explains |
|---|---|---|---|---|
| its own win estimate | 0.609 | 68% | 0.488 | 99% |
| a line from the global row | 0.665 | 65% | 0.504 | 97% |
| a line from the unit rows' mean | 0.701 | 63% | 0.660 | 70% |
| a line from the hex rows' mean | 0.689 | 64% | 0.614 | 75% |
| a line from the end-of-turn row | 0.683 | 65% | 0.637 | 73% |
| a line from the memory rows' mean | 0.682 | 62% | 0.722 | 60% |
| a line from global, unit and hex together | 0.662 | 68% | 0.501 | 97% |

A count of the material in sight explains 31 to 36% of the players'
estimate.

**Of the registered outcomes, the third is the one read:** no row comes near
the players' error, and no row beats the global row's line by 0.05. The
control passes: the same fit finds the small network's knowledge in its
global row (0.504 against 0.484).

(2026-12-23: part of the fault is the head's after all, as the first outcome
has it. On twice the games, its own head taught the odds from the global row
alone stands 0.049 ± 0.021 above the players' error after 1,000 steps, where
it stands 0.088 ± 0.023 above it today. The rest is still the row's.)

**Its wording, "the network does not know", is too strong.** A first
version of this section said so, with "more games would not change it" and
"what its estimate misses is not in its rows either". An independent
review, asked to refute it, checked the programs (they feed the network
what the teaching feeds it, and read its KL at 0.586 where the run's own
log reads 0.603 at these lengths) and took those three sentences apart. Its
figures, derived again by `rows.py` (`rows.txt`):

- **Some of the miss is in its rows.** Fitted to the players' estimate less
  its own, a line from the global row recovers 18% of the miss on unseen
  game-sides, and one from the unit rows 21%. Added to its own estimate
  they explain 74 and 75% (+6 and +7 points, each ± 3).
- **The line still improves with more games:** it explains 57, 62, 66 and
  68% from 12, 24, 36 and 48 game-sides, the same ones read each time.
  (The first version drew new ones at each size.) On all 112 it explains
  73% from 48 and 75.5% from 96 (reading 4 below).
- **Some of the miss is noise.** From one decision to the next the estimate
  moves by more than 0.3 at 15.6% of the decisions, the players' at 2.4%.
  An average of its own estimates so far, its six weights fitted on other
  game-sides, cuts its error from 0.609 to 0.574 (-0.035 ± 0.005), 28% of
  the gap to the players.
- **The rows are one test, not five.** The small network, which knows,
  reads only 58 to 76% from its own other rows.

What stands: most of what it misses was not found by simple readings of its
rows. On all 112 game-sides a line finds a third of it (reading 4 below), so
the row holds more than its head reads out, and two thirds are still not
found.

**Where the miss is.**

- **In the row the head reads.** A line explains 30 points less from the
  larger network's global row than from the small one's (± 5) when it learns
  from 48 game-sides, and about 21 less when it learns from 96. From the
  four other rows it explains 1.5 to 9.4 points less by the first review's
  pairing, each with an error of 3 to 5, so none of those is resolved.
- **The probable cause:** no loss trains that row, in the last layer, in
  the teaching. The value's gradient is cut there
  (`WesnothModel.value_logits_detached`), and the heads of the moves read
  other rows. The small network learned it in imitation, where the value's
  loss reached every layer at weight 1.0 (`configs/imitation.json`). It is
  not shown: that would take a network taught with it.
- **In the first two thirds of a game.** By thirds, its error and the
  players': 0.975 and 0.828, 0.577 and 0.412, 0.270 and 0.209.

**These games are kind to it.** Its gap to the players is 0.125 ± 0.039
on the first 56 and 0.188 in the run's log at the same lengths. The longest
of them has 327 decisions. In the run's steps whose longest game-side passes
600, the gap is 0.245 ± 0.021 (155 steps since step 3,001). On all 112 it is
0.088 ± 0.023, the longest of 942 decisions. And step 6,000's copy is one of
the better ones: on the probe's fixed games its error is the fifth lowest of
46 since step 3,001. So the paces below are upper figures.

**Self-play is not expected to mend it.** There too the value's lesson
stops at the head. Over the small network's 1,040 rounds its error against
the results did not move: 0.533 ± 0.005 over the first 80 rounds and 0.532 ±
0.005 over the last 80, a slope of +0.0005 ± 0.0004 per 100 rounds
(`wesnoth_runs/simple_loop/progress.jsonl`). It may have had nothing left to
gain; it shows no sign that the loop teaches it.

## Four more readings (written on 2026-12-22 at 20:15, before any of them)

After two independent reviews of the result above (their corrections are
to be worked into it). Same programs, CPU, idle priority, ended before
tonight's match.

"Pace" is `pace.py`'s number ("What it costs self-play" below): how fast
self-play would go with an estimate, as a share of its pace with the small
network's estimates. On the 56 stored game-sides the larger network's own
estimate reads 0.74 ± 0.03.

1. **The pace on the larger network's own games** (`own_games.py`,
   `pace.py --own`): the 16 games it played against itself at step 4,000
   (pause A), read by the small network of round 1024. The stored games are
   the small network's, and self-play will not be played on them. *At 0.90
   or above, the poor estimate costs too little to touch the teaching for,
   and no change is proposed.* Below, the proposal stands.

   **Read at 20:27: 0.64 ± 0.06** (both sides of the 16 games, 6,977
   decisions; signal 0.75 ± 0.05, noise 1.36 ± 0.14; the errors are over
   the games), so the proposal stands. The gap is
   wider than on the stored games: its own estimate errs by 0.873 where the
   small network errs by 0.574 on the same positions (0.30 apart, ± 0.07
   over the 16 games). By thirds of a game its own errs by 1.14, 1.07 and
   0.40, the small network by 0.77, 0.70 and 0.25: over the first two
   thirds it does no better than an estimate that says nothing (1.11 ±
   0.17 against 1). It moves by more
   than 0.3 at 24.4% of the decisions, the small network's at 3.0%.
2. **The average of the weights** (decay 0.99, step 6,000) on the same 56
   game-sides: its own estimate's error, pace and rows. If self-play starts
   from the average, this is the estimate it starts with. *At a pace of
   0.87 or above (half of the way from 0.74 to 1), the average does most of
   what is wanted, and letting any of the lesson into the network waits for
   a reading at the hand-over.*

   **Read at 00:50 on 2026-12-23: 0.742 against 0.739** for the weights of
   record on the same 56 game-sides (+0.002 ± 0.008, over the games only),
   under the 0.87. Its moves are nearer the players' (KL 0.49 against 0.59)
   and its error is the same (0.610 against 0.609).
   - **But step 6,000's copy is one of the better ones** (above). Over the
     nine readings of the probe's fixed games from step 5,400 to 7,000 the
     weights of record err by 0.711, the 0.99 average by 0.645 and the
     0.998 one by 0.636 (0.067 and 0.075 less, each ± 0.027).
   - So averaging steadies the estimate and closes about a quarter of its
     gap to the players (0.432 there). The rest stays.
   - **The 0.998 average of step 7,000, read at 04:12 on 2026-12-23**
     (`pace_base.txt`): a pace of **0.733 ± 0.023** on the same 56
     game-sides. That is 0.008 ± 0.008 under the 0.99 average of step 6,000
     and 0.006 ± 0.009 under that step's last weights. So a thousand more
     steps of copying with a longer average show no gain here, though this
     average plays about 55 Elo better than the last weights of its step
     (`training/metrics/ema_match_20261221/prereg.md`). Its error is 0.633,
     its line's pace 0.777.
   - **The 0.998 average of step 8,000, read at 11:59 on 2026-12-24**
     (`pace_base_8000.txt`): a pace of **0.752 ± 0.024** on the same 56
     game-sides, 0.018 ± 0.010 above step 7,000's. Its error is 0.605, its
     line's pace 0.792. Two readings do not show a rise. If there is one, a
     leg of plain copying brings it, and the first step's rule below cannot
     tell it from the change's.
   - **The 0.998 average of step 9,000, read at 00:49 on 2026-12-26**
     (`pace_base_9000.txt`): a pace of **0.739 ± 0.022** on the same 56
     game-sides, 0.013 ± 0.009 under step 8,000's. Its error is 0.615, its
     line's pace 0.793. So over three averages the pace stands at 0.73 to
     0.75, and plain copying shows no rise.
   - **The 0.998 average of step 10,000, read at 20:59 on 2026-12-27**
     (`pace_base_10000.txt`): a pace of **0.773 ± 0.022** on the same 56
     game-sides, the highest of the four: 0.034 ± 0.008 above step 9,000's
     and 0.039 ± 0.010 above step 7,000's. Its error is 0.589, its line's
     pace 0.800.
     - **Plain copying may be raising it after all.** A straight line through
       the four rises by 0.011 a leg, ± 0.006 by their own scatter. At that
       rate the pace would pass the 0.87 above in about nine legs, before
       the stored games run out, and the change proposed below would bring
       less than it was proposed for. (Since 2026-12-28 the copying ends at
       step 15,000, five legs after this reading: about 0.83 at that rate.)
     - The run's probe shows nothing of it: the averages' error on its 15
       game-sides reads 0.636 around step 7,000 and 0.632 around step
       10,000. So it is read again at step 11,000.
3. **Step 3,000's network** on the same 56 game-sides: whether copying the
   moves has been teaching its rows who is winning. *If the line from the
   global row explains at least 5 points more at step 6,000 than at step
   3,000, by more than two standard errors, it has, and more copying would
   teach more. Otherwise nothing in 3,000 steps did, and none is expected
   from the next ones.* (Changed in the commit of 21:02, before the reading:
   two networks' lines differ by an error of about 5 points, so only 9
   points or more would show. Anything less, and the reading cannot tell.)

   **Read at 00:50 on 2026-12-23: no gain is shown.** The line explains
   66.8% at step 6,000 and 67.9% at step 3,000 (-1.1 points, ± 1.6 with the
   fitted lines held still, and ± 2.5 to 4 with their fitting noise in it by
   the review's count). By the changed rule the reading cannot tell. By the
   rule as first written the answer is no, with a gain of 5 points about two
   errors away. The change had taken the error of a comparison between two
   different networks' lines (they differ by 30 ± 5 points) for that between
   two copies of one network, which is smaller.
   - **No gain is shown in any other row:** unit rows -2.0 ± 1.5 points, hex
     rows -0.6 ± 1.8, end of turn -0.4 ± 1.9. The memory's, +3.3 ± 7.2, is
     too rough to say. Added to the network's own estimate, each row's line
     reads 1 to 5 points higher at step 6,000, none by two errors.
   - Over the same 3,000 steps the moves' KL on these games fell from 0.84
     to 0.59. So the copying got much better, and nothing here says it
     taught the network more of who is winning, as far as a line can see.
   - **Its own estimate reads better at step 6,000 on these games** (error
     0.609 against 0.739, 0.130 ± 0.034 less; pace 0.74 against 0.66). The
     probe's own 15 game-sides read the same two copies alike (0.625 and
     0.621). The run's log reads the same gap to the players around both:
     0.152 ± 0.026 over the 50 steps around step 3,000 and 0.149 ± 0.022
     around 6,000. Over steps 3,001 to 7,000 that gap has no slope (+0.0009
     ± 0.0037 per 1,000 steps). So it is taken for the difference between
     two copies on these games, not for progress. On the probe one copy's
     error stands 0.074 from the mean (one standard deviation since step
     3,001), with no slope either (-0.0007 ± 0.0078). (`log_gap.py`.)
4. **More game-sides for step 6,000**, as far as the evening goes: the
   share the line explains with twice the games. It says how much teaching
   the head alone could give. No rule hangs on it.

   **Read at 01:00 on 2026-12-23: 112 game-sides, 27,905 decisions. The row
   holds more than the first 56 showed.**
   - Learned from 96 game-sides, a line from the global row explains 75.5%
     by itself, and 73% from 48 of the same. Added to the network's own
     estimate it brings 68.9 to 79.6% (+10.6 ± 1.2 points) and recovers a
     third of the miss. The unit, hex and end-of-turn rows read the same (79
     to 80% with the estimate), the memory rows less (74%).
   - **The pace with that line is 0.84 against 0.75** (`line_by_games.py`,
     the mean of four ways of parting the games). The gain is +0.04 ± 0.01
     learned from 24 game-sides, +0.07 ± 0.01 from 49 and +0.09 ± 0.01 from
     98: still rising, more slowly.
   - The 18% and the +0.04 of 2026-12-22 come from the first 56 game-sides,
     which are shorter (184 decisions a side against 314), parted in one
     way. How they are parted alone moves the pace by 0.02.

**Two more, written at 01:19 on 2026-12-23,** as the programs that gather
their data started. The parts in brackets were added at 01:51, after the
review and before either was read.

5. **Whether the first step's gain carries to the network's own games.**
   Self-play starts from games of its own; the odds are taught on the small
   network's. `own_games.py` runs the 16 games of step 4,000 through step
   6,000's network and keeps its rows. Its head, taught the odds on all 112
   stored game-sides (`head_lesson.py`'s way, below), then reads them beside
   the head as it stands. The pace is against the small network's estimates
   of the same positions, its error over the 16 games, for the 0.998
   average of the head after 1,000 steps, the mean of four orders of the
   stored game-sides. *It carries if the taught head's pace is above today's
   by more than two standard errors of their paired difference. At or below
   today's, the first step does little for self-play, and the user is told
   so. Between the two it is not shown.* [*Nor is it where the two standard
   errors around the reading hold both 0 and +0.05. A head taught the
   results for as long is read beside it: what that one gains too is not
   the odds' doing, and is told as such.*]

   **Read at 02:52 on 2026-12-23: it carries** (`carry_6000.txt`). On the 16
   games (both sides, 6,977 decisions) the head as it stands reads a pace of
   0.705 ± 0.039, and the average taught the odds 0.768 ± 0.042: +0.063 ±
   0.010, paired over the games. The four orders agree to 0.002.
   - **Here the gain is the odds' doing.** The head taught the results for as
     long gains +0.014 ± 0.015, and the odds +0.049 ± 0.011 more than that.
     The results fare worse than in the run in one way: each of the 112
     game-sides comes round 36 times in 1,000 steps, and their results can be
     learned by heart. In the run each is new.
   - **The pace is kind to the odds:** it takes the small network's estimates
     for the truth, and the odds are the small networks' own. The error
     against the results is not: -0.033 ± 0.016 for the odds, +0.056 ± 0.045
     for the results.
   - The pace after 1,000 steps stays under the 0.87 here too.
6. **These programs against the run's own reading** (`same_games.py`): the
   15 held-out game-sides of the run's probe, read by the copy of step
   6,000 on the CPU. The run logged on the card, for the same copy and
   games, an error of 0.6252, a KL of 0.6772 and 4,956 decisions. *Within
   0.01 of both* [*and with the same number of decisions*]*, the programs
   here read what the run reads. Further apart, every figure of this record
   waits for the cause.* [*A pass leaves the smaller gap of the stored
   game-sides, 0.088 against 0.15 to 0.20 in the run's log, to the games and
   the copy: the paces here are then upper figures.*]

   **Read at 02:44 on 2026-12-23: it passes** (`same_games_6000.txt`). On the
   CPU the copy reads an error of 0.6250 and a KL of 0.6773 over the same
   4,956 decisions. So the paces here are upper figures.

## What it costs self-play

The loop weighs a decision by how the estimate moves after it, up to the
result (`lambda_weights`, lambda 0.99). A poor estimate makes that weight
noisier and passes on less of what the decision changed. `pace.py` reads
both against the small network's estimates of the same positions. Adam's
steps are mostly noise here, so the pace of learning goes as the signal
over the root of the noise.

| Estimate | Step 6,000, 56 stored game-sides: signal | noise | pace | Step 4,000, its own 16 games: pace |
|---|---|---|---|---|
| the small network's | 1 | 1 | 1 | 1 |
| **its own, today** | 0.81 | 1.20 | **0.74 ± 0.03** | **0.64 ± 0.06** |
| with a line taught the players' odds: about what teaching its head alone could give | 0.81 | 1.08 | 0.78 ± 0.03 | not read |
| at half its squared distance from the players' | 0.87 | 1.03 | 0.85 ± 0.02 | 0.78 ± 0.04 |
| none (0 everywhere) | 0.43 | 1.37 | 0.37 ± 0.02 | 0.35 ± 0.05 |

**On all 112 game-sides (2026-12-23)** its own estimate's pace is 0.75 ±
0.02, and 0.84 ± 0.02 with the line (reading 4). The table's 0.78 is one way
of parting 56 game-sides, a low one: the mean of four is 0.80.

**The figure to use is 0.70, between 0.60 and 0.80.** A second independent
review, asked to refute 0.74, re-derived it and read it by two measures of
its own, one of which takes no estimate for the truth: 0.72 and 0.79 on the
stored games, 0.69 to 0.71 with those games weighted to the run's own
errors, 0.64 to 0.70 on the network's own games. What it corrected:

- **It says nothing about dates.** I had meant to divide the "five to seven
  weeks" of `self_play_timing_20261222/` by it. Those weeks were read from
  the small network's rounds 129 to 653, of which 336 ran at lambda 1, with
  weights three times as noisy. By this same model they were slower than
  the larger network's would be. The loop's gain a round has not followed
  the model either.
- **It is first order.** A steady wrong push from the estimate's lasting
  errors is left out. A first sign of one on the network's own games: for
  each unit its estimate moves over the next three decisions, the weight
  takes up 0.25 ± 0.09 more than the results bear out (0.14 without the
  two largest games).

## What the first step could give (2026-12-23, not registered)

`head_lesson.py` gives the proposal's first lesson to the network's own head
of step 6,000, on the kept rows: the run's loss, learning rate and four
game-sides a step, Adam's memory filled by today's lesson first. Each eighth
of the 112 game-sides is read by a head taught on the others. The paces, all
from the same start:

| Taught | Read on | at the start | 200 steps | 400 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|
| **the odds** | the last weights | 0.75 | 0.79 | 0.81 | **0.83** | 0.84 |
| **the odds** | their 0.998 average | 0.75 | 0.76 | 0.78 | **0.82** | 0.85 |
| the results, as today | the last weights | 0.75 | 0.75 | 0.83 | 0.75 | 0.76 |
| the results, as today | their 0.998 average | 0.75 | 0.76 | 0.78 | **0.79** | 0.77 |

- **The odds bring the line's gain by the lesson itself:** +0.074 ± 0.008
  after 1,000 steps for the average, +0.087 ± 0.013 for the last weights
  (errors over the games, paired; the order of the lesson is not in them).
  The estimate then moves by more than 0.3 at 8 to 9% of the decisions,
  where it moves at 15% today.
- **Most of that is not the odds' doing.** Today's lesson, given the same
  way, lifts the average by +0.046 ± 0.018 too. The odds are ahead of it by
  +0.028 ± 0.014 after 1,000 steps, and by +0.075 ± 0.021 after 2,000, when
  the same 98 game-sides have come round 82 times and the other head has
  learned their results by heart. The review's own program, with other
  seeds and parts, reads +0.081 ± 0.008 for the odds and +0.070 ± 0.015 for
  the results after 1,000 steps.
- **In the run, today's lesson has brought nothing since step 3,000.** So
  the simulation is kind to any lesson. Its rows stand still, where in the
  run every step moves them and the head has to follow. A head 400 steps
  old loses 0.07 to 0.08 on today's rows, as much as the lesson brings here.
  The review's program found no cost for the odds on rows that move, but
  along one straight line, which is easier to follow than the run's motion.
- **For the odds speaks their smaller noise.** Their push on the head, four
  game-sides at a time, is 3.2 times smaller than the results' and points
  the same way (cosine 0.87, 56 groups, by the review's count). So they
  should follow moving rows better.
- **On the error against the results,** which does not take the small
  network for the truth, the two lessons do the same after 1,000 steps:
  -0.039 ± 0.010 for the odds and -0.033 ± 0.026 for the results.
- **On the 56 game-sides the proposal's rule reads,** the odds' average
  gains +0.058 ± 0.012 after 1,000 steps and +0.081 ± 0.017 after 2,000, to
  0.82. That is +0.022 ± 0.019 and +0.056 ± 0.026 more than today's lesson
  given the same way.

**So the forecast for the run is +0.04 after 1,000 steps, between 0 and
+0.08:** the odds' gain here is its ceiling, and what they gain over today's
lesson is the part shown to be theirs. It is what this record said on
2026-12-22 from the line alone. Reading 5 leaves it as it is: on the
network's own games the odds gain as much (+0.063), again on rows that stand
still.

## How hard each lesson would push on the shared layers

`grad_probe.py` (8 game-sides, 1,022 decisions, the network of step 6,000),
read by `read_grads.py` and `push_sizes.py`. Three losses: the moves' as
taught today, the win estimate's against the game's result, and the win
estimate's against the odds the player logged at that decision.

- **Size a decision** (root mean square over the game-sides): the moves
  4.5, the result 18.1, the odds 5.7. The result is right on average and
  mostly chance on any one game.
- **The odds' lesson and the moves' do not pull against each other:** the
  cosine of their pushes is -0.01 on the same game-side, and between games
  their shared parts' product is -0.17 ± 0.21.
- **Let through whole, either would take the steps over,** since Adam sizes
  each weight's step by all it hears. A share of it need not. Below, the
  odds' squared push is taken 1, 2 and 4 times as large as read here: the
  run's game-sides are twice as long, and a step pools four of them, which
  both wash out the moves' noise more than a lasting error of the estimate.

| Share of the lesson let through | Its part of a step | The moves' pace left | Its own pace, whole = 1 | Steps against today's, 20 / 100 / 1,000 steps after |
|---|---|---|---|---|
| the odds, whole | 38 to 59% | 0.80 to 0.64 | 1 | 3.3 to 4.2 / 2.1 to 2.4 / 1.2 |
| the odds, a quarter | 15 to 24% | 0.95 to 0.90 | 0.69 to 0.75 | 1.6 to 2.3 / 1.4 to 1.7 / 1.1 |
| **the odds, a tenth** | **6 to 12%** | **0.98 to 0.96** | **0.48 to 0.57** | **1.1 to 1.4 / 1.1 to 1.3 / 1.0 to 1.1** |
| the odds, a twentieth | 3 to 6% | 0.99 to 0.98 | 0.32 to 0.42 | 1.0 to 1.1 / 1.0 to 1.1 / 1.0 |
| the result, a tenth | 17 to 28% | 0.94 to 0.87 | 0.64 to 0.73 | 1.8 to 2.6 / 1.5 to 1.9 / 1.1 |

The steps are larger at first because Adam's memory of each weight's usual
push, about 1,000 steps long, does not know the new one.

## What could be done

| Change | Verdict |
|---|---|
| The odds as the target, the lesson let through whole | Out: my first draft. It would make the steps 3 to 4 times too large at first, then take a fifth to a third of the moves' pace. |
| The result's lesson let through | Out. Whole, its push is about 16 times the moves' in squares; a tenth would take 6 to 13% of the moves' pace for a lesson that is mostly chance. The value's loss in the shared layers, 94 to 99% of each update, is one of the two causes `docs/plan_20260904.md` gives for the earlier self-play's failure. |
| **1. The odds as the target, the head alone as today** | First. The moves are taught as before. +0.04 of pace expected within a leg, between 0 and +0.08. |
| **2. A tenth of that lesson let through** | Second, if the first leaves the pace under 0.87. That is very likely: on the 56 game-sides the rule reads, the simulation ends at 0.82. No gain from copying alone is shown in 3,000 steps (reading 3), so a lesson that reaches the rows is the next thing to try. Whether it works is not known. It costs 2 to 4% of the moves' pace for as long as it lasts, 1 to 3 Elo. |
| The small network's estimates in the larger one's self-play | The fallback. The full pace at once and nothing changed in the teaching, but a second network in the loop for good, whose judgement stays where it is. It goes against the user's choice of 2026-11-12 (the network's own estimate alone, `docs/training_dynamics_theory_20261111.md`) and Principle 3. |
| Nothing | By the model, a round of self-play teaches about 0.7 of what it would with the small network's estimates. |

**Its likeness to what the user turned down.**

- On 2026-12-09, teaching from the small network's move probabilities
  ("No, let's keep things uncomplicated for now."), which the record says
  is not proposed again unless they raise it. This too learns from the
  small network's opinion and not from what happened. It differs in that
  the odds stand in the stored games already, no second network runs, and
  it ends with the copying: in self-play the head learns from results, as
  now. The likeness was told to them with the proposal.
- On 2026-11-23, a one-off refit of the small network's value head on the
  loop's own games ("No. How about we continue with λ = 0.99?"). This is
  no separate fit: it changes what the running lesson aims at, at the same
  rate and on the same games.
- **Principle 3** says that the training signal is the game's outcome. For
  the win estimate, both steps put the small network's opinion in its place
  while the copying lasts. In self-play the outcome teaches, as now.
- CLAUDE.md's rule that a teacher first wins a PURE match is met: the small
  network's matches read about +195.6 over the reference (`docs/status.md`).

**The proposal, for the user's word** (how the value is taught is theirs to
change: `docs/large_network_prereg_20261204.md`, step 5). Nothing below is
in force. Their yes covers both steps; each is a numbered departure of its
own, and the numbers below are set in it from the rates of that day. The
first step's rule and the condition on the second were changed on
2026-12-23, after the simulation above was seen. The copying ends at step
15,000 (item 25 of the registration, 2026-12-28): the first step has to be in
by about step 12,100 for both to be read, by about 14,100 for itself alone.

"The pace" is `pace.py`'s, of the 0.998 average of the weights kept at a
leg's end, on the first 56 game-sides (`value_probe.py --sides 160 --groups
7 --bf16`). The latest weights' estimate swings too much from copy to copy:
its error on the probe's fixed games moves by 0.07 (one standard deviation
over steps 5,201 to 8,000), the 0.998 average's by 0.006.

1. **`--value-odds`, in a stop of its own.**
   - It decides nothing about the moves and leaves the averages' reading
     (item 15) as it is.
   - **Before it,** the pace of the 0.998 average of the last leg's end is
     read, and written with the forecast. Step 10,000's reads 0.773 ± 0.022
     (reading 2; the three before it 0.739, 0.752 and 0.733). If the change
     comes after step 11,000, that step's is read in its place.
   - **Forecast:** +0.04 over that, between 0 and +0.08, at the first leg's
     end with 900 steps or more behind the change.
   - **Kept** if the pace there is above it by more than two standard errors
     of their paired difference (one is 0.01 to 0.02). If it is not, it is
     read once more at the next leg's end: kept if above by more than one
     standard error, **undone** if not, and the head goes back to the
     results. A real gain of 0.04 is then undone about once in 10 times at
     most, and a change that does nothing is kept about once in 5. Keeping
     one costs the moves nothing. (Until 2026-12-23 the rule asked only for
     "above", at one reading.)
   - **Kept is not shown to help** (added on 2026-12-24). If the pace rises by
     itself, as it may have over the eighth leg (0.018 ± 0.010) and the tenth
     (0.034 ± 0.008), a change that
     does nothing is kept 8 to 10 times in 10, by draws at these errors. What
     the record claims for the change is what the pace gains beyond that.
   - **If it is undone, the second step does not start,** and both go back
     to the user.
   - Beside it, deciding nothing: the error against the results, which does
     not take the small network's estimates for the truth, here and on the
     run's probe.
2. **`--value-odds --value-through 0.1`, from about step 10,100 at the
   earliest** (9,201 until 2026-12-24: the first step can no longer have 900
   steps behind it at step 9,000),
   when both averages have been read and the first step is kept, unless the
   pace has reached 0.87 (half of the way from step 6,000's 0.74 to 1).
   - **Back to copies** of the state and the averages, kept at the stop
     before it, if over the first 100 steps the moves' KL in the log stands
     more than 0.15 above the 200 steps before. Between such stretches it
     moves by 0.024 (one standard deviation) today. The larger first steps
     should add 0.03 to 0.10 (2.45 nats for each unit of `update_norm`
     squared, the run's log of 2026-12-19).
   - **The share set back to 0** if the copying loses half its pace: over
     the 1,000 steps after the change, the moves' KL of the 0.99 average on
     the probe falls by less than half of what it fell over the 1,000 steps
     before. That fall was 0.026 over the eighth leg (0.033 over the
     seventh), with an error of 0.004. (On the
     steps' own log the rule would fire by luck 3 to 13 times in 100: its
     games change, and such a fall carries an error of 0.013.)
   - **Kept** if the pace at the second leg's end after it is above that of
     the last leg's end before it by more than two standard errors of their
     paired difference, and by more than the head alone gained over the leg
     before the change, since that gain may still be going on. If it is not,
     it is read once more two legs later, and the share is set back to 0 if
     it still is not. No gain can be forecast: nothing has been taught this
     way at this size.
   - The legs' matches cannot see a cost of 1 to 3 Elo. They catch a
     collapse: a match more than 30 Elo below the one before it (two
     standard errors of two matches' difference) sets the share back to 0.

**The code** is on `feature/teach-value-odds`: two options of the teaching
tool, off by default, not in `main` and not in the run. Its first form was
reviewed and replaced. The present form was reviewed in turn: with the
options off the tool wrote the same weights and state as `main`'s, byte for
byte, and each of the properties above held on the CPU, in float16 too.
Nothing of it has run on the card. Before the second step the kernel tests
are run there (`tests/test_hip_kernels.py`, `tests/test_hip_distance.py`:
they compare a gradient that includes the value's outputs with the CPU's),
and its first 20 steps are read for time and memory.

**The outputs behind these figures,** each named after its program:
`pace.txt` and `rows.txt` (the 56 game-sides), `pace_112.txt`,
`rows_112.txt` and `line_by_games.txt` (the 112), `pace_three.txt` and
`pace_base.txt` (the averages and step 3,000), `pace_base_8000.txt`,
`pace_base_9000.txt` and `pace_base_10000.txt` (the averages of steps 8,000,
9,000 and 10,000), `pace_own.txt` and
`carry_6000.txt` (its own games), `head_lesson.txt` (the first step's
simulation), `read_large_6000_a.txt`, `read_small_1024_a.txt`,
`pair_6000_3000.txt`, `log_gap.txt`, `log_gap_9000.txt` and
`log_gap_10000.txt` (the run's log to steps 7,000, 9,000 and 10,000),
`read_grads.txt`, `push_sizes.txt`, `same_games_6000.txt`,
`kl_sides_10000.txt` (the last section). The reviews' findings are in
`review_20261223.txt`.

**Prepared for a yes, and not in force:** `feature/teach-value-odds-on` adds
the one line that gives the run's command `--value-odds`, and `d18_draft.md`
is the first step's departure in draft.

**Three independent reviews** read this record on 2026-12-23 before it was
committed. They reproduced its figures with programs of their own and took
back several of its conclusions: a forecast of +0.07 for the first step,
"more copying teaches it nothing" as a fact, and "the average does not mend
the estimate" from one good copy.

## Is the copying slowing? The moves on the same 56 game-sides (2026-12-27)

The tenth leg left two readings of the copying that did not agree. On the
probe's 15 held-out game-sides the 0.998 average's KL from the players fell
by 0.007 over the leg, a third of the leg before. On the games being taught
the last weights' KL kept its course. The averages of the legs' ends had been
read here for the win estimate, on 56 game-sides that they were not taught,
10,295 decisions. The same files hold their moves (`kl_sides.py`,
`kl_sides_10000.txt`). Set before step 10,000's was read, in a note outside
the repository: a fall near 0.02 says that copying goes on, one near 0.007
that it is slowing.

| the 0.998 average of step | KL from the players | less the one before |
|---|---|---|
| 7,000 | 0.4334 ± 0.0150 | |
| 8,000 | 0.4047 ± 0.0137 | -0.0287 ± 0.0033 |
| 9,000 | 0.3842 ± 0.0132 | -0.0205 ± 0.0035 |
| 10,000 | 0.3678 ± 0.0130 | -0.0165 ± 0.0029 |

(The differences' errors are small because the games are the same.)

**It goes on.** The last fall is more than twice the probe's. Each leg brings
a little less than the one before, as a fall toward a floor does. A power of
the steps fits the four; so does a fall whose legs each bring 0.76 of the one
before.

**What it means for the matches.** One curve from this KL to Elo passes
through the six matches whose network was read here (the last weights of
steps 3,000 and 6,000, the four averages; chi2 0.9 on 4 degrees of freedom)
and the small network's level. With the falls above, slowest to fastest:

| the average of step | by these games | by the probe | by the games taught |
|---|---|---|---|
| 11,000 | +125 to +126 | +119, registered before its leg | |
| 12,000 | +128 to +131 | | |
| 15,000 | +134 to +142 | +124 | +143 |
| 24,540, the stored games' end | +138 to +161 | +130 | +169 |

The last two columns are the forecasts written at the tenth leg's end
(`docs/large_network_prereg_20261204.md`, "Results"). A match reads its
network to ± 13, so no single one tells these columns apart.
