# Why the larger network's win estimate stopped improving (2026-12-22)

The larger network copies the small network's stored games
(`docs/large_network_prereg_20261204.md`, step 5). Its win estimate has
stood at a squared error of 0.72 to 0.76 since step 3,000, where the
players' own estimates read 0.52 to 0.55 and an estimate that says nothing
reads 1. Self-play weighs every decision by this estimate, so the cause is
wanted before self-play starts.

Diagnosis only: nothing is trained, the card is not used, and the run is
not touched. The programs read a kept copy of the network
(`legs/step_006000/pi.pt`) on the CPU, at idle priority, 4 threads.

## What is read, and what each outcome means

Written on 2026-12-22 at 18:09, before any reading of `value_probe.py`'s
output.

`value_probe.py` runs whole stored game-sides forward, one side a game, from
the 320 games that stand last in the teaching's order, which it has not been
taught. At every decision it keeps the network's own output rows: the global
row, which the win estimate's head reads, and the means of the unit rows, the
hex rows and the memory's, and the end-of-turn row.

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
  (The first version drew new ones at each size.)
- **Some of the miss is noise.** From one decision to the next the estimate
  moves by more than 0.3 at 15.6% of the decisions, the players' at 2.4%.
  An average of its own estimates so far, its six weights fitted on other
  game-sides, cuts its error from 0.609 to 0.574 (-0.035 ± 0.005), 28% of
  the gap to the players.
- **The rows are one test, not five.** The small network, which knows,
  reads only 58 to 76% from its own other rows.

What stands: most of what it misses was not found by simple readings of its
rows. The reviewer's fit on planted answers puts a perfect line from the
global row at 74 to 80%, so a better head alone cannot be expected to pass
that.

**Where the miss is.**

- **In the row the head reads.** A line explains 30 points less from the
  larger network's global row than from the small one's (± 5). From the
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
here and 0.188 in the run's log at the same lengths. The longest game-side
read has 327 decisions. In the run's steps whose longest game-side passes
600, the gap is 0.245 ± 0.021 (155 steps since step 3,001).

**Self-play is not expected to mend it.** There too the value's lesson
stops at the head. Over the small network's 1,040 rounds its error against
the results did not move: 0.533 ± 0.005 over the first 80 rounds and 0.532 ± 0.005 over
the last 80, a slope of +0.0005 ± 0.0004 per 100 rounds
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

   **Read so far (21:02, 32 of the 56 game-sides): 0.735 against 0.732**
   for the weights of record on the same games (+0.002 ± 0.011), though its
   moves are nearer the players'. The average does not mend the estimate.
3. **Step 3,000's network** on the same 56 game-sides: whether copying the
   moves has been teaching its rows who is winning. *If the line from the
   global row explains at least 5 points more at step 6,000 than at step
   3,000, by more than two standard errors, it has, and more copying would
   teach more.* (Changed at 21:05, before the reading: two networks' lines
   differ by an error of about 5 points, so only 9 points or more would
   show. Anything less, and the reading cannot tell.)
4. **More game-sides for step 6,000**, as far as the evening goes: the
   share the line explains with twice the games. It says how much teaching
   the head alone could give. No rule hangs on it.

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
| **1. The odds as the target, the head alone as today** | First. The moves are taught as before. A small gain: about 0.04 of pace by the line. |
| **2. A tenth of that lesson let through** | Second, and by these readings it will be needed: the best line from the row the head reads would explain 74 to 80%, a pace of about 0.78 to 0.82. It costs 2 to 4% of the moves' pace for as long as it lasts, 1 to 3 Elo. |
| The small network's estimates in the larger one's self-play | The fallback. The full pace at once and nothing changed in the teaching, but a second network in the loop for good, whose judgement stays where it is. It goes against the user's choice of 2026-11-12 (the network's own estimate alone, `docs/training_dynamics_theory_20261111.md`) and Principle 3. |
| Nothing | Self-play learns about 0.7 as much from each round as it could. |

**Its likeness to what the user turned down.**

- On 2026-12-09, teaching from the small network's move probabilities
  ("No, let's keep things uncomplicated for now."), which the record says
  is not proposed again unless they raise it. This too learns from the
  small network's opinion and not from what happened. It differs in that
  the odds stand in the stored games already, no second network runs, and
  it ends with the copying: in self-play the head learns from results, as
  now. The likeness is told to them with the proposal.
- On 2026-11-23, a one-off refit of the small network's value head on the
  loop's own games ("No. How about we continue with λ = 0.99?"). This is
  no separate fit: it changes what the running lesson aims at, at the same
  rate and on the same games.

**The proposal, for the user's word** (how the value is taught is theirs to
change: `docs/large_network_prereg_20261204.md`, step 5). Nothing below is
in force. Their yes covers both steps; each is a numbered departure of its
own, and the numbers below are set in it from the rates of that day.

"The pace" is `pace.py`'s, of the 0.998 average of the weights kept at a
leg's end, on the 56 game-sides. The latest weights' estimate swings too
much from copy to copy: its error on the probe's fixed games moves by 0.064
(one standard deviation), the 0.998 average's by 0.005.

1. **`--value-odds`, in a stop of its own** once the averages' match of
   step 7,000 has ended.
   - It decides nothing about the moves and leaves the averages' reading
     (item 15) as it is.
   - **Kept** if the pace at the first leg's end with 900 steps or more
     behind the change reads above that of the last leg's end before it.
     **Undone** if not: the head goes back to the results.
   - Beside it, deciding nothing: the error against the results, which does
     not take the small network's estimates for the truth.
2. **`--value-odds --value-through 0.1`, from step 9,201 at the earliest,**
   when both averages have been read, unless the pace has reached 0.87
   (half of the way from step 6,000's 0.74 to 1).
   - **Back to copies** of the state and the averages, kept at the stop
     before it, if over the first 100 steps the moves' KL in the log stands
     more than 0.15 above the 200 steps before. Between such stretches it
     moves by 0.024 (one standard deviation) today. The larger first steps
     should add 0.03 to 0.10 (2.45 nats for each unit of `update_norm`
     squared, the run's log of 2026-12-19).
   - **The share set back to 0** if the copying loses half its pace: over
     the 1,000 steps after the change, the moves' KL of the 0.99 average on
     the probe falls by less than half of what it fell over the 1,000 steps
     before. That fall is 0.035 today, with an error of 0.002. (On the
     steps' own log the rule would fire by luck 3 to 13 times in 100: its
     games change, and such a fall carries an error of 0.013.)
   - **Kept** if the pace at the second leg's end after it is above that of
     the last leg's end before it by more than two standard errors of their
     paired difference. If it is not, it is read once more two legs later,
     and the share is set back to 0 if it still is not. No gain can be
     forecast: nothing has been taught this way at this size.
   - The legs' matches cannot see a cost of 1 to 3 Elo. They catch a
     collapse: a match more than 30 Elo below the one before it (two
     standard errors of two matches' difference) sets the share back to 0.

**The code** is on `feature/teach-value-odds`: two options of the teaching
tool, off by default, not in `main` and not in the run. Its first form was
reviewed and replaced. The present form was reviewed in turn: with the
options off the tool wrote the same weights and state as `main`'s, byte for
byte, and each of the properties above held on the CPU, in float16 too.
Nothing of it has run on the card. Before the second step the kernel tests are run there
(`tests/test_hip_kernels.py`, `tests/test_hip_distance.py`: they compare a
gradient that includes the value's outputs with the CPU's), and its first 20
steps are read for time and memory.
