# A side's turn read as one sequence: the test on the small network

Registered on 2026-12-28, before anything of it ran on the card. The code is on
`exp/turn-sequence` and merges only if the test passes; this document stays on
`main` either way, with the result.

## The question

The network reads the whole board again at every decision: about 450 rows, of
which almost nothing changed since the decision before. A side takes about 14
decisions a turn, so the same board is read 14 times.

Read a turn as one sequence instead. The board enters once, at the turn's first
decision, and each later decision adds what is new. That is about 79 rows a
decision in place of 448 (counted over 6,784 decisions of 12 stored games of
round 1040). The arithmetic of training on a game, and of playing one, falls by
about five times.

It is another network, because a row computed at the turn's start knows the
board as it stood then. **Does it play as well?** Only games can say.

## The form

- **The first decision of a turn** is today's network, layer for layer. A
  turn-form network starts from the weights of one that reads each decision
  alone, and at that decision gives the same outputs.
- **Each later decision** adds every unit, recruit and sighting row, the global
  row and the end_turn row as they stand now, and the hexes that are new to the
  observation, whose own row changed, or that lie next to a unit that changed,
  came or went. Fights and zones of control reach the next hex, so these are
  the hexes whose meaning changed. A new row takes the place of the old one:
  the rows in force are always the observation, value for value.
- **The attention is causal.** A row reads the rows in force when it entered,
  and nothing after. So a player can keep what it computed and add a few rows a
  decision, and a pass over the whole turn computes the same thing in one go.
- **The memory** is read at the turn's start and written once, after the turn's
  last decision, by reading the memory's rows again with everything in force.
  Today it is written at every decision.
- One table more: a learned vector for a row's age (entered with the first
  decision, with a later one, or in the closing block), zero at the start.

It is a decoder's usual form (causal attention, kept keys and values), with rows
that can also leave. Nothing in it knows Wesnoth except which hexes are read
again.

## The test

1. **The teacher** is round 1040's network of the simple loop, at every decision
   of the 1,326 games its rounds 1028 to 1040 played against themselves (2,652
   game-sides, about 690,000 decisions). Its whole law over the legal actions
   is written down, and the law of its win estimate (`tools/turn_laws.py`).
2. **The student** is the same network in the turn form, started from the same
   weights. Its loss at a decision is the KL from the teacher's law to its own,
   and the same for the win estimate (`tools/turn_teach.py`). One Adam step for
   4 game-sides, 1,000 steps, the learning rate 1e-4 falling along a half
   cosine to 5e-6. An average of the weights of decay 0.99 is kept beside them.
   32 game-sides are held out.
3. **The match**: 800 games of the student's average against the reference,
   sampling from its law as the self-play does.

## What decides

| reading | passes | fails |
|---|---|---|
| **1. The held-out KL** from the teacher's law, at the end | under 0.05 nats | over 0.15 and no longer falling |
| **2. The match** against the reference; round 1040's network reads +209.6 ± 14.6 at the same procedure | +170 or more | under +130 |
| **3. The time** of a teaching step a decision, against the simple loop's pass on the same network | at most half | more than half |

Two scales for the first one. Rounds 1024 and 1040, equal in strength, are 0.0055
nats apart on held-out games, and an average of 19 networks of rounds 736 to
1024 is 0.04 from round 1040. The larger network's average, about 100 Elo below
its teacher, stands at 0.37.

Between the bounds: a KL of 0.05 to 0.15 goes to the match all the same, and
its size by the decision's place in the turn says what the form lacks. A match
between +130 and +170 is followed by one longer teaching, not by a verdict.

**Stopped at once:** a loss that is not finite; a display reset; a step whose
gradient the card does not repeat.

**The cost:** about two and a half hours of the card, with the run stopped: 25
minutes for the laws, about an hour for the teaching, 25 minutes for the match,
and the kernels' own checks before.

## If it passes

The larger network is taught in this form from its averaged weights, by the same
program and the same kind of targets, and its self-play is built on it: a
numbered departure of `docs/large_network_prereg_20261204.md`. If it fails, the
present form stays, and the plan's other levers go on
(`docs/work_plan_20261228.md`).

## Before the test

On the processor, checked in `tests/test_turn_form.py`:

- the rows in force at each decision are its observation;
- a turn's first decision gives today's network's outputs;
- with every hex read again, each decision does (at one layer);
- a decision's outputs do not depend on what comes after it;
- a game played through the server gives the probabilities and win estimates
  that a pass over its whole turns computes;
- the KL of the whole laws is that of the enumerated legal actions.

Untaught, the form is far from today's network: on one held-out game the mean KL
from today's law is 1.45 nats, 0.01 at a turn's first decision and 2.3 from its
tenth to its nineteenth. Reading the hexes again up to two and three hexes away
brings the mean to 0.99 and 0.76, for 90 and 102 rows a decision. The teaching
has to close that gap; the untaught numbers only say where it starts.

## Second test: the hexes brought up to date before the choice

*Registered on 2026-12-28 at 12:43, before it runs and while the first test
teaches (step 430 of 1,000).*

**What the first test shows so far.** The held-out distance falls from 1.52
nats at the start to 0.470, 0.433, 0.413 and 0.397 at steps 100 to 400 (the
weights'; their average reads 0.392), and no longer falls fast. At step 282,
over six held-out game-sides (1,680 decisions), its parts are:

| | which unit | what kind | which hex | which weapon |
|---|---|---|---|---|
| every decision | 0.106 | 0.008 | 0.255 | 0.001 |
| a turn's first | 0.105 | 0.003 | 0.068 | 0.000 |
| its 2nd to 4th | 0.100 | 0.005 | 0.141 | 0.000 |
| its 5th to 9th | 0.105 | 0.008 | 0.240 | 0.001 |
| its 10th to 19th | 0.113 | 0.010 | 0.367 | 0.001 |

The choice of the unit is no worse late in a turn than at its first decision,
where the two forms compute the same thing: that part is the disturbance of a
high learning rate. The choice of the hex gets worse all along the turn. Of the
teacher's probability on hexes read only at the turn's start the network
misplaces 25%, and on hexes read again since 9%. So what the form lacks is hexes
that are up to date when the heads read them.

**The remedy.** Before the heads read a decision's hexes, each hex reads, by one
attention, the rows that entered with that decision: the units, recruits and
sightings as they stand now, the global row, the hexes read again
(`wesnoth_ai/hex_refresh.py`, "the refresh"). What it reads is added to the
hex's output. The layer's last matrix starts at zero, so the network begins as
the one without it. For the larger network its arithmetic is about 8% of the
trunk's at a decision, for the small one 12%. A second form also reads again the
hexes two steps from a unit that changed, not one (about 90 rows a decision in
place of 80).

**The test** (`run_test.py --parts forms finish form_match plain_match`, from the
branch `exp/turn-refresh`):
1. Each of the two forms is taught to step 300 of the first test's schedule, from
   the same start, on the same games in the same order. The held-out distance of
   the weights at step 300 is compared with the plain form's 0.413.
2. The refresh with the hexes at one step goes on, or the one at two steps if its
   distance is under nine tenths of the other's. If the one that goes on is not
   at least a quarter under the plain form's (0.31), the test ends there: the
   lack is elsewhere.
3. It is taught to step 1,000, and its average plays the 800-game match of the
   first test, whatever its distance.
4. The first test's network plays the same match, to read what a distance costs
   in strength. Nothing is decided by it.

**What decides** is the match, as in the first test: at +170 or more, with a
teaching time a decision at most half of the simple loop's pass (15 ms), the form
passes; under +130 it fails; in between, one longer teaching. The distance is
reported and is no verdict. The cost is about two hours of the card, with the
run stopped again.

### Departure 1: the second form is not taught to step 300

*Written on 2026-12-28 at 14:16, before the stop, with the second form at step
40.*

The refresh does not help. At step 300 its held-out distance is 0.411 nats, the
plain form's 0.413; on the same batches its distance is 0.99 to 1.00 of the plain
form's all along. By rule 2 the test would end after the second form.

**The cause**, read on the processor over two held-out game-sides (433
decisions). The heads read two kinds of rows: the actors' (with the global row)
and the hexes'. Each can be taken from the turn form, or from the same network
reading the decision alone:

| distance from the teacher, nats | before the teaching | the plain form, taught |
|---|---|---|
| the turn's actors, the turn's hexes (the form itself) | 1.404 | 0.277 |
| the turn's actors, hexes read alone | 0.398 | 0.165 |
| actors read alone, the turn's hexes | 0.995 | 0.256 |
| both read alone | 0.025 | 0.143 |

So the lack is where it was thought to be, in the hexes' rows: up to date they
would bring the taught network from 0.277 to 0.165, next to the 0.143 that its
short teaching costs it even when it reads each decision alone. What fails is the
remedy: one new attention, learnt from nothing, does not do in 300 steps what the
trunk's layers do.

**What does it without any teaching** is to read more hexes again with the
trunk's own layers. The teacher's weights put in the turn form, by how far from a
changed unit the hexes are read again:

| hexes read again within | 1 | 2 | 3 | 4 | 5 | 6 | 8 | all |
|---|---|---|---|---|---|---|---|---|
| distance, nats | 1.37 | 1.10 | 0.75 | 0.57 | 0.33 | 0.25 | 0.16 | 0.02 |
| rows a decision (without the memory's) | 76 | 86 | 97 | 110 | 124 | 139 | 167 | 435 |

The second form (within 2, and the refresh) follows the same line: 0.79 to 0.84
of the plain form's distance on its first 40 batches, for 1.6 times the time. Its
other 260 steps would say little more, so it is stopped here, and the plain
form's match is played now (rule 4). The third test is registered below once the
table is read on more game-sides.

## Third test: more hexes read again

*Registered on 2026-12-28 at 14:25, before it runs, while the plain form's match
plays.*

**The table on ten held-out game-sides** (2,535 decisions; the teacher's weights
put in the turn form, nothing taught):

| hexes read again within | 1 | 3 | 4 | 5 |
|---|---|---|---|---|
| distance, nats | 1.396 | 0.856 | 0.661 | 0.489 |
| of it, which unit | 0.387 | 0.183 | 0.145 | 0.110 |
| of it, which hex | 1.002 | 0.668 | 0.512 | 0.375 |
| rows a decision (without the memory's) | 72 | 94 | 108 | 124 |

(Here the kind and the hex are read for the unit that played, which stands for a
draw from the teacher's law.)

**The form.** The turn form as in the first test, without the refresh, whose
layer is dropped. The hexes within 5 of a unit that changed are read again: as
far as most units walk in a turn, and so as far as what a unit does to the hexes
around it reaches. It reads 1.7 times the rows of the first test's form, and 3.5
times fewer than the form in use. Nothing in the code is new: the radius is a
number that the checkpoint carries.

**The teaching** is the first test's, on the same games in the same order, with
one thing changed: the learning rate rises to 3e-5, not 1e-4. The start is three
times nearer the teacher than the first test's was, and at 1e-4 a turn's first
decision, where both forms compute the same thing, lost a tenth of a nat that a
short teaching did not win back.

**The match** is the first test's: 800 games of the average against the
reference, whatever the distance (`run_test.py --parts wide wide_match`, from the
branch `exp/turn-radius`).

**What decides** is the match, as before: at +170 or more, with a teaching time a
decision at most half of the simple loop's pass (15 ms), the form passes; under
+130 it fails; in between, one longer teaching. The distance and its parts are
reported and are no verdict. The cost is about an hour and a half of the card for
the teaching and ten minutes for the match, in the stop that is under way.

**If it passes,** the larger network is taught in this form, as the registration
says above. The plain form's match is read beside it: the smaller radius is
faster, and may be enough if it plays as well.

## Results

The test runs on 2026-12-28 from commit 65f86e8a, with the run stopped at step
10,793 since 11:44 (`training/metrics/turn_sequence_20261228/run_test.py`).

**The kernels** (11:51, `tools/check_turn_kernels.py`, each launch waited for):
all checks pass. Against float32 on the processor their outputs and gradients
stand 1e-4 to 6e-4 apart (the bound: 1e-2). Their times beside those of the
kernels in use, which compute every pair of rows, on five turns of 1,013 rows
(48% of the pairs count, 63 to 65% are computed):

| | forward | backward |
|---|---|---|
| 12 heads of 32, no distance term (the small network) | 0.98 ms, 1.02 of the time | 2.88 ms, 0.74 |
| 12 heads of 32, with it | 1.34 ms, 0.77 | 5.05 ms, 0.92 |
| 16 heads of 64, no distance term | 3.55 ms, 0.71 | 12.40 ms, 0.65 |
| 16 heads of 64, with it (the larger network) | 3.79 ms, 0.72 | 14.10 ms, 0.58 |

**The laws** (11:51 to 12:19): 702,427 decisions of the 2,652 game-sides in 27.5
minutes, 2.35 ms a decision, 0.75 GB.

**The first test's match is not played** (12:43, written before the teaching's
end): the distance stands at 0.39 at step 400 and cannot come under the 0.15 that
the runner asks for. The part is marked as done, so that the small average's two
matches, which are registered on their own
(`training/metrics/small_average_20261228/README.md`), run in the same stop.
They say that the average is not better, so round 1040's network is the teacher
of the second test as well.

**The plain form's teaching** (12:19 to 13:11): 1,000 steps, 1,056,994 decisions,
2.76 ms a decision, where the simple loop's pass takes about 15. **It fails on
its distance:** 0.354 nats on the held-out decisions, far over 0.15, and in the
last 200 steps it fell by 0.005
(`training/metrics/turn_sequence_20261228/result/plain.probe.jsonl`).

| step | 0 | 100 | 200 | 300 | 400 | 500 | 600 | 800 | 1,000 |
|---|---|---|---|---|---|---|---|---|---|
| the weights | 1.516 | 0.470 | 0.433 | 0.413 | 0.397 | 0.383 | 0.371 | 0.359 | 0.354 |
| their average | 1.516 | 0.548 | 0.452 | 0.414 | 0.392 | 0.376 | 0.368 | 0.358 | 0.354 |

By the decision's place in its turn, the weights at step 1,000: 0.114 at the
first, 0.239 at the 2nd to 4th, 0.342 at the 5th to 9th, 0.460 at the 10th to
19th, 0.588 later. The win estimate is copied well (0.003 nats; its squared error
against the results is 0.551, the teacher's 0.553). By the kind of choice, on
eight held-out game-sides (2,080 decisions): which unit 0.086, what kind 0.006,
which hex 0.223, which weapon 0.001. Of the teacher's probability on hexes read
only at the turn's start the network misplaces 24%, on hexes read again since 8%.
So the cause named at step 282 stands at the end.

To keep in mind for the second test: at a turn's first decision both forms
compute the same thing, and that part went from 0.02 nats before the teaching to
0.18 at step 100, and came back only to 0.11. So about a tenth of a nat there is
the price of a short teaching at a high rate, not something the form lacks.

**The second test's end** (13:49 to 14:17, from 20ab9ac8): the refresh reads
0.411 nats at step 300, the plain form 0.413. No remedy (departure 1, above).

**The plain form's match** (14:17 to 14:29): **+157.4 ± 13.6** over 800 games, 570
won. Round 1040's network, which it copies at 0.354 nats, reads +209.6 ± 14.6 at the
same procedure on the same seeds, 616 won. Over the 800 seeds 138 games turned
against the copy and 92 for it: 52 Elo less, with a standard error of 17. So here
a nat of distance costs about 150 Elo. By the first test's rule (+130 to +170) the
plain form neither passes nor fails; the third test takes the place of its longer
teaching.

**The third test, a forecast for its match** (written at step 800 of 1,000, at 15:37,
before the match). The held-out distance:

| step | 0 | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 |
|---|---|---|---|---|---|---|---|---|---|
| the weights | 0.504 | 0.200 | 0.179 | 0.169 | 0.160 | 0.155 | 0.152 | 0.149 | 0.148 |
| their average | 0.504 | 0.242 | 0.193 | 0.173 | 0.163 | 0.156 | 0.152 | 0.149 | 0.148 |

At 150 Elo a nat, a copy at 0.147 nats plays about 22 under its teacher: +188, with one
standard deviation of about 17 (the price of a nat is known to a third, and both matches
have their dice).

**The third test's end** (14:29 to 16:06, from cd366ea8):

- *The teaching:* 1,000 steps, 1,056,994 decisions, 4.49 ms a decision, where the
  simple loop's pass takes about 15. The held-out distance ends at 0.147 nats, the
  weights and their average alike. By the decision's place in its turn: 0.052 at the
  first, 0.089 at the 2nd to 4th, 0.148 at the 5th to 9th, 0.190 at the 10th to 19th,
  0.234 later.
- *The match:* **+174.7 ± 13.9** over 800 games, 586 won.

**By the registered rule the form passes:** +170 or more, at less than half the pass's
time a decision. It passes by a third of the match's error, so the rule is met and the
level is not shown to be above +170. Over the same 800 seeds round 1040's network, which
it copies, won 616: 124 games turned against the copy and 94 for it, 35 Elo less with a
standard error of 17. The forecast (+188 ± 17) stands 0.6 of the two errors together
above the reading.

What the form costs is the distance that is left, and it grows along the turn, as in the
plain form at a third of the size, as rows that are not read again would have it. It is a start for
self-play and for the larger network's teaching, not a better player than round 1040's.

**The matches read again with the luck of their dice and seeds taken out** (2026-12-28, 17:30;
`training/metrics/turn_selfplay_20261228/level.py`, whose coefficients come from the small
loop's 27 matches of rounds 624 to 1,040; not registered, and it changes no verdict above):

| network | as played | corrected |
|---|---|---|
| the third form | +174.7 ± 13.9 | +184.6 ± 11.6 |
| the plain form | +157.4 ± 13.6 | +159.2 ± 11.0 |
| round 1,040's, which they copy | +209.6 ± 14.6 | +210.1 ± 11.1 |

**What a wider reading would bring,** on ten game-sides and without teaching: hexes within 5 of
a changed unit read again 0.489 nats at 124 rows a decision, within 6 0.334 at 140, within 7
0.270 at 157. A step's time goes with its rows, so each step out costs about an eighth more.
