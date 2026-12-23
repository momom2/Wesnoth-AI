# When the larger network should move from copying to its own games (2026-12-22)

The user's question of 2026-12-22. The plan in force
(`docs/large_network_prereg_20261204.md`, "Step 7") starts self-play by
itself when the stored games run out, about step 24,600. An earlier start is
the user's to decide and a numbered departure. Nothing is changed by this
note.

**The answer given:** not yet; early January, about step 15,000. The exact
date matters little.

Read at step 6,743 from the run's own logs and the small network's 67
matches. My first draft said step 10,000; three independent checks moved it
later and corrected the figures below.

## The two paces

- **Copying.** The KL from the players falls 0.036 to 0.055 nats per 1,000
  steps, worth 15 to 25 Elo a leg by the KL's map and 31.5 ± 7.2 by legs 4
  to 6's own matches: about 12 to 26 Elo a day, slowing. Its forecasts fall
  under 5 Elo a day between steps 9,000 and 15,000 (`n6.txt`).
- **Self-play at this size.** No round has been played. By the pass's
  measured rate a round takes about 2.3 to 2.4 hours, so about 10 a day,
  where the small network made 71 to 74. A round was worth 0.5 to 0.65 Elo
  to the small network between +66 and +80, and 0.2 to 0.4 between +100 and
  +125 (`cross.txt`). Those are the levels the larger network would start
  from: about 2 to 8 Elo a day if a round is worth the same to it, which is
  a guess.

## What the date costs

Elo lost 45 days on against the best date, over the cases of `model_b.txt`
and `two_models.txt`: the range of the means, and the worst case:

| Switch at step | Self-play's pace depends on the level | It depends on the rounds since the switch |
|---|---|---|
| 7,000 | 3 to 9, 47 | 49 to 65, 97 |
| 10,000 | 1 to 7, 43 | 25 to 36, 60 |
| 12,000 | 1 to 5, 36 | 15 to 25, 44 |
| 15,000 | 1 to 3, 13 | 7 to 14, 28 |
| 20,000 | 1 to 3, 16 | 1 to 4, 10 |
| 24,600 | 2 to 5, 26 | 1 to 3, 11 |

- By these the best date is late: 15,000 to the stored games' end.
- What they leave out argues for earlier. No round has been played at this
  size, and the registered reading that says whether the loop trains takes
  128 to 160 rounds, 13 to 16 days. If self-play held 5 to 8 Elo a day for
  weeks, waiting for the end would cost 33 to 124.
- Copying alone is not forecast to reach its teachers: about +75 to +130 at
  step 24,600, against their +194.

## How long self-play would then take

`catchup.txt`: on the small network's own curve, going from +110 to +190
took 524 rounds, and from +140, 398. At 10 to 12 rounds a day that is five
to seven weeks after the switch before the larger network is level with the
small one. It assumes a round is worth the same to both.

**The poor win estimate does not lengthen it** (added the same evening).
Of those 524 rounds, 336 (129 to 464) ran at lambda 1, where a decision's
weight had a mean square of 0.54, against 0.16 over rounds 609 to 1,027 at
0.99. The larger network starts at 0.99, with a poorer estimate. By the
model of `../value_probe_20261222/README.md` ("What it costs self-play")
the two together give four to six weeks. That model is first order and no
match has tested it, so five to seven stays the figure.

## From the averaged weights (2026-12-23, 03:19)

The averaged weights' match of step 7,000 reads +102.6 ± 12.8 Elo where the
last weights read +48.0 ± 12.4 (`../ema_match_20261221/prereg.md`). All of
the above took the last weights. `from_average.py` carries the average on:

- **At step 15,000 it would stand at about +157,** between +112 and +191:
  eight fits of the KL's fall, at 218 Elo a nat (the straight line from the
  average to its teachers' point) to 464 (between the two matches). The last
  weights were taken at +110 there.
- **Self-play would then catch up with the small network in about three
  weeks,** in place of five to seven, if a round is worth the same to both.
  The range is wide, from none to seven weeks: the small network itself
  stood between +150 and +160 for 190 rounds.
- **The date does not move.** Early January, about step 15,000, stands, and
  matters as little as before. Copying alone may now come near its teachers:
  about +183 at the stored games' end, between +112 and +196.
- Whether the average's lead holds through self-play's first rounds is not
  known. The loop's steps are ten times smaller than the teaching's, so its
  weights should jitter less.

## Before a switch

1. ~~The averaged weights' match~~ (item 17): read, the average plays
   better. Self-play starts from it unless the user says otherwise.
2. **Two rounds as a trial,** about five hours: the play and the pass ran at
   this size on 2026-12-18 (pause A); two servers at once, forwards above 8
   positions and the whole runner did not. The loop's runner also needs a
   change to start before the teaching has ended.
3. **The win estimate,** which has not improved since step 3,000. With it
   a round teaches about 0.7 of what it would with the small network's
   estimates, and self-play is not expected to mend it. Cause, cost and a
   proposed change: `training/metrics/value_probe_20261222/README.md`.

## The files

- `sp_rate.py`: the small network's gain a round, by stretch of rounds.
- `teach_proj.py`: the KL's fall and its forecasts, in Elo by date.
- `cross.py`: the two paces at the same level.
- `model_b.py`, `n6_switch.py`, `two_models.py`: the level 45 and 90 days on,
  by the switch step; the second and third are the checkers'.
- `catchup.py`: the rounds from one level to another.
- `from_average.py`: the same from the averaged weights (2026-12-23).
