# When the larger network should move from copying to its own games (2026-12-22)

The user's question of 2026-12-22. The plan in force that day
(`docs/large_network_prereg_20261204.md`, "Step 7") started self-play by
itself when the stored games ran out, about step 24,600. An earlier start was
the user's to decide and a numbered departure. Nothing is changed by this
note.

**The answer given:** not yet; early January, about step 15,000. The exact
date matters little.

**On 2026-12-28 the user asked for an earlier switch: it comes after the match
at step 15,000** ("An earlier switch", below). The figures of the sections
before that one are superseded there.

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

## From the averaged weights (2026-12-23, corrected at 03:55)

The averaged weights' match of step 7,000 reads +102.6 ± 12.8 Elo where the
last weights read +48.0 ± 12.4 (`../ema_match_20261221/prereg.md`). All of
the above took the last weights. `from_average.py` carries both on with
every error drawn (in brackets, the middle 80% of the draws):

**Read again on 2026-12-24 and 2026-12-25 with the matches of steps 8,000 and
9,000 in it** (+107.4 and +113.1 ± 12.9; `from_average_8000.txt`,
`from_average_9000.txt`): the average's KL falls 0.024 nats a leg now, 0.029
and 0.036 the legs before. The average would stand at about +141 (+130 to
+149) at step 15,000, the last weights at about +102 (+90 to +112). Self-play
would come within 5 Elo of the small network after 4.7 weeks (2.3 to 6.5),
against 6.3 from the last weights, and after 6.7 (3.3 to 9.4) with the win
estimate as it stands. So nothing below moves.

**And on 2026-12-27, with step 10,000's match** (+111.2 ± 12.9;
`from_average_10000.txt`): the average's KL on the held-out games fell by 0.007
nats over that leg, so its forms now give +124 (+117 to +130) at step 15,000 and
+130 at the stored games' end, and 5.5 weeks (2.8 to 7.4) to within 5 Elo of the
small network, or 7.8 (4.0 to 10.9) with the win estimate as it stands. The
games being taught still show the old course: `two_models.py`, run again on that
day's log, gives +143 (+128 to +155) and +169. Its costs of a date are what they
were, to 3 Elo. By the held-out games copying would bring some 2 Elo a day from
here to step 15,000, about what self-play is expected to: the date matters
little by them too.

- **At step 15,000 the average would stand at about +140** (+120 to +152),
  the last weights at about +97 (+73 to +111). The average's own KL on the
  probe falls 0.036 nats a leg now, eight fits give the form of its slowing,
  and the legs' matches, the average's and the teachers' point give its
  worth in Elo.
- **Self-play would then come within 5 Elo of the small network after about
  five weeks** (two to seven), against six and a half from the last weights:
  the average saves one to two weeks. That takes 10 to 12.4 rounds a day
  with no stop, and **a round worth as much to the larger network as it was
  to the small one at the same level.** No round has been played at this
  size, so that is the largest unknown.
- **With the win estimate as it stands** (a pace of 0.6 to 0.8,
  `../value_probe_20261222/README.md`) it comes to about seven weeks (three
  to ten).
- **The date does not move.** `two_models.txt` has a start from the averages
  too, 45 days on: the best step comes at 8,500 to 12,500 if a round's worth
  depends on the level, at 21,100 to 23,900 if it depends on the rounds
  since the switch. Step 15,000 costs 1 to 3 Elo on average in the first
  case and 7 to 11 in the second.
- Copying alone would bring the average to about +156 (+123 to +172) at the
  stored games' end, still under its teachers.
- Whether the average's lead holds through self-play's first rounds is not
  known. The loop's steps are 20 times smaller than the teaching's, so its
  weights should jitter less.
- **The loop's learning rate was read on 2026-12-26: 5e-6, not 1e-5**
  (`docs/own_games_rate_prereg_20261225.md`). The five weeks stand: they
  count on the small network's pace, which is what that rate is chosen
  for.

**The first version, of 03:19, said three weeks.** An independent check
showed that to be the favourable end. It read the small network's curve at
the edge of a plateau (194 rounds from +157, 355 from +150). It took the
KL's fall from the last weights' log and not from the average's own rows.
And it joined the matches across round 609's change of rules, worth 22 ± 20
Elo by itself.

## Before a switch

1. ~~The averaged weights' match~~ (item 17): read, the average plays
   better. Self-play starts from it unless the user says otherwise. Since
   0.59.0 the chain's own-games command starts from the last average that
   played a leg's match.
2. **A trial of the loop,** set to run after the match at step 9,000
   (`../loop_trial_20261225/README.md`). The play and the pass ran at this
   size on 2026-12-18 (pause A). Two servers at once and the whole runner
   did not.
   - **The past self's games** serve two networks of this size at once. A
     server read 1,986 MB with forwards of at most 8 positions. At the 32
     of step 7's registration two would probably not fit beside the other
     programs, so the trial plays at 8.
   - **The rounds a day.** The 10 to 12.4 above take the pass in the mode
     that waits for no copy, as the teaching runs. Waiting at every launch,
     as the loop does, a round's 62,000 decisions take 2.3 hours at 7.6 a
     second and its games about 0.4: about 9 rounds a day. Since 0.59.0
     the loop's pass can run in the mode, where it should take about 0.7 of
     the time: about 12 a day.
   - *Corrected on 2026-12-24 and 2026-12-28:* an `ENDED` file written by
     hand in the teaching's folder makes the chain go on to the network's own
     games, but only at the next start: a runner at work goes on with its
     legs. So it takes a STOP, the file, then a new start with the STOP
     deleted. The runner's `--last-step` needs none of this.
3. **The win estimate,** which has improved little since step 3,000. With it
   a round teaches about 0.7 of what it would with the small network's
   estimates, and self-play is not expected to mend it. Cause, cost and a
   proposed change: `training/metrics/value_probe_20261222/README.md`.

## An earlier switch: after the match at step 15,000 (2026-12-28)

"Plan for switching training to self-play earlier. When would be the ideal
time?" (the user, 2026-12-28.)

**The answer: right after the match at step 15,000.** That match ends on
January 2 if nothing else uses the card, on January 3 at the card's usual
share of the clock (0.82 over legs 4 to 10), and on January 4 at the tenth
leg's (0.66). The run then switches by itself (item 25 of the registration).

`switch_20261228.py` gives the Elo lost against the best step, on average over
3,000 draws of what is not known. Each cell runs over six ways of counting,
with their mean in brackets. The days are calendar days after step 11,000's
match.

| Copying ends at step | It would play at | 30 days on | 45 days on | 60 days on | 90 days on |
|---|---|---|---|---|---|
| 11,000 | +126 | 0.0 to 1.3 (0.6) | 0.2 to 4.1 (2.2) | 0.4 to 7.3 (3.7) | 0.5 to 11.0 (5.7) |
| 12,000 | +130 | 0.0 to 0.4 (0.2) | 0.0 to 2.6 (1.4) | 0.2 to 5.5 (2.7) | 0.3 to 9.1 (4.6) |
| 13,000 | +134 | 0.0 to 0.5 (0.1) | 0.0 to 1.5 (0.8) | 0.1 to 4.1 (1.9) | 0.2 to 7.5 (3.7) |
| 14,000 | +137 | 0.0 to 1.0 (0.3) | 0.1 to 0.8 (0.4) | 0.0 to 3.0 (1.3) | 0.1 to 6.2 (2.9) |
| **15,000** | +140 | 0.1 to 1.8 (0.8) | 0.0 to 0.3 (0.2) | 0.0 to 2.1 (0.8) | 0.1 to 5.1 (2.3) |
| 16,000 | +142 | 0.3 to 2.7 (1.6) | 0.0 to 0.5 (0.1) | 0.0 to 1.4 (0.5) | 0.0 to 4.1 (1.8) |
| 18,000 | +146 | 1.0 to 5.4 (3.8) | 0.1 to 1.2 (0.4) | 0.0 to 0.4 (0.2) | 0.0 to 2.5 (1.0) |
| 20,000 | +149 | 1.2 to 7.1 (4.9) | 0.6 to 2.2 (1.2) | 0.0 to 0.6 (0.2) | 0.0 to 1.4 (0.5) |
| 24,540, the games' end | +154 | 3.1 to 14.6 (9.7) | 3.0 to 6.3 (5.2) | 1.0 to 2.1 (1.5) | 0.0 to 0.3 (0.1) |

- **The date is not sharp, and 15,000 is not shown to be the best.** Over 30, 45
  and 60 days it is the step whose worst case is the smallest: 2.1 Elo at most in
  any of the six ways, against 3.0 for 14,000 and 2.7 for 16,000. That depends on
  what is counted. With the table's 90 days too, it is step 17,000 (3.8, against
  5.1 for 15,000). In the two ways that go by the level alone, where no head start
  lasts, it is step 13,000 (0.7, against 1.8). So 15,000 is the middle of a range
  from 13,000 to 17,000. All these are means: single draws spread far more.
- **The two paces.** Copying should bring 4.3 Elo over the leg to step 12,000,
  2.7 over the one to 15,000, 1.0 over the one to 24,000. In the time of a leg
  self-play should bring 3.1 to 4.8 from step 15,000's level if a round is
  worth what it was to the small network there, and 2.4 to 3.7 at 0.77 of that,
  the pace its win estimate leaves it. Nobody has measured it: one trial round
  has been played.
- **What the table assumes besides, all guesses:** a round worth 0.9 of what it was
  to the small network in the middle draw, one standard deviation being a factor of
  1.9; an exponential that ends 25 ± 30 Elo above the small network's; in one draw
  of five a fault that costs 20 days, in one of twenty a loop that never works. So
  in the time of a leg the table has self-play bring 3.5 to 10.6 Elo on average, by
  way, from step 15,000's level when nothing fails: more than the paces above. With
  the exponential ending where the small network's does, step 16,000's worst case
  is the smallest (2.3, against 3.1 for 15,000).
- **The six ways** are the small network's climb as an exponential or as a
  logarithm, with a round's worth set by the level reached, half to all by it,
  or none to all, the rest by the rounds since the switch. At 90 days waiting
  costs least mostly because in four of the six, those not set by the level
  alone, part of a head start from copying lasts for good, which no reading
  supports.
- **What moves the best step.** 45 days on, a round worth half as much makes
  15,000 cost up to 2.0, and favours 18,000. With a round worth twice as much
  it costs up to 1.0. With a fault in half of the draws, not in one of five, it
  costs up to 0.9, and 13,000 is as good.
  Copying's own forecast moves it as far. Over 30, 45 and 60 days the smallest
  worst case is step 17,000's if the KL goes on falling by a power of the steps
  (2.4, against 3.9 for 15,000), 16,000's if it does so down to the small
  network's (2.5 against 3.4), and 13,000's if each leg brings a fixed share of
  the one before (1.2 against 3.4). The table draws the three alike. It also draws
  a win estimate that improves by about 1% a leg, which is not established:
  without it, the smallest is 14,000's (1.7 against 2.6).
- **What an earlier switch buys beside this:** finding out sooner whether
  self-play works at this size, while stored games are left to go back to.

**How long self-play then takes** to come within 6 Elo of the small network
(+190): 4.7 to 6.0 weeks in the middle draw if a round is worth to it what it
was to the small network, 6.1 to 7.7 at 0.77 of that. To be level with it takes
7 to 10, and with the exponential more than a quarter of the draws never are.
With everything drawn, the middle half of the outcomes runs from one and a half
to twelve weeks over the six ways. So: five to eight weeks, and it may well be
two weeks or three months.

**How it was checked.** An analyst who worked from the raw data before opening
this folder put the best step at 16,000, with 15,000 within 0.2 Elo of it. One
who attacked the program put it at 15,000. A judge read both and settled on
15,000. The program's first version, whose figures the user was told that
morning, was wrong in three ways:

- it took the card's hours for the calendar's;
- it kept part of a head start from copying for good in every draw, which let
  self-play end above its own ceiling and favoured waiting (here in four of the
  six ways);
- its weeks came from another model than its date, and stopped 6 Elo short of
  level.

So it priced step 12,000 and the games' end at about 3 Elo each, where they cost
about 1.4 and 5.2, and gave four to six weeks to come level. The file here is
written anew. Its table agrees with the judge's own to half an Elo at 45 days.

## The files

- `sp_rate.py`: the small network's gain a round, by stretch of rounds.
- `teach_proj.py`: the KL's fall and its forecasts, in Elo by date.
- `cross.py`: the two paces at the same level.
- `model_b.py`, `n6_switch.py`, `two_models.py`: the level 45 and 90 days on,
  by the switch step; the second and third are the checkers'.
- `catchup.py`: the rounds from one level to another.
- `from_average.py [LAST]`: the same from the averaged weights, with the run
  as it stood at step LAST (`from_average.txt` at step 7,000,
  `from_average_8000.txt`, `from_average_9000.txt`, `from_average_10000.txt`).
- `switch_20261228.py` (`switch_20261228.txt`): the cost of each leg's end, and
  the weeks from step 15,000, with what was known on 2026-12-28.
