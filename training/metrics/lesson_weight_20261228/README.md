# Which weight for self-play's lesson, read over a whole network

Registered on 2026-12-28, before it runs (`docs/work_plan_20261228.md`, D). About
100 minutes of the card by arithmetic (first written as 45, for the turn form that
reads fewer hexes), at a stop of the run before the larger network's own games begin.

**The question.** Self-play credits a decision with the later changes of its
side's win estimate, each fading by λ = 0.99 a decision, and at last the result.
A shorter credit (0.97 or 0.95), over the mean of both sides' estimates, is less
noisy and a little wrong. On the logs of the small loop's 1,040 rounds, along 30
directions of the policy, it should bring 1.55 ± 0.05 and 1.83 ± 0.09 times the
signal over noise of today's (`training/metrics/speed_survey_20261228/algorithm.md`).
Does that hold for a network's 16 million weights?

**The reading** (`read_weights.py`). The small network in the turn form, over the
self-play games of rounds 1033 to 1040, 102 games a round, both sides. Per round
and per weight, the gradient of the lesson. Between two different rounds the
product of the unbiased lesson (λ = 1) with a weight's is, on average, that
weight's signal along the truth: noise that two rounds do not share cancels. That,
over the size of a round's own gradient, is the pace the weight gives, up to a
factor that all share; the bias counts against it by itself. The metric is the
optimizer's (one over the square root of Adam's second average). The error is the
jackknife's over the eight rounds, about 0.25 on a ratio of 1.8 by arithmetic.

The network that reads is not the one that played: it is a copy of round 1040's,
some tenths of a nat from the players. All weights are read on the same forwards,
so the comparison between them stands; the sizes themselves are not the loop's.

**What decides** is the pace against today's weight. The weight with the highest
is taken for the larger network's own games (`own_games()` in the chain, by a
numbered departure), unless today's is within one standard error of it: then
today's stays. Between 0.97 and 0.95 within one standard error of each other, 0.97,
the less biased, is taken.

## Results

**Ended after four of the eight rounds: half of the question is answered, and the other
half is out of this reading's reach** (2026-12-28, 17:45). I looked at the first four rounds
(1033 to 1036) while the others were read.

- **The noise is what the logs say.** The squared size of a round's gradient over all the
  weights, in the optimizer's metric, against today's:

  | weight | here, four rounds | the logs of 1,040 rounds |
  |---|---|---|
  | λ 1 | 3.35 ± 0.13 | 3.37 |
  | 0.99, own (today) | 1 | 1 |
  | 0.97, both | 0.332 ± 0.019 | 0.330 |
  | 0.95, both | 0.209 ± 0.012 | 0.205 |

  In the plain metric the same (3.22 ± 0.19, 0.331 ± 0.010, 0.211 ± 0.010). So with λ 0.95
  over both estimates a round's push has 2.2 times less noise, in size.
- **The signal cannot be read this way.** My arithmetic (an error of 0.25 on the ratio) took
  the noise to be alike in all directions. It is not: the rounds share a few directions in
  which each has a large push of random sign (in one matrix, `layers.4.linear1`, two rounds'
  cosines are 0.45 in size). Over the network they scatter by 0.04 to 0.07 where the signal's
  is under 0.001, and the ratios of the pace come out as −22 ± 8 and −28 ± 10: no reading at
  all. Eight rounds would not change that, nor would leaving those directions out: by my
  estimate about 0.003 a pair would be left, against a signal of 0.0003 to 0.0009.
- **So the rule above decides nothing.** By its letter today's weight would stay whatever the
  truth, for want of power. The signal kept (0.76 ± 0.07 of the unbiased lesson's for 0.95 with
  both, 0.91 ± 0.05 for today's) stands on the logs alone, along 30 directions, and with the
  noise it gives the 1.83 ± 0.09.
- **What decides instead** is games: the small network's own games are played with λ 0.95 over
  both estimates (`docs/turn_selfplay_prereg_20261228.md`), and the larger network's take what
  that test bears out.

The program ended by itself after round 1037, whose gradient it was kept from writing; the
40 minutes left went to the next readings.
