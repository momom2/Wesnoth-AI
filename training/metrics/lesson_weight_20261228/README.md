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

(To be written as they come.)
