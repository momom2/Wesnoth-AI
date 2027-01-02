# Does the lesson's signal lie in some directions of the curvature more than in others?

Registered on 2026-12-30 at 00:09, before any result was read.

**Why.** A round's gradient is nearly all noise. The natural step (`../natural_step_20261229`) divides it by the policy's
curvature F, which gives every direction the same noise for its KL, and then trusts each direction alike. That is the best
step only if the signal is spread like the noise. If some directions hold more of it for their noise, a step that leans to
them gains more from the same games: with s_b the signal's square in a band b of directions and t_b the whole gradient's, by

    sum (s_b^2 / t_b) x sum t_b / (sum s_b)^2,

for which the weight of a band is s_b / t_b. One hint is there already: the four stiffest directions of the policy hold
none of the signal of recent rounds, and half of a step's KL went into them until the products took it out.

**What is read** (`spectrum.py`, on the processor, from gradients that are kept): the small network's rounds 22 to 40 (the
turn form's test and the natural step's rounds) and the 21 rounds of `small_main`. The metric is told by one group of rounds,
and the other group's gradients are written in its eigenvectors. Each coordinate has the curvature that the metric gives it;
the coordinates are put into bands of it, a factor of 4 each. In every band: the mean product of two different rounds'
gradients (the signal), and of a gradient with itself (signal and noise), in the damped metric that the step uses. What the
bands' steps cost together in KL is read from the other rounds' gradients, as in the README of the natural step.

**What decides.** Weights by band, fitted on one group of rounds, are read on the other, both ways: the squared gain for the KL
against the present step's. **At 1.15 or more on average, by two standard errors at least (the rounds left out one by one), the
weights are built into the step** (they multiply the gradient before the products) and then judged by a line's own rounds. That
much counts like 15% more games. Under it nothing changes.

**My forecast:** the stiffest band holds little, the middle most; 1.1 to 1.4.

## Result

**2026-12-30, 00:11: no.** Weights fitted on one group of rounds bring 1.01 ± 0.06 of the present step's squared gain for its KL
on the other, and 0.89 ± 0.08 the other way round (`result.txt`), where 1.15 was asked. The step stays as it is.

- **By the metric's own count my forecast held:** a gradient's square is signal for 0.2 to 0.4% in the flat bands and for 1 to
  1.6% in the stiffest, four times as much. By the formula above that would be worth 1.11 and 1.13.
- **But the metric does not know what a step costs.** By the noise of the other rounds' gradients a band's step costs 7 to
  118 times the KL that the metric gives it, and all bands together 340 to 680 times: their costs are nearly one and the same
  thing, a few directions that all matrices make together and that a metric of single matrices cannot hold. Leaning to the
  stiff bands leans to those. The products with the policy's own curvature are what takes them out
  (`../natural_step_20261229/README.md`).
- **What this cannot see:** how the signal lies once those few directions are out. The kept solutions say that little
  is left there: single rounds' steps read 22, 22, 22 and 21 ± 6 Elo a root nat after two, three, four and five products, though
  each product shares the step out over the directions differently.

## Nor does it lie in a few directions of each matrix, or in a few numbers

**2026-12-30, 08:52** (`concentration.py`, `concentration.txt`; a reading for ideas, not registered). Fine-tuning studies find that the change a network
needs is often of low rank. If that held here, the singular directions in which many rounds agree could be taken alone, and most of the noise left out. Read on the 32
rounds of `small_fifth`: half of the rounds find directions, the other half judge them.

- **By rank:** the first eight singular directions of each matrix are found again by the other half at 2.9 to 3.8% of their square, those past the 64th
  at 2.6%. The best weights by rank would be worth 1.03 times the present step's squared gain, too high by chance as it is.
- **By single numbers,** in the noise's own axes: those that stand 3 errors above their noise are found again no better (2.4%) than those within half of one (3.1%): 1.00.

So what the rounds agree on is spread evenly at whatever it is looked at, like a draw from a normal law. For such a signal the natural step at its best length is the
best use of the rounds there is (`../step_length_20261230/README.md`). More gain a game has to come from a larger signal: more that the network can still learn, or a lesson that shows more of it.

## Some layers do hold more than others, by too little to use

**2026-12-30, 09:18** (`blocks.py`, `blocks.txt`; a reading for ideas, not registered), on the 31 rounds of `small_fifth` after its first and the 21 of `small_main`. A round's step is cut into blocks,
and the other rounds' gradients read each of them. For its noise the signal is least in the first layer (0.28 and 0.37 of the average in the two lines) and
most in the last (1.58 and 1.64); the attention's inputs in layers 0 to 3 hold a quarter of the noise and a tenth of the signal. The two lines agree on this.

Weights by block, learned on one line and judged on the other, are worth this times the present step's squared gain for its KL:

| by | learned on `small_main`, judged on `small_fifth` | the other way round |
|---|---|---|
| the kind of weight (attention, feed-forward, …) | 1.13 ± 0.06 | 1.08 ± 0.08 |
| the layer | 1.17 ± 0.10 | 1.10 ± 0.12 |
| the kind of weight, in each half of the layers | 1.24 ± 0.10 | 1.14 ± 0.15 |

Learned from a line's own other rounds, as a run would have to, they were worth 1.01 to 1.11. **Not built:** that is under the 1.15 asked of such weights above, and it would bring back
a step size of its own for each part of the network, which the user turned down on 2026-11-12 ("Just use a single learning rate. Decomplicate things.").

**The small parts, one by one** (09:55, `tables.py`, `tables.txt`; for ideas too), on all 32 rounds of `small_fifth`: the tables at the network's input that say where a row stands and what it is (column,
row, terrain, unit type) hold between nothing and 1.6 times the average signal for their noise; what the moves are chosen with (the projections that match a unit with its target, the score of the unit that
acts) 1.5 to 7 times. A vector for each hex of a map therefore has better chances after the last layer than before the first, and both are read.

**Next in this direction:** whether hexes, units and the rest would teach weights of their own different things (`docs/weights_by_kind_prereg_20261230.md`). That gives the
rounds more to agree on, where all of the readings on this page only share out what is there.

## A step that leans to the leading axes of each matrix (read on January 2, 2027, from 00:18 to 01:15, not registered): not taken

The natural step F⁻¹g takes every direction for as likely to hold the true gradient as any other. In `small_like`'s eight rounds (the like moves' lesson, nearly free of noise) it is not so: of what one round finds along the first 16 output axes of a matrix the other rounds confirm 0.37 to 0.53, along those
beyond the 256th 0.07 to 0.09. So a step could lean: a coordinate in the axes of a matrix's two covariances times ((l + 0.1)(r + 0.1))^p, l and r the axes' eigenvalues over their means. The steps between the natural one (p = 0) and the gradient itself are an old idea (https://arxiv.org/abs/2006.10732).
Squared worth over the plain step's, by the kept gradients and solutions (a leaned step's KL taken as diagonal in these axes):

| whose step, judged by what | p = 0.1 | 0.2 | 0.3 |
|---|---|---|---|
| `small_like`'s rounds, by each other | 1.30 | 1.53 | 1.46 |
| the like moves on `like_06`, by the other half of the games | 1.06 | 0.94 | 0.60 |
| the same, by what came after the moves | 1.13 | 1.05 | 0.62 |
| the returns on `like_06`, by what came in the other half (± 0.25) | 1.13 | 1.23 | 1.26 |
| `small_judged`'s rounds 5 to 7, returns alone, by each other, the pull of the steps between them taken out | 1.02 ± 0.04 | 0.92 ± 0.08 | 0.71 ± 0.09 |

- **The judge's words lie along the leading axes, what really came does not.** The returns' true part is spread nearly as their noise is: the share that other rounds confirm goes from 1.2% along the minor axes to 3 to 5% along the leading ones.
- **Rounds of one line judge each other unfairly.** A round's step moves the network, and the later rounds' gradients hold the pull back along it, -2c√KL. A plain step sees all of it, a leaned one only the part along the plain one, and so looks better than it is. Halves of the games of one network have no such pull. That is part of the
  first line's 1.5.

Built and tested as `--natural-lean P` on the branch `feature/leaning-step` (dd9b391e), not merged.
