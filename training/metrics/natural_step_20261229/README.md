# The optimizer's step: Adam carries far more noise for its progress than a natural step

A round's gradient is nearly all noise: what the lesson says is a few percent of its length. So a loop
goes as far as its steps gain more than their noise costs, and both depend on how the optimizer scales
the gradient. For a loss whose gradients' covariance C goes like the Fisher matrix F, as a policy
gradient's does when noise rules, the step with the least harm for its gain is the natural one, F^-1 g
(Kakade 2001; Amari et al., https://arxiv.org/abs/2006.10732, for noisy labels). Adam divides each
parameter's gradient by the root of its variance: half of that way, and blind to how the parameters
move together. A step by the two sides' covariances of each weight matrix (K-FAC; ACKTR,
https://arxiv.org/abs/1708.05144, reports two to three times A2C's sample efficiency with it) is close to
the natural one and costs a few inversions a round.

## What is read

Stored: the old loop's networks, every 16 rounds. Between two of them lie 16 steps of Adam, so their
difference times the root of the averaged squares is those rounds' gradient (`windows.py`). That gives 38
windows for rounds 0 to 608, where the loop rose from +39 to about +165, and 26 for rounds 624 to 1,040,
where it stood at +195 (`compare.py`).

For a preconditioner P made from other windows, g_i' P g_k is what a step along window i's gradient gains
in window k's games, to first order. Its mean over the pairs is the gain; its scatter is the noise's size
in P's metric. Adam's average links a window with the next three, so pairs are 4 or more apart.

## Results

| step | gain over noise, rounds 624 to 1,040 | over Adam's |
|---|---|---|
| Adam, by the root of the squares | 0.292 ± 0.105 | 1 |
| plain gradient | 0.097 ± 0.092 | 0.33 ± 0.20 |
| diagonal, by the squares | 0.472 ± 0.103 | 1.62 ± 0.31 |
| Kronecker, exponent 0.5 | 0.618 ± 0.108 | 2.11 ± 0.44 |
| Kronecker, exponent 0.75 | 0.955 ± 0.120 | 3.27 ± 0.90 |
| **Kronecker, exponent 1 (the natural step), damping 0.1** | **1.168 ± 0.135** | **4.00 ± 1.22** |
| the same, damping 0.01 / 0.3 | 1.137 / 1.076 | 3.89 / 3.68 |
| orthogonal factor (Muon) | 0.394 ± 0.115 | 1.35 ± 0.16 |

## In games: one long step (registered 2026-12-29, 02:13, before the match)

`one_step.py` moves round 1,040's network along the mean gradient of rounds 624 to 1,040, through the
natural preconditioner made from the same windows (exponent 1, damping 0.1; the value head stays). Scale 1
is one window's step at the noise that Adam's 16 rounds carry.

| scale | KL from round 1,040's, a decision (median) | gain to first order |
|---|---|---|
| 8 | 0.025 (0.007) | +29 Elo |
| **16** | **0.118 (0.028)** | **+58 Elo** |
| 24 | 0.308 (0.066) | +86 Elo |
| 32 | 0.558 (0.125) | +115 Elo |

**Match:** the network at scale 16 against round 1,040's, both sampling at temperature 1, 800 games
(standard error about 12), seeds from 900,000.
**Forecast:** +39: the first order less 160 Elo a nat, which is what Adam's noise costs where the old loop
stood level (it gained 0.056 Elo a round there for a KL of 3.5e-4).
**What decides:** at +25 or more the natural step goes into the loop's optimizer and into the next
self-play test. Between 0 and +25 another 800 games on other seeds decide, by the mean's two standard
errors. Under 0 the reading does not carry over to games: nothing is built, and the cause is looked for
(a longer step than the first order bears; an error common to all rounds, such as float16's).

**A second match, at scale 8** (registered at 02:17, with 160 games of the first one played): a KL of 0.118
a decision is long. Over a side's 270 decisions it changes the games themselves, and the first order may
end before it. At scale 8 the KL is 0.025 and the first order +29 Elo. Forecast: +24, the first order less
the noise's price; +14 if the first match reads about 0 and the shortfall goes with the square of the
length. It takes no part in the rule above; it tells how far a step may go.
