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

Gain over noise, and over Adam's (the errors by leaving out a window at a time;
`result/compare_0624_1040.txt`, `result/compare_0000_0608.txt`):

| step | rounds 624 to 1,040, level | over Adam's | rounds 0 to 608, rising | over Adam's |
|---|---|---|---|---|
| Adam, by the root of the squares | 0.292 ± 0.105 | 1 | 0.550 ± 0.093 | 1 |
| plain gradient | 0.097 ± 0.092 | 0.33 ± 0.20 | 0.326 ± 0.096 | 0.59 ± 0.10 |
| diagonal, by the squares | 0.472 ± 0.103 | 1.62 ± 0.31 | 0.704 ± 0.103 | 1.28 ± 0.12 |
| Kronecker, exponent 0.5 | 0.574 ± 0.111 | 1.96 ± 0.37 | 0.596 ± 0.083 | 1.08 ± 0.07 |
| Kronecker, exponent 0.75 | 0.884 ± 0.122 | 3.02 ± 0.78 | 0.739 ± 0.107 | 1.34 ± 0.16 |
| exponent 1 (the natural step), each side damped by 0.1 | 1.139 ± 0.135 | 3.90 ± 1.17 | 0.733 ± 0.163 | 1.33 ± 0.26 |
| **the same with a hundredth of the network's mean square added** | **1.144 ± 0.135** | **3.91 ± 1.15** | **0.816 ± 0.145** | **1.48 ± 0.24** |
| the same, a tenth added | 0.999 ± 0.130 | 3.42 ± 0.94 | 0.796 ± 0.119 | 1.45 ± 0.20 |
| orthogonal factor (Muon) | 0.394 ± 0.115 | 1.35 ± 0.16 | 0.438 ± 0.088 | 0.80 ± 0.07 |

- **What Adam's part of the table says of real progress:** its steps gained 0.40 ± 0.14 Elo a round to
  first order in rounds 0 to 192, 76 in all, and the matches rose by about 75. On the level rounds they
  gained 0.056 a round, 23 in all, and the matches rose by none.
- **Two rounds' worth is enough to tell the metric:** told by 2, 4, 8 and 14 other windows in place of
  about 16, the natural step's gain over noise reads 1.02, 1.06, 1.06 and 1.13.
- **At an equal KL the ratio is 3.2.** The measure above is the noise's size in each step's own metric.
  The KL that three windows' steps have at 120 real positions (`effect.py`, `result/effect_0624_1040.txt`)
  is 1.5 times Adam's for the natural step and 0.67 for the diagonal's at the same measure. So for the
  same KL the gain is 3.2 times Adam's by the natural step, and 2.0 by the diagonal's.

## In games: one long step (registered 2026-12-29, 02:13, before the match)

`one_step.py` moves round 1,040's network along the mean gradient of rounds 624 to 1,040, through the
natural preconditioner made from the same windows (exponent 1, damping 0.1; the value head stays). Scale 1
is one window's step at the noise that Adam's 16 rounds carry. (These networks were made by the programs
at a463870f: no part of the network's mean square in the damping, and the small tensors' step 43 times
shorter than the others' units ask. The tables above are by the programs as they stand.)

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

**Read on 2026-12-29 at 03:04: the natural step passes, with less than was forecast.** All against
round 1,040's network, both sampling:

| network | games won | as played | the dice's luck taken out |
|---|---|---|---|
| scale 16, seeds from 900,000 | 420 of 800 | +17.4 ± 12.3 | +17.8 ± 11.3 |
| scale 16, seeds from 910,000 | 428 of 800 | +24.4 ± 12.3 | +23.6 ± 11.3 |
| **scale 16, both** | 848 of 1,600 | **+20.9 ± 8.7** | +20.7 ± 8.0 |
| scale 8 | 413 of 800 | +11.3 ± 12.3 | +12.0 ± 11.1 |

- The first match fell between 0 and +25, so the second was played, and their mean is over two
  standard errors (17.4): the step goes into the loop's optimizer and the next self-play test.
- It is about a third of the first order's +58 and half of the forecast's +39. Along one straight step
  that much may be lost to its length: the two lengths together fit a first order of about +50 that
  bends. Or part of what the lesson finds again and again is not real: a value estimate that errs the
  same way in every round pushes the same way too, and the first order cannot tell that from progress.
- Whatever the share, 416 rounds of Adam from these very gradients gained nothing (+195 at both ends),
  and one step gained 21.
- The forecast's price of noise was misreckoned: a round's gradient moved the old loop's policy by a KL
  of about 6.9e-4 once Adam's average is reckoned in, so 81 Elo a nat, and the forecast would have been
  +48.

- **Only a little of it is a sharper law** (`spread.py`, 2026-12-29 at 04:50, 120 positions). A player that
  draws its moves plays better the sharper its law, and a colder draw gives that for nothing. The step at
  scale 16 takes the law's entropy from 0.782 to 0.733 nats a decision (-0.049 ± 0.021), that at scale 8 to
  0.753. The self-play test's first 32 rounds sharpened theirs by 0.14, and its matches moved by +7 ± 10.

## What a nat of noise costs

(Read since in games: networks moved by such steps' noise alone lose **182 ± 52 Elo a nat**, `docs/small_main_prereg_20261229.md`. What follows is the first estimate.)

*Registered at 04:35 on 2026-12-29, before its matches.*

How long a step may be rests on what its noise costs, and two readings of that differ five times. At the
old loop's level gain and noise balance: by the first order a round of Adam gained 0.056 Elo there, which
at a KL of 6.9e-4 a round is **81 Elo a nat**; by the survey's balance, fitted to the matches' course over
the 1,040 rounds, it is **about 370**.

`noise_step.py` makes two networks that differ from round 1,040's by noise and nothing else: the gradients
of the 26 windows of rounds 624 to 1,040 added with alternating signs, so that what they share cancels,
through the natural step's preconditioner, to a KL of 0.15 a decision, added and subtracted. Each plays 800
games against round 1,040's network, both sampling, seeds from 940,000 and from 950,000.

- **Forecast:** -12 Elo if a nat costs 81, -56 if it costs 370; the two matches together err by 8.7.
- **What it settles:** the price goes into the course of the step's length (`kl_course.py`): the best
  course falls as B/k over the rounds k with B = 40.5 Elo over the price, 0.109 at 370 and 0.5 at 81. It
  does not touch the lengths of the first rounds, which hang on what the step is worth against Adam's.

**Results** (2026-12-29, 05:24). Both noise networks play worse than the one they come from:

| network | games won of 800 | Elo as played | dice taken out | KL a decision, 120 positions | on 24 games of round 1,040 |
|---|---|---|---|---|---|
| plus | 369 | -27.0 ± 12.3 | -28.7 ± 11.2 | 0.147 | 0.085 |
| minus | 383 | -14.8 ± 12.3 | -16.5 ± 11.3 | 0.188 | 0.094 |

- **A nat of noise costs 253 ± 89 Elo** in the measure that the loop keeps its step's length by, the KL over
  the decisions of its own games (12,954 of them here). The 120 positions, one in each game, give twice the
  KL: they are drawn evenly over the turns, and the games' many small decisions are easier ones.
- So 81 and 370 are each a third to a half off, in opposite directions, and neither is refuted.
- With that price the long step's two matches put the part of the first order that games show at
  0.64 ± 0.16: 57.5 of it promised at scale 16, about 17 paid for its length, 20.9 ± 8.7 played.
- The course of the step's length has B = 40.5 / 253 = 0.16: 0.0025 a round until round 64, and 0.16 / k after.

## What the gradients of past rounds still tell

`evidence.py` (2026-12-29, 05:39; `result/evidence.txt`) adds up the gradients of rounds long past, each over
its noise, and passes the sum through the natural metric of the running test's rounds 22 to 32. Each of those
eleven rounds is left out in turn and reads the direction that the others give. In Elo at first order over
the root of the KL, for round 32's network:

| the evidence | a |
|---|---|
| ten rounds of the running test (22 to 32) | +53 ± 11 |
| its rounds 1 to 16, from what Adam moved | +70 ± 12 |
| the old loop's rounds 16 to 320 | +58 ± 16 |
| 320 to 608 | +62 ± 10 |
| 624 to 832 | +78 ± 16 |
| 832 to 1,040 | +80 ± 14 |
| all of them, the old loop's first two parts at half their weight | +146 ± 23 |

- **The parts hardly overlap** (cosines of 0.02 to 0.12), so each adds about its square: the ten rounds make
  17 a round, and sixteen rounds were to give 67 and give 70. Rounds as far back as 700 ago, played by networks
  100 Elo weaker for another lesson, still tell the present network something.
- **The two lessons agree at a cosine of 0.81** between their mean gradients: two thirds of the new lesson's
  signal, in squares, is what the old one (lambda 0.99, own estimates, hardly biased) says too.
- **What a step along the sum would bring:** where a nat costs 253, a^2 / 4c is 21 Elo if games show all of the
  first order and 9 if they show two thirds of it, at a KL of 0.03 to 0.08. The long step from round 1,040's
  network, whose direction the new lesson's rounds read at +35 ± 6 for its whole length, has shown its
  20.9 ± 8.7 in games.
- The KL here is the card's: the step tool's first reading of the length had been taken for it, and the
  networks made by it had 2.8 times the KL that was asked for (0.111 for 0.04).

## Adam's own 32 rounds

Round 32's network of the running test against the one that it started from, 800 games, both sampling
(05:31): **395 won, -4.3 ± 12.3 Elo, -2.8 ± 10.9 with the dice's luck taken out**, where I had forecast +25 and
where the gradients of the rounds after read +27 ± 5 for its first 24 rounds alone. The matches against the
reference say +7 ± 10. So what a lesson's own later gradients read of its steps is not to be taken for
strength: they share its wrong part, and the length has its price.

## What a sharper law alone would bring

`sharper.py` (2026-12-29) reads from the running test's 32 rounds what the lesson promises for one direction alone, the same
preferences at a lower temperature. A unit of inverse temperature costs a KL of 0.42 a decision.

| the lesson's lambda | Elo a unit at first order | a, Elo a root nat |
|---|---|---|
| 0.9 | +65 ± 6 | 101 ± 9 |
| 0.95 (the running lesson) | +73 ± 8 | 113 ± 12 |
| 0.97 | +79 ± 10 | 122 ± 16 |
| 0.99 (the old loop's) | +90 ± 17 | 138 ± 26 |
| 1, the plain result | +127 ± 33 | 196 ± 52 |

- So sharpness is one of the strongest directions there is, and at 253 Elo a nat it is worth 10 to 20 Elo in all. By sampling
  the old loop's last network plays 21 ± 21 Elo under what it does at the reference's decode, which is the same thing read in games.
- The running test's law has sharpened from 0.849 ± 0.008 to 0.706 ± 0.006 nats of entropy in 32 rounds, about 12 Elo at first
  order; the old loop stood at 0.702 ± 0.006.
- **A gain in matches by sampling may be of this kind, and one at the reference's decode is not.** So a line's last network
  is read both ways.

## The policy's own curvature in the metric's place (registered 2026-12-29, 06:05, before the card's run)

The step tool's metric is a product of two covariances for each weight matrix, each matrix by itself. The
card says how far that is from the policy's own curvature: along the sum of the past rounds' evidence the
policy moves 1.4 times as far for the metric's length as along one round's gradient (stretches of 586 and
418), so what the parts do together tells.

The curvature need not be written down to be used. Its product with a direction is one learning pass: the
gradient of the KL from the network's whole laws to those of the network moved a little that way.
`fisher_cg.py` (at commit fc44b637, as the other programs that this record names and this folder lacks) solves for the same evidence with such products, by conjugate gradients that start from the
step tool's solution: the first direction is today's step, each further product corrects it. Both sides of 64
games of round 32 give the products (a try on the processor with one game shows that few decisions leave mostly
their own noise to correct), 20 other games read each solution's KL, and the bank's eleven gradients, none of
them in the evidence, say what it gains to first order over the root of that KL (a, as above).

**What decides:** a after six products against the first, round by round of the bank. **At 15% or more over it, at
two standard errors at least, the exact step is built into the loop** (a third more in squares, which counts
like games), with as many products as pay for their time; less drops it. **My forecast:** 20 to 40% more, most of
it by the fourth product.

**As the loop would do it** (registered at 06:21, before the card's run). A round's step goes along its own gradient,
which is nearly all noise, and has only a few games to spare for the products. So the same is done for six
single rounds of the bank (23, 25, 27, 29, 31, 32), each with the metric of the other rounds, five products from 8 games
and the KL read on 10 others; the past evidence, which has none of the bank's rounds, reads the solutions. The same rule
holds: 15% more than the first at two standard errors, by the number of products that pays best.

**What came out** (07:25). Along the past evidence, over the same 64 games for every product:

| products with the policy's own curvature | a by the bank's eleven rounds | more than one product | a by all nineteen recent rounds (22 to 40) | more than one | held-out over fitted KL |
|---|---|---|---|---|---|
| 1 (today's step) | +97 ± 16 | | +81 ± 13 | | 1.05 |
| 2 | +122 ± 15 | +25 ± 7 | +123 ± 13 | +42 ± 8 | 1.14 |
| 3 | +133 ± 15 | +36 ± 10 | +149 ± 13 | +67 ± 13 | 1.34 |
| 4 | +144 ± 19 | +47 ± 12 | +151 ± 13 | +69 ± 12 | 1.77 |
| 6 | **+136 ± 20** | **+40 ± 14** | +145 ± 14 | +64 ± 12 | 2.68 |

- **The first rule is met:** 41% more after six products, 2.8 standard errors.
- **Products need few games.** Over 8 games instead of 64 they read as good: +87, +127, +156, +165, +168 by the
  nineteen rounds.
- **They need games of their own.** With the same games for all, each next solution follows directions
  that those games happen to find flat, and its KL on other games grows past what the products say. So in the
  loop no two products see the same games.

**As the loop would do it** the registered reading says that nothing is gained: 1, 0.99 ± 0.01, 0.95 ± 0.04, 0.91 ± 0.03
and 0.92 ± 0.04 of the first product's a with one to five products on a single round's gradient. By the rule the
products would be dropped. **I set that aside, because the yardstick turned out to be wrong**, which I saw only
in this result: the past evidence is out of date in the very directions that the products act on.

- Four directions of the 64 games' solve have a curvature 50 to 270 times that of the bulk. The past evidence has large
  parts in them; the nineteen recent gradients have none: -8 ± 7, -1 ± 15, -3 ± 9, +4 ± 8 Elo a root nat, where
  the bulk has +144 ± 14. Training settles the stiffest directions first, so what old rounds say of them is spent.
- Today's step is long in just these directions: about half of the KL of a single round's step goes into
  the stiff part, which the second and third product take back.
- Read by the eighteen other recent rounds, the six solutions have a = 16, 22, 22, 22 and 21 ± 6 with one to five
  products: **+6.0 ± 2.5 with two, +5.5 ± 2.8 with three.** All 171 pairs of the nineteen rounds give one product 17.4 ± 4.0; with
  only those four directions taken out of each step, 2.3 ± 0.9 more.

So the loop takes two products, 8 games each. That rests on a reading chosen after the fact, so the line that
runs with them judges it again by its own gradients, with a rule of its own (`docs/small_main_prereg_20261229.md`).

**The pass's trial on the card** (07:38, 64 of round 40's games): the step has a KL of 0.00205 where 0.002 was asked, on
games that gave no product; the gradient's product with the solution grows by 1, 2.1, 2.7 and 2.8 with one to four products;
all four and the KL's reading take 87 s, so two take about 45 of a round's 550.

## One long step along all that past rounds told (registered 2026-12-29, 07:38, before its first game)

The evidence is the sum of the past rounds' gradients up to round 32, by the weights above, with the bank's; the network is
round 40's of the natural line, the last one there is. `long_step.py` (at fc44b637) solves for it with 24
products, each over 24 games of its own from rounds 37 to 40, and reads its KL on 24 others. The line's own eight gradients
(33 to 40), which are not in the evidence, read it:

| products | a, Elo a root nat | more than one product |
|---|---|---|
| 1 (today's step) | +64 ± 20 | |
| 2 | +137 ± 29 | +73 ± 17 |
| 3 | +174 ± 23 | +110 ± 19 |
| 6 | +193 ± 28 | +129 ± 21 |
| 12 | +196 ± 24 | +132 ± 16 |
| 24 | **+203 ± 27** | **+139 ± 17** |

So the exact solution gains three times as much as today's step for the same KL, where a gain goes as the square: old
evidence is full of stiff directions that training has since settled, and the solution leaves them alone.

**The match:** round 40's network moved along the solution of 24 products by a KL of 0.0808 (held-out games;
`long_32/step_00800.pt`) against round 40's network, 1,600 games by sampling, seeds from 970,000 and 975,000, a standard
error of about 8.7. At a = 200 the arithmetic promises 57 Elo at first order less 20 for the noise if games show all of
it, 36 less 20 if they show the least that the readings above allow. **My forecast: +25, between +16 and +36.**

**What decides:** above 0 the small network's next line starts from it (`docs/small_main_prereg_20261229.md`); at 0 or
under, from round 40's network.

**Result (07:53): 871 of 1,600 (442 and 429 of 800), +30.9 ± 8.7 Elo.** The main line starts from it. With the price of noise as read,
games show 0.9 ± 0.2 of the first order that the line's gradients promised, and the best length along this direction would
have been a KL of 0.13, for 1 Elo more.

## In the loop

`tools/pg_adam_step.py --natural-kl` (`wesnoth_ai/natural_step.py`), one step a round along the
round's own gradient. Two things came out when it ran on the running self-play test's rounds:

- **The length.** By the factors' own measure a step asked to move the policy by a KL of 0.001 was a
  thousand times too long: the product of the two sides' covariances has the right shape and the wrong
  size, and the parts move the policy together. Each round's gradient now measures the step direction of
  the round before (its square over the noise's), and the average of those readings sets the length. One
  reading errs by a factor of ten; the nine that eleven rounds give, by about a half.
- **The damping.** The matches' step moved the question by which an attack picks its weapon by 84, where
  its weights are 9 long, and the memory's gate by 9 of 47, for 2% of the gain: each part is damped by its
  own scale only, so one that hardly tells on the policy is thrown far. A hundredth of the network's mean
  square added everywhere keeps the gain over noise and takes that away: the weapon's part of a step at
  Adam's noise falls from 20 to 0.06, the memory's from 2.3 to 0.15, the trunk's from 1.4 to 1.1.

What the card reads on 40 games of the running test's round 24, from round 23's network (`kl_card.py`,
18,617 decisions; the natural steps' metric from two rounds only, their length from one reading):

| a step along round 24's gradient | KL a decision | largest change of a log probability | the win estimate's squared error |
|---|---|---|---|
| none | 0.00002 | 0.04 | 0.5061 |
| Adam's, without its average | 0.0015 | 0.8 | 0.5066 |
| natural, damping 0.1 | 0.0024 | 4.4 | 0.5062 |
| natural, damping 0.3 | 0.0013 | 2.5 | 0.5062 |
| natural, damping 1 | 0.0002 | 0.9 | 0.5061 |
| natural, damping 0.1, ten times as long | 0.037 | 12.8 | 0.5072 |

- **The win estimate stays as good** under the policy's step, at any of these lengths.
- **For the same KL a natural step changes a few moves' chances more,** three to four times as much as
  Adam's at the most. Those are moves the policy hardly ever plays.
- **Adam's rounds:** the differences between networks 7, 15 and 23 rounds apart have a KL of 0.0061,
  0.0314 and 0.0576, which is 0.0018 to 0.0028 for each round's gradient once its average is reckoned in.
- **The length holds** (05:33, round 32's games from round 31's network, 19,212 decisions, the metric from
  rounds 22 to 31): a natural step asked for 0.0025 has 0.0022; Adam's step of that round 0.00011; the networks
  7 rounds apart 0.0075.

It is tried in a line of its own beside the running test: `docs/natural_step_prereg_20261229.md`.

**Not built:** the parts of a step share most of their noise, and weighing 6 to 15 of them against each
other by the products between rounds (K-FAC's exact rescaling) would bring 12 to 20% more gain over noise
in both stretches of the old loop, with weights shrunk by three quarters. That is little for its parts.

## The metric told by the pass's own groups (from 0.74.0)

The lines of December 29 carried the metric from round to round: each round's gradient entered it once its step was made, and the
first round needed the gradients of some 40 earlier ones. A network that has none, as the larger one, could not begin. Now the
groups of game-sides that a pass sums its gradient over tell the metric, 48 of them or more where there are as many, and nothing
is carried (`wesnoth_ai/natural_step.py`).

- **How many gradients it takes** (2026-12-29, 23:56, on the processor; the 40 gradients of `grad_bank_ends_20261229`: some
  of the first 22 tell the metric, each of the last 18 takes a step by it, whose KL the other 17 read): the square of the gain
  over the KL is, against 22 gradients, 0.94 with 14, 0.91 with 8 and 0.85 with 4 (the errors 0.02 to 0.03). The plain gradient's is 0.03.
- **Its inverse without a decomposition.** The floor under the whole product became a larger damping of its two sides, so that two
  inverse matrices take the place of the eigenvectors: 1.004 ± 0.006 of the old form's gain over KL. A 4,096-wide side of the
  larger network takes a few seconds that way.
- A damping of 0.05 in place of 0.1 reads 1.14 by the same measure, which counts a gradient's noise as gain. By other rounds'
  gradients 0.01 to 0.3 read alike, and the products correct what the metric lacks, so 0.1 stays.

**To check on the card before a run takes it up:** the pass of a round of the line `small_fifth`, taken again by this code: the
same gradient to the bit, the step's KL within a tenth of what is asked, and a gain by the products at least that of the line's own
step (`gains`' last number).

**First, main's lesson with the metric still carried from round to round** (90129620, 0.73.0; 2026-12-30, 08:28), on round 2: the same gradient
to the bit in all 140 tensors. The step is 1% of its length apart from the line's own, where I had expected the same bits; its KL is 0.00305 against 0.00304,
its gain by the products 258.5 against 258.7. *Why:* a product with the policy's curvature is the difference of two gradients at nearby
networks, and main's code adds the change to the weights in another order of roundings than the line's. On the card, whose weights are float16, that alone
moves a product by 4% of its length (0.007% on the processor in float32), while each code repeats its own products to the bit. In squares, which count,
it is a five-hundredth.

**Then main's code with the metric that the pass's own groups tell** (66d55ef6, 0.74.0; 2026-12-30, 17:51), on the same round 2: again the gradient to the bit in all 140 tensors. The step is another
one, 0.78 of its length apart, as its metric comes of 60 groups of this round and not of the rounds before. It reads a KL of 0.00302 where 0.003 was asked, its gain by the products is 310 against the
line's 259, and its own first-order gain at that KL 1.03 against 0.92. So the new line's code computes the lesson that the old one did, and what was asked of it (a KL within a tenth, a gain no smaller) holds.

## Are four products enough? (registered at 15:56 on December 30, before its reading)

A round's step is solved with four products over 8 games each (16 game-sides), 50 s of a round. In the line's rounds the gradient's product with the solution still
grows from the third product to the fourth, by 0 to 40%, and in one round by 150%, so the solution has not settled. That growth may be the round's own noise, or come of
products that each see other games. What counts is what a step gains for its KL on games that gave no product.

**The test,** some 15 minutes of the card after round 48 (`more_products.py`): the gradients of rounds 36, 39, 42 and 45 of `small_fifth`, each solved with 12
products over 16 game-sides, no two over the same ones. For rounds 36 and 42 also with 12 products over 8. The solutions with 1 to 12 products are brought to a KL of
0.012 on 32 game-sides that gave none. Two readings:

1. *the slope along the step's own gradient, squared, over its KL,* against four products' over 16 game-sides. The best solution has the largest. It counts the gradient's noise as gain,
   as the damping's reading did above;
2. *what the gradients of the other rounds of 33 to 48 read of the step,* less what they read of four products'. It counts only what rounds share, with a larger error: some ±1.5 of
   43 Elo a root nat over the four rounds.

**What decides.** A product takes about 1% of a round of `small_quick`. So by the first reading each solution is worth its ratio over 1 + 0.01 for each product more than four (half that for products
over 8 game-sides). The best one is taken for `small_quick` if it is worth 1.03 or more and the second reading does not lie under 0 by more than two standard errors. *My forecast:* eight products
at 1.12 by the first reading and +1.5 by the second; products over half as many game-sides no worse for the same time.

**Read at 18:35 on December 30: four products stay. By the letter of the rule ten would have passed, and the rule was wrong.** (`result/more_products.txt`; the scratch programs are not kept.)

| products over 16 game-sides | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|---|---|
| own slope squared over the KL, of four products' | 0.30 | 0.61 | 0.81 | 1 | 1.15 | 1.25 | 1.38 | **1.52** | 1.44 |
| the other rounds of 33 to 48 read, less four's (Elo a root nat) | +3.3 ± 2.5 | -0.7 ± 1.3 | -0.1 ± 0.6 | 0 | -0.8 ± 0.6 | -0.3 ± 0.7 | -2.0 ± 1.2 | -1.4 ± 1.5 | -2.0 ± 2.1 |
| all other rounds of 2 to 48 | -0.2 ± 1.3 | -0.7 ± 0.7 | +0.1 ± 0.3 | 0 | -0.9 ± 0.3 | -0.6 ± 0.4 | -1.5 ± 0.6 | -0.7 ± 0.7 | +0.5 ± 1.1 |

- *Ten products are worth 1.43 by the first reading, and the second does not lie two errors under 0. I do not take them.* The first reading counts what the products fit of the gradient's own noise as gain, which I had written down and then let decide. With three times
  the readers, products beyond four add nothing that other rounds share, and six more cost 6% of a round. My forecast of +1.5 for eight was wrong.
- *Products over 8 game-sides* do as well (+0.5 ± 1.0 for four of them) and would save 2% of a round. Not told apart by this, so nothing changes.
- **One product alone is not enough:** over all 47 rounds (the metric rebuilt as the line had it) it reads 10.5 ± 0.9 where the steps as taken read 13.4 ± 1.0, 2.85 ± 0.53 less.

### Asked again under the judge's lesson (registered at 00:51 on December 31, before its reading)

The players' lesson was nearly all noise (its square 290 times the part that rounds share), so a better solution of its step mostly fitted noise. The judge's is not: 2.3 times over rounds 2 to 4 of `small_quick`
(`../lesson_truth_20261230/README.md`, "Noise, agreement and truth"). And there each product still adds as much to the gradient's product with the solution as the one before: 0.56, 1.39, 2.13, 2.79 in round 3.

**The test,** some 10 minutes of the card after round 5: the gradients of rounds 4 and 5 of `small_quick`, each solved with 12 products over 16 game-sides, round 5's also over 8. The metric is told by 24 groups of the round's games under weights of a random sign,
which the Fisher matrix allows. The solutions with 0 to 12 products are brought to a KL of 0.05 on 24 game-sides that gave none, and **what counts is what the gradients of the other rounds of 2 to 5 read of them,** in Elo a root nat: four products' steps read about 210.
Other rounds' noise is worth some ±5 in it.

**What decides:** a round's gain goes as that reading squared, and a product costs 12 s, of some 1,520 s in a round of 2,000 games and some 500 in one of 500. The number of products with the largest reading squared over the round's time is taken from the next departure on,
if it is worth 1.05 of four products or more. *My forecast:* eight products read 1.10 times what four do.

**Result** (01:15 to 01:25, `result/products_judge.txt`). What the other rounds read of a round's step, the mean of three, in Elo a root nat:

| products | round 4, 16 game-sides each | round 5, 16 | round 5, 8 | squared, against four over 16 | that over a round's time, 2,000 games | 500 games |
|---|---|---|---|---|---|---|
| 1 | 156 | 104 | 104 | 0.38 | 0.39 | 0.41 |
| 2 | 201 | 165 | 127 | 0.76 | 0.78 | 0.80 |
| 4 | 226 | 192 | 163 | 1 | 1 | 1 |
| 6 | 231 | 204 | 152 | 1.09 | 1.07 | 1.04 |
| 8 | 230 | 199 | 177 | 1.05 | 1.02 | 0.96 |
| 10 | 242 | 221 | 191 | 1.24 | 1.18 | 1.08 |
| 12 | 253 | 215 | 210 | 1.25 | 1.18 | 1.05 |

- **By the rule ten products are taken from the next departure on.** The gain comes slower than I forecast: eight products read 1.02 times what four do, not 1.10.
- **What counts is how many game-sides the products see in all,** not how many products there are: 4 products over 16 and 8 over 8 read 192 and 177, 6 over 16 and 12 over 8 read 204 and 210. So the curvature's own noise bounds the step.
- A product took 8 s here, not 12, and half of that is there however few game-sides it sees: it walks whole games turn by turn, up to a hundred small forwards in a row.

### Products over stretches of many games (registered at 01:27 on December 31, before its reading)

A game-side's decisions share its map, its factions and most of its board, so sixteen of them say less of the curvature than their 3,000 decisions could. **The other way:** each product goes over 160 stretches of two turns, or 80 of four, drawn from 256 game-sides. A stretch begins with the
memory that its player had there (the play keeps it, `--played-memories`), and its later turns read what its first ones write. So the products see many more games, and go over them in large forwards, a few in a row. What it leaves out is how a change of the weights carries over from turns before the stretch.

**The test,** some 8 minutes of the card: rounds 5 and 4 again, twelve products, everything else as above, also the 24 whole game-sides that bring each solution to its KL.

**What decides:** the loop takes stretches in place of whole game-sides if their best reading squared over a round's time at 500 games is 1.10 times or more that of ten products over 16 game-sides, as the mean of the two rounds, each product priced at the time it took in its own test. *My forecast:* at ten products they read 1.08 times
what whole game-sides do, in half the time.

**Result (01:43 to 01:53 on December 31; `result/products_stretches.txt`): no, whole game-sides stay.** What the other rounds' gradients read of the step, in Elo a root nat:

| ten products over | round 4 | round 5 | seconds a product |
|---|---|---|---|
| 16 whole game-sides | 242 | 221 | 8 |
| 160 stretches of two turns | 225 | 191 | 8.7 |
| 80 stretches of four turns | not read | 209 | 8.9 |

- *They read less.* Two turns read four fifths (0.81) of whole game-sides' reading squared, four turns 0.89 in the one round read: the longer the stretch, the better. So what a change carries over from turn to turn by the memory is part of the curvature that the step needs.
- *And they save nothing.* A product saw 4,000 decisions in some 37 forwards, about 110 at a time: still small ones.

### What bounds the solver (read on December 31, 12:29 to 12:37; not registered)

**The question.** The gain that the solution promises should only grow with each of the ten products. On stored solutions of the small network it jumps about: 0.31, 0.47, 1.16, 1.19, 6.01, 1.45, 1.16, 1.85 and 0.72 of its last value after the first nine. And the steps come out longer than asked: 0.087 and 0.093 nats a decision on new games where 0.05 was asked.

**The cause is the noise of a product,** which is read on 16 game-sides. Its first product holds 0.5 to 2.7 times as much noise as signal, in the preconditioner's norm (four solutions). A product read on other games than the direction it is held against was made from is right on average; one held against a later direction, which was made from it,
is not: it reads too little. The solver takes the mean of both, so it holds its own solution for shorter than it is. By the unbiased readings alone a step's true length squared is 1.5 to 1.8 times the claimed one, which is why the steps are longer than asked.

**No better algebra was found.** On a made-up curvature with as much noise (`solver_noise.py`; the promise in units of the first direction's, 16 worlds each):

| samples a product | ten products, as now | by the unbiased readings alone | ten steps along what is left | ten products without noise |
|---|---|---|---|---|
| 12 | 1.95 ± 0.14 | 2.02 ± 0.10 | 1.78 ± 0.21 | 6.24 ± 0.31 |
| 48 | 3.38 ± 0.22 | 3.25 ± 0.18 | 1.89 ± 0.24 | 7.05 ± 0.40 |
| 192 | 5.02 ± 0.28 | 4.75 ± 0.23 | 2.04 ± 0.20 | 7.10 ± 0.34 |

A ridge in the table brought nothing either. What helps is more whole games in all: the promise grows about as the cube root of their number. (Products over stretches of many games read less than over whole ones: above.) So the solver stays, and a wide network, whose steps have more directions to tell apart, should get more game-sides a product
(`--natural-games`). How long a step really is has to be read on games that gave no product; the solver's own claim is too short.

### Cheaper products (read on December 31, 20:35 to 20:54)

A product with the policy's curvature moves the weights a little along a direction and takes the KL's gradient there. Until now it took three forwards (the laws as
they stand, one to find how far to move, one for the gradient) and a whole way back, some 28 s for 16 game-sides of the network twice as wide.

**What is changed** (`tools/policy_curvature.py`). The length that the product before found tells where to look first, and the first forward there is already the one that the gradient
needs: it is taken again only if its KL misses 0.0015 by more than a factor of 2. And the way back goes over drawn rows, as the pass's does.

**What it costs and how far off it is,** on 16 game-sides of `pi_0006` (4,463 decisions), along a natural step and along the gradient; the error is squared, over the product's square:

| | small network | twice as wide | error |
|---|---|---|---|
| as it was | 12.1 s | 28.9 s | 0.2 to 0.5%: the KL's next order, read one way only |
| two forwards | 8.7 s | 23.8 s | the same |
| and a quarter of the rows (0.004) | 6.0 s | 16.1 s | 0.03 to 0.15% more |
| a fifth of the rows (0.008) | 5.5 s | 15.0 s | 0.08 to 0.4% more |
| three times the KL | | | 0.5% along the step, 2.3 to 2.6% along the gradient |
| **other game-sides** | | | **10 to 22%** |

So a fifth of the rows is taken. The products cost half of what they did, and their errors stay some thirty times under what the choice of the 16 game-sides makes. Moving half of the
game-sides the other way, which would take the next order out, is not worth its code.

### How many products pay (read on January 1, 01:34 to 01:56)

The like lesson of 800 games of `pi_0006`, halved by games. Each half's natural step after every product, and what the other half's lesson promises along it (Elo a root nat, the mean of both halves): the signal that a step holds, free of its own games' luck. Times with the network, the games and the kernels at hand.

| products | over 32 game-sides each | over 16 | over 64 |
|---|---|---|---|
| 1 | 93 in 17 s | 93 in 5 s | 93 in 23 s |
| 2 | 131 in 28 s | 130 in 11 s | 133 in 42 s |
| 4 | 153 in 49 s | 143 in 20 s | 153 in 85 s |
| 5 | **156 in 59 s** | 145 in 26 s | 158 in 112 s |
| 10 | 156 in 118 s | 157 in 52 s | |
| 20 | | 161 in 107 s | |

**Five products give what ten give**, in half the time: a minute less a round of 500 games, a twelfth of it. The rest of the way to the exact step is under the noise of the games' gradient. A round of more games has less of that noise and can use more products.
The first product alone holds a third of the gain that there is (gains go with the square). The metric that the pass's groups tell is what the solver begins from, so this is how much better the exact matrix is than that one.

## Whose decisions the step is measured on (registered 2026-12-31, 06:03, amended at 06:07, before the test's first pass)

The step is the one that gains most by the round's gradient for a given KL, and that KL is a mean over decisions: whose? The pass
takes the products with F, and the KL that sets the length, over game-sides from which the gradient has nothing, first of all. In a round
these are the past selves' sides of the games against them. That was tried on December 29 against the network's own sides in the round's games, and took 3 to 6% more
of the gradient for its length (`docs/small_main_prereg_20261229.md`, departure 6): a step leans towards what the games it is learned from
happened to show, and a product over the same games says that again.

**But the past selves' decisions are not the network's.** On 800 new games of its own the step of `small_quick`'s round 2 had a KL of 0.0177 where 0.0108 was asked.
A direction that moves the network much where it plays itself and little where its past selves play is undercharged, and the solution
leans on it. The natural gradient of a policy is defined by its own states (Kakade 2001). Both faults go away with **the network's own decisions in games that the gradient has nothing from.** In the loop
the games of the round before are such: one step older, already on the disk, at no cost.

*The test* (`own_states.py`): round 6's 2,000 games in four parts of 500, as the line's rounds are now. Each part goes through the pass
by itself, and the step is solved twice from its gradient, ten products each: as until now (100 past selves' sides, then own ones of the part), and over the network's
own sides in the part after the next. Both steps are brought to a KL of 0.05 on 64 own sides of yet another part, which neither the gradient nor a product has
seen, and read by the gradients of the other parts. *What decides:* fresh over others, the slopes' ratio. Two parts first: at a mean of 1.05 or more
with both over 1 the round before's games are taken, at a mean under 1 the way until now stays; between, the other two parts are run
and the mean of four decides at 1.03. *My forecast:* 1.05 ± 0.05. If they are taken, a KL asked is one on own decisions from then on.
(*As first written* the second solution took own sides of the same part, forgetting what December 29 had read.)

*Seen in round 7,* the first of 500 games: what the products tell of the solution should only grow with each, and it went 0.56, 1.68, 3.73, 4.45, 4.67, then 3.01, 3.64, 3.46, 3.66, 5.29. The fall comes with the sixth product, the first over the network's own sides in the round's games: 100 past selves' sides are enough for five.

*Read besides, without deciding anything:* each solution as it was after two, four and seven products, since a round of 500 games may need fewer than ten; they cost a sixth of its time.

**Two parts read (08:17 on December 31): 1.11 and 1.00, in the mean 1.05 ± 0.06.** That is the case between, since one is not over 1: the other two parts are run, and the mean of four decides at 1.03.

*What does not wait for them is the length.* On 64 of the network's own game-sides in new games, the step measured on past selves has a KL of **0.087 and 0.093 where 0.05 was asked** and read; the one measured on the network's own sides in other games has 0.045 and 0.056. So the line's steps of rounds 3 to 11 were some 1.5 to 1.8 times as long as their documents say
(its rounds 7 to 10 on the next round's games: 0.072, 0.071, 0.077, 0.078).

*Fewer products:* after two of the ten a solution gains 0.82 to 0.92 of what it gains after ten, after four 0.94 to 1.05, after seven 0.98 to 1.05.

