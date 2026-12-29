# The natural step in the loop: a second line beside the running self-play test

*Registered on 2026-12-29 at 05:41, before it runs. Changed at 05:48, before its first game: the step's
length, the forecast and what decides, after an error in a unit ("Changed before the start").*

**The question.** Does the self-play loop gain more from the same games when the policy's step is the
natural one and not Adam's?

**What is known** (`../training/metrics/natural_step_20261229/README.md`). A round's gradient is nearly
all noise, and how the optimizer scales it decides how much noise a step carries for its progress. By the
old small loop's own gradients a step by the two sides' covariances of each weight matrix carries 1.5 ± 0.2
times Adam's progress for its noise where the loop rose (rounds 0 to 608), and 3.9 ± 1.2 times on the 400
rounds where it stood level. One long such step from round 1,040's network, along the gradients of those
400 rounds, plays 20.9 ± 8.7 Elo above it (1,600 games), where Adam had gained nothing from them. That was
a third of what the arithmetic promised. Whether many small steps gain is open.

**What runs.** The running test (`turn_selfplay_prereg_20261228.md`) stops after round 32 and its match,
and a second line goes on from its network, in a folder of its own (`wesnoth_runs\small_natural`): rounds
33 to 64 as the test would play them, with the same lesson, the same seeds, the same draws of past selves
and the same matches. One thing differs:

- **The policy's step:** `--natural-kl 0.001` in Adam's place, for all but the value and belief heads, which
  keep Adam at the test's rate. Its metric starts from the gradients of rounds 22 to 32 and takes in each
  round's after it (a weight of 0.98 a round).
- **Its length** goes by what noise costs, by a rule set at 04:41 on December 29, before that price was
  read (`../training/metrics/natural_step_20261229/README.md`, "What a nat of noise costs"). A round gains
  a·√KL and loses c·KL, c being the price, and a comes from the running test's own gradients: what its
  networks moved by between rounds 16 and 24 reads +8.7 ± 2.4 Elo along the gradients of rounds 25 to 30.
  With a natural step worth 1.5 to 3 times Adam's and half of the first order real, the best KL a round is
  **0.0025 where a nat costs over 250 Elo, 0.005 from 120 to 250, and 0.01 under 120**: longer steps would
  gain more still by this reckoning, and are not taken at once.
- **The price reads 253 ± 89 Elo a nat** (05:24, two matches of 800 games), so by that rule the KL would be
  0.0025. **It is 0.001 instead** ("Changed before the start").
- For comparison, Adam's steps in the running test: 7, 15 and 23 of its rounds moved the policy by a KL of
  0.006, 0.031 and 0.058 a decision, which is 0.0018 to 0.0028 for each round's gradient once Adam's
  average is reckoned in; its step along one round's gradient alone has 0.0015.
- **The length is kept by measuring it:** each pass reads one group of its games once more by the network
  before the last step (a forward, about 1% of a round), and the next step goes by the KL that the last one
  really had. The first step has only the rounds' gradients to go by and may be off by a half.

The code is `exp/next-lesson` at 885f8e22 (CI run 52438044791, green). Its kernels are newer than the running test's
(0.69.0): the arithmetic is the same but for rounding, and a round takes less time.

**Before the start** a try on the card: a natural step along round 32's gradient, from the network that
played it, has a KL of 0.0022 on that round's games, where 0.0025 was asked for. An independent review of
the code found no defect in it.

**Changed before the start (05:48).** The rule's lengths were reckoned with what a step gains a root nat in
the step tool's own unit, before the card had read it. The card's KL is twice as large (a stretch of 418 to
472 where the tool had read 211). So a round's own gradient gains 17 to 20 Elo a root nat to first order and
not 28. Games show between 0.64 of the first order and all of it. At 253 Elo a nat the best KL a round is then
between (0.64 · 17 / 506)^2 = 0.0005 and (20 / 506)^2 = 0.0016. At 0.0025 the noise of 32 steps would cost what
they gain, or most of it.

- **The step's KL is 0.001 a round.**
- **The forecast is +8 for the 32 rounds, between 0 and +15:** they promise 17 to 20 to first order, and their
  noise costs 8.
- **So the match after round 64 cannot show the gain:** its error is 8.5. It can catch harm, and rule 1 below
  is replaced by this one: **under -9 the step is dropped and the cause looked for; otherwise the line goes
  on** as the small network's next line, registered in a document of its own, with a match against round 32's
  network once the step has had some 128 rounds, where the same arithmetic promises 20 to 35 Elo. Adam is not
  the safe choice in its place: its first 32 rounds of the running test gained nothing (below), nor did the
  old loop's last 400.

**What decides** (as first registered; rule 1 is replaced above).

1. After round 64: 1,600 games of the line's network against round 32's, the one it started from, both
   sampling, seeds from 920,000 (standard error about 8.5).
   - **+9 or more** (one standard error over nothing, and over what Adam's own first 32 rounds gained,
     below): the natural step takes Adam's place in the small network's next line, which takes over the
     running test's question and bar (+212). The running test ends at round 32.
   - **Under 0:** the step is dropped, and the cause is looked for.
   - **Between:** 1,600 games more, seeds from 930,000. One standard error over nothing for the 3,200
     together (+6) takes the step, less drops it.

   A first draft asked for +30, before the price of noise and Adam's own match were read. By those the line
   cannot be expected to bring that, and Adam's cannot be told from nothing. The rule was changed at 05:38,
   before the line's first game.
2. It ends early by the loop's own rule (two matches in a row more than three standard errors under the
   first), or if a tool's barrier fires.

**Adam's own gain in the same measure:** 800 games of round 32's network against the one that the running
test started from, both sampling, seeds from 960,000, played before the line starts (written at 04:42, before
its first game). A line's first rounds should gain more than its later ones, so this is what Adam would gain
at the most from round 32 to 64. My forecast: +25; the first order along the test's own gradients says +30
to +50, its matches against the reference about +7 ± 10. **It reads -4.3 ± 12.3** (395 of 800; -2.8 ± 10.9 with
the dice's luck taken out): Adam's first 32 rounds gained nothing that games can show.

**My forecast, replaced above:** +10 for the line, between +5 and +25. By the price, 32 steps of 0.0025 cost
20 Elo; by the bank's gradients they promise 28 to 45 to first order, of which games may show two thirds or
all. (Before the price was read I had written +25.)

**What it costs.** About four hours of the card, by which the running test's end moves back.

**What is read besides:** each round's KL, stretch and rate (`natural` in `progress.jsonl`), and the
matches against the reference beside the running test's.

## Results

**Rounds 33 to 40** (December 29, 05:51 to 06:48), and the line ends there: the small network's next line takes over
with a better solution for the step (below). The match after round 64 is not played.

- **The step has the length it is asked for.** For a KL of 0.001 the rounds' steps read 0.00066, 0.00097, 0.00126, 0.00074,
  0.00095, 0.00084 and 0.00090 on the next round's games.
- **What the steps promised.** Along the next round's gradient they gained +0.67 ± 0.58 Elo a round to first order, where the
  arithmetic says 0.54 to 0.63.
- **No part runs away.** The three small tables of the newest inputs moved most, by 58, 39 and 12% of their size in eight
  rounds; every other part by less than 2.1%. The largest of them, the units' second projection, was still growing under Adam.
- **The match after round 40:** 594 of 800, +183.7 ± 14.0, the same count as round 32's; with the luck of the dice and
  the seeds taken out +176.1 ± 11.1 against +194.1 ± 11.5. Eight rounds should bring 5 Elo: this shows neither gain nor harm.

**Why it ends.** The step here divides by the two sides' covariances of each weight matrix by itself. On the card the
policy's own curvature shows what that leaves out: a few directions in which the parts move the policy together, 50 to 270
times stiffer than the metric has them, take about half of a round's step and have nothing left to gain. A few products
with the curvature itself take that back, and one long step solved so along all past evidence promises three times as
much for its KL (`../training/metrics/natural_step_20261229/README.md`). The line that comes next has both
(`small_main_prereg_20261229.md`).
