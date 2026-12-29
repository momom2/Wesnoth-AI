# The natural step in the loop: a second line beside the running self-play test

*Registered on 2026-12-29 at {WHEN}, before it runs.*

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

- **The policy's step:** `--natural-kl {KL}` in Adam's place, for all but the value and belief heads, which
  keep Adam at the test's rate. Its metric starts from the gradients of rounds 22 to 32 and takes in each
  round's after it (a weight of 0.98 a round).
- **Its length** is about what Adam's steps in the running test come to. By the card, 7, 15 and 23 of its
  rounds moved the policy by a KL of 0.006, 0.031 and 0.058 a decision, which is 0.0018 to 0.0028 for each
  round's gradient once Adam's average is reckoned in; Adam's step along one round's gradient alone has
  0.0015. So both lines carry the policy about as far a round, and what differs is the direction. A longer
  step would suit a direction that is worth more: by the survey's balance the best length is 0.0024 where
  the natural step is worth 1.4 times Adam's, and 0.005 where it is worth twice. The shorter is taken.
- **The length is kept by measuring it:** each pass reads one group of its games once more by the network
  before the last step (a forward, about 1% of a round), and the next step goes by the KL that the last one
  really had. The first step has only the rounds' gradients to go by and may be off by a half.

The code is `exp/next-lesson` at {COMMIT} (CI run {CI}). Its kernels are newer than the running test's
(0.69.0): the arithmetic is the same but for rounding, and a round takes less time.

**Before the start** a try on the card: a natural step along round 32's gradient, from the network that
played it, has a KL of {KLREAD} on that round's games, where {KL} was asked for.

**What decides.**

1. After round 64: 1,600 games of the line's network against round 32's, the one it started from, both
   sampling, seeds from 920,000 (standard error about 8.5).
   - **+30 or more:** the natural step takes Adam's place. The line goes on as the small network's main
     line, with the running test's question and bar (+212), and the running test ends at round 32: Adam's
     line is forecast to gain about 14 in as many rounds.
   - **Under 0:** the step is dropped, and the cause is looked for.
   - **Between:** the running test plays its own rounds 33 to 64. Then 1,600 games between the two lines'
     networks, seeds from 930,000, decide by two standard errors.
2. It ends early by the loop's own rule (two matches in a row more than three standard errors under the
   first), or if a tool's barrier fires.

**My forecast:** +25 for the line, +14 for Adam's. The balance that the survey fitted to the old loop
gives +25, +37 and +60 where the step is worth 1.4, 2 and 4 times Adam's for its noise; the long step's
matches gave a third of the first order.

**What it costs.** About four hours of the card, by which the running test's end moves back.

**What is read besides:** each round's KL, stretch and rate (`natural` in `progress.jsonl`), and the
matches against the reference beside the running test's.

## Results
