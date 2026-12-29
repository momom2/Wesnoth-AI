# What the literature says about this training, as of 2026-12-28

A summary of six surveys made that day (self-play algorithms, noise and credit,
optimisation, use of data, games whose turn is a chain of actions, speed). It
keeps what bears on a decision here. Marks: **shown** in controlled comparisons;
**used** by strong systems without a comparison; **ours**, a calculation or an
inference for this project. The order of work that follows from it is in
`docs/work_plan_20261228.md`.

## Where this project stands

The strongest recent players of long games with hidden information use the same
kind of algorithm as this one: self-play policy gradients with a win estimate
and no search in training (Stratego, arXiv 2511.07312; Generals.io, arXiv
2606.23348; Dou Dizhu). They saw a billion decisions or more; the larger network
here will see about a million a day. So what limits this training is the noise
of each game's lesson and the time of the backward pass, not the theory of
equilibria. (ours)

## What helps, by strength of evidence

1. **The backward pass on part of the decisions.** Generals.io kept the 25% of
   decisions with the largest advantages and ended 243 Elo above keeping all, at
   equal hours, five seeds a setting. Two other systems do the same, and Stratego
   too. All of them are biased: they drop the rest. The unbiased form draws a
   decision with a probability in proportion to the size of its gradient and
   divides by it. **Shown** (the biased form); proven (the unbiased one). By a
   second reading of the paper this part alone was not significantly better
   (p = 0.08), so the 243 Elo are not to be leaned on.
   *Here:* 16 to 25% more noise at a quarter of the decisions on the small
   network's games, 57% on the larger one's, 21% at 35%.
2. **An average of the weights plays; the raw weights learn.** Generals.io: ahead
   at every checkpoint after the start of three runs, by 65 Elo on average.
   Window 1 to 10% of the run. **Shown.** *Here:* the larger network's average
   plays its matches already; self-play does not use one yet.
3. **A step that shrinks,** about as one over the round's number, or is cut when
   gains stop. The five strongest game players read all do it. Its mechanism is
   noise in the steps, which is what holds the small network's plateau here.
   **Used**, and shown in supervised training. The two closest systems set
   nearly the same course by hand: Stratego an Adam rate of 0.5 / k^1.1 over the
   iterations k, held between 5e-6 and 1e-4 (it calls the course crucial
   against plateaus); Generals.io 0.5 (s/512 + 1)^-1.1 over its updates s,
   between the same bounds, and of three courses that it tried the range told
   more than the shape. *Here:* the natural step's KL can fall as one over the
   round, and where it starts to fall follows from what a nat of noise costs
   (`training/metrics/natural_step_20261229/`, "What a nat of noise costs").
4. **A strong teacher's whole law on the learner's own games, with a weight that
   fades** ("kickstarting", arXiv 1803.03835): a large student with a small
   teacher reached the teacher's level in a tenth of the frames and ended 43%
   above it. With a constant weight it stayed below. **Shown**, in other games.
   *Here:* the test of October closed 100 of 105 Elo in this form.
5. **Taking the dice out exactly.** The simulator knows each fight's odds, so the
   win estimate after the roll less its mean over the outcomes can be taken off
   the lesson with no bias. It cuts the error of measured strength by 18 to 85%
   in poker and backgammon (AIVAT, arXiv 1612.06915), and in backgammon it broke
   a plateau of learning. **Shown** for measuring, once for learning. Nobody has
   published it for self-play policy gradients. *Here:* fights are 17% of the
   squared changes of the win estimate, so at most that much.
   **The same for the later moves** (added in the evening). Fan and Farina, "GAE
   Falls Short in Imperfect-Information Self-Play Reinforcement Learning" (May
   2026, arXiv 2605.19235, a preprint): even with a perfect win estimate, a move's
   credit carries the luck of every move drawn after it, the other side's too.
   They take off each later change what an estimate by action foresees of it, less
   its mean under the acting player's law. At λ = 1 this leaves the lesson's mean
   as it was whatever that estimate says (their theorem 3.1); the noise falls only
   if the estimate is good. By their figures, over 15% less exploitability than
   the usual methods in three middle-sized games, and 0.152 ± 0.004 a deal against
   PerfectDou at about the same number of steps. **Shown** by its authors; I read
   the main text, not the appendices. *Here:* on the logs of the old loop 59% of
   the noise of a move's credit (λ 0.95) comes from changes across turn switches
   and 29% from later moves of the same turn. A network cannot foresee those
   changes here: the credit's noise stayed at 1.04 to 1.09 of what it was, where
   0.85 was asked for, and the idea is dropped
   (`training/metrics/foresight_20261228/`).
6. **A win estimate of its own network, seeing both sides, taught on many
   rounds.** Unbiased, as long as it sees what the player saw as well: Baisero and
   Amato (arXiv 2105.11674) show that an estimate from the full state alone can
   mislead a player who remembers what it saw. Results
   are uneven: large in three strategy or simulation games, one to four points of
   win rate in card games (PerfectDou, arXiv 2203.16406), nothing in one careful
   mahjong test. **Mixed.** *Here:* taught on stored games it explains 50% of the
   results where the players' own estimates explain 43% and the truth 60%, and
   averaged with theirs it makes a better lesson at the same bias
   (`training/metrics/critic_20261228/`). No games of a loop with it yet.
7. **A lower weight for later changes in the policy's lesson** (λ of 0.5 to 0.95
   a decision, or a decay counted in turns) than in the win estimate's target.
   **Used** by all; few comparisons. It trades noise for bias.
8. **A pull towards the network's own recent average** in place of a bonus for
   random play. Shown in small games only.

## What it does not support here

Leagues, exploiters and more past opponents; several passes over the same games;
larger batches for their own sake; another optimizer for its own sake; a bonus
for random play from a strong start; search as the teacher; learned models of the
game, since the simulator is exact; hindsight credit; cutting a game into pieces.

## Speed

- The published rates for this family of cards are 5 to 20% above what the pass
  reaches in products, and two to three times above in attention.
- **The largest possible gain needs another input:** read the position once a
  turn and add short rows for what changed. The support is indirect (language
  models live from it). Nobody has published it for a game of this kind. This is
  piece A of the plan.
- Sparse products, fast matrix multiplication, reversible layers and 8-bit or
  bf16 numbers do not fit this card or this network.

## A sober yardstick

Self-play policy gradients from an already strong chess network, without search,
gained 10 to 17 Elo, each with an error of 8, and only with a pull towards the
start or a tuned temperature. Gains here will be slow whatever the method.
