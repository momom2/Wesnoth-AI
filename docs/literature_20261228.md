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
- Fast matrix multiplication, reversible layers and 8-bit or bf16 numbers do not
  fit this card or this network. (Sparse products stood here too, until a whole
  wave shared what it skips: below.)

## Nine ideas weighed on 2026-12-30

Four readers looked for what could still speed the small network's line up, in
the literature and in the program, and a fifth tried to refute what they
brought. The factor is on the Elo a day, by the fifth.

| idea | verdict | factor |
|---|---|---|
| Products that skip the hidden neurons that are off in all the rows of a wave, to the same bits | worth a test on the card | 1.045 (1.00 to 1.08) |
| Start each part of a round before the last one ends: 45 s of a round pass between the last game and the pass at full rate and between the step and the next servers | worth a test; rounds of 4,000 games save as much, if steps of twice the KL hold | 1.03 |
| A baseline for each credit by map, side, factions and turn: unbiased, 5 to 6% off the credits' squares | a table fitted beside the network, which the user's rulings of 2026-11-12 and 2026-11-17 took out: not built, theirs to reopen | 1.05 |
| One kernel for the whole embedding, one for its gradient | weak: everything outside the layers is 72 s of a round at most | 1.025 |
| One map row for a block of four hexes (3 x 3 in arXiv 2606.23348) | weak for the small network; kept in mind for the larger one's own games, whose rows would halve | 1.0; 1.2 (0.8 to 1.8) |
| A step's KL priced by the choice it blurs | weak: the two prices it rests on are 1.7 errors apart | 1.02 |
| Credit which units act, not the order they acted in | weak: the estimate strays as soon as the next law depends on the order | 1.03 (0.90 to 1.13) |
| A fading pull towards the small network in the larger one's own games | item E of `work_plan_20261228.md` already | 1.15, in the first week only |
| Richer choosing heads | wrong: the 16% of the signal that it rests on is 3% in the step's own metric | 1.00 |

What came of the first: `../training/metrics/products_on_20261230/README.md`.

## A sober yardstick

Self-play policy gradients from an already strong chess network, without search,
gained 10 to 17 Elo, each with an error of 8, and only with a pull towards the
start or a tuned temperature. Gains here will be slow whatever the method.

## Read on 2026-12-31: a better judge, a wider network

- **Values learned from the next position alone** (Boige, Boumaza, Scherrer,
  September 2026, https://arxiv.org/abs/2609.09094). In Connect Four, Hex 7x7
  and made-up games, held against exact solutions: self-play whose value network
  learns only "the best that one move leads to" ends with more accurate values
  than AlphaZero's, which learns whole results, and is stable over 20 seeds.
  The player that looks one move ahead with it keeps up with a searching one at
  much less cost. The authors guess, and say so, that taking turns makes errors
  cancel. **Shown** for small boards without dice or hidden facts.
  *Here:* returns that lean on the next estimates alone (λ = 0 and 0.5) made the
  judge worse over 2,000 games (squared error 0.545 and 0.515 against 0.496).
  The player that looks one move ahead is what the match with the judge's word
  tries (`training/metrics/lesson_truth_20261230/README.md`).
- **Strength and size** (Neumann and Gros, https://arxiv.org/abs/2210.00849 and
  https://arxiv.org/abs/2412.11979). AlphaZero's Elo grows with the logarithm of
  the number of weights in Connect Four and Pentago. In Oware and Checkers it
  falls again past some size: the largest networks learn the many late positions
  and forget the few early ones. **Shown**, each network trained for long.
  *Here:* so a wider network was worth a trial. It had it that evening, with the
  small one as its control: by one step of the better judge's lesson the network
  twice as wide gained +42 ± 9 Elo and the small one +61 ± 9
  (`training/metrics/advice_and_size_20261231/README.md`). So size was not what
  held the small one back. A wider one can be grown from it when it stops.
- **Learning parts of the result** (KataGo, https://arxiv.org/abs/1902.10565):
  the value network also learns who will own each point and the score, and needs
  fewer games. *Here:* learning the players' moves beside the result did not pay
  over 8,000 games. Who will hold each village and which units will live has not
  been tried.
- **SOAP** (Vyas and others, https://arxiv.org/abs/2409.11321): Adam's rule along
  the axes in which each matrix's gradients vary, in place of its rows and
  columns. **Shown** by its authors for language and image networks: fewer steps
  to the same loss than Adam and than Shampoo.
  *Here:* the judge learned more from the same 16,000 games by it, 5.5 thousandths
  of a move's worth told for 5.1 by Adam. For the players' own step the natural
  step is better still (`training/metrics/lesson_truth_20261230/README.md`, `training/metrics/natural_step_20261229/README.md`).
- **Advantages learned directly** (Pan and others, https://arxiv.org/abs/2109.06093,
  and with a term for the world's own luck https://arxiv.org/abs/2402.12874): fit
  each action's worth over the policy's mean to the return, no value beside it.
  *Here:* tried twice on the judge's word on drawn moves, by small steps and by one
  whole step. It mostly learned to say less, and told no more.
- **How hard an estimate should be held to the next one** (Ueno and others 2011,
  https://jmlr.org/papers/v12/ueno11a.html): the harder, the less happens between
  the two. *Here:* the joint lesson for the turn's end came from it. What it was
  to mend was a frozen swing of the teaching and no fault, so it was dropped.
- **The mean of a network's weights** (Polyak and Juditsky 1992, from memory): the
  mean over the last steps has no swing. *Here:* the judge is that mean since
  0.84.0, and this told more than any change of its lesson.
