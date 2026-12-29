# The small network's line: what was read beside its matches

The run and its results: `docs/small_main_prereg_20261229.md`. The programs of its steps that this folder
lacks are at commit fc44b637, with the code they ran on (`git show fc44b637:<path>`). Written on 2026-12-29 at 12:51.

## λ over the days

`lambda_course.py`: a lesson pushes along the true gradient and along a wrong direction, its estimate's error, which does not
fade while the network learns; each round's step is as long as its slope and the price of noise ask for. What the lessons keep, get
wrong and their noise: `../critic_20261228/README.md`. The Elo gained after 1.3, 3, 7 and 14 days, with the wrong part as it was read
and twice as large in squares:

| λ | as read | twice as large |
|---|---|---|
| 0.90 all along | 39, 46, 55, 65 | 26, 24, 25, 32 |
| 0.93 all along | 39, 48, 59, 69 | 32, 35, 40, 46 |
| 0.95 all along | 36, 48, 59, 70 | 32, 40, 46, 54 |
| 0.97 all along | 31, 43, 56, 67 | 29, 39, 48, 56 |
| 0.90 for 0.3 days, then 0.93 | 39, 48, 58, 69 | 30, 34, 39, 46 |
| 0.90 for 0.3 days, then 0.95 | 37, 47, 59, 70 | 31, 38, 45, 53 |
| 0.90 for 2 days, then 0.95 | 39, 47, 58, 70 | 26, 29, 40, 51 |

As read, λ hardly matters; if the wrong part is larger than read, an earlier rise is worth ten Elo and more. That is departure 9. The
levels themselves lean on a slope of 300 Elo a root nat that falls by e every 162 Elo, and are no forecast.

## Where the rounds' signal lies

From the products of 35 rounds' gradients (the running test's last 11, the natural line's 8, this line's first 16), in the step tool's coordinates,
in which a round's noise is about the same in every number:

- **By the metric's eigenvalue** the signal a number holds rises steadily: 0.74 of the mean where the eigenvalue is 0.015 to 0.03 of the
  mean one, 1.1 at 0.25 to 0.5, 1.5 at 2 to 8, about 3 over 64. Weighing the bands by it would bring some 10% of the pace, read on
  the same rounds that it was fitted on: not built.
- **By layer** it is about even; layers 4 to 7 hold a little more. **By kind of weight:** the attention's inputs 0.33, the
  hidden layers' first weights 0.27 and second ones 0.23, the attention's outputs 0.11, all that is outside the trunk 0.05. So there
  is no part to leave out of the step, and none to favour.
- **It is spread evenly.** If few numbers held most of it, the evidence of many rounds could be cleaned by trusting the numbers that stand out from their
  own noise. Half of 38 rounds made the evidence and its noise, the other half read it (12 splits): shrinking each number by how far it stands
  out leaves the pace as it was (1.004 in squares), by its row and column 1.07, by its block 1.2 ± 0.1. A first try had 1.33 for the numbers, but its noise
  had been estimated from both halves, which picks out the numbers on which they agree. Not built.

## Other players

`other_players.py`: matches of several networks against one opponent on the same seeds, paired; and a loop's games against its past
selves beside its matches against the reference. In the old loop the two agree (27,040 games); the line of December 29 gained in
direct play and not against the reference (the run's document, "Round 20's network against other players").

`where_won.py`: when and how a match's games are won and lost, and what their material says of it. `moves_by_value.py`: moves,
attacks and recruits a turn by the mover's win estimate, over a loop's rounds (the run's document, "The quick win").
