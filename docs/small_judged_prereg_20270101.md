# The small network's line whose games decide how far each step goes

Registered on January 1, 2027, at 02:22, before any of its rounds. It follows `small_like` (`docs/small_like_prereg_20261231.md`).

## Why

- Eight rounds of `small_like` gained +41 ± 9 Elo over their start. Its lesson promises as much for the next eight steps the same way, and games say that way is used up: -40 ± 12 for another stretch of it, -168 ± 10 for twice its length.
- The lesson holds a move against others by the judge's word right after each. That word is right about a new way and keeps its promise along a way already gone; what comes after the moves tells the truth there. So a line that follows the lesson alone goes past the best point of every way.
- Most of a round of 500 games goes into starting, solving and steps too noisy to measure. A round of 2,400 games costs some 40 minutes where five rounds of 480 cost 55, and its one step is long enough for a match to tell its worth.

**The rule of this line: the judge proposes a direction, games decide how far to go along it, and what games have decided is not opened again by the lesson.**

## A round

1. 2,400 games: 2,000 against itself, 400 against past selves. Eight moves drawn beside each move played, among its like (other ways of the same unit, other recruits).
2. The judge reads the games, then learns from them.
3. The lesson: the like moves by the judge's word, and with a weight of 0.08 what came after each move (λ 0.87). The weight was 0.05 for 500 games; the more games, the more of it is signal.
4. One natural step of KL 0.15, by eight products over 48 game-sides each. It leaves out the ways that games have settled (`--settled`): the two halves of the way of `small_like`, and this line's own steps, eight ways at most, the oldest forgotten first. The win estimate learns as before.
5. A match of 800 games: the network after the step against the one before it, both sampling, seeds from 860,000 on.
6. Along a step the gain is a·t - C·t² (t = 1: the whole step), with C = 150 Elo for each nat of its KL: noise cost 137 ± 15 a nat in games, the way of `small_like` 160. So one match gives the best point, **t = 1/2 + J / 2C** (J: the match's Elo), held within 0 and 1.5. An error of 12 Elo in J moves t by a quarter, which costs 1.5 Elo. The line goes on from there.

It begins at 0.8 of the way of `small_like`'s eight rounds. Its judge is the one that the teaching running now leaves (`training/metrics/lesson_truth_20261230/README.md`, the trial of two rates, then 36,700 games of matches between today's networks). The program is `wesnoth_runs/tools/line_judged.py`, outside the repository while this is a test.

## What decides

- **After four rounds** the network against the line's start, 1,600 games, both sampling.
  - +30 or more: it goes on as it is.
  - +10 to +30: four more rounds, then +50 for all eight is the bar.
  - Under +10: it stops, and I look for the cause.
- **After eight rounds** 1,600 games against the reference, sampling against its own decode, beside the start's. At least half of the direct gain must show there, two errors allowed.
- A round whose step is worth nothing (t of 0) twice in a row stops the line.

*Expected:* +15 ± 8 a round, +45 ± 20 after four.

## Results

(none yet)
