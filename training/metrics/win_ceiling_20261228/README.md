# How much better could the win estimate be?

Written on 2026-12-28 before the reading. A self-play step weighs each decision by how the win
estimate changes after it (`docs/turn_selfplay_prereg_20261228.md`). The estimate explains 45%
of the results and has not improved in 1,040 rounds of the small loop
(`../speed_survey_20261228/algorithm.md`, 3.4). Nothing on record says whether the rest is luck
still to come, which no estimate can know, or the estimate's own error, which a better one would
take away.

That it has an error of its own shows in how it moves. A perfect estimate's changes over a side's
game add up, in squares, to about 1, the spread of the result. This one's add up to about 3
(0.0107 a decision, some 280 decisions a side): two thirds of its movement is taken back later.
Those movements are what a lower λ puts into the lesson, so a better estimate would allow a
lower λ and a much less noisy lesson. (Added at 19:58, before the reading: the mean of both
sides' estimates, which the test's lesson uses, moves almost as a true chance would,
`../lesson_noise_20261228/README.md`. So what it lacks is not steadiness but knowledge, if
anything.)

## The reading

**Twin games.** A stored game is replayed move by move up to one of its decisions, drawn alike
among them, and played on from there eight times with dice and choices of their own
(`play_twins.py`, `twin_game.py`). For two such games with results z1 and z2 and an estimate V at
the fork, the mean of (z1 - V)(z2 - V) is the square of V's distance from the true chance of
winning: the luck after the fork is independent in the two and drops out. Each game counts by its
length, so the mean is over decisions, as in the lesson (`read_twins.py`).

- **The games:** the 204 that the third test's network played against itself in the rehearsal's
  first round, and the same network plays them on: 1,632 games, about 14 minutes of the card,
  while the self-play test waits for its code's CI run.
- **The error** should be about 0.012 in squared error, where the estimate's own is about 0.52.
- The truth here knows what both sides know. A network used only in training may see that too
  (user ruling 2026-10-19), and hidden units were worth 3% in the earlier critics.

**What it decides,** on the mean of the two sides' estimates, which the lesson uses:

- Its own part under 0.03: the estimate is about as good as can be. No better one is built.
- 0.06 or more: a network of its own that learns the results alone is built and tested on stored
  games, and these same positions judge it.
- Between: only the cheapest form is tried on stored games, the results' lesson allowed into the
  whole network.

Checked on the processor with four games: the twins' pasts are the stored games', decision for
decision, and the estimate at the fork is the stored one to 0.0003.

## Results

**Its own part is 0.166 ± 0.025 of a squared error of 0.565 ± 0.039: a network of its own is
built** (2026-12-28, 19:45 to 19:59 on the card, 1,632 games; read at 19:59;
`result/twins.json`). The bound was 0.06. The truth would explain 60 ± 3% of the results where
the mean of the two sides' estimates explains 43.5%.

| the mean of both sides' estimates, at | positions | squared error | its own part | it explains | the truth would |
|---|---|---|---|---|---|
| all decisions | 204 | 0.565 ± 0.039 | 0.166 ± 0.025 | 43.5% | 60.0 ± 3.4% |
| a side's turns 1 to 5 | 64 | 0.944 ± 0.038 | 0.227 ± 0.058 | 5.6% | 28.2 ± 5.6% |
| 6 to 10 | 60 | 0.654 ± 0.074 | 0.195 ± 0.056 | 34.6% | 54.1 ± 5.8% |
| 11 to 20 | 63 | 0.366 ± 0.067 | 0.131 ± 0.035 | 63.4% | 76.4 ± 5.5% |
| 21 on | 17 | 0.175 ± 0.073 | 0.086 ± 0.043 | 82.5% | 91.2 ± 5.8% |

- One side's own estimate: its own part 0.185 ± 0.027.
- Over all decisions of these 204 games the mean's squared error is 0.551 ± 0.029, over the 1,632
  twin games 0.529 ± 0.009, and over the small loop's rounds 961 to 1040 0.521. The network here is
  the third test's copy of round 1040's.

**Some of what it misses is plain** (`setups.py`, `first_v.py`; the small loop's rounds 609 to
1040, 44,064 games against itself). At a side's first decision the estimate explains 0.7% of the
results. The map, the side and the side's own faction, which it is shown, explain 7.8% on games they
were not fitted on: Northerners win 74% of their games as side 1, Drakes 41%. With both factions,
which the two sides do not know of each other at first, it is 14.7%. The estimate passes the first
of these at the fifth turn and the second at the sixth. Its head reads one row, which only the
choice of moves has shaped.
