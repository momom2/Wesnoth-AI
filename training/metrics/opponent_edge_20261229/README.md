# The win estimate in games against weaker opponents

2026-12-29. `docs/board_turn_prereg_20261229.md`, departure 2.

The value estimate is taught on a network's games against itself and is asked, in the games against its past selves, about
an opponent it is not told of. `calibrate.py take` reads both sides' estimates and the results of a loop's rounds, `read` makes
the tables; `result/rounds_01_15.txt` has them for the line `small_ends`, 7,500 games against 14 past selves and 7,500 against
itself.

- Against past selves the network wins 0.18 more often than an estimate of 0.4 to 0.6 says in its first four turns, 0.12 in turns
  5 to 7, 0.04 to 0.07 later. Against itself the same estimates are right within 0.04.
- One number an opponent mends most of it: an edge in the log-odds of winning, of which exp(-t / 9) is left at turn t
  (`with_edge`, `fitted_edge`, `wesnoth_ai/pg_loss.py`). Held-out log loss a game: 0.526 without, 0.477 with it. The nine turns are a
  constant (`docs/design_constants.md`): eight and ten read the same.
- The edges, 0.09 for the line's own last network to 1.79 for the simple loop's first, follow the opponents' age.
- In self-play too the estimates are a little too timid, at both ends by 0.04 to 0.1. That is not mended here.
