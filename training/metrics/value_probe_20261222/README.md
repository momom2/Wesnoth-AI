# Why the larger network's win estimate stopped improving (2026-12-22)

The larger network copies the small network's stored games
(`docs/large_network_prereg_20261204.md`, step 5). Its win estimate has
stood at a squared error of 0.72 to 0.76 since step 3,000, where the
players' own estimates read 0.52 to 0.55 and an estimate that says nothing
reads 1. Self-play weighs every decision by this estimate, so the cause is
wanted before self-play starts.

Diagnosis only: nothing is trained, the card is not used, and the run is
not touched. The programs read a kept copy of the network
(`legs/step_006000/pi.pt`) on the CPU, at idle priority, 4 threads.

## What is read, and what each outcome means

Written on 2026-12-22 at 18:09, before any reading of `value_probe.py`'s
output.

`value_probe.py` runs whole stored game-sides forward, one side a game, from
the 320 games that stand last in the teaching's order, which it has not been
taught. At every decision it keeps the network's own output rows: the global
row, which the win estimate's head reads, and the means of the unit rows, the
hex rows and the memory's, and the end-of-turn row.

`read_probe.py` then fits a straight line (a ridge) from each of those rows
to the estimate the player logged, on some game-sides, and reads it on
others. The players' estimate is the target because it changes at every
decision, where a game's result is one number a game-side.

- **The head is at fault** if the line from the global row alone comes
  within 0.05 of the players' error: the row says who is winning, and the
  head, taught on 4 results a step, does not read it. Then only the head's
  target has to change.
- **The row is at fault** if that line stays near the head's own error and
  a line from another row is better by more than 0.05 and two standard
  errors: the network knows, and the row the head reads does not say it.
- **The network does not know** if no row comes near the players' error:
  copying the moves has not taught it who is winning, and only a loss that
  reaches the shared layers can.

The control is the small network of round 1024 on the same games: the same
fit from its global row has to come out near the players' error, or the fit
is not to be trusted with this many games.
