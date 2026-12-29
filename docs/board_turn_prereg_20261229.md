# Both sides play the board from the same end (registered 2026-12-29)

## The question

The encoder takes the side to move as its frame for what is ours and what is theirs, but not for where things are: the rows carry the
map's own coordinates, and the network reads them through one table for the columns and one for the rows. Most boards for two look
the same from either end. Turned by half a circle, or mirrored, the board comes to lie on itself with one start on the other. So
the first side and the second play the same game from two ends, and nothing tells the network so. Programs for other board games lay the board
for the player to move (AlphaZero: "The board is oriented to the perspective of the current player", https://arxiv.org/abs/1712.01815).

`wesnoth_ai/board_turn.py` finds the turn or the mirror by the terrain alone. **16 of the pool's 21 boards have one** (66% to 100% of
their hexes fall on one of the same terrain; on 14 the second side's start falls on the first's hex, on two beside it). The
other five have none (at most 60%).

## What was read first (2026-12-29, 13:58 to 14:06)

`../training/metrics/board_turn_20261229/two_ways.py`, on round 20's network of the small network's line and the second side's decisions in
four games of each board, as they lie and laid as the first side sees them:

- **It plays the two ends differently:** a KL of 1.23 nats a decision on the 16 boards (11,937 decisions), more than the entropy of its laws
  (0.7). Naming the side to move as side 1 changes little (0.006), on the board as it lies and on the board turned alike.
- **It learns them apart:** the gradient of the same move at the same position from the two ends has an overlap of **0.11** in the metric
  of the steps (1: the same lesson; the renamed side alone: 0.97). So nearly all that a game teaches about one end is lost on the other.

| board | decisions | KL, turned |
|---|---|---|
| Arcanclave Citadel | 1475 | 3.02 |
| Howling Ghost Badlands | 533 | 1.42 |
| thousand stings garrison | 424 | 1.38 |
| Tombs of Kesorak | 641 | 1.19 |
| Aethermaw | 429 | 1.13 |
| Clearing Gushes | 1182 | 1.10 |
| Hellhole | 783 | 1.08 |
| The Freelands | 828 | 1.08 |
| Sablestone Delta | 353 | 1.02 |
| The Walls of Pyrennis | 724 | 0.97 |
| Basilisk | 649 | 0.89 |
| Weldyn Channel | 848 | 0.83 |
| Hamlets | 721 | 0.83 |
| Swamp of Dread | 595 | 0.82 |
| Den of Onis | 921 | 0.69 |
| Fallenstar Lake | 831 | 0.69 |

Part of the KL is no fault: which of several units moves first is a convention, and the two ends may keep different ones.

## What is done

The checkpoint's `unit_row_version` 4: the second side's rows (hexes, units, recruits, sightings) carry the places they have on the board
laid as the first side sees it. Everything else stays, and so do the weights: the network then plays the second side as it plays the first. Distances and neighbours do not
change under a turn, legality and actions go by row, and the five boards without a turn are seen as before. Older checkpoints read what they read.

## What it should bring

On the 16 boards both sides' decisions then teach one policy. The signal a nat is the same and the noise falls to about (1 + 0.11)/2 of what it was,
over the whole pool to two thirds. In the balance model of the survey that counts like 1.5 times the rounds, some 15 Elo over a run, without a second of
the card's time. The larger network gains the same way, in its teaching too.

## What decides

1. **The same weights in the new view against themselves in the old,** both sampling, 1,600 games, seeds from 945,000 (written at 14:06, before it runs). Nothing has been learnt for it, so I
   expect 0 ± 8. Under -25 the network is not taken over as it is. Over that the small network's line goes on in the new view.
2. The line itself, registered below before it starts.
