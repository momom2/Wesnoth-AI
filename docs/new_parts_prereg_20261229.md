# What small new parts of the network would bring, read from gradients (registered 2026-12-29)

Principle 1's document for a reading, not for a run: about half an hour of the card, between two rounds of the small network's line
(`small_main_prereg_20261229.md`). It decides what is built next into that network, if anything.

## The question

The small network is not shown how far one hex is from another, nor where a unit can go. It reads each row's place and has to work out
the rest in its layers; a player sees it on the screen. The larger network has a table of distances in its attention (on the user's word of
2026-12-04), the small one does not. Would such a table, a finer one, or the hexes that a unit can reach speed up the small network's
learning enough to pay for the time they cost?

## How it is read

**A part that starts at 0 leaves the network's play as it is and has a gradient all the same.** So the rounds' stored games can say what
learning the part would gain, before any of it is built into the play (growing a network by its gradients: GradMax,
https://arxiv.org/abs/2201.05125). What is read is the square of a slope: the Elo a root nat that a step along the part's true gradient
would gain at first. The products of the gradients of different groups of games tell it, as they share no noise.

**The network's own weights hold 78,000 to 105,000** (Elo squared a nat). A round's step has a slope of 20 to 28 Elo a root nat by the gradients of
other rounds and one of 3,500 to 4,700 along its own; what is true in it is the product of the two. A round of 1,000 games tells of it
only a few parts in a hundred, and the rest of its step is noise.

**What a part is worth.** At the best length of step, a round gains in proportion to the fourth power of the true slope over the square of the
noise's. A part with little noise of its own, holding s² where the network holds S², multiplies that by (1 + s²/S²)². 7,500 is worth 17% more a
round.

**The parts** (`../training/metrics/small_main_20261229/new_parts.py`, `pair_sums.py`), each as one table for all layers and as one a layer:
- numbers added to the attention's score, a head: by the distance of the two rows' hexes (19 numbers); by distance and by the kinds of
  the two rows (hex, unit, other: 114); by the exact offset up to 3 hexes and the distance beyond (64), and that by kinds (384);
- the same by what a unit can do (20): whether it can move to the hex, only strike at it, or neither, for a unit that reads a hex, a hex that
  reads a unit, and two units of different sides;
- marks at the network's input (11): how many units of each side can move to a hex or strike at it, how many can strike at a unit, how
  many hexes a unit can move to.

**The games:** the line's rounds 17 to 21 (4,500 games), each round's by the network that played it, with the line's own lesson and its
weighted draw of the turns.

**How exact.** On made-up gradients the reading tells a true 20,000 as 13,000 to 22,000, by the part's shape, and nothing as nothing. Its error for these
rounds should be about 2,000 for a table of 19 or 20 numbers a head, 4,000 for 64 and 11,000 for 384 or for all the marks together, less where the
policy hangs on few of the numbers. Larger parts (more hidden units, more heads, more layers) are left out: these rounds could not tell them from
noise.

**Checked before the card runs it,** on the processor (`tests/host_kernels.py`): the kernel's sums against torch's; and over whole games of a
tiny network that has a distance table, the reading's sums against that table's own gradient (apart by 1e-7 of its largest number).

## What decides

- **A part is built** if it reads at least 7,500 and at least two and a half standard errors above 0, and what it then adds to a round's gain is
  more than the time that its kernels take. Of parts that hold the same thing (the distance, the offset, each by kinds or not) the
  smallest within one standard error of the best one is taken.
- **It comes into the line** at 0, by a numbered departure there. From then on its own gradient, round by round, says whether this
  reading was right: if after 16 rounds it holds under half of what was read, it goes again.
- **If none passes,** the small network's shape is left alone, and what holds it is noise and games, not what it is shown.

## Forecast

What a unit can reach holds the most, 5,000 to 15,000; the plain distance less than 5,000, since a thousand rounds have taught the network
its distances; the finer tables no more than their errors.

## What the reading cannot say

- It is a first order. A part whose worth shows only after other weights have learned to use it (the marks, above all) reads too low.
- Some of what a part holds the old weights could learn too. Then the two together hold less than their sum.
- The enemy's reach is worked out here from the simulator's own view of the enemy's side. That is good enough to ask whether it is worth
  having. What the network would be shown has to come from what its own side sees.

## Result

**The first try stopped the card** (13:21 to 13:23). The check on the tiny network passed and the first of round 17's 29 groups too; the second one
had a map with statues, units of neither side, whose side is numbered 2. The program counted units by decision and side in a table of two sides, so the last decision's
statue lay one past its end. On the processor torch refuses that; on this card the kernel hung, Windows started the display driver again, and
the queue and the mover did what they are there for: the larger network's run went on by itself, launch by launch. The fault was found by walking the same groups on
the processor (13:31): 1 step in 88 of the fifth group fell outside. Statues now count for neither side, and every number that picks a place in the
card's memory is held against its range before it goes there. It had nothing to do with how the run's launches wait, so `LAUNCH_WAIT` was removed.

**Changed at 21:05 on December 29, before the first round was read:** the reading uses the lesson as it is now, both sides' estimates at λ 0.95 without the critic, whose lesson was wrong
(`small_main_prereg_20261229.md`, departure 12), and every turn in place of the draw (`board_turn_prereg_20261229.md`, departure 1). It takes 19 to 21 minutes a round, an hour and a half in all, not half an
hour. The card has them now that the line has stopped. What decides stays as written.

**Read from 21:00 to 22:31 over rounds 17 to 21** (4,500 games, 8,100 game-sides, each round's by the network that played it). The square of the slope in thousands of Elo squared a nat, where
the network's own weights hold 78 to 105:

| part | numbers | read |
|---|---|---|
| the marks together | 4,224 | 16 ± 22 |
| the marks on hexes; on units | 3,072; 1,152 | 1 ± 19; 8 ± 7 |
| the two largest single marks: how many can strike at a unit; how many enemies can strike at a hex | 384 each | 11 ± 5; 11 ± 7 |
| what a unit can do, a table a layer; one for all layers | 1,920; 240 | 44 ± 17; 13 ± 6 |
| the distance, a table a layer; one | 1,824; 228 | −12 ± 20; −2 ± 6 |
| the exact offset, a table a layer; one | 6,144; 768 | −30 ± 34; −8 ± 10 |
| the distance and the offset by the rows' kinds, a table a layer | 10,944; 36,864 | −23 ± 62; −68 ± 107 |

**Verdict: nothing is built now, and the small network keeps its shape.** The tables of places and the marks fail outright. "What a unit can do", a table a layer, stands 2.55 of the program's errors above 0, just over the line, but it does not
count yet: with the groups' signs turned at random the same sum scatters by 19, not 17, which makes it 2.3 errors, and it is the best of 32 readings. It gets a second reading before anything is built (below).

**A false start.** After three of the five rounds (19 to 21) the marks read 110 ± 38, 2.9 errors above 0, and I began to build them: the core, the encoder, the tools and their tests stand on `exp/reach-marks` (c3c409ba), which is not merged.
The last two rounds took the reading back to 16 ± 22. Nothing was wrong with the games: the 15 pairs of rounds scatter as much as their errors say (chi-square 16 over 14). With 32 readings, one that is 2.9 errors off by chance is no great surprise. A
reading is judged where it was registered to end.

**The reading holds against the pass's own gradient.** On a tiny network that has the marks as parameters, the gradient that the pass takes of nine
of the eleven is the one that is read, to 2% or better. The two on where the side's own units can strike count differently: the reading has the units
that have attacked already, the parked network has not. Both read near 0 here (3 ± 7 and −2 ± 6).

### The second reading of "what a unit can do" (registered at 22:45 on December 29)

- **What:** the same table a layer (20 numbers a head and layer), over eight rounds of the next line (`board_turn_prereg_20261229.md`, "The same weights in the old view"), 8,000 games that the first reading does not have. That line keeps its rounds' games and memories for it. Its
  error should be about 11.
- **What decides:** it is built if these rounds alone read at least 15 and at least two and a half errors above 0, the error being the scatter with the groups' signs turned at random. Else it is out.
- **When:** about 2 h 40 of the card, so only if the small network goes on after that line's round 32, or when the larger network's shape is next open.

**Read from 08:44 to 11:35 on December 30 over rounds 25 to 32 of that line** (8,000 games): **19 thousand Elo² a nat, with an error of 11** by the groups' signs turned at random (9 by the program's own). That is
1.7 errors where two and a half were asked for. **Verdict: it is out, and nothing is built.** By layer, 1 to 8: 1.9, 0.7, −0.1, 0.8, 2.0, 5.7, 8.5 and −0.5; without one of the eight rounds the sum reads between 7 and 30. Both readings together
would say some 25 ± 10, which if true would be 1.25 times the gain a game ((1 + 25/214)², 214 being what the network's own weights hold); but the first is the best of 32 readings and so too high, nobody can tell by how much. The rule was made for that.
