# Weights of its own for each kind of row or each faction, and a map known by heart: what they would bring, read from gradients (registered 2026-12-30)

Principle 1's document for a reading, not for a run: the small network's line (`board_turn_prereg_20261229.md`) goes on as it is, and its passes keep one more file a
round. The reading decides whether the network gets such weights. Registered at 09:19; the factions and the look at round 48 were added at 09:28, the maps' hexes at 09:39, and at 09:55
the vectors after the last layer, all before any round was read.

## The question

In each layer of the network the same weights serve every row (hexes, units, recruits, the memory) and every game. The rows of one kind, or the games of one faction, could have a
copy of their own, while the rows of a game still read each other in the attention. Then:

- a row is multiplied as often as before, so learning takes about the same time, and play a little more;
- the copies begin equal, so the network plays on its first day exactly as today's;
- there is more to learn along: the same games can teach the hexes' copy one thing and the units' another, or the Undead's copy and the Drakes', where today's shared weights can
  only learn what is good on average.

Others do this. A network of 7 billion parameters that reads text and images, with feed-forward layers, attention projections and norms of its own for each, does as well as the shared form for 56%
of its training's computing (Mixture-of-Transformers, https://arxiv.org/abs/2411.04996). Language models with a feed-forward layer of its own for each domain of text learn faster
(DEMix, https://arxiv.org/abs/2108.05036). In reinforcement learning, layers of experts gain with the number of experts (https://arxiv.org/abs/2402.08609); a later study puts most of that down to
how the input is cut into rows (https://arxiv.org/abs/2410.01930), which this network has already.

It is a loss if the kinds, or the factions, teach the same thing. Then each copy learns it from a part of the rows, with the noise of a part.

**A map known by heart** is the same idea at the network's input, and cheaper still. Players know the ladder's maps hex by hex. The network adds to each row that stands on a hex a vector for the
hex's column and one for its row, the same on every map; what a hex means on this map it must work out from the terrain around it, in every game anew. A vector of its own for each hex of each of the 21
maps, begun at 0, would let the games on a map teach the map. It costs a look-up. On any other map it stays 0, and the network plays as it would without.

Such a vector can stand before the first layer or after the last, where the moves are chosen. The second place is the likelier one: in the line's 32 rounds the small tables at the network's input
(terrain, unit type, column, row) held between nothing and 1.6 times the average signal for their noise, and what the moves are chosen with 1.5 to 7 times
(`../training/metrics/signal_spectrum_20261230/tables.txt`). There a vector for each type of row (each unit type as one's own, another's, a recruit and a sighting; each terrain) is read as well: the
network has one for a unit's type at its input alone.

## How it is read before anything is built

While the copies are equal, the gradient of a copy is the part of today's gradient that comes from its rows or games, and the parts add up to the whole. So the
line's own passes can tell them apart (`wesnoth_ai/gradient_parts.py`, branch `exp/weights-by-kind`; the training is the same up to rounding). Kept for each round: the 32
weight matrices of the layers by faction (six), by kind of row (hexes, the side's own units, other units, the rest) and by stretch of a side's game (its turns 1 to 3, 4 to 8, from the 9th on). The gradient
in the rows before the first layer and after the last, summed over the rows that stand on a hex, is that of the hex's vector there: kept by map, side and hex. Summed over the rows of a type it is the
type's.

`../training/metrics/weights_by_kind_20261230/by_kind.py` scales each part to its own noise. The products of two different rounds are then signal, a round's with itself is
signal and noise, and a round's step at its best length gains as the signal squared over the noise (`../training/metrics/step_length_20261230/README.md`). It prints that gain a game
beside the shared weights' own. With n times the directions to learn along, the copies gain more a game if they hold more than √n times the signal.

**Tried on made-up lines** (`simulated.txt`), with as much signal for its noise as the line's 32 rounds had. Four kinds that all teach the same thing in the same directions
read 0.24 (16 to 84% of the lines: 0.18 to 0.36) where 0.25 is right; four that teach different things there 3.6 (2.2 to 7.6) where 4 is right; four whose rows lie in directions
that do not meet 0.88 (0.63 to 1.05) where 1 is right.

## What is read, and what decides

**Five forms decide, each for itself: four copies by kind of row, six by the side's own faction, a vector for each hex of each map before the layers, the same after them, and a vector for each type of
row after them** (vectors stand beside the shared weights and add their signal and their noise to theirs).

- **After round 48, on rounds 33 to 48:** a gain a game of 2 or more, with 1.2 or more at the 5th percentile of the rounds drawn again: it is built at once.
- **After round 64, on rounds 33 to 64:** 1.5 or more, with 1 or more at the 5th percentile: it is built. Under 1.2: out. Between, the parts are kept until round 96, and the 64 rounds
  decide by the same rule. For the three forms of vectors 1.3 is enough and under 1.1 is out, as they cost neither time nor a kernel. If more than one of them passes, they are read together too.

If more than one passes, the highest comes first, and the reading by kind and faction together says whether the other would add to it. Games judge what is built, as they judge every change. The
recorder goes when no form is left.

By kind of row it needs the products by kind on the card, in the pass and in the server, and a step that knows them: some 600 to 800 lines, and 5 to 10% of the time. By faction the pass
learns from one faction's games at a time already, and the server would take a batch's games faction by faction.

The other forms (three copies: hexes, units, the rest; copies by stretch of the game; two of these together; hexes' vectors for each side of a map) are looked at for ideas. One that reads better is built only
if the next 32 rounds say so too, as the best of several readings is too high by chance.

**My forecast:** 1.2 for each of the two forms of copies, 0.9 for the hexes' vectors before the layers, 1.2 after them, 1.05 for the types'; all with a wide margin (half to twice as much), and one chance in
two that one of them passes.

## What it costs

About a tenth of the pass, so a minute a round, and 2 GB a round on the disk. Before the line runs with it, the card takes 160 games of one round three times, without the recorder,
with it and without: the gradient must be the plain one's up to rounding (within 2e-3 of its length; the plain one taken again is given beside it), and the parts must add up to it.

**The check (on the card, 11:34 to 11:42 on December 30):** the gradient lies 4.5e-4 of its length from the plain one, which taken again is the same to the bit; the parts add up to it within 3.1e-4 of any weight, the
vectors within 3.7e-4. So the recorder is right. **It is dearer than written above: the groups take 1.3 times as long, not 1.1**, which is three to four minutes a round and not one (the passes of rounds 33 and 34 took 850 and 767 s, round 32's 608), and the check's own program was to let
the line run with it only up to 1.25. The line runs with it all the same, from round 33 on, by my decision: nothing else that is open could make a game teach clearly more, and the whole reading costs two hours of the card.

**Departure 1 (12:07 on December 30, while round 33 was learned from and before any round was read): a form can also go after round 48.** As the recorder costs that much, a form whose gain a game lies under 1.2 (vectors: 1.1) at
the 84th percentile of the rounds drawn again is out then. Once every form is out or built, the rounds after that run without the recorder.

**Departure 2 (14:20 on December 30, in round 39, before any round was read): the second look takes its later rounds from the next line.** The line ends after round 48 and `small_quick` goes on from its network, in rounds of 2,000 games that should
cost some 40% less a game (`small_quick_prereg_20261230.md`). Its rounds 1 to 8 stand for rounds 49 to 64, as many games, and its rounds 9 to 24 for rounds 65 to 96. The rules stay, and so does the look after round 48.

- *The recorder* works on that line's pass, whose way back goes over drawn rows (branch `exp/kinds-quick`). By the processor's build of the kernels the pass that records gives the gradient of the one that does not within 1e-5 of its length, and the parts add up to it within
  1e-3. The draw adds some 1.5% to the whole's noise; how that spreads over the parts is not measured.
- *The reading* (`by_kind.py`) counts each round by its games, and puts the gradients of the narrowed network back in the whole one's shape: a neuron that is never on has none. On rounds of one size it gives the old program's numbers, on made-up rounds of two sizes the true signal
  and noise within 1%, and with three of six rounds narrowed by hand the products move by 0.6% of a round's own at most. (Only these differences were looked at, no reading.)

**Departure 3 (20:40 on December 30): the second look waits, and the recorder is off.** What this reading takes for signal is what the rounds' gradients agree on, and along that direction the lesson is false: +43 ± 5 Elo promised, +1 ± 9 in 1,600 games (`../training/metrics/lesson_truth_20261230/README.md`). Copies of
the weights that agree with themselves may agree on the same error. The two open forms are read again on the rounds of a mended lesson, if at all. The recorder also fails where a forward draws no row.

## Result

**After round 48 (read at 17:58 and 18:09 on December 30, rounds 33 to 48): nothing is built, the three forms of vectors are out, the two forms of copies stay open.** The gain a game is relative to the shared weights';
the percentiles are those of the rounds drawn again.

| form | signal | noise | gain a game | 5% | 16% | 84% | |
|---|---|---|---|---|---|---|---|
| four copies by kind of row | 1.77 | 3.05 | **1.03** | 0.26 | 0.57 | 1.48 | open |
| six copies by the side's own faction | 1.70 | 5.86 | **0.49** | 0.01 | 0.09 | 1.40 | open |
| a vector for each hex of each map, before the layers | 1.14 | 1.89 | **0.69** | 0.32 | 0.48 | 0.95 | out |
| the same, after them | 1.06 | 1.28 | **0.87** | 0.77 | 0.81 | 0.97 | out |
| a vector for each type of row, after them | 1.00 | 1.00 | **1.00** | 0.98 | 0.99 | 1.00 | out |

- *The whole's signal* is 7,560 ± 2,165 (signs turned at random) on a noise of 4.55 million. The copies have 3.05 and 5.86 times its noise, so they would need 1.75 and 2.4 times its signal to be
  worth as much a game; they have 1.77 and 1.70.
- *A map known by heart* is not what the lesson asks for: its vectors hold 6 to 14% of the signal of the weights, on 28 to 89% of the noise.
- For ideas only: three copies (hexes, units, the rest) 1.13 (0.31 to 1.57), by stretch of the game 1.09 (0.06 to 2.53), by kind and faction 0.43.
- **The recorder runs on through the first eight rounds of `small_quick`,** as departure 2 says, and the two forms are looked at again. *Not so, see departure 3.*
- *A flaw of the reading, mended before its number was seen:* `by_kind.py` gave no number for the copies by kind. In the last layer no head reads the other side's units, so that part's gradient is zero in every round, and it was divided by its own size. An empty part now
  counts as zero signal and zero noise. The other forms do not have such a part.
