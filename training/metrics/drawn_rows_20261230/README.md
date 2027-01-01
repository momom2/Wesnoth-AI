# Learning goes back through a drawn part of the rows

Read, built and checked on 2026-12-30. **On the card the learning pass takes 1.75 times as many decisions a second, 1.96 times with the network that `../narrow_ff_20261230` narrowed,
and the draw adds 1.5% to the noise of its gradient.** No run has used it yet: the next line of the small network takes it up (T = 0.008).

**The idea.** A learning pass computes every row of the network forwards, and then goes back through every row of every layer to find what each weight should do. The way back is about half
of the pass. Yet most of its rows carry next to nothing: a decision's loss reaches the hexes and units that the move was chosen by, and hardly the rest. So the
way back may go over a part of the rows, drawn at random before each layer, where a row that is kept counts for those like it that were not: it is multiplied by one over the chance it had. The gradient
is then right on average, whatever the chances are. They decide only how much noise the draw adds. VCAS (https://arxiv.org/abs/2402.17227) does this with a share of the rows for each layer.

**The rule here.** One length T for all rows of all layers: a row whose gradient is T long or longer is kept, a shorter one with the chance (its length / T). So no share is set anywhere: a forward whose rows
matter keeps many, one whose rows do not keeps few, and if the gradients grow, more are kept.

**Where.** Right before a layer's weights for query, key and value on the way back (layers 8 to 2), where all that the layer sends down is still in one place, and before the last layer by the gradient of its own output. A row
that is left out is left out of all that lies below, in this layer's first weights and in every layer under it. The rows as the first layer reads them are not drawn.

## The noise it adds

Read on the processor with the network of round 31 of the small line, over game-sides of its round 32, each with all of the rows and with the drawn ones. The noise is the squared length of the difference, over that of
the side's own gradient, in the metric of the natural step; nearly all of a single side's gradient is noise, so this is the noise that the draw adds to what the games have anyway.

| T | rows kept | noise added | in plain squares |
|---|---|---|---|
| 0.0026 | 0.46 | 0.002 | 0.001 |
| 0.0051 | 0.37 | 0.007 | 0.003 |
| **0.0082** | **0.31** | **0.017** (by side 0.009 to 0.030) | 0.010 |
| 0.027 | 0.17 | 0.13 | 0.09 |
| 0.040 | 0.14 | 0.28 | 0.19 |
| 0.055 | 0.12 | 0.47 | 0.31 |

Six sides for the first three rows of the table, six others for the last three (`result/noise.txt`). Along the gradient itself nothing is lost or gained (within 0.003 everywhere), as it must be. At T = 0.0082 the rows kept before layers 1 to 7 and at the top
are 0.41, 0.44, 0.44, 0.41, 0.34, 0.25, 0.14 and 0.03: the further down, the more rows matter a little.

**Tried, and worse** (`result/noise_tried.txt`)**:**

- *The same share of the rows in every forward*, drawn by their length, as in VCAS: 0.19 to 0.21 at a quarter of the
  rows. On two sides that both were read on, one T for all adds 0.011 at 0.28 of them.
- *A T for each layer*, set by what a layer's rows are worth: the same noise as one T for all (0.012 and 0.011 at 0.27 and 0.28 of the rows).
- *The draw in other places* (a layer's output; the way through the attention and the way past it drawn apart): more noise for the same rows, or more work for the same noise.

**The choice: T = 0.008.** The noise costs a factor 1 / (1.017) of what a game teaches, and the time saved flattens out between 0.25 and 0.37 of the rows, so a smaller T would gain nothing and a larger one adds noise that grows
fast.

## How it is built

- The kernels of the way back go over a list of rows (`Listed` in `wesnoth_ai/hip_turns.py`): every row, or those drawn. A gradient has a row for each listed one, packed; what the forward left has one for each row.
- Three kernels draw the list on the card (`wesnoth_ai/hip_trunk.py`: `chances`, `draw`, `take`). The host never waits to know how many were drawn. A chance is a whole number of 65,536 parts, and one comb with a
  random offset draws all rows of a forward, so that a row's chance is exact and the number drawn hardly varies.
- `wesnoth_ai/turn_trunk.py`, `DrawnRows`: the length, the offsets and the count. The offsets follow from the network, the group's first game-side and nothing else, so a group that is run again draws the same rows.
- `tools/pg_game_pass.py --rows-under 0.008` and the loop's option of the same name. The round's `.json` says what share went on, by draw (`drawn`). The natural step's products always go over every row.
- A gradient that has overflowed counts as a sure row, so the overflow is still seen and the group run again at half the loss scale.

**Checked on the processor** (`tests/test_host_kernels.py`, the kernels' own sources built with clang): against autograd with the same draws; each row's chance over every offset; a pass over games; no row drawn at all. The way back over
every row gives the same bits as the kernels before (26 of 26 tensors at the small network's shape, 15 of 15 at the larger one's). The kernels' own self-test, which each process runs on its device before it uses them, goes over drawn rows as well, and refuses each of seven
faults planted in them (no row drawn, a row not multiplied, a row read in another's place).

**Reviewed** before the card ran it, by two agents apart from each other, one for what could fault the card, one for what could make the gradient wrong. Neither found a fault. Both found that the kernels' self-test did not go over drawn rows,
which it does since. Beside it, on the processor and on small networks: over every outcome of every draw, each with its own chance, the mean gradient is within 1.3e-5 of the exact one along it; nothing is read that nobody wrote; an
overflow stays visible in every draw; a pass stopped and taken up again gives the same bits; the natural step's products go over every row.

## On the card

The same 120 games of the small line's round 32 (240 game-sides, 52,751 decisions, 9 groups), the network of its round 31, in the card's faster mode, each setting in a process of its own (`result/card.txt`). The first group
holds the kernels' load, so the rate without it is the one to compare. The noise is the squared distance from the exact gradient over that gradient's own square.

| setting | decisions a second | without the first group | rows kept | noise, natural metric | plainly | most memory, MB |
|---|---|---|---|---|---|---|
| every row | 596 | 639 | 1 | | | 1,278 |
| T = 0.005 | 964 | 1,053 | 0.33 | 0.006 | 0.003 | 1,288 |
| **T = 0.008** | 1,007 | **1,118** | 0.27 | **0.015** | 0.007 | 1,288 |
| T = 0.013 | 1,062 | 1,178 | 0.22 | 0.036 | 0.022 | 1,288 |
| narrowed, every row | 636 | 740 | 1 | | | 1,126 |
| **narrowed, T = 0.008** | 1,115 | **1,251** | 0.27 | | 0.007 | 1,126 |
| 24,000 rows a forward in place of 12,000: every row | 588 | 631 | 1 | | | 2,265 |
| the same, T = 0.008 | 967 | 1,056 | 0.27 | 0.015 | 0.008 | 2,310 |
| the same, narrowed, T = 0.008 | 1,063 | 1,181 | 0.27 | | | 2,031 |

- **Along the exact gradient** the drawn ones lie within 0.0012 of its length, as they must.
- **The same bits:** the exact pass and the narrowed one give those of the kernels before in 140 of 140 tensors; T = 0.008 a second time gives its own again in 140 of 140.
- Rows kept, from the last layer's output down: 0.03, 0.12, 0.22, 0.31, 0.36, 0.39, 0.39, 0.37.
- The forward is untouched: the replay of the games' own probabilities reads 2.2e-5 nats with the whole network in every setting (and 2.2e-4 with the narrowed one, which did not play these games). No gradient overflowed.
- **T = 0.008 stays:** 0.013 would save another 5% of the time for two and a half times the noise, 0.005 costs 6% more time for 1% less noise.
- **Forwards of 24,000 rows are no faster** here either, and take 2.3 GB.

**What is left of the pass** (`result/outside.txt`; the narrowed network, four of the groups, the games' positions built beforehand, so the walk alone; milliseconds a decision):

| | ms a decision | the card busy |
|---|---|---|
| every row | 1.364 | 99.5% |
| T = 0.008 | 0.750 | 99% but for the last second |
| the same without the eight layers | 0.150 | 75% |

So the layers are still four fifths of the pass over drawn rows, and if the time of their way back goes with the rows that are kept, about 0.35 ms of that is their way forward and 0.25 their way back; the embedding, the heads, the loss and their own way back are at most the other fifth. The card is the bound in both,
so nothing that the host does would speed the pass up, and torch's threads on the host make no difference: one is as fast as six (1.364 and 1.365 ms; 0.749 and 0.750), while the six spin on five cores.

Since 0.78.0 two of the layers' products skip the hidden neurons that are off: 4 to 10% more decisions a second (`../products_on_20261230/README.md`).

**Larger forwards whose turns go through the layers in parts are no faster** (`result/parts.txt`; the narrowed network, T = 0.008, 24,046 decisions). What stands around the layers is some 830 operations a forward, whatever its size, and I expected fewer forwards to save half of the other fifth:

| rows a forward holds at most | rows a part through the layers | ms a decision | the card's memory, MB |
|---|---|---|---|
| 12,000 (as it is) | all | 0.764, 0.764 | 1,121 |
| 24,000 | 12,000 | 0.775 | 2,017 |
| 36,000 | 12,000 | 0.777 | 2,845 |
| 36,000 | 6,000 | 0.800 | 2,851 |
| 12,000 | 6,000 | 0.793 | 1,116 |
| 36,000, twice the group | 8,000 | 0.782 | 2,917 |
| 48,000, twice the group | 12,000 | 0.788 | 3,826 |

So those operations cost the card by their rows, not by their number. (One reading, 36,000 rows with twice the group and parts of 12,000, was 1.036 ms; its neighbours were not, and it was not looked into.) The code is not in main; it stays under the tag `archive/trunk-parts`.

## In the larger network's copying (read on January 1, 2027, 18:10 to 18:14)

`tools/pg_teach.py --rows-under LENGTH` (0.101.0). The larger network as it starts its teaching in the turn form, the newest small network beside it as the teacher, reading every turn from both ends of the board; two groups of game-sides (1,292 and 727 decisions), the same for every length:

| length | ms a decision | rows that went on, of each group | the draw's squared error, of the group's squared gradient |
|---|---|---|---|
| every row | 22.5 | 1, 1 | |
| 0.002 | 19.8 | 0.68, 0.81 | 0.0000 |
| 0.006 | 18.0 | 0.50, 0.63 | 0.0003 |
| **0.02** | **15.8** | 0.31, 0.40 | 0.0027 |

- The groups' own noise, by how far the two lie apart, is 0.30 of the squared gradient. So at 0.02 the draw adds 1% to it. **The copying takes 0.02.** The sums along the exact gradient are right (1.002 and 1.006 of it).
- That is 1.42 times as fast, and not the 2 to 3 times that I had reckoned: with no row going back a decision would still cost some 12 ms, for the larger network's way forward and the teacher's two readings. A thousand steps of 760 to 900 decisions take some 3.6 hours.
- The card held 4.0 GB at the most, with and without the draw.
- Read at the start of the teaching only, 1.8 nats from the teacher. As the distance falls the rows' gradients grow shorter, and the length, which is a fixed one, lets fewer of them go on.

## In the lesson of January's line (read on January 2, 2027, 00:35 to 00:39)

The like moves' lesson has other row gradients than December's, so the length had to be read again. 192 game-sides of `like_06`, weighed by the judge of all stored games, with the played memories:

| length | rows that went back | ms a decision | the draw's squared error, of the games' own noise |
|---|---|---|---|
| every row | 1 | 1.58 | |
| 0.0002 | 0.35 | 1.04 | 0.0014 |
| 0.0004 | 0.27 | 0.98 | 0.0062 |
| 0.0008 | 0.20 | 0.91 | 0.018 |

The sums along the exact gradient are right (0.9996 to 1.0047 of it). `small_judged` took 0.0002 in its first four rounds, which was careful: 0.0008 would have saved an eighth of the walk for 2% more noise.
