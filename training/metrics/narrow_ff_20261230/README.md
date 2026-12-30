# Leaving out the hidden neurons that a network never uses

Read, built and checked on 2026-12-30. **In `main` since 0.76.0; no run uses it yet: the small network's next line takes it up after round 64.**

**What was found.** A layer's feed-forward part has 1,536 hidden neurons in the small network (4,096 in the larger one), each of which
is on, above the ReLU's zero, or off in a row. Over 64 game-sides of the small line's round 32 (11,899 decisions; 1,584,434 rows), many are on in no row at all:

| layer | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| never on, of 1,536 | 185 | 130 | 430 | 664 | 594 | 510 | 283 | 103 |
| kept (below) | 1,152 | 1,280 | 896 | 640 | 768 | 896 | 1,024 | 1,024 |

Such a neuron adds nothing and learns nothing, as its gradient is zero too. The kernels compute it all the same, in every pass and at every
decision. In the rest a row has 2 to 6% of the neurons on (11 to 15% in the last layer), but which ones changes from row to row, so only those that no row needs
can be left out. In the larger network, taught for some 10,000 steps, 3 to 627 of 4,096 are never on in layers 1 to 6 and 1,529 to 2,630 in layers 7 to 12 (two game-sides only).

**How** (`tools/narrow_network.py`). Each layer keeps its most used neurons, as many as leave out at most a ten-thousandth of what the neurons add to any kind of
row, in steps of 128. One that is left out stands at its mean from then on. A checkpoint may since have a hidden width a layer (`arch["d_ff"]` a list), which the
trunk's kernels, the pass, the server and the players read.

**How far the play moves** (six other game-sides, 771 decisions; the KL is from the whole network's law to the narrowed one's, a decision):

| left out at most | kept of all | KL | the worst decision |
|---|---|---|---|
| a millionth | 72% | 0.00001 | 0.001 |
| a hundred-thousandth | 68% | 0.00002 | 0.002 |
| **a ten-thousandth** | **62%** | **0.00012 ± 0.00002** | **0.011** |
| a thousandth | 54% | 0.0022 ± 0.0002 | 0.056 |
| (1,024 in every layer) | 67% | 0.0013 ± 0.0002 | 0.063 |

On 16 more game-sides (2,527 decisions) the chosen one reads 0.00009, a thirtieth of the smallest step that a round of the line has made. By what noise of that size costs
(137 Elo a nat, `../step_length_20261230/README.md`) that is about a hundredth of an Elo point, so no match was played for it.

**On the card** (`result/`):

| | whole | narrowed | |
|---|---|---|---|
| the learning pass over 120 games, decisions a second (two runs each, without the first group, in which the kernels are built) | 657, 643 | 759, 752 | 1.16 times |
| its most memory | 1,278 MB | 1,125 MB | |
| the server's batch of 54 decisions, two in flight | 28.4, 28.2 ms | 24.8, 24.9 ms | 1.14 times |
| of 16 decisions | 10.1, 9.9 ms | 8.9, 8.9 ms | 1.12 times |

The pass over the same games gives a gradient 4.1% of its length apart from the whole network's, the neurons left out aside; these held at most 0.11% of the squared gradient of any layer's weights, so
they were not learning either. The whole network's pass taken twice gives the same bits.

**What it saves:** about a ninth of a round of the small line (912 s: about 70 s of the pass, 20 of the play and 9 of the natural step), by these figures; its rounds will tell. Of the larger network's layers about a
sixth, by arithmetic only.

**What it takes away.** A neuron that is off everywhere comes back only if its rows change so much that it turns on. Those left out cannot. In self-play so
far hardly any does. The network of the line's round 31 was held against the one that the line began with, 31 rounds before, and against the first one that learned from its own games in this form, some 90 rounds before,
over the same 12 game-sides: of 3,413 neurons that were never on in the one and 3,406 in the other, 58 and 129 are on now, in at most four rows of 100,000 on average, and all of a layer's together add at most two millionths of what the
layer adds (`result/awake.txt`).

**Looked at beside it, and left:** one layer less for the hexes' rows, seven rows of ten (without what any one layer does for them the play moves by 0.13 to 4 nats, on one game-side: every layer works on them);
kernels that skip the zeros row by row (the card computes whole waves; wrong, as it turned out the same day: a wave of six rows can share what it
skips, `../products_on_20261230/README.md`); the same width in every layer (above); fewer heads (one of layer 1's twelve holds 81 to 91% of
that layer's attention, but none is unused); fewer memory slots (the first 48 of 64: 0.0005 nats; 32: 0.0020 ± 0.0002, for 3% fewer rows: the memory's rework is the user's own).

- `result/narrow_card.txt`: the pass, `narrow_card.py`'s output.
- `result/serve_card.txt`: the server, and where a batch's time goes.
- `result/cut_kl.txt`: how far the play moves by what is left out.
