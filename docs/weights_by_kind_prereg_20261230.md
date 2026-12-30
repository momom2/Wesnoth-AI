# Weights of its own for each kind of row: what they would bring, read from gradients (registered 2026-12-30)

Principle 1's document for a reading, not for a run: the small network's line (`board_turn_prereg_20261229.md`) goes on as it is, and its passes keep one more file a
round. The reading decides whether the network gets such weights.

## The question

In each layer of the network the same weights serve every row: hexes, units, recruits, the memory. Each kind could have a copy of its own, while all rows still
read each other in the attention. Then:

- a row is multiplied as often as before, so play and learning take about the same time;
- the copies begin equal, so the network plays on its first day exactly as today's;
- there is more to learn along: the same games can teach the hexes' copy one thing and the units' copy another, which today's shared weights can only average.

Networks that read text and images together do this. With feed-forward layers, attention projections and norms of its own for each modality, one of 7 billion parameters
does as well as the shared form for 56% of its training's computing (Mixture-of-Transformers, https://arxiv.org/abs/2411.04996).

It is a loss if the kinds teach the same thing. Then each copy learns it from a part of the rows, with the noise of a part.

## How it is read before anything is built

While the copies are equal, the gradient of a kind's copy is the part of today's gradient that comes from that kind's rows, and the parts add up to the whole. So the
line's own passes can tell them apart (`wesnoth_ai/gradient_parts.py`, branch `exp/weights-by-kind`; the training is the same up to rounding). Kept for each round: the 32
weight matrices of the layers by four kinds of row (hexes, the side's own units, other units, the rest) and by three stretches of a side's game (its turns 1 to 3, 4 to 8, from the 9th on).

`../training/metrics/weights_by_kind_20261230/by_kind.py` scales each part to its own noise. The products of two different rounds are then signal, a round's with itself is
signal and noise, and a round's step at its best length gains as the signal squared over the noise (`../training/metrics/step_length_20261230/README.md`). It prints that gain a game
beside the shared weights' own.

**Tried on made-up lines** (`simulated.txt`), with as much signal for its noise as the line's 32 rounds had. Four kinds that all teach the same thing in the same directions
read 0.24 (16 to 84% of the lines: 0.18 to 0.36) where 0.25 is right; four that teach different things there 3.6 (2.2 to 7.6) where 4 is right; four whose rows lie in directions
that do not meet 0.88 (0.63 to 1.05) where 1 is right.

## What is read, and what decides

**The line's rounds 33 to 64, once, after round 64.** The four copies by kind of row are the form that decides:

- **a gain a game of 1.3 or more, with 1.0 or more at the 16th percentile of the rounds drawn again:** the weights are built (the products by kind on the card and in the server, the
  step, a converter that copies today's weights; some 600 to 800 lines). Games judge them then, as they judge every change;
- **1.0 to 1.3, or 1.3 with a lower percentile under 1.0:** the parts are kept until round 96, and the 64 rounds together decide by the same rule;
- **under 1.0:** out, and the recorder with it.

1.3, since the smaller products and the gathering of rows will cost some 5 to 10% of the time, and since it is one more part to keep.

The other forms are printed beside it: three copies (hexes, units, the rest), two, and copies by stretch of the game. They are looked at for ideas. One that reads better
than the four is built only if the next 32 rounds say so too, as the best of several readings is too high by chance.

**My forecast:** 1.2, and one chance in three that it passes.

## What it costs

About a tenth of the pass, so a minute a round, and 340 MB a round on the disk. Before the line runs with it, the card takes 160 games of one round three times, without the recorder,
with it and without: the gradient must be the plain one's up to rounding (within 1e-3 of its length; the plain one taken again is given beside it), and the parts must add up to it.

## Result

(Open.)
