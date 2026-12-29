# The turn form's trunk in kernels of its own

Begun on 2026-12-28. The user asked for "every single inch of performance you can out of this
machine, from the high-level code to the compiled binaries". In the turn form most of the
learning pass and of a server's batch is the trunk: matrix products, attention and the small
operations between them (`../turn_speed_20261228/README.md`, "The learning pass"). This is the
record of rewriting it for the RX 6600, one part after the other. Nothing here decides about
play.

**What decides.** A part is merged when

- its kernels pass on the processor under `tests/host_kernels.py`, then on the card within the
  bounds that the kernels they replace had (float16's rounding);
- a gradient taken twice is the same to the bit, as the card's faster mode asks
  (`docs/large_network_prereg_20261204.md`, item 16);
- the learning pass over the same 48 games takes less time, two runs of each tree in turn.

The new kernels round in other places, so last bits change: a run that takes them up says so in a
numbered departure.

## What the card asks of a kernel

Before all of them: **an index past the end of a tensor, in torch's own operations too, hangs the card and takes the display driver with it** (2026-12-29,
`docs/new_parts_prereg_20261229.md`). A program that is new to the card walks a whole round's data on the processor first, not a few games, and holds what it sends against
its ranges.

Measured with `dots.py` and `layout.py`, on kernels written for the purpose; the card's peak is
17.9 TFLOP/s in float16 dot products.

1. **An operand that all lanes share belongs in a scalar register.** 64 dot products a turn of a
   loop run at 10.6, 13.9, 14.9 and 15.5 TFLOP/s with 1, 4, 8 and 12 waves a SIMD, as fast as
   with both operands in vector registers. The same operand shared through the instruction's
   `row_share` costs a second slot: 8.5 at most. Registers of one bank cost nothing that shows.
2. **Sums that wait for each other** cost little from four sums on (13 to 14), more with two.
3. **Neighbouring work groups must read other 256-byte pieces of memory.** The card spreads its
   cache over slices by 256 bytes, so rows 2,048 bytes apart put one head of every row into the
   same slice, and a launch whose neighbours all work on one head waits for that slice. The
   larger network's rows are 2,048 bytes (6,144 with q, k and v beside each other). With the
   heads first in the launch's grid the times no longer depend on the distance, and the bits are
   the same (`result/layout.json`, milliseconds a layer, forward and backward):

   | network, bytes between rows | one head's blocks side by side | all heads side by side |
   |---|---|---|
   | small, 2,304 (as in the trunk) | 1.08, 3.79 | 1.07, 3.67 |
   | small, 1,024 | 1.31, 4.51 | 1.12, 3.79 |
   | small, 2,048 | 3.08, 11.03 | 1.22, 4.04 |
   | larger, 6,144 (as in the trunk) | 4.39, 23.01 | **3.24, 19.27** |
   | larger, 2,048 | 4.36, 23.06 | 3.23, 19.29 |

4. **The lanes of a wave must read whole lines.** Kernels whose lanes each read another row of
   the weights ran at a tenth to a third of the card's rate.
5. **Loads must go out together.** A loop that waits for one load before it sends the next runs
   at a quarter to a half of the rate, whatever its arithmetic. The sums over all rows (the
   weights' gradients) held at 7.8 TFLOP/s until sixteen rows' loads went out together: 163 → 110
   ms a group of the small network.
6. **Scalar operands reach further than the vector cache does.** With 16 products to a 64-byte
   line, operands from a region of 8 KB, 512 KB, 4 MB and 64 MB ran at 14.3, 11.9, 10.1 and 3.5
   TFLOP/s through the scalar cache and at 12.1, 11.1, 10.6 and 3.8 through the vector one.
7. **With other tiles beside each other in the grid, rows an exact multiple of 2,048 bytes apart
   are the better ones.** Moving each row on by 256 bytes, the usual remedy for point 3, made the
   larger network's sums over the hidden rows 35 to 50% slower.

## The attention

`wesnoth_ai/hip_scalar.py` is the turns' attention written by these rules: a block is one wave,
at most 32 query rows that read one list of rows, and the listed rows come through the scalar
registers two at a time. It takes the place of the tiled kernels' variant with a flag, which is
gone from `hip_kernels.py` and `hip_attention_grad.py`; the kernels over whole segments are what
they were before the turn form.

- **Right on the card** (`result/attention_check.txt`): within 1e-3 of float32 where the bounds
  are 1e-2 and 2e-2, a player's rows decision by decision the same bits as the whole turn's.
- **On real turns of the self-play test,** 11,241 rows a batch, milliseconds a layer
  (`result/attention_lives.txt`; two runs of each, in turn, and one of the merged code):

  | network | forward, before | now | backward, before | now |
  |---|---|---|---|---|
  | small: 12 heads of 32 | 1.29 | 1.12 | 5.35 | 3.74 |
  | larger: 16 heads of 64, distance term | 5.66 | 3.23 | 27.08 | 19.19 |

  One head's blocks side by side, as at first, it was 1.12 and 3.89, 4.33 and 23.03.

- **The learning pass over the bed's 48 games** (`result/attention_pass.json`, before the heads
  went first): 101.1 s against 108.1, 1.91 and 1.88 ms a decision in the last two groups against
  2.06 and 2.02, the same memory, the gradient 0.9% from the old kernels'.
- **Tried and dropped:** rocBLAS's kernels with their work groups held on one compute unit
  instead of two (one bit of each kernel's descriptor, in a copy of the library): 108.7 and
  109.6 s a pass against 108.0 and 108.3, the same bits. (That the library reads the copy: with
  the variable naming an empty folder a product fails.)

## The products, the norms and the weights' gradients

`wesnoth_ai/hip_trunk.py` has them and `wesnoth_ai/turn_trunk.py` runs a network's layers by them:
seven launches a layer forward and ten backward, where torch's operations take about sixteen and
forty-seven. A linear's bias, the ReLU after it, the residual sum before a norm and the ReLU's mask
on the way back are each part of the kernel beside them. The weights are laid out for the kernels
once a step, once for each direction.

- **Right on the card:** each kernel within 2e-3 of the same in float32 at its first use in a
  process, or torch's operations take over; a gradient taken twice is the same to the bit; a player
  that adds a decision's rows and a pass over the whole turn compute them alike.
- **A group of four batches, forward and back,** milliseconds, with the new attention in both
  (`result/trunk_group.json`; 4 of a wave's inputs a lane for the small network, 8 for the larger):

  | network | torch's operations | the kernels |
  |---|---|---|
  | small | 628 | 486 |
  | larger | 1,256 | 1,065 |

- **A server's batch,** milliseconds, two runs of each in turn (`result/trunk_serve.json`):

  | network, players | torch's operations | the kernels |
  |---|---|---|
  | small, 16 | 16.6, 16.6 | 13.3, 13.4 |
  | small, 64 | 48.9, 48.7 | 37.6, 37.7 |
  | larger, 13 | 74.1, 74.0 | 54.7, 54.8 |
  | larger, 32 | 175.0, 174.9 | 131.1, 131.1 |

- **The learning pass over the bed's 48 games,** two runs of each in turn (`result/trunk_pass.json`):
  98.6 and 99.0 s before, 80.5 and 80.9 s now; in the last of its four groups 1.86 and 1.88 ms a
  decision against 1.45 and 1.45; 1,254 MB of the card at most against 1,373. Its gradient is 1.2%
  from the old kernels' (float16's rounding) and the same to the bit in its two runs. So the part is
  merged (0.69.0).
- **A hang, and its mend (0.70.3).** The first pass since then that takes its steps again in the backward
  stood still for ten minutes (2026-12-29, 05:41), with the processor and the card idle. Such a step
  builds the kernels inside the checkpoint's hooks on saved tensors; the self-test took a layer norm's
  gradients from autograd, whose thread then ran the step again and asked for the kernels that the
  self-test was holding. The loop's pass walks back over the played memories and takes no step again, so no
  round met it; the larger network's teaching in the turn form would have at its first step. The self-test
  now has those gradients from their formulas, as the older kernels' self-tests always did
  (`hip_attention_grad.py` says why), and a test asks for the kernels inside such a step.
- **Tried and dropped:** eight outputs a lane; six inputs a lane (7.8 TFLOP/s where four ran at 11.6);
  hidden rows moved on by 256 bytes; one operand shared through `row_share`.
