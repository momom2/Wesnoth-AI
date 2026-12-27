# PyTorch's embedding loses pieces of a gradient beside another program (2026-12-27)

**What was asked.** On December 27 one of 31 steps that the larger network's
teaching computed twice did not come out the same: step 9,551. The losses
agree to the bit, the encoder's update does not. The run's rule then puts the
wait at each launch back until the cause is found
(`docs/large_network_prereg_20261204.md`, item 16, change 6).

**What was found.** The backward of PyTorch's embedding drops a piece of a
row's gradient on this card when another program uses the card at the same
time. It is a race inside one kernel, so it can strike in every mode of the
run, the safe one included. The mend reads the tables 512 rows a call
(`wesnoth_ai/tables.py`), where there is nothing left to race with.

**What it did to the training: next to nothing.** The square of step 9,551's
gradient norm moved by 1 part in 100 billion. What it broke is the check that
tells a fault of the card from a rounding.

## The race, in the source

torch 2.14.0, `aten/src/ATen/native/cuda/Embedding.cu`, lines 44 to 131,
`embedding_backward_feature_kernel`. It runs for up to 3,072 reads a call.

- 16 groups of 32 threads work together. They load the row numbers of 512
  reads into memory they share (line 66), then go through them 16 reads at a
  time, one read a group.
- For each read, a group compares its row number with the 16 in shared memory
  (line 99). The first group with a given row adds the gradients of all the
  groups that have it.
- Two barriers in each round of 16 keep the groups together. **None stands
  between the last comparison of one batch and the loading of the next.** A
  group that falls behind there compares its old row number with the new
  ones, finds nobody, itself included, and adds nothing.
- So the reads at places 496 to 511 of a batch can be lost, in every batch but
  a call's last, 32 numbers of a row at a time.
- PyTorch loads 1,024 at a time on other cards. The barrier is missing there
  too.

## On the card (13:55 to 14:02, the teaching stopped)

`embedding_race.py`, `result.json`. The gradients are whole numbers, so their
sums are exact in any order, and a wrong number is a piece lost or added
twice, never a rounding. What each outcome would mean was written before the
test ran (`written_before.txt`). A call has 2,400 reads, about a time step of
four decisions. Two of the patterns: every row read once (`tokens`), and the
hexes' columns, 26 rows read in turn (`columns`).

| PyTorch's own kernel | calls | wrong |
|---|---:|---:|
| alone on the card, tokens | 47,500 | 0 |
| beside another process's products and copies, tokens | 10,750 | **21** |
| the same, columns | 14,500 | **20** |
| beside pixel shaders, 7 ms a frame, a browser started every 12 s, tokens | 13,000 | **1** |
| the same, columns | 95,000 | **1** |
| the same, token kinds (long runs of one row) | 89,250 | 0 |
| the same, 512 reads a call, tokens and columns | 98,000 | 0 |

- **Every loss is where the source puts it.** With every row read once, the
  lost reads are at places 496 to 511 of a batch and nowhere else, and all
  3,294 wrong numbers are zero.
- **A delay of about 1,000 clocks is enough,** half a millionth of a second.
  In a copy of the kernel with one group held back before its last
  comparison, 512 clocks lose nothing, 1,024 lose a piece in 317 of 500 calls,
  and 2,048 in every one. With the missing barrier put in, 8,192 clocks lose
  nothing.

## What it says of the run's steps

- **Step 9,551 is probably this.** Its first taking ended 58 seconds before
  the run gave the card to a program of the user's. Its difference is in the
  encoder alone. Its two tables of the hexes' places (column, row) are read
  about 2,000 times each in a time step. Since step 9,001 every token's row is
  read through the same kernel, and that gradient ends in the encoder too.
- **So is step 2,490 of December 16,** the only other one of this kind
  (`../last_bit_20261224/README.md`): the encoder alone again, 88 seconds
  before a program of the user's took the card.
- **Not shown:** that it struck at those very steps. Their starting weights
  are not kept, so neither can be computed again.
- **It is no fault of the faster mode.** Waiting at each launch does nothing
  about a race inside a kernel. Step 2,490's odd taking ran with that wait.

## The mend

- `look_up` and `Table` (`wesnoth_ai/tables.py`) make at most 512 reads a
  call: one batch, after which nothing is loaded any more. The encoder's and
  the model's tables all go through them.
- The values read are the same to the bit. The sum of a row's gradients may
  round differently in its last bits, as it is added up in parts.
- **What it costs:** 0.36 ms for the tokens' rows and about 0.1 ms for each
  other large table, so under 1 ms of a time step's 340. In the run nothing
  shows: a time step took 328 ± 6 ms over its first 100 steps with the mend,
  against 328 ± 2 over the 1,000 steps before.
- **Read at the stop that took it into the run** (14:32 to 14:34, `mend.json`,
  `--only held,beside --seconds 30`): not one call wrong.
  - Beside the other process, 0 of 64,000 calls, where PyTorch's own form
    lost a piece in 40 of 21,000. At its rates about 105 of the
    mend's calls would have.
  - With one group held back by 8,192 clocks, 0 of 500 calls against
    500 of 500.

## Running it

    set HIP_VISIBLE_DEVICES=1
    set PAL_DISABLE_SDMA=1
    <the ROCm venv's python> embedding_race.py result.json

Seven to ten minutes with nothing else on the card.
