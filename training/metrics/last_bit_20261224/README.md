# A step computed twice gave two results (2026-12-24)

On 2026-12-24 the larger network's teaching gave the card to the user's
programs, went back to its last save and computed 17 steps a second time.
Eleven gave the same losses to the bit. At the twelfth, step 8,241, the
losses are 1 to 5 parts in 100,000 apart. A kill criterion of the faster mode
watches for just that (`docs/large_network_prereg_20261204.md`, item 16).

**The probable cause is a rounding that happens in every mode, not the faster
mode.** The card added the gradient of one row of the network in no fixed
order. So the weights of the two computations came to differ in their last
bits, and where the network rounds to float16, such a bit changes a loss
sooner or later. A small fault of the mode at that very step is not ruled
out: the weights it started from are not kept, so it cannot be computed a
third time.

**The fix gives every row's gradient a fixed order** (`wesnoth_ai/model.py`,
`look_up`). It goes into the run at the stop at step 9,000. From the first
step it takes, a step computed twice must come out the same to the bit. A
difference will then mean a fault, or a cause that has not been found.

## What the logs show

`log.retaken.jsonl` keeps the first computation of a step computed twice. The
faster mode has 28 such steps
(`training/metrics/large_network_20261204/leg_end.py` compares them):

| Steps | Same losses to the bit | Of these, the encoder's update differs on | Any other update differs on |
|---|---|---|---|
| 6,016 to 6,020 | 5 of 5 | 2 | none |
| 7,245 | 1 of 1 | none | none |
| 7,622 to 7,626 | 5 of 5 | 3 | none |
| 8,230 to 8,246 | the first 11, none from 8,241 on | 7 | none |

- At step 8,241 the policy's cross-entropy is 2.3e-5 of itself apart, 0.021
  nats over 766 decisions. The KL from the players is 5.2e-5 apart (the same
  0.021 nats), the value head's cross-entropy 1.0e-5. The update of every
  trained group differs from there on.
- Over the next five steps the differences grow, to at most 1.2e-4 for the
  policy's cross-entropy, 2.9e-4 for the KL and 9.3e-4 for the value.
- The run goes on from the second computation.
- Step 8,230 was computed in two ways: its layers were first kept on the card
  and then recomputed. Its losses and its updates are the same to the bit.
- Minutes after step 8,241's second computation the user's programs filled
  the processor. Step 8,242 then took 379 s for its gradient and 143 s for
  its update, where it had taken 109 s and 1 s the first time. That is a
  coincidence to name. Nothing links the two.

## The explanation

A *spacing* below is the gap between two neighbouring float32 numbers: the
smallest change a weight can make.

1. **One gradient did not repeat.** In every check on the card, two
   computations of one group gave the same gradient to the bit in 185 of 186
   parameters and another one in `encoder.end_turn_token`, in both modes
   (`training/metrics/pause_f_20261219/README.md`). Every game-side's position
   reads that row, so up to four gradients are added into it at a time step.
   The backward of `index_select` adds them in the order the card reaches
   them.
2. **So the weights come apart.** Adam turns the last bit of a gradient into
   the last bit of a few of the row's 1,024 weights. The logs fit: as long as
   the losses agree, the encoder's update is the only one that differs.
3. **Most such differences go no further.** The row enters the network in one
   place, in a float32 sum with the END_TURN row of `token_kind_embed`, whose
   weights are about 50 times larger (medians 0.70 and 0.013 at step 8,000).
   Moving one weight by a spacing changes that sum in 5% of cases. While the
   sum is the same, so is the rest of the step.
4. **Some do.** Both rows move at every step, so the chance comes again each
   time. The trunk rounds to float16. There a change of the sum's last bit
   either disappears or changes a rounded number. One changed element of the
   sum changes about 1 decision in 100, so a step of 766 decisions almost
   surely gives another loss.

**A second row had the same weakness, in long time steps.** Two of the three
reviewers of the fix found it.

- `token_kind_embed` has 7 rows, and every token reads one. PyTorch adds the
  gradient of so small a table in a fixed order up to 3,072 reads in a call.
  Past that it uses atomics, "which are non-deterministic" by its own comment
  (torch 2.14.0, `aten/src/ATen/native/cuda/EmbeddingBackwardKernel.cu`).
- 129 of the teaching's first 4,414 steps (2.9%) hold a time step that long
  (`training/metrics/step_tokens_20261219/result/steps.csv`).
- It is not the cause at step 8,241. Of the 28 steps only 6,019 holds such a
  time step (`result/tokens.txt`).

## What was measured

All of it on the processor, at idle priority beside the run, on step 8,241's
own group and by the weights kept at step 8,000.

- **The step's inputs are the same in four fresh processes,** to the byte
  (`group_inputs.py`, `result/inputs.txt`).
- **One decision at a time** (`last_bit.py single`, `result/single.jsonl`).
  Time steps of the group were read again with weights of the row moved by one
  spacing, up or down at random:

  | Weights moved | Elements of the sum that changed | Decisions that changed |
  |---|---|---|
  | none | 0 | 0 of 20 |
  | 64, in two draws where none got through | 0 | 0 of 8 |
  | 64, in the other draws | 1 to 9 | 3 of 72 |
  | all 1,024 | 52 to 59 | 9 of 20 |

  - A changed element changes a decision with a chance of 1.1% (0.8 to 1.5) by
    the last line, and of 1.3% (0.7 to 2.1) by the one before. The ranges are
    one standard error and take the decisions as independent.
  - The reading was stopped after 5 of 25 time steps, when the user's programs
    filled the processor. The file was converted from the output of the
    program's first form. The counts of the sum's elements were added by
    drawing the same draws again.
- **When should two computations part?** (`partings.py`,
  `result/partings.json`)
  - It computes the row twice under Adam. The second time the gradient has the
    noise that the checks on the card showed.
  - The size of the row's own gradient is not known. So a grid of sizes is
    tried, each weighed by how often and how far the encoder's updates differ
    in stretches computed twice: the four above and the 16 steps of
    2026-12-16.
  - **At or before the twelfth step, as here, the losses part with a chance of
    about one in five** (0.21; 0.16 if the stretch that parted has no say in
    the weights). Within a stretch of 17 steps it is about one in three (0.39
    and 0.30). A reviewer's own simulation gave 0.21 to 0.37 for the twelfth
    step.
  - So one parting in these stretches is no surprise, and neither is it that
    the 16 steps of 2026-12-16 agreed.
- **How far should a step part?** (`last_bit.py chains`) Being read since
  23:32 on 2026-12-24. The whole step is read once as it is and three times
  with one element of the sum moved by a spacing, each game-side carrying its
  own memory.
  - Written at 00:06 on 2026-12-25, before the first moved chain has begun (a
    try of 2 of the 196 time steps showed one changed decision of 8): **if all
    three chains leave the policy's cross-entropy less than 0.002 nats apart,
    a tenth of step 8,241's 0.021, this explanation does not account for that
    step.** The criterion's consequence then stands, and the run waits at each
    copy again from the next stop.

## What this does not show

- **That it was so at step 8,241.** The logs name the encoder's group, not the
  row. The card's own copy of the weights is checked every 200 steps, so
  nothing checked it there. A time step's input read too early, for instance,
  could leave the same trace.
- **The rates on the card.** The processor rounds to the same float16 numbers,
  by other kernels.
- **Step 2,490 of 2026-12-16.** One of its three computations gave the same
  losses and the same update of the trunk, but its encoder's update differs
  about 1,400 times more than on any of steps 8,231 to 8,240. Its cause is
  still not known. A reviewer gave a lead: PyTorch's kernel for up to 3,072
  reads takes them 512 at a time, with no barrier between two such batches. A
  thread held back there would drop a piece of one row's gradient. Nothing
  known holds one back: the driver reports that it interrupts computing only
  between command buffers, not inside a kernel. The same event would break
  the criterion again without any fault of the mode.

## The fix, and what will test the explanation

- **`look_up` reads both tables as an embedding, at most 3,072 rows a call.**
  Its backward adds a row's gradients in a fixed order by PyTorch's own source
  (`aten/src/ATen/native/cuda/Embedding.cu`, "To ensure determinism"). The
  values it reads are the same to the bit.
- On the processor the pass gives the same gradient to the bit as with the old
  lookups, on time steps of up to 3,072 tokens. `tests/test_pg_game_pass.py`
  fails with either old lookup.
- **On the card it is tested twice.** The trial at step 9,000 computes one
  gradient three times, and none of the 186 parameters should differ. Then
  every step computed twice should come out the same.

## Running it

    set WESNOTH_ROOT=<a checkout of the run's code>
    python group_inputs.py --run TEACHING --games SIMPLE_LOOP --net LEGS/step_008000/pi.pt --step 8241 --out group.json
    python last_bit.py single --group group.json --net LEGS/step_008000/pi.pt --out DIR
    python last_bit.py chains --group group.json --net LEGS/step_008000/pi.pt --out DIR
    python partings.py --net LEGS/step_008000/pi.pt --run TEACHING --out partings.json

`chains` takes about five hours on three idle threads beside the run.
