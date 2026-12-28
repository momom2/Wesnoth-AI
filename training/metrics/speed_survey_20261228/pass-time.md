# Where the time of a teaching step and of a self-play pass goes (160 million parameters)

Read on 2026-12-28, on `main` at dc6aa4e7, for the session that designs the next weeks.
Read only: no card use, no network run, nothing changed in the project or the run.

**How each number is marked**

- **[M]** measured: on the card or the processor, or counted by replaying recorded games.
- **[C]** computed from shapes in the code, or from a time model fitted to measurements.
- **[E]** an estimate that holds an assumption I could not check; the assumption is named.

"prereg" is `docs/large_network_prereg_20261204.md`. My scripts and their outputs are in
`C:/Users/momom2/AppData/Local/Temp/claude/s/177482326072/scratchpad/away/understand/`
(`scripts/time_*.py`, `count_*.py`, `analyse_tokens.py`, `groups.py`, `rates.py`, `fit_now.py`; section 10).

## 0. The answer on one page

1. **The board is most of the work, and it hardly changes.** A decision is 464 tokens: 367 hexes, 64
   memory slots, 22 units, 11 others [M]. Inside a side's turn (13.8 decisions), 99% of the hexes and 94%
   of the units enter the network exactly as they did one decision earlier; 4.3 tokens change [M]. The
   pass recomputes all 464 each time.
2. **A decision costs 636 Gflop in the teaching and 480 in the self-play pass** [C]. 87 to 88% is the
   trunk's matrix products, 11% the attention, 1% everything else.
3. **The card runs at 38 to 39% of its peak** [M time, C work]. The products reach about 55% of it, the
   attention 18%. The attention is 11% of the arithmetic and 21 to 25% of the time.
4. **The card is no longer idle** (its compute engine reads 99 to 102% busy [M]). Less Python gains
   nothing now. What is left is slow kernels and work that need not be done.
5. **The self-play pass over a round:** 67 minutes by a time model [C]. Its two-forward form reads the trial
   round's recorded pass to 0.3%; its one-forward form, used here, rests on four timed groups. The levers, on
   those 67 minutes:

| what | the pass | the round (23 min of play) | the network |
|---|---:|---:|---|
| batches filled by tokens, small operations fused | 56 min | 79 min | the same |
| + own attention kernels (6 Tflop/s, the last layer only where it is read) | 46 min | 69 min | the same |
| + an own product kernel (14.5 Tflop/s, a hope) | 35 min | 58 min | the same |
| the board read once a side-turn, on today's kernels | 8 to 15 min | the play gains too, not computed | new: must be taught |
| only the decisions that weigh, single ones | 24 min | 47 min, noise's variance x 1.15 | the same, the memory's gradient cut |

6. **Two readings come first,** each a few minutes of card time at a stop of the run: how much of the trunk's
   gradient comes through the memory (it decides the last row), and how many feed-forward units are silent.

## 1. How it was read, and what was checked

**Data**

- *stored160*: 160 of the teaching's stored games, a seeded sample of the simple loop's rounds 610 to 1019;
  86,892 decisions. The small network played them.
- *trial128*: the trial round's 128 games (2026-12-25), played by the larger network; 63,787 decisions, of
  which 57,666 are the trained player's (230 game-sides).
- *walk8*: the 8 games on which the walk back was timed (2026-12-27); 3,202 decisions.
- The run's own `log.jsonl`: 449 steps, 10,274 to 10,722, in the present mode (copies in queue).

I replayed the games on the Rust core with the pass's own reader and counted what the encoder would stage.

**Checks that passed**

| check | result |
|---|---|
| the heaviest time steps of pause A's three groups, rebuilt | 2,305 / 2,168 / 2,002 tokens, equal to the record |
| the walk's four groups, rebuilt | decisions and time steps equal |
| the trial's groups, rebuilt | 58 of 58 agree with `grad.json`; heaviest time step 3,774, equal |
| the teaching's steps, rebuilt | 449 of 449 and 117 of 117 agree with `log.jsonl` |
| the teaching's time model on the trial's pass, which it was not fitted on | 5,231 s against 5,216 recorded; by group a mean of 0.994, a spread of 0.015 |
| the walk's model on its four groups | 75.4 / 60.5 / 37.0 / 33.2 s against 77.97 / 59.70 / 36.11 / 32.31 |

The walk's model rests on four groups only. It is the weakest base here: its total is right to 0.3%, a
single group to 3%.

## 2. Tokens

A decision's tokens: hexes + units + recruit and option rows + sightings + 64 memory slots + a global row +
an end_turn row (`wesnoth_ai/packed_trunk.py`, the segment's order). All [M].

### By kind

| mean a decision | stored160 | trial128 | walk8 |
|---|---:|---:|---:|
| hexes | 366.4 | 367.6 | 333.2 |
| units (own) | 24.9 (11.3) | 22.2 (11.1) | 27.6 (10.1) |
| recruit and option rows | 7.2 | 7.2 | 7.4 |
| sightings | 0.5 | 0.5 | 0.5 |
| memory, global, end_turn | 66 | 66 | 66 |
| **tokens** | **465.0** | **463.5** | **434.8** |
| share: hexes / units / recruits / memory | 78.8 / 5.3 / 1.6 / 13.8% | 79.3 / 4.8 / 1.6 / 13.8% | 76.6 / 6.4 / 1.7 / 14.7% |

### Distribution

| | sd | p5 | p25 | p50 | p75 | p95 | max |
|---|---:|---:|---:|---:|---:|---:|---:|
| tokens, stored160 | 176 | 231 | 349 | 441 | 545 | 787 | 1,537 |
| tokens, trial128 | 184 | 226 | 344 | 434 | 542 | 819 | 1,459 |
| hexes, trial128 | 179 | 139 | 251 | 339 | 443 | 714 | 1,351 |
| units, trial128 | 16 | 7 | 16 | 19 | 23 | 40 | 97 |

- The mean of n² is 247,300 (stored160) and 248,700 (trial128): 1.14 to 1.16 times the mean's square.
- The units' tail (85 to 97) is maps with many petrified or scenery units.
- Over the steps 10,274 to 10,722 the run's own mean is 449.5 tokens a decision; over steps 1 to 4,414 it is
  450.2 (`training/metrics/step_tokens_20261219/result/steps.csv`).

### By time step (at most 4 game-sides, 2,600 decisions a group)

| | decisions a time step | tokens: mean | p5 | p50 | p95 | max |
|---|---:|---:|---:|---:|---:|---:|
| stored160, 4 sides | 3.78 | 1,758 | 855 | 1,754 | 2,645 | 3,732 |
| trial128, 4 sides | 3.87 | 1,792 | 983 | 1,785 | 2,549 | 3,774 |
| trial128, 8 sides | 7.46 | 3,459 | 1,661 | 3,521 | 4,887 | 6,506 |
| trial128, 16 sides | 14.16 | 6,565 | 1,947 | 6,993 | 10,108 | 11,979 |

### Padding, and what is never read

- **The trunk has no padding.** It is packed: each decision holds its own tokens and no more.
- **The heads are padded:** 1.40 to 1.51 slots for a real actor, 1.40 for a real hex, 1.9 to 2.1 for a real
  actor-hex score. They are 0.9% of the arithmetic, so this is worth under 1%.
- **The last layer's outputs:** the loss reads 26% of them; the whole legal law would read 69 to 70%. The rest
  of the last layer's work on queries and feed-forward serves nothing.
- **Hexes no legal action aims at:** 31.3% (stored160) and 33.1% (trial128) of the hexes, about 120 tokens a
  decision. They are context only. The chosen actor could aim at 45 hexes on average.
- **Sightings' last outputs** are read by nothing (0.5 token a decision).
- **Decisions with nothing to decide** (end_turn alone is legal): 1.2 to 1.4%.

### What changes inside a turn

| trial128, from one decision to the next in a side's turn | mean | p50 | p90 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|
| hexes new or changed | 3.06 | 1 | 9 | 13 | 27 | 79 |
| units new or changed | 1.26 | 1 | 2 | 2 | 2 | 6 |
| both | 4.32 | 2 | 10 | 14 | 28 | 81 |

A side makes 13.8 decisions a turn (stored160: 14.2; p95 23, max 50).

## 3. Operations a decision

[C], from the shapes in `model.py`, `packed_trunk.py`, `hip_kernels.py` and `hip_attention_grad.py`, over
the decisions of section 2 (`work.txt`). 1,024 wide, 12 layers, 16 heads of 64, feed-forward 4,096. A product
of an a x b by a b x c matrix counts 2abc.

- **Trunk weights:** 12 x 12 x 1,024² = 151.0 million. A forward is 0.302 Gflop a token, a backward twice that.
- **Attention:** a forward is 4,096 flop a pair of tokens a layer. The backward as the project's kernels run it
  is 14,336: 6,144 for the queries' gradient and 8,192 for the keys' and values', because each recomputes the
  scores and the values' product. That is 3.5 forwards, where 2.5 would do.
- **Recomputation:** the teaching runs each forward twice (once for the memories, once inside the backward). The
  self-play pass runs it once, from the memories the play kept (`--played-memories`).

| Gflop a decision | teaching: forwards (2) | backward | all | share | self-play: forward | backward | all | share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| feed-forward products | 187.2 | 187.2 | 374.5 | 58.9% | 93.3 | 186.7 | 280.0 | 58.3% |
| attention's projections | 93.6 | 93.6 | 187.2 | 29.4% | 46.7 | 93.3 | 140.0 | 29.1% |
| the attention itself | 24.3 | 42.5 | 66.9 | 10.5% | 12.2 | 42.8 | 55.0 | 11.4% |
| heads, padding counted | 2.9 | 2.9 | 5.8 | 0.9% | 1.4 | 2.8 | 4.2 | 0.9% |
| the memory's write | 0.8 | 0.8 | 1.6 | 0.3% | 0.4 | 0.8 | 1.2 | 0.3% |
| the encoder's projections | 0.06 | 0.06 | 0.11 | 0.0% | 0.03 | 0.05 | 0.08 | 0.0% |
| **all** | **308.9** | **327.1** | **636.0** | | **154.1** | **326.4** | **480.5** | |
| at the card's peak | | | 35.7 ms | | | | 27.0 ms | |

The ratio of the two, 0.755, is also the ratio of the two forms' measured seconds (206.1 / 273.0,
`training/metrics/played_memories_20261226/README.md`).

## 4. Milliseconds by part, and the rate each reaches

### The time models

| | a time step | a token | a pair of tokens (n²) | fitted on |
|---|---:|---:|---:|---|
| teaching, two forwards | 57.5 ± 2.6 ms | 0.1186 ± 0.003 ms | 84.3 ± 3.6 ns | 413 steps, residual 1.07% |
| self-play, the walk back | 43.5 ms | 0.0869 ms | 70.8 ns | the walk's four groups, tied to the row above |
| one forward (their difference) | 14.0 ms | 0.0317 ms | 13.5 ns | |

There is no constant a step (-0.07 ± 0.13 s). Two steps that ran twice after an overflow (10,352 and
10,691) are left out of the fit.

### Totals

| | teaching, 413 steps [M] | all 449 steps [M] | the walk over the trial's 230 sides [C] |
|---|---:|---:|---:|
| ms a decision | 82.9 | 88.7 | 70.1 |
| ms a time step | 316.1 | 335.6 | 270.3 |
| tokens a decision | 428.3 | 449.5 | 462.3 |
| seconds | 80.9 a step | 91.6 a step | 4,044 (67.4 min) |
| work done a second | 6.99 Tflop/s, 39% of the peak | | 6.83 Tflop/s, 38% |

- The 413 steps leave out those with some layers run in turn, which hold the largest boards. That is why
  they read fewer tokens than the 449.
- The session's working figure for this pass is about 73 minutes. The walk has not run over a whole round: 67
  is the model's, and the played-memories record expected about 62 (3,750 s).

### By part, a mean time step

| | teaching: ms | share | rate | self-play: ms | share | rate | of the peak |
|---|---:|---:|---|---:|---:|---|---|
| the trunk's products [E] | 204.6 | 64.7% | 9.6 Tflop/s | 156.9 | 58.0% | 10.3 Tflop/s | 54 and 58% |
| the attention [C, the fit's n² term] | 65.0 | 20.6% | 3.2 Tflop/s | 67.8 | 25.1% | 3.1 Tflop/s | 18% |
| the layers' small operations [E] | 25.2 | 8.0% | 174 GB/s | 19.7 | 7.3% | 174 GB/s | 78% of the memory's |
| the weights' gradient, cast and added [E] | 15.6 | 4.9% | 174 GB/s | 15.6 | 5.8% | 174 GB/s | 78% of the memory's |
| the rest: encoder, heads, loss, staging, idle | 5.7 | 1.8% | | 10.3 | 3.8% | | |
| **a time step** | **316.1** | | | **270.3** | | | |

**What the estimates assume**

- **Products:** 8.1 Tflop/s forward and 11.9 backward. These are the rates of the 2026-12-15 profile (7.71 and
  11.49, below) less about 5% for the waits that profile had. **No profile by kernel exists in the present
  mode.**
- **Memory speed:** 174 GB/s. The change read in pause C moved 1.81 GB less a time step, in 96 launches fewer,
  and saved 15.25 ms [M] (prereg :1640-1650, :6860-6875). At 0.05 ms of wait a launch, the bytes took 10.4.

### The products

The one profile, 2026-12-15, serialized (prereg :5741-5788): 87.6 s for 702 decisions.

| | seconds | rate, corrected | of the peak |
|---|---:|---:|---:|
| products, two forwards | 21.9 | 7.71 Tflop/s | 43% |
| products, backward | 14.7 | 11.49 Tflop/s | 65% |
| attention, forwards | 4.0 | 3.01 Tflop/s | 17% |
| attention, backward | 8.5 | 2.48 Tflop/s | 14% |

**Correction to the record.** It gives 6.4, 9.6 and 7.7 overall, counted over 233,337 tokens. Those are the
*staged* tokens. The trunk also runs the 66 memory, global and end_turn rows of each decision: 279,669
tokens, so 7.71, 11.49 and 9.2 overall.

The products alone, by rows [M] (Tflop/s, fp16, prereg :5803-5812):

| | 371 rows | 1,311 rows | 4,096 rows |
|---|---:|---:|---:|
| in_proj, 1,024 to 3,072 | 6.5 | 8.9 | 11.3 |
| out_proj, 1,024 to 1,024 | 3.8 | 7.4 | 10.7 |
| linear1, 1,024 to 4,096 | 7.0 | 10.1 | 11.4 |
| linear2, 4,096 to 1,024 | 1.5 | 8.2 | 10.6 |
| a square, 4,096 | | | 13.4 |

- **Between 1,311 and 4,096 rows each added row runs at 12 to 13.5 Tflop/s** [C]. What is lost is a start-up of
  about 1.1 ms a layer a forward, 13 ms a forward. The model's one forward reads 14.0 ms fixed. So most of the
  fixed cost of a time step is the products' start-up, and fuller batches remove it.
- Four different products in sequence take 4.27 ms where alone they take 3.70 [M]. The cause is not
  established. Reading a layer's 25 MB of weights back from the card's memory would explain 0.11 to 0.15 ms
  of the 0.57 [C]: they do not stay in a 32 MB cache between layers.

### The attention

- **They were tuned for heads of 32,** the small network's. There, 1 / 2 / 3 query rows a thread read 4.3 / 7.8 /
  9.5 Tflop/s forward [M] (`wesnoth_ai/hip_kernels.py` :74-78, `training/metrics/local_gpu_20261028/README.md`
  :169-171).
- **At heads of 64 every kernel runs one row a thread,** because the accumulators allow no more registers
  (`hip_kernels.py` :80, `hip_attention_grad.py` :77-88). So this network runs in the slowest of those forms. A
  tiling written for 64 is the open work; I found no trial of one. What was changed at 64 is the layout of one
  kernel's sums (the queries' gradient, rows of 65 floats: 0.94 of its time, pause C, prereg :6846-6861). Rows
  of 67 read faster still and were not adopted (`BACKLOG.md` :77).

## 5. The time that is not matrix products

### What the card does

1. **The attention,** 21 to 25% of the time (above).
2. **Small operations of each layer,** 7 to 8%: two float32 layer norms, the residual adds, the casts between
   float32 and fp16, the ReLU, and their backwards. 64 KB a token a layer forward and 96 KB backward [C,
   counted from the layer's code]. That is 3.4 GB a time step in self-play, 4.4 in the teaching. The time is
   the memory's, not the arithmetic's.
3. **The weights' gradient,** 5 to 6%, the same whatever the tokens: each product's fp16 weight gradient is
   cast to float32 and then added into the sum, 2.72 GB a time step [C] (`wesnoth_ai/fp16_weights.py`,
   `_CopiedCast.backward`, then torch's accumulation).
4. **The rest,** 2 to 4%.

The launches behind this, a time step of the teaching [M] (pause A, copies-only mode): 2,123 launches (618
forward, 1,505 recomputing and backward), 48 fills, 18 copies on the card, 13 from the host (1.55 MB), 1 back.

### Idle

- In the copies-only mode the card was idle 8.4% of a step [M] (pause A).
- In the present mode the compute engine reads 99 to 102% busy, and a take is 5.25% shorter [M]
  (`training/metrics/pause_f_20261219`; prereg :8644-8649).
- **So Python's time no longer costs the pass.** It would again if the kernels became much faster: 2,123
  launches at 5 to 12 microseconds each (prereg :5926) are 11 to 25 ms of the 270 to 316.

### What the processor does

- It queues the launches (one thread) and stages each time step.
- Workers replay the games into positions, three in the teaching (`tools/pg_teach.py` :713) and six in the
  self-play pass. The teaching waits 2.4 to 4.4 s for them in a chunk of about 30 steps [M, `teach.log`].
- It adds each group's gradient into the sum in main memory, and takes one Adam step in float32: 0.85 s a
  teaching step, 0.9% [M].
- An average of the weights takes 1.4 to 1.6% of the teaching's time
  (`training/metrics/ema_reading_20261219/README.md` :186), the probe 122 s in every 100 steps [M].

## 6. The levers

Gains are on the self-play pass over the trial's 230 sides (4,044 s), each alone unless it says otherwise
(`levers.txt`, `levers2.txt`).

### 6.1 The same network, the same gradient

| lever | the pass | basis | what it takes |
|---|---:|---|---|
| **Products** at 13 / 14.5 / 16 Tflop/s | -12.1 / -16.8 / -20.7% | [C]; 13.4 is measured on a large square, 14.5 and 16 are hopes | an own fp16 product kernel for this card, forward and backward |
| **Attention** at 4.5 / 6 / 9 Tflop/s | -7.7 / -12.0 / -16.4% | [C]; 7.8 to 9.5 is measured at heads of 32 | kernels for heads of 64 |
| Attention's backward without recomputing the scores | -5.6% | [C] at the present rate | one kernel for both gradients |
| **Batches by tokens,** 2,750 / 4,380 / 5,200 | -6.8 / -10.9 / -13.6% | [C] | below |
| The last layer only where the loss reads it | -4.5% | [C] | attention kernels with fewer queries than keys |
| The weights' gradient added inside the product | -4.7% | [E] on 174 GB/s | the product's kernel must accumulate |
| One fused kernel for add, norm, cast and their backwards | -3.1% | [E] on 174 GB/s | two kernels |
| The linears' biases added by the kernels beside them | about -2% | [E], 0.1 ms a call (prereg :5832) | the serving's kernels do it already: the small network's forward took 0.921 of its time (`training/metrics/hip_bias_fold_20261029`); they have no backward |
| Heads only for what the loss reads | about -1% | [E] | small |
| Groups of 8 / 16 sides | -9.2 / -13.1% | [C], memory not counted | does not fit as built |

**Batches by tokens.** In the walk back, a side's time step needs only the gradient its own later time step
left on the memory. So the pass need not run four fixed sides in step: it can fill each batch from any side
that is ready.

- *2,750 tokens* is today's memory.
- *4,380* also takes the trunk's float32 weights (604 MB) off the card. The pass does not read them.
- *5,200* also keeps the trunk's gradient on the card in fp16, and moves it to float32 in main memory every
  few batches. The loss scale must then leave room for the sum. The 4,380 form has no such risk.
- These use the measured 1,680 MB + 0.37 MB a token (prereg :5440).

**How this fits the earlier finding** that "larger groups are not the lever" (prereg :5787): that compared 8
sides with 4 and read 16% more decisions a second for 934 MB more. The gain is the same here (the present
mode has less to save: about 10%). What changes is the price: nothing more is held on the card.

**Together** (each row adds to the one above)

| | the pass | against now |
|---|---:|---:|
| batches of 5,200, the gradient in fp16 | 58.2 min | -13.6% |
| + the small operations fused | 56.1 | -16.7% |
| + the last layer only where it is read | 53.2 | -21.1% |
| + the attention at 6 Tflop/s | 45.6 | -32.4% |
| + the products at 14.5 Tflop/s | 34.8 | -48.3% |

### 6.2 The same network, a cheaper estimate of the gradient

The trunk learns only from the policy's term: the value head's loss stops at the trunk's output
(`docs/simple_loop_prereg_20261117.md`, :33-40). A decision's part in it is its weight (the advantage at
lambda 0.99) times its score. Both are often near zero:

- the heaviest quarter of the decisions holds 74.8% of the sum of squared weights, the heaviest half 94.8% [M];
- the player had given the action it took a probability of at least 0.9 in 23.8% of the decisions [M];
- with the score's size at the logits counted, the heaviest quarter holds 90.3% [C].

So a pass can take each decision with a known probability, higher where the part is larger, and divide by it.
The mean stays right and the noise grows a little.

| what is sampled | information an hour, play counted | the pass's time | the noise's variance |
|---|---:|---:|---:|
| **single decisions** (39% of them) | **x 1.66** | 36% | x 1.15 |
| each side in 12 runs of 21 decisions | x 1.18 | 65% | |
| each side in 4 runs of 63 | x 1.13 | 72% | |
| whole game-sides | x 1.04 | 86% | x 1.07 |
| half of the decisions, evenly | x 0.79 | 50% | x 2 |

[C] (`sampling_best.txt`). Information is one over the noise's variance times the time. All rows take a side's
decisions as independent draws; the last bullet below says how far that holds.

- **The price is the memory's gradient.** Only whole sides keep it uncut, and they gain almost nothing. An
  earlier record left cutting it to the user to weigh
  (`training/metrics/gap_levers_20261219/levers.md` :361-366).
- **What the cut costs is not known.** Cut every 16 decisions, the gradient had a cosine of 0.62 with the uncut
  one on 8 games; 128 games did not replicate that (`docs/training_dynamics_audit_20261111.md`, B2).
- **It pays less on a faster pass:** x 1.42 once the pass takes 35 minutes.
- **Is the stand-in for a decision's part right?** I tested it on the recorded norms of 739 groups of the
  simple loop, rounds 960 to 1040, with the value's error held fixed. A group's squared norm goes as the
  squared weight to the 0.92 ± 0.40 and as the score's size to the 1.19 ± 0.33, where the stand-in says 1 and 1
  [M] (`standin_fit.txt`). The test is indirect: these norms hold the value head's part too. And it is the small
  network's; the trial round cannot say it for the larger one, where 95.3% of the squared norm is the value head's.
- **Are a side's decisions independent?** By theory nearly so: given the position, a score has mean zero, so two
  decisions' parts are related only through what they did to the result. The norms allow it and do not settle it
  (`coherence.txt`). The value head pulling one way (62 ± 3% of the squared norm) with an independent policy (38 ±
  3%) fits almost as well as the best form I tried (deviance 0.320 against 0.317), and that best form has a
  policy partly pulling one way (0.60 ± 0.22). If it does pull one way, sampling costs less noise than computed
  here, and the gains above are too low.

### 6.3 Another network (it must be taught again)

| lever | the pass | basis | tried before |
|---|---:|---|---|
| **The board read once a side-turn** | -77 to -88% (4.4 to 8.1 times) | [C] | no trace found |
| Hexes pooled by two / by four | -40.5 / -56.8% | [C] | by four: designed, not built (`docs/model_cost_study_20260905.md` section 5) |
| Hexes updated in every second layer | -29.2% | [C] | no trace found |
| No hex that no legal action aims at | -26.9% | [C] | the present set of hexes was such a cut from the whole board; the network taught on it gained 56 ± 12 Elo (`docs/checkpoint_naming.md` :84-90) |
| The hexes' feed-forward 2 / 4 times narrower | -15.1 / -22.7% | [C] | no trace found |
| A memory of 32 / 16 slots | -8.4 / -11.7% | [C] | 16 against 64 slots: 0.0 ± 12.3 Elo over 1,021 games, on an older small network (`docs/parity3_baselines_prereg_20261008.md` :88-102) |
| A share 0.3 / 0.5 of the feed-forward units silent, left out | -11.5 / -19.1% | [C], the share is not known | in the int8 trial 3,819 inputs of the reference's products had no range on 200 positions, "presumably ReLU units that never fired": 31% of its 12,288 units if all are (`int8_linear_20261029/README.md` :129) |
| The 4 / 6 / 8 lowest layers frozen | -7.1 / -10.6 / -14.1% | [C] | no trace found for self-play |

**The board once a side-turn.** The network reads the whole position at the turn's first decision and keeps each
layer's keys and values. Each later decision adds only its own tokens: what changed, the units that may act,
the global row. They attend to all that came before in the turn. This is how a language model continues a
text; it is a general form, not one made for this game.

| tokens each decision adds | the trunk's tokens a decision | pairs a decision | ms a decision | against 70.1 |
|---|---:|---:|---:|---:|
| 15.5: legal actors, global, what changed | 58 | 37,900 | 8.6 | 8.1 times |
| 24.3: every own unit and option | 67 | 47,100 | 10.1 | 7.0 times |
| 56.3: the same and 32 rows more | 99 | 90,100 | 15.9 | 4.4 times |

- **The teaching gains as much:** 91.2 ms a decision to 11.1 to 20.4 (4.5 to 8.2 times). 15,000 steps of 1,033
  decisions would be 2.0 to 3.7 days on the card [C], if the replay of the games keeps up. That is not
  measured: the workers would have to deliver positions 5 to 8 times faster.
- **The play gains too:** the same tokens, one forward. Not computed here.
- **Memory in play:** 48 KB a token for the kept keys and values. That is about 22 MB for the board and up to 38
  by the end of a turn: 1.4 to 2.5 GB for 64 games at once [C].
- **What it needs:** attention kernels with fewer queries than keys, a rule for which tokens see which, the
  encoder's changes since the last decision, and the memory written once a turn.
- **The risk is strength:** a hex that changed is read as a second token beside the old one. Whether that plays as
  well is for games to say.

**Fewer hexes** is the simpler form of the same gain. The first step costs little: teach a network without the
hexes no action aims at, or with pooled ones, and compare its copying loss with the present network's at the
same step.

### 6.4 Other hardware

- **The processor beside the card: -6.8% at 0.5 Tflop/s, -12.8% at 1.0** [C]. One idle-priority thread reads 100
  Gflop/s in float32 and 210 to 221 in bfloat16 on the trunk's feed-forward products [M, `cpu_rate.txt`; the
  machine was 62% busy]. Six cores at that rate would be 0.6 and 1.3, for the products alone; the attention
  and the all-core clock lower it. It would take the cores from the play and the replay, and it is a second
  engine to keep the same as the first.
- **The integrated graphics:** out. Its first kernel fails with "invalid kernel file", and by its
  specification it is at least 11 times slower (prereg :5512-5526).

### 6.5 The teaching alone

From step 10,722 to 15,000 there are 4,278 steps left, about 100 hours. A change must pay for its own pause.

| lever | a step | over what is left |
|---|---:|---:|
| the memory's gradient cut at each decision (one forward) | -24.5% [C, 0.755] | -24 h, and nothing teaches the memory's writes |
| attention at 6 Tflop/s | -9.6% | -9.2 h |
| groups of 8 sides (one Adam step for two) | -9.1% | -8.8 h; it changes what is taught, and the card's memory |
| batches of 4,380 tokens in the walk back | -8.5% | -8.2 h |
| the first forward over 16 sides, its last layer for the memory only, no heads | -4.7% | -4.5 h |
| the gradient added inside the product | -4.0% | -3.8 h |
| the small operations fused | -3.3% | -3.2 h |

The kernels serve both programs, so they are best written for self-play and given to the teaching if they are
ready in time.

### 6.6 In what order

1. **Two readings,** a few minutes of card time each:
   - the walk over one group with the memory's gradient set to zero, against the whole: the share of the
     trunk's gradient that comes through the memory;
   - one forward over some hundred positions: the share of feed-forward units silent for every token, by kind.
2. **Batches by tokens at 4,380,** which need no new kernel and leave the gradient the same up to the order of sums.
3. **The attention kernels at heads of 64,** written with fewer queries than keys from the start: they serve the
   last layer's cut and the board read once a turn as well.
4. **The product kernel,** the largest exact gain and the least certain.
5. **The board once a side-turn,** designed beside these, because it needs its own teaching.

## 7. Ruled out

| what | why | record |
|---|---|---|
| Strassen's products | 1.7 to 3.9 times slower on this card | prereg :5839-5892 |
| int8 products | 2.02 times faster, but errors 1.8 to 4.3 times bf16's | `training/metrics/int8_linear_20261029/README.md` |
| bfloat16 on the card | 2.4 Tflop/s against 12.5 in fp16 | `training/metrics/local_gpu_20261028` |
| four query rows a thread, at heads of 32 | the registers spill | `training/metrics/local_gpu_20261028/README.md` :171 |
| the integrated graphics | its first kernel fails; at least 11 times slower | prereg :5512-5526 |
| activations kept from the play | 172 MB a decision, 9.9 TB a round | [C] |
| activations moved to main memory | 124 ms a time step over the bus against 76 to recompute | [C], at 8.3 GB/s to the card and 11.7 back, 16 MiB copies in the present mode (`pause_e_20261219/result/order/verdict.json`) |
| layers' inputs in main memory (teaching) | 19.5 GiB for the median group, 85 for the largest | prereg :5565 |
| layers in turn everywhere | 19 to 25% slower | prereg :5451, :5511, :5599 |
| 16 sides a group as built | 1.4 GB spilled off the card; stopped | prereg :4712-4747 |
| one-copy staging | 0.6 to 1.4% then, and the idle it aimed at is gone | `training/metrics/one_copy_staging_20261218/DESIGN.md` |
| less Python in the pass | the compute engine is 99 to 102% busy | `training/metrics/pause_f_20261219` |
| sampling whole game-sides | x 1.04 | `sampling_best.txt` |
| half of the decisions, evenly | x 0.79 of the information an hour, if a side's decisions are independent (6.2) | `coherence.txt` |

**Small gains rejected under the old bar, open again** since 2026-12-28:

- the products' weights stored transposed, 1.3% of a step (prereg :5826-5831). An own product kernel would replace it.
- the distance table built once a step, 0.9%: "likely real", dropped as too small for 30 lines (prereg :5589-5595;
  the code is under the tag `archive/fix-distance-table-once-a-step`).

## 8. Not found

- A profile by kernel in the present mode. The products' and small operations' shares above are estimates.
- The card's clock during the pass. "Of the peak" means of 2.49 GHz.
- The attention's forward and backward rates apart, in the present mode.
- The share of the trunk's gradient that comes through the memory.
- The share of feed-forward units that are silent in the larger network.
- Whether the stand-in for a decision's part holds on the larger network's trunk, and whether a side's decisions
  pull together there. One group's walk with the decisions' gradients kept apart would say both.
- The walk's time over a whole round.
- The rate of six threads on the products.
- Whether the replay can deliver positions 5 to 8 times faster.
- What any cut in tokens costs this network in strength.
- Why products of alternating shapes take 0.13 ms more a call.

## 9. Corrections to the records

1. **The products' rates of 2026-12-15** are 7.7 and 11.5 Tflop/s, not 6.4 and 9.6 (section 4). What the record
   bounded from them is smaller by the same measure: at 12.5 Tflop/s the products would save 11% of that step
   [C], not 16%.
2. **The trial round's gradient norms** describe the value head (95.3% of the squared norm), not the trunk (4.5%).
   Reading the trunk's noise from them would be wrong.
3. **A trap I fell into:** in the simple loop a side's squared norm grows as its decisions to the 1.05 ± 0.04
   (`side_noise.txt`), which looks like independent decisions. It is not evidence of that: the mean squared
   weight falls with a side's length (exponent -0.63), and the value head's errors pull one way.

## 10. Files

In `C:/Users/momom2/AppData/Local/Temp/claude/s/177482326072/scratchpad/away/understand/`; other files there
belong to other studies.

| output | script | holds |
|---|---|---|
| `tokens.txt` | `count_tokens.py`, `analyse_tokens.py` | section 2 |
| `groups.txt` | `groups.py` | time steps, padding of the heads |
| `turn_deltas.txt` | `time_turn_deltas.py` | what changes inside a turn; the board once a turn |
| `work.txt` | `time_work.py` | section 3 |
| `rates.txt` | `rates.py` | the profile's rates, corrected |
| `fit_now.txt`, `all_steps.txt` | `count_steps.py`, `fit_now.py`, `time_all_steps.py` | the teaching's time model |
| `trial_fit.txt` | `time_trial_fit.py` | the model against the trial's pass |
| `levers.txt`, `levers2.txt` | `time_levers.py`, `time_levers2.py` | section 6, the breakdown of section 4 |
| `weights_spread.txt`, `sampled.txt`, `sampling_best.txt` | `time_weights_spread.py`, `time_sampled_decisions.py`, `time_sampling_best.py` | section 6.2 |
| `standin.txt`, `standin_fit.txt` | `time_standin.py`, `time_standin_rows.py`, `time_standin_fit.py` | the test of the stand-in |
| `side_noise.txt`, `coherence.txt` | `time_side_noise.py`, `time_coherence.py` | a side's norm against its decisions |
| `cpu_rate.txt` | `time_cpu_rate.py` | one thread of the processor |
