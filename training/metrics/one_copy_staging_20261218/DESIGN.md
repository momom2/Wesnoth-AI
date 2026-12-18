# One-copy staging (audit R9): the design study of 2026-12-18

**Not built.** One-copy staging would save about 1% of the teaching's
325 ms time step. The bar for building it was about 2%. Two readings of
the log give the figure:
- 0.6 to 1.4% by the model of how the runtime gets work to the card,
  which this study now uses ("How the card gets its work");
- 0.8 to 1.1% by the narrower reading first made here, which counts only
  the gaps the log shows.

- **The card is idle 8.4% of a time step,** about 27.1 ms (pause A).
- **In the run's mode, on the desktop's Windows path, every fill and
  every card-to-card copy drains the queue,** both before and after it
  (the runtime's source, below). A time step has 66 of them, and staging
  cannot take them in:
  - 48 are fills made by torch's own reduction: the bias gradients of the
    trunk's 48 linears. They cannot be removed without changing the order
    of the sums.
  - 14 of the 18 card-to-card copies could be removed with bit-identical
    results (note 1). That is a change of its own, not R9's.
- **The drains cause most of the card's idle time.** On Windows this
  runtime hands kernels to the card only at a drain or past 256 waiting
  commands. So after each drain the card waits while the host records
  the next stretch of launches.
  - That model predicts 62.4 ms of idle a time step on the take the log
    comes from, where 59.0 ms was measured.
  - The first version of this study counted only the gaps the log shows,
    plus each drain's own cost. That accounts for 8 to 11 ms of the 59.
- **So the other levers are larger than the first version stated, and no
  card reading has measured them.** By the model:
  - note 1, the 14 card-to-card copies (exact): 1.9 to 4.2% of a step;
  - note 3, a mode in which fills and card-to-card copies do not drain:
    about half the idle, about 4.7% of a step (at most the whole 8.4%).

  What either gains is unknown until a card reading. The first version
  bounded everything reachable in code at 1.7%. That bound was wrong and
  is withdrawn.

This is the study that step 1 of lane R9 asked for. By the lane's rule a
gain under about 2% is recorded here and not built. No code of the pass
changed.

## The data

- **Pause A**, 2026-12-18, 18:27 to 18:45: the run's code at 698442d7, in
  the run's mode (the wait at each copy only, `AMD_SERIALIZE_COPY=3`),
  with layers kept together, on one group of the teaching: 4 game-sides,
  178 time steps. Its record is `training/metrics/pause_a_20261218/`.
- **The timing take** (take 2) is the one read:
  - 57.8 s for 178 time steps, so 0.325 s a time step;
  - the card busy 91.6% by Windows' engine counter, so its work is
    297.5 ms a time step and it idles 8.4%, about 27.1 ms (take 1:
    299.1 ms of work, 40.4 ms idle);
  - the forward segment 84.2 ms and the backward segment (recomputation
    and backward) 249.2 ms, both medians.
- **The counting take** is one gradient of the same group, run under the
  HIP runtime's API log (`wesnoth_runs/pause_a_20261218/a_counts/`,
  `amd_api.log_<pid>`: 835 MB, 8,398,580 lines). All 359 markers were
  found. The log slows the host, so this take ran 356.4 ms a time step
  by its segments' means (356.5 from its first marker to its last), 31 ms
  more than the timing take.
  - Its counts do not depend on speed.
  - With the card's work unchanged, it idles about 59.0 ms a time step.
  - Its host intervals are read below as what they are: longer than the
    timing take's.

### How the log was read

`api_log_steps.py` cuts the log into segments at the markers. A segment is
a time step's forward (`1:f<t>`) or its recomputation and backward
(`1:r<k>`, numbered in the order they run, so step t's is `1:r<177-t>`).

- **No process or thread on the lines.** On this build a log line
  carries neither, only the runtime's stamp in microseconds:
  `:3:  :0  : 200943229125 us:  hipGetDeviceCount ( ... )`.
  - So each return is paired with the last open entry of the same name.
  - That holds for calls made from one thread, as the pass's are.
- **A correction to pause A.** Its record says each line carries the
  calling thread, and its parser (`amd_api_log.py`, `LINE`) expects
  `[pid: tid:]`. That is why its `window_host_us` came out empty. Its
  counts are right, since they come from the entries alone.

`read_drains.py` gives each kind's calls and host times, and the idle
time the log shows ("seen").

- **Seen idle** is the union of two kinds of interval:
  - from a draining call's return to the next call that puts work on the
    card;
  - a host-to-card copy made on an empty queue, for its whole length.
- **The rest of a draining call cannot be seen.** A fill or card-to-card
  copy also idles the card for the part of the call after the queue has
  run dry: its own blit, the wake-up and the return. The log cannot show
  that part, so it is written `o`, in microseconds a call.

`buffer_model.py` applies the runtime's submission path ("How the card
gets its work") to the same segments: the card's idle a time step today,
and with classes of drains taken away. Its docstring gives the rules.

`trace_copies_cpu.py` runs one group of the suite's games through the same
pass on the CPU. It lists the operations that become a card-to-card copy on
the card, with the line of code behind each.

**Line numbers** are cited at this branch's base (`main`, 0.53.10). The
run's commit, 698442d7, has the same operations:
- `GamePass._step`, `_forward_group`, `_HeldMemories` and
  `action_log_probs` are unchanged;
- `own_loss.py`, `model.py`, `memory.py`, `packed_trunk.py`, `encoder.py`
  and `host_copy.py` have no change since that commit.

## Where each drain comes from

A time step's calls, medians, as forward plus backward segment. The
sizes are those of step 100 (`1:f100` and `1:r77`):

| kind | calls | from |
|---|---:|---|
| synchronizations | 26 (16 + 10) | `wesnoth_ai/host_copy.py:46` and `:48`, two in each `to_device` |
| host to card | 13 (8 + 5) | the staging copies, table below |
| card to host | 1 (forward) | `tools/pg_game_pass.py:230`, the `.cpu()` of the memories a recomputed step reads again (1 MiB) |
| card to card | 18 (5 + 13) | table below |
| fills | 48 (backward; mean 44.3) | the bias gradients of the trunk's linears |
| launches | 2,123 (618 + 1,505) | |

**The synchronizations** are `torch.cuda.synchronize`, which is
`hipDeviceSynchronize` (`hip_device_runtime.cpp:680-686`). Most of them
return at once, because the queue is empty, and `HostQueue::finish`
returns when no command awaits completion (`commandqueue.cpp:159-226`).
- In the forward, 4 a step wait for queued work (1.2 ms in all, median).
  The one before the memory index waits about 0.8 ms for the embedding's
  73 launches.
- In the backward, 3 a step wait (1.6 ms).
- That waiting is the card's own work, not idle time.

**The host-to-card copies** of a time step all go through
`host_copy.to_device`. Only the group's first step has more (32 in its
forward), and its last has 4. In this
mode each is a synchronization, torch's blocking copy (`Copy.cu:488`,
`memcpy_and_sync`, which on ROCm is `hipMemcpyWithStream`:
`CUDAFunctions.h:93-111`), then a synchronization. Each copy is made from
ordinary memory, on an empty queue.

| segment | copy | site | bytes (step 100) |
|---|---|---|---:|
| forward | the raws | `encoder.py:1369` (`stage_raws`) | 195,288 |
| forward | masks and targets | `own_loss.py:165` (`stage_own_batch`) | 14,512 |
| forward | the memory rows' index | `memory.py:112` | 2,048 |
| forward | the packed layout | `packed_trunk.py:114` (`model.py:847`) | 40,440 |
| forward | the next step's z, w, logged | `pg_game_pass.py:339-342` | 16, 16, 32 |
| forward | the router's index | `pg_schedule.py:105` | 2,048 |
| backward | the raws, masks and targets, memory index, layout | as above | as in the step's forward: 252,288 |
| backward | the memories read again | `pg_game_pass.py:243` | 1,048,576 |

Median totals per segment: 276 KB in the forward and 1.32 MB in the
backward. A copy takes 65 µs (forward median) or 187 µs (backward
median); the largest takes about 250 to 290 µs.

**The card-to-card copies** are `hipMemcpyAsync` device-to-device. Torch
makes one for a copy between contiguous tensors of one dtype that are not
the same memory (`Copy.cu:274`, `:304-317`).

| segment | copies | site | bytes (step 100) |
|---|---:|---|---|
| forward | 4 | the clone inside out-of-place `masked_fill` (`TensorAdvancedIndexing.cpp:2513-2522`), in `own_loss._log_softmax_masked` (`own_loss.py:197`), for the actor, type, target and weapon laws | 400, 32, 5,872, 64 |
| forward | 1 | `sums[1] = torch.maximum(...)` (`pg_game_pass.py:353`) | 8 |
| forward | 0.2 | a game-side's first memory (`memory.py:87`, `initial_state`) | |
| backward | 4 | the recomputation's same 4 clones | |
| backward | 1 | `select_backward` of `[:, 0]` (`pg_loss.py:75`; `TensorShape.cpp:2267-2274`) | 16 |
| backward | 4 | `masked_fill`'s backward, `grad.masked_fill(mask, 0)` (`derivatives.yaml:1095-1096`): a clone each, in reverse order | |
| backward | 3 | `slice_backward` (`TensorShape.cpp:3076-3084`) of `tokens[n_before_globals:]` (`model.py:841`), `slot_embed.weight[:K_max]` (`memory.py:104`) and `tokens[:n_before_globals]` (`model.py:840`) | 20,480; 262,144; about 5.4 MB |
| backward | 0 to 5 | one of 4,096 B in 102 of the 178 steps, in the embeddings' backward; not pinned to a line | |

The `masked_fill` clones are attributed by reasoning, not by a trace,
since on the CPU `masked_fill` is one operation. The reasoning:
- ATen's out-of-place form is a clone, then `masked_fill_`;
- the sizes match the four laws (an [n, A_max] float32 actor law, and
  [n, 1, 2], [n, 1, H_max] and [n, 1, 4]);
- so does the order (forward; then the backward in reverse).

The other rows are in `trace_copies_cpu.py`'s output, which lists them
once a step at these lines.

The first card-to-card copy of each segment waits for the trunk: for
step 100, 65.6 ms in its forward segment (`1:f100`) and 66.1 ms in its
backward segment (`1:r77`). A copy's host time is therefore mostly the
card's work.

**The fills** are `hipMemsetAsync`, made by torch's reduction when it
splits a sum over several blocks: `Reduce.cuh:1259-1266` zeroes its
semaphores. The reduction is the bias gradient of each of the trunk's
48 linears (12 layers, 4 each: `packed_trunk.py:596`, `:651`, `:654`),
a sum over the token rows.
- **The sizes repeat** 32, 128, 32, 96 B a layer. That is one int for
  each block of output columns, for the 1,024, 4,096, 1,024 and 3,072
  columns of linear2, linear1, out_proj and in_proj, in the backward's
  order.
- **Each fill comes right after a matrix product's launch,** always at
  one address.
- **The early steps, with few tokens, have none.** There the sum fits in
  one block.

## What drains: the runtime's source

The ROCm venv's runtime is HIP 7.16.26385. Its `bin/.hipVersion` gives the
git hash 7da43026e4. `_rocm_sdk_core/share/therock/therock_manifest.json`
pins rocm-systems at `7da43026e4f2ef7600433c38c820732f7a205d22`, and the
citations are to `projects/clr/` there. Torch is 2.14.0+rocm10.1.0, at
`11ef10939935619f2c723ba326e3808a750a924e`.

1. `rocclr/utils/flags.hpp:160-162`: `AMD_SERIALIZE_COPY`, "0x1 = Wait
   for completion before enqueue, 0x2 = Wait for completion after
   enqueue, 0x3 = both".
2. `rocclr/platform/command.hpp`:
   - `OneMemoryArgCommand` (`:577-585`) and `TwoMemoryArgsCommand`
     (`:617-625`) pass that variable as the command's wait bits;
   - their subclasses include the read (`:657`), write (`:780`) and fill
     (`:901`) commands, and the copy command (`:1079`).
3. `hipamd/src/hip_memory.cpp` builds:
   - a `WriteMemoryCommand` for host to card (`:608-621`);
   - a `ReadMemoryCommand` for card to host (`:624-637`);
   - a `CopyMemoryCommand` for card to card (`:687`);
   - `hipMemsetAsync` (`:3499`) goes to `ihipMemsetCommand`, which builds
     a `FillMemoryCommand` (`:3394-3407`).
4. The wait itself:
   - `rocclr/platform/command.cpp:381-447`, `Command::enqueue`: the
     command is appended, and `queue_->finish()` runs if bit 0x2 is set
     (`:439-442`);
   - `commandqueue.cpp:315-320`, `HostQueue::append`: `finish()` first if
     bit 0x1 is set;
   - `finish()` puts a marker on the queue and waits for it.
5. **The wait before a command holds on the desktop's path only.**
   - `HostQueue::append` is called only when `AMD_DIRECT_DISPATCH` is off
     (`command.cpp:435`). The direct-dispatch branch (`:394-433`) submits
     the command itself and never calls it.
   - Nothing else reads the wait bits: a code search of rocm-systems
     finds them only in `command.hpp`, `command.cpp` and
     `commandqueue.cpp`.
   - The flag defaults to `IS_LINUX` (`flags.hpp:174`).
   - So on Windows each memory command waits before and after itself.
     Under ROCm on Linux, the same variable would wait only after each
     one. No machine of the project runs that: CI has no GPU, and the
     Vast boxes are NVIDIA cards.
6. **So, in the run's mode on the desktop, every fill and every
   card-to-card copy waits for all the work queued before it, then for
   itself.** Kernel launches do not: their wait bits are
   `AMD_SERIALIZE_KERNEL | (HIP_LAUNCH_BLOCKING << 1)` (`command.cpp:458`),
   and the run sets neither.
7. **That wait is not needed for these commands' order.** On this build
   both run as blit kernels on the compute queue:
   - `rocclr/device/pal/palvirtual.cpp:1447-1520`, `copyMemory`, calls
     `blitMgr().copyBuffer`, and `palblit.cpp:2303-2361` dispatches a
     kernel when neither side is host memory;
   - `palvirtual.cpp:1821-1886`, `fillMemory`, calls
     `KernelBlitManager::fillBuffer`, which is a kernel for card memory
     (`palblit.cpp:2152-2175`).

   They drain only because the variable names every memory command, not
   only the host copies the run's fault was about
   (`training/metrics/wait_cause_20261216/README.md`).

## How the card gets its work

This is read from the runtime's source and checked against the takes'
totals. No reading on the card has checked it. On the desktop's path
(no direct dispatch):

1. **A HIP call only queues its command** (`command.cpp:435-436`).
   `HostQueue::flush` wakes the queue's worker thread
   (`commandqueue.hpp:225-228`). The worker submits each command to the
   virtual device (`commandqueue.cpp:305`).
2. **A kernel goes into a command buffer.** It ends in `eventEnd`, which
   calls `Queue::submit(GPU_FLUSH_ON_EXECUTION)` (`palvirtual.hpp:524-535`;
   `palvirtual.cpp:2895`). That flag is off by default (`flags.hpp:53`).
3. **The buffer goes to the system only past 256 commands**
   (`palvirtual.hpp:73`, `MaxCommands`; `:753-762`, `Queue::submit`).
   - A marker also forces it: the worker flushes the device after a
     marker (`commandqueue.cpp:309`).
   - That reaches `Queue::flush` through `flushDMA` and `isDone`
     (`palvirtual.cpp:3381`, `:3431-3441`, `:555-570`).
   - Every drain is such a marker (`finish()`, above).
4. **So once a drain returns, the queue is empty, and the card waits
   while the host records the next stretch of launches:**
   - for all of a stretch of up to 256 launches;
   - for a longer one, only until its 256th launch, after which the card
     has work again.

`GPU_FLUSH_ON_EXECUTION=1` is no way round this. It submits at every
command, but `Queue::flush` then waits for that submission's fence
(`palvirtual.cpp:466-470`, `palvirtual.hpp:140-160`), so the worker would
send the card one command at a time.

**`buffer_model.py` applies this to the counting take.** It predicts
62.4 ms of idle a time step, against the 59.0 ms measured there.
- **The prediction is 3.4 ms high.** One possible cause: commands other
  than launches also count toward the 256, barriers among them
  (`addBarrier`, `palvirtual.hpp:488-517`). If the runtime records
  barriers between these kernels, some buffers go to the card sooner than
  the model has them.
- **The same gap shows in the time spent inside the drains.** The take
  spent 282.4 ms a time step inside draining calls, against the card's
  297.5 ms of work. So at least 15 ms of that work ran while the host
  recorded, where the model has 11.7 ms.
- **Which drain opens each stretch of the predicted idle:**

| drain | ms a time step |
|---|---:|
| staging copies (host to card) | 27.2 |
| card-to-card copies | 16.5 |
| fills | 16.2 |
| the `.cpu()` of the memories | 2.4 |
| synchronizations that waited | 0.2 |

**Step 100 shows the pattern.**
- **The forward:** after the layout's copy, the trunk's 416 launches
  take 11.7 ms of host time. The first card-to-card copy then waits
  65.6 ms. After it come the heads: five stretches, 2.7 ms of host time
  in all. The first four end in a card-to-card copy, the last in a
  synchronization.
- **The backward:** the first fill follows 127 launches (6.8 ms of host
  time). Each of the other 47 follows 8 to 14 launches that take 0.2 to
  0.5 ms of host time. Each fill then waits 1.3 to 5.4 ms for the card.
  - Under the model, the card idles through each stretch between two
    fills: the first emptied the queue, and the stretch's launches wait
    in the buffer until the second.
  - Read the first way, the card would run those launches while the host
    recorded them, and a fill would cost only its own cost.

## What a time step's drains cost

Both readings are of the counting take, whose idle is about 59.0 ms a
time step.

| | forward | backward | a time step |
|---|---:|---:|---:|
| seen idle (mean) | 3.81 ms | 1.93 ms | 5.73 ms |
| of which staging copies and their synchronizations | 2.26 ms | 1.44 ms | 3.70 ms |
| card-to-card copies and fills, calls (mean) | 5.2 | 57.1 | 62.4 |

**The narrower reading accounts for 8 to 11 ms of the 59.** The unseen
part of each fill and card-to-card copy, `o`, is at most about 80 to
120 µs. The shortest such calls take 82 µs (a card-to-card copy) and
120 µs (a fill), and each of those still includes some queued work.
- At o = 40 µs, the idle that reading accounts for is 8.2 ms a time step.
- At o = 80 µs, it is 10.7 ms.

The first version set these figures against the timing take's 27.1 ms,
and so left only 16 to 19 ms unexplained. Set against the 59 ms of their
own take, they leave about 48 to 51 ms. The model's 62.4 ms covers all of
it, with 3.4 ms to spare.

**By the model, the idle the narrower reading leaves out is caused by the
drains.** It is the host's stretches after each drain, which the host
records while the card waits for the next submission.

**How much removing drains saves depends on what they split:**
- **One drain between two short stretches** saves only its own cost. The
  merged stretch still waits for the next submission. The first version
  said that removing a drain saves less than estimated, not more. That
  holds in this case only.
- **A drain, or a class of drains, whose removal joins stretches past 256
  launches** saves more. The card then works while the host records the
  rest. The trunk's run of 416 launches followed by the heads' short
  stretches is such a case.

**The timing take's figures below come in two forms:**
- **an estimate:** the counting take's saving scaled by the ratio of the
  two takes' idle (27.1 / 59.0 = 0.46);
- **the model's upper bound:** the counting take's own saving, capped at
  the 27.1 ms of idle. The log only lengthens the host's stretches, and
  a saving grows with them.

## What R9 can gain

R9 would make one host buffer and one copy a segment, plus its two
synchronizations, in place of 8 copies and 16 synchronizations in the
forward and 5 and 10 in the backward.

**By the narrower reading,** that takes in:
1. **The seen idle of the staging copies and their synchronizations:**
   1.87 ms in the forward and 1.44 ms in the backward (means, without the
   group's first step).
   - The group's first step is left out because the loader's start makes
     its front 1.2 s. That is a cost of the group, not of a time step.
2. **The front of the forward segment:** 0.50 ms (mean; median 0.41 ms).
   This runs from the `.cpu()` of the previous step's memories to the
   first copy, and holds the checkpoint's entry and the host's encoding
   of the raws.
   - Only staging that builds the next step's buffer while the card works
     would take it in.
   - The backward's front is 0.01 ms.
3. **The unseen part of the synchronizations that waited and would go:**
   about 5 a time step (4 + 3 today, 1 + 1 left). At o = 40 to 80 µs,
   that is 0.2 to 0.4 ms.

Together that is 3.8 ms plus 0.2 to 0.4 ms. Against it, R9 keeps one copy
a segment and its synchronizations:
- the forward's 276 KB, about 0.3 to 0.4 ms on an empty queue;
- the backward's 1.32 MB, about 0.35 to 0.5 ms.

**By the model,** R9 saves 4.5 ms of the 62.4 predicted in the counting
take. Most of it comes from joining the embedding's 73 launches, and
the stretches between the staging copies, to the trunk's run of 416, past
the 256th launch.

| | narrower reading, ms a time step | model, ms a time step |
|---|---:|---:|
| R9 as specified (one copy, built where it is built today) | 2.6 to 3.1 (0.8 to 0.95%) | 2.1 to 4.5 (0.6 to 1.4%) |
| R9 with the next step's buffer built while the card works | 3.1 to 3.6 (0.95 to 1.1%) | not modelled |
| staging that cost nothing at all | 4.0 to 4.2 (1.2 to 1.3%) | 4.6 to 10.1 (1.4 to 3.1%) |
| R9 on top of note 1 | not read | 2.3 to 4.9 (0.7 to 1.5%) |
| the card's idle (pause A) | 27.1 (8.4%) | 27.1 (8.4%) |

- **Shares are of the timing take's 325 ms step.**
- **The narrower reading's figures** come from the counting take, whose
  host intervals are long, so they are if anything high.
- **"Staging that cost nothing"** cannot be built: the host's data must
  still cross. It is there as a ceiling.
- **Both readings put R9 under the 2% bar.** By the model it stays under
  it on top of note 1 too.

## What else is within reach (notes, not proposals)

1. **14 of the 18 card-to-card copies, with bit-identical results:** by
   the model, 6.3 to 13.8 ms, so 1.9 to 4.2% of a step.
   - The narrower reading gave about 14 × (50 to 90 µs), 0.2 to 0.4%.
   - **Why the model's figure is larger:** the forward's five copies come
     right after the trunk's run of 416 launches. Without them, the
     heads' stretches (2.7 ms of host time at step 100) join a run whose
     card work, about 66 ms, covers them. In the backward the nine join
     the recomputed trunk's run in the same way, through the loss's
     backward up to the first fill (11.7 ms of host time at step 100).
   - **The 12 `masked_fill` clones** go if `own_loss._log_softmax_masked`
     uses `torch.where(valid, logits, _NEG_INF)`: one kernel, no copy.
     - The values are the same element for element.
     - The backward of `where` is `where(condition, grad, 0)`
       (`derivatives.yaml:1967-1970`). It equals `masked_fill`'s
       `grad.masked_fill(mask, 0)` (`:1095-1096`), zeros included.
   - **The `[:, 0]` at `pg_loss.py:75`** selects from an [n, 1] tensor
     (one action a row). Taking `.squeeze(1)` there leaves a view, whose
     backward does not copy.
   - **`sums[1]`** can take `torch.maximum(..., out=...)` into its own
     element.
   - **`exact_forms_cpu.py` checks the three forms as expressions on the
     CPU,** not the pass's own functions
     (`own_loss._log_softmax_masked`, `pg_loss.action_log_probs`).
     - It makes 200 random draws of the four laws' shapes. Column 0 is
       always valid, and the gradient flows through column 0 only.
     - The new forms read the same bits as the old, forward and gradient,
       and so does the maximum.
     - On the card the forward is a selection of the same values, and so
       is the backward. That is reasoned, not read there.
     - If note 1 is built, its test runs the pass's own functions on the
       suite's games, as the lane's step 2 asked for R9.
   - **Not exact without a change of the code's form:** the 3
     `slice_backward` copies. The memory rows are spliced into the token
     stream by slicing (`model.py:840-841`), and the slot embedding is a
     slice (`memory.py:104`).
2. **The 48 fills cannot be removed with exact results.** They are inside
   torch's reduction, and another form of the sum adds in another order.
3. **A mode in which fills and card-to-card copies do not drain.**
   - `AMD_SERIALIZE_COPY` covers every memory command at once.
     `host_copy.to_device` already waits before and after each staging
     copy, but host copies made elsewhere (the `.cpu()` reads, `.item()`)
     would be left unguarded.
   - **By the model, it would take in about half the idle:** 33.2 of the
     62.4 ms predicted in the counting take. That is about 15 ms, 4.7% of
     a step, scaled to the timing take; the model's bound is the whole
     idle.
   - The narrower reading gave 3.1 to 5.6 ms, 0.95 to 1.7%. It charged
     each of these drains only its own cost and the gap after it, so that
     figure is withdrawn.
   - It changes departure 11's registered mode. It would need its own
     departure, an audit of every host copy in the pass, and the order
     test (`training/metrics/wait_cause_20261216/README.md`).
4. **What a card reading would settle:** whether the model holds on the
   card, and so what notes 1 and 3 gain. A reading of note 1's three
   forms on one group, old against new in the run's mode, would measure
   it directly.

## Reproducing

At Idle priority on at most 4 threads (CLAUDE.md, "The desktop's GPU"):

    python training/metrics/one_copy_staging_20261218/api_log_steps.py <a_counts>/amd_api.log_<pid> <a_counts>/markers.txt steps.json <marker_arg of markers.json>
    python training/metrics/one_copy_staging_20261218/read_drains.py steps.json 0 40 80
    python training/metrics/one_copy_staging_20261218/buffer_model.py steps.json training/metrics/pause_a_20261218/result/results.json
    python training/metrics/one_copy_staging_20261218/trace_copies_cpu.py <worktree> copies_cpu.json
    python training/metrics/one_copy_staging_20261218/exact_forms_cpu.py

Reading the log takes about 10 s; the model reads its output in a few
seconds. The CPU trace takes about 10 s on the suite's tiny network.
