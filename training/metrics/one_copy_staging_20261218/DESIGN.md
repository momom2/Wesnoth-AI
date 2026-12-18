# One-copy staging (audit R9): the design study of 2026-12-18

**Not built.** One-copy staging can save about 2.6 to 3.6 ms of the
teaching's 325 ms time step, so 0.8 to 1.1%. Even if staging cost nothing
at all, the saving would be 1.3%. The bar for building it was about 2%.

- **The card is idle 8.4% of a time step,** about 27.1 ms (pause A).
  The drains caused by staging hold only about 3.8 ms of that.
- **In the run's mode, every fill and every card-to-card copy drains the
  queue,** both before and after it (the runtime's source, below). A time
  step has 66 of them, and staging cannot take them in:
  - 48 are fills made by torch's own reduction: the bias gradients of the
    trunk's 48 linears. They cannot be removed without changing the order
    of the sums.
  - 14 of the 18 card-to-card copies could be removed with bit-identical
    results. That would save about 0.2 to 0.4% more, and it is a change of
    its own, not R9's.
- **Everything reachable in code, taken together,** comes to about 1.0 to
  1.5% of a time step, and 1.7% at most.
- **Most of the card's idle time is not at any drain the log shows:**
  about 16 to 19 ms of the 27.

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
  - the card busy 91.6% by Windows' engine counter, so idle 8.4%, about
    27.1 ms a time step;
  - the forward segment 84.2 ms and the backward segment (recomputation
    and backward) 249.2 ms, both medians.
- **The counting take** is one gradient of the same group, run under the
  HIP runtime's API log (`wesnoth_runs/pause_a_20261218/a_counts/`,
  `amd_api.log_<pid>`: 835 MB, 8,398,580 lines). All 359 markers were
  found. The log slows the host, so this take ran 356.4 ms a time step,
  31 ms more than the timing take.
  - Its counts do not depend on speed.
  - Its host intervals are read below as what they are: a little long.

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
5. **So, in the run's mode, every fill and every card-to-card copy waits
   for all the work queued before it, then for itself.** Kernel launches
   do not: their wait bits are `AMD_SERIALIZE_KERNEL | (HIP_LAUNCH_BLOCKING
   << 1)` (`command.cpp:458`), and the run sets neither.
6. **That wait is not needed for these commands' order.** On this build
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

**How the runtime submits work,** read but not checked on the card. On
Windows this runtime records a kernel into a command buffer, and hands the
buffer to the system only when:
- 256 commands have been recorded since the last submission
  (`palvirtual.hpp:73`, `MaxCommands`; `:753-762`, `Queue::submit`);
- or something forces it: a marker or a wait (`commandqueue.cpp:307-310`;
  `palvirtual.cpp:555-570`, `Queue::isDone`). `GPU_FLUSH_ON_EXECUTION` is
  off by default (`flags.hpp:53`).

So a short run of launches between two drains may reach the card only at
the second drain. The takes' figures show that not all work waits that
way: the counting take spent 282 ms a time step inside draining calls,
where the card's work alone is 298 ms (91.6% of 325). So at least 15 ms a
time step of the card's work ran while the host was outside those calls.

This does not change the verdict. If launches do wait in the buffer,
removing a drain saves less than estimated below, not more.

## What a time step's drains cost

| | forward | backward | a time step |
|---|---:|---:|---:|
| seen idle (mean) | 3.81 ms | 1.93 ms | 5.73 ms |
| of which staging copies and their synchronizations | 2.26 ms | 1.44 ms | 3.70 ms |
| card-to-card copies and fills, calls (mean) | 5.2 | 57.1 | 62.4 |

**The unseen part of each fill and card-to-card copy, `o`, is at most
about 80 to 120 µs.** The shortest such calls take 82 µs (a card-to-card
copy) and 120 µs (a fill), and each of those still includes some queued
work.
- At o = 40 µs, the idle the log accounts for is 8.2 ms a time step.
- At o = 80 µs, it is 10.7 ms.
- That is out of 27.1 ms.

**The other 16 to 19 ms is not at any drain the log shows.** It lies in
the runs of launches between drains. There, either the host launches the
small kernels (the heads, the loss, the embeddings and their backward)
more slowly than the card runs them, or the commands wait to be submitted
(above). Staging does not touch it.

## What R9 can gain

R9 would make one host buffer and one copy a segment, plus its two
synchronizations, in place of 8 copies and 16 synchronizations in the
forward and 5 and 10 in the backward. That takes in:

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

So:

| | ms a time step | share of 325 ms |
|---|---:|---:|
| R9 as specified (one copy, built where it is built today) | 2.6 to 3.1 | 0.8 to 0.95% |
| R9 with the next step's buffer built while the card works | 3.1 to 3.6 | 0.95 to 1.1% |
| staging that cost nothing at all | 4.0 to 4.2 | 1.2 to 1.3% |
| the card's idle (pause A) | 27.1 | 8.4% |

The log makes the host's intervals a little long, so these figures are if
anything high.

## What else is within reach (notes, not proposals)

1. **14 of the 18 card-to-card copies, with bit-identical results:** about
   14 × (50 to 90 µs), so 0.7 to 1.3 ms, 0.2 to 0.4%.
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
   - **`exact_forms_cpu.py` checks the three on the CPU.** Over 200 draws
     of the four laws' shapes, the forms read the same bits as the pass's,
     forward and gradient, and so does the maximum. On the card the
     forward is a selection of the same values, and so is the backward,
     but that is reasoned and not read there.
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
   - Leaving the variable out would save the 62 to 66 calls' unseen part
     and their seen gaps: about 3.1 to 5.6 ms, 0.95 to 1.7%.
   - It changes departure 11's registered mode. It would need its own
     departure, an audit of every host copy in the pass, and the order
     test (`training/metrics/wait_cause_20261216/README.md`).
4. **The 16 to 19 ms not at a visible drain** is the largest share of the
   idle. Telling the host's launch rate apart from the submission above
   needs a reading on the card.

## Reproducing

At Idle priority on at most 4 threads (CLAUDE.md, "The desktop's GPU"):

    python training/metrics/one_copy_staging_20261218/api_log_steps.py <a_counts>/amd_api.log_<pid> <a_counts>/markers.txt steps.json <marker_arg of markers.json>
    python training/metrics/one_copy_staging_20261218/read_drains.py steps.json 0 40 80
    python training/metrics/one_copy_staging_20261218/trace_copies_cpu.py <worktree> copies_cpu.json
    python training/metrics/one_copy_staging_20261218/exact_forms_cpu.py

Reading the log takes about 12 s. The CPU trace takes about 10 s on the
suite's tiny network.
