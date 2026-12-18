# The copies-in-queue mode (note 3 of the staging study): built, not run

**Built on `exp/no-drain-mode`, off by default, nothing run on the card.**
The mode lets the teaching's legs run with no copy engine and no wait at a
copy or a launch. By the staging study's model it would take in about
half the card's idle time, about 4.7% of a time step
(`training/metrics/one_copy_staging_20261218/DESIGN.md`, "What else is
within reach", note 3). No card reading has measured that.

This folder holds the two registered readings the mode needs before a
departure can adopt it, and the departure's draft:
1. the order test, extended to the commands the mode stops waiting at
   (`run_order_tests.py`, `order_test_more.py`, `order_verdict.py`);
2. the speed check, old mode against new on one group of the teaching
   (`speed_check.py`, `speed_rule.py`, `engine_share.py`);
3. departure 13's draft, at the end.

The two readings share `check_marks.py`: the processes that must not be
alive when one starts, and the markers each keeps while it runs.

Both readings need the run stopped. Neither has run.

## The question

In the run's mode (departure 11: `--wait-copies-only`,
`AMD_SERIALIZE_COPY=3`), every memory command drains the card's queue
before and after itself. That includes the 48 fills and 18 card-to-card
copies of each time step, which are kernels in the compute queue and need
no wait for their order (DESIGN.md, "What drains"). On Windows the
runtime hands kernels to the card only at a drain or past 256 waiting
commands (DESIGN.md, "How the card gets its work"), so each drain leaves
the card idle while the host records the next stretch.

Is there a mode in which those commands do not drain, the copies from
the host still keep their turn, and the teaching computes the same
gradient faster?

## The mode

`PAL_DISABLE_SDMA=1`, and neither `AMD_SERIALIZE_COPY` nor
`AMD_SERIALIZE_KERNEL` (`scripts/local_machine.py`, `COPIES_IN_QUEUE_ENV`).
The runtime then creates no queue on the copy engine, so every copy runs
in the kernels' own queue, between two barriers. Nothing waits at a copy
or a launch.

The source is rocm-systems at `7da43026e4f2ef7600433c38c820732f7a205d22`,
`projects/clr/`: the commit the ROCm venv's runtime was built from
(DESIGN.md, "What drains: the runtime's source"). The files cited were
fetched again for this branch and read the same as the design's copies.

- **The setting.** `rocclr/utils/flags.hpp:123-124`: "release(bool,
  PAL_DISABLE_SDMA, false, ... "1 = Disable SDMA for PAL")".
  `rocclr/device/pal/palsettings.cpp:111`: "disableSdma_ =
  PAL_DISABLE_SDMA;" (and `:234-236` sets it when the card has no copy
  engine).
- **No queue on the copy engine.** `rocclr/device/pal/palvirtual.cpp:972`:
  "if (dev().numDMAEngines() != 0 && !dev().settings().disableSdma_) {"
  guards the copy engine's queue.
- **Every buffer copy in the kernels' queue, between barriers.**
  `rocclr/device/pal/palresource.cpp:1559-1564`: "bool cp_dma =
  dev().settings().disableSdma_ || ... (size[0] <
  dev().settings().cpDmaCopySizeMax_));", then "// Make sure compute is
  done before CP DMA start" and a `KernelToCopy` barrier. After the copy,
  `:1680-1683`: "// Make sure CP dma is done" and a `CopyToKernel`
  barrier. The copy engine is chosen only in the `else`
  (`:1565-1567`, "gpu.engineID_ = SdmaEngine;"). A copy is cut in parts
  of at most 64 MiB there (`:1661`, "CpCopySizeLimit = (1 << 26) -
  sizeof(uint64_t)").
- **Without the setting, only copies under 1 KiB go there.**
  `cpDmaCopySizeMax_ = GPU_CP_DMA_COPY_SIZE * Ki;` (`palsettings.cpp:115`),
  and the flag's default is 1 (`flags.hpp:43`). The copies the order
  test caught overtaking queued kernels on 2026-12-16 were all of 1 KiB
  or more, where the copy engine starts
  (`training/metrics/wait_cause_20261216/README.md`, "The order test's
  result"), and under this setting it read nothing wrong (0 of 8,160
  `early`, 0 of 4,800 `late`, on the drivers of 2026-12-16 and -17).
- **What the mode stops waiting at.** A read, write, fill or copy command
  carries `AMD_SERIALIZE_COPY` as its wait bits (`rocclr/platform/command.hpp:585`
  and `:625`, ": Command(queue, type, eventWaitList, AMD_SERIALIZE_COPY)").
  Bit 0x1 finishes the queue before the command (`commandqueue.cpp:318-320`,
  "if ((command.getWaitBits() & 0x1) != 0) { finish(); }") and bit 0x2
  after it (`command.cpp:439-442`). A launch's wait bits are
  "AMD_SERIALIZE_KERNEL | (HIP_LAUNCH_BLOCKING << 1)" (`command.cpp:457-458`).
  The mode sets none, so no command drains the queue by itself.
- **The fills and card-to-card copies stay kernels.** A fill of card
  memory is the fill kernel (`palblit.cpp:2296`, "submitKernelInternal(ndrange,
  *kernels_[kFillType], parameters)"); the host fills instead only under
  the runtime's `disableFillBuffer_` setting or for memory the host
  reaches directly (`:2158-2159`). A copy between two card buffers is the
  blit kernel (`:2310`, `:2359`). Every dispatch carries the barrier bit
  (`palkernel.cpp:353-355`, "(1 << HSA_PACKET_HEADER_BARRIER)"), so each
  waits for the one before it.

## The guards

Without `AMD_SERIALIZE_COPY`, a read from the card no longer drains the
queue first. Every host copy of the teaching's step was audited:

| site | what | size | the run's mode | the new mode |
|---|---|---|---|---|
| the pass's staging (`tools/pg_pass.py`, `stage_step`, and the loader's staged inputs); `tools/pg_game_pass.py:339-341`, `:243`, `:449` | host to card: a step's inputs and actions, its outcomes, weights and logged probabilities; the held memories back; a partial save's sums | 276 KB in a time step's forward, 1.32 MB in its backward (DESIGN.md) | `host_copy.to_device` waits before and after; the command waits too | `to_device` waits before and after |
| `tools/pg_game_pass.py:230`, `_HeldMemories` | card to host: the memories a recomputed time step reads again | hundreds of KB | the command drains first | **`to_host` drains first** (new) |
| `tools/pg_teach.py:502`, `_apply` | card to host: each parameter's mean gradient | up to the largest weight | the command drains first | **`to_host`** (new) |
| `tools/pg_teach.py:327`, `:330` | card to host: the weights of record and the state's other entries, once at a start | the network | the command drains first | **`to_host`** (new) |
| `tools/pg_teach.py:510`, `_apply` | host to card: the new weights | the network | `host_copy.copy_into` waits before and after | `copy_into` waits before and after |
| `tools/pg_game_pass.py:373`, `:376`; `tools/pg_teach.py:262` and `step_readings` | card to host: the loss, the finiteness, the six sums | a scalar each | in the kernels' queue (under 1 KiB) | the same |
| `tools/pg_game_pass.py:431`, `:481` | card to host: the simple loop's whole pass, not the teaching | the gradient | the command drains first | **`to_host`** (new) |

- **`wesnoth_ai/host_copy.py`, `to_host`,** drains the queue before a read
  where the runtime does not by itself (`reads_wait`,
  `runtime_drains_before_reads`): under the copies-in-queue mode and with
  nothing set. Under the runs' two modes it reads as before, the same
  call torch made (`AMD_SERIALIZE_COPY` bit 0x1 off direct dispatch, or
  the wait after each launch, already drains). Each setting is read as the
  runtime reads it, with C's `atoi` (`rocclr/utils/flags.cpp:174` and
  `:179`): "0x3" reads 0, and `AMD_DIRECT_DISPATCH=2` reads on. So `main`
  with this branch changes nothing the run computes or waits for until a
  departure sets the mode. A blocking read from ordinary memory then waits for the copy
  itself on Windows (`hipamd/src/hip_memory.cpp:766`, "isHostAsync &=
  AMD_DIRECT_DISPATCH ? true : false;", and `:798-799`, "if
  (!isHostAsync) { command->queue()->finishCommand(command);").
- **Scalars need no guard.** A copy under 1 KiB runs in the kernels'
  queue behind a barrier in every mode (`palresource.cpp:1559-1564`).
- **Where the scans stand.** `tests/test_host_copy.py` checks that the
  two pass files read nothing to the host but through `to_host`, build no
  tensor from host data straight on the card, and copy into none by
  themselves; and that no module but the listed ones makes a pinned or
  non-waiting copy. Two reads elsewhere are outside the teaching's step:
  `wesnoth_ai/pg_loss.py:273` (`compact_laws`, the earlier rounds' tools)
  and `wesnoth_ai/packed_trunk.py:687` (the processor's attention, which
  the card's kernels replace). The kernels' self-tests copy and read at a
  process's first use, before any step.
- **The runner.** `scripts/teach_local.py --copies-in-queue` sets the
  mode before torch loads, and refuses to start (exit 3) unless the
  runtime's settings are exactly the mode's, or if torch's device runtime
  has already started. The settings it reads are those the speed check
  holds a take to (`scripts/local_machine.py`, `RUNTIME_MODE_SETTINGS`):
  the waits, the copy engine, direct dispatch and the runtime's log. `scripts/teach_legs_local.py --copies-in-queue`
  passes the flag to each leg under the `LAUNCH_WAIT` rules of
  `--wait-copies-only`: any end that is not an ordinary one puts the wait
  at each launch back for good. One way of waiting at a time.

## The order test, extended (registered 2026-12-19, before it runs)

`run_order_tests.py` runs, for each of `k3` (each launch waits), `k0c3`
(the run's mode), `k0nosdma` (the new mode) and `k0` (nothing set), in a
fresh process each:
- `training/metrics/wait_cause_20261216/order_test.py`, the copies from
  the host, as run on 2026-12-16 and -17;
- `order_test_more.py`: the commands the new mode stops waiting at.
  - `fill`: hipMemsetAsync on the null stream, through the runtime torch
    has loaded, as torch's reduction zeroes its semaphores;
  - `copy`: `d.copy_(src)` between two card tensors, also at 5.4 MB (the
    pass's largest card-to-card copy, a `slice_backward`);
  - `clone`: `src.clone()`, as inside an out-of-place `masked_fill`;
  - each `early` (does work queued behind it read what it wrote?) and
    `late` (does work queued before it read the old values?), behind no
    work, one product or 50 small additions, with and without an event
    recorded before the reader, read by torch and by the project's own
    kernel, 20 trials a case;
  - `reduce`: torch's `G.sum(0)` over fp16 [rows, cols], the trunk's four
    widths in the backward's order, back to back, at 1,024, 2,048 and
    4,096 rows: each the same to the bit as the same sum taken alone;
  - `read`: a sum queued behind work into a block that held other values,
    read to the host by `.cpu()`, `.to("cpu", float32)`, `.item()` and
    `host_copy.to_host`;
  - `speed`: the copies' own time each way at 64 KiB, 1 MiB and 16 MiB
    (informative).

No kernel reads through an index, so a command out of its turn shows as a
wrong value, not as a fault. Every operation is short: the longest is one
2,048-square fp16 product, about 1.2 ms. A program is cut at 6 minutes.

**The rule (`order_verdict.py`), written before it runs:**
- **P1.** Under `k0nosdma`, no case of either program reads wrong, and no
  event reads complete before its copy.
- **P2.** Under `k0`, the temporary pinned copy's `late` case with an
  event (`late:temporary:marker:torch:1 KiB and over`) reads wrong at
  least once: the test still sees the overtaking on this driver.
- **P3.** Under `k0`, no fill, card-to-card copy, clone or sum reads
  wrong.
- **P4.** Under `k3` and `k0c3`, nothing reads wrong.
- **PASS** when all four hold; **NOT INFORMATIVE** when only P2 fails;
  **FAIL** otherwise; **INCOMPLETE** unless every process ended with
  status 0, under exactly its setting, with no display reset and no start
  of the display driver.
- **Informative only:** under `k0`, the reads of 1 KiB and over with an
  event and a product queued before them by `.cpu()` and `.to()`
  (predicted: some wrong, as the copy engine can overtake), and the other
  reads (predicted: none wrong); with `--log-reduce`, whether the sums
  made fills of the pass's sizes (32, 96 or 128 B); the copies' speed in
  the two modes.

A FAIL ends the mode: it is recorded and not tried again without a cause
found. NOT INFORMATIVE: the mode waits for a run that informs.

## The speed check (registered 2026-12-19, before it runs)

`speed_check.py` takes one group of the teaching six times, each in a
fresh process started with its mode's settings: old (the run's mode),
new, new, old, old, new. Each take replays the group's games before
anything is timed, takes the gradient once untimed and once timed, layers
kept together as the run keeps them, then times the step's reads of the
mean gradients (`to_host(g / decisions, torch.float32)`) and its writes of
the weights (`copy_into`, the values the card held). It compares its mean
gradient with the first take of each way, by value and by bits. The group
is the one the teaching takes next, or the first after it of at most 200
time steps. A take is cut at 15 minutes. While the takes run, the runner
reads which of the card's engines its processes keep busy.

**The rule (`speed_rule.py`), written before it runs:**
- **exact**: the loss and sums the same to the bit in all six takes; no
  parameter the old way repeats to the bit differs in any bit anywhere;
  one it does not repeat, and the token row every position reads, may
  differ in the new takes as much as in the old takes (the token row also
  up to 32 float32 spacings, as read before). `yes`, `open` (past the old
  way's spread only) or `no`.
- **acts**: `no` when a new take shows the `copy` engine busy (the mode did
  not take, or Windows moved memory for the take), or when the takes'
  use of the main memory the card reads through rose over a new take's
  timed gradient (a spill out of the card's memory: where the runtime
  places a buffer there, it fills it from the host, a path the order test
  does not read; `speed_rule.py` cites the source); `yes` when neither
  shows in a new take and an old take shows the copy engine busy; `not
  shown` otherwise (no bar: the order test and the worker's own check of
  its settings stand).
- **faster**: the new mode's mean seconds a take (the timed gradient, the
  reads and the writes) at least 2.0% below the old mode's, and the gap
  larger than the spread of either way's three takes. 2% is the staging
  lane's bar (DESIGN.md).
- **ADOPT** when exact is `yes`, acts is not `no`, no old take spilled
  either, and the new mode is faster: departure 13 below is then written.
  **DO NOT ADOPT** when exact is `no`, acts is `no` (its cause is read
  before the mode is tried again), or the new mode is slower by more than
  the spread. **OPEN** otherwise, a spill in an old take only among them
  (recorded; the mode is not used).

## Running them

This document is the two readings' registration: it lands on `main` as a
record before either runs, whatever the branch's code becomes (CLAUDE.md,
"`exp/` branches").

Both in one registered pause, the speed check only after the order test
reads PASS, about 45 minutes of the card in all (the order test about 10
to 15, the speed check about 30). Departure 12's own 200-step reading of
a step's seconds is recorded first, so that no reading of this mode
overlaps the move (one factor at a time). The run's session stops the run
with its STOP file and waits for its tool to end. Then, from a checkout of
this branch (not the pinned worktree), under the ROCm venv:

    set HIP_VISIBLE_DEVICES=1
    python training\metrics\no_drain_20261219\run_order_tests.py --run <the teaching's folder> --out <a new folder> --log-reduce
    python training\metrics\no_drain_20261219\speed_check.py --run <the teaching's folder> --games-run <the simple loop's folder> --rounds 609 1027 --order-test <the order test's folder> --out <another new folder>

Each refuses to start unless the run is stopped and its tools gone (pause
A's list of the run's programs, and the card checks of this folder:
`check_marks.py`), no `LEG_OPEN` stands in the run's folder, the out
folder is new and lies outside the run's folder and the pinned worktrees,
the card is visible, and the user's programs do not hold it. The speed
check also refuses while `LAUNCH_WAIT` stands in the run's folder, or
unless the order test reads PASS in this pause on this driver: its
`verdict.json` records its end after the run's STOP file was written,
and no start of the display driver has been logged since. Each holds the
machine awake, and each ends (exit 2) if the user's programs take the
card.

While its processes run, each keeps the legs' own `LEG_OPEN` in the run's
folder (naming the check and its out folder) beside `OPEN` in its out
folder, and an ordinary end removes both: a check that was killed, or a
machine that went down under it, leaves `LEG_OPEN`, which the legs' next
start turns into `LAUNCH_WAIT`. After each process whose launches did not
wait, it waits 10 s and reads the display resets and the starts of the
display driver since the process began, whatever ended it: a stop for
the user's programs is read as one only with neither logged, and only
before half the process's cut. These two files are all a check writes in
the run's folder.

**Exits.** The order test: 0 PASS, 1 another verdict, 2 not run or
stopped, 5 a fault. The speed check: 0 decided (`result.json`), 2 not run
or stopped, 5 a fault.

**After a fault** (`FAULT` in the out folder, or `OPEN` left standing with
no check alive):
1. Leave the run's STOP file standing.
2. The check has written `FAULT`'s text in the run's `LAUNCH_WAIT` (a line
   of its own if the file stood already). After a check that was killed,
   `LEG_OPEN` stands instead: a start of the legs' runner turns it into
   `LAUNCH_WAIT` (or write it by hand with `OPEN`'s text). The legs then run
   with the wait at each launch.
3. Tell the run's session: its cause is theirs to find and record.
4. Nothing is relaunched on the card until it computes again. After a
   fault the card's compute side may stay down until the machine
   restarts (2026-12-16).

**On the CPU** (what the tests run; no card needed):

    python training\metrics\no_drain_20261219\order_test_more.py --label cpu --device cpu --out <file>

## Departure 13 (draft, not in effect)

To be written into `docs/large_network_prereg_20261204.md` only if the
speed check reads ADOPT. Until then nothing below is in effect.

13. **(date). The teaching's legs run with their copies in the kernels'
    queue (`--copies-in-queue`), in `--wait-copies-only`'s place.**
    - **Why.** The speed check read the new mode (its number) faster on
      one group, with the same gradient to the bit where the card repeats
      itself. In the run's mode every fill and card-to-card copy drains
      the queue, 66 a time step, though they need no wait for their order.
    - **What changes.**
      - The chain's teaching carries `--copies-in-queue` in
        `--wait-copies-only`'s place
        (`training/metrics/large_network_20261204/chain_20261207.py:273`),
        at a stop between steps, with the run moved to a `main` that holds
        this branch. A leg's tool runs with `PAL_DISABLE_SDMA=1` alone.
      - The `LAUNCH_WAIT` rules are departure 11's: any end that is not an
        ordinary one puts the wait at each launch back for good.
      - After a driver update, `run_order_tests.py` is run in place of
        `run_copy_tests.ps1` before the file is removed.
    - **Why the result is the same.** The same operations in the same
      order on one queue; the copies run there too. Read on one group by
      the speed check.
    - **What it exposes.** As departure 11: a fault is a black screen for
      a few seconds, the card's compute side perhaps down until a restart,
      the run stopped with the wait back.
    - **Before it takes effect.**
      1. Departure 12's own speed reading (its 200 steps after the move)
         is recorded, and the move lies wholly before both of D's windows
         below: no window holds a step of the code before the move, or of
         any other change to the run.
      2. The extended order test reads PASS on the driver in use.
      3. The speed check reads ADOPT.
      4. CI green on the branch merged with `main`.
      5. Whether the user's yes is asked first, as for departure 11, or
         the change is made and said after (the ruling of 2026-12-16), is
         the run session's call when it is written.
      6. Note 1 of the staging study (the card-to-card copies made exact
         without a copy, `fix/exact-no-copies`) is weighed again only
         after D is read, so that the two speed readings do not mix.
    - **The deciding number in the run.** D = 1 − (seconds a decision
      after) / (seconds a decision before), where a step's seconds are
      `log.jsonl`'s `seconds` plus `apply_seconds`, divided by its
      `decisions`. The window before is the 200 steps before the switch,
      all after departure 12's move; the window after starts at the
      switch's first step. Both count only steps that keep their layers
      together. Its standard error is the two windows' standard errors of
      the mean in quadrature, relative to the mean before.
      - **Kept** when D is above 0 by more than 2 standard errors.
      - **Switched back** (`--wait-copies-only` again, at a stop between
        steps) when D is below 0 by more than 2 standard errors.
      - Otherwise read again by the same rule with the window after grown
        to the first 400 steps after the switch, then to the first 600,
        against the same 200 before; if still within 2 standard errors at
        600, kept and recorded as not resolved.
    - **Kill criteria.** The mode is switched back and the cause found on
      any of:
      - a `LAUNCH_WAIT` whose recorded cause is a fault of the card's in
        this mode (a display reset, a failed leg or launch, a stall). Its
        other causes (a driver update, a killed runner, a restart of the
        machine) follow departure 11's rules: the cause is found and
        recorded, and after a driver update `run_order_tests.py` reads
        PASS before the file is removed;
      - a spill out of the card's memory: the tool's use of the main
        memory the card reads through (Windows' `GPU Process Memory`
        `Shared Usage`, read as pause A's `card_sampler.py` reads it,
        beside the run at Idle priority over the first leg after the
        switch) rising past its first reading after the tool's start. It
        is read before anything else;
      - the steps taken again after the switch's restart
        (`log.retaken.jsonl`) differing from their first takings beyond
        what the card gives between two takings under the old mode
        (departure 12's third criterion).
    - **What stands:** everything else.
