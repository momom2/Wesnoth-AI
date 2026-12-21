# The copies-in-queue mode (note 3 of the staging study): built; its order test read PASS, its speed check not run

**Built on `exp/no-drain-mode`, off by default; of its two readings only
the order test has run on the card (pause E, PASS).** The mode lets the teaching's legs run with no copy engine and no wait at a
copy or a launch. By the staging study's model, for the code before
note 1 (66 drains a time step), it would take in about half the card's
idle time, about 4.7% of a time step
(`training/metrics/one_copy_staging_20261218/DESIGN.md`, "What else is
within reach", note 3). Note 1 has since removed 14 of those 66 drains,
so 52 remain in the code the speed check's takes run (this branch holds
note 1 since its merge with `main`), and the model has not been run again
for that code. No card reading has measured either figure.

This folder holds the two registered readings the mode needs before a
departure can adopt it, and the departure's draft:
1. the order test, extended to the commands the mode stops waiting at
   (`run_order_tests.py`, `order_test_more.py`, `order_verdict.py`);
2. the speed check, old mode against new on one group of the teaching
   (`speed_check.py`, `speed_rule.py`, `engine_share.py`);
3. the mode's departure, drafted at the end.

The two readings share `check_marks.py`: the processes that must not be
alive when one starts, the run's STOP file they run under, the markers each
keeps while it runs, and the display driver they ran on.

Both readings need the run stopped, each in a pause of its own. The order
test ran in pause E on 2026-12-19 and read PASS
(`training/metrics/pause_e_20261219/result/`); the speed check has not
run. Since 2026-12-19 this branch holds `main` ("Merged with main before
pause F", below). Their registered text below was changed on 2026-12-19, before either
ran, to meet the run session's rulings of that day at 03:10 ("The run
session's rulings for pauses E and F", below); the decision rules (P1 to
P4, the speed rule) did not change.

## The question

In the run's mode (departure 11: `--wait-copies-only`,
`AMD_SERIALIZE_COPY=3`), every memory command drains the card's queue
before and after itself. That includes the 48 fills and 18 card-to-card
copies of each time step, which are kernels in the compute queue and need
no wait for their order (DESIGN.md, "What drains"). Note 1 removed 14 of
the 18 (`training/metrics/exact_copies_20261219/README.md`): departure 14
moved the run to it at step 4,623 (2026-12-19, 13:20), and this branch
holds it since its merge with `main`. On Windows the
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
| the pass's staging (`tools/pg_pass.py`, `stage_step`, and the loader's staged inputs); `tools/pg_game_pass.py:354-356`, `:256`, `:459` | host to card: a step's inputs and actions, its outcomes, weights and logged probabilities; the held memories back; a partial save's sums | 276 KB in a time step's forward, 1.32 MB in its backward (DESIGN.md) | `host_copy.to_device` waits before and after; the command waits too | `to_device` waits before and after |
| `tools/pg_game_pass.py:243`, `_HeldMemories` | card to host: the memories a recomputed time step reads again | hundreds of KB | the command drains first | **`to_host` drains first** (new) |
| `tools/pg_teach.py:529`, `_apply` | card to host: each parameter's mean gradient | up to the largest weight | the command drains first | **`to_host`** (new) |
| `tools/pg_teach.py:340`, `:343` | card to host: the weights of record and the state's other entries, once at a start | the network | the command drains first | **`to_host`** (new) |
| `tools/pg_teach.py:537`, `_apply` | host to card: the new weights | the network | `host_copy.copy_into` waits before and after | `copy_into` waits before and after |
| `tools/pg_game_pass.py:383`, `:386`; `tools/pg_teach.py:270` and `step_readings` | card to host: the loss, the finiteness, the six sums | a scalar each | in the kernels' queue (under 1 KiB) | the same |
| `tools/pg_game_pass.py:441`, `:491` | card to host: the simple loop's whole pass, not the teaching | the gradient | the command drains first | **`to_host`** (new) |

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
  two pass files read nothing to the host but through `to_host`; that
  they, and `tools/pg_ema.py` since the merge with `main`, build no tensor
  from host data straight on the card and copy into none by themselves;
  and that no module but the listed ones makes a pinned or non-waiting
  copy. Three reads elsewhere are outside the teaching's step:
  `wesnoth_ai/pg_loss.py:279` (`compact_laws`, the earlier rounds' tools),
  `wesnoth_ai/packed_trunk.py:711` (the processor's attention, which the
  card's kernels replace), and, since the merge with `main`,
  `tools/pg_ema.py:166` (`_differ`, the EMA reading's check of the card's
  weights at its probes, off unless `--ema-decays` names a decay). That
  one drains the queue itself on any ROCm build before it reads
  (`:163-164`), so it holds in this mode too, and
  `tests/test_host_copy.py`
  (`test_the_emas_check_drains_the_queue_before_it_reads_the_card`)
  pins that drain before its first read in this mode, the run's and
  with nothing set. The kernels' self-tests copy
  and read at a process's first use, before any step.
- **The runner.** `scripts/teach_local.py --copies-in-queue` sets the
  mode before torch loads, and refuses to start (exit 3) unless the
  runtime's settings are exactly the mode's, or if torch's device runtime
  has already started. The settings it reads are those the speed check
  holds a take to (`scripts/local_machine.py`, `RUNTIME_MODE_SETTINGS`):
  the waits, the copy engine, direct dispatch and the runtime's log. `scripts/teach_legs_local.py --copies-in-queue`
  passes the flag to each leg under the `LAUNCH_WAIT` rules of
  `--wait-copies-only`: any end that is not an ordinary one puts the wait
  at each launch back for good. One way of waiting at a time.

## The run session's rulings for pauses E and F (2026-12-19, 03:10)

They bind both readings. As the run session wrote them:

> (a) Condition 1, for pauses E and F, reads: nothing unwaited runs before
> the order test has read PASS on this driver, and any end not ordinary
> means LAUNCH_WAIT. Why it is the run session's to allow and not the
> user's: in the new mode the copies from the host still wait in the code
> (to_device, copy_into) and to_host drains, so neither pause runs the old
> walk's stages from s5L on (host copies unwaited with the copy engine on);
> those stay the user's to allow, and no reading may turn those waits off
> without saying so first. Also: k0 stays the LAST setting of the order
> test, and nothing follows it on the card but the relaunch check's waited
> probe.
>
> (b) The direct LEG_OPEN and LAUNCH_WAIT writes in the run's folder are
> allowed, inside the usual pause runner (STOP "pause E, <date>:", a card
> probe before, CARD_DONE and ENDED, --check-relaunch with a fresh probe).
> Limits: those two files only; LEG_OPEN is written only while the run's
> STOP with the pause's prefix stands and no LEG_OPEN stands already; a
> check removes only the LEG_OPEN it wrote (compare its text); it never
> removes LAUNCH_WAIT or the STOP. --check-relaunch says so when LEG_OPEN
> or LAUNCH_WAIT stands, so the run session knows the relaunch will be
> serialized. A LAUNCH_WAIT written this way is the run session's to
> remove, once its cause is found and recorded.
>
> (c) Two stops, 45 min each from "stopped": pause E is the order test
> alone; pause F (the speed check) is NOT built now. E's result goes to
> the run session before F is scheduled: the verdict, and the copies' own
> time in k0nosdma. The run session's bar for F: PASS, and the 16 MiB copy
> under 200 ms each way in that mode. As written, speed_check.py refuses
> unless the order test read PASS "in this pause" (its end after the run's
> STOP was written); with two stops that must become: PASS on this driver,
> no start of the display driver logged since, no LAUNCH_WAIT.
>
> (d) Pause E at the first stop after departure 13's 100 steps are read
> (2026-12-19, late morning at the earliest); its registration on main and
> its branch's CI green first. No pause while a leg's match plays. A
> fault: the STOP stays, nothing is relaunched until the card computes,
> the restart is the run session's to order.

This branch builds no pause F (its runner and its entry): `speed_check.py`
stands as registered, its gate changed as (c) says.

**What changed here, and why.**
- **k0 last** (a). The order test runs its settings in the order `k3`,
  `k0c3`, `k0nosdma`, `k0` whatever order `--labels` gives, and the
  reduction under the API log (`--log-reduce`) right after `k0nosdma`'s two
  programs, no longer after `k0`'s (`run_order_tests.py`, `parts`). Before,
  it ran last, under `k0nosdma`, after `k0`.
- **The STOP and the run's folder** (b). Both checks take a new required
  `--stop-prefix` ("pause E", "pause F") and start only under a STOP file
  whose text begins with it, no letter or digit right after it ("pause E2"
  is not "pause E"). LEG_OPEN is created, never written over, and
  only under that STOP with none standing; otherwise the check is not
  started (exit 2). A check removes LEG_OPEN only when it holds the text
  the check wrote, and nothing of it removes LAUNCH_WAIT or the STOP file
  (`check_marks.py`). Before, LEG_OPEN went through a temporary file in the
  run's folder and was written over by a rename, and an ordinary end
  removed whatever LEG_OPEN stood.
- **The speed check's gate** (c). "In this pause" is dropped. The check
  starts on an order test that read PASS on this driver: the display
  driver, read from Windows' registry in process, is recorded in the order
  test's verdict.json and compared at the speed check; no start of the
  display driver logged since the order test's end; no LAUNCH_WAIT. It also
  refuses unless the order test's 16 MiB copy under `k0nosdma` took less
  than 200 ms each way, the run session's bar for F (`speed_check.py`,
  `order_test_refusal`).
- **No copy near 2 s** (the run session's conditions for any pause: no
  call near 2 s). The speed case times its sizes smallest first, each
  size's first copy each way a warm-up recorded apart; it skips a size
  whose time, predicted from the slowest copy of the size before it (its
  warm-up included) scaled by size, would pass 200 ms, and cuts a size at
  its first copy past 200 ms, the larger sizes then skipped, recording
  both; each way's time by size and setting goes in verdict.json
  (informative), and so does the 16 MiB copy under `k0nosdma` against F's
  bar. The queued work's matrix (16 MiB) and the sums' matrices (up to 32
  MiB), which `order_test_more.py` copied from the host before any copy
  was timed, are now made on the card (`order_test_more.py`).

**After three reviews, the same morning, before it ran.**
- The STOP's prefix is followed by no letter or digit (`check_marks.py`,
  `stop_refusal`), as pause E's runner reads it: before, "pause E2" would
  have passed for "pause E".
- The order test does not start (exit 2, nothing written) when the
  display driver cannot be read: its PASS could not open pause F.
- The speed case's warm-up copy, and its cut inside a size (above): a slow
  first copy no longer decides F's bar alone, and no size goes on copying
  past 200 ms.
- Both checks print a character their console cannot hold escaped
  (`check_marks.safe_stdout`): redirected to a file, Python wrote in the
  code page with strict errors, so a STOP's text or a process's name
  outside it would have ended an ordinary stop as a crash.
- The speed check's printed `exact:` line has its space back, and an unused
  constant of `run_order_tests.py` is gone.

## The order test, extended (registered 2026-12-19, before it runs; changed the same day before it ran)

`run_order_tests.py` runs, for each of `k3` (each launch waits), `k0c3`
(the run's mode), `k0nosdma` (the new mode) and `k0` (nothing set), in
that order, `k0` last whatever order `--labels` gives, in a fresh process
each:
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
    (informative), smallest first. Each size's first copy each way is a
    warm-up, recorded apart (`first_<way>_ms`); then 20 copies each way,
    their mean and slowest recorded. A size is not timed, and its skip is
    recorded with the time predicted, when the slowest copy of the size
    timed before it, either way and its warm-up included, scaled by size,
    would take more than 200 ms (`SKIP_MS`), and neither is any larger
    size. A size makes no more copies once one of them, the warm-up
    included, takes more than 200 ms: it is recorded cut, with that copy,
    and every larger size is skipped.

With `--log-reduce`, the reduction runs once more under the runtime's API
log, under `k0nosdma`, right after that setting's two programs and before
`k0`'s. `k0`'s two programs are the last processes, and nothing follows
them on the card but the relaunch check's probe, whose launches wait.

No kernel reads through an index, so a command out of its turn shows as a
wrong value, not as a fault. Every operation is short: the longest is one
2,048-square fp16 product, about 1.2 ms. So that no copy comes near the
card's 2 s, the queued work's matrix and the sums' matrices are made on
the card by torch's generator there, so that outside the speed case no copy of
`order_test_more.py` between the host and the card passes 1 MiB (its
`read` case's largest), and the speed case times 16 MiB only under its
skip rule. `order_test.py` copies its queued work's matrix (16 MiB) from
the host once a process, as it did under all four settings on 2026-12-16
and -17 with no display reset. A program is cut at 6 minutes.

**What k0 last means.** `k0` (nothing set) is the one setting with the copy
engine on and nothing waiting, neither a copy nor a launch: there
`order_test.py`'s copies from the host that do not wait (its `pinned`,
`temporary` and `held` forms, 512 B to 1 MiB, between short products) can
overtake kernels queued before them, which P2 reads. It ran under all four
settings on 2026-12-16 and -17 with no display reset. It is not the walk's stage `s5L`
(`training/metrics/wait_cause_20261216/README.md`, "The staged walk"): the
teaching's probe walk on one group with no wait after any operation, its
copies between the host and the card included, which faulted the card.
Neither pause runs that stage or a later one; those stay the user's to
allow (ruling (a)).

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
  made fills of the pass's sizes (32, 96 or 128 B); the copies' own time
  each way by size under each setting, a size not timed recorded as
  skipped (`speed`); and the 16 MiB copy under `k0nosdma` against the run
  session's bar for pause F, 200 ms each way, read on each way's slowest
  copy past the warm-up, the strict reading of the run session's words
  (`bar_for_pause_f`, which gives the means and the warm-up too: not under
  the bar when the size was skipped or cut).

A FAIL ends the mode: it is recorded and not tried again without a cause
found. NOT INFORMATIVE: the mode waits for a run that informs.

`verdict.json` also records the test's start and end (`began`, `ended`)
and the display driver read from Windows' registry before its first
program and after its last (`display_drivers_began`, `display_drivers`):
what the speed check's gate reads.

## The speed check (registered 2026-12-19, before it runs; its gate changed the same day before it ran)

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
  either, and the new mode is faster: the mode's departure below is then
  written.
  **DO NOT ADOPT** when exact is `no`, acts is `no` (its cause is read
  before the mode is tried again), or the new mode is slower by more than
  the spread. **OPEN** otherwise, a spill in an old take only among them
  (recorded; the mode is not used).

Its gate, changed on 2026-12-19 (ruling (c)): it starts on an order test
that read PASS on this driver, in this stop or an earlier one, with no
start of the display driver logged since, no LAUNCH_WAIT, and the 16 MiB
copy under `k0nosdma` under 200 ms each way ("Running them"). Before, it
required an order test that ended after the run's STOP file was written:
with the two readings in two stops, none would.

## Running them

This document is the two readings' registration: it lands on `main` as a
record before either runs, whatever the branch's code becomes (CLAUDE.md,
"`exp/` branches"). Each pause's own entry on `main` (its runner, its
bound and its kill criteria, in pause D's form) is written apart, before
its STOP file.

**Two stops, one reading each** (rulings (c) and (d)). Each is a stop of
its own, held to 45 minutes from the run session's "stopped":
- **pause E, the order test alone,** at the first stop after departure
  13's 100 steps are read, once its entry is on `main` and its branch's CI
  is green, and not while a leg's match plays. About 10 to 15 minutes of
  the card, by estimate. Its result goes to the run session before pause F
  is scheduled: the verdict, and the copies' own time under `k0nosdma`
  (verdict.json's `speed` and `bar_for_pause_f`). It ran on 2026-12-19,
  10:14 to 10:18, and read PASS with the bar met
  (`training/metrics/pause_e_20261219/result/summary.txt`);
- **pause F, the speed check,** was not built when this was written; it
  is since, on `test/pause-f-20261219` ("Merged with main before pause F",
  below). The run session's bar for scheduling it: the order test PASS,
  and the 16 MiB copy under `k0nosdma` under 200 ms each way. About 30
  minutes of the card.

The run's session stops the run with the pause's STOP file, its text
beginning "pause E, <date>:" (then "pause F, <date>:"), and waits for its
tool to end. Then, from a checkout of this branch (not the pinned
worktree), under the ROCm venv, inside the pause's runner (a card probe
before, `CARD_DONE` and `ENDED` after, then `--check-relaunch` with a fresh
probe):

    set HIP_VISIBLE_DEVICES=1
    python training\metrics\no_drain_20261219\run_order_tests.py --run <the teaching's folder> --stop-prefix "pause E" --out <a new folder> --log-reduce
    python training\metrics\no_drain_20261219\speed_check.py --run <the teaching's folder> --stop-prefix "pause F" --games-run <the simple loop's folder> --rounds 609 1027 --order-test <the order test's folder> --out <another new folder>

The order test's own cuts do not bound it within a pause: nine processes,
each cut at 6 minutes, with up to 6 minutes of Windows' readings after
each (the display resets asked twice at 120 s each, the driver's starts
once at 120 s). Pause E's runner bounds it as a whole, and its entry gives
the arithmetic.

Each refuses to start (exit 2) unless the run is stopped under the pause's
own STOP file (it stands and its text begins with `--stop-prefix`, no
letter or digit right after it: a STOP the run wrote for a fault, or
another pause's, is refused) and its tools
are gone (pause A's list of the run's programs, the pauses' runners and
their card probe, note 1's check, and the card checks of this folder:
`check_marks.py`), no `LEG_OPEN` stands in the run's folder, the out
folder is new and lies outside the run's folder and the pinned worktrees,
the card is visible, the display driver can be read from Windows'
registry (the order test: a PASS it could not record the driver of would
not open pause F), and the user's programs do not hold it. Each holds the
machine awake, and each ends (exit 2) if the user's programs take the
card. Their reading is `scripts/gpu_yield.py`'s own, which takes a counter
it cannot read for a free card (it fails open), taken once before the
first process and every 30 s while a process runs, not before each
process: a pause's runner reads the counters failing closed before it
starts a check. `LAUNCH_WAIT` may stand for the order test: after a start
of the display driver it is what is run before the file is removed (a
pause's runner may refuse it: pause E's does).

The speed check also refuses while `LAUNCH_WAIT` stands in the run's
folder, or unless the order test read PASS on this driver (ruling (c)):
- its records read PASS again (`order_verdict.py`), and its `verdict.json`
  reads PASS with its end;
- the display driver now, read from Windows' registry in process
  (`check_marks.display_drivers`), is the one the order test recorded
  before its first program and after its last (one that could not be read
  refuses);
- no start of the display driver has been logged since the order test's
  end (a count that could not be read refuses);
- its 16 MiB copy under `k0nosdma` took less than 200 ms each way, the run
  session's bar for pause F (`bar_for_pause_f`, read on the slowest copy).
An order test of an earlier stop stands: "in this pause" is dropped.

**The run's folder** (ruling (b)). While its processes run, each check
keeps the legs' own `LEG_OPEN` in the run's folder (naming the check and
its out folder) beside `OPEN` in its out folder.
- `LEG_OPEN` is created only while the pause's STOP file stands and no
  `LEG_OPEN` does, and never written over: otherwise the check is not
  started (exit 2, a refusal and not a fault). Before each process the
  check reads both again; with the STOP gone or not the pause's, or
  `LEG_OPEN` not its own, it starts no more (exit 2).
- An ordinary end removes `OPEN`, and `LEG_OPEN` when it holds the text
  the check wrote; another's is left standing, and the check says so. A
  check that was killed, or a machine that went down under it, leaves
  `LEG_OPEN`, which the legs' next start turns into `LAUNCH_WAIT`.
- After each process whose launches did not wait, the check waits 10 s
  and reads the display resets and the starts of the display driver since
  the process began, whatever ended it: a stop for the user's programs is
  read as one only with neither logged, and only before half the
  process's cut.
- `LEG_OPEN` and `LAUNCH_WAIT` are all a check writes in the run's folder,
  and nothing of it removes `LAUNCH_WAIT` or the STOP file
  (`tests/test_no_drain_marks.py` reads the code for it). The pause's
  `--check-relaunch` says when either stands, so the run session knows the
  relaunch will be serialized; a `LAUNCH_WAIT` written this way is the run
  session's to remove, once its cause is found and recorded.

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
   restarts (2026-12-16); the restart is the run session's to order
   (ruling (d)).

**On the CPU** (what the tests run; no card needed):

    python training\metrics\no_drain_20261219\order_test_more.py --label cpu --device cpu --out <file>

## The mode's departure (draft, not in effect)

**2026-12-21: the mode is in the run from step 5,601,** as departure 16
(`docs/large_network_prereg_20261204.md`, item 16, which stands in this
draft's place; its speed line did not fire at step 5,700). The draft
below is kept as it was registered.

To be written into `docs/large_network_prereg_20261204.md` only if the
speed check reads ADOPT. Until then nothing below is in effect. Its number
is the next free one when it is written: departure 13 is the run's move to
9bb85614, and departure 14 (written 2026-12-19, `main` d0fbc866) its move
to 554355c3, note 1 alone; so 15 at the merge with `main` below.

The code it lands on: no part of this draft names 51280120 or b4717c21
(nor any commit) as that code. "What changes" says "a `main` that holds
this branch": since the merge of 2026-12-19, the run's code after
departure 14 (554355c3) with the EMA reading (e3dbff8e, off by default),
plus this branch's `wesnoth_ai/host_copy.py`, its `to_host` reads in the
two pass files and its runner flag, the code the speed check's takes
run.

N. **(date). The teaching's legs run with their copies in the kernels'
    queue (`--copies-in-queue`), in `--wait-copies-only`'s place.**
    - **Why.** The speed check read the new mode (its number) faster on
      one group, with the same gradient to the bit where the card repeats
      itself. In the run's mode every fill and card-to-card copy drains
      the queue, 52 a time step by DESIGN.md's count less note 1's 14
      (48 fills and 4 copies; 66 before note 1), though they need no wait
      for their order.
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
      1. The speed reading of the run's last move before it (departure
         13's, its 100 steps after the move, when this was written; since
         the merge with `main` below, departure 14's) is recorded,
         and the move lies wholly before both of D's windows below: no
         window holds a step of the code before the move, or of any other
         change to the run.
      2. The extended order test reads PASS on the driver in use.
      3. The speed check reads ADOPT.
      4. CI green on the branch merged with `main`.
      5. Whether the user's yes is asked first, as for departure 11, or
         the change is made and said after (the ruling of 2026-12-16), is
         the run session's call when it is written.
      6. Note 1 of the staging study (the card-to-card copies made exact
         without a copy, `fix/exact-no-copies`) was to be weighed again
         only after D is read, so that the two speed readings do not mix.
         It went first instead: pause D read it ADOPT, and departure 14
         moved the run to it at step 4,623. So D's window before holds
         note 1, and item 1 keeps the two readings apart.
    - **The deciding number in the run.** D = 1 − (seconds a decision
      after) / (seconds a decision before), where a step's seconds are
      `log.jsonl`'s `seconds` plus `apply_seconds`, divided by its
      `decisions`. The window before is the 200 steps before the switch,
      all after that move; the window after starts at the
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

## Merged with main before pause F (2026-12-19)

**What was merged, and why.** On 2026-12-19 `main` at e3dbff8e was merged
into this branch (merge commit 7ed78859; a merge, nothing rewritten). The
branch was cut from 63c78b61, which holds neither of the two changes the
run's code holds:
- departure 13 (9bb85614, the run's pin for steps 4,415 to 4,622): the
  packed trunk's linears read their float16 weights from a frozen copy
  (`wesnoth_ai/fp16_weights.py`), and the dq kernel's distance bins are
  padded to rows of 65;
- note 1 (merged into `main` at 065accea): the pass's forms without 14
  card-to-card copies a time step, at three sites
  (`wesnoth_ai/own_loss.py`, `wesnoth_ai/pg_loss.py`,
  `tools/pg_game_pass.py`; `training/metrics/exact_copies_20261219/README.md`).
  Departure 14 moved the run to it, pinned at 554355c3 (which holds
  departure 13 too), from step 4,623 (2026-12-19, 13:20:59 in the
  teaching's `runner.log`).

`main` held a third change, which the run's code does not: the EMA
reading (e3dbff8e), averages of the teaching's weights, off unless
`--ema-decays` names a decay. 554355c3 has no `tools/pg_ema.py`, and the
run's command carries no `--ema-decays`. It came in only because it is in
`main`.

Departures 13 and 14 change the very copies this mode acts on. So a speed
check of 51280120 would not predict the mode's effect on the run, and an
ADOPT read there would need reading again. Pause F's takes therefore run
this branch's head with `main` in it. Pause F, built on
`test/pause-f-20261219` (at 0efaed12) to run `speed_check.py` at 51280120,
was re-pinned to c1744274, the commit that holds this merge, and is
pinned to this branch's last head (the review's fixes below moved it).

**What the merge changed here.**
- `wesnoth_ai/host_copy.py` is the same as at 51280120, and `main` had
  not changed it since 63c78b61, so the forms pause E's order test read
  are this head's. Against `main`, this head's `wesnoth_ai/` differs in
  `host_copy.py` alone.
- One textual conflict, `CLAUDE.md`'s code map: both entries kept (this
  branch's `host_copy.py` line with `to_host`, `main`'s `fp16_weights.py`
  line). The two pass files, `tests/test_host_copy.py` and
  `tests/test_pg_teach.py` merged with both sides' hunks kept. `main` had
  changed nothing under `scripts/`.
- `speed_check.py`, `speed_rule.py`, `check_marks.py`, `engine_share.py`,
  `run_order_tests.py`, `order_test_more.py` and `order_verdict.py` are
  unchanged: nothing of `main` asked for a change. The rule (P1 to P4 and
  `speed_rule.py`) and the speed check's procedure are unchanged.

**What the takes now run.** A take (`speed_check.py`, `worker`, :146)
builds the teaching's own pass, `TeachPass` (`tools/pg_teach.py:234`), on
the network of the teaching's state.pt. It uses the settings of the
teaching's config.json (streams, group decisions, slots, fp16, packed)
and of the run's command (3 replay workers, each time step recomputed,
`recompute_layers_from=0`): `speed_check.py:178-182`. Its layers are kept
together, as the run keeps them while it has room (:199). It takes one
group of at most `MAX_TIME_STEPS` (200) time steps (:112, :191), each
take in a fresh process held to its way's runtime settings exactly
(:148). Under these calls the code is now the run's after departure 14,
with this branch's `host_copy.py` and `to_host` reads:
- `GamePass._step` reads the trunk's float16 weights from the copy
  (`tools/pg_game_pass.py:313-315`);
- `_add_readings` writes the maximum in place (:221-231), with note 1's
  forms in `own_loss.py` and `pg_loss.py`;
- the dq kernel's padded rows (`wesnoth_ai/hip_attention_grad.py`).

What the take imports from `tools/` (`TeachPass`, `card_memory`,
`round_games`, `network_of`, `GamePassConfig`, `LossScale`) reads the same
at 51280120 and at this head; what moved lies beneath it. The take
builds no `Teaching`, so neither `main`'s new constructor arguments
(`ema_decays`, `ema_probe_every`) nor `--ema-*` reach it, and no
`TeachingEMA` exists. Importing `tools/pg_teach.py` loads
`tools/pg_ema.py`'s definitions alone. The run's command carries no
`--ema-decays` either.

**One part of a run's step the takes do not time, in either way.** Since
departure 13, a step's first forward after `_apply`'s writes makes the
float16 copy again. `_apply` calls `weights_changed`
(`tools/pg_teach.py:538`; `wesnoth_ai/model.py:1024`). Then `_weight_copy`
refreshes the copy (`model.py:1251-1263`; `PackedTrunkWeights.refresh`,
`wesnoth_ai/packed_trunk.py:833-844`). That is 8 casts a layer and 4
copies of float32 layer-norm entries between two card tensors, 96 casts and 48
copies over the 12 layers (no final norm). Each copy is a card-to-card
`hipMemcpyAsync` by torch's source as note 1 reads such copies
(`training/metrics/exact_copies_20261219/README.md`); not traced on the
card. A take's timed gradient comes right after its untimed one, with no
write between them (`speed_check.py:218`, `:221`), so it reads the copy
the untimed one made and holds no refresh. The 48 copies wait twice each
in the old way and not at all in the new. So the takes leave out a little
of the new mode's gain, not of its cost.

By pause D's reading of note 1 that part is small. 14 copies a time step
over a group of 167 time steps saved 0.28 s, about 0.12 ms a copy
(`training/metrics/pause_d_20261219/result/summary.txt`; a rough rate,
since that reading's takes of one way spread 0.25 s). At that rate the
48 copies take about 6 ms a step, about 0.01% of a take of 64 s, against
the rule's 2.0% bar. The procedure is not changed for it. D, the
departure's number in the run, reads the run's own steps, refresh
included.

**What the merge made stale here, fixed in place:**
- the title, the opening line and the readings' status: the order test
  ran in pause E and read PASS (`training/metrics/pause_e_20261219/`),
  and the records came in with the merge;
- "The question": note 1 removed 14 of the 18 card-to-card copies a time
  step;
- the guards' table: its line numbers in `tools/pg_game_pass.py` and
  `tools/pg_teach.py`, moved by `main`'s additions;
- "Where the scans stand": `tools/pg_ema.py` joins the scan of
  copies to the card, and its one read from the card (`_differ`, which
  drains the queue itself first) joins the reads outside the step; the
  line numbers in `pg_loss.py` and `packed_trunk.py`;
- "Running them": pause E's result, and pause F built since;
- the departure's draft: its number (15, since departure 14 is note 1's
  move), the drains a time step (52 since note 1, 66 before), item 1
  (departure 14's speed reading, not 13's), item 6 (note 1 went first),
  and a line on the code it lands on. No part of the draft named 51280120
  or b4717c21 as that code; "a `main` that holds this branch" is this
  head's code.

**After review of the merge (2026-12-19), fixed in place:**
- the opening paragraph: the 4.7% is the staging study's figure for the
  code before note 1 (66 drains a time step). Note 1 took 14 of them, 52
  remain in the code the takes run, and the model has not been run again
  for that code;
- the merge's lead-in: the run's code holds two of the three changes
  (departures 13 and 14). Departure 14 moved the run to 554355c3 at step
  4,623 (13:20:59), after this section was first written. The EMA
  reading is `main`'s, off by default and not in the run's pin, and is
  listed apart; "The question" and the draft's item 6 say "moved";
- the EMA's read from the card: a test pins that `_differ` drains the
  queue before its first read on a ROCm build, in this mode, the run's
  and with nothing set ("Where the scans stand"). The read scan's
  docstring counts the three reads outside the step. `tools/pg_ema.py` is
  not changed: its reads do not go through `to_host`, and its
  `fingerprint` reads host tensors with `.numpy()`, which the read scan
  would flag.

## The departure's pin after review (2026-12-19, evening)

The draft of departure 16 (the mode in the run, after departure 15) was
reviewed before it was entered. Two of its kill criteria and conditions
could not be read with what the branch held, and the branch gained both:
- **The driver at each start of the tool.** Pause E's PASS holds for the
  driver it ran on (ruling (c)). The legs' runner read the driver only
  when a part failed at a start of it, so a driver installed while no tool
  ran (while the user's programs held the card, at a stop, across a
  restart of the machine) went unread until the next failure. Under
  `--copies-in-queue` the runner now takes `--order-test` (the chain gives
  pause E's folder) and reads the driver and its starts before each start
  of the tool, against the later of the order test's end and its own last
  reading (`mode_driver.json` in the run's folder). A new driver, or a
  start logged since, writes `LAUNCH_WAIT` naming `run_order_tests.py`,
  and the start runs serialized (`scripts/teach_legs_local.py`, "The
  driver the copies-in-queue mode runs on"). `display_drivers` moved from
  `check_marks.py` to `scripts/local_machine.py`, which both read.
- **The spill reading** (`spill_watch.py`): the teaching tool's shared
  memory on the card, read every 10 minutes at Idle priority from outside
  the run, with a baseline per process (its first reading once the
  process has logged a step) and a spill at two readings in a row past it
  by more than 64 MB. It writes in its own folder only, and names no
  program of the run on its command line.
- **The stop's timing** (`scripts/stop_at_step.py`, outside this folder:
  its programs write nothing in the run's folder but `LEG_OPEN` and
  `LAUNCH_WAIT`'s line, `tests/test_no_drain_marks.py`). The departure's stop falls
  inside a leg, at a step the tool reaches on its own, so its STOP must
  land after one step's row of `log.jsonl` and before the next's: the
  tool reads the file after each step and ends at the one it was taking.
  The program reads `log.jsonl`'s last row every 5 seconds at Idle
  priority and writes the STOP once the asked step's row is there; a row
  seen late is said so (exit 4), and a STOP written by another is left.

## The reading of the driver after the run session's review (2026-12-20)

The run session asked four fixes of the reading before the branch can be
a pin candidate; each is in the branch with its tests
(`tests/test_mode_driver.py`, and the changed driver's test in
`tests/test_teach_legs_local.py`):
1. **No anchor before `LAUNCH_WAIT`.** The reading wrote
   `mode_driver.json` and only then returned, and the runner wrote
   `LAUNCH_WAIT` after: a runner that died between the two left the new
   driver as the anchor with no file, and the next start ran the mode on
   it. A refused reading now writes nothing (`scripts/mode_driver.py`,
   `read`), so no path writes the anchor when `LAUNCH_WAIT` is owed.
2. **The anchor moves only on a clean reading** (the anchor's driver, no
   start since). Every answered reading used to become the anchor, a new
   driver's included. Now a new driver is refused at every start, the
   file removed by hand or not, and this runner's own reading counts only
   when it holds the order test's driver and a time after the test's end
   (one the old code wrote on a new driver is ignored).
3. **The verdict is read from the tracked copy.** The chain named
   `wesnoth_runs\pause_e_20261219\order`; it now names
   `training/metrics/pause_e_20261219/result/order` under its own
   checkout's root (`MODE_ORDER_TEST`), the same content. With fix 2, a
   new driver means serialized legs until an order test's verdict on it
   is tracked at a new pin.
4. **No crash before the leg's `try`.** Any error of the reading (the
   anchor or `LAUNCH_WAIT` that cannot be written, a value no check
   foresaw) runs that start serialized with a warning in `warnings.log`
   and `runner.log`, writes no `LAUNCH_WAIT` of its own, and the leg goes
   on (`scripts/teach_legs_local.py`, `driver_reading`). Every JSON value
   is checked for its type (a bool is not a number, a driver list is a
   non-empty list of objects), so the verdict whose drivers were a number,
   which raised before, is now an order test that does not stand.

A review of the fixes changed three things more:
- **What lifts a refusal.** A start of the display driver logged since
  the anchor, on the same driver, is refused at every later start as a
  new driver is: the anchor keeps its time, so only a verdict that ended
  after that start clears it, and the tracked verdict, though it read
  PASS on that driver, ended before. `LAUNCH_WAIT`'s line said "a
  verdict.json that reads PASS on this driver", which that verdict
  already does; it now asks for one that reads PASS on the driver then
  installed and ended after the last start logged (for the chain, a
  fresh order test tracked at a new pin; `scripts/mode_driver.py`,
  `AGAIN`).
- **A number no float holds** (an integer of 400 digits in either file)
  raised in the type check instead of reading as absent, so a hand-edited
  `mode_driver.json` would have serialized every start for good. It now
  reads as absent.
- **The warning cannot fail.** It is written to the two logs directly and
  printed to stderr with characters the console's encoding lacks escaped,
  since the runner's log printed first and a print can fail on such a
  character. The reading and its warning moved into
  `scripts/mode_driver.py` (`ModeDriver.before_start`), beside the
  reading.
