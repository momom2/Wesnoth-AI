# Why launches that do not wait fault the RX 6600: the tests of 2026-12-16

The run sets `AMD_SERIALIZE_KERNEL=3`, so the runtime waits after each
launch, and that wait costs about a fifth of a step. Without it, October's
evaluator faulted the card
(`training/metrics/pg_fp16_20261030/README.md`). These are the three tests
that looked for the cause, with their programs and outputs. The
registration and the results are in
`docs/large_network_prereg_20261204.md` (the entries of 2026-12-16).

## What they found

- **The fault is reproduced on today's programs,** on the teaching's probe
  walk with the larger network.
- **It needs the copies between the host and the card.** With a wait after
  every such copy and after every selection through a mask or an index,
  the walk is clean with nothing else waited for: the own kernels, the
  matrix products, the element-wise operations and the gathers. With the
  copies released too, it faults at once.
- **A copy can land before operations queued ahead of it, and the order
  test shows it on the card** (below). With nothing waiting, a copy of
  2 KB to 64 KB from a pinned tensor dropped at once landed before one
  matrix product queued earlier 60 times of 60, in memory that operation
  still read. That is the form the passes staged their data in. The fix's
  form read right 2,280 times of 2,280.
- **The runtime's source said where to look** (below). The test bears out
  part of that reading and not all of it.
- **One fault took the card's compute side down until a restart.**

## The copy test (00:12 to 00:17)

`async_hazard.py`, run by `run_copy_tests.ps1 -Program async_hazard -Labels
k3,k0,k0c3`: copies,
matrix products as queued work, and comparisons. No kernel reads through
an index, so wrong data would show as a wrong value and not as a fault.

| reading | `k3`: each launch waits | `k0`: nothing waits | `k0c3`: copies wait |
|---|---:|---:|---:|
| copies from a temporary pinned buffer that arrived wrong, of 4,800 | 0 | 0 | 0 |
| events behind queued work that read complete at once, of 200 | 0 | 0 | 0 |
| a pinned block handed out again within a row of six, of 4,000 chances | 3,486 | 1,569 | 3,200 |
| a pinned buffer overwritten after its copy was asked: the later contents arrived, of 800 | 800 | 800 | 0 |
| a source that is not pinned: the contents as asked, of 160 | 160 | 160 | 160 |
| a 10 ms product: the call, then the wait after it (ms) | 11.6, 0.005 | 0.018, 11.7 | 0.033, 11.7 |

Outputs: `copy_test/`.

## The staged walk (00:39 to 00:43)

`fault_stages.py`, run by `run_fault_stages.ps1 -Runs ref,s0,...`: the
teaching's probe walk on its first group (3 game-sides, 489 decisions, 202
time steps), with a wait for the card forced after each operation, except
the families a stage releases. Each run is a fresh process.

| run | released | result | the walk (s) |
|---|---|---|---:|
| `ref` | none: the runtime waits at each launch | clean | 20.0 |
| `s0` | none: a wait after each operation | clean | 23.4 |
| `s0L` | none, with the laws' operations | clean | 23.9 |
| `s1L` | the own kernels | clean | 24.2 |
| `s2L` | and matrix products | clean | 23.8 |
| `s3L` | and the rest | clean | 15.8 |
| `s4L` | and gathers through an index | clean | 14.6 |
| `s5L` | and copies between the host and the card | launch failure, display reset | |

Every clean run read the same loss (1038.501220703125) and the same sum
over the laws (-2698401.1409057435). The fault was reported at the first
wait of a time step (`own_loss.legal_log_probs`, the rows taken from the
actor's logits), as in October. Outputs: `staged_walk/`.

## The runtime's source (read on 2026-12-16; nothing of it was run)

AMD's runtime is public (github.com/ROCm/clr, read at the tag
`rocm-6.4.2`, with the later tags checked for the same logic). The Windows
layer under it, PAL, is closed. What the reading found:

- **A copy of 1 KiB or more runs on a copy engine of its own,** with its
  own queue. A smaller one goes in the kernels' queue
  (`Resource::partialMemCopyTo`, `rocclr/device/pal/palresource.cpp`
  1520-1534; the limit is `GPU_CP_DMA_COPY_SIZE`). With
  `PAL_DISABLE_SDMA=1` every copy goes in the kernels' queue.
- **A wait on the host keeps the two queues in order:** before a copy, for
  the kernels queued; before the kernels are sent, for the copies queued
  (`palvirtual.hpp` 571-593, `palvirtual.cpp` 416-420). Both go by one
  record of what is pending (`VirtualGPU::events_`).
- **An event recorded on the stream clears that record** (`hipEventRecord`:
  `hipamd/src/hip_event.cpp` 235, `rocclr/platform/commandqueue.cpp`
  255-257, `palvirtual.cpp` 3274-3281). After it, a kernel is not made to
  wait for a copy queued before the event, nor a copy for a kernel.
- **A second guard goes by the memory a kernel receives as pointer
  parameters** (`palvirtual.cpp` 3696-3704). torch's kernels receive their
  pointers inside structures, which the runtime does not see. The own
  kernels pass theirs as parameters.
- **A copy from ordinary memory waits:** on Windows the call returns only
  once everything queued before it is done (`hipamd/src/hip_memory.cpp`
  668-672, `palblit.cpp` 2050-2100).
- **An event completes only after the copies queued before it,** so
  torch's reuse of a pinned block is sound, as the copy test measured.
- **The wait after each launch** (`AMD_SERIALIZE_KERNEL=3`) is a full wait
  on the stream before and after the launch; it does not touch copies.
- **The copies' own setting** (`AMD_SERIALIZE_COPY=3`) reaches every read,
  write, copy and fill command, whatever its direction
  (`rocclr/platform/command.hpp`, the constructors of `OneMemoryArgCommand`
  and `TwoMemoryArgsCommand`). It waits for everything queued after the
  command is queued (`command.cpp`, `Command::enqueue`), and before it is
  queued when the runtime has a queue thread (`commandqueue.cpp`,
  `HostQueue::append`), which is the default (`AMD_DIRECT_DISPATCH` is off
  in `rocclr/utils/flags.hpp`). Under direct dispatch only the wait after
  is made. `wesnoth_ai/host_copy.py` waits before and after either way.

torch records an event each time a pinned tensor that a non-waiting copy
read is dropped. The passes' staging dropped its pinned tensor right
after asking for the copy. By this reading the kernels that followed,
torch's gathers through the staged indices among them, were then not made
to wait for the copy: one that runs first reads what the block held
before, and a gather through such values reads far outside its table.

It fits what was measured:

- the wait after each launch protects, since each launch then waits for
  both queues;
- the staged walk is clean while a wait follows each copy;
- the first copy test saw no wrong copy, since it waited before it read;
- the match server keeps its pinned buffers until the forward is queued,
  and records its own events before a batch's copies and after its
  kernels, so no event comes between a copy and the kernels that read it
  (`tools/serve_stage.py`).

One thing does not fit, and is noted before the test runs. By the reading
a copy is not made to wait for kernels queued before an event either. When
the match server's batches overlap, the next batch's copies follow the
batch before's kernels and events, and would usually land in memory that
batch has just freed. No fault and no plainly wrong play has come of it in
hundreds of hours. Something the source that was read does not show may
keep a copy behind the kernels queued before it; the order test has the
case (`late`, the `held` form, with an event).

## The fix, and the test that checks the reading

`wesnoth_ai/host_copy.py` makes the passes' copies to the card: on a ROCm
build the queue is drained, the copy is made with a call that waits, and
the queue is drained again.

`order_test.py`, run by `run_copy_tests.ps1 -Labels k3,k0,k0c3,k0nosdma`,
asks whether a copy is carried out in its turn among the queued
operations, for each form of copy the code has or had and for the fix's,
plain and with an event recorded between the copy and the operation, on
sizes either side of 1 KiB:

- `early`: an operation queued right behind a copy reads the copy's
  destination. Did it read what the copy brought?
- `late`: an operation that reads a block is queued, the block is freed,
  and a copy lands in it. Did the operation read the earlier values?
- `event`: an event behind a pinned copy reads complete. Had the copy been
  made?

No kernel in it reads through an index, so an operation out of its turn
shows as a wrong value and not as a fault. Its registration is in
`docs/large_network_prereg_20261204.md`.

## The order test's result (10:54 to 10:56, after the machine's restart)

Four settings, 18 to 36 s each, no display reset, 20 trials a case.
Outputs: `order_test/`.

| setting | `early`: wrong | `late`: wrong | `event`: complete before its copy |
|---|---:|---:|---:|
| `k3`: each launch waits | 0 of 8,160 | 0 of 4,800 | 0 |
| `k0`: nothing waits | 0 of 8,160 | 109 of 4,800 | 0 |
| `k0c3`: copies wait | 0 of 8,160 | 0 of 4,800 | 0 |
| `k0nosdma`: nothing waits, no copy engine | 0 of 8,160 | 0 of 4,800 | 0 |

All 109 are one case under `k0`: `late`, the copy from a temporary pinned
tensor dropped at once, an event recorded before the copy, torch's
operation as the reader. Wrong readings of 20, by the copy's size and by
what was queued before it:

| queued before the copy | 512 B | 2 KB | 4 KB | 64 KB | 1 MB |
|---|---:|---:|---:|---:|---:|
| nothing | 0 | 0 | 1 | 1 | not read |
| one matrix product (1.2 ms) | 0 | 20 | 20 | 20 | not read |
| 50 small operations | 0 | 14 | 17 | 16 | not read |

At 1 MB the copy never landed in the block the operation read (0 of 20
trials), so that size shows nothing either way.

Against the six predictions registered before the run (`k0`):

| | prediction | wrong | met |
|---|---|---:|---|
| 1 | `early`, 1 KiB and over, an event between, copies not waited for: some wrong | 0 of 960 | no |
| 2 | `late`, 1 KiB and over, an event between, copies not waited for: some wrong | 109 of 900 | yes |
| 3 | under 1 KiB, every form: none wrong | 0 of 3,600 | yes |
| 4 | the pinned and held forms with no event between: none wrong | 0 of 1,680 | yes |
| 5 | the fix's form, every case: none wrong | 0 of 2,280 | yes |
| 6 | `early`, the own kernel as the operation: none wrong | 0 of 4,800 | yes |

By the registration, prediction 2 met with 3, 4 and 5 confirms the
reading and names the cause. What the counts say, part by part:

- **The way is the `late` one.** A copy landed before an operation queued
  ahead of it, in memory that operation still read. With a millisecond of
  work queued first it did so every time.
- **Not the `early` one.** An operation queued behind a copy read what the
  copy brought every time, with or without an event. The reading of the
  source expected wrong values there (prediction 1) and there were none.
  The note of 01:37 thought the `late` way the likelier to fail: it is
  the one that showed.
- **It took three things together:** 1 KiB or more, which is where the
  copy engine starts; an event recorded before the copy; and the
  temporary form, whose pinned tensor is dropped right after the copy is
  asked. The pinned and held forms with the same event before the copy
  read right 420 times of 420 each. So an event before the copy is needed
  and is not enough. Why the kept forms hold was not read further.
- **The passes' staging was that case.** Each staged tensor was a
  temporary pinned tensor dropped at once, and torch records an event at
  each drop, so every staged copy after the first had an event before it.
  A staged block that lands in memory torch has just freed, while a
  gather queued earlier still reads its index there, makes the gather
  read far outside its table. That last step is a reading of how the
  out-of-turn copy becomes the fault: the test shows the copy out of its
  turn, and by design cannot show the fault.
- **The match server's form read right in every case** (`held`, with and
  without an event), which fits its record of hundreds of hours.
- **The copy engine is the cause.** With it off (`PAL_DISABLE_SDMA=1`)
  nothing read wrong, and nothing did with the copies waited for
  (`AMD_SERIALIZE_COPY=3`). Either setting is a second line beside the
  fix in the code.
- **torch's reuse of a pinned block is sound:** no event read complete
  before its copy was made.

## Running them

All need the card's compute side working, the training stopped, and no
program of the user's working on the card. A stage of the walk from `s5L`
on can fault the card, which then needs a restart of the machine.

    powershell -File training\metrics\wait_cause_20261216\run_copy_tests.ps1 -Labels k3,k0,k0c3,k0nosdma
    powershell -File training\metrics\wait_cause_20261216\run_copy_tests.ps1 -Program async_hazard -Labels k3,k0,k0c3
    powershell -File training\metrics\wait_cause_20261216\run_fault_stages.ps1 -Runs ref,s0L,s4L

The outputs go to `%USERPROFILE%\wesnoth_runs\wait_cause_20261216\`.
`read_order_test.py <that folder>\order_test` prints the order test's
outputs against the six predictions registered for them; it was written
before the test ran.

## The teaching without the wait at each launch (departure 11: 17 steps on 2026-12-16, the wait back since)

`two_steps_both_ways.py` is the departure's first check
(`docs/large_network_prereg_20261204.md`): the teaching's next two steps,
taught twice from a copy of its state, with the wait at each launch and
with the wait at each copy only. Each step should read the same. It runs
only once the order test has run and the user has said yes, with the run
stopped:

    set HIP_VISIBLE_DEVICES=1
    .venv\Scripts\python training\metrics\wait_cause_20261216\two_steps_both_ways.py --out <a new folder>

The check was read in the run instead, on the 16 steps after a save,
taken first with the wait and then without. One step's gradient norm
agreed to 10 digits where 12 were registered, so the launches' wait came
back (`LAUNCH_WAIT`). Two measurements followed, both with the wait at
each launch and the run stopped:

- **`same_group_again.py`: one group's gradient, four times in one
  process.** Every element is the same to the bit in the four takes but
  for `encoder.end_turn_token` (1,024 elements): about 30 of its
  elements differ between two takes, by at most 32 float32 spacings. It
  is the one token row that every position of a batch reads, so the card
  adds several gradients into it, in an order that is not fixed. That
  moves a step's gradient norm in its fifteenth digit or beyond.

      <the ROCm venv>\python training\metrics\wait_cause_20261216\same_group_again.py --run <the teaching's folder> --games-run <the simple loop's folder> --rounds 609 1027 --chunk 84 --group 25 --out <a new folder>

- **The 16 steps a third time** (`two_steps_both_ways.py --ways launches
  --state <the kept save> --after-step 2474 --steps 16
  --layers-as-the-run`), on the code of the taking without the wait and
  a quiet card. All 16 read as they did without the wait, the step that
  had differed among them. The first taking had run on the earlier
  staging, in a process hours old, and its odd step ended 88 seconds
  before a program of the user's took the card.

So the two ways of waiting read the same when nothing else differs. A
check of this kind compares takings made on one code, from one save, in
fresh processes, on a quiet card, and allows for the fifteenth digit.

- **On 2026-12-26 for the mode in use since step 5,601** (copies in the
  kernels' queue): steps 9,058 to 9,073 with the wait at each launch
  (`steps_9058_to_9073_launches.json`), then by the run without it. All 16
  agree to the bit, the fifteenth digit included: since 0.60.3 the card adds
  that row's gradients in a fixed order (`../last_bit_20261224/README.md`).

      .venv\Scripts\python training\metrics\large_network_20261204\leg_end.py <the teaching's folder> --against training\metrics\wait_cause_20261216\steps_9058_to_9073_launches.json

## A failed leg that was not the card's fault (2026-12-17)

The teaching then took 593 steps in a row with the wait at each copy
only (2,505 to 3,097). Its tool ended with `hipErrorLaunchFailure` in
step 3,098, and the runner put the launches' wait back. The cause was an
update of the display driver under the run:

| | the card's fault (2026-12-16, 00:43) | the driver's update (2026-12-17, 12:24) |
|---|---|---|
| display resets (System event 4101) | 3 | 0 |
| the display class's events 400 and 410 in `Microsoft-Windows-Kernel-PnP/Configuration` | 0 | 4, over 33 s |
| the card's compute side afterwards | down until the machine restarted | up: a new process computed on it |
| the other programs' memory on the card | not read | lost (2,713 MB to 269) |

`scripts/local_machine.py`'s `display_driver_starts_since` reads the
second row, and `scripts/teach_legs_local.py` runs a part that failed
at such a start again. What lets the launches not wait was read on the
driver before, so after an update the order test is run again, to a
folder of its own:

    powershell -File training\metrics\wait_cause_20261216\run_copy_tests.ps1 -Labels k3,k0,k0c3,k0nosdma -Out <a new folder>

On the driver of 2026-12-17 (`order_test_driver_20261217/`, 14:52 to
14:54) it reads as it did the day before: none wrong under `k3`, `k0c3`
and `k0nosdma`; under `k0`, 120 of 4,800 `late` wrong (109 before), all
in the same case; the fix's form none of 2,280; no display reset.

The legs run with their copies in the kernels' queue
(`--copies-in-queue`) since departure 16 of the larger network's
document (2026-12-21, step 5,601). In that mode the order test after
an update is the extended one, which runs this test and the commands that
mode stops waiting at
(`training/metrics/no_drain_20261219/README.md`, "Running them").
