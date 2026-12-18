# Pause C, 2026-12-19: the dq kernel's padded bins and the trunk's float16 copy, read on the card

Registered on `main` before anything here runs:
`docs/large_network_prereg_20261204.md`, the entry of 2026-12-19 "pause
C, two card checks in departure 12's stop" (drafted on 2026-12-18). This file is that entry's
detail, written on the branch `test/pause-c-20261219` before anything
runs. Where the two differ, the entry on `main` stands. The result lands
in this file and in that entry whatever it says.

It reads items R5 and R8 of the audit of 2026-12-18. Neither change
reaches the run until a later pin move, departure 13, and each only if its
check reads it as below.

## Why

Departure 13 may carry two changes to the teaching's step. Each goes in
only after a card check reads it exact:

1. **The dq kernel's distance bins, padded** (`fix/dq-serialized` at
   79c2da0e; its README is `training/metrics/dq_bins_20261218/README.md`
   on that branch). The change itself is `fix/dq-bins-padding`'s
   bf8a1577, which 79c2da0e holds. One declaration: each thread's row of
   bins is 65 floats, not 64, so the lanes that bin into one entry no
   longer share one bank of shared memory. The arithmetic and the order
   of every sum are unchanged, so dq, D and the table's gradient should
   equal the old kernel's to the bit. What 79c2da0e adds is the check's
   safety: every part waits for every launch, and the kernel's indices
   are checked on the host before it is launched.
2. **The trunk's float16 weights read from a copy**
   (`feature/fp16-trunk-weights` at 1b213ef2; its README is
   `training/metrics/fp16_weights_20261218/README.md` on that branch).
   The step's linears read their float16 values from a copy made once
   after each change of the weights, instead of autocast casting 151.0M
   weights in each of a time step's two forwards. On the CPU every
   gradient is autocast's to the bit; the card is read here.

Both checks need the card with the teaching stopped. Departure 12 stops
the teaching anyway, so they ride that stop rather than cost one of their
own.

## The run's session's conditions

The run's session set seven conditions for this pause on 2026-12-18.
Each is met here:

1. Every launch is waited for, and the dq kernel's bounds are checked on
   the host first: "Every launch waits".
2. No call near 2 s, Windows' counters before each part, no start while
   a program of the user's works on the card: "Every launch waits" and
   "Before and after each part".
3. Pause A's kill criteria: "Stops".
4. A fresh process computes on the card after the last part:
   "The card probe".
5. The bound: "The bound".
6. The pinned worktree: "The pinned worktree".
7. The STOP file: "Running it", step 1.

## When and where

- **When:** in departure 12's stop, before the fifth leg's match:
  - after the teaching has stopped at a step's edge on a STOP file in its
    folder whose text begins with `pause C` (a STOP the run writes for a
    fault is never taken for the pause), and its programs have exited;
  - before it is started again on departure 12's pin (b4717c21). The pin
    may be moved while the pause runs: no part of the pause reads the
    pinned worktree.

  The runner refuses to start otherwise.
- **Read only:** the run's folder
  `C:\Users\momom2\wesnoth_runs\large_network\teaching`, the simple loop's
  `C:\Users\momom2\wesnoth_runs\simple_loop` (the stored games), and the
  two checks' worktrees `C:\Users\momom2\wt\dq2` and
  `C:\Users\momom2\wt\fp16`. Nothing is written in the run's folder. The
  checks write their outputs where the runner points them, in its own
  folder, and no bytecode in their worktrees (the runner sets
  `PYTHONDONTWRITEBYTECODE`).
- **Outputs:** `C:\Users\momom2\wesnoth_runs\pause_c_20261219\`, which
  must be absent or empty. A start refused before anything ran is moved
  aside into `refused_<time>\` by the next start.
- **The pause is the session's to run** (the ruling of 2026-12-16, "a
  short registered measurement on the card"), in a stop the run makes
  anyway.

## What runs, in order

The runner is `run_pause_c.py`, run from this worktree with the
repository's CPU venv. In order:

1. **Its clock.** `runner.log`'s line `pause C started at` names three
   times: the time by which `CARD_DONE` must stand (36 minutes from the
   runner's start, its checks included), the time by which `ENDED` must
   stand (2 minutes more), and the time by which `--check-relaunch` must
   have ended (3 minutes more).
2. **The checks before the pause** (`checks.preflight`; "Stops" lists
   them). A refusal ends the pause (exit 2) with nothing on the card.
3. **The user's programs** (below, "Before and after each part"). If the
   card is theirs, or its counters cannot be read, the pause ends at once
   (exit 2) with nothing on the card. Departure 12's move then goes alone,
   and pause C waits for a later stop. The runner never waits for the
   card.
4. **The card probe** (`card_probe.py`), once, before the first check. If
   it does not read right, the pause ends before any check: exit 2, or a
   fault (exit 5) when its end may be the card's ("The card probe").
5. **dq**, cut at 14 minutes, and ended at once if its kernels' tests
   skip for want of the card ("How the runner reads dq's ends").
6. **fp16**, started only with 20 minutes of the pause left and the card
   free of the user's programs. It is cut at what is left of the pause,
   less 1.5 minutes.
7. **`CARD_DONE`**, once no process of the pause is alive. Nothing of the
   pause is on the card from then on.
8. **On the CPU:** one reading of Windows since the pause began,
   `results.json`, `summary.txt` and `ENDED`. About 15 s after
   `CARD_DONE` when Windows answers, and within 2 minutes.

Each check runs as it would by hand, in its own worktree with the ROCm
venv and `HIP_VISIBLE_DEVICES=1`: its own refusals, its own cuts, its own
reads of the user's programs, its own decision. The runner gives each its
registered command (below), with an output folder of its own inside the
runner's.

### Before and after each part

- **The user's programs** (`checks.card_theirs`): Windows' counters, the
  engines' time and the memory held on the card, each query given up past
  20 s (they answered in 1.6 s and 0.1 s on 2026-12-18).
  - An engine at 25% or more, or 3,600 MB held by other programs, is the
    user's: the checks' own level, `OTHERS_MB` of
    `training/metrics/wait_cause_20261216/two_steps_both_ways.py`, which
    both checks read again.
  - **A counter that cannot be read counts as the user's.**
    `scripts/gpu_yield.py` reads one that failed or timed out as no use
    and no memory, which would read as a free card. So a reading with no
    process on the engines, or no adapter in the memory, says the
    counters could not be read, and the card is taken as the user's. A
    reading that answers is never empty on this machine: on 2026-12-18 it
    named 16 processes on the engines and 3 adapters.
  - When the reading says the card is the user's, it is taken once more
    10 s later (a tool that has just ended may not have left the counters
    yet). The second reading decides.
- **At the start:** the user's programs, after the checks before the
  pause.
- **Before the probe:** the minutes left (at least the probe's 2.3 and
  dq's 15.5).
- **Before each check,** in order:
  - the minutes left (dq 15.5, fp16 20), with no query of Windows;
  - the run's folder: the pause's STOP file, no `LAUNCH_WAIT`, no
    `LEG_OPEN`;
  - the processes: no tool of the run alive (below, "What the process
    list matches");
  - Windows: no display reset and no start of the display driver since
    the pause began, and both counts readable;
  - no `ABORT` file in the output folder;
  - the user's programs;
  - the minutes left, again.
- **During each part,** every 2 s (`Pause.poll`):
  - the processes under the runner that were not there as the part
    began (the part's), each recorded with its start time;
  - whether the check's tests have started their pytest;
  - what the part's logs have gained (its console, `dq.log` or
    `fp16.log`, and the `.log` files in its folder):
    - a HIP error's text there ends the part at once, its process tree
      killed, and the pause with a fault;
    - in dq's, its kernels' tests skipped for want of the card
      (`readings.dq_sight`, below in "How the runner reads dq's ends"):
      dq is ended at once, its process tree killed, and its end is NOT
      READ;
  - an `ABORT` file.

  The probe is not watched so: its log is read once it has ended (at
  most 120 s and its kill). And the kernels' tests run with `-q` and
  without `-x`, so a failed test's text, a HIP error's among them,
  reaches `tests.log` only in pytest's report as it ends, after the other
  tests have run.
- **After each part,** whatever ended it:
  - its processes are given 8 s to be gone. One still alive is a fault,
    and `CARD_DONE` is not written. They are each process of the part
    recorded during it that still lives with the same start time, and any
    python process whose command line names the output folder (every
    process of a check carries it there). The second finds a process
    whose parent died, such as an interpreter left behind when its venv's
    launcher was killed;
  - if another part may follow (one is asked, and its minutes are left):
    a settle of 10 s, then the display resets since the part began (a
    count that cannot be read is a fault) and the starts of the display
    driver;
  - if none may: `CARD_DONE`, then Windows since the pause began, read
    once (below);
  - then a HIP error in its console and its logs, and its end
    (`readings.py`).
- **After `CARD_DONE`,** once (`Pause.windows_after`): a settle of 10 s,
  then the display resets and the starts of the display driver since the
  pause began. That covers every part and every gap between them. It is
  given up past 100 s, so that `ENDED` stands within 2 minutes of
  `CARD_DONE` (it answered in 0.3 s on 2026-12-18).
  - A reset, a count of the resets that could not be read or was not read
    in time, or a start of the driver: a fault. An unread count is
    counted as a reset, as each part's own reading counts it.
  - A count of the driver's starts that could not be read goes to
    `NOT_ORDINARY`.

## Every launch waits

**Nothing of pause C runs unserialized.** Every process on the card runs
with `AMD_SERIALIZE_KERNEL=3` and without `AMD_SERIALIZE_COPY`:

- **The probe:** `checks.probe_env` sets `AMD_SERIALIZE_KERNEL=3` and
  drops every `AMD_SERIALIZE_*` and `AMD_LOG*` variable it inherits.
  `card_probe.py` itself refuses the card (exit 2) in any other setting.
- **The checks:** the runner starts each through `run_tool(...,
  serialize=True)` (`scripts/local_machine.py`). Its `tool_env` sets
  `AMD_SERIALIZE_KERNEL=3` and removes `AMD_SERIALIZE_COPY`, whatever the
  runner inherits. Each check starts its own processes the same way:
  - dq at 79c2da0e: its three parts. Before the first, it reads the mode
    each part will get and refuses (exit 2) unless all three wait for
    every launch. The timing's process and the tests' pytest each refuse
    to start in any other mode (their `refused.json`).
  - fp16 at 1b213ef2: its three processes.
- The runner passes `--wait-copies-only` to nothing.

**The dq kernel's indices are checked on the host before it is
launched** (dq's README at 79c2da0e, "The bounds check"):

- `dq_bins.py card` runs `dq_bounds.host_check` (through `host_bounds`,
  called at `dq_bins.py` line 474) before anything is compiled or
  launched. It reads the exact group, shapes and sources the card will
  launch: 8 kernels on 474 launches. One index out of bounds, and
  nothing runs (exit 2). The committed group's reading,
  `step3880/bounds.json`: 474 launches, 1,896 checks, no index out of
  bounds.
- On the card, `dq_bounds.Guard` checks each launch of a dq kernel on its
  own arguments just before it is made, and refuses it otherwise: in the
  timing (`measure`, line 302), in the checked-out backward's self-test
  (`dq_bounds.install`, line 368), and in the kernels' tests
  (`dq_guard_plugin.py`).
- Before the first launch of the timing's dq kernels, it refuses (exit
  2) if a compiled kernel's static shared memory is under what its source
  declares (`lds_short`, line 398).
- What it cannot cover is the compiler's lowering (its README says what
  covers part of that ground).
- The runner reads any of these refusals as NOT RUN: an ordinary end
  with no verdict, and fp16 goes on. That holds only while the statuses
  of dq's parts beside the refusal are a refusal's own ("How the runner
  reads dq's ends", exit 2). The reason is kept in `results.json`
  (`bounds`, and `refused` from each guard's `refused.json`).

**No call near 2 s.** The display resets at 2 s.
- dq's timing makes no launch whose time, extrapolated from the time
  steps before, would pass 100 ms. A launch that takes longer ends the
  timing (exit 3).
- fp16's calls are the teaching's own, less the casts, plus the
  gradient's copy to the host; its copy is made one cast a weight, the
  largest 4,096 x 1,024 (its README).
- The probe's largest call is a 64 x 48 by 48 x 32 product.

## The card probe

`card_probe.py`. A fresh process computes something small on the card,
reads it back once, and compares it bit for bit with exact integer
arithmetic on the CPU.

- **What it computes,** in float32 and in float16: a product of a 64 x 48
  and a 48 x 32 matrix, an elementwise `A * 2 + 1`, and the row sums of
  A. The inputs are made on the device from `torch.arange`: whole numbers
  from 1 to 3 and from 1 to 5. Every value is a whole number under 2,048,
  so both types hold it exactly, in any order of summation. A card that
  computes right gives the CPU's bits; any other answer is a wrong one.
- **How it runs** (`checks.run_probe`): the ROCm venv's interpreter with
  `-I`, from an empty temporary folder, so that no folder of any checkout
  is on its path. It imports the standard library and torch only. Its
  output is appended to its log. It reads right only when it ended 0 and
  its JSON line says every value matched.
- **Past 120 s** its process tree is ended (`checks.end_tree`: terminate,
  5 s, kill, 5 s), with no wait past that. `kill_tree`'s last wait has no
  bound, and a process stuck in the driver may not end. The processes
  that would not end are named in its reading (`survivors`).
- **Its exits:** 0 every value matched; 1 a value differs; 2 it could not
  compute (an error, torch seeing no card, or the waits refused). Its
  line says which.
- **When it runs:**
  - in the runner, once, after the checks before the pause and the
    user's programs, and before the first check (`card_probe.log`). If it
    does not read right, no check runs:
    - **a fault** (exit 5, `FAULT`) when its end may be the card's
      (`watch.probe_fault`): a process of it that would not end
      (`CARD_DONE` is then not written while it lives), a HIP error's text
      in its run's part of its log, no end within 120 s (it may have
      hung), or a status none of its own (not 0, 1 or 2: a crash's);
    - **a stop** (exit 2, `NOT_ORDINARY`) otherwise: a value that
      differs, or an error it named. Either the card did not compute, or
      the probe is broken.

    Windows since the pause began covers the probe: it is read before dq
    when the probe read right (after a settle of 10 s), and after
    `CARD_DONE` when not. A reset or a start of the driver there is a
    fault;
  - in `--check-relaunch`, a fresh process, after the last part
    (`relaunch_probe.log`), once the user's programs are read: it does
    not run on a card that is theirs, or whose counters cannot be read
    (exit 4). With it, a step that fails after the relaunch is the new
    code's and not the pause's (departure 12's first kill criterion).
- The tests run it on the CPU (`--device cpu`), never on the card.

## The checks

### 1. dq: the dq kernel's padded bins (about 5 minutes)

    <ROCm python> training/metrics/dq_bins_20261218/dq_bins.py card --run <the run's folder> --out <out>\dq \
        --group-dir C:\Users\momom2\wt\dq2\training\metrics\dq_bins_20261218\step3880 --cut-min 8

- **Its group** is step 3,880's (chunk 132, group 7: 933 decisions over
  236 time steps), committed with the branch in `step3880/group.npz`.
- **Before the card,** in order: the run stopped (its STOP file, none of
  its tools alive), its files there, its output folder empty, 1b4a86c5's
  template differing from the checked-out one in the bins' declaration
  and comments only, every part waiting for every launch, the bounds
  check on the host, and the user's programs not on the card. Any of
  these refuses (exit 2) before a launch.
- **Three parts, each cut at 8 minutes** (`--cut-min 8`), each waiting
  for every launch:
  1. `same_code.py`, no card (about a minute): the ten kernels without
     the term compile to the instructions they had at 1b4a86c5;
  2. `tests/test_hip_kernels.py` and `tests/test_hip_distance.py` through
     the machine's pytest lock (43 tests in about 20 s), each dq launch
     checked by the guard;
  3. the timing: the dq kernel with the term compiled at rows of 64
     (1b4a86c5), 65 (the branch) and 67 (this program only), their
     resources, the checked-out backward's self-test, then every time
     step of the group at head sizes 64 (16 heads, the teaching's) and 32
     (12 heads). The three kernels' dq, D and table gradient are compared
     bit for bit, and each is timed 5 times.
- **The runner cuts dq at 14 minutes.** Its three cuts add to 24, so the
  runner's bound ends it first if its parts run long together. That is
  read as a fault (it may have hung). Its README expects about 5 minutes,
  under 10.
- **Its exits:** 0 every condition read (the verdict in its
  `result.json` either way); 2 not run, or stopped for the user's
  programs; 3 the launch bound stopped the timing (no verdict, no fault);
  4 the kernels' tests ended with any status but 0 (rejected when they
  failed; the timing not run); 5 a part failed, or a display reset during
  a part on the card. At 79c2da0e it gives 4, never 5, for a failure
  whose log names a HIP error: the runner reads a HIP error's text in
  `tests.log` or the console as a fault itself (the pause's exit 5,
  "Stops"). The runner reads what lies under its 2, 3 and 4 ("How the
  runner reads dq's ends").

### 2. fp16: the trunk's float16 copy (about 12 minutes)

    <ROCm python> training/metrics/fp16_weights_20261218/one_group_both_ways.py --run <the run's folder> \
        --out <out>\fp16 --games-run C:\Users\momom2\wesnoth_runs\simple_loop --rounds 609 1027

- **Its group** is the one the teaching takes next, or the first after it
  in its chunk of at most 200 time steps, from the run's saved state
  (`state.pt`, read in place, never written).
- **Three fresh processes,** every launch waited for, the layers kept
  together as the run keeps them:
  - `paired`, cut at 15 minutes: old (warms the process), new, old, old,
    new; each take's gradient against the first of each way, on the host;
    the loss, the sums and the seconds of each take;
  - `old` and `new`, each cut at 6 minutes: one take each, for what the
    process holds on the card after it (`own_mb`, Windows' counters) and
    torch's peaks.
- **Its time:** 7 takes of at most 88 s each, about 10 minutes at most
  (its README), plus the loading of three processes.
- **The runner cuts it** at what is left of the pause, less 1.5 minutes:
  at least 18.5, since it starts only with 20 left.
- **Its exits:** 0 measured (its decision in its `result.json`); 2 not
  run, or stopped for the user's programs; 5 a tool failed, or a display
  reset or a start of the display driver.

## The bound

From the run's session's "stopped": the pause launched within 4 minutes;
`CARD_DONE` within 36 minutes of the launch; `ENDED` within 2 minutes
more; `--check-relaunch` ended within 3 minutes of `ENDED`. 4 + 36 + 2 + 3
= 45, the run's session's bound. `runner.log`'s line `pause C started at`
names the three times.

The 36 minutes count from the runner's start, its checks included
(`--pause-min`). Each piece, with every query at its timeout:

| Piece | At most | Expected |
|---|---|---|
| The checks before the pause | 10.6 min: 6 git calls of 20 s and 2 runs of `kernel_status.py` of 60 s, each with 4.5 s to end its process tree past that; Windows' last hour (the resets: two queries of 120 s; the driver: one of 120 s) | under 30 s |
| The user's programs at the start | 1.5 min: two readings 10 s apart, each two queries of 20 s | about 2 s |
| The card probe | 2.3 min: 120 s, its two graces of 5 s, a settle of 10 s | about 20 s |
| The reads again before dq | 7.5 min: Windows (6 min), the user's programs (1.5 min) | a few seconds |
| dq | 14 min, its cut. It starts only with 15.5 min left | about 5 min |
| Between dq and fp16 | 13.8 min: dq's processes gone (8 s), a settle of 10 s, dq's reads of Windows (6 min), the reads again before fp16 (6 min), the user's programs (1.5 min) | under a minute |
| fp16 | what is left less 1.5 min. It starts only with 20 min left | about 12 min |
| From `CARD_DONE` to `ENDED` | 2 min: a settle of 10 s, one reading of Windows given up at 100 s, the records | about 15 s |
| `--check-relaunch`, from `ENDED` | 3 min: the user's programs (two queries of 20 s), the probe (120 s and its graces of 5 s), 10 s for the process lists | about 30 s |

- **A call before the pause that does not answer is ended with its
  process tree** (`checks.bounded_run`: terminate, 2 s, kill, 2 s, and
  half a second for its status). The ROCm venv's `python.exe` is a
  launcher whose child runs `kernel_status.py`, and the runner's `git` is
  Git's `cmd\git.exe`, a launcher of the real git (the machine's `PATH`).
  On Windows `subprocess.run`'s timeout ends the launcher alone, then
  reads its pipes with no bound while the child holds them: against a
  child that slept, a timeout of 3 s returned after 40 s (2026-12-18).
- **The 1.5 minutes kept at each cut** hold `run_tool`'s two git calls of
  30 s, made before its cut's clock starts, the kill's two graces of
  10 s after it, the 8 s its processes are given to be gone, and 2 s for
  the process lists. Those two git calls are `scripts/local_machine.py`'s
  (`code_version`, `subprocess.run`), which this branch does not change:
  their 30 s hold while the real git under Git's launcher does not hang.
  A git that hangs there holds the runner past its bound before the part
  starts, with nothing of the pause on the card; no `CARD_DONE` by its
  time is then read as a fault, as below.
- **dq starts only with 15.5 minutes left,** read before any query and
  again after them. When Windows answers, it starts a minute or so after
  the launch. If every query ran to its timeout, the reads before it
  would take 21.9 minutes (the checks 10.6, the user's programs 1.5, the
  probe 2.3, the reads again 7.5). dq then does not start (NOT STARTED,
  exit 2), and `CARD_DONE` follows at once.
- **fp16 fits or does not start.** It needs dq to end with 20 minutes
  left, so within 16 minutes of the runner's start: with dq's usual 5
  minutes, about 6 minutes in. When dq ends with fewer, `CARD_DONE` is
  written as soon as dq's processes are gone, and fp16's minutes are read
  before any query. When it ends with 20 or more, the reads before fp16
  take at most 13.8 minutes, so they end before the bound. With fewer
  than 20 left after them, fp16 does not start (NOT STARTED, an ordinary
  end), and `CARD_DONE` follows at once.
- **A part still alive at its cut** is killed with its whole process tree
  and read as a fault: it may have hung.
- **A process stuck in the driver** may not die when it is killed. Then
  `CARD_DONE` is not written: the runner writes `FAULT` and `ENDED`
  without it. With no `CARD_DONE` by the time in `runner.log`, treat the
  pause as faulted ("Stops").
- **Expected in all:** about 20 minutes from the launch to `ENDED`.

## What decides (each check's own rule, written on its branch before it runs)

### dq (its README, "The decision rule")

Rows of 65 are adopted (`adopt_new`) when all of these hold:

1. the kernels' tests pass, and `same_code.py` reads all ten kernels
   without the term identical;
2. the new kernel's dq, D and table gradient equal the old kernel's to the
   bit at every time step of the group, at both head sizes, and the
   checked-out backward passes its self-test;
3. at 64x16, the new kernel's total over the group is below the old one's
   at each of the 5 repeats.

Exit 4 rejects it (the tests failed). Exit 3 gives no verdict. Rows of
67 may follow as an item of their own only if they are bit-identical and
below rows of 65 at every repeat at 64x16 (`pad3_better_than_new`);
otherwise they are recorded and dropped.

**How the runner reads dq's ends** (`readings.py`, `read_dq`, from
`dq_bins.py` at 79c2da0e). A crash is any status a process dies with
(over 255) and abort()'s 3, which pytest's internal error shares.

- **First, what may be the card's:**
  - **Exit 2,** by the statuses of its parts that its `result.json`
    records. `dq_bins.py` gives 2 whenever a guard's `refused.json`
    stands, before it reads the part's status. So a crash's status beside
    it is a fault (the timing's 3 only with the launch bound's line in
    `card.log`); its tests cut at 8 minutes are read as under exit 4; its
    timing cut at 8 minutes is a fault; and a status none of a refusal's
    or a stop's own is NOT READ (the tests' own: none, 0, 1, 2 or 4; the
    timing's: none, 0 or 2).
  - **Exit 3** without `card.log`'s line "stopped at the launch bound": a
    fault. Its timing's worker ended with abort()'s status.
  - **Exit 4,** which it gives for any status of its tests' but 0: a
    crash's status is a fault. Their 124, their cut at 8 minutes, is a
    fault once their pytest ran, or with no wait for the machine's pytest
    lock: they take about 20 s, so 8 minutes is a hang on the card. That
    their pytest ran is read two ways: the runner saw it (it looks every
    2 s; `pytest_locked.py` starts pytest once it holds the lock), or
    `tests.log` has a line after `pytest_locked.py`'s line of its wait.
    Cut while they waited, with no sight and no output of their pytest,
    is NOT READ: a lock taken in the last seconds, between two looks and
    before pytest printed anything, cannot be told apart from it.
- **Then, whatever its exit:** a test skipped for want of the card ("needs
  a ROCm GPU the HIP kernel serves", or "the digests are of gfx1032's
  code") is NOT READ. On a card the probe has just read right, either is
  anomalous. The first means the kernels' library failed to build or to
  pass its self-test there: `hip_kernels._kernels_for` and
  `hip_distance._built` catch every error, a HIP error among them, and
  log it as a warning, which pytest's capture keeps out of `tests.log`.
  The second means the card did not report gfx1032.
  - **The runner does not wait for dq's end to read this.** Tests that
    all skip end 0, and `dq_bins.py card` then goes on to its timing on
    the card. So the runner reads the skip lines in what `tests.log`
    gains (pytest prints them in its report as it ends) and ends dq at
    once, its process tree killed (`ended_on_sight` in `results.json`).
  - Before its timing's first launch come dq's reading of the display
    resets, `run_tool`'s two git calls, the timing process's start,
    torch's import and the compiling of three layouts. On the CPU on
    2026-12-18 the first two took 0.2 s and 0.06 s, and the CPU venv's
    `import torch` 1.5 s; the ROCm venv's was not timed. The runner looks
    every 2 s, so it ends dq before that first launch in the usual course,
    without a guarantee. `results.json` records whether the timing's
    process had been started (`timing_started`: dq's `run_tool` writes
    `card.log`'s first line before it starts that process).
- **Then its own ends:**
  - **Exit 0:** its verdict, `adopt_new`.
  - **Exit 2:**
    - STOPPED when the user's programs held the card: its `result.json`'s
      "ended" says "the card is the user's", or, with no `result.json`,
      its console says "not started, the card is the user's". The pause
      ends there as an ordinary end, and fp16 does not start.
    - NOT RUN otherwise: a refusal before a launch (the run not stopped,
      a file missing, its folder not empty, the layouts, a part that
      would not wait for every launch, an index out of bounds on the
      host), a refusal on the card before the launch in question (a
      part's `refused.json`), or `same_code.py` with no reading. An
      ordinary end with no verdict, and fp16 runs.
  - **Exit 3:** no verdict, beside its line of the launch bound.
  - **Exit 4:** its tests' 1 with a failure in their summary line is its
    rejection, DO NOT ADOPT. Any other status (pytest's 2 for a
    collection error or an interruption, 4, 5, or 1 with no failure in
    their summary) is none of its ends (NOT READ).
  - **Exit 5:** a fault.
  - **Any other status** (1, for one: an error it did not catch): none
    of its ends (NOT READ).

### fp16 (its README, "The decision rule")

1. **Exact on the card.** The loss and the six sums are the same to the
   bit in all five paired takes. Every parameter the old way repeats to
   the bit is the same to the bit between the ways and within the new way.
   A parameter the old way does not repeat differs by no more float32
   spacings than within the old way. `encoder.end_turn_token` differs by
   no more than 32 spacings or than within the old way, whichever is
   more. If only that token row is past its bar, the reading is open.
2. **Faster.** The new way's mean seconds over its two timed takes is
   below the old way's by more than the two takes of one way differ
   (the larger of the two differences). Slower by as much fails; a gap
   within that is open.

ADOPT where both hold; DO NOT ADOPT where 1 fails or the new way is
slower; OPEN otherwise.

**How the runner reads fp16's ends** (`read_fp16`): 0 with a decision is
that decision; 2 is STOPPED when its console says the user's programs
held the card ("not started, the card is the user's", or "stopped (...)"
from its poll of them), else NOT RUN; 3 or a status over 255 is a fault;
any other status is NOT READ.

## What the session does with each outcome

| Check | Verdict | Then |
|---|---|---|
| dq | ADOPT | rows of 65 may go into departure 13's pin move |
| dq | DO NOT ADOPT (`adopt_new` false, or exit 4 with its tests failed) | it stays out; the reading is recorded with the condition that failed |
| dq | NO VERDICT (exit 3 by its launch bound) | it stays out of departure 13; `dq\card.log` is read before a new run, in a pause of its own |
| dq | NOT RUN (a refusal before a launch) | it stays out of departure 13; its end (`result.json`'s `ended` and `bounds`, a guard's `refused.json`, `dq.log`) is read before a later pause runs it |
| fp16 | ADOPT | the copy may go into departure 13's pin move; `own_mb` and torch's peaks go into departure 13 either way (departure 10's levels are set against what the teaching holds) |
| fp16 | OPEN (the decision) | run once more, in a pause of its own; open twice, it stays out of departure 13 and the cause is read first |
| fp16 | DO NOT ADOPT | it stays out; the parameter and layer that differ (`against_the_first_*`) and the cause are found |
| fp16 | NOT RUN | run in a later pause, once its end (`fp16.log`) is read |
| either | NOT STARTED, or STOPPED for the user's programs | run in a later pause |
| either | NOT READ (an end none of the check's own: for dq, its tests cut while they waited for the lock, a test skipped for want of the card, or a status none of its own) | it stays out of departure 13; its end is read first. No later part of the pause starts on the card. A dq whose tests skipped for want of the card is ended on sight, before its timing's first launch in the usual course (`timing_started` says whether that process had been started). `NOT_ORDINARY` stands, so `LAUNCH_WAIT` goes in first (below) |
| either | a fault, `NOT_ORDINARY`, or `OPEN` left standing | `LAUNCH_WAIT` in the run's folder before the teaching goes on ("Stops") |

Departure 12's relaunch does not wait on the verdicts, only on
`--check-relaunch`. A change that may go into departure 13 still needs its
branch merged and departure 13 written first, with the reading.

## Stops

- **The pause does not start** (exit 2, nothing on the card) when:
  - the STOP file is missing, or does not begin with `pause C`;
  - `LAUNCH_WAIT` or `LEG_OPEN` stands in the run's folder;
  - a tool of the run, or another card job, is alive (below, "What the
    process list matches");
  - Windows logged a display reset or a start of the display driver in
    the last hour, or a count could not be read;
  - `HIP_VISIBLE_DEVICES` is set to anything but 1;
  - the ROCm venv's interpreter or the simple loop's folder is missing;
  - a check's worktree is not at its commit, or has a file changed or
    added (ignored files aside);
  - the Rust wheel the ROCm venv imports does not serve a worktree's code
    (`tools/kernel_status.py`): a part that imports it would fail, and
    the check would read that as a fault;
  - one of these checks itself fails (a git or a Windows query that does
    not answer);
  - a program of the user's works on the card.
- **Before each check** the same markers and processes are read again. A
  change stops the pause (exit 2). A display reset or a start of the
  driver since the pause began is a fault. A count that could not be
  read stops the pause (exit 2).
- **A fault ends the pause at once** (exit 5, `FAULT` in the output
  folder). Nothing more runs on the card. It is any of:
  - a check's exit 5;
  - a display reset since the part began, or a count of them that could
    not be read; a start of the display driver. After `CARD_DONE`, read
    once since the pause began: a reset, a start of the driver, or a
    count of the resets not read within 100 s;
  - a HIP error's text in a part's console or in its logs: torch's text,
    a runtime status's name, or the project's kernels' "returned hipError
    <n>" (`check_hip`). In dq's and fp16's logs it is read every 2 s while
    the check runs, and the check is ended on sight. The probe's log is
    read once the probe has ended. In the kernels' tests, a failure's text
    reaches `tests.log` only as pytest ends ("Before and after each
    part");
  - a check ended by a crash (a status over 255; for fp16, which has no
    exit 3, abort()'s 3 too);
  - a part still alive at its cut (it may have hung);
  - a process of a part still alive 8 s after its end. `CARD_DONE` is
    then not written while one lives;
  - the probe before the checks ending in a way that may be the card's
    ("The card probe");
  - an end of dq's read as a fault ("How the runner reads dq's ends").
- **An end that is none of the check's own** (NOT READ) **stops the
  pause too:** no later part starts on the card (exit 3). dq's kernels'
  tests skipped for want of the card end dq on sight, before its timing
  in the usual course ("How the runner reads dq's ends").
- **`OPEN` stands in the output folder while any part runs on the
  card:** the probe, dq and fp16. It is removed once the runner has read
  the part's end. Left standing with no runner alive, it means a runner
  killed mid-part, or a machine that went down.
- **`NOT_ORDINARY` records every end of a part on the card that is not
  an ordinary one.** Ordinary ends are the check's own as the runner
  reads them (a decision, NO VERDICT, NOT RUN or STOPPED), or the
  runner's stop (ABORT), each with no display reset, no driver start and
  no HIP error. Every other end goes to `NOT_ORDINARY`: NOT READ, a
  fault, an error of the runner's, and the probe before the checks not
  reading right. So does a count of the driver's starts that could not
  be read after `CARD_DONE`.
- **This is the conservative reading.** At c4edab5f these two markers
  stood for dq alone, whose timing then waited at copies only. Now every
  part waits for every launch, so they no longer mark launches that do
  not wait. They mark a part of the pause on the card, whichever it is.
- **Any of `FAULT`, `NOT_ORDINARY` or `OPEN` left standing** means
  `LAUNCH_WAIT` in the run's folder before the teaching goes on
  (`CLAUDE.md`, "The desktop's GPU"), with the text `--check-relaunch`
  prints. The run then goes on serialized until the cause is found and
  recorded.
- **After a fault or a HIP error,** tell the run's session at once. It
  relaunches nothing until the card is shown to compute
  (`--check-relaunch`'s probe). If the card's compute side is down, the
  restart of the machine is the run's session's to order.
- **The user's programs:**
  - at the start, the pause ends at once (exit 2); before dq or fp16, the
    check does not start and the pause ends (exit 2, no fault). There the
    runner's reading (`checks.card_theirs`) takes counters it cannot read
    for the user's programs;
  - during a check, they are the check's own to read: each stops itself
    when they take the card (its exit 2, read as STOPPED), and the pause
    ends there. The checks read them with `scripts/gpu_yield.py`'s own
    samplers (`GpuYield(threshold=25.0, memory_mb=OTHERS_MB)`, at
    `dq_bins.py` line 492 and `one_group_both_ways.py` line 242), which
    read a counter that failed or timed out as no use and no memory: so
    during a check, counters that cannot be read are taken for a free
    card.
- **A file `ABORT` in the output folder** stops the pause: the part
  running is ended (read every 2 s), and nothing more starts.

## The pinned worktree

**No part of the pause reads the pinned worktree**
(`C:\Users\momom2\wesnoth_runs\worktrees\run-20261207`). Checked on
2026-12-18:

- The runner runs from this worktree, dq from `wt\dq2`, fp16 from
  `wt\fp16`, each check with its worktree as its working folder. The
  probe runs from an empty temporary folder with `-I`.
- No code in the three worktrees (`scripts`, `tools`, `wesnoth_ai`,
  `training`, `tests`, `conftest.py`, `pytest.ini`) nor the machine's
  `pytest_locked.py` names that folder. The one match is this branch's
  test, which puts the path in a sleeping process's command line.
- No `PYTHONPATH` is set. Neither venv has an editable install or a
  `.pth` file that points at a checkout. The Rust core is a wheel
  installed in each venv.
- The run's folder is read, not the code that runs it: its
  `config.json` holds no path, and its `state.pt` holds its checkpoint.

So the run's session may move the pin to b4717c21 while the pause runs.

### What the process list matches

`checks.tools_alive` reads the python processes outside the runner's own
tree and its ancestors. It matches a command line that contains one of 22
names (`checks.RUN_TOOLS`): the run's tools, the earlier checks', the two
checks and the card probe.

- git is never a python process, so a git command is never matched.
- A python command in the pinned worktree is matched only if its command
  line names one of them. `tools\kernel_status.py` there is not matched;
  the teaching's runner is (a test with real processes).
- A match before a check stops the pause (exit 2). So while the pause
  runs, start no python command that names one of these tools, such as
  `pytest tests/test_teach_local.py`, or a one-liner with
  `chain_20261207` in it.
- Each check reads its own list as well
  (`two_steps_both_ways.tools_alive`): a python process whose command
  line names `chain_20261207`, `teach_legs_local`, `teach_local`,
  `pg_teach` or `match_local`.
- **The pause's own processes** (`watch.survivors` after each part, and
  `checks.pause_alive` in `--check-relaunch`) are matched by the output
  folder too: any python process whose command line names it, the runner
  aside (in `--check-relaunch`, until `ENDED`). So until `ENDED`, start no
  python process whose command line names the output folder
  (`pause_c_20261219`), such as a one-liner that reads its
  `results.json`: after a part, the runner would count it as a process
  of the pause left alive, a fault. Read the folder's files with a reader
  that is not python.

## What it does not show

- **dq:** the kernel's own time, on seeded random inputs at the group's
  places, with every launch waited for, not its share of a step. Its
  README explains why the waits can only understate the gain. What the
  padding is worth in a step is read from the run's own steps after
  departure 13.
- **fp16:** the gradient and the time with every launch waited for, on
  one group of at most 200 time steps. The time in the run's own mode
  (waits at copies only) is read from the run's first 100 steps after
  the pin move, as departure 11 read its own. The loop's pass (step 7) is
  not read here.
- **Apart, not together:** each check reads its own change against the
  code it was cut from (dq: 1b4a86c5; fp16: d14dfc12), not the two
  together, nor on departure 12's pin.

## Running it

1. **The run's session stops the teaching** for departure 12 with a STOP
   file whose text begins `pause C, 2026-12-19:`. It writes it between
   steps, once it hears that this pause is registered on `main` and this
   branch's CI is green. Then it says "stopped". If a STOP the run wrote
   for a fault stands instead, the pause does not run: that fault comes
   first.
2. **Within 4 minutes of "stopped",** check that no python process with
   `chain_20261207`, `teach_legs_local`, `teach_local` or `pg_teach` in
   its command line lives, and that `LEG_OPEN` is gone (the legs' runner
   removes it at an ordinary end). Hold other sessions' card jobs and
   their pytest runs until `ENDED` (dq's tests take the machine's pytest
   lock), and start no python process that names the output folder ("What
   the process list matches").
3. **Start the runner detached,** from PowerShell in
   `C:\Users\momom2\wt\pausec`:

       powershell -NoProfile -File training\metrics\pause_c_20261219\launch_pause_c.ps1

   It starts `run_pause_c.py` through WMI with `HIP_VISIBLE_DEVICES=1`,
   its console in `C:\Users\momom2\wesnoth_runs\pause_c_20261219.console.log`.
   It refuses while a runner of pause A or C lives. Do not run the runner
   in the foreground of a call that can be cut: a runner killed on
   Windows leaves its check on the card unwatched.
4. **A minute after the launch,** read the console log and `runner.log`:
   - `runner.log`'s line `pause C started at` names the times by which
     `CARD_DONE` and `ENDED` must stand, and the time by which
     `--check-relaunch` must have ended;
   - a line `run_pause_c.py: error:` in the console log means the runner
     refused its arguments before anything ran (exit 2): no `ENDED`
     comes, and nothing was on the card. It refuses an output folder that
     is neither empty nor a refused start's, and one inside a folder the
     pause reads only.
5. **Wait for `CARD_DONE`,** by its time, then `ENDED` by its own (its
   first word is the exit status). An `ENDED` that begins `2 not started`
   means nothing ran on the card, and no `CARD_DONE` comes. An `ENDED`
   with no `CARD_DONE` otherwise is a fault (a process of the pause still
   alive). With neither by the time for `CARD_DONE`: treat the pause as
   faulted, and tell the run's session.
6. **Then, before the STOP file goes,** from the same folder:

       C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe training\metrics\pause_c_20261219\run_pause_c.py --check-relaunch

   - **0:** clear, and the card probe read right. The run's session goes
     on with departure 12's move and relaunch.
   - **4:** something stands first, each line with what to do: a process
     of the run or of the pause alive, the runner still reading the last
     part's end (run it again once `ENDED` stands), the card the user's
     or its counters not read (run it again once it is free; the probe
     was not run), or `OPEN`, `NOT_ORDINARY` or `FAULT`, for which
     `LAUNCH_WAIT` goes in the run's folder with the text it prints.
   - **6:** the card is not shown to compute: the probe did not read
     right, or did not finish. Relaunch nothing. Tell the run's session,
     with the probe's line from `relaunch_probe.log`; the restart of the
     machine is theirs to order. When the probe runs, 6 comes before 4:
     `OPEN`, `NOT_ORDINARY` or `FAULT` standing is listed after it. A
     process of the run or of the pause alive, or a card that is the
     user's or whose counters were not read, gives 4 with no probe run.
7. **Record** the result here ("Result") and in the entry on `main`, with
   `results.json`, `summary.txt` and each check's `result.json` copied
   into `result/`.

- **Parts:** `--parts dq` or `--parts fp16` runs one check alone (a
  second fp16 reading after OPEN, in a pause of its own, would need its
  own registration and STOP text).

## Outputs

All in the output folder:

| File | What |
|---|---|
| `runner.log` | the runner's lines; its line `pause C started at` names the bound's times |
| `preflight.json` | the checks before the pause |
| `card_probe.log`, `relaunch_probe.log` | the card probe's runs: before the checks, and `--check-relaunch`'s |
| `dq.log`, `fp16.log` | each check's console |
| `dq\`, `fp16\` | each check's own output folder: its `result.json`, its logs, and its readings (dq's `bounds.json`, `measured.json`, `same_code.json` and its guards' folders; fp16's `takes.jsonl`) |
| `OPEN` | while a part runs on the card; left standing with no runner alive, an end no runner read |
| `NOT_ORDINARY`, `FAULT` | ends that mean `LAUNCH_WAIT` in the run's folder |
| `CARD_DONE` | nothing of the pause is on the card from here on |
| `results.json` | each part's verdict, its reading, its cut and its end; the probe's reading; Windows since the pause began, read after `CARD_DONE` (`card_since_the_pause_began`); processes of a part left alive (`alive_after_its_end`, `alive_at_the_end`); what the runner saw in a part's logs that ends it on sight (`hip_seen`, `ended_on_sight`), and for dq so ended whether its timing's process had started (`timing_started`) |
| `summary.txt` | the short version, with what the session does next |
| `ENDED` | the exit status and why |

## Exit status

| Status | Meaning |
|---|---|
| 0 | each check asked gave its decision (ADOPT, OPEN or DO NOT ADOPT) |
| 2 | not started (a check before the pause failed, or the card was the user's or its counters could not be read); the probe before the checks did not read right, in a way that is not the card's; or stopped (the user's programs, the pause's length, ABORT, or a change in the run's folder or its processes) |
| 3 | a check gave no decision (`summary.txt` says which and why) |
| 5 | a fault |
| 4 | `--check-relaunch` only: something stands before the teaching may start again, or the card is the user's |
| 6 | `--check-relaunch` only: the card is not shown to compute |

## Files

- `run_pause_c.py`: the runner.
- `watch.py`: what the runner reads of a part while it runs and once it
  has ended: its processes, a HIP error's text in its logs, and whether
  the probe's end may be the card's.
- `readings.py`: how the runner reads each check's end, its verdict by
  its own rule and exits.
- `records.py`: `results.json` and `summary.txt`, with what the session
  does next.
- `checks.py`: a copy of pause A's `checks.py`
  (`training/metrics/pause_a_20261218/checks.py`, on `main` since the
  merge 6233017f, as at 69a9ee73), with pause C's probe, relaunch check
  and reading of the user's programs added, and its git calls and runs of
  `kernel_status.py` ended with their process tree past their timeout
  (`bounded_run`). The functions the two share
  are pause A's byte for byte, but `git`, `preflight` and
  `relaunch_check`; its docstring lists every difference. It is copied
  rather than imported because pause A's functions read its own
  constants (the STOP text's prefix, the tools' names, the runner's
  name).
- `card_probe.py`: the card probe.
- `launch_pause_c.ps1`: pause A's launcher with its names changed; it
  also refuses while a runner of pause A lives.
- `tests/test_pause_c_20261219.py`: on the CPU, the refusals before the
  pause, and the order, the markers, the bound, the reading of the user's
  programs, the processes left alive, and the records, with each check
  replaced by a fake that writes its outputs and exits as told, and the
  probe stood in for. Its harness serves the next file.
- `tests/test_pause_c_ends_20261219.py`: on the CPU, how each part's end
  is read: dq's by its exits, its `result.json` and its logs, dq ended on
  sight of its tests skipped for want of the card, a HIP error's text in
  a check's log, and the probe's ends before the checks.
- `tests/test_pause_c_probe_20261219.py`: on the CPU, the probe itself
  (`--device cpu`, a wrong value, its refusal of the card without the
  waits, a hang, a process that would not end, an end with no reading),
  the checks' calls ended with their process tree, `--check-relaunch`'s
  exits, and what the process list matches, with real processes.

## Result

Run on 2026-12-19, 00:47:43 to 00:56:33, in the stop the run made at
step 4,210 for departure 12's move (the run's session's "stopped" at
00:47:13, the launch at 00:47:42). Its records are in `result/`. Exit 0:
every part gave its decision. No display reset, no driver start, no
fault and no `NOT_ORDINARY`. `--check-relaunch` read 0 at 00:56:44, its
probe right in 2.4 s, and the run's session was told "done".

- **The card probe before the checks:** right in 2.6 s, float32 and
  float16, every element.
- **dq (`fix/dq-serialized` at 79c2da0e): ADOPT,** every condition of its
  rule:
  - the kernels' 43 tests passed in 9 s, none skipped, the lock not
    waited for; `same_code.py` read the 10 kernels without the term
    identical to `--old-ref` 1b4a86c5;
  - dq, D and the table's gradient the same to the bit as the old
    kernel's at every time step at both head sizes, and the checked-out
    backward's self-test passed;
  - the new kernel's time over the old one's, by repeat: 0.939, 0.944,
    0.938, 0.939, 0.938 at 64x16 and 0.897, 0.894, 0.888, 0.895, 0.894
    at 32x12, so below at every repeat;
  - the host check before anything ran: 474 launches, 1,896 checks, 0
    violations; on the card, the guard's 1,418 checks, 0 violations;
  - rows of 67 read faster still. That is a reading, not a verdict: it is
    not adopted, and would need a check of its own.
- **fp16 trunk weights (`feature/fp16-trunk-weights` at 1b213ef2): ADOPT,**
  exact and faster:
  - chunk 143, group 21: 4 game-sides, 507 decisions, 130 time steps;
  - the loss and the six sums the same in all five paired takes, and
    repeated within each way; no parameter that the old way repeats
    differs; `encoder.end_turn_token` is not repeated by either way (16
    float32 spacings by the old way, 32 by the new), within its bar of
    32;
  - seconds a take in the paired process (takes 3 and 4 old, 2 and 5
    new): old 58.16 and 57.94, new 55.98 and 56.16, so 3.4% saved, with
    the takes of one way within 0.22 s;
  - in their own processes, a take each: old 63.14 s, new 60.91 s;
  - the process's own memory: 3,134 MB against 3,423; torch's peak
    allocated 2,485 MB against 2,766.
- **What the verdicts do:** both changes may go into departure 13's pin
  move, each with its branch merged and the departure written first. What
  each gains in the run's own mode (the wait at copies only) is read from
  the run's steps after that move.
