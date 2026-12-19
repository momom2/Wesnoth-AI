# Pause D, 2026-12-19: note 1's card check in departure 13's stop

Registered on `main` before anything here runs:
`docs/large_network_prereg_20261204.md`, the entry of 2026-12-19 "pause
D, note 1's card check in departure 13's stop" (its draft is
`registration.md` in this folder). This file is that entry's detail,
written on the branch `test/pause-d-20261219` before anything runs. Where
the two differ, the entry on `main` stands. The result lands in this file
and in that entry whatever it says.

## Why

Note 1 of the one-copy-staging study
(`training/metrics/one_copy_staging_20261218/DESIGN.md`, "What else is
within reach") removes 14 card-to-card copies a time step from the
whole-game pass, in three forms (`fix/exact-no-copies` at 409c7857; its
README is `training/metrics/exact_copies_20261219/README.md` on that
branch). Each form is exact by construction, and on the CPU by test. The
card is read by its own check, `one_group_old_new.py`, which needs the
card with the teaching stopped. Departure 13 stops the teaching anyway for
its pin move, so the check rides that stop rather than cost one of its
own.

The check's reading decides nothing about departure 13. A change it reads
exact reaches the run only at a later pin move, through a departure of its
own written before it (its README, "The departure's text").

## The run's session's conditions

The run's session set seven conditions for pause C, and they hold for
this pause too. Each is met here:

1. **Every launch is waited for in every part, nothing unserialized:**
   "Every launch waits".
2. **No call near 2 s; Windows' counters before each part; no start while
   a program of the user's works on the card, the pin move then going
   alone and the pause waiting:** "Every launch waits", "Before and after
   each part", and "What runs, in order", step 3.
3. **Pause A's kill criteria:** "Stops". A display reset or a HIP error
   ends the pause at once, nothing more runs on the card, the run's
   session is told, and it relaunches nothing until the card is shown to
   compute. While note 1's check runs, the runner reads a HIP error's
   text in its logs every 2 s, and Windows' display resets and starts of
   the display driver every 10 s, in its own process; either kills the
   check on sight. Before the check, and once after `CARD_DONE`, Windows
   is read again ("Before and after each part").
4. **A fresh process computes on the card after the last part:** "The
   card probe" and `--check-relaunch` ("Running it", step 6).
5. **The bound,** 45 minutes from "stopped": "The bound". With no word at
   75 minutes, the run's session runs `--check-relaunch` itself and
   follows it ("The bound").
6. **Whether any part reads the pinned worktree** (none does): "The
   pinned worktree".
7. **The STOP file:** "Running it", step 1.

## When and where

- **When:** in departure 13's stop:
  - after the teaching has stopped at a step's edge on a STOP file in its
    folder whose text begins with `pause D` (a STOP the run writes for a
    fault is never taken for the pause), and its programs have exited;
  - before it is started again on departure 13's pin. The pin may be
    moved while the pause runs: no part of the pause reads the pinned
    worktree.

  The runner refuses to start otherwise.
- **Read only:** the run's folder
  `C:\Users\momom2\wesnoth_runs\large_network\teaching` (the check reads
  its `state.pt` and `config.json` in place), the simple loop's
  `C:\Users\momom2\wesnoth_runs\simple_loop` (the stored games), and note
  1's worktree `C:\Users\momom2\wt\note1`. Nothing is written in the
  run's folder. The check writes where the runner points it, in the
  runner's own folder, and no bytecode in its worktree (the runner sets
  `PYTHONDONTWRITEBYTECODE`).
- **Outputs:** `C:\Users\momom2\wesnoth_runs\pause_d_20261219\`, which
  must be absent or empty. A start refused before anything ran is moved
  aside into `refused_<time>\` by the next start.
- **The pause is the session's to run** (the ruling of 2026-12-16, "a
  short registered measurement on the card"), in a stop the run makes
  anyway.

## What runs, in order

The runner is `run_pause_d.py`, run from this worktree
(`C:\Users\momom2\wt\paused`) with the repository's CPU venv. It is pause
C's runner with one part, note 1's check, in place of dq and fp16. In
order:

1. **Its clock.** `runner.log`'s line `pause D started at` names three
   times: the time by which `CARD_DONE` must stand (36 minutes from the
   runner's start, its checks included), the time by which `ENDED` must
   stand (2 minutes more), and the time by which `--check-relaunch` must
   have ended (3 minutes more).
2. **The checks before the pause** (`d_checks.preflight`; "Stops" lists
   them). A refusal ends the pause (exit 2) with nothing on the card.
3. **The user's programs** (below, "Before and after each part"). If the
   card is theirs, or its counters cannot be read, the pause ends at once
   (exit 2) with nothing on the card. Departure 13's move then goes
   alone, and pause D waits for a later stop. The runner never waits for
   the card.
4. **The card probe** (pause C's `card_probe.py`), once, started only with
   32.8 minutes of the pause left (the probe's 2.3 and note 1's 30.5). If
   it does not read right, the pause ends before the check: exit 2, or a
   fault (exit 5) when its end may be the card's ("The card probe").
5. **Note 1's check,** started only with 30.5 minutes left and the card
   free of the user's programs, and cut at 29 minutes ("The bound").
   While it runs, the runner reads its logs for a HIP error and Windows
   for a display reset or a start of the driver, and kills it on sight.
6. **`CARD_DONE`**, once no process of the pause is alive. Nothing of the
   pause is on the card from then on.
7. **On the CPU:** one reading of Windows since the pause began,
   `results.json`, `summary.txt` and `ENDED`. About 15 s after
   `CARD_DONE` when Windows answers, and within 2 minutes.

The check runs as it would by hand, in its own worktree with the ROCm
venv and `HIP_VISIBLE_DEVICES=1`: its own refusals, its own cut, its own
reads of the user's programs, its own decision. The runner gives it its
registered command (below), with an output folder of its own inside the
runner's.

### Before and after each part

As pause C's ("Before and after each part" in
`training/metrics/pause_c_20261219/README.md`), with one check:

- **The user's programs** (`checks.card_theirs`, pause C's function):
  Windows' counters, the engines' time and the memory held on the card,
  each query given up past 20 s.
  - An engine at 25% or more, or 3,600 MB held by other programs, is the
    user's: the checks' own level, `OTHERS_MB` of
    `training/metrics/wait_cause_20261216/two_steps_both_ways.py`, which
    note 1's check reads again (its line 325).
  - **A counter that cannot be read counts as the user's.**
    `scripts/gpu_yield.py` reads one that failed or timed out as no use
    and no memory, which would read as a free card.
  - When the reading says the card is the user's, it is taken once more
    10 s later. The second reading decides.
- **Before the probe:** the minutes left (32.8).
- **Before note 1's check,** in order:
  - the minutes left (30.5), with no query of Windows;
  - the run's folder: the pause's STOP file, no `LAUNCH_WAIT`, no
    `LEG_OPEN`;
  - the processes: no tool of the run alive ("What the process list
    matches");
  - Windows: no display reset and no start of the display driver since
    the pause began, and both counts readable;
  - no `ABORT` file in the output folder;
  - the user's programs;
  - the minutes left, again.
- **While it runs,** every 2 s (`Pause.poll`):
  - the processes under the runner that were not there as it began, each
    recorded with its start time;
  - what its logs have gained (its console `note1.log`, and the `.log`
    files in `note1\`, its `takes.log` among them): a HIP error's text
    there ends the check at once, its process tree killed, and the pause
    with a fault;
  - every 10 s, Windows: the display resets and the starts of the
    display driver since the pause began (`d_checks.card_events_now`).
    They are read in the runner's own process through the event log's
    API, the way the teaching's guard reads its resets before every step
    (`scripts/teach_local.py`, `display_resets`), with its query of the
    resets and `scripts/local_machine.py`'s of the driver's starts. On
    the desktop on 2026-12-19 these readings took 3 to 12 ms and counted
    what the PowerShell readings count. One above 0 ends the check at
    once, its process tree killed, and the pause with a fault. A count
    that cannot be read, or is not read within 5 s, is passed over here:
    the reading after `CARD_DONE` covers the whole pause. No reading
    starts within 10 s (two queries of 5 s) of the check's cut, so none
    can hold the cut back;
  - an `ABORT` file.
- **After it,** whatever ended it:
  - its processes are given 8 s to be gone. One still alive is a fault,
    and `CARD_DONE` is not written. They are each process recorded during
    it that still lives with the same start time, and any python process
    whose command line names the output folder. The check and its worker
    carry the folder in their command lines. Their replay's processes,
    started by spawn, do not; the runner records them as its descendants
    while the check runs;
  - `CARD_DONE`, then Windows since the pause began, read once (below);
  - then a HIP error in its console and its logs, or a HIP error or a
    reset the poll saw; for a stop by `ABORT`, its own `FAULT`, then its
    own `OPEN`; and its end (`d_readings.read_note1`, "How the runner
    reads note 1's ends").
- **After `CARD_DONE`,** once (`Pause.windows_after`): a settle of 10 s,
  then the display resets and the starts of the display driver since the
  pause began, which covers the probe, the check and every gap. It is
  given up past 100 s, so that `ENDED` stands within 2 minutes of
  `CARD_DONE`.
  - A reset, a count of the resets that could not be read or was not read
    in time, or a start of the driver: a fault.
  - A count of the driver's starts that could not be read goes to
    `NOT_ORDINARY`.

## Every launch waits

**Nothing of pause D runs unserialized.** Every process on the card runs
with `AMD_SERIALIZE_KERNEL=3` and without `AMD_SERIALIZE_COPY`:

- **The probe:** pause C's `checks.probe_env` sets
  `AMD_SERIALIZE_KERNEL=3` and drops every `AMD_SERIALIZE_*` and
  `AMD_LOG*` variable it inherits. `card_probe.py` itself refuses the
  card (exit 2) in any other setting.
- **Note 1's check:** the runner starts it through `run_tool(...,
  serialize=True)` (`run_pause_d.py`, `Pause.tool`). `tool_env`
  (`scripts/local_machine.py`, lines 333 to 347) removes
  `AMD_SERIALIZE_KERNEL` and `AMD_SERIALIZE_COPY` and sets
  `AMD_SERIALIZE_KERNEL=3`, whatever the runner inherits. The check
  starts its worker the same way (`run_tool(..., serialize=True)`,
  `one_group_old_new.py` lines 348 and 349 at 409c7857), and the worker
  refuses to go on (exit 2) unless `AMD_SERIALIZE_KERNEL` is 3 before
  torch is loaded (lines 125 to 130). Its worker's command carries no
  `--wait-copies-only` (lines 337 to 341), and the runner passes it to
  nothing. A test runs the check's stand-in with `AMD_SERIALIZE_COPY=3`
  and no `AMD_SERIALIZE_KERNEL` in the runner's environment, and reads
  `AMD_SERIALIZE_KERNEL=3` and no `AMD_SERIALIZE_COPY` in its own.
- **The runner strips `AMD_LOG*`** from its own environment before
  anything starts.

**No call near 2 s.** The display resets at 2 s.
- Note 1's calls are the teaching's own pass, on one group of at most
  200 time steps, with every launch waited for (its README, "What the
  check reads"). Its new forms save the same tensors as the old ones and
  make no larger one (same section).
- The probe's largest call is a 64 x 48 by 48 x 32 product.

**The machine held awake.** The runner and the check each call
`keep_awake` (`scripts/local_machine.py`, lines 74 to 87; the check's at
its line 335). It is `SetThreadExecutionState(ES_CONTINUOUS |
ES_SYSTEM_REQUIRED)`: a request of the calling thread's, which ends with
its process and changes no power setting. Two such requests do not
conflict: the machine stays awake while either lives.

## The card probe

Pause C's `card_probe.py`, run by pause C's `checks.run_probe`, unchanged
(pause C's README, "The card probe"). A fresh process computes a product,
an elementwise map and row sums on the card, in float32 and float16, on
whole numbers each type holds exactly, and compares them bit for bit with
the CPU's. It runs with `-I` from an empty temporary folder (its prefix
is `pause_c_probe_`, pause C's), with every launch waited for, and is
ended with its process tree past 120 s.

- **When it runs:**
  - in the runner, once, before note 1's check (`card_probe.log`). If it
    does not read right, the check does not run:
    - **a fault** (exit 5, `FAULT`) when its end may be the card's: a
      process of it that would not end, a HIP error's text in its log, no
      end within 120 s, or a status none of its own (a crash's);
    - **a stop** (exit 2, `NOT_ORDINARY`) otherwise: a value that
      differs, or an error it named.
  - in `--check-relaunch`, a fresh process after the check
    (`relaunch_probe.log`), once the user's programs are read: it does
    not run on a card that is theirs, or whose counters cannot be read
    (exit 4).
- The tests stand it in for (pause C's tests run it on the CPU).

## Note 1's check (about 10 minutes)

    <ROCm python> training/metrics/exact_copies_20261219/one_group_old_new.py --run C:\Users\momom2\wesnoth_runs\large_network\teaching \
        --out C:\Users\momom2\wesnoth_runs\pause_d_20261219\note1 --games-run C:\Users\momom2\wesnoth_runs\simple_loop --rounds 609 1027

From `C:\Users\momom2\wt\note1` at 409c7857, its working folder. Its
README gives what it reads; in short:

- **Its refusals** (exit 2, before anything on the card): a checkout under
  the pinned root, an output folder in the run's folder or under the
  pinned root, no STOP file or a tool of the run alive (its own process
  list, `two_steps_both_ways.tools_alive`), an output folder that is not
  empty, no GPU picked, or the user's programs on the card (`GpuYield` at
  25% of an engine or 3,600 MB).
- **Then** it holds the machine awake, writes its own `OPEN` in its
  folder, and starts its worker, cut at 15 minutes (`CUT_MIN`, line 84)
  and reading the user's programs every 30 s.
- **The worker** differentiates the group the teaching takes next (or the
  first after it with at most 200 time steps) from the run's saved state,
  five takes in one process: old, new, old, old, new. Each take's
  gradient is compared with the first take of each way, by value and by
  bits.
- **Its ends:** 0 with `result.json` and its decision printed; 2 an
  ordinary end (a refusal, its worker's refusal, the takes stopped for
  the user's programs, takes out of order), its `OPEN` removed; 5 a
  fault, its `FAULT` written in `OPEN`'s place with the text
  `LAUNCH_WAIT` is to take.
- **Expected:** loading, then five takes of at most 88 s: about 10
  minutes.

### How the runner reads note 1's ends

First the ends the runner reads itself (`Pause.tool`), in this order:

| What the runner finds | Verdict | Pause's exit |
|---|---|---|
| a process of it still alive 8 s after its end | FAULT, and no `CARD_DONE` | 5 |
| a display reset or a driver start since the pause began, in the one reading after `CARD_DONE` | FAULT | 5 |
| a HIP error's text in its console or logs, or a HIP error or a reset the poll saw while it ran (it was then killed on sight) | FAULT | 5 |
| `ABORT` read after it wrote its own `FAULT` (in its `OPEN`'s place) and before it exited | FAULT, with its `FAULT`'s text | 5 |
| `ABORT` while its takes ran (its `OPEN` stands) | STOPPED, and `NOT_ORDINARY`: an end of its takes it did not read | 2 |
| `ABORT` before its takes began (no `OPEN` of its own) | STOPPED, ordinary | 2 |
| a status over 255 (a crash) | FAULT | 5 |
| still alive at the runner's cut | FAULT: it may have hung | 5 |

Then its own end (`d_readings.read_note1`), in this order:

| What the runner finds | Verdict | Pause's exit |
|---|---|---|
| its `FAULT`, or its exit 5 | FAULT, with `FAULT`'s text | 5 |
| its `OPEN` still standing after its end (any exit) | FAULT: its takes ended without the check reading their end (its README, "After a fault") | 5 |
| exit 0 with ADOPT, OPEN or DO NOT ADOPT in `result.json` | that decision | 0 |
| exit 2, its console saying "not started, the card is the user's" (line 332) or "stopped (" (line 367) | STOPPED | 2 |
| exit 2 otherwise (a refusal, its worker's refusal, "not read: ...", line 374) | NOT RUN | 3 |
| any other end: exit 0 without a decision, exit 1, 3 or any status none of its own | FAULT: none of its own ends (its README, "After a fault") | 5 |

Every FAULT and every end not read as ordinary goes to `NOT_ORDINARY`;
each verdict's next step is in "What the session does with each
outcome".

## The bound

From the run's session's "stopped":
- the pause launched within 3 minutes;
- 1 minute for the runner's start after the launch (seconds: WMI's
  create, the venv's launcher, the imports, no torch) and for this
  session's noticing `ENDED` (it watches for it every few seconds);
- `CARD_DONE` within 36 minutes of the runner's start;
- `ENDED` within 2 minutes more;
- `--check-relaunch`, started on `ENDED`, ended within 3 minutes.

3 + 1 + 36 + 2 + 3 = 45, the run's session's bound. `runner.log`'s line
`pause D started at` names the three times, from the runner's start.
`test_the_bound_holds_on_every_path` asserts the arithmetic below from the
code's constants, and
`test_note1s_own_timeouts_are_the_codes` reads the timeouts it counts from
the modules note 1's check imports (`scripts/local_machine.py`,
`scripts/gpu_yield.py`, `two_steps_both_ways.py`), which are the same at
409c7857 and here.

The 36 minutes count from the runner's start, its checks included
(`--pause-min`). Each piece, at most with every query answering just short
of its timeout:

| Piece | At most | Expected |
|---|---|---|
| The checks before the pause | 8.3 min: 3 git calls of 20 s and a run of `kernel_status.py` of 60 s, each with 4.5 s to end its process tree past that; Windows' last hour (the resets: two queries of 120 s; the driver: one of 120 s) | under 30 s |
| The user's programs at the start | 1.5 min: two readings 10 s apart, each two queries of 20 s | about 2 s |
| The card probe | 2.3 min: 120 s, its two graces of 5 s, a settle of 10 s | about 15 s |
| The reads again before note 1 | 7.5 min: Windows (6 min), the user's programs (1.5 min) | a few seconds |
| Note 1's check | 29 min, its cut. It starts only with 30.5 min left | about 10 min |
| Kept with note 1's cut | 1.5 min: the runner's `run_tool`'s two git calls of 30 s, made before its cut's clock starts; the kill's two graces of 10 s; 8 s for its processes to be gone; 2 s for the process lists. The poll's readings of Windows add nothing: none starts within their 10 s of the cut | about 10 s |
| From `CARD_DONE` to `ENDED` | 2 min: a settle of 10 s, one reading of Windows given up at 100 s, the records | about 15 s |
| `--check-relaunch`, from `ENDED` | 3 min: the user's programs (two queries of 20 s), the probe (120 s and its graces of 5 s), 10 s for the process lists | about 30 s |

- **Note 1's cut, 29 minutes, lies past the check's own latest end,** so
  that the check reads its own end, its own cut's included. Every query
  of its own at its timeout, from its start (`NOTE1_OWN_S`):
  - its run's processes: `two_steps_both_ways.tools_alive`'s one query,
    120 s;
  - the user's programs before its takes: `GpuYield`'s two samplers, 60 s
    each (`gpu_yield`'s defaults), 120 s;
  - its `run_tool`'s two git calls of 30 s (`code_version`), before its
    cut's clock starts, 60 s;
  - its takes' cut, 15 minutes, 900 s;
  - a poll of the user's programs begun just short of that cut
    (`run_tool` asks its poll whenever it is short of the cut and cuts
    once it has answered), its two samplers again, 120 s;
  - its kill's two graces of 10 s, 20 s;
  - the display resets after its takes, two queries of 120 s, 240 s;
  - the display driver's starts, one query of 120 s, 120 s;
  - and 40 s for its interpreter's start, its imports (no torch: torch
    loads in its worker, inside the cut) and its records.

  That is 1,700 + 40 = 1,740 s, 29 minutes. The runner's cut catches a
  check whose own process hangs (`kill_tree`'s last wait has no bound,
  against a worker stuck in the driver).
- **Note 1 starts only with 30.5 minutes left** (its cut and the 1.5
  minutes kept after it), read before any query and again after them.
  So `CARD_DONE` stands within 36 minutes of the runner's start on every
  path that writes it.
- **When Windows answers,** the checks, the user's programs, the probe and
  the reads again take about a minute, and note 1 starts with about 35
  minutes left. If every query answered just short of its timeout, the
  checks and the user's programs alone would take 9.8 minutes, leaving
  26.2: under the probe's and note 1's 32.8, so the probe does not run
  either, and `CARD_DONE` follows at once (`2 stopped: not started`).
  Were the probe run then, the reads before note 1 would bring the total
  to 19.6 minutes, leaving 16.4 of the 30.5 it needs. A query that does
  not answer by its timeout refuses the start there: a git call,
  `kernel_status.py` or a query of Windows' logs refuses at the checks
  before the pause, and the card's counters, read failing closed, read as
  the user's. Either way the pause ends `2 not started`, with nothing on
  the card and no `CARD_DONE`.
- **A call before the pause that does not answer is ended with its
  process tree** (pause C's `checks.bounded_run`; pause C's README, "The
  bound", says why Git's and the venv's launchers need it).
- **The runner's own `run_tool` git calls** (`scripts/local_machine.py`,
  `code_version`, unchanged here) hold their 30 s only while the real git
  under Git's launcher does not hang. A git that hangs there holds the
  runner before the check starts, with nothing of the pause on the card;
  no `CARD_DONE` by its time is then read as a fault, as below.
- **A process stuck in the driver** may not die when it is killed. Then
  `CARD_DONE` is not written: the runner writes `FAULT` and `ENDED`
  without it. With no `CARD_DONE` by the time in `runner.log`, treat the
  pause as faulted ("Stops"), unless `ENDED` begins `2 not started`:
  nothing ran on the card, and no `CARD_DONE` comes.
- **At 75 minutes from "stopped" with no word,** the run's session does
  not relaunch on the process list alone. If a program of the pause is
  alive (a python process whose command line names `run_pause_d`,
  `one_group_old_new`, `card_probe` or `pause_d_20261219`), it messages
  this session and waits. Otherwise it runs, from
  `C:\Users\momom2\wt\paused`,

      C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe training\metrics\pause_d_20261219\run_pause_d.py --check-relaunch

  and follows its exit:
  - **0:** relaunch;
  - **4** for a marker (`OPEN`, `NOT_ORDINARY` or `FAULT`, the pause's or
    note 1's own, or the runner's end with no `ENDED`, or `ENDED` without
    `CARD_DONE` where the start was not refused): write `LAUNCH_WAIT` in
    the run's folder with the text it prints, run it again, and relaunch
    on 0;
  - **4** for a process alive or the user's card: wait, and run it again;
  - **6:** relaunch nothing (the card is not shown to compute); the STOP
    stays, and a restart is the run's session's to order.

  `--check-relaunch` reads every marker the pause leaves, its own end
  included, so a session that went silent cannot leave a fault unread.
- **Expected in all:** about 10 minutes of the card, about 12 from the
  launch to `ENDED`.

## What decides (note 1's own rule, written on its branch before it runs)

Its README, "The decision rule", at 409c7857. The program prints `ADOPT`,
`OPEN` or `DO NOT ADOPT`, and `result.json` holds `decision` with every
reading and every take.

1. **Exact on the card.** "Differs" means in any bit, a zero's sign
   included; its size is the largest difference in float32 spacings.
   - The loss and the six sums are the same to the bit in all five takes.
     If not: not exact.
   - A parameter the old way repeats to the bit (takes 3 and 4 the same
     as take 1) differs in none of the seven comparisons (takes 2 to 5
     against take 1, takes 3 to 5 against take 2). If one does: not
     exact.
   - A parameter the old way does not repeat, and
     `encoder.end_turn_token`, are weighed like against like: the new
     way's takes 2 and 5 against take 1, against the old way's takes 3
     and 4. The new way's widest is to be no wider than the old way's,
     and for `encoder.end_turn_token` no wider than 32 spacings or the
     old way's, whichever is more. Past that, exactness is open, not
     failed.
2. **Faster.** The new way's mean seconds over its two timed takes is
   below the old way's over its two by more than the two takes of one
   way differ (the larger of the two differences).

**ADOPT** where 1 holds and the new way is faster. **DO NOT ADOPT** where
1 fails. **OPEN** otherwise: exactness open, the speed not resolved, or
slower.

**The expected reading is OPEN, exact with the speed not resolved.** Here
every launch waits, and a card-to-card copy does not, so the copies
removed are among the cheap commands, and the new way adds three
launches a time step. The study's gain is one of the run's mode (the
wait at copies only), read after a pin move by the departure's own rule.

## What the session does with each outcome

| Verdict | Then |
|---|---|
| ADOPT | the change may go into a later pin move, with its branch merged and its departure written first |
| OPEN, exact, the speed not resolved (expected) | the same: exact on the card and not measurably slower with every launch waited for; its speed is read in the run's mode after the move, by its departure's rule |
| OPEN, exactness open | run once more, in a pause of its own; open twice, it stays out and the parameters past the old way's spread are looked into first |
| OPEN, slower by more than the takes' spread | not moved in on it: the cause is read first |
| DO NOT ADOPT | it stays out; the parameter and the layer that differ (`against_the_first_*`) and the cause are found |
| NOT RUN | run in a later pause, once its end (`note1.log`, `note1\takes.log`) is read |
| NOT STARTED, or STOPPED for the user's programs or by `ABORT` | run in a later pause |
| FAULT, `NOT_ORDINARY`, `OPEN` left standing, or note 1's own `OPEN` or `FAULT` left standing | `LAUNCH_WAIT` in the run's folder before the teaching goes on ("Stops"); the check's reading is lost, and the change stays out until it runs again, in a pause of its own |

Departure 13's relaunch does not wait on the verdict, only on
`--check-relaunch`.

## Stops

- **The pause does not start** (exit 2, nothing on the card) when:
  - the STOP file is missing, or does not begin with `pause D` (pause C's
    STOP is refused too);
  - `LAUNCH_WAIT` or `LEG_OPEN` stands in the run's folder;
  - a tool of the run, or another card job, is alive ("What the process
    list matches");
  - Windows logged a display reset or a start of the display driver in
    the last hour, or a count could not be read;
  - `HIP_VISIBLE_DEVICES` is set to anything but 1;
  - the ROCm venv's interpreter or the simple loop's folder is missing;
  - note 1's worktree is not at 409c7857, or has a file changed or added
    (ignored files aside);
  - the Rust wheel the ROCm venv imports does not serve note 1's worktree
    (`tools/kernel_status.py`): its worker would fail, and the check would
    read that as a fault;
  - one of these checks itself fails (a git or a Windows query that does
    not answer);
  - a program of the user's works on the card.
- **Before note 1's check** the same markers and processes are read
  again. A change stops the pause (exit 2). A display reset or a start of
  the driver since the pause began is a fault. A count that could not be
  read stops the pause (exit 2).
- **A fault ends the pause at once** (exit 5, `FAULT` in the output
  folder). Nothing more runs on the card. It is any of:
  - a display reset or a start of the display driver since the pause
    began, read:
    - before the check. There a count that cannot be read stops the pause
      (exit 2, no fault), and the reading after `CARD_DONE` covers it
      again;
    - while the check runs, every 10 s in the runner's process, the check
      ended on sight. There a count that cannot be read, or is not read
      within 5 s, is passed over, the reading after `CARD_DONE` covering
      it;
    - in the one reading after `CARD_DONE`. There a count of the resets
      that cannot be read, or is not read within 100 s, counts as one;
  - a HIP error's text in the check's console or in its logs, read every
    2 s while it runs, the check ended on sight; in the probe's log, read
    once the probe has ended;
  - a crash's status;
  - the check still alive at its cut (it may have hung);
  - a process of the check still alive 8 s after its end. `CARD_DONE` is
    then not written while one lives;
  - the probe's end that may be the card's ("The card probe");
  - an end of the check's read as FAULT ("How the runner reads note 1's
    ends"): its exit 5 or its `FAULT` (also when `ABORT` stopped it after
    it wrote its `FAULT`), its `OPEN` left standing after its end, or an
    end none of its own.
- **`OPEN` stands in the output folder while a part runs on the card:**
  the probe and the check. It is removed once the runner has read the
  part's end. Left standing with no runner alive, it means a runner
  killed mid-part, or a machine that went down. Note 1's check keeps its
  own `OPEN` in `note1\` while its takes run.
- **`NOT_ORDINARY` records every end of a part on the card that is not an
  ordinary one.** Ordinary ends are the check's own as the runner reads
  them (a decision, NOT RUN or STOPPED), or the runner's stop (`ABORT`)
  before its takes began, each with no display reset, no driver start and
  no HIP error. Every other end goes to `NOT_ORDINARY`: a fault, an error
  of the runner's, `ABORT` while its takes ran, and the probe not reading
  right. So does a count of the driver's starts that could not be read
  after `CARD_DONE`.
- **Any of `FAULT`, `NOT_ORDINARY` or `OPEN` left standing in the output
  folder, note 1's own `FAULT` or `OPEN` left standing in `note1\`, or a
  runner that started (its `runner.log`) and is gone with no `ENDED`, or
  with `ENDED` but no `CARD_DONE` where the start was not refused,**
  means `LAUNCH_WAIT` in the run's folder before the teaching goes on
  (`CLAUDE.md`, "The desktop's GPU"), with the text `--check-relaunch`
  prints. The pause never writes in the run's folder: the session that
  runs it writes the file. The run then goes on serialized until the
  cause is found and recorded.
- **After a fault or a HIP error,** tell the run's session at once. It
  relaunches nothing until the card is shown to compute
  (`--check-relaunch`'s probe). If the card's compute side is down, the
  restart of the machine is the run's session's to order. The STOP file
  stays standing (note 1's README, "After a fault").
- **The user's programs:**
  - at the start, the pause ends at once (exit 2); before the check, it
    does not start and the pause ends (exit 2, no fault). There the
    runner's reading takes counters it cannot read for the user's;
  - during the check, they are its own to read: it stops its takes when
    they take the card (its exit 2, read as STOPPED), and the pause ends
    there. Its reading, `scripts/gpu_yield.py`'s own, takes a counter it
    cannot read for a free card.
- **A file `ABORT` in the output folder** stops the pause: the check is
  ended (read every 2 s), and nothing more starts.

## The pinned worktree

**No part of the pause reads the pinned worktree**
(`C:\Users\momom2\wesnoth_runs\worktrees\run-20261207`). Checked on
2026-12-19:

- The runner runs from this worktree, note 1's check from `wt\note1` with
  that worktree as its working folder. The probe runs from an empty
  temporary folder with `-I`.
- No Python code in note 1's worktree or in this one (`scripts`, `tools`,
  `wesnoth_ai`, `training`, `tests`, `conftest.py`, `pytest.ini`) names
  that folder or its parent but:
  - the check's `PINNED_ROOT` (`one_group_old_new.py` line 89), which it
    reads to refuse a checkout or an output folder under it;
  - pause A's `run_pause_a.py` (line 84), which pause D does not run;
  - two tests, each of which puts the path in a sleeping process's
    command line: pause C's
    `test_commands_in_the_pinned_worktree_do_not_stop_the_pause`
    (`tests/test_pause_c_probe_20261219.py` line 291) and this branch's
    `test_the_process_list_matches_pause_d_s_names`
    (`tests/test_pause_d_relaunch_20261219.py`).

  Records name it too (pause A's `result/results.json`), and are read by
  nothing of the pause.
- No `PYTHONPATH` is set. Neither venv has an editable install, nor a
  `.pth` file but `distutils-precedence.pth`. The Rust core is a wheel
  installed in each venv.
- The run's folder is read, not the code that runs it.

So the run's session may move the pin while the pause runs. It installs
nothing into either venv until `ENDED`: the check imports torch and the
Rust wheel from the ROCm venv, which the checks before the pause read
once. Departure 13 needs no new wheel: nothing under `rust/` changed
from b4717c21 to 9bb85614, and `__phase__` is 44 at both and at
409c7857.

### What the process list matches

`d_checks.tools_alive` reads the python processes outside the runner's
own tree and its ancestors. It matches a command line that contains one
of 25 names (`d_checks.RUN_TOOLS`): pause C's 22 (the run's tools, the
earlier checks', the card probe), and pause C's runner, pause D's runner
and note 1's check (`one_group_old_new`).

- git is never a python process, so a git command is never matched.
- A match before the check stops the pause (exit 2). So while the pause
  runs, start no python command that names one of these tools, such as
  `pytest tests/test_teach_local.py`, a one-liner with `chain_20261207` in
  it, or a pytest of note 1's check's tests. In pause C, two such pytest
  runs of this session's own agents breached the hold (the result of
  2026-12-19 in the prereg): hold every pytest of other sessions until
  the teaching has started again, not only until `ENDED`.
- **Note 1's check reads its own list** (`two_steps_both_ways.tools_alive`,
  at its start): a python process whose command line names
  `chain_20261207`, `teach_legs_local`, `teach_local`, `pg_teach` or
  `match_local`. No command line of the pause names one
  (`test_no_command_line_of_the_pause_names_a_tool_of_the_run`).
- **The pause's own processes** (`watch.survivors` after the check, and
  `d_checks.pause_alive` in `--check-relaunch`) are matched by the output
  folder too: any python process whose command line names it, the runner
  aside (in `--check-relaunch`, until `ENDED`). The check and its worker
  name it; their replay's processes (`tools/pg_positions.py`, started by
  spawn) do not. The runner records those as its descendants while the
  check runs (`watch.survivors` reads them), but `--check-relaunch`, run
  after the runner, would not see one left alive (a CPU process). So until
  `ENDED`, start no python process whose command line names
  `pause_d_20261219`. Read the folder's files with a reader that is not
  python.

## What it does not show

- **The gradient and the time with every launch waited for,** on one
  group of at most 200 time steps, not the run's mode (the wait at copies
  only), where the study puts the gain. That is read after a pin move,
  by the departure's own rule.
- **Against the code it was cut from.** Note 1's branch holds departure
  12's pin (b4717c21) and branches from `main` at 63c78b61. It does not
  hold the dq kernel's rows of 65 nor the trunk's float16 copy, which
  pause C read ADOPT and `main` holds since ab1db0d9 and 9bb85614. So it
  reads its three forms against departure 12's code, not on departure
  13's pin.
- **The loop's pass** (step 7) is not read here, only the teaching's.

## Running it

1. **The run's session stops the teaching** for departure 13 with a STOP
   file whose text begins `pause D, 2026-12-19:`. It writes it between
   steps, once it hears that this pause is registered on `main` and this
   branch's CI is green. Then it says "stopped". If a STOP the run wrote
   for a fault stands instead, the pause does not run: that fault comes
   first.
2. **Within 3 minutes of "stopped",** check that no python process with
   `chain_20261207`, `teach_legs_local`, `teach_local` or `pg_teach` in
   its command line lives, and that `LEG_OPEN` is gone, then launch (step
   3). Hold other sessions' card jobs and their pytest runs until the
   teaching has started again, and start no python process that names
   one of the 25 names of "What the process list matches" or the output
   folder.
3. **Start the runner detached,** from PowerShell in
   `C:\Users\momom2\wt\paused`:

       powershell -NoProfile -File training\metrics\pause_d_20261219\launch_pause_d.ps1

   It starts `run_pause_d.py` through WMI with `HIP_VISIBLE_DEVICES=1`,
   its console in `C:\Users\momom2\wesnoth_runs\pause_d_20261219.console.log`.
   It refuses while a runner of pause A, C or D lives. Do not run the
   runner in the foreground of a call that can be cut: a runner killed on
   Windows leaves the check on the card unwatched.
4. **A minute after the launch,** read the console log and `runner.log`:
   - `runner.log`'s line `pause D started at` names the times by which
     `CARD_DONE` and `ENDED` must stand, and the time by which
     `--check-relaunch` must have ended;
   - a line `run_pause_d.py: error:` in the console log means the runner
     refused its arguments before anything ran (exit 2): no `ENDED`
     comes, and nothing was on the card. It refuses an output folder that
     is neither empty nor a refused start's, and one inside a folder the
     pause reads only.
5. **Wait for `CARD_DONE`,** by its time, then `ENDED` by its own (its
   first word is the exit status: 0 a decision; 2 not started, the probe
   not read right, or stopped; 3 NOT RUN, or the runner's own error,
   whose text says "the runner failed"; 5 a fault). Watch for `ENDED`
   every few seconds, so that `--check-relaunch` starts on it. An `ENDED`
   that begins `2 not started` means nothing ran on the card, and no
   `CARD_DONE` comes. An `ENDED` with no `CARD_DONE` otherwise is a fault
   (a process of the pause still alive). With neither by the time for
   `CARD_DONE`: treat the pause as faulted, and tell the run's session.
6. **Then, before the STOP file goes,** from the same folder:

       C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe training\metrics\pause_d_20261219\run_pause_d.py --check-relaunch

   - **0:** clear, and the card probe read right. The run's session goes
     on with departure 13's relaunch. After an `ENDED` that begins `2 not
     started`, with nothing standing and nothing alive, it is 0 without a
     probe: nothing of the pause reached the card.
   - **4:** something stands first, each line with what to do: a process
     of the run or of the pause alive, the runner still reading the
     check's end (run it again once `ENDED` stands), the card the user's
     or its counters not read (run it again once it is free; the probe
     was not run), or a marker, for which `LAUNCH_WAIT` goes in the run's
     folder with the text it prints: `OPEN`, `NOT_ORDINARY` or `FAULT`,
     the pause's or note 1's own, or the runner's end unread (its
     `runner.log` with no `ENDED` and no runner alive, or `ENDED` without
     `CARD_DONE` where the start was not refused).
   - **6:** the card is not shown to compute: the probe did not read
     right, or did not finish. Relaunch nothing. Tell the run's session,
     with the probe's line from `relaunch_probe.log`; the restart of the
     machine is theirs to order. When the probe runs, 6 comes before 4.
7. **Record** the result here ("Result") and in the entry on `main`, with
   `results.json`, `summary.txt` and note 1's `result.json` copied into
   `result/`.

## Outputs

All in the output folder:

| File | What |
|---|---|
| `runner.log` | the runner's lines; its line `pause D started at` names the bound's times |
| `preflight.json` | the checks before the pause |
| `card_probe.log`, `relaunch_probe.log` | the card probe's runs: before the check, and `--check-relaunch`'s |
| `note1.log` | the check's console |
| `note1\` | the check's own output folder: its `result.json`, `takes.jsonl`, `takes.log`, its own `runner.log`, and its `OPEN` or `FAULT` |
| `OPEN` | while a part runs on the card; left standing with no runner alive, an end no runner read |
| `NOT_ORDINARY`, `FAULT` | ends that mean `LAUNCH_WAIT` in the run's folder |
| `CARD_DONE` | nothing of the pause is on the card from here on |
| `results.json` | the verdict, the check's reading (its decision's fields, its group, the forms each take ran), its cut and its end; the probe's reading; Windows since the pause began (`card_since_the_pause_began`); processes left alive (`alive_after_its_end`, `alive_at_the_end`); a HIP error or a reset seen while it ran (`hip_seen`, `reset_seen`) |
| `summary.txt` | the short version, with what the session does next |
| `ENDED` | the exit status and why |

## Exit status

| Status | Meaning |
|---|---|
| 0 | the check gave its decision (ADOPT, OPEN or DO NOT ADOPT) |
| 2 | not started (a check before the pause failed, the card was the user's or its counters could not be read, or too few minutes were left); the probe did not read right, in a way that is not the card's; or stopped (the check's own stop for the user's programs, `ABORT`, or a change in the run's folder or its processes) |
| 3 | the check gave no decision (NOT RUN), or the runner's own error (`ENDED` says "the runner failed"; an error while the check ran also writes `NOT_ORDINARY`) |
| 5 | a fault |
| 4 | `--check-relaunch` only: something stands before the teaching may start again, or the card is the user's |
| 6 | `--check-relaunch` only: the card is not shown to compute |

## Files

- `run_pause_d.py`: the runner, pause C's `run_pause_c.py` (as at
  64d6f1b4) with one part. Pause C's runner is not imported: it imports
  its siblings by bare name and reads pause C's constants.
- `d_checks.py`: the checks. It imports pause C's `checks.py` by its
  package path and takes every function that reads no constant of a
  pause's own as it is (a test reads them as the same objects). What
  reads one (the STOP text's prefix, the runner's name, the tools' names,
  note 1's markers and the runner's end in `--check-relaunch`) is pause
  C's code with pause D's constants; its docstring lists each. Its own:
  `card_events_now`, Windows read in process while the check runs.
- `d_readings.py`: how the runner reads note 1's ends, and
  `results.json` and `summary.txt`. It uses pause C's `readings.py`
  helpers; pause C's `records.py` names pause C's checks and is not used.
- `launch_pause_d.ps1`: pause C's launcher with its names changed; it
  also refuses while a runner of pause C lives.
- `registration.md`: the entry's draft, for `main`.
- Pause C's `watch.py` and `card_probe.py`, unchanged, by their package
  path and by path. No file of pause C's is changed.
- `tests/test_pause_d_20261219.py`: on the CPU, with note 1's check
  replaced by a fake at its own path in a fake worktree and the probe
  stood in for: the order, the waits, the registered command, a reset, a
  HIP error and a reset read while it runs, a process left alive, the
  bounded reading after `CARD_DONE`, counters that cannot be read,
  `ABORT` before and during its takes, the runner's cuts (with no reading
  of Windows near them), the minutes left, the user's
  programs, a refused start, the checks before the pause, the bound's
  arithmetic and the timeouts it reads from the code. Its harness serves
  the next file.
- `tests/test_pause_d_ends_20261219.py`: on the CPU, each of note 1's
  ends (each exit, its `OPEN` left standing, its `FAULT`, `ABORT` after
  its `FAULT`, an end none of its own, a crash), what the session does
  with each verdict, and the probe's ends before the check.
- `tests/test_pause_d_relaunch_20261219.py`: on the CPU,
  `--check-relaunch`'s exits 0, 4 and 6 with note 1's own markers and the
  runner's own end, what the process list matches, with real processes,
  and the queries of Windows' logs read while the check runs (the
  teaching's guard's and `local_machine.py`'s).

## Result

**Run on 2026-12-19, 06:49:23 to 06:55:32, in departure 13's stop: exit 0
(read). Note 1's check reads ADOPT: exact on the card, and faster by
0.44%, a hair past the spread of one way's takes. `--check-relaunch`
exits 0 with a fresh probe. Nothing asks for `LAUNCH_WAIT`.**

The records are in `result/`: the runner's `results.json` and
`summary.txt`, and note 1's own `result.json` in `result/note1/`.

- **The stop.** The teaching ended at the STOP after step 4,414, at
  06:48:48. The STOP's text was "pause D, 2026-12-19: note 1's card check
  in departure 13's stop".
  - The run's session said "stopped" after reading, at 06:49:01, that no
    python process named a run tool.
  - The runner started at 06:49:23. At that moment no python process was
    alive, LEG_OPEN was gone, no LAUNCH_WAIT stood, and the output folder
    did not exist.
- **The checks before the pause** passed with 35.9 min left:
  - no tool alive;
  - no display reset and no driver start in the hour before;
  - note 1's worktree at 409c7857 and clean;
  - its wheel current (phase 44).
  The user's programs held 905 MB of the card.
- **The card probe** read right in 2.5 s, with every launch waited for.
- **Note 1's check** ran from 06:49:42, serialized, and ended rc=0 in
  339 s, against a cut of 29 min.
  - No display reset and no driver start; Windows was read 34 times while
    it ran.
  - No process was left alive, and neither its `OPEN` nor its `FAULT`
    stands.
  - The group was chunk 150, group 20: 4 game-sides, 661 decisions, 167
    time steps.
- **Its reading, by its rule** ("What decides"):
  - *Exact: yes.*
    - The loss (1232.7913818359375, `000000602a439340`) and the six sums
      are the same to the bit in all five takes.
    - No parameter the old way repeats differs in any of the seven
      comparisons.
    - Only `encoder.end_turn_token` differs at all, and the old way does
      not repeat it either: 56 spacings between its own takes. The new
      way's widest against the first take is 16, under the bound of 32 or
      the old way's 56, whichever is more. No parameter is past the old
      way's spread.
  - *Faster:*
    - The old way took 64.19 and 63.94 s a take, a mean of 64.06; the new
      way 63.77 and 63.79, a mean of 63.78.
    - The difference is 0.28 s (0.44% saved). The larger spread within
      one way is 0.25 s, so the rule reads "faster".
    - The margin is thin, and every launch waited here. The study's gain
      is one of the run's own mode, the wait at copies only.
- **After it.** CARD_DONE at 06:55:21, ENDED at 06:55:32.
  `--check-relaunch` ended at 06:55:37 with exit 0: its probe read right
  in 2.4 s, and nothing of the pause stood. That is 6 min 36 s from the
  run's session's reading at 06:49:01 to the end of the check, against the
  bound's 45 min.
- **The hold.** No pytest and no other card job ran while the pause
  lived. This session's agents' shell commands from 06:47 to 06:57 were
  read afterwards. One CPU job did run: the token study's agent refitted
  its tables from 06:49:23 to about 06:50:40, in numpy, at Idle priority,
  one process of one thread at a time. That covers the probe, which read
  right, and take 1, which the rule does not time (its record ends at
  06:51:00, after 67.85 s). The four timed takes ran after it. Note 1's
  own take records carry the user's programs at 905 MB of the card
  throughout.
- **What follows** ("What the session does with each outcome", ADOPT):
  - Note 1's change may go into a later pin move, with its branch
    (`fix/exact-no-copies`) merged and its departure written first.
  - Its speed is then read in the run's mode by that departure's rule.
  - It is not in departure 13's move, whose relaunch waited only on
    `--check-relaunch`.
