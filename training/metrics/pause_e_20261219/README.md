# Pause E, 2026-12-19: note 3's extended order test, in a stop of its own

Registered on `main` before anything here runs:
`docs/large_network_prereg_20261204.md`, the entry of 2026-12-19 "pause
E, note 3's extended order test in a stop of its own" (its draft is
`registration.md` in this folder). This file is that entry's detail,
written on the branch `test/pause-e-20261219` before anything runs. Where
the two differ, the entry on `main` stands. The result lands in this file
and in that entry whatever it says.

## Why

Note 3 of the staging study, the copies-in-queue mode
(`exp/no-drain-mode` at 51280120, CI green, run 50442264704; its README is
`training/metrics/no_drain_20261219/README.md` on that branch), would run
the teaching with `PAL_DISABLE_SDMA=1` and no wait of the runtime's: no
copy engine, every copy between the host and the card made in the kernels'
own queue. Before any run uses it, its extended order test reads on the
card whether anything reads wrong in that mode, and whether the test still
sees the overtaking it was built to see (its rule, "What decides"). The
run session ruled (its rulings below, (c) and (d)) that the order test
runs alone, in a stop of its own: this pause. Its speed check (pause F) is
not built, and is scheduled by the run session on this pause's result.

## The run session's conditions and rulings

The run session set seven conditions for pause C, and they hold here. For
pauses E and F it ruled on 2026-12-19 at 03:10, as note 3's README quotes
it ("The run session's rulings for pauses E and F"):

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

How each is met:

1. **Condition 1, as ruling (a) words it for this pause.** The one
   departure from condition 1 as pauses C and D read it (every launch
   waited for): the order test's programs run with their settings' waits,
   not the runner's ("Every launch, and the one departure"). Nothing
   unwaited runs but the order test, which is what reads PASS; `k0` is its
   last setting (`run_order_tests.py`, `parts`), and nothing follows it on
   the card but `--check-relaunch`'s probe, whose launches wait. Any end
   not ordinary means `LAUNCH_WAIT` ("Stops"). The probe before it waits
   at every launch. No new kernel runs: note 3 changes
   `wesnoth_ai/host_copy.py` alone in the library, and the order test's
   kernel is the project's `hip_bias_relu_`, which note 3 does not change.
2. **No call near 2 s, the card's counters before each part, no start on
   the user's card:** "Every launch, and the one departure", "Before and
   after the order test", and "What runs, in order", step 3.
3. **Pause A's kill criteria:** "Stops". A display reset, a driver start,
   a HIP error, a crash, a hang or a survivor is a fault: nothing more runs
   on the card, and the restart is the run session's to order.
4. **A fresh probe after the last part:** `--check-relaunch` ("Running
   it", step 6).
5. **The bound,** 45 minutes from "stopped": "The bound", with the
   75-minute rule.
6. **The pinned worktree** (no part reads it): "The pinned worktree".
7. **The STOP,** "pause E, <date>:", written after "registered on main, CI
   green": "Running it", step 1. The runner takes "pause E" with any date
   and no other pause's STOP.
- **(b), the run's folder:** "The run's folder". The order test writes
  `LEG_OPEN` and `LAUNCH_WAIT` there under note 3's code (`check_marks.py`
  at 51280120); the runner writes nothing there, compares the folder before
  and after the order test, and `--check-relaunch` says when either file
  stands, removing neither.
- **(c), the result:** "What the result says" names the verdict and the
  copies' own time under `k0nosdma` each way per size, against the bar.
- **(d), when:** "When and where".

## When and where

- **When:** at the first stop after departure 13's 100 steps are read, not
  while a leg's match plays, once this pause's entry is on `main` and this
  branch's CI is green:
  - after the teaching has stopped at a step's edge on a STOP file in its
    folder whose text begins with `pause E` (a STOP the run writes for a
    fault, another pause's or departure 13's is never taken for it), and
    its programs have exited;
  - before it is started again.

  The runner refuses to start otherwise.
- **Read:** the run's folder
  `C:\Users\momom2\wesnoth_runs\large_network\teaching` (its STOP,
  `LAUNCH_WAIT`, `LEG_OPEN` and `log.jsonl`'s last step), and note 3's
  worktree `C:\Users\momom2\wt\note3`. The runner writes nothing in the
  run's folder. The order test writes `LEG_OPEN` and `LAUNCH_WAIT` there,
  as ruling (b) allows ("The run's folder").
- **Outputs:** `C:\Users\momom2\wesnoth_runs\pause_e_20261219\`, which
  must be absent or empty. A start refused before anything ran is moved
  aside into `refused_<time>\` by the next start.

## What runs, in order

The runner is `run_pause_e.py`, run from this worktree
(`C:\Users\momom2\wt\pausee`) with the repository's CPU venv. It is pause
D's runner with one part, the order test, in place of note 1's check. In
order:

1. **Its environment.** It takes out of its own environment every
   variable of the GPU runtimes (`AMD_`, `PAL_`, `GPU_`, `HIP_`, `HSA_`,
   `ROC_`, `ROCR_`, `HCC_`, `DEBUG_CLR_`, `DEBUG_HIP_`, `CUDA_`) and
   torch's allocator's (`PYTORCH_`), but `HIP_VISIBLE_DEVICES` and
   `HIP_PATH*` (`e_checks.clean_environ`; `results.json` names what it took
   out). The order test gives each program its setting's variables and
   drops note 3's `SETTINGS` (`run_order_tests.py`, `label_env`); a
   variable it does not name, such as `GPU_CP_DMA_COPY_SIZE`, would
   otherwise reach every program.
2. **Its clock.** `runner.log`'s line `pause E started at` names the time
   by which `CARD_DONE` must stand (36 minutes from the runner's start),
   `ENDED` (2 more) and the end of `--check-relaunch` (3 more).
3. **The checks before the pause** (`e_checks.preflight`; "Stops"), then
   **the user's programs**: if the card is theirs, or its counters cannot
   be read, the pause ends at once (exit 2) with nothing on the card, and
   waits for a later stop.
4. **The card probe** (pause C's `card_probe.py`), once, started only with
   32.8 minutes left. If it does not read right, the order test does not
   run.
5. **The order test,** started only with 30.5 minutes left and the card
   free, and cut at 29 minutes ("The bound").
6. **`CARD_DONE`**, once no process of the pause is alive.
7. **On the CPU:** one reading of Windows since the pause began,
   `results.json`, `summary.txt` and `ENDED`, within 2 minutes.

### Before and after the order test

As pause D's (its README, "Before and after each part"):

- **The user's programs** (pause C's `card_theirs`): an engine at 25% or
  more, or 3,600 MB held by other programs, is theirs; a counter that
  cannot be read counts as theirs; a reading that says so is taken again
  10 s later, and the second decides.
- **Before the order test,** in order: the minutes left (30.5), with no
  query of Windows; the run's folder (the pause's STOP, no `LAUNCH_WAIT`,
  no `LEG_OPEN`); no tool of the run alive ("What the process list
  matches"); no display reset or driver start since the pause began, both
  counts readable; no `ABORT`; the user's programs; the minutes again.
  Then the run's folder is read as it stands (its STOP's text,
  `LAUNCH_WAIT`'s and `LEG_OPEN`'s, each or none).
- **While it runs,** every 2 s: the processes under the runner, recorded;
  what its logs gained (its console `order.log`, and the `.log` files in
  `order\`, one a program; the runtime's API log `reduce_api.log*` aside,
  whose lines name statuses as answers): a HIP error's text there ends it
  at once, its process tree killed, and the pause with a fault; every 10 s,
  Windows' display resets and starts of the display driver since the pause
  began, read in the runner's process (pause D's `card_events_now`), one
  above 0 ending it the same way; an `ABORT` file. The user's programs
  are the order test's own to read (its exit 2), and its reading fails
  open: it is `scripts/gpu_yield.py`'s own, which takes a counter it cannot
  read for a free card, taken once before its first program and every
  30 s while a program runs, not before each of its nine programs. The
  reading that fails closed is the runner's, once, before the order test
  starts (pause D's README said the same of note 1's check).
- **After it,** whatever ended it: its processes given 8 s to be gone (one
  left is a fault, and no `CARD_DONE`); the run's folder read again and
  compared ("The run's folder"); `CARD_DONE`; Windows since the pause
  began, once; then its end ("How the runner reads the order test's
  ends").

## Every launch, and the one departure

- **The probe** waits at every launch (pause C's `probe_env`:
  `AMD_SERIALIZE_KERNEL=3`, no `AMD_SERIALIZE_*` or `AMD_LOG*` inherited).
  `--check-relaunch` first takes the runtime variables out of its own
  environment (`clean_environ`), so its probe runs under the environment
  the first one did, whoever runs it.
- **The order test** is started through `run_tool(..., serialize=False)`
  (`run_pause_e.py`, `Pause.tool`): `tool_env` (`scripts/local_machine.py`,
  lines 333 to 347) removes `AMD_SERIALIZE_KERNEL` and `AMD_SERIALIZE_COPY`
  and adds nothing, so its step line in `runner.log` says "unserialized".
  The runner's environment holds `HIP_VISIBLE_DEVICES=1` and no other GPU
  runtime variable (step 1). The order test then runs each program in a
  fresh process under its own setting (`order_verdict.LABELS`): `k3`
  (`AMD_SERIALIZE_KERNEL=3`, every launch waits), `k0c3`
  (`AMD_SERIALIZE_COPY=3`, the run's own mode since departure 11),
  `k0nosdma` (`PAL_DISABLE_SDMA=1`, the mode) and `k0` (nothing set), in
  that order, `k0` last. Seven of its nine processes run with launches
  that do not wait: all but `k3`'s two. **This is the one departure from
  condition 1 as pauses C and D read it**, which ruling (a) allows for
  this pause. Under `k0` nothing waits, neither a copy nor a launch:
  `order_test.py`'s copies from the host there are what P2 reads, and note
  3's README ("What k0 last means") says why they are not the walk's
  stage `s5L`. A test runs the order test's stand-in with
  `AMD_SERIALIZE_KERNEL=3`, `AMD_SERIALIZE_COPY=3`, `PAL_DISABLE_SDMA=1`
  and seven other runtime variables in the runner's environment, and
  reads none of them in its own.
- **No call near 2 s** (note 3's README, "The order test, extended"): the
  longest operation is one 2,048-square fp16 product, about 1.2 ms; no
  kernel reads through an index; outside the speed case no copy passes 1
  MiB but `order_test.py`'s 16 MiB matrix once a process, as on 2026-12-16
  and -17 with no display reset; the speed case does not time a size whose
  copy it predicts past 200 ms (`SKIP_MS`), each size's warm-up copy
  included, and cuts a size at its first copy past 200 ms, every larger
  size then skipped.
- **The machine is held awake** by the runner and by the order test
  (`keep_awake`, `scripts/local_machine.py` lines 74 to 87), each a
  request of its own thread's that ends with its process.

## The card probe

Pause C's `card_probe.py`, run by pause C's `checks.run_probe`, unchanged
(pause D's README, "The card probe"): once in the runner before the order
test (`card_probe.log`), and once in `--check-relaunch` after it
(`relaunch_probe.log`). An end that may be the card's (a survivor, a HIP
error's text, no end within 120 s, a crash's status) is a fault; another
end that is not its reading right stops the pause (exit 2,
`NOT_ORDINARY`).

## The order test (about 10 to 15 minutes, by note 3's estimate)

    <ROCm python> training\metrics\no_drain_20261219\run_order_tests.py --run C:\Users\momom2\wesnoth_runs\large_network\teaching \
        --out C:\Users\momom2\wesnoth_runs\pause_e_20261219\order --log-reduce --stop-prefix "pause E"

From `C:\Users\momom2\wt\note3` at 51280120, its working folder, the
command note 3's README registers ("Running them"); `--python` is left to
its default, the interpreter that runs it (the ROCm venv's). Its nine
processes, each cut at 6 minutes (`CUT_MIN`, line 98): `k3`'s, `k0c3`'s
and `k0nosdma`'s two programs (`order_test.py` from
`training/metrics/wait_cause_20261216`, then `order_test_more.py`), the
reduction under the runtime's API log (`--log-reduce`, under `k0nosdma`),
then `k0`'s two. In short (its README gives the rest):

- **Its refusals** (exit 2, "not started: ...", line 229, before anything
  on the card): a checkout under the pinned root; an output folder in the
  run's folder or under the pinned root, or not empty; the run's STOP not
  standing, or not beginning with `--stop-prefix` followed by no letter or
  digit; `LEG_OPEN` standing; a tool of its list alive outside its own tree
  and its ancestors (pause A's `tools_alive` with note 3's names,
  `check_marks.py` lines 75 and 76); no GPU picked; the display driver not
  readable from Windows' registry (its PASS could not open pause F). The
  user's programs (`GpuYield` at 25% or 3,600 MB): "not started, the card
  is the user's (...)", line 237. Its lines print a character its console
  cannot hold escaped (`check_marks.safe_stdout`), so a STOP's text or a
  program's name never ends an ordinary stop as a crash.
- **Its marks** (`check_marks.open_marks`, lines 132 to 148): `LEG_OPEN`
  created in the run's folder, never written over, its second line "the
  extended order test (training/metrics/no_drain_20261219/run_order_tests.py,
  out <its folder>)", then its own `OPEN` in its folder. Before each
  program it reads both again and starts no more when the STOP is no
  longer the pause's or `LEG_OPEN` not its own ("stopped before <program>:
  ...", line 255).
- **After each program** it waits 10 s when the program's launches did not
  wait, then reads the display resets (strict) and starts of the driver
  since the program began (lines 264 to 267).
- **Its ends:**
  - 5, a fault (lines 276 to 290): a program that failed, was cut, or
    stopped past half its cut, or a reset or a driver start after one. It
    writes `FAULT` in its folder, appends the same text to the run's
    `LAUNCH_WAIT`, and removes its `OPEN` and its own `LEG_OPEN`
    (`check_marks.fault_marks`, lines 185 to 191);
  - 2, an ordinary stop, its `OPEN` removed and its own `LEG_OPEN` (another's
    is left standing): "<program>: stopped (<why>) (<program>.log)" for the
    user's programs, "<program>: not run (<program>.log)" for a program that
    could not run (lines 291 to 294);
  - 0 for PASS, 1 for another verdict, `verdict.json` written with
    `order_verdict.py`'s verdict, its start and end and the display driver
    before and after (lines 295 to 302), both marks removed.
  A test killed leaves its `OPEN` and its `LEG_OPEN`.

### How the runner reads the order test's ends

First the ends the runner reads itself (`Pause.tool`), in this order:

| What the runner finds | Verdict | Pause's exit |
|---|---|---|
| a process of it still alive 8 s after its end | FAULT, and no `CARD_DONE` | 5 |
| a display reset or a driver start since the pause began, in the one reading after `CARD_DONE` | FAULT | 5 |
| a HIP error's text in its console or a program's log, or a HIP error or a reset the poll saw (it was then killed on sight) | FAULT | 5 |
| `ABORT` read after it wrote its own `FAULT` and before it exited | FAULT, with its `FAULT`'s text | 5 |
| `ABORT` while its programs ran (its `OPEN` stands; its `LEG_OPEN` stays in the run's folder) | STOPPED, and `NOT_ORDINARY` | 2 |
| `ABORT` before its marks (no `OPEN` of its own) | STOPPED, ordinary | 2 |
| a status over 255 or below 0 (a crash) | FAULT | 5 |
| still alive at the runner's cut (its `LEG_OPEN` stays) | FAULT: it may have hung | 5 |

Then its own end (`e_readings.read_order`), in this order:

| What the runner finds | Verdict | Pause's exit |
|---|---|---|
| its `FAULT`, or its exit 5 | FAULT, with `FAULT`'s text, and whether the run's `LAUNCH_WAIT` holds it ("appended") or the session writes it | 5 |
| its `OPEN` standing after its end (any exit) | FAULT: its programs ended without it reading their end | 5 |
| its own `LEG_OPEN` standing in the run's folder after its end | FAULT: the same, seen from the run's side | 5 |
| exit 0 with PASS, or exit 1 with NOT INFORMATIVE or FAIL, in `verdict.json` | that verdict (P4's records are read apart, below) | 0 |
| exit 1 with INCOMPLETE in `verdict.json` | INCOMPLETE: the rule was not read on what ran | 3 |
| exit 2, its console saying "not started, the card is the user's" or "<program>: stopped (" | STOPPED | 2 |
| exit 2, "stopped before <program>": the run's STOP or its `LEG_OPEN` changed under it | STOPPED, and `NOT_ORDINARY` | 2 |
| exit 2 otherwise (a refusal, the display driver unread among them, or "<program>: not run") | NOT RUN | 3 |
| any other end: exit 0 or 1 without its verdict (an exit 1 with no `verdict.json` is a traceback), any other status | FAULT: none of its own ends (its README, "Running them", "After a fault") | 5 |

Every FAULT and every end not read as ordinary goes to `NOT_ORDINARY`.

### P4's records, on every end

Each program under `k3` and `k0c3` writes its record once, at its end
(`order\k3.json`, `k3.more.json`, `k0c3.json`, `k0c3.more.json`), before
the order test goes on to its next program. A stop, a refusal of a later
program, INCOMPLETE, a fault or a cut after them leaves no verdict that
reads P4, but the records stand. So P4's rule for a record is read on
whatever stands, on every end (`e_readings.p4_ruling`):

- **The rule is `order_verdict.py`'s own at 51280120,** mirrored, not
  imported (nothing of note 3's worktree runs in the runner's process):
  the record's file (`record_path`, lines 61 and 62), read with
  `json.loads` (line 109), its cases that read wrong (`wrong_cases`, lines
  65 to 72), under `k3` and `k0c3` (line 135). `verdict.json`'s `held` and
  `P4_wrong` are read too when it stands.
- **`k3` shown to read right** means each of its two records read with
  nothing wrong and passing the checks `order_verdict.py`'s `_ran` makes
  of a record before its rule reads it (lines 101 to 116; labels.json
  read as at line 125): its run in `labels.json` ended 0 with no display
  reset and no start of the driver, the record ran under exactly
  `AMD_SERIALIZE_KERNEL=3`, counts no display reset, and
  `order_test_more.py`'s ran every case (`e_readings.ran_problems`,
  `k3_not_shown`). A program `verdict.json`'s P4 gives passed them: no P4
  is given otherwise (lines 127 and 128). What fails is kept in
  `results.json` (`p4_records.k3_not_shown_right`) and named in the hold.
- **Two tests compare the mirror with note 3's file** at 51280120, read
  from the clone's objects: on fixture records, line for line and on what
  they read (`test_p4s_reading_is_order_verdicts_at_51280120`), and on
  each change to a run or a record of `k3`'s against `_ran`'s problems
  (`test_k3s_checks_of_a_record_are_order_verdicts_at_51280120`). CI
  fetches that commit for them (`.github/workflows/tests.yml`, "Note 3's
  pinned commit"); a clone without it skips them, by name.
- **The hold** (`no_mode_read_right`): any record of `k3` that read wrong
  (every launch waited for); a record or `verdict.json` that stands but
  cannot be read; `k0c3` wrong without both of `k3`'s programs shown to
  read right (above); or `verdict.json`'s P4 not held with readings that
  do not show `k0c3` alone. The relaunch `LAUNCH_WAIT` brings would run in `k3`,
  which is not shown to read right, so `--check-relaunch` holds it (4, a
  line beginning `hold:`) whatever the run's folder holds, `LAUNCH_WAIT`
  included: whether and how the teaching goes on is the run session's to
  decide.
- **`LAUNCH_WAIT` owed:** `k0c3` (the run's own mode) read wrong and `k3`
  right. Recorded as `NOT_ORDINARY`; every leg then waits at each launch
  (`k3`, which read right), and the cause is found before `k0c3` is trusted
  again.
- **Who reads it.** The runner, before `ENDED`, whatever ended the order
  test (`e_readings.read_p4`, called in `Pause.run` after the reading of
  Windows): `results.json` records `p4_records` and `no_mode_read_right`,
  `NOT_ORDINARY` its line, `ENDED` and `summary.txt` the hold. And
  `--check-relaunch`, every time, from the records in `order\` themselves,
  whether or not `results.json` stands: a runner that died after the order
  test wrote them and before `results.json` still leaves the hold, which
  outlasts the `LAUNCH_WAIT` its missing `ENDED` asks for.
  `results.json`'s `no_mode_read_right` holds too: either one holds. Its
  line quotes the runner's reading then (`p4_records.cause`), and names a
  record it could not read then that reads now (written late by a process
  still alive, or read at a bad moment), for the run session to weigh.

## The run's folder (ruling (b))

- **The order test writes there,** under note 3's code: `LEG_OPEN` while
  its programs run, created only under the pause's STOP with none standing
  and removed by its end only when it holds its own text; on a fault, its
  `FAULT`'s text appended to `LAUNCH_WAIT`. Nothing of it removes
  `LAUNCH_WAIT` or the STOP (`check_marks.py`, lines 132 to 191).
- **The runner writes nothing there.** It reads the folder before the
  order test and after it (`e_readings.run_folder`, `run_folder_after`):
  - its own `LEG_OPEN` left (its second line names the order test and this
    pause's `order\` folder): the order test did not read its programs'
    end, a fault (above). The legs' next start turns it into
    `LAUNCH_WAIT` (`scripts/teach_legs_local.py`, `Legs.close_open_leg`,
    line 263, called at line 483 on `main`): the relaunch is serialized;
  - `LAUNCH_WAIT` appended with its `FAULT`'s text: recorded ("appended");
  - a `LEG_OPEN` that is not its own, `LAUNCH_WAIT` written or changed
    otherwise than as its `FAULT`, the STOP changed: each is
    `NOT_ORDINARY` (something of the run may have run beside the pause).
- **`--check-relaunch` says when `LEG_OPEN` or `LAUNCH_WAIT` stands**
  (`e_checks.run_folder_notes`): a line beginning `note: LEG_OPEN stands`
  (whose it is, and that the relaunch will be serialized) and one
  beginning `note: LAUNCH_WAIT stands` (the relaunch will be serialized;
  removing it is the run session's, once its cause is found and recorded),
  whatever its exit. It removes neither. The order test's own `LEG_OPEN`
  holds the relaunch (4) until `LAUNCH_WAIT` stands; another's is said and
  does not hold it by itself. A `hold:` line (P4's records) holds it
  whatever stands.

## The bound

From the run's session's "stopped": the pause launched within 3 minutes;
1 minute for the runner's start and this session's noticing `ENDED`;
`CARD_DONE` within 36 minutes of the runner's start; `ENDED` within 2
more; `--check-relaunch`, started on `ENDED`, ended within 3 more. 3 + 1 +
36 + 2 + 3 = 45, the run session's bound: pause D's split, kept.
`tests/test_pause_e_bound_20261219.py` asserts the arithmetic below from
the code's constants, reads the timeouts it counts from the modules, and,
where the clone holds 51280120, reads note 3's code for what the runner
counts of it.

| Piece | At most | Expected |
|---|---|---|
| The checks before the pause | 7.2 min: 3 git calls of 20 s, each with 4.5 s to end its process tree; Windows' last hour (two queries of 120 s, one of 120 s). No wheel is read: the order test imports no module of the Rust core | under 30 s |
| The user's programs at the start | 1.5 min: two readings 10 s apart, each two queries of 20 s | about 2 s |
| The card probe | 2.3 min: 120 s, two graces of 5 s, a settle of 10 s | about 15 s |
| The reads again before the order test | 7.5 min: Windows (6 min), the user's programs (1.5 min) | a few seconds |
| The order test | 29 min, its cut. It starts only with 30.5 min left | 10 to 15 min |
| Kept with its cut | 1.5 min: `run_tool`'s two git calls of 30 s before its cut's clock starts, the kill's two graces of 10 s, 8 s for its processes to be gone, 2 s for the lists | about 10 s |
| From `CARD_DONE` to `ENDED` | 2 min: a settle of 10 s, one reading of Windows given up at 100 s, 10 s for P4's records and the records | about 15 s |
| `--check-relaunch`, from `ENDED` | 3 min: the user's programs (two queries of 20 s), the probe (120 s and its graces), 10 s for the lists and P4's records | about 30 s |

- **P4's records add nothing to the bound.** They are read on the CPU after
  `CARD_DONE` (the runner) and in `--check-relaunch`, each time inside the
  10 s kept for the records or the lists: four records of about 2.4 MB
  each, about twenty-five times `order_test.py`'s on the card (97 KB), with
  `verdict.json`, are read in well under 2 s
  (`test_reading_p4s_records_fits_the_bound`). No constant of the bound
  moved: 3 + 1 + 36 + 2 + 3 = 45.

- **The order test's own cuts do not bound it within the pause** (note 3's
  README says so, "Running them"), so the runner's cut does, and **a cut
  is a fault**. Its worst case, every query of its own at its timeout
  (`ORDER_EACH_S`, `ORDER_START_S`): before its first program, the user's
  programs (`GpuYield`'s two samplers of 60 s) and 40 s for its start, its
  imports (no torch: torch loads in each program) and its records; then
  for each of its nine processes its cut of 360 s, a poll of the user's
  programs begun just short of it (120 s; its poll runs every 30 s), the
  kill's two graces of 10 s, the display resets (two queries of 120 s)
  and the driver's starts (one of 120 s), 860 s, and a settle of 10 s for
  the seven whose launches did not wait. That is 160 + 9 x 860 + 7 x 10 =
  7,970 s, 133 minutes: far past the pause. One program's own latest end,
  1,030 s with the start's, lies within the 29 minutes, so a program that
  hangs is cut and read as a fault by the order test itself (its `FAULT`
  and `LAUNCH_WAIT`) before the runner's cut, unless several programs run
  long. The cut is about twice the estimate's top.
- **With every query answering just short of its timeout,** the checks and
  the user's programs take 8.7 minutes, leaving 27.3: under the probe's
  and the order test's 32.8, so neither runs, and `CARD_DONE` follows at
  once. Were the probe run, the reads before the order test would bring
  the total to 18.6 minutes, leaving 17.4 of its 30.5. A query that does
  not answer by its timeout refuses the start there (`2 not started`).
- **When Windows answers,** the order test starts about a minute in, with
  about 35 minutes left; expected from the launch to `ENDED`: about 12 to
  17 minutes.
- **The runner's own `run_tool` git calls** (`code_version`) are given 30
  s each by `subprocess.run`, whose timeout ends git itself; were a process
  git started to hold its output open, the runner would wait there, before
  the order test, with nothing of the pause on the card. The pause's
  `OPEN`, written before those calls, would then stand past `CARD_DONE`'s
  time, and the pause reads as faulted (`LAUNCH_WAIT` asked for, though
  nothing ran): an error on the safe side, and the 30 s of the reserve not
  a bound there.
- **With no `CARD_DONE` by its time,** treat the pause as faulted, unless
  `ENDED` begins `2 not started` (nothing ran on the card).
- **At 75 minutes from "stopped" with no word,** the run's session does
  not relaunch on the process list alone. If a program of the pause is
  alive (a python process whose command line names `run_pause_e`,
  `run_order_tests`, `order_test_more`, `order_test`, `card_probe` or
  `pause_e_20261219`), it messages this session and waits. Otherwise it
  runs, from `C:\Users\momom2\wt\pausee`,

      C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe training\metrics\pause_e_20261219\run_pause_e.py --check-relaunch

  and follows its exit: **0**, relaunch (serialized if a `note:` line says
  `LEG_OPEN` or `LAUNCH_WAIT` stands); **4** for a process alive or the
  user's card, wait and run it again, whatever else it says; **4** with a
  line beginning `hold:` (P4's records: `k3` read wrong, or the records do
  not show `k0c3` alone) and nothing alive, relaunch nothing: it decides
  whether and how the teaching goes on, and the line stands whatever is
  written in the run's folder; **4** for a marker (the pause's or the
  order test's `OPEN`, `NOT_ORDINARY` or `FAULT`, its own `LEG_OPEN`, the
  runner's end unread, or `k0c3` read wrong alone), `LAUNCH_WAIT` with the
  text it prints, then run it again and relaunch on 0; **6**, relaunch
  nothing, the STOP stays, and a restart is its own to order.

## What decides (note 3's own rule, registered on its branch before it runs)

Its README, "The order test, extended", and `order_verdict.py` at
51280120:

- **P1.** Under `k0nosdma`, no case of either program reads wrong, and no
  event reads complete before its copy.
- **P2.** Under `k0`, `late:temporary:marker:torch:1 KiB and over` reads
  wrong at least once: the test still sees the overtaking on this driver.
- **P3.** Under `k0`, no fill, card-to-card copy, clone or sum reads wrong.
- **P4.** Under `k3` and `k0c3`, nothing reads wrong.
- **PASS** when all four hold; **NOT INFORMATIVE** when only P2 fails;
  **FAIL** otherwise; **INCOMPLETE** unless every process ended with
  status 0, under exactly its setting, with no display reset and no start
  of the display driver, `order_test_more.py` with all its cases.

### What the result says

`summary.txt`, and the message to the run session (ruling (c)):
- the verdict, and P1 to P4, each held or not, with what read wrong;
- the copies' own time under `k0nosdma` at 64 KiB, 1 MiB and 16 MiB, each
  way's mean and slowest of 20 copies (ms) and its warm-up copy apart, or
  the size not timed or cut by the guard;
- the run session's bar for pause F: PASS and the 16 MiB copy's slowest
  under 200 ms each way, met or not (`bar_for_pause_f`, read on each way's
  slowest copy past the warm-up: the strict reading of "under 200 ms each
  way", the means given beside it; a size not timed or cut is not under
  it). **The warm-up kept apart holds for the 16 MiB size's own copies
  only** (a warm-up of its own past 200 ms still cuts it:
  `order_test_more.py` line 443 reads copy 0 too). The guard predicts a
  size from the slowest copy of the size timed before it, that size's
  warm-up included (`order_test_more.py`, lines 425 to 427 and 459), so a
  1 MiB warm-up over 12.5 ms (or a 64 KiB
  one, which then skips 1 MiB too) skips the 16 MiB size, and the bar is
  unmet with no 16 MiB copy measured. Note 3's README ("After three
  reviews") says a slow first copy "no longer decides F's bar alone": true
  of the 16 MiB size's own warm-up, not of a smaller size's. When it
  happens the summary's bar line says so: "16 MiB not timed: a skip
  predicted from 1 MiB's warm-up copy (<ms>, past the 12.50 ms that scales
  to 200 ms at 16 MiB), no 16 MiB copy measured" (`e_readings.skip_cause`);
- every size not timed or cut by the guard, under any setting;
- P4's records under `k3` and `k0c3` on this end, each read, unread or not
  recorded, and the hold or the `LAUNCH_WAIT` they ask for ("P4's records,
  on every end");
- whether the reduction's fills were shown, and whether the display driver
  was the same before its first program and after its last;
- what the order test left in the run's folder, and whether `LAUNCH_WAIT`
  stands or is owed.

## What the session does with each outcome

| Verdict | Then |
|---|---|
| PASS | the result goes to the run session, which schedules pause F (not built) only on its bar: PASS and the 16 MiB copy under 200 ms each way under `k0nosdma` |
| NOT INFORMATIVE | the mode waits for a run that informs; pause F is not scheduled on it |
| FAIL | the mode ends: recorded, not tried again without a cause found |
| any end, P4's records | `k3` read wrong, or records that do not show `k0c3` alone: relaunch nothing until the run session decides (`--check-relaunch` holds it, a `hold:` line); `k0c3` read wrong alone: also `LAUNCH_WAIT` |
| INCOMPLETE | its problems (`order\verdict.json`) are read, then it runs again in a later pause |
| NOT RUN | run again in a later pause, once its end (`order.log`, `order\<program>.log`) is read |
| NOT STARTED, or STOPPED | run in a later pause (after a change to the run's folder, once it is explained) |
| FAULT, `NOT_ORDINARY`, an `OPEN` or its own `LEG_OPEN` left | `LAUNCH_WAIT` before the teaching goes on (the order test appends its own `FAULT`'s text; the session writes it for every other mark, with the text `--check-relaunch` prints); the card checked and the cause found; the mode is not tried again until then |

## Stops

- **The pause does not start** (exit 2, nothing on the card) when: the
  STOP file is missing or does not begin with `pause E` followed by
  anything but a letter or a digit (pause D's, departure 13's, a fault's
  are refused); `LAUNCH_WAIT` or `LEG_OPEN` stands in the run's folder; a
  tool of the run or another card job is alive; Windows logged a display
  reset or a driver start in the last hour, or a count could not be read;
  `HIP_VISIBLE_DEVICES` is set to anything but 1; the ROCm venv's
  interpreter is missing; note 3's worktree is not at 51280120 or has a
  file changed or added (ignored files aside); a check itself fails; the
  user's programs hold the card.
- **Before the order test** the same are read again: a change stops the
  pause (exit 2); a reset or a driver start since the pause began is a
  fault; a count not read stops it (exit 2).
- **A fault ends the pause at once** (exit 5, `FAULT`): a display reset
  or a driver start since the pause began (before the order test, every
  10 s while it runs, or in the one reading after `CARD_DONE`, where a
  count of the resets not read counts as one); a HIP error's text; a
  crash's status; the order test alive at its cut; a process of it alive
  8 s after its end (no `CARD_DONE`); the probe's end that may be the
  card's; an end of the order test read as FAULT (above). Nothing more
  runs on the card.
- **`OPEN` stands in the output folder while a part runs on the card.**
  The order test keeps its own `OPEN` in `order\` and its `LEG_OPEN` in
  the run's folder while its programs run.
- **Any of `FAULT`, `NOT_ORDINARY` or `OPEN` left in the output folder,
  the order test's own `FAULT` or `OPEN` in `order\` or its `LEG_OPEN` in
  the run's folder, or a runner gone with no `ENDED`, or with `ENDED` but
  no `CARD_DONE` where the start was not refused,** means `LAUNCH_WAIT` in
  the run's folder before the teaching goes on, with the text
  `--check-relaunch` prints. The order test writes it for its own fault;
  the session writes it for every other mark.
- **P4's records holding the relaunch** (a `hold:` line, "P4's records, on
  every end") come before all of these: relaunch nothing, whatever stands
  in the run's folder; the run session decides.
- **After a fault,** tell the run's session at once. The STOP stays;
  nothing is relaunched until the card is shown to compute
  (`--check-relaunch`'s probe); a restart is the run session's to order
  (ruling (d)).
- **A file `ABORT` in the output folder** stops the pause.

## The pinned worktree

**No part of the pause reads the pinned worktree**
(`C:\Users\momom2\wesnoth_runs\worktrees\run-20261207`). Checked on
2026-12-19:

- The runner runs from this worktree, the order test from `wt\note3` with
  that worktree as its working folder, the probe from an empty temporary
  folder with `-I`.
- No Python code in note 3's worktree names that folder but
  `run_order_tests.py`'s and `speed_check.py`'s `PINNED_ROOT` (line 100 and
  line 114), read to refuse a checkout or an output folder under it, pause
  A's `run_pause_a.py` (line 84), which the order test neither runs nor
  imports, and note 3's tests. In this worktree: pause A's `run_pause_a.py`,
  which pause E does not run, and three tests that put the path in a
  sleeping process's command line (pause C's, pause D's and
  `test_the_process_list_matches_pause_e_s_names`).
- No `PYTHONPATH` is set; neither venv has a `.pth` file but
  `distutils-precedence.pth`. The order test's programs import torch,
  numpy and `wesnoth_ai`'s `host_copy`, `hip_elementwise`, `hip_kernels`
  and `attention_distance` from its worktree, none of which imports the
  Rust core; the HIP kernels are compiled in memory by hiprtc.

So the pin may move while the pause runs. Nothing is installed into the
ROCm venv until `ENDED`.

### What the process list matches (the hold)

`e_checks.tools_alive` matches a python process outside the runner's tree
and its ancestors whose command line contains one of 30 names
(`e_checks.RUN_TOOLS`): pause D's 25 (the run's tools, the earlier
checks', the card probe, pause A's, C's and D's runners, note 1's check),
pause E's runner (`run_pause_e`), and note 3's programs (`run_order_tests`,
`order_test_more`, `order_verdict`, and `speed_check`, pause F's program,
which no pause E runs; `order_test` is in pause D's list already).

- **The order test reads its own list** at its start (pause A's
  `tools_alive` with note 3's names, `"run_pause_"` among them): pause E's
  runner, which starts it, is its ancestor and is passed over; another
  runner of a pause is not (`test_the_order_tests_list_passes_over_pause_es_runner_its_ancestor`,
  with real processes).
- **Until the teaching has started again,** no other session's card job
  or pytest runs, and no python process names the output folder or one of
  the 30 names. In pause C, two pytest runs of this session's agents
  breached the hold. The process list does not see every such job (a
  pytest of the HIP kernels names none of the 30, nor do the retired card
  tools): the written hold covers any pytest and any card job, and the
  user's-programs reading (25%, 3,600 MB) is the last guard.

## What it does not show

- **The pass in the mode.** It reads whether commands read wrong under each
  setting, on short operations; the teaching's pass and its time in the
  mode are pause F's (the speed check), not built.
- **Faults of the mode that do not read wrong.** No kernel here reads
  through an index, so a command out of its turn shows as a wrong value,
  not as a fault.
- **Another driver.** PASS holds on the driver it ran on: its
  `verdict.json` records it, and pause F's gate reads it (ruling (c)).

## Running it

1. **The run's session stops the teaching** with a STOP file whose text
   begins `pause E, <date>:`, between steps, not while a leg's match plays,
   once it hears that this pause is registered on `main` and this branch's
   CI is green; then it says "stopped".
2. **Within 3 minutes of "stopped",** check that no python process with
   `chain_20261207`, `teach_legs_local`, `teach_local` or `pg_teach` in
   its command line lives, and that `LEG_OPEN` is gone, then launch.
3. **Start the runner detached,** from PowerShell in
   `C:\Users\momom2\wt\pausee`:

       powershell -NoProfile -File training\metrics\pause_e_20261219\launch_pause_e.ps1

   It starts `run_pause_e.py` through WMI with `HIP_VISIBLE_DEVICES=1`, its
   console in `C:\Users\momom2\wesnoth_runs\pause_e_20261219.console.log`,
   and refuses while a runner of pause A, C, D or E lives.
4. **A minute after the launch,** read the console log and `runner.log`
   (its line `pause E started at` names the three times; a line
   `run_pause_e.py: error:` means the runner refused its arguments, with
   nothing on the card and no `ENDED`).
5. **Wait for `CARD_DONE`, then `ENDED`** (its first word is the exit
   status), watching every few seconds.
6. **Then, before the STOP file goes,** from the same folder:

       C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe training\metrics\pause_e_20261219\run_pause_e.py --check-relaunch

   - **0:** clear, and the card probe read right (or no probe owed after
     `2 not started`). Its `note:` lines say whether `LEG_OPEN` or
     `LAUNCH_WAIT` stands: the relaunch is then serialized.
   - **4:** something stands first, each line with what to do; a line
     beginning `hold:` (P4's records) stands whatever is written, and the
     run session decides.
   - **6:** the card is not shown to compute. Relaunch nothing; the
     restart is the run session's to order.
7. **Send the result to the run session** ("What the result says"), and
   record it here and in the entry on `main`, with `results.json`,
   `summary.txt` and `order\verdict.json` copied into `result/`.

## Outputs

| File | What |
|---|---|
| `runner.log` | the runner's lines; `pause E started at` names the bound's times |
| `preflight.json` | the checks before the pause |
| `card_probe.log`, `relaunch_probe.log` | the card probe's runs |
| `order.log` | the order test's console |
| `order\` | its own folder: `verdict.json`, `labels.json`, each program's record and log, `reduce_api.log*`, and its `OPEN` or `FAULT` |
| `OPEN`, `NOT_ORDINARY`, `FAULT`, `CARD_DONE`, `ENDED` | as pause D's |
| `results.json` | the verdict and its fields, P4's records (`p4_records`, with its `cause` and `k3_not_shown_right`, and `no_mode_read_right`), the run's folder before and after, the probe, Windows since the pause began, what the environment lost |
| `summary.txt` | the result, with what the session does next |

## Exit status

| Status | Meaning |
|---|---|
| 0 | the order test gave its verdict (PASS, NOT INFORMATIVE or FAIL) |
| 2 | not started; the probe did not read right, not the card's way; or stopped (the order test's own stop, `ABORT`, a change in the run's folder or its processes) |
| 3 | no verdict (NOT RUN, INCOMPLETE), or the runner's own error ("the runner failed") |
| 5 | a fault |
| 4, 6 | `--check-relaunch` only: something stands first; the card is not shown to compute |

## Files

- `run_pause_e.py`: the runner, pause D's `run_pause_d.py` (as at
  1b9b63a0) with the order test as its one part.
- `e_checks.py`: the checks; pause C's and D's functions that read no
  pause's own constant taken as they are, the rest with pause E's
  constants; its own `clean_environ` and `run_folder_notes`.
- `e_readings.py`: how the order test's end and the run's folder are read,
  and `results.json` and `summary.txt`.
- `launch_pause_e.ps1`, `registration.md`.
- No file of pause C's or pause D's is changed.
- `tests/test_pause_e_20261219.py` (the harness: a fake order test at its
  path in a fake worktree, the probe and Windows stood in for: the order,
  the environment, the command, resets and HIP errors, survivors, the
  cuts, the minutes, the user's programs, a refused start),
  `tests/test_pause_e_ends_20261219.py` (each of its ends, P4's records on
  every end, the run's folder, the summary),
  `tests/test_pause_e_relaunch_20261219.py` (`--check-relaunch`'s exits and
  lines, P4's records read there with or without `results.json`, the STOP
  check, the process lists), `tests/test_pause_e_bound_20261219.py` (the
  bound, note 3's code at 51280120 and P4's rule against its
  `order_verdict.py`, the checks before the pause, the environment, the
  order test's own list).

## After three reviews (2026-12-19, before it ran)

- Note 3 moved from 1cfc0858 to 51280120 (its README, "After three
  reviews"): the STOP's prefix followed by no letter or digit, a display
  driver it cannot read refused, the speed case's warm-up copy and its cut
  inside a size, its lines printed escaped. The runner is pinned to it,
  and every line cited here is read at it.
- A FAIL with a wrong reading under `k3` holds the relaunch for the run
  session; one under `k0c3` alone asks for `LAUNCH_WAIT`, as before.
- `--check-relaunch` takes the runtime variables out of its environment
  before its probe, as the runner does before the first.
- Written down: the order test's reading of the user's programs fails
  open; a git call that hung would leave `OPEN`; the hold covers any
  pytest and any card job.

## After the fourth review (2026-12-19, before it ran)

Three gaps closed; note 3 is unchanged and still pinned at 51280120.

- **Partial runs.** P4's records were read only from a FAIL's
  `verdict.json`, so a reading already wrong under `k0c3` or `k3` was lost
  behind a stop, a refusal of a later program, INCOMPLETE, a fault, a cut
  or a runner killed, and the relaunch could go on in the mode that read
  wrong. They are now read on every end, by `order_verdict.py`'s own rule
  for a record ("P4's records, on every end"); a record that stands but
  cannot be read holds the relaunch.
- **The hold from `results.json` alone.** A runner that died after the
  order test wrote its records and before `results.json` left
  `--check-relaunch` with "no ENDED: write LAUNCH_WAIT" only, which cleared
  once written, and the teaching would have relaunched in `k3`.
  `--check-relaunch` now reads the records in `order\` itself every time;
  `results.json`'s flag holds too.
- **The bar's wording.** A slow first copy no longer decides the bar
  alone only for the 16 MiB size's own warm-up: a smaller size's warm-up
  over 12.5 ms still skips 16 MiB, leaving the bar unmet ("What the result
  says"); the summary names that skip.
- The hold's lines now begin `hold:` (the run session's rule: relaunch
  nothing on one), and the old FAIL-only reading (`wrong_under`) is gone.

## After the fifth review (2026-12-19, before it ran)

Note 3 is unchanged and still pinned at 51280120.

- **`k3` shown to read right** (which turns `k0c3` read wrong into
  `LAUNCH_WAIT` rather than the hold) asked only that both of `k3`'s
  records stand with nothing wrong. It now asks too that each pass the
  checks `order_verdict.py` makes of a record before its rule reads it
  (its run's exit, resets and driver starts in `labels.json`, its setting,
  its own count of resets, every case run): a record those checks reject
  holds, as an unread one does ("P4's records, on every end").
- **`results.json`'s hold** quotes the runner's reading then, and names a
  record that could not be read then and reads now; it still holds, for
  the run session to weigh.
- **The mirror's tests run in CI:** the suite job fetches 51280120, so the
  two tests that read note 3's file no longer skip there.
- The 16 MiB size's own warm-up past 200 ms still cuts it, now said beside
  "the warm-up kept apart" ("What the result says").

## Result

**Run on 2026-12-19, 10:14:04 to 10:18:27, in a stop of its own: exit 0
(read). The extended order test reads PASS on this driver: P1 to P4 all
held, nothing wrong in the copies-in-queue mode (`k0nosdma`) in 22,440
checks, while the control (`k0`, nothing waited) read wrong where the test
was built to see it. The run session's bar for pause F is met by two orders
of magnitude: the 16 MiB copy took 2.12 ms to the card and 1.50 ms to the
host at the slowest, against 200 ms. `--check-relaunch` exits 0 with a
fresh probe. Nothing asks for `LAUNCH_WAIT`.**

The records are in `result/`: the runner's `results.json` and
`summary.txt`, and the order test's `order/verdict.json`.

- **The stop.** The teaching ended at the STOP after step 4,519, at
  10:13:14 ("the tool stopped (exit 2) on the way to step 5000"). The
  STOP's text was "pause E, 2026-12-19: note 3's extended order test",
  written by the run's session at 10:10:07.
  - The run's session said "stopped" after reading, at 10:13:34, the STOP
    alone of the markers and no python process.
  - This session read again at 10:13:52: no process naming a run tool, no
    python process at all, the STOP alone (its text as above), and the
    output folder absent. The runner started at 10:14:04, 50 s after the
    tool's end.
- **The checks before the pause** passed with 36.0 min left: no tool
  alive; no display reset and no driver start in the hour before; note 3's
  worktree at 51280120 and clean. The teaching's last step (4,519, at
  10:11:01) read 905 MB held by the user's programs and 3,818 MB its own.
- **The card probe** read right in 2.3 s, with every launch waited for.
- **The order test** (`run_order_tests.py --run` from
  `exp/no-drain-mode` at 51280120) ran from 10:14:21 and ended rc=0 in
  234 s by its own count (246 s by the runner's), against a cut of 29 min.
  - Its settings ran in the registered order, `k0` last: `k3` (every
    launch waited), `k0c3` (copies waited, the run's mode), `k0nosdma`
    (`PAL_DISABLE_SDMA=1`, nothing waited: note 3's mode) and `k0`
    (nothing waited, the control).
  - No display reset and no driver start; Windows was read 24 times while
    it ran. The display driver was the same before its first program and
    after its last. No process was left alive, and neither its `OPEN` nor
    its `FAULT` stands. It wrote neither `LEG_OPEN` nor `LAUNCH_WAIT` in
    the run's folder.
- **Its reading, by its rule** ("What decides"), checks wrong of checks
  made, both programs of each setting together:

  | Setting | early | late | reduce | read |
  |---|---|---|---|---|
  | `k3` | 0 of 12,720 | 0 of 7,440 | 0 of 360 | 0 of 1,920 |
  | `k0c3` | 0 of 12,720 | 0 of 7,440 | 0 of 360 | 0 of 1,920 |
  | `k0nosdma` | 0 of 12,720 | 0 of 7,440 | 0 of 360 | 0 of 1,920 |
  | `k0` | 0 of 12,720 | 120 of 7,440 | 0 of 360 | 320 of 1,920 |

  - *P1 held:* `k0nosdma` read nothing wrong, in the order test and in the
    extended cases (fills, card-to-card copies, clones, sums, the
    reduction's fills, reads back).
  - *P2 held:* `k0`'s late temporary copy with an event read wrong 120
    times, so the test sees the overtaking it was built to see. `k0`'s
    reads back of 1 KiB and over read wrong in every trial of the cases
    predicted (`big1`, 80 of 80 for each of the two reads) and also of
    `small50` (80 of 80 each): recorded, not part of the rule.
  - *P3 held:* `k0`'s fills, copies, clones and sums read nothing wrong.
  - *P4 held:* `k3` and `k0c3` read nothing wrong, in both programs.
  - The reduction's fills were shown (`reduce_log`).
- **The copies' own time under `k0nosdma`**, past the warm-up (20 trials
  a size; mean and slowest):

  | Size | To the card | To the host |
  |---|---|---|
  | 64 KiB | 0.09 / 0.09 ms | 0.06 / 0.07 ms |
  | 1 MiB | 0.27 / 0.54 ms | 0.20 / 0.36 ms |
  | 16 MiB | 2.03 / 2.12 ms | 1.43 / 1.50 ms |

  The warm-up's 16 MiB copies took 2.34 ms to the card and 4.52 ms to the
  host. Under `k0c3`, the run's mode now, the same sizes read 0.18 and
  0.10 ms (64 KiB), 0.25 and 0.25 ms (1 MiB), and 1.88 and 1.51 ms
  (16 MiB): copies in the kernels' queue are no slower at 16 MiB and about
  half the time at 64 KiB. No size was skipped or cut by the 200 ms guard.
- **After it.** CARD_DONE at 10:18:17, ENDED at 10:18:27 ("0 read").
  `--check-relaunch` ended at 10:18:35 with exit 0: its probe read right
  in 2.4 s, and nothing of the pause stood ("clear"). That is 5 min 21 s
  from the tool's end at the STOP to the end of the check, against the
  bound's 45 min.
- **The hold.** No pytest, no card job and no CPU job of this session ran
  while the pause lived. The session's agents were building on other
  branches under a rule of no local process but git and ruff.
- **What follows, by ruling (c):** the result went to the run's session
  at 10:19. Pause F, note 3's speed check, can now be scheduled; its gate
  becomes "PASS on this driver, no driver start since, no `LAUNCH_WAIT`".
  The mode reaches the run only through a departure of its own, after
  pause F.
