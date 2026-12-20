# Pause F, 2026-12-19: note 3's speed check, in a stop of its own

This must be registered on `main` before anything here runs:
`docs/large_network_prereg_20261204.md`, the entry of 2026-12-19 "pause
F, note 3's speed check in a stop of its own". Its draft is
`registration.md` in this folder. This file is that entry's detail,
written on the branch `test/pause-f-20261219` before anything runs. Where
the two differ, the entry on `main` stands. The result goes into this
file and into that entry, whatever it says.

## Why

Note 3 of the staging study is the copies-in-queue mode
(`exp/no-drain-mode` at 73269ce1; its README is
`training/metrics/no_drain_20261219/README.md` on that branch). It would
run the teaching with `PAL_DISABLE_SDMA=1` and no wait from the runtime:
no copy engine, and every copy between the host and the card made in the
kernels' own queue.

This pause was first built on note 3 at 51280120. That commit branched
from `main` at 63c78b61 and held b4717c21's model and kernels, not the
run's code: it lacked departure 13 (9bb85614, the run's pin for steps
4,415 to 4,622), note 1 (the pass's forms departure 14 moved the run to,
at 554355c3, from step 4,623) and the teaching's EMA reading (`main`'s,
off by default and not in the run's pin). The first two change the copies
the mode acts on. So note 3 was merged with `main` at e3dbff8e (the merge
commit 7ed78859, then its README at c1744274, "Merged with main before
pause F"; after review, its README again and a test of the EMA reading's
read from the card in `tests/test_host_copy.py`, at 73269ce1), and this
pause is pinned to 73269ce1: its takes time the code the mode's departure
would change. Between 51280120 and 73269ce1, note 3's
programs (every file of `training/metrics/no_drain_20261219/` but its
README), `scripts/`, pause A's files and `wesnoth_ai/host_copy.py` are
unchanged (`git diff 51280120 73269ce1` touches none of them). So the
rule, the procedure, the forms pause E's order test read and every line
of them cited here are the same at both commits.

Pause E ran its extended order test in a stop of its own on 2026-12-19,
10:14 to 10:18. It read PASS on this driver, and it met the run session's
bar for this pause: the 16 MiB copy took at most 2.12 ms to the card and
1.50 ms to the host under `k0nosdma`, against 200 ms (pause E's README,
"Result"). By ruling (c), that result is what schedules this pause.

The speed check is the second reading. It asks whether a teaching step is
faster in the mode than in the run's own mode (departure 11: the copies
waited for), and whether the step's gradient is the same. Only a decision
of ADOPT lets the mode's departure be written, and even then that
departure takes effect only on its own conditions. Nothing in this pause
changes the run.

## The run session's conditions and rulings

The run session set seven conditions for pause C, and they hold here. On
2026-12-19 at 03:10 it ruled for pauses E and F, as note 3's README quotes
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

1. **Condition 1, as ruling (a) words it for this pause.**
   - **The order test has read PASS on this driver.** Pause E's
     `order\verdict.json` reads PASS. The runner checks it before the
     pause (verdict PASS, its end recorded, the bar met, the display driver
     the one it recorded and no start of it since). The speed check
     checks it again at its own gate: the records read PASS again, the
     display driver now is the one the order test recorded before its
     first program and after its last, no start of the display driver has
     been logged since the order test ended, and there is no
     `LAUNCH_WAIT` (`order_test_refusal`, `speed_check.py` lines 267 to
     298 at 73269ce1).
   - **The one departure from condition 1 as pauses C and D read it:**
     the speed check's six takes run with their launches not waited for
     ("Every launch, and the one departure").
   - **Neither way runs stages from `s5L` on.** In the old way the copies
     wait (`AMD_SERIALIZE_COPY=3`, the run's own mode since departure 11).
     In the new way there is no copy engine at all (`PAL_DISABLE_SDMA=1`),
     and the copies from the host still wait in the code (note 3's
     `host_copy.py`). No `k0` runs: the speed check has no such setting.
   - **What follows on the card.** Nothing follows the takes but
     `--check-relaunch`'s probe, whose launches wait.
   - **Any end not ordinary means `LAUNCH_WAIT`** ("Stops").
   - **No new kernel runs.** The takes run the teaching's own pass with
     the project's kernels, as they stand in note 3's tree. In the
     library, note 3 changes only `wesnoth_ai/host_copy.py`. It also
     changes `tools/pg_teach.py` and `tools/pg_game_pass.py`, four lines
     each, so that their copies to the host go through `to_host`.
   - **Note 3's tree is the run's code after departure 14.** 73269ce1
     holds `main` at e3dbff8e, and so 554355c3, the commit departure 14
     moved the run to at step 4,623 (2026-12-19, 13:20:59; the teaching's
     `runner.log` says "code 554355c3, copies waited for"): 9bb85614's
     model and kernels (departure 13, the run's pin for steps 4,415 to
     4,622) with note 1's pass, which loses 14
     card-to-card copies a time step in `wesnoth_ai/own_loss.py`,
     `wesnoth_ai/pg_loss.py` and `tools/pg_game_pass.py`. `git diff
     9bb85614 73269ce1` touches none of `model.py`, `packed_trunk.py`,
     `fp16_weights.py`, the `hip_*.py` files nor `rust/`. Beyond 554355c3
     it holds the teaching's EMA reading, off by default and never
     constructed by the takes, and note 3's own changes. So the takes run
     the run's present code with note 3's changes: the code the mode's
     departure would change ("No call near 2 s").
2. **No call near 2 s, the card's counters before each part, no start on
   the user's card:** see "Every launch, and the one departure", "Before
   and after the speed check", and "What runs, in order", step 3.
3. **Pause A's kill criteria:** see "Stops". A display reset, a driver
   start, a HIP error, a crash, a hang or a survivor is a fault. After one,
   nothing more runs on the card, and the restart is the run session's to
   order.
4. **A fresh probe after the last part:** `--check-relaunch` ("Running
   it", step 6).
5. **The bound,** 45 minutes from "stopped": see "The bound", with the
   75-minute rule.
6. **The pinned worktree:** no part reads it ("The pinned worktree").
7. **The STOP,** "pause F, <date>:", written after "registered on main, CI
   green": "Running it", step 1. The runner takes "pause F" with any date,
   and no other pause's STOP. The speed check makes the same check
   (`--stop-prefix "pause F"`, with no letter or digit right after it).
- **(b), the run's folder:** see "The run's folder". The speed check
  writes `LEG_OPEN` and `LAUNCH_WAIT` there under note 3's code
  (`check_marks.py` at 73269ce1). The runner writes nothing there; it
  compares the folder before and after the speed check. `--check-relaunch`
  says when either file stands, and removes neither.
- **(c), the gate:** "PASS on this driver, no start of the display driver
  logged since, no LAUNCH_WAIT". This is the speed check's own gate at
  73269ce1. The runner's checks before the pause read pause E's verdict
  too.
- **(d), when:** see "When and where".

## When and where

- **When:** at a stop of the run's session's choosing, not while a leg's
  match plays, once this pause's entry is on `main` and this branch's CI
  is green. More precisely:
  - after the teaching has stopped at a step's edge on a STOP file in its
    folder whose text begins with `pause F` (a STOP the run writes for a
    fault, another pause's or a departure's is never taken for it), and
    its programs have exited;
  - before it is started again.

  The runner refuses to start otherwise.
- **Read:**
  - the run's folder
    `C:\Users\momom2\wesnoth_runs\large_network\teaching`: its STOP,
    `LAUNCH_WAIT`, `LEG_OPEN` and `log.jsonl`'s last step. The speed
    check also reads its `state.pt` and `config.json`, read only;
  - the simple loop's folder `C:\Users\momom2\wesnoth_runs\simple_loop`
    (the stored games of rounds 609 to 1027, which the takes replay);
  - pause E's `order\` folder,
    `C:\Users\momom2\wesnoth_runs\pause_e_20261219\order`;
  - note 3's worktree `C:\Users\momom2\wt\note3`.

  The runner writes nothing in any of them. The speed check writes
  `LEG_OPEN` and `LAUNCH_WAIT` in the run's folder, as ruling (b) allows
  ("The run's folder").
- **Outputs:** `C:\Users\momom2\wesnoth_runs\pause_f_20261219\`, which
  must be absent or empty. If a start is refused before anything ran, the
  next start moves that folder's contents aside into `refused_<time>\`.
  The runner refuses an `--out` inside any folder it reads.

## What runs, in order

The runner is `run_pause_f.py`, run from this worktree
(`C:\Users\momom2\wt\pausef`) with the repository's CPU venv. It is pause
E's runner with one part, the speed check, in place of the order test. In
order:

1. **Its environment.** As pause E's (`f_checks.clean_environ`, pause E's
   function): it takes every variable of the GPU runtimes and torch's
   allocator out of its own environment, except `HIP_VISIBLE_DEVICES` and
   `HIP_PATH*`. `results.json` names what it took out.
   - The speed check gives each take exactly its way's variables
     (`tool_env`, `scripts/local_machine.py` at 73269ce1).
   - Each take refuses to run under any of note 3's
     `RUNTIME_MODE_SETTINGS` other than its way's. So a variable left in
     the runner's environment would otherwise end the check as NOT RUN.
2. **Its clock.** `runner.log`'s line `pause F started at` names three
   times: when `CARD_DONE` must stand (36 minutes from the runner's
   start), when `ENDED` must stand (2 more), and when `--check-relaunch`
   must end (3 more).
3. **The checks before the pause** (`f_checks.preflight`; "Stops"), then
   **the user's programs**: if the card is theirs, or its counters cannot
   be read, the pause ends at once (exit 2) with nothing on the card, and
   waits for a later stop.
4. **The card probe** (pause C's `card_probe.py`), run once, and started
   only with 33.3 minutes left. If it does not read right, the speed check
   does not run.
5. **The speed check,** started only with 31 minutes left and the card
   free. It is cut at what is left less 2 minutes, and at 34 minutes at
   most: at least 29 minutes, about 33.7 when it starts about 20 s in
   ("The bound").
6. **`CARD_DONE`**, once no process of the pause is alive.
7. **On the CPU,** within 2 minutes: one reading of Windows since the
   pause began, the takes the speed check recorded (whatever ended it),
   `results.json`, `summary.txt` and `ENDED`.

### Before and after the speed check

As pause E's (its README, "Before and after the order test"):

- **The user's programs** (pause C's `card_theirs`):
  - an engine at 25% or more, or 3,600 MB held by other programs, counts
    as theirs;
  - a counter that cannot be read counts as theirs;
  - a reading that says the card is theirs is taken again 10 s later, and
    the second reading decides.
- **Before the speed check,** in order:
  1. the minutes left (31), with no query of Windows;
  2. the run's folder: the pause's STOP, no `LAUNCH_WAIT`, no `LEG_OPEN`;
  3. no tool of the run alive ("What the process list matches");
  4. no display reset or driver start since the pause began, both counts
     readable;
  5. no `ABORT`;
  6. the user's programs;
  7. the minutes again.

  Then the run's folder is read as it stands: its STOP's text,
  `LAUNCH_WAIT`'s and `LEG_OPEN`'s, each or none.
- **While it runs,** every 2 s:
  - the processes under the runner are recorded. Each take is a process
    of the speed check's, with three replay processes of its own; the
    speed check's sampler of the card's engines starts PowerShell
    queries;
  - what its logs gained is read: its console `speed.log`, and the `.log`
    files in `speed\` (its takes' `takes.log`, and its `run_tool`'s
    `runner.log`). A HIP error's text there ends it at once, with its
    process tree killed, and ends the pause with a fault;
  - every 10 s, Windows' display resets and starts of the display driver
    since the pause began are read in the runner's process (pause D's
    `card_events_now`). A count above 0 ends it the same way;
  - an `ABORT` file is looked for.

  The user's programs are the speed check's own to read (its exit 2).
  That reading fails open: it is `scripts/gpu_yield.py`'s own, which
  takes a counter it cannot read for a free card. It is taken once before
  its first take, and every 30 s while a take runs. The reading that
  fails closed is the runner's, once, before the speed check starts.
- **After it,** whatever ended it:
  1. its processes get 8 s to be gone (one left is a fault, and there is
     no `CARD_DONE`);
  2. the run's folder is read again and compared ("The run's folder");
  3. `CARD_DONE`;
  4. Windows since the pause began, read once;
  5. its end ("How the runner reads the speed check's ends");
  6. the takes it recorded (`f_readings.read_takes`), on every end, with
     whether the old takes repeated their loss and sums ("The takes, on
     every end").

## Every launch, and the one departure

- **The probe** waits at every launch: pause C's `probe_env`,
  `AMD_SERIALIZE_KERNEL=3`, with no `AMD_SERIALIZE_*` or `AMD_LOG*`
  inherited. `--check-relaunch` first takes the runtime variables out of
  its own environment (`clean_environ`), so its probe runs under the same
  environment as the first, whoever runs it.
- **The speed check** is started through `run_tool(...,
  serialize=False)` (`run_pause_f.py`, `Pause.tool`), as pause E started
  the order test. Its step line in `runner.log` says "unserialized". The
  runner's environment holds `HIP_VISIBLE_DEVICES=1` and no other GPU
  runtime variable (step 1).
- **Each take** runs in a fresh process under its way's settings alone,
  in the order old, new, new, old, old, new (`speed_rule.ORDER`):
  - old: `--wait-copies-only`, `AMD_SERIALIZE_COPY=3`, every copy waited
    for, as the run teaches now;
  - new: `--copies-in-queue`, `PAL_DISABLE_SDMA=1`.

  In neither way do the launches wait. **This is the one departure from
  condition 1 as pauses C and D read it**, which ruling (a) allows once
  the order test has read PASS on this driver. A test runs the speed
  check's stand-in with each of note 3's `RUNTIME_MODE_SETTINGS` and
  other runtime variables in the runner's environment, and finds none of
  them in its own.
- **No call near 2 s:**
  - Each take runs the teaching's own pass, on one group of at most 200
    time steps (`MAX_TIME_STEPS`, line 112), with its layers kept
    together as the run keeps them. The pass and kernels are note 3's
    tree's: the run's code after departure 14, with note 3's
    `host_copy.py` and its `to_host` reads in `tools/pg_game_pass.py` and
    `tools/pg_teach.py` ("How each is met", condition 1).
  - The run taught on 9bb85614's model and kernels in the old way
    (copies waited for, launches not) for steps 4,415 to 4,622
    (2026-12-19, 07:06 to 13:20; `runner.log` says "code 9bb85614,
    copies waited for"), with its layers together at every step. It has
    taught on 554355c3 since step 4,623 (departure 14), the same model
    and kernels with note 1's pass. The figures here are read to step
    4,606, all on 9bb85614. Its groups there are larger than
    any take's: to step 4,606 (12:55), 128 of its 192 steps took more
    than 200 time steps, up to 1,066 time steps in a step (step 4,514),
    and its longest step took 395.8 s (step 4,571, 683 time steps).
    Windows' System log holds no display reset (event 4101) since 06:48,
    when the teaching stopped for departure 13 (read at 12:58). On groups
    of at most 200 time steps it took 0.124 to 0.388 s a time step (64
    steps, median 0.306).
  - Note 1's forms ran on the card in pause D (2026-12-19, 06:49 to
    06:55), exact, on one group of 167 time steps with every launch
    waited for, against b4717c21's code (pause D's README, "Result" and
    "What it does not show"). They remove 14 card-to-card copies a time
    step and add three one-element fills, so the longest call stays
    departure 13's: dq launches of at most 4.4 ms measured (departure 14,
    "No call near 2 s"). Since departure 14's move (step 4,623), the
    run's own steps run the takes' code but for note 3's `host_copy.py`
    and its `to_host` reads.
  - The takes' reads and writes of the weights are those of a teaching
    step (`to_host`, `copy_into`).
  - Under `k0nosdma`, the order test timed the largest copy it measured,
    16 MiB, at 2.12 ms.
- **The machine is held awake** by the runner and by the speed check
  (`keep_awake`). Each is a request of its own thread's that ends with its
  process.

## The card probe

Pause C's `card_probe.py`, run by pause C's `checks.run_probe`, unchanged
(pause D's README, "The card probe"). It runs once in the runner before
the speed check (`card_probe.log`), and once in `--check-relaunch` after
it (`relaunch_probe.log`).
- An end that may be the card's is a fault: a survivor, a HIP error's
  text, no end within 120 s, or a crash's status.
- Any other end that is not the probe reading right stops the pause (exit
  2, `NOT_ORDINARY`).

## The speed check (expected 14 to 22 minutes; note 3's estimate is about 30)

    <ROCm python> training\metrics\no_drain_20261219\speed_check.py --run C:\Users\momom2\wesnoth_runs\large_network\teaching \
        --stop-prefix "pause F" --games-run C:\Users\momom2\wesnoth_runs\simple_loop --rounds 609 1027 \
        --order-test C:\Users\momom2\wesnoth_runs\pause_e_20261219\order --out C:\Users\momom2\wesnoth_runs\pause_f_20261219\speed

This is the command note 3's README registers ("Running them"). It runs
from `C:\Users\momom2\wt\note3` at 73269ce1, which is its working folder.
`--python` is left at its default, the interpreter that runs it (the ROCm
venv's), and `--workers` at 3 replay processes. Its six takes are each cut
at 15 minutes (`CUT_MIN`, line 113). In short (its docstring and note 3's
README give the rest):

- **Its refusals** (exit 2, "not started: ...", line 386; nothing runs on
  the card):
  - a checkout under the pinned root;
  - an output folder in the run's folder or under the pinned root, or one
    that is not empty;
  - the run's STOP not standing, or not beginning with `--stop-prefix`
    followed by no letter or digit;
  - `LEG_OPEN` or `LAUNCH_WAIT` standing (`LAUNCH_WAIT` in `refusal`,
    lines 313 and 314; `LEG_OPEN` in `check_marks.marks_refusal`);
  - a tool of its list alive outside its own tree and its ancestors
    (pause A's `tools_alive` with note 3's names, `check_marks.py` lines
    75 and 76);
  - its gate on the order test (`order_test_refusal`, lines 267 to 298):
    the order test's records not reading PASS again, its `verdict.json`
    not PASS or with no end, the bar unmet, the display driver unreadable
    or changed since the order test, or a start of the driver since the
    order test ended (or a count that could not be read).

  If the user's programs hold the card, it prints "not started, the card
  is the user's (...)", line 394.
- **Its marks** (`check_marks.open_marks`, line 399):
  - `LEG_OPEN` is created in the run's folder and never written over. Its
    second line is "the copies-in-queue speed check
    (training/metrics/no_drain_20261219/speed_check.py, out <its
    folder>)";
  - then its own `OPEN` goes in its folder;
  - before each take it reads both again. It starts no more takes when
    the STOP is no longer the pause's, or `LEG_OPEN` is not its own
    ("stopped before take <n>: ...", line 412).
- **After each take** it waits 10 s (neither way's launches wait), then
  reads the display resets (strict) and the starts of the driver since the
  take began (lines 421 and 425).
- **Its ends:**
  - **5, a fault** (lines 427 to 429; `fault`, lines 320 to 327): a take
    that failed or was cut, a take stopped for the user's programs past
    half its cut (`suspect_stop`, lines 427 and 428), or a reset or driver
    start after one. It writes `FAULT` in its folder, appends the same
    text to the run's `LAUNCH_WAIT`, and removes its `OPEN` and its own
    `LEG_OPEN`;
  - **2, an ordinary stop.** Its `OPEN` is removed, and so is its own
    `LEG_OPEN` (another's is left standing). The lines are "stopped at
    take <n> (<why>)" for the user's programs (line 433), and "take <n>
    (<way>) was not run (takes.log)" for a take that refused or could not
    run (line 435);
  - **0, a decision.** `result.json` holds `speed_rule.decide`'s result
    and the six takes (line 446), and both marks are removed (line 450).
    It prints the decision.

  A check that is killed, or ends in a traceback after its marks, leaves
  its `OPEN` and its `LEG_OPEN`.

### How the runner reads the speed check's ends

First come the ends the runner reads itself (`Pause.tool`), in this
order. They are the same as pause E's:

| What the runner finds | Verdict | Pause's exit |
|---|---|---|
| a process of it still alive 8 s after its end | FAULT, and no `CARD_DONE` | 5 |
| a display reset or a driver start since the pause began, in the one reading after `CARD_DONE` | FAULT | 5 |
| a HIP error's text in its console or a take's log, or a HIP error or a reset the poll saw (it was then killed on sight) | FAULT | 5 |
| `ABORT` read after it wrote its own `FAULT` and before it exited | FAULT, with its `FAULT`'s text | 5 |
| `ABORT` while its takes ran: its `OPEN` stands, or its own `LEG_OPEN` stands in the run's folder with its `OPEN` gone (a kill between `open_marks`' two writes, or `close_marks`' two removals) | STOPPED, and `NOT_ORDINARY` | 2 |
| `ABORT` before its marks (no `OPEN` of its own, no `LEG_OPEN` of its own) | STOPPED, ordinary | 2 |
| a status over 255 or below 0 (a crash) | FAULT | 5 |
| still alive at the runner's cut (its `LEG_OPEN` stays) | FAULT: it may have hung | 5 |

Then comes its own end (`f_readings.read_speed`), in this order:

| What the runner finds | Verdict | Pause's exit |
|---|---|---|
| its `FAULT`, or its exit 5 | FAULT, with `FAULT`'s text, and whether the run's `LAUNCH_WAIT` holds it ("appended") or the session must write it | 5 |
| its `OPEN` standing after its end (any exit) | FAULT: its takes ended without it reading their end | 5 |
| its own `LEG_OPEN` standing in the run's folder after its end | FAULT: the same, seen from the run's side | 5 |
| exit 0 with ADOPT, OPEN or DO NOT ADOPT in `result.json` | that decision | 0 |
| exit 2 with no `result.json`, its console saying "not started, the card is the user's (" or "stopped at take <n> (" | STOPPED | 2 |
| exit 2 with no `result.json`, "stopped before take <n>: ": the run's STOP or its `LEG_OPEN` changed under it | STOPPED, and `NOT_ORDINARY` | 2 |
| exit 2 with no `result.json`, otherwise (a refusal, its gate on the order test among them, or "take <n> (<way>) was not run") | NOT RUN | 3 |
| any other end: exit 0 without a decision in `result.json`, exit 2 beside `result.json`, exit 1 (a traceback), any other status | FAULT: none of its own ends (note 3's README, "After a fault") | 5 |

Every FAULT, and every end not read as ordinary, goes to `NOT_ORDINARY`.

### The takes, on every end

Each take appends its row to `speed\takes.jsonl` at its end
(`speed_check.py`, `worker`), before the speed check goes on to the next
take. A stop, a refusal of a later take, a fault or a cut leaves no
decision, but the rows stand. So the runner reads them on every end
(`f_readings.read_takes`, called in `Pause.run` after the reading of
Windows). It reads:
- each take's way, its settings (and whether they are exactly its way's),
  its seconds (gradient, reads, writes), its group, its loss's and sums'
  bits and its time;
- whether the ways so far follow `speed_rule.ORDER`;
- whether the old takes, two or more, read the same loss and sums to the
  bit (`f_readings.old_takes_repeat`);
- any line it cannot read.

They are informative only: a decision reads all six, and only
`speed_rule.decide` makes it. `results.json` keeps them, and
`summary.txt` lists them.

One reading of them is not informative only. The old takes are the run's
own mode (copies waited for, launches not), and in pauses C and D that
way's takes repeated their loss and sums to the bit (pause C's README,
"Result": "repeated within each way"; pause D's: the same in all five
takes). Old takes that do not repeat them are a reading of the mode the
run teaches in, whatever the decision or the end. The runner records
them in `NOT_ORDINARY`, so `LAUNCH_WAIT` goes in before the teaching goes
on, and the run session rules on that reading: pause E answered its own
mode reading wrong (`k0c3`, `e_readings.p4_ruling`) with `LAUNCH_WAIT`
too. `summary.txt`'s next step says so. A new take's
difference is the rule's to read (exact `no`), not this.

## The run's folder (ruling (b))

- **The speed check writes there,** under note 3's code:
  - `LEG_OPEN`, while its takes run. It is created only under the
    pause's STOP and only when none stands, and its end removes it only
    when it holds its own text;
  - on a fault, its `FAULT`'s text appended to `LAUNCH_WAIT`.

  Nothing of it removes `LAUNCH_WAIT` or the STOP (`check_marks.py` at
  73269ce1).
- **The runner writes nothing there.** It reads the folder before the
  speed check and after it (`e_readings.run_folder`,
  `f_readings.run_folder_after`):
  - **its own `LEG_OPEN` left** (the second line names the speed check
    and this pause's `speed\` folder) means the speed check did not read
    its takes' end: a fault (above). The legs' next start turns it into
    `LAUNCH_WAIT` (`scripts/teach_legs_local.py`, `Legs.close_open_leg`),
    and the relaunch is serialized;
  - **`LAUNCH_WAIT` appended with its `FAULT`'s text** is recorded
    ("appended");
  - **anything else is `NOT_ORDINARY`**, since something of the run may
    have run beside the pause: a `LEG_OPEN` that is not its own,
    `LAUNCH_WAIT` written or changed other than with its `FAULT`, or the
    STOP changed.
- **`--check-relaunch` says when `LEG_OPEN` or `LAUNCH_WAIT` stands**
  (`f_checks.run_folder_notes`), whatever its exit, and removes neither:
  - a line beginning `note: LEG_OPEN stands` says whose it is, and that
    the relaunch will be serialized;
  - a line beginning `note: LAUNCH_WAIT stands` says the relaunch will be
    serialized, and that removing it is the run session's, once its cause
    is found and recorded.

  The speed check's own `LEG_OPEN` holds the relaunch (4) until
  `LAUNCH_WAIT` stands. Another's is said, and does not hold it by
  itself.

## The bound

Counted from the run's session's "stopped":
- the pause is launched within 3 minutes;
- 1 minute for the runner's start and this session's noticing `ENDED`;
- `CARD_DONE` within 36 minutes of the runner's start;
- `ENDED` within 2 more;
- `--check-relaunch`, started on `ENDED`, ends within 3 more.

3 + 1 + 36 + 2 + 3 = 45, the run session's bound: pause D's split, kept.
`tests/test_pause_f_bound_20261219.py` asserts the arithmetic below from
the code's constants, and reads the timeouts it counts from the modules.
Where the clone holds 73269ce1, it also reads note 3's code for what the
runner counts of it.

| Piece | At most | Expected |
|---|---|---|
| The checks before the pause | 10.3 min: pause D's 8.3 (3 git calls of 20 s, each with 4.5 s to end its process tree; the wheel, `kernel_status.py`, 60 s and 4.5 s: the takes replay the stored games through the Rust core; Windows' last hour, two queries of 120 s and one of 120 s), and the starts of the display driver since the order test ended (one query of 120 s). The order test's `verdict.json` is a file read, and the display drivers a read of the registry in the runner's process | under 30 s |
| The user's programs at the start | 1.5 min: two readings 10 s apart, each two queries of 20 s | about 2 s |
| The card probe | 2.3 min: 120 s, two graces of 5 s, a settle of 10 s | about 15 s |
| The reads again before the speed check | 7.5 min: Windows (6 min), the user's programs (1.5 min) | a few seconds |
| The speed check | its cut: what is left less 2 min, and 34 min at most (the pause's whole length less the 2). It starts only with 31 min left, so at least 29 | 14 to 22 min |
| Kept with its cut | 2 min: `run_tool`'s two git calls of 30 s before its cut's clock starts, the kill's two graces of 10 s and 8 s for its processes to be gone, 88 s; the other 32 s for what no timeout of its own bounds: the runner's reads between the cut's reckoning and `run_tool`'s start (the run's folder, `OPEN`, the process list), and the process lists' passes after the kill, about 1 to 2 s each | about 10 s |
| From `CARD_DONE` to `ENDED` | 2 min: a settle of 10 s, one reading of Windows given up at 100 s, 10 s for the takes and the records | about 15 s |
| `--check-relaunch`, from `ENDED` | 3 min: the user's programs (two queries of 20 s), the probe (120 s and its graces), 10 s for the lists | about 30 s |

- **The speed check's expected time.** Each take costs two gradients of
  the group (an untimed warm-up, then the timed one) and about 40 s more:
  its process's start and load, the replay, the reads and writes, the
  comparisons and Windows' readings after it. So each take costs about
  2·r·T + 40 s, where r is the seconds a time step and T the time steps
  in the group.
  - At the run's own rate in the old way, on the code whose model and
    kernels the takes run (9bb85614, steps 4,415 to 4,606 in
    `log.jsonl`: its 64 steps of at most 200 time steps, a median of
    0.306 s a time step on a median group of 160), the six takes take
    13.8 minutes.
  - At note 3's figure of 0.44 s a time step (every launch waited for),
    on a group of the most the check takes (200), they take 21.6 minutes
    (`SPEED_EXPECTED_MIN`). The run's slowest such step, 0.388 s a time
    step (step 4,439), gives 19.5 on 200: under that top, which stays.
  - Pause D's take, every launch waited for, took 64.06 s on 167 time
    steps (its README, "Result"; `PAUSE_D_TAKE`). Scaled to 200 time
    steps, the six take 19.3 minutes, inside the range.
  - Note 3's own estimate is "about 30 minutes". A new way twice as slow
    as the old would take 18.7 minutes at the run's rate on 160 time
    steps, or 30.4 at note 3's on 200: inside the usual cut of about
    33.7, but not the least cut of 29.
- **Why 34 and 31 rather than pause E's 29 and 30.5.** Pause E's order
  test was expected at 10 to 15 minutes, so its fixed 29 was twice its
  top. Here the expected top is 21.6.
  - The speed check starts only with 31 minutes left, so its cut is at
    least 29 (31 less the 2 kept with it): 1.3 times that top.
  - It is cut at what is left less 2, and at 34 at most, the pause's
    whole length less the 2: so the cut leaves the 2 minutes whenever it
    starts, with no premise on how long the checks and the probe took.
  - When Windows answers, it starts about 20 s in and is cut at about
    33.7 minutes. That leaves room for note 3's estimate.
  - Either way, `CARD_DONE` stands within 36 minutes.
- **The speed check's own cuts do not bound it within the pause,** so the
  runner's cut does, and **a cut is a fault**. Its worst case has every
  one of its own queries at its timeout (`SPEED_EACH_S`, `SPEED_START_S`,
  `SPEED_END_S`):
  - before its first take: 280 s. That is the driver's starts since the
    order test ended (120 s, its gate), the user's programs (`GpuYield`'s
    two samplers of 60 s), and 40 s for its start, its imports (no torch:
    torch loads in each take) and its records;
  - for each of its six takes: 1,470 s. That is `run_tool`'s two git
    calls of 30 s, its cut of 900 s, a poll of the user's programs begun
    just short of it (120 s), the kill's two graces of 10 s, a settle of
    10 s, the display resets (two queries of 120 s) and the driver's
    starts (one of 120 s);
  - after its last take: its sampler of the card's engines joined (60 s)
    and its decision.

  That is 280 + 6 × 1,470 + 60 = 9,160 s, 153 minutes: far past the
  pause.
  - One take's own latest end, with the start's 280 s, is 1,750 s (29.2
    minutes), within the usual cut of about 33.7 (2,020 s). With only the
    start's 40 s (its queries answering), it is 1,510 s, within the least
    cut of 29 (1,740 s).
  - A take that hangs is cut by the check at its own 15 minutes and read
    as a fault (its `FAULT` and `LAUNCH_WAIT`). Its queries answering,
    take k's end then comes 40 + (k − 1)·e + 930 s after the check's
    start, e being a take's expected cost (137.9 s at the run's rate on
    160 time steps, 216 s at note 3's on 200). At the run's rate, any of
    the six ends so before even the least cut (take 6 at 1,660 s). At note
    3's, the first five do before the usual cut (take 5 at 1,834 s), and
    the first four before the least (take 4 at 1,618 s). A later hang
    meets the runner's cut first. Either way it is a fault.
- **With every query answering just short of its timeout,** the checks
  and the user's programs take 11.8 minutes, which leaves 24.2. That is
  under the probe's and the speed check's 33.3, so neither runs, and
  `CARD_DONE` follows at once. Were the probe run, the reads before the
  speed check would bring the total to 21.6 minutes, which leaves 14.4 of
  its 31. A query that does not answer by its timeout refuses the start
  there (`2 not started`).
- **When Windows answers,** the speed check starts about 20 s in, with
  about 35.7 minutes left, and is cut at about 33.7. Expected from the
  launch to `ENDED`: about 15 to 23 minutes.
- **The runner's own `run_tool` git calls** (`code_version`) get 30 s
  each from `subprocess.run`, whose timeout ends git itself, as in pause
  E. Were a process git started to hold its output open, the runner would
  wait there, before the speed check, with nothing of the pause on the
  card. The pause's `OPEN` would then stand past `CARD_DONE`'s time, and
  the pause would read as faulted. That errs on the safe side.
- **The speed check's own `run_tool` git calls,** two before each take,
  are the same calls in note 3's `scripts/local_machine.py`. Held open
  there, the speed check would wait between two takes, with no take on
  the card and its `LEG_OPEN` standing, until the runner's cut, which
  reads it as a fault. That errs on the safe side too.
- **With no `CARD_DONE` by its time,** treat the pause as faulted, unless
  `ENDED` begins `2 not started` (nothing ran on the card).
- **At 75 minutes from "stopped" with no word,** the run's session does
  not relaunch on the process list alone.
  - If a program of the pause is alive (a python process whose command
    line names `run_pause_f`, `speed_check`, `card_probe` or
    `pause_f_20261219`), it messages this session and waits.
  - Otherwise it runs, from `C:\Users\momom2\wt\pausef`:

        C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe training\metrics\pause_f_20261219\run_pause_f.py --check-relaunch

    and follows its exit:
    - **0:** relaunch (serialized if a `note:` line says `LEG_OPEN` or
      `LAUNCH_WAIT` stands);
    - **4 for a process alive or the user's card:** wait and run it
      again, whatever else it says;
    - **4 for a marker** (the pause's or the speed check's `OPEN`,
      `NOT_ORDINARY` or `FAULT`, its own `LEG_OPEN`, or the runner's end
      unread): write `LAUNCH_WAIT` with the text it prints, then run it
      again and relaunch on 0;
    - **6:** relaunch nothing. The STOP stays, and a restart is the run
      session's to order.

## What decides (note 3's own rule, registered on its branch before it runs)

From note 3's README ("The speed check") and `speed_rule.py` at 73269ce1.
Each take's seconds are its timed part: the group's gradient, plus the
step's reads and writes of the weights.

- **exact:**
  - the loss and sums are the same to the bit in all six takes;
  - no parameter that the old way repeats to the bit differs in any bit
    anywhere;
  - a parameter the old way does not repeat, and the token row every
    position reads, may differ in the new takes as much as in the old
    takes (the token row also up to 32 float32 spacings).

  The answer is `yes`, `open` (past the old way's spread only) or `no`.
- **acts:**
  - `no` when a new take shows the `copy` engine busy, or when the takes'
    use of the main memory the card reads through rose over a new take's
    timed gradient (a spill out of the card's memory);
  - `yes` when neither shows in a new take and an old take shows the copy
    engine busy;
  - `not shown` otherwise.
- **faster:** the new mode's mean seconds a take are at least 2.0%
  (`MIN_GAIN`) below the old mode's, and the gap is larger than the spread
  of either way's three takes. The answers are `faster`, `faster, under
  the bar`, `slower` or `not resolved`.
- **ADOPT** when exact is `yes`, acts is not `no`, no old take spilled,
  and the new mode is faster.
- **DO NOT ADOPT** when exact is `no`, acts is `no`, or the new mode is
  slower by more than the spread.
- **OPEN** otherwise, including a spill in an old take only.

### What the result says

`summary.txt` and the message to the run session give:
- the decision;
- exact, with the parameters that differ where the old way repeats, those
  past the old way's spread, and whether the loss and sums were the same;
- acts, with the copy engine's busiest share in each take, the takes'
  rise in shared memory, and whether an old take spilled;
- faster, with each take's seconds by way, the two means, the time saved
  against the bar of 2%, the spread within a way, and each way's parts
  (gradient, reads, writes);
- the group (chunk, group, time steps, decisions) and the takes recorded,
  each under its way's settings or not, in the registered order or not;
- what the speed check left in the run's folder, and whether `LAUNCH_WAIT`
  stands or is owed. Its last line is one of: `LAUNCH_WAIT stands in`
  (with what else stands); `LAUNCH_WAIT before the teaching goes on:`,
  naming each mark that asks for it (the pause's and the speed check's
  markers, and the speed check's own `LEG_OPEN` in the run's folder); or
  `Nothing of this pause asks for LAUNCH_WAIT`. A line before it says
  when a start of the display driver is named, and that the order test
  then runs again first.

## What the session does with each outcome

| Verdict | Then |
|---|---|
| ADOPT | the result goes to the run session. The mode's departure drafted in note 3's README ("The mode's departure (draft, not in effect)") may then be written into the prereg, and it takes effect only on its own conditions ("Before it takes effect"). Nothing here changes the run |
| OPEN | recorded; the mode is not used (if an old take spilled, the old way's timing was not its own) |
| DO NOT ADOPT | recorded; the mode is not used. The cause is read (the parameters that differ, the copy engine's use or the spill, the slower takes) before it is tried again |
| NOT RUN | its end (`speed.log`, `speed\takes.log`) is read. A refusal at its gate (the order test no longer PASS on this driver, a start of the display driver since, its bar) means the order test runs again first, in a pause of its own. A take that refused because the chunk held no group of at most 200 time steps from the teaching's next on ("chunk <n>'s <m> groups hold none to take", `speed_check.py` lines 193 to 196) means a later stop earlier in a chunk ("Running it", step 1). Otherwise it runs again in a later pause |
| NOT STARTED, or STOPPED | run in a later pause (after a change to the run's folder, once that change is explained) |
| FAULT, `NOT_ORDINARY`, an `OPEN` or its own `LEG_OPEN` left | `LAUNCH_WAIT` before the teaching goes on. The speed check appends its own `FAULT`'s text; the session writes it for every other mark, with the text `--check-relaunch` prints. The card is checked and the cause found, and the mode is not tried again until then. When a start of the display driver is among the causes (a count above 0 in the runner's readings or in the speed check's `FAULT`), the order test runs again on the new driver, in a pause of its own, before `LAUNCH_WAIT` is removed and before pause F is tried again (CLAUDE.md, "The desktop's GPU"): the speed check's gate refuses until then. `summary.txt` says so |
| the old takes not repeating their loss and sums, whatever the decision | `NOT_ORDINARY`, so `LAUNCH_WAIT` before the teaching goes on, and the run session rules on that reading of its own mode ("The takes, on every end") |

## Stops

- **The pause does not start** (exit 2, nothing on the card) when:
  - the STOP file is missing, or does not begin with `pause F` followed
    by anything but a letter or a digit (pause E's, a departure's and a
    fault's are refused);
  - `LAUNCH_WAIT` or `LEG_OPEN` stands in the run's folder;
  - a tool of the run, or another card job, is alive;
  - Windows logged a display reset or a driver start in the last hour, or
    a count could not be read;
  - `HIP_VISIBLE_DEVICES` is set to anything but 1;
  - the ROCm venv's interpreter or the simple loop's folder is missing;
  - pause E's `verdict.json` does not read PASS, records no end, or does
    not show the bar met;
  - the speed check's gate would refuse, read first so that a refusal
    there does not spend the stop after the probe
    (`f_checks.order_test_problem`): the display driver now not the one
    the order test recorded before its first program and after its last
    (the registry, read in process as note 3's
    `check_marks.display_drivers` reads it; one that cannot be read, now
    or in `verdict.json`, refuses), or a start of the display driver
    logged since the order test ended (one query of 120 s; a count that
    could not be read refuses);
  - note 3's worktree is not at 73269ce1, or has a file changed or added
    (ignored files aside);
  - the ROCm venv's wheel does not serve the Rust core;
  - a check itself fails;
  - the user's programs hold the card.
- **Before the speed check,** the same are read again. A change stops the
  pause (exit 2). A reset or a driver start since the pause began is a
  fault. A count not read stops it (exit 2).
- **A fault ends the pause at once** (exit 5, `FAULT`). Nothing more runs
  on the card. A fault is any of:
  - a display reset or a driver start since the pause began: before the
    speed check, every 10 s while it runs, or in the one reading after
    `CARD_DONE` (where a count of the resets not read counts as one);
  - a HIP error's text;
  - a crash's status;
  - the speed check alive at its cut;
  - a process of it alive 8 s after its end (no `CARD_DONE`);
  - an end of the probe that may be the card's;
  - an end of the speed check read as FAULT (above).
- **`OPEN` stands in the output folder while a part runs on the card.**
  The speed check keeps its own `OPEN` in `speed\`, and its `LEG_OPEN` in
  the run's folder, while its takes run.
- **`LAUNCH_WAIT` goes in the run's folder before the teaching goes on,**
  with the text `--check-relaunch` prints, when any of these is found:
  - `FAULT`, `NOT_ORDINARY` or `OPEN` left in the output folder;
  - the speed check's own `FAULT` or `OPEN` in `speed\`, or its
    `LEG_OPEN` in the run's folder;
  - a runner gone with no `ENDED`, or with `ENDED` but no `CARD_DONE`
    where the start was not refused.

  The speed check writes it for its own fault; the session writes it for
  every other mark.
- **After a fault,** tell the run's session at once. The STOP stays.
  Nothing is relaunched until the card is shown to compute
  (`--check-relaunch`'s probe), and a restart is the run session's to
  order (ruling (d)).
- **A file `ABORT` in the output folder** stops the pause.

## The pinned worktree

**No part of the pause reads the pinned worktree**
(`C:\Users\momom2\wesnoth_runs\worktrees\run-20261207`):

- The runner runs from this worktree. The speed check runs from
  `wt\note3`, with that worktree as its working folder. The probe runs
  from an empty temporary folder with `-I`.
- In note 3's worktree, outside its tests, the only code that names the
  pinned worktree is:
  - `speed_check.py`'s `PINNED_ROOT` (line 114), read only to refuse a
    checkout or an output folder under it;
  - `run_order_tests.py`'s `PINNED_ROOT`, which this pause does not run;
  - pause A's `run_pause_a.py` (line 84), which the speed check neither
    runs nor imports.
- The takes import torch and the Rust core's wheel from the ROCm venv's
  site-packages, which holds no `wesnoth_ai`. They import `wesnoth_ai`,
  `tools` and `scripts` from note 3's worktree: `speed_check.py` puts it
  on `sys.path` ahead of site-packages (lines 85 to 87) and starts each
  take with it as the working folder (line 417). They read the run's `state.pt` and `config.json` (lines
  165 and 166) and the simple loop's stored games. None of these is the
  pinned worktree.

So the pin may move while the pause runs. Nothing is installed into the
ROCm venv until `ENDED`.

### What the process list matches (the hold)

`f_checks.tools_alive` matches a python process outside the runner's tree
and its ancestors whose command line contains one of 31 names
(`f_checks.RUN_TOOLS`): pause E's 30 (`speed_check` among them) and pause
F's runner (`run_pause_f`).

- **The speed check reads its own list** at its start (pause A's
  `tools_alive` with note 3's names, `"run_pause_"` among them). Pause F's
  runner starts it, so it is its ancestor and is passed over. Another
  runner of a pause is not passed over
  (`test_the_speed_checks_list_passes_over_pause_fs_runner_its_ancestor`,
  with real processes).
- **Until the teaching has started again,** no other session's card job
  or pytest runs, and no python process names the output folder or one of
  the 31 names. The process list does not see every such job: a pytest
  of the HIP kernels names none of the 31. So the written hold covers any
  pytest and any card job, and the reading of the user's programs (25%,
  3,600 MB) is the last guard.

## What it does not show

- **The run in the mode.** It times one group six times, not a leg. The
  mode's departure, if written, has its own reading.
- **Faults of the mode over longer runs.** The order test read the mode's
  commands, and the takes read one group's gradient to the bit. Neither
  reads a thousand steps.
- **Another driver.** The speed check's gate holds it to the driver the
  order test read PASS on.
- **The card's room over a leg.** The takes hold the run's present
  memory, not b4717c21's: departure 13's pass held 3,134 MB of the card
  in a process of its own after one take of 130 time steps (pause C's
  README, "Result", Windows' count; b4717c21's held 3,423), and note 1's
  forms save no larger tensor (departure 14, "The card's memory"). Each
  take is a fresh process on one group of at most 200 time steps; the
  run's own process on 9bb85614, over groups of up to 1,066 time steps,
  read `own_mb` 2,965 to 3,818 MB, median 3,415 (steps 4,415 to 4,606,
  each process's first step aside). A take near the card's limit beside
  the user's programs shows as a spill: acts `no` in a new take, or OPEN
  for an old take's.
- **The refresh of departure 13's float16 copy.** Since departure 13, a
  step's first forward after its weight writes makes the trunk's float16
  weights again: 96 casts and 48 card-to-card copies a step (note 3's
  README, "One part of a run's step the takes do not time"). Neither way's
  takes time it: the timed gradient follows the untimed one with no write
  between them (`speed_check.py` lines 218 and 221), and no forward
  follows the take's writes and `weights_changed` (lines 231 to 236). By
  note 3's estimate, at pause D's rate a copy, the 48 copies take about
  6 ms a step, about 0.01% of a take. They wait in the old way and not in the
  new, so leaving it out leaves out a little of the new mode's gain, not
  of its cost. D, the mode's number in the run, reads the run's own
  steps, refresh included.

## Running it

1. **The run's session stops the teaching** with a STOP file whose text
   begins `pause F, <date>:`. It does so between steps, not while a leg's
   match plays, once it hears that this pause is registered on `main` and
   this branch's CI is green. Then it says "stopped".
   - **Not in a chunk's last 7 groups.** The takes take the next group of
     at most 200 time steps from the one the teaching takes next (the
     last step's group in `log.jsonl`, plus one), in that chunk only; a
     chunk with none left refuses the take ("chunk <n>'s <m> groups hold
     none to take"), a NOT RUN. In chunks 148 to 154 the last such group
     was never before the chunk's m − 8th (counting from 0, m groups in
     the chunk: `teach.log`'s line `chunk <n>: ... in <m> groups`), and 23
     of the 149 groups of chunks 150 to 154 had none at or after them. So
     the stop comes with the next group's number at most m − 8.
   - Passing the speed check `--chunk` and `--group` would avoid this,
     but it is not note 3's registered command: a departure, not taken.
2. **Within 3 minutes of "stopped",** check that no python process lives
   with `chain_20261207`, `teach_legs_local`, `teach_local` or `pg_teach`
   in its command line, and that `LEG_OPEN` is gone. Then launch.
3. **Start the runner detached,** from PowerShell in
   `C:\Users\momom2\wt\pausef`:

       powershell -NoProfile -File training\metrics\pause_f_20261219\launch_pause_f.ps1

   It starts `run_pause_f.py` through WMI with `HIP_VISIBLE_DEVICES=1`,
   with its console in
   `C:\Users\momom2\wesnoth_runs\pause_f_20261219.console.log`. It
   refuses while a runner of pause A, C, D, E or F lives. A trailing
   backslash on `-Out` is taken off (in the command line it would end the
   quoted `--out` with `\"`, a literal quote to the C runtime).
4. **A minute after the launch,** read the console log and `runner.log`.
   Its line `pause F started at` names the three times. A line
   `run_pause_f.py: error:` means the runner refused its arguments, with
   nothing on the card and no `ENDED`. The runner and `--check-relaunch`
   print any character they quote (a STOP's, a console's, `LEG_OPEN`'s or
   `LAUNCH_WAIT`'s text) escaped where the console's code page lacks it
   (`safe_stdout`), so such a character cannot end them before `ENDED` or
   an exit.
5. **Wait for `CARD_DONE`, then `ENDED`** (whose first word is the exit
   status), checking every few seconds.
6. **Then, before the STOP file goes,** run from the same folder:

       C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe training\metrics\pause_f_20261219\run_pause_f.py --check-relaunch

   - **0:** clear, and the card probe read right (or no probe was owed
     after `2 not started`). Its `note:` lines say whether `LEG_OPEN` or
     `LAUNCH_WAIT` stands, in which case the relaunch is serialized.
   - **4:** something must be dealt with first. Each line says what to
     do.
   - **6:** the card is not shown to compute. Relaunch nothing; the
     restart is the run session's to order.
7. **Send the result to the run session** ("What the result says").
   Record it here and in the entry on `main`, with `results.json`,
   `summary.txt` and `speed\result.json` copied into `result/`.

## Outputs

| File | What |
|---|---|
| `runner.log` | the runner's lines; `pause F started at` names the bound's times |
| `preflight.json` | the checks before the pause, the order test's gate among them |
| `card_probe.log`, `relaunch_probe.log` | the card probe's runs |
| `speed.log` | the speed check's console |
| `speed\` | its own folder: `result.json`, `takes.jsonl`, `takes.log`, `engines.jsonl`, its `runner.log`, and its `OPEN` or `FAULT`. Each way's first gradient (`first_old.pt`, `first_new.pt`, a float32 copy of every parameter's gradient per decision) is removed only after a decision (lines 447 to 449); a stop or a fault leaves them |
| `OPEN`, `NOT_ORDINARY`, `FAULT`, `CARD_DONE`, `ENDED` | as pause E's |
| `results.json` | the decision and its answers, the takes, the run's folder before and after, the probe, Windows since the pause began, what the environment lost |
| `summary.txt` | the result, with what the session does next |

## Exit status

| Status | Meaning |
|---|---|
| 0 | the speed check gave its decision (ADOPT, OPEN or DO NOT ADOPT) |
| 2 | not started; the probe did not read right, but not in a way that may be the card's; or stopped (the speed check's own stop, `ABORT`, a change in the run's folder or its processes) |
| 3 | no decision (NOT RUN), or the runner's own error ("the runner failed") |
| 5 | a fault |
| 4, 6 | `--check-relaunch` only: something must be dealt with first; the card is not shown to compute |

## Files

- `run_pause_f.py`: the runner, pause E's `run_pause_e.py` (as at
  62822536) with the speed check as its one part.
- `f_checks.py`: the checks. Pause C's, D's and E's functions that read no
  constant of a pause's own are taken as they are; the rest use pause F's
  constants. The gate on pause E's `verdict.json` is its own, with the
  speed check's reading of the display driver (`display_drivers`, note
  3's, copied unchanged).
- `f_readings.py`: how the speed check's end, its takes and the run's
  folder are read, and `results.json` and `summary.txt`.
- `launch_pause_f.ps1`, `registration.md`.
- No file of pauses C, D or E is changed.
- The tests:
  - `tests/test_pause_f_20261219.py`, the harness: a fake speed check at
    its path in a fake worktree, with the probe and Windows stood in for.
    It covers the order, the environment, the command, resets and HIP
    errors, survivors, the cuts, the minutes, the user's programs and a
    refused start;
  - `tests/test_pause_f_ends_20261219.py`: each of its ends, the takes on
    every end, the run's folder, the summary;
  - `tests/test_pause_f_reads_20261219.py`: what the runner reads again
    before the speed check, the ends it reads itself after it (a HIP
    error found at its end, the driver in the one reading after
    `CARD_DONE`), its own error, and `main`'s refusals of an `--out`;
  - `tests/test_pause_f_relaunch_20261219.py`: `--check-relaunch`'s exits
    and lines, the STOP check, the process lists;
  - `tests/test_pause_f_bound_20261219.py`: the bound; note 3's code at
    73269ce1, including `speed_rule.decide` run on made-up takes and read
    back; the checks before the pause, the gate's drivers among them; the
    environment; the launcher; the speed check's own list. Under CI
    (`CI` set) a clone without 73269ce1 fails these tests instead of
    skipping them, so the gate cannot stay green with them unread.

## Result

**Run on 2026-12-19, 16:05:39 to 16:15:53, in a stop of its own: exit 0
(read). The speed check reads ADOPT: exact `yes`, acts `yes`, faster.
The copies-in-queue mode took 35.64 s a take against the run's mode's
37.62 s: 5.25% less time, against the bar of 2%, with the takes of one
way within 0.09 s. The loss and the six sums were the same to the bit in
all six takes, no new take showed the copy engine busy, and no take
spilled. `--check-relaunch` exits 0 with a fresh probe. Nothing asks for
`LAUNCH_WAIT`.**

The records are in `result/`: the runner's `results.json`,
`summary.txt`, `runner.log` and `relaunch_probe.log`, and the speed
check's `speed/result.json`, `speed/takes.jsonl` and
`speed/engines.jsonl` (the card's engines and memory every 2 s, as its
sampler read them). Each was read for machine facts before it was
copied. None holds a program's name, a count of restarts or an uptime, so
each is copied whole (`engines.jsonl`'s `others_busy_pid` is a bare
process number, with no name). The registration is the entry "written at
14:20" (`docs/large_network_prereg_20261204.md` lines 6723 to 7059),
accepted in the entry of 14:44 (line 7069).

- **The stop.** The run's session wrote the STOP at 16:02:49 ("pause F,
  2026-12-19: note 3's speed check on the run's code"), and the teaching
  ended at it at 16:05:20, its state saved at step 4,724 (the prereg's
  entry of 16:06, lines 7160 to 7164). Step 4,724 took chunk 161's group
  5 at 16:03:08. The runner started at 16:05:39, 19 s after the tool's
  end.
- **The checks before the pause** passed at 16:05:42 with 35.9 min left
  (`preflight.json`, in `results.json`):
  - the pause's STOP alone in the run's folder (no `LAUNCH_WAIT`, no
    `LEG_OPEN`), and no tool of the run alive;
  - no display reset and no driver start in the hour before;
  - pause E's `verdict.json` PASS, and the speed check's gate, read first
    (`f_checks.order_test_problem`), refused nothing;
  - note 3's worktree at 73269ce1 and clean, and the ROCm venv's wheel
    serving the Rust core (phase 44, current);
  - nothing taken out of the runner's environment.
  - The teaching's last step (4,724) kept its layers together and read
    923 MB held by the user's programs and 3,889 MB its own.
- **The card probe** read right in 2.2 s, every launch waited for, in
  float32 and float16, every element (`card_probe.log`).
- **The speed check** (`speed_check.py` from `exp/no-drain-mode` at
  73269ce1, unserialized) ran from 16:05:57, cut at 33.7 min. It ended
  rc=0 in 584 s by `run_tool`'s count (596 s by the runner's clock,
  which also counts its own reads before and after): 9.7 minutes, under
  the 14 to 22 expected, since its group held 130 time steps.
  - Its six takes ran in the registered order, each a fresh process
    under its way's settings alone (`AMD_SERIALIZE_COPY=3` for the old,
    `PAL_DISABLE_SDMA=1` for the new). They started at 16:06:00,
    16:07:39, 16:09:13, 16:10:48, 16:12:27 and 16:14:06: 94 to 99 s
    each, against a cut of 15 minutes.
  - No display reset and no driver start: Windows was read 58 times
    while it ran, and once after `CARD_DONE` (0 and 0 since the pause
    began). No HIP error's text, and no process left alive.
  - The run's folder: the STOP the same before and after it, and no
    `LAUNCH_WAIT` or `LEG_OPEN` after it. Its `OPEN` is gone and it wrote
    no `FAULT`.
- **The group:** chunk 161, group 8, from the state at step 4,724: 4
  game-sides, 473 decisions, 130 time steps, 186 parameters. The takes
  take the first group of at most 200 time steps from the teaching's
  next (group 6) on ("Running it", step 1). Its replay took 2.6 to 3.0 s
  a take.
- **Its reading, by its rule** ("What decides"; `speed_rule.decide` at
  73269ce1; the prereg's lines 6866 to 6895):
  - *Exact: yes.*
    - The loss (825.9086303710938, `000000e044cf8940`) and the six sums
      are the same to the bit in all six takes.
    - 185 of the 186 parameters are the same to the bit in all nine
      comparisons (takes 2 to 6 against the first old take, takes 3 to 6
      against the first new).
    - The one that differs, `encoder.end_turn_token` (the token row every
      position reads, 1,024 elements), is not repeated by the old way
      itself: takes 4 and 5 differ from take 1 in 65 and 83 elements, by
      up to 555 float32 spacings. The new takes differ from take 1 in 78,
      65 and 72 elements, by up to 555. None is past the old way's
      spread, so the rule sets it aside (`speed_rule.py` lines 86 to 88).
      The largest difference in it is 1.5e-11, and the gradient's norm
      agrees to 1.5e-16 of itself or exactly.
    - That spread of the old way's is wider in spacings than in pause C
      (16) and pause D (56). Here the rule's allowance came from the old
      way's own takes, not from its fixed 32 (`UNREPEATED_ULPS`, line
      58). Recorded, not part of the rule.
  - *Acts: yes.*
    - The copy engine's busiest share over the timed gradient: 1.0%,
      1.3% and 10.7% in the old takes; 0 in each new take (17 to 19
      readings a take).
    - The compute engine's busiest share, as Windows counts it: 93 to 94%
      in the old takes, 99 to 102% in the new.
    - No spill: the takes' use of the main memory the card reads through
      rose by 0 MB over every take's timed gradient, old and new. The
      other programs held 923 MB throughout, and the takes' own memory
      reached at most 2,957 MB (`engines.jsonl`).
  - *Faster,* seconds by take:

    | Take | Way | Seconds | Gradient | Reads | Writes | Untimed warm-up | Ended |
    |---|---|---|---|---|---|---|---|
    | 1 | old | 37.67 | 37.40 | 0.18 | 0.08 | 39.97 | 16:07:26 |
    | 2 | new | 35.65 | 35.38 | 0.19 | 0.08 | 37.84 | 16:09:00 |
    | 3 | new | 35.63 | 35.35 | 0.19 | 0.08 | 37.94 | 16:10:35 |
    | 4 | old | 37.57 | 37.31 | 0.19 | 0.08 | 39.93 | 16:12:14 |
    | 5 | old | 37.61 | 37.36 | 0.18 | 0.08 | 40.00 | 16:13:53 |
    | 6 | new | 35.64 | 35.36 | 0.20 | 0.08 | 37.83 | 16:15:28 |

    - The means: old 37.62 s, new 35.64 s, 1.98 s less: 5.25% saved,
      against the bar of 2%. The takes of one way lie within 0.09 s (old)
      and 0.03 s (new), so the gap is about 21 times the larger spread.
    - By part: the gradient carries the gain, 37.36 to 35.36 s (5.34%
      less). The reads (0.182 to 0.195 s) and the writes (0.079 to 0.084
      s) took a little longer in the new way.
    - The untimed warm-up gradients read the same gain: 39.97 s against
      37.87 s on average, 5.25% less.
    - A time step of the group's gradient took 0.287 s in the old way and
      0.272 s in the new. The run's own steps on 9bb85614, on groups of
      at most 200 time steps, took 0.124 to 0.388 s a time step (median
      0.306; "Every launch, and the one departure").
- **The takes, on every end:** 6 of 6 recorded, in the registered order,
  each under its way's settings alone. The old takes repeated their loss
  and sums to the bit, as in pauses C and D, so that reading asks for
  nothing.
- **After it.** `CARD_DONE` at 16:15:42, `ENDED` at 16:15:53 ("0 read").
  No `OPEN`, `NOT_ORDINARY` or `FAULT` stands. `--check-relaunch` ended
  at 16:16:15 with exit 0: its probe, started at 16:16:12, read right in
  2.4 s, and nothing of the pause stood. That is 10 min 55 s from the
  tool's end at the STOP to the end of the check, against the bound's 45
  min. `relaunch_probe.log` holds a second run of `--check-relaunch`'s
  probe, at 16:17:25, before the relaunch; it read right too.
- **What it does not show** ("What it does not show", above), as read
  now:
  - the run in the mode: one group of 130 time steps six times, not a
    leg. D, the mode's number in the run, reads the run's own steps;
  - faults of the mode over longer runs: the order test read the mode's
    commands, the takes read one group's gradient to the bit, and neither
    reads a thousand steps;
  - another driver: the speed check's gate held it to the one the order
    test read PASS on;
  - the card's room over a leg: the takes reached 2,957 MB of the card on
    130 time steps, where the run's own process read 3,889 MB at step
    4,724 and has run groups of up to 1,066 time steps. A spill over a
    leg is a kill criterion of the mode's departure;
  - the refresh of departure 13's float16 copy after a step's writes,
    untimed in both ways (about 6 ms a step by note 3's estimate). It
    waits in the old way and not in the new, so the 5.25% leaves out a
    little of the mode's gain, not of its cost.
- **What follows** ("What the session does with each outcome", ADOPT;
  the prereg's lines 6879 to 6881):
  - The result went to the run's session at about 16:17. The teaching's
    `runner.log` has its next leg started at 16:17:54 on 554355c3,
    "copies waited for": nothing in this pause changed the run.
  - The mode's departure, drafted in note 3's README ("The mode's
    departure (draft, not in effect)", lines 530 to 622 at 73269ce1),
    may now be written into the prereg. It is the run session's to
    write. Its number is the next free one: 16, since departure 15 is
    the averages of the weights (the entry of 14:44).
  - It takes effect only on its own conditions ("Before it takes
    effect", lines 570 to 588 at 73269ce1). Items 2 (the order test's
    PASS on the driver in use: pause E) and 3 (ADOPT: this pause) are
    met. Item 1 asks that departure 14's speed reading be recorded (the
    entry of 16:06) and that no window of D hold a step from before
    departure 14's move or of any other change. The window before is the
    200 steps before the switch, all after the move at step 4,623, so
    the switch comes at step 4,823 at the earliest. Departure 15's switch
    at step 5,000 is another change no window of D may hold, so the run's
    session orders the two. Item 4 asks for `exp/no-drain-mode` merged
    with `main` and its CI green, and item 5 (the user's yes first, or
    the change said after) is the run session's call.
