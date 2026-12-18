# Pause C, 2026-12-19: the dq kernel's padded bins and the trunk's float16 copy, read on the card

Registered on `main` before anything here runs:
`docs/large_network_prereg_20261204.md`, the entry of 2026-12-18 "pause
C, two card checks in departure 12's stop". This file is that entry's
detail, written on the branch `test/pause-c-20261219` before anything
runs. Where the two differ, the entry on `main` stands. The result lands
in this file and in that entry whatever it says.

It reads items R5 (`fix/dq-bins-padding`) and R8
(`feature/fp16-trunk-weights`) of the audit of 2026-12-18. Neither change
reaches the run until a later pin move, departure 13, and each only if its
check reads it as below.

## Why

Departure 13 may carry two changes to the teaching's step. Each goes in
only after a card check reads it exact:

1. **The dq kernel's distance bins, padded** (`fix/dq-bins-padding` at
   bf8a1577; its README is
   `training/metrics/dq_bins_20261218/README.md` on that branch). One
   declaration: each thread's row of bins is 65 floats, not 64, so the
   lanes that bin into one entry no longer share one bank of shared
   memory. The arithmetic and the order of every sum are unchanged, so dq,
   D and the table's gradient should equal the old kernel's to the bit.
2. **The trunk's float16 weights read from a copy** (`feature/fp16-trunk-weights`
   at 1b213ef2; its README is
   `training/metrics/fp16_weights_20261218/README.md` on that branch).
   The step's linears read their float16 values from a copy made once
   after each change of the weights, instead of autocast casting 151.0M
   weights in each of a time step's two forwards. On the CPU every
   gradient is autocast's to the bit; the card is read here.

Both checks need the card with the teaching stopped. Departure 12 stops the
teaching anyway, so they ride that stop rather than cost one of their own.

## When and where

- **When:** in departure 12's stop, before the fifth leg's match:
  - after the teaching has stopped at a step's edge on a STOP file in its
    folder whose text begins with `pause C` (a STOP the run writes for a
    fault is never taken for the pause), and its programs have exited;
  - before it is started again on departure 12's pin (b4717c21). The pin
    may be moved while the pause runs: the pause does not read the pinned
    worktree.

  The runner refuses to start otherwise.
- **Read only:** the run's folder
  `C:\Users\momom2\wesnoth_runs\large_network\teaching`, the simple loop's
  `C:\Users\momom2\wesnoth_runs\simple_loop` (the stored games), and the
  two checks' worktrees `C:\Users\momom2\wt\dq` and `C:\Users\momom2\wt\fp16`.
  Nothing is written in the run's folder. The checks write their outputs
  where the runner points them, in its own folder, and no bytecode in
  their worktrees (the runner sets `PYTHONDONTWRITEBYTECODE`).
- **Outputs:** `C:\Users\momom2\wesnoth_runs\pause_c_20261219\`, which
  must be absent or empty (a start refused at the checks is moved aside
  into `refused_<time>\` by the next start).
- **The pause is the session's to run** (the ruling of 2026-12-16, "a
  short registered measurement on the card"), in a stop the run makes
  anyway.

## What runs

The runner (`run_pause_c.py`, from this worktree, with the repository's
CPU venv) runs the two checks one after the other, dq first since it is
shorter. Each runs as it would by hand, in its own worktree with the ROCm
venv and `HIP_VISIBLE_DEVICES=1`: its own refusals, its own cuts, its own
waits for each of its tools, its own decision. The runner gives each its
registered command (below), with an output folder of its own inside the
runner's. Dq's `--cut-min 20` is its default, passed so that the runner's
bound is written from it. The runner itself:

- waits before each check for the user's programs to leave the card, at
  the checks' own level (an engine at 25%, or 3,600 MB held by the
  others: `OTHERS_MB` of
  `training/metrics/wait_cause_20261216/two_steps_both_ways.py`, which
  both checks read again), up to 10 minutes;
- reads again before each check the run's folder and processes, and
  Windows' display resets and starts of the display driver since the
  pause began;
- bounds each check at its tools' cuts plus its own reads of Windows and
  git at their timeouts, and the whole pause at 150 minutes (below);
- reads Windows after each check, and once more after the last over the
  whole pause, and scans each check's console and logs for a HIP error;
- reads each check's end (`readings.py`: below, "What decides" and
  "Stops");
- writes the markers, `results.json` and `summary.txt`.

The checks' launches wait as each sets them through `run_tool`
(`scripts/local_machine.py`, `tool_env`), which sets every tool's waits
itself, whatever it inherits. Each check's own process runs with every
launch waited for.

### 1. dq: the dq kernel's padded bins (about 10 minutes)

    <ROCm python> training/metrics/dq_bins_20261218/dq_bins.py card --run <the run's folder> --out <out>\dq \
        --group-dir C:\Users\momom2\wt\dq\training\metrics\dq_bins_20261218\step3880 --cut-min 20

- **Its group** is step 3,880's (chunk 132, group 7: 933 decisions over
  236 time steps, 395,587 tokens, the longest segment 830 tokens),
  committed with the branch in `step3880/group.npz`. Its CPU `build` step
  does not run again. Read on the CPU on 2026-12-18 from the branch's
  worktree: the file loads with those counts, and `layout_sources`, the
  check's own refusal (1b4a86c5's template must differ from the checked-out
  one in the bins' declaration and comments only), passes.
- **Three parts, each cut at 20 minutes:**
  1. `same_code.py`, no card: the ten kernels without the term compile
     to the instructions they had at 1b4a86c5;
  2. `tests/test_hip_kernels.py` and `tests/test_hip_distance.py`
     through the machine's pytest lock, every launch waited for
     (`AMD_SERIALIZE_KERNEL=3`);
  3. the timing: the dq kernel with the term compiled at rows of 64
     (1b4a86c5), 65 (the branch) and 67 (this program only), its
     resources, the branch's backward's self-test, then at head sizes 64
     (16 heads, the teaching's) and 32 (12 heads) every time step of the
     group, the three kernels' dq, D and table gradient compared bit for
     bit, each timed 5 times. It **waits at copies only**
     (`AMD_SERIALIZE_COPY=3`, the teaching's own mode since departure
     11), so the runner holds `OPEN` in its folder while this check runs.
     The program waits for each timed launch before the next (an event's
     synchronize; the launches that set up a time step's inputs queue up to
     that wait), and stops at its launch bound: no launch whose time,
     extrapolated from the time steps before, would pass 100 ms is made,
     and one that takes longer ends the timing (exit 3).
- **Its exits:** 0 every condition read (the verdict in its
  `result.json` either way); 2 not run, or stopped for the user's
  programs; 3 the launch bound stopped the timing (no verdict, no fault);
  4 the kernels' tests failed (rejected, the timing not run; a failure
  that names a HIP error is a 5); 5 a part failed or a display reset.
  Its 3 and its 4 can also come from ends its rule does not name (an
  abort, or a crash or a hang of its tests): the runner reads what lies
  under them (below, "How the runner reads dq's ends").

### 2. fp16: the trunk's float16 copy (about 15 minutes)

    <ROCm python> training/metrics/fp16_weights_20261218/one_group_both_ways.py --run <the run's folder> \
        --out <out>\fp16 --games-run C:\Users\momom2\wesnoth_runs\simple_loop --rounds 609 1027

- **Its group** is the one the teaching takes next, or the first after it
  in its chunk of at most 200 time steps, from the run's saved state
  (`state.pt`, read in place, never written).
- **Three fresh processes, every launch waited for** (`AMD_SERIALIZE_KERNEL=3`),
  the layers kept together as the run keeps them:
  - `paired`, cut at 15 minutes: old (warms the process), new, old, old,
    new; each take's gradient against the first of each way, on the host;
    the loss, the sums and the seconds of each take;
  - `old` and `new`, each cut at 6 minutes: one take each, for what the
    process holds on the card after it (`own_mb`, Windows' counters) and
    torch's peaks.
- **Its exits:** 0 measured (its decision in its `result.json`); 2 not
  run; 5 a tool failed, or a display reset or a start of the display
  driver.
- None of its launches go unwaited, so no `OPEN` stands while it runs.

## The bound

| Check | Its tools' cuts | Its time beyond them, at most | The runner's bound | Expected |
|---|---|---|---|---|
| dq | 3 × 20 min | 22.5 min | 82.5 min | under 10 min (its README) |
| fp16 | 15 + 6 + 6 min | 34.5 min | 61.5 min | about 15 min (seven takes of at most 88 s, and three loadings) |

- **A check's time beyond its tools' cuts** is counted with every query
  it makes of Windows and of git run to its timeout
  (`scripts/local_machine.py` and `scripts/gpu_yield.py`, as both
  worktrees hold them). Each such query answers in about 2 s when
  Windows answers.
  - Before its first part, 6 minutes: its loading and torch's (2), its
    process list (one query of 120 s) and the card's counters (two of
    60 s).
  - Each part, 1.5 minutes: `run_tool`'s two git calls (30 s each), and
    at a cut its kill's two graces of 10 s.
  - Each part on the card, 6 minutes more: the last poll of the card's
    counters, which may pass the cut (two queries of 60 s), and the read
    of the display resets after it (two of 120 s). fp16 also reads the
    driver's starts after each part (one of 120 s).
  - dq: 6 + 1.5 (`same_code.py`, no card) + 2 × 7.5 (the tests and the
    timing) = 22.5. fp16: 6 + 3 × 9.5 = 34.5.
- Past its bound, the runner ends the check's whole process tree, and
  that is a fault: the check's own cuts should have ended it first.
- **The whole pause is held to 150 minutes from the end of its checks**
  (`--pause-min`), the two checks' bounds (144 minutes) and a margin. A
  check whose bound does not fit in what is left, read after the card is
  free, does not start. So nothing of the pause holds the card past 150
  minutes from then. Expected: about 25 to 30 minutes in all.
- **When the checks pass, `runner.log` says so,** with the time by which
  `CARD_DONE` must stand: 160 minutes later (`--pause-min` and 10). The
  last check's end writes `CARD_DONE` as soon as its processes are gone,
  before the reads of Windows after it. A check that stops the pause
  first has its end read in at most 6.5 minutes before `CARD_DONE`.
- A process stuck in the driver may not die when it is ended. Then the
  runner does not reach `CARD_DONE`: with no `CARD_DONE` by the time
  `runner.log` names, treat the pause as faulted (below, "Stops").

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

**How the runner reads dq's ends** (`readings.py`, `read_dq`). The
program's exits 3 and 4 can also come from ends its rule does not name,
so the runner reads what lies under them. It counts as a crash, a fault,
any status a process dies with (over 255) and abort()'s 3, which
pytest's internal error shares.

- **Exit 0:** its verdict, `adopt_new`. An adoption whose
  `tests.log` shows a test skipped for want of the card ("needs a ROCm
  GPU the HIP kernel serves", or "the digests are of gfx1032's code")
  gives no verdict: its first condition was not read on the card.
- **Exit 3:** no verdict, when `card.log` holds the program's own line
  "stopped at the launch bound". Without it, a fault: its timing's
  worker ended with abort()'s status.
- **Exit 4,** by the status of its tests that it records in its
  `result.json`:
  - 1, with a failure in their summary line: its rejection, DO NOT
    ADOPT;
  - 124, their cut at 20 minutes: no verdict only when it fell while
    they waited for the machine's pytest lock (pytest_locked.py's line
    in `tests.log`) and the runner never saw their pytest run (it looks
    every 15 s; pytest_locked.py starts pytest once it holds the lock).
    Otherwise a fault: the tests take about 20 s, so 20 minutes is a
    hang on the card. A lock taken in the last seconds before the cut is
    read as a fault too, since the two cannot be told apart;
  - a crash's status: a fault;
  - any other (pytest's 2 for a collection error or an interruption, 4,
    5), or 1 with no failure in their summary: none of its ends (NOT
    READ).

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

## What the session does with each outcome

| Check | Verdict | Then |
|---|---|---|
| dq | ADOPT | rows of 65 may go into departure 13's pin move |
| dq | DO NOT ADOPT (`adopt_new` false, or exit 4 with its tests failed) | it stays out; the reading is recorded with the condition that failed |
| dq | NO VERDICT (exit 3 by its launch bound, its tests cut while they waited for the lock, or skipped without the card) | it stays out of departure 13; `dq\card.log` or `dq\tests.log` is read before a new run, in a pause of its own |
| fp16 | ADOPT | the copy may go into departure 13's pin move; `own_mb` and torch's peaks go into departure 13 either way (departure 10's levels are set against what the teaching holds) |
| fp16 | OPEN (the decision) | run once more, in a pause of its own; open twice, it stays out of departure 13 and the cause is read first |
| fp16 | DO NOT ADOPT | it stays out; the parameter and layer that differ (`against_the_first_*`) and the cause are found |
| either | NOT RUN (exit 2), or not started | run in a later pause |
| either | NOT READ (an end none of the check's own) | it stays out of departure 13; its end is read first. Nothing more ran on the card in the pause |
| either | a fault, `NOT_ORDINARY`, or the file `OPEN` left standing | `LAUNCH_WAIT` in the run's folder before the teaching goes on (below) |

Departure 12's relaunch does not wait on the verdicts, only on
`--check-relaunch`. A change that may go into departure 13 still needs its
branch merged and departure 13 written first, with the reading.

## Stops

- **The pause does not start** (exit 2, nothing on the card) when:
  - the STOP file is missing, or does not begin with `pause C`;
  - `LAUNCH_WAIT` or `LEG_OPEN` stands in the run's folder;
  - a tool of the run, or another card job, is alive (any python process
    whose command line names one in `checks.RUN_TOOLS`);
  - Windows logged a display reset or a start of the display driver in
    the last hour, or a count could not be read;
  - the ROCm venv's interpreter or the simple loop's folder is missing;
  - a check's worktree is not at its commit, or has a file changed or
    added (ignored files aside);
  - the Rust wheel the ROCm venv imports does not serve a worktree's code
    (`tools/kernel_status.py`): a part that imports it would fail, and
    the check would read that as a fault;
  - one of these checks itself fails (a git or a Windows query that does
    not answer).
- **Before each check** the same markers and processes are read again (a
  change stops the pause, exit 2), and a display reset or a start of the
  driver since the pause began is a fault.
- **A fault ends the pause at once** (exit 5, `FAULT` in the output
  folder). It is any of:
  - a check's exit 5;
  - a display reset since the check began, or a count that could not be
    read; a start of the display driver;
  - a HIP error in the check's console or in its logs: torch's text, a
    runtime status's name, or the project's kernels' "returned hipError
    <n>" (`check_hip`);
  - a check ended by a crash (a status over 255; for fp16, which has no
    exit 3, abort()'s 3 too);
  - a check past the runner's bound;
  - an end of dq's read as a fault (above, "How the runner reads dq's
    ends"): its tests' or its timing worker's crash, or its tests cut at
    20 minutes other than while they waited for the lock.
- **An end that is none of the check's own** (NOT READ: for dq, a status
  other than 0, 2, 3 and 4, or a 4 whose tests' status is no failure;
  for fp16, other than 0 and 2) **stops the pause too:** nothing more
  runs on the card (exit 3).
- **The dq check leaves `OPEN` in the output folder** while it runs,
  since its timing's launches are not waited for, as the run's legs leave
  `LEG_OPEN`. It is removed once the runner has read the check's end.
  Ordinary ends are the check's own as the runner reads them (a decision,
  NO VERDICT or NOT RUN), or a stop of the runner's (ABORT), with no
  reset, no driver start and no HIP error. Every other end is written to
  `NOT_ORDINARY`: NOT READ, an error of the runner's, a fault. The fp16
  check waits at every launch, so its ends other than a fault are only
  recorded (a part with no decision).
- **`OPEN` left standing** means a runner killed mid-check, or a machine
  that went down. Any of `FAULT`, `NOT_ORDINARY` or a standing `OPEN`
  means `LAUNCH_WAIT` goes into the run's folder before the teaching goes
  on (`CLAUDE.md`, "The desktop's GPU"), with the text `--check-relaunch`
  prints. The run then goes on serialized until the cause is found and
  recorded.
- **After a fault:** check the card with a small serialized product; if
  HIP is wedged, restart the machine with the STOP file in place.
- **The user's programs** hold a check back for up to 10 minutes, then the
  pause stops (exit 2). During a check, they are the check's own to read:
  each stops itself when they take the card (its exit 2).
- **A file `ABORT` in the output folder** stops the pause: the check
  running is ended (read every 15 s), and nothing more starts.

## What it does not show

- **dq:** the kernel's own time, on seeded random inputs at the group's
  places, not its share of a step. What the padding is worth in a step is
  read from the run's own steps after departure 13.
- **fp16:** the gradient and the time with every launch waited for, on
  one group of at most 200 time steps. The time in the run's own mode
  (waits at copies only) is read from the run's first 100 steps after the
  pin move, as departure 11 read its own. The loop's pass (step 7) is not
  read here.
- **Apart, not together:** each check reads its own change against the
  code it was cut from (dq: 1b4a86c5; fp16: d14dfc12), not the two
  together, nor on departure 12's pin.

## Running it

1. **Stop the teaching** for departure 12 with a STOP file whose text
   begins with `pause C`, for example (Bash):

       printf 'pause C, 2026-12-19: the stop for departure 12, and the registered pause (training/metrics/pause_c_20261219)\n' > C:/Users/momom2/wesnoth_runs/large_network/teaching/STOP

   If a STOP the run wrote for a fault stands instead, the pause does not
   run: that fault comes first.
2. **Wait** until no python process with `chain_20261207`,
   `teach_legs_local`, `teach_local` or `pg_teach` in its command line
   lives, and `LEG_OPEN` is gone (the legs' runner removes it at an
   ordinary end). Hold other sessions' card jobs and their pytest runs
   (the dq check's tests take the machine's pytest lock) until `ENDED`.
   A CPU job whose command line names a tool in `checks.RUN_TOOLS` also
   refuses the start: `advancement_order_test.py` matches `order_test`.
3. **Start the runner detached,** from PowerShell in
   `C:\Users\momom2\wt\pausec`:

       powershell -NoProfile -File training\metrics\pause_c_20261219\launch_pause_c.ps1

   It starts `run_pause_c.py` through WMI with `HIP_VISIBLE_DEVICES=1`,
   its console in `C:\Users\momom2\wesnoth_runs\pause_c_20261219.console.log`.
   Do not run the runner in the foreground of a call that can be cut: a
   runner killed on Windows leaves its check on the card unwatched.
4. **Wait** for `ENDED` in the output folder (its first word is the exit
   status), following `runner.log`. `CARD_DONE` comes first; its latest
   time is in `runner.log`'s line "the checks passed".
   - A minute after the launch, read the console log,
     `C:\Users\momom2\wesnoth_runs\pause_c_20261219.console.log`. A line
     `run_pause_c.py: error:` there means the runner refused its
     arguments before anything ran (exit 2): no `ENDED` comes, and
     nothing was on the card. It refuses an output folder that is neither
     empty nor a refused start's (one left from an earlier pause keeps
     that pause's `runner.log` and `ENDED`), and one inside a folder the
     pause reads only.
5. **Before removing the STOP file,** once `CARD_DONE` or `ENDED`
   stands:

       C:\Users\momom2\Desktop\perso\projects\wesnoth_ai\.venv\Scripts\python.exe training\metrics\pause_c_20261219\run_pause_c.py --check-relaunch

   Status 0: the run's session goes on with departure 12's move and
   relaunch. Status 4: it prints what stands (a process alive, `OPEN`,
   `NOT_ORDINARY`, `FAULT`) and what to do first, for example writing
   `LAUNCH_WAIT` in the run's folder with the text it prints.
6. **Record** the result here ("Result") and in the entry on `main`, with
   `results.json`, `summary.txt` and each check's `result.json` copied
   into `result/`.

- **Parts:** `--parts dq` or `--parts fp16` runs one check alone (a
  second fp16 reading after OPEN, in a pause of its own, would need its
  own registration and STOP text).

## Outputs

All in the output folder:

| File | What |
|---|---|
| `runner.log` | the runner's lines |
| `preflight.json` | the checks before the pause |
| `dq.log`, `fp16.log` | each check's console |
| `dq\`, `fp16\` | each check's own output folder: its `result.json`, its logs, and its readings (dq's `measured.json` and `same_code.json`; fp16's `takes.jsonl`) |
| `OPEN` | while the dq check runs; left standing, an end no runner read |
| `NOT_ORDINARY`, `FAULT` | ends that mean `LAUNCH_WAIT` in the run's folder |
| `CARD_DONE` | nothing of the pause is on the card from here on |
| `results.json` | each check's verdict, its reading and its end |
| `summary.txt` | the short version, with what the session does next |
| `ENDED` | the exit status and why |

## Exit status

| Status | Meaning |
|---|---|
| 0 | each check asked gave its decision (ADOPT, OPEN or DO NOT ADOPT) |
| 2 | not started (a check failed), or stopped for the user's programs, the pause's length, ABORT or a change in the run's folder |
| 3 | a check gave no decision (`summary.txt` says which and why) |
| 5 | a fault |
| 4 | `--check-relaunch` only: something stands before the teaching may start again |

## Files

- `run_pause_c.py`: the runner.
- `readings.py`: how the runner reads each check's end, its verdict by
  its own rule and exits.
- `checks.py`: a copy of pause A's `checks.py`
  (`training/metrics/pause_a_20261218/checks.py`, on `main` since the
  merge 6233017f, as at 69a9ee73). Its functions are pause A's byte for
  byte, `preflight` aside, which reads the two worktrees and the wheel.
  The differences are listed in its docstring. It is copied rather than
  imported because pause A's functions read its own constants (the STOP
  text's prefix, the tools' names, the runner's name).
- `launch_pause_c.ps1`: pause A's launcher with its names changed; it
  also refuses while a runner of pause A lives.
- `tests/test_pause_c_20261219.py`: on the CPU, the refusals before the
  pause, and the order, the markers, the bounds, the readings of each end
  and the records with each check replaced by a fake that writes its
  outputs and exits as told.

## Result

Not run yet.
