# Pause E's registration: the entry for `main`

The main session enters the text below in
`docs/large_network_prereg_20261204.md`, after the last entry, on `main`,
with `<time>`, `<commit>` and `<run>` filled in (the time it is written,
this branch's head and its green CI run), before the run's session is told
to write the STOP file. Note 3's README
(`training/metrics/no_drain_20261219/README.md` on `exp/no-drain-mode` at
51280120), which registers the order test's rule, lands on `main` with it
as a record, as that README asks.

---

- **2026-12-19, written at <time>: pause E, note 3's extended order test in a stop of its own,
  registered before it runs.**
  About 10 to 15 minutes of the card by note 3's estimate (about 12 to 17 from the launch to
  `ENDED`), in a stop of its own at the first stop after departure 13's 100 steps are read, not
  while a leg's match plays. It is held to 36 minutes from the runner's start to `CARD_DONE`. Its
  detail is `training/metrics/pause_e_20261219/README.md` on `test/pause-e-20261219` at <commit>
  (CI green, run <run>; its suite fetches 51280120, so the tests that compare pause E's mirror
  with note 3's file ran there too). Where the two differ, this entry stands. The result lands
  here and there, whatever it says.
  - **Why.** Note 3 of the staging study, the copies-in-queue mode (`exp/no-drain-mode` at
    51280120, CI green, run 50442264704), would run the teaching with `PAL_DISABLE_SDMA=1` and
    neither `AMD_SERIALIZE_KERNEL` nor `AMD_SERIALIZE_COPY`: no copy engine, every copy between
    the host and the card made in the kernels' queue, the reads to the host drained in the code.
    Its extended order test reads on the card whether anything reads wrong in that mode before
    any run uses it. The run session ruled (2026-12-19, 03:10, (c) and (d)) that it runs alone,
    in a stop of its own; its speed check, pause F, is not built.
  - **The run session's rulings for pauses E and F,** as it wrote them (note 3's README quotes
    them):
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
  - **What runs.** This session launches `run_pause_e.py` detached (`launch_pause_e.ps1`, the
    repository's CPU venv) within 3 minutes of the run's session's "stopped". It is pause D's
    runner with one part, and imports pause C's checks, watch and readings and pause D's checks
    and readings, unchanged. In order:
    - **Its environment:** it takes every GPU runtime's variable (`AMD_`, `PAL_`, `GPU_`,
      `HIP_`, `HSA_`, `ROC_`, `ROCR_`, `HCC_`, `DEBUG_CLR_`, `DEBUG_HIP_`, `CUDA_`) and torch's
      allocator's (`PYTORCH_`) out of its own environment, `HIP_VISIBLE_DEVICES=1` and
      `HIP_PATH*` kept, so that the order test's programs run under their settings and no other.
    - **The checks before the pause:** the pause's own STOP file ("pause E" with any date; pause
      D's, departure 13's or a fault's is refused); no `LAUNCH_WAIT` or `LEG_OPEN`; none of the
      30 names of the hold alive; no display reset or driver start in the last hour; note 3's
      worktree (`wt\note3`) at 51280120 and clean. No wheel is read: the order test imports no
      module of the Rust core.
    - **The user's programs,** from Windows' counters (an engine at 25% or more, or 3,600 MB
      held by other programs, or counters that cannot be read): if the card is theirs, the pause
      ends at once with nothing on the card and waits for a later stop.
    - **The card probe** (pause C's `card_probe.py`, every launch waited for), started only with
      32.8 minutes left. If it does not read right, the order test does not run.
    - **The order test,** from its worktree with the ROCm venv, started only with 30.5 minutes
      left and the card free, and cut at 29 minutes: `run_order_tests.py --run <the run's
      folder> --out <the pause's folder>\order --log-reduce --stop-prefix "pause E"`. Its nine
      processes (`k3`, `k0c3`, `k0nosdma` and `k0`'s two programs each, `k0` last, and the
      reduction under the API log after `k0nosdma`'s), each cut at its own 6 minutes. While it
      runs, the runner reads its console and its programs' logs for a HIP error's text every
      2 s, and Windows' display resets and starts of the display driver every 10 s in its own
      process; either kills it on sight.
    - **`CARD_DONE`,** once no process of the pause is alive. Then on the CPU one reading of
      Windows since the pause began, given up past 100 s, the records and `ENDED`, within 2
      minutes.
  - **The one departure from condition 1** as pauses C and D read it (every launch waited
    for), under ruling (a): the runner starts the order test with no wait of its own
    (`run_tool(..., serialize=False)`), and the order test runs each program under its own
    setting: `k3` waits at every launch, `k0c3` at every copy (the run's mode), `k0nosdma` and
    `k0` nowhere in the runtime. Seven of its nine processes run with launches that do not
    wait. Nothing unwaited runs but the order test; `k0` is its last setting, and nothing
    follows it on the card but `--check-relaunch`'s probe, whose launches wait. Any end not
    ordinary means `LAUNCH_WAIT`. The probe before it waits at every launch, and so does the
    one after, whose environment `--check-relaunch` cleans as the runner cleans its own. No call
    comes near 2 s: the longest operation is a 2,048-square fp16 product, about 1.2 ms; no copy
    is timed whose time is predicted past 200 ms, and a size is cut at its first copy past
    200 ms. No new kernel runs.
  - **What decides: note 3's own rule** (its README, "The order test, extended"; its
    `order_verdict.py`), written before it runs. P1: under `k0nosdma`, nothing reads wrong and
    no event reads complete before its copy. P2: under `k0`, `late:temporary:marker:torch:1 KiB
    and over` reads wrong at least once. P3: under `k0`, no fill, card-to-card copy, clone or sum
    reads wrong. P4: under `k3` and `k0c3`, nothing reads wrong. PASS when all four hold; NOT
    INFORMATIVE when only P2 fails; FAIL otherwise; INCOMPLETE unless every process ended 0
    under exactly its setting with no reset and no driver start.
    - **What the verdicts do.** PASS: the result goes to the run session, which schedules pause
      F only on its bar. NOT INFORMATIVE: the mode waits for a run that informs. FAIL: the mode
      ends, not tried again without a cause found. INCOMPLETE, NOT RUN, NOT STARTED or STOPPED:
      run in a later pause.
    - **P4's records, on every end.** Each program under `k3` and `k0c3` writes its record at
      its end, so a stop, INCOMPLETE, a fault, a cut or a runner killed after them leaves
      readings no verdict reads. They are read on every end by `order_verdict.py`'s own rule
      for a record at 51280120 (`record_path`, lines 61 and 62; `json.loads`, line 109;
      `wrong_cases`, lines 65 to 72; under `k3` and `k0c3`, line 135), mirrored in
      `e_readings.p4_ruling` and compared with note 3's file by tests: by the runner before
      `ENDED`, and by `--check-relaunch` every time from the records themselves, whether or not
      `results.json` stands (whose `no_mode_read_right` holds too; its line quotes the runner's
      reading then and names a record unread then that reads now). `k3` is shown to read right
      when each of its two records reads nothing wrong and passes the checks `order_verdict.py`
      makes of a record before its rule reads it (lines 101 to 116: its run in `labels.json`
      ended 0 with no reset and no driver start, exactly its setting, no reset counted, every
      case run), or `verdict.json`'s P4 gives it. `k3` read wrong, every
      launch waited for, or records that do not show `k0c3` alone (one that stands but cannot
      be read, `k0c3` wrong without both of `k3`'s shown right, `verdict.json`'s P4 not held
      otherwise): no mode is shown to read right, and the relaunch `LAUNCH_WAIT` brings would
      run in `k3`, so relaunch nothing until the run session decides (`--check-relaunch` holds
      it with a line beginning `hold:`, whatever the run's folder holds, `LAUNCH_WAIT`
      included). `k0c3` (the run's own mode) read wrong alone: `LAUNCH_WAIT`, every leg then
      waiting at each launch (`k3`, which read right).
    - **The result for the run session** (ruling (c)): the verdict; P1 to P4; the copies' own
      time under `k0nosdma` at 64 KiB, 1 MiB and 16 MiB, each way's mean and slowest of 20
      copies, its warm-up copy apart; whether the 16 MiB copy's slowest past the warm-up is under
      200 ms each way (the strict reading of the bar), PASS with it being the bar for pause F; any
      size not timed or cut by the guard that keeps every copy under 200 ms; P4's records on this
      end; and what stands in the run's folder. The warm-up kept apart holds for the 16 MiB
      size's own copies only (a warm-up of its own past 200 ms still cuts it: `order_test_more.py`
      line 443): the guard predicts a size from the slowest copy of the size before it, that
      size's warm-up included (`order_test_more.py`, lines 425 to 427 and 459), so a
      1 MiB warm-up over 12.5 ms (or a 64 KiB one, which skips 1 MiB too) skips the 16 MiB size,
      and the bar is unmet with no 16 MiB copy measured; the summary then says so. Note 3's
      README's "no longer decides F's bar alone" is true of the 16 MiB size's own warm-up only.
  - **How its ends are read** (as note 3's code at 51280120 gives them). Exit 0 with PASS, or 1
    with NOT INFORMATIVE or FAIL, in its `verdict.json`: that verdict (the pause's exit 0). Exit 1
    with INCOMPLETE: no verdict (exit 3). Exit 2: STOPPED when it says the card is the user's
    ("not started, the card is the user's" or "<program>: stopped ("), and also not ordinary when
    it stopped before a program because the run's STOP or its `LEG_OPEN` changed; NOT RUN
    otherwise (exit 3), a display driver it cannot read among its refusals. A fault: its exit 5
    or its `FAULT` (its text then appended to the run's
    `LAUNCH_WAIT` by the order test itself), its `OPEN` left in its folder or its own `LEG_OPEN`
    left in the run's folder after its end, a crash's status, its being alive at the runner's
    cut, and any end none of its own (an exit 1 with no `verdict.json`, another status). `ABORT`
    before its marks is an ordinary stop; while its programs run, a stop recorded as not
    ordinary.
  - **The run's folder** (ruling (b)). The order test writes `LEG_OPEN` there while its
    programs run (created only under the pause's STOP with none standing, its second line
    naming it and its folder, removed only when it holds its own text) and, on a fault,
    appends its `FAULT`'s text to `LAUNCH_WAIT`; it never removes `LAUNCH_WAIT` or the STOP.
    The runner writes nothing there. It reads the folder before the order test and after it: a
    `LEG_OPEN` that is not the order test's, `LAUNCH_WAIT` written otherwise than as its `FAULT`,
    or the STOP changed is recorded as not ordinary.
  - **Kill criteria (pause A's)** (conditions 2 and 3).
    - **A fault ends the pause at once** (exit 5, `FAULT`). Nothing more runs on the card, and
      the run's session is told. A fault is any of: a display reset or a start of the display
      driver since the pause began, read before the order test, while it runs (every 10 s, killed
      on sight), or in the one reading after `CARD_DONE`, where a count of the resets not read
      within 100 s counts as one; a HIP error's text in its console or its programs' logs
      (every 2 s, killed on sight) or in the probe's log; a crash's status; the order test still
      alive at its cut (it may have hung); a process of it alive 8 s after its end (`CARD_DONE`
      is then not written); the probe's end that may be the card's; an end of the order test read
      as a fault (above).
    - **After a fault.** The STOP file stays. The run's session relaunches nothing until the
      card is shown to compute; the restart of the machine is its to order (ruling (d)).
    - **The user's programs.** At the start and before the order test, the pause ends with
      nothing more on the card (exit 2); the runner takes counters it cannot read for the
      user's. During the order test, the order test reads them itself, once before its first
      program and every 30 s while a program runs (not before each of its nine programs), and
      stops (its exit 2, read as STOPPED). Its reading is `scripts/gpu_yield.py`'s own, which
      takes a counter it cannot read for a free card: it fails open.
    - **`OPEN` stands while a part runs on the card;** `NOT_ORDINARY` records every end not
      read as ordinary. Any of `FAULT`, `NOT_ORDINARY` or `OPEN` left in the pause's folder, the
      order test's own `FAULT` or `OPEN` in `order\` or its own `LEG_OPEN` in the run's folder,
      or a runner gone with no `ENDED`, or with `ENDED` but no `CARD_DONE` where the start was not
      refused, means `LAUNCH_WAIT` in the run's folder before the teaching goes on: the order
      test writes it for its own fault, this session for every other mark, with the text
      `--check-relaunch` prints. The run then goes on serialized until the cause is found and
      recorded; removing it is the run session's.
  - **The relaunch check** (condition 4; `run_pause_e.py --check-relaunch`, after `ENDED` and
    before the STOP file goes):
    - 0: clear, and a fresh card probe read right (after an `ENDED` beginning `2 not started`
      with nothing standing and nothing alive, 0 with no probe);
    - 4: something stands first, each line with what to do. A process of the run or of the pause
      alive, or a card that is the user's or whose counters were not read, gives 4 with no probe
      run. A marker above gives 4 once the probe has read right, and so do P4's records under
      `k0c3` alone until `LAUNCH_WAIT` stands; P4's records that hold (a line beginning `hold:`)
      give 4 whatever the run's folder holds, and the run session decides;
    - 6: the probe did not read right or did not finish. Nothing is relaunched. When the probe
      runs, 6 comes before 4;
    - whatever its exit, a line beginning `note: LEG_OPEN stands` (whose it is) and one
      beginning `note: LAUNCH_WAIT stands` say when either stands in the run's folder: the
      relaunch will then be serialized, and a `LAUNCH_WAIT` is the run session's to remove once
      its cause is found and recorded. It removes neither.
  - **The bound** (condition 5). The pause is launched within 3 minutes of the run's session's
    "stopped", with 1 more for the runner's start and this session's noticing `ENDED`;
    `CARD_DONE` stands within 36 minutes of the runner's start, `ENDED` within 2 more, and
    `--check-relaunch`, started on `ENDED`, has ended within 3 more: 3 + 1 + 36 + 2 + 3 = 45
    minutes. `runner.log`'s line `pause E started at` names the three times. A test asserts the
    arithmetic from the code. P4's records are read on the CPU, after `CARD_DONE` inside the 10 s
    kept for the records and in `--check-relaunch` inside the 10 s kept for its lists (a test
    reads four records of about 2.4 MB each and `verdict.json` in well under 2 s): no constant of
    the bound moved.
    - The order test's own cuts do not bound it within the pause: every query of its own at its
      timeout, its nine processes each at its 6-minute cut with a poll of the user's programs
      begun just short of it (120 s), its kill (20 s), Windows after it (240 s and 120 s) and its
      settle (10 s, for the seven whose launches do not wait), after its start (160 s): 7,970 s,
      133 minutes. So the runner's cut, 29 minutes, bounds it, and a cut is a fault. One
      program's own latest end (1,030 s with the start) lies within it, so a program that hangs
      is cut and read as a fault by the order test itself first. The runner keeps 1.5 minutes
      beside the cut for its `run_tool`'s git calls, the kill and the process lists, so the order
      test starts only with 30.5 minutes left.
    - With every query answering just short of its timeout, the checks and the user's programs
      take 8.7 minutes, leaving 27.3: the probe and the order test need 32.8, so neither runs,
      and `CARD_DONE` follows at once. A query that does not answer by its timeout refuses the
      start there: the pause ends `2 not started` with nothing on the card.
    - With no `CARD_DONE` by its time, the pause is treated as faulted (an `ENDED` beginning `2
      not started` aside). A git call of the runner's that hung before the order test would leave
      its `OPEN` with nothing on the card: read as faulted too, on the safe side.
    - At 75 minutes with no word, the run's session does not relaunch on the process list
      alone. If a program of the pause is alive (a python process naming `run_pause_e`,
      `run_order_tests`, `order_test_more`, `order_test`, `card_probe` or `pause_e_20261219`), it
      messages this session and waits. Otherwise it runs `run_pause_e.py --check-relaunch`
      itself, from `wt\pausee` with the repository's CPU venv, and follows its exit: 0, relaunch
      (serialized when a `note:` line says `LEG_OPEN` or `LAUNCH_WAIT` stands); 4 for a process
      alive or the user's card, wait and run it again, whatever else it says; 4 with a line
      beginning `hold:` and nothing alive, relaunch nothing and decide; 4 for a marker,
      `LAUNCH_WAIT` with the printed text, then run it again and relaunch on 0; 6, relaunch
      nothing, the STOP stays, and a restart is its own to order.
  - **The pinned worktree** (condition 6). No part of the pause reads it: the runner runs from
    `wt\pausee`, the order test from `wt\note3` with that worktree as its working folder, and
    the probe from an empty temporary folder with `-I`. The one mention of the pinned root in
    the order test's code is its refusal of a checkout or an output folder under it (pause A's
    `run_pause_a.py` in note 3's worktree names it too, and is neither run nor imported). Its
    programs import torch, numpy and four modules of `wesnoth_ai` from its worktree, none of
    which imports the Rust core. The run's session may move the pin while the pause runs, and
    installs nothing into the ROCm venv until `ENDED`.
  - **The STOP** (condition 7). The run's session writes it between steps, its text beginning
    "pause E, <date>:", once told that this entry is on `main` and the branch's CI is green.
    The runner refuses a STOP whose text does not begin with "pause E" followed by anything but
    a letter or a digit (a STOP the run wrote for a fault, pause D's or departure 13's is not
    pause E's).
  - **The hold.** Until the teaching has started again, no other session's card job and no
    pytest runs, whatever it names (the process list cannot see them all: a pytest of the HIP
    kernels names none of the 30), and no python process names the pause's folder or one of the
    30 names the runner's
    process list matches (`e_checks.RUN_TOOLS`, the README's "What the process list matches":
    pause D's 25, pause E's runner, and note 3's `run_order_tests`, `order_test_more`,
    `order_verdict` and `speed_check`). The order test's own list matches `run_pause_` too, and
    passes over the runner that starts it, its ancestor.
  - **What it does not show.** The teaching's pass and its time in the mode (pause F's, not
    built); faults of the mode that would not read wrong (no kernel here reads through an
    index); another driver than the one it ran on, which its `verdict.json` records.
