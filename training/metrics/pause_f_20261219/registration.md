# Pause F's registration: the entry for `main`

The main session enters the text below in
`docs/large_network_prereg_20261204.md`, after the last entry, on `main`.
It fills in `<time>`, `<commit>` and `<run>` (the time it is written, this
branch's head, and its green CI run), and does so before the run's session
is told to write the STOP file. Note 3's README
(`training/metrics/no_drain_20261219/README.md` on `exp/no-drain-mode` at
73269ce1, note 3 merged with `main` at e3dbff8e) registers the speed
check's rule, `speed_rule.py`, and lands on `main` with it as a record, as
that README asks.

---

- **2026-12-19, written at <time>: pause F, note 3's speed check in a stop of its own,
  registered before it runs.**
  - **Timing.** By the run's own rate, the card is needed for about 14 to 22 minutes; note 3's
    README estimates "about 30 minutes". From the launch to `ENDED` that is about 15 to 23
    minutes. The pause is held to 36 minutes from the runner's start to `CARD_DONE`.
  - **When.** It runs in a stop of its own, at a stop of the run's session's choosing, and not
    while a leg's match plays.
  - **Its detail** is `training/metrics/pause_f_20261219/README.md` on
    `test/pause-f-20261219` at <commit> (CI green, run <run>). Its suite fetches 73269ce1, so
    the tests that read note 3's code at that commit, `speed_rule.decide` among them, ran there
    too. Where the two differ, this entry stands. The result is recorded here and there,
    whatever it says.
  - **Why.** Note 3 of the staging study, the copies-in-queue mode (`exp/no-drain-mode` at
    73269ce1), would run the teaching with `PAL_DISABLE_SDMA=1` and no wait from the runtime.
    Its extended order test read PASS on this driver in pause E (2026-12-19, 10:14 to 10:18).
    The 16 MiB copy under `k0nosdma` took at most 2.12 ms to the card and 1.50 ms to the host,
    which meets the run session's bar for this pause (PASS, and under 200 ms each way). The
    speed check is the second reading: is a teaching step faster in the mode than in the run's
    own mode (departure 11, the copies waited for), and is its gradient the same? It changes
    nothing in the run.
    - 73269ce1 is note 3 merged with `main` at e3dbff8e (the merge commit 7ed78859, then its
      README at c1744274, and after review its README again and a test of the EMA reading's
      read from the card). This pause was first built on note 3 at 51280120, which held
      b4717c21's model and kernels and lacked departure 13, note 1 and the teaching's EMA
      reading, so its takes would not have timed the run's code. At 73269ce1 they run the run's
      code after departure 14 (554355c3, the run's code since step 4,623) with note 3's
      changes: the code the mode's departure would change. Note 3's programs, `scripts/` and
      `wesnoth_ai/host_copy.py` are the same at both commits, so the rule, the procedure and
      the forms pause E's order test read are unchanged.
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
  - **What runs.** This session launches `run_pause_f.py` detached (`launch_pause_f.ps1`, with
    the repository's CPU venv) within 3 minutes of the run's session's "stopped". It is pause
    E's runner with one part. It imports pause C's checks, watch and readings, pause D's checks
    and readings, and pause E's checks and readings, all unchanged. In order:
    - **Its environment.** It takes every GPU runtime's variable and torch's allocator's out of
      its own environment, except `HIP_VISIBLE_DEVICES=1` and `HIP_PATH*` (pause E's
      `clean_environ`). This is needed because each take refuses to run under any of note 3's
      mode settings other than its own way's.
    - **The checks before the pause:**
      - the pause's own STOP file: "pause F" with any date (pause E's, a departure's or a
        fault's is refused);
      - no `LAUNCH_WAIT` or `LEG_OPEN`;
      - none of the 31 names of the hold alive;
      - no display reset or driver start in the last hour;
      - the ROCm venv's interpreter, its wheel serving the Rust core (the takes replay the
        stored games through it), and the simple loop's folder;
      - pause E's `order\verdict.json` reading PASS, with its end recorded and the bar met;
      - the speed check's gate read first, so that a refusal there does not spend the stop: the
        display driver now the one the order test recorded before its first program and after
        its last (the registry, read as note 3's `check_marks.display_drivers` reads it; one
        that cannot be read refuses), and no start of the display driver logged since the order
        test ended (a count that cannot be read refuses);
      - note 3's worktree (`wt\note3`) at 73269ce1 and clean.
    - **The user's programs,** read from Windows' counters: an engine at 25% or more, 3,600 MB
      held by other programs, or counters that cannot be read. If the card is theirs, the
      pause ends at once with nothing on the card, and waits for a later stop.
    - **The card probe** (pause C's `card_probe.py`, every launch waited for), started only with
      33.3 minutes left. If it does not read right, the speed check does not run.
    - **The speed check,** from its worktree with the ROCm venv, started only with 31 minutes
      left and the card free. It is cut at what is left less 2 minutes, and at 34 minutes at
      most, so at least 29 (about 33.7 when it starts, as expected, about 20 s in). The command
      is `speed_check.py --run <the run's
      folder> --stop-prefix "pause F" --games-run <the simple loop's folder> --rounds 609 1027
      --order-test <pause E's order folder> --out <the pause's folder>\speed`.
      - It runs six takes of one teaching group (at most 200 time steps), in the order old,
        new, new, old, old, new. Each take is a fresh process under its way's settings alone,
        and each is cut at its own 15 minutes.
      - Each runs an untimed gradient, then a timed one, then the step's reads and writes of
        the weights. It compares its gradient with each way's first take.
      - While it runs, the runner reads its console and its takes' logs for a HIP error's
        text every 2 s, and Windows' display resets and starts of the display driver every
        10 s in its own process. Either kills it on sight.
    - **`CARD_DONE`,** once no process of the pause is alive. Then, on the CPU and within 2
      minutes: one reading of Windows since the pause began (given up past 100 s), the takes
      recorded, the records, and `ENDED`.
    - **The takes it recorded** are read on every end. They decide nothing, with one exception:
      the old takes are the run's own mode, whose takes repeated their loss and sums to the bit
      in pauses C and D. Old takes that do not repeat them are recorded as not ordinary
      (`LAUNCH_WAIT` before the teaching goes on), whatever the decision, and the run session
      rules on that reading of its own mode.
  - **The one departure from condition 1** as pauses C and D read it (every launch waited
    for), under ruling (a). The runner starts the speed check with no wait of its own
    (`run_tool(..., serialize=False)`), and no take waits at its launches:
    - the old way (`--wait-copies-only`, `AMD_SERIALIZE_COPY=3`, the run's mode) waits at every
      copy;
    - the new way (`--copies-in-queue`, `PAL_DISABLE_SDMA=1`) has no copy engine, and its copies
      from the host still wait in the code.

    So neither runs the walk's stages from `s5L` on, and no `k0` runs. The speed check's own
    gate reads, once more, the order test's PASS on this driver: the same display driver, no
    start of it logged since the order test ended, and no `LAUNCH_WAIT`. Nothing follows the
    takes on the card but `--check-relaunch`'s probe, whose launches wait. Any end not ordinary
    means `LAUNCH_WAIT`.

    No call comes near 2 s. The takes run the teaching's own pass on one group of at most 200
    time steps, from note 3's tree: the run's code after departure 14 (554355c3: 9bb85614's
    model and kernels, line for line, with note 1's pass) and note 3's `host_copy.py`, with its
    `to_host` reads in `tools/pg_game_pass.py` and `tools/pg_teach.py`. The run taught on
    9bb85614 in the old way for steps 4,415 to 4,622 (2026-12-19, 07:06 to 13:20), and has
    taught on 554355c3 since step 4,623 (departure 14). To step 4,606, 128 of its 192 steps on
    9bb85614 were on groups of more than 200 time steps (up to 1,066 time steps in a step; its
    longest step 395.8 s), with no display reset logged since 06:48. Note 1's forms
    read exact on the card in pause D (one group of 167 time steps, every launch waited for).
    They remove 14 card-to-card copies a time step and add three one-element fills, so the
    longest call stays departure 13's dq launch, at most 4.4 ms measured. No new kernel runs:
    in the library, note 3 changes `wesnoth_ai/host_copy.py` alone.
  - **What decides: note 3's own rule** (its README, "The speed check"; its `speed_rule.py` at
    73269ce1), written before it runs.
    - **exact:** the loss and sums are the same to the bit in all six takes, and no parameter
      that the old way repeats to the bit differs anywhere. The answer is yes, open or no.
    - **acts:** no when a new take shows the copy engine busy, or memory spilled out of the
      card over a new take's timed gradient; yes when neither shows and an old take shows the
      copy engine busy; not shown otherwise.
    - **faster:** the new mode's mean seconds a take at least 2.0% below the old mode's, by
      more than either way's spread.
    - **ADOPT** when exact is yes, acts is not no, no old take spilled, and the new mode is
      faster. **DO NOT ADOPT** when exact is no, acts is no, or the new mode is slower by more
      than the spread. **OPEN** otherwise.
    - **What the decisions do:**
      - ADOPT: the result goes to the run session. The mode's departure drafted in note 3's
        README may then be written, and it takes effect only on its own conditions ("Before it
        takes effect").
      - OPEN or DO NOT ADOPT: recorded, and the mode is not used. Under DO NOT ADOPT, the cause
        is read before the mode is tried again.
      - NOT RUN: its end is read. A refusal at its gate means the order test runs again
        first, in a pause of its own. A take refused because its chunk held no group of at most
        200 time steps from the teaching's next on means a later stop earlier in a chunk.
      - NOT STARTED or STOPPED: run in a later pause.
      - FAULT: `LAUNCH_WAIT`, the card checked and the cause found. When a start of the display
        driver is among the causes, the order test runs again on the new driver, in a pause of
        its own, before `LAUNCH_WAIT` is removed and before pause F is tried again.
    - **The result for the run session:** the decision; its three answers with what each read;
      each take's seconds by way, the means, the time saved against the 2% bar, and each way's
      parts; the group; the takes recorded, each under its way's settings or not; and what
      stands in the run's folder. The takes are read and recorded on every end, a stop, a
      fault and a cut included.
  - **How its ends are read** (as note 3's code at 73269ce1 gives them):
    - exit 0 with ADOPT, OPEN or DO NOT ADOPT in its `result.json`: that decision (the pause's
      exit 0);
    - exit 2 with no `result.json`:
      - STOPPED when it says the card is the user's ("not started, the card is the user's (" or
        "stopped at take <n> (");
      - STOPPED and also not ordinary when it stopped before a take because the run's STOP or
        its `LEG_OPEN` changed;
      - NOT RUN otherwise (exit 3), its gate on the order test among its refusals.
    - a fault: its exit 5 or its `FAULT` (the speed check itself then appends its text to the
      run's `LAUNCH_WAIT`); its `OPEN` left in its folder, or its own `LEG_OPEN` left in the
      run's folder, after its end; a crash's status; its being alive at the runner's cut; and
      any end that is none of its own (exit 0 without a decision, exit 2 beside `result.json`,
      exit 1, or another status);
    - `ABORT` before its marks: an ordinary stop. While its takes run (its `OPEN` standing, or
      its own `LEG_OPEN` standing with its `OPEN` gone): a stop recorded as not ordinary.
  - **The run's folder** (ruling (b)).
    - The speed check writes `LEG_OPEN` there while its takes run. It is created only under
      the pause's STOP with none standing, its second line names the speed check and its
      folder, and it is removed only when it holds its own text.
    - On a fault, the speed check appends its `FAULT`'s text to `LAUNCH_WAIT`. It never removes
      `LAUNCH_WAIT` or the STOP.
    - The runner writes nothing there. It reads the folder before the speed check and after it.
      A `LEG_OPEN` that is not the speed check's, `LAUNCH_WAIT` written other than with its
      `FAULT`, or the STOP changed is recorded as not ordinary.
  - **Kill criteria (pause A's)** (conditions 2 and 3).
    - **A fault ends the pause at once** (exit 5, `FAULT`). Nothing more runs on the card, and
      the run's session is told. A fault is any of:
      - a display reset or a start of the display driver since the pause began: read before
        the speed check, while it runs (every 10 s, killed on sight), or in the one reading
        after `CARD_DONE` (where a count of the resets not read within 100 s counts as one);
      - a HIP error's text in its console or its takes' logs (every 2 s, killed on sight), or in
        the probe's log;
      - a crash's status;
      - the speed check still alive at its cut (it may have hung);
      - a process of it alive 8 s after its end (`CARD_DONE` is then not written);
      - an end of the probe that may be the card's;
      - an end of the speed check read as a fault (above).
    - **After a fault.** The STOP file stays. The run's session relaunches nothing until the
      card is shown to compute. A restart of the machine is the run session's to order (ruling
      (d)).
    - **The user's programs.** At the start and before the speed check, the pause ends with
      nothing more on the card (exit 2); the runner counts counters it cannot read as the
      user's. During the speed check, the check reads them itself (once before its first take,
      and every 30 s while a take runs) and stops (its exit 2, read as STOPPED). Its reading is
      `scripts/gpu_yield.py`'s own, which takes a counter it cannot read for a free card: it
      fails open.
    - **`OPEN` stands while a part runs on the card,** and `NOT_ORDINARY` records every end not
      read as ordinary. Any of these means `LAUNCH_WAIT` in the run's folder before the
      teaching goes on:
      - `FAULT`, `NOT_ORDINARY` or `OPEN` left in the pause's folder;
      - the speed check's own `FAULT` or `OPEN` in `speed\`, or its own `LEG_OPEN` in the
        run's folder;
      - a runner gone with no `ENDED`, or with `ENDED` but no `CARD_DONE` where the start was
        not refused.

      The speed check writes it for its own fault, and this session for every other mark, with
      the text `--check-relaunch` prints. The run then goes on serialized until the cause is
      found and recorded; removing `LAUNCH_WAIT` is the run session's.
  - **The relaunch check** (condition 4): `run_pause_f.py --check-relaunch`, after `ENDED` and
    before the STOP file goes.
    - 0: clear, and a fresh card probe read right. After an `ENDED` beginning `2 not started`,
      with nothing standing and nothing alive, it gives 0 with no probe.
    - 4: something must be dealt with first, and each line says what to do. A process of the
      run or of the pause alive, or a card that is the user's or whose counters were not read,
      gives 4 with no probe run. A marker above gives 4 once the probe has read right, until
      `LAUNCH_WAIT` stands.
    - 6: the probe did not read right or did not finish, and nothing is relaunched. When the
      probe runs, 6 comes before 4.
    - Whatever its exit, a line beginning `note: LEG_OPEN stands` (saying whose it is) and one
      beginning `note: LAUNCH_WAIT stands` say when either stands in the run's folder. The
      relaunch will then be serialized, and a `LAUNCH_WAIT` is the run session's to remove once
      its cause is found and recorded. The check removes neither.
  - **The bound** (condition 5).
    - The pause is launched within 3 minutes of the run's session's "stopped", with 1 more
      minute for the runner's start and this session's noticing `ENDED`. `CARD_DONE` stands
      within 36 minutes of the runner's start, and `ENDED` within 2 more. `--check-relaunch`,
      started on `ENDED`, has ended within 3 more. 3 + 1 + 36 + 2 + 3 = 45 minutes.
      `runner.log`'s line `pause F started at` names the three times, and a test asserts the
      arithmetic from the code.
    - **The speed check's own cuts do not bound it within the pause.** With every one of its
      own queries at its timeout, the worst case is 280 s before its first take, then for each
      of its six takes 1,470 s (its git calls 60 s, its 15-minute cut 900 s, a poll of the
      user's programs begun just short of the cut 120 s, its kill 20 s, its settle 10 s, and
      Windows after it 240 s and 120 s), then 60 s after the last: 9,160 s, 153 minutes. So
      the runner's cut bounds it, and a cut is a fault.
    - The runner keeps 2 minutes beside the cut: its `run_tool`'s two git calls of 30 s, the
      kill's two graces of 10 s and 8 s for the processes to be gone (88 s), and 32 s for its
      own reads around them, which no timeout bounds. The speed check starts only with 31
      minutes left, so its cut is at least 29 minutes: 1.3 times the expected top of 21.6 (six
      takes of two gradients and about 40 s each, at note 3's 0.44 s a time step on 200 time
      steps; the run's median on 9bb85614, 0.306 s a time step on 160, gives 13.8, and pause
      D's take, scaled to 200 time steps, 19.3). It is cut at what is left less 2,
      and at 34 minutes at most, the pause's whole length less the 2. When it starts, as
      expected, about 20 s in, its cut is about 33.7, which leaves room for note 3's estimate.
    - One take's own latest end (1,750 s with the start's 280 s) lies within the usual cut. A
      take that hangs is cut and read as a fault by the check itself first, at the expected
      rates and its queries answering: any of the six at the run's rate, even under the least
      cut; at note 3's, the first five under the usual cut and the first four under the least.
      A later one meets the runner's cut, also a fault.
    - With every query answering just short of its timeout, the checks and the user's
      programs take 11.8 minutes, which leaves 24.2. The probe and the speed check need 33.3,
      so neither runs, and `CARD_DONE` follows at once. Were the probe run, the reads before
      the speed check would bring the total to 21.6 minutes, which leaves 14.4 of its 31. A
      query that does not answer by its timeout refuses the start there: the pause ends `2 not
      started` with nothing on the card.
    - With no `CARD_DONE` by its time, the pause is treated as faulted (an `ENDED` beginning
      `2 not started` aside). A git call of the runner's that hung before the speed check
      would leave its `OPEN` with nothing on the card; that is read as faulted too, on the
      safe side. One of the speed check's own, between two takes, would hold it with no take
      on the card until the runner's cut: a fault, on the safe side too.
    - **At 75 minutes with no word,** the run's session does not relaunch on the process list
      alone.
      - If a program of the pause is alive (a python process naming `run_pause_f`,
        `speed_check`, `card_probe` or `pause_f_20261219`), it messages this session and
        waits.
      - Otherwise it runs `run_pause_f.py --check-relaunch` itself, from `wt\pausef` with the
        repository's CPU venv, and follows its exit:
        - 0: relaunch (serialized when a `note:` line says `LEG_OPEN` or `LAUNCH_WAIT`
          stands);
        - 4 for a process alive or the user's card: wait and run it again, whatever else it
          says;
        - 4 for a marker: write `LAUNCH_WAIT` with the printed text, then run it again and
          relaunch on 0;
        - 6: relaunch nothing. The STOP stays, and a restart is the run session's to order.
  - **The pinned worktree** (condition 6). No part of the pause reads it.
    - The runner runs from `wt\pausef`, the speed check from `wt\note3` with that worktree as
      its working folder, and the probe from an empty temporary folder with `-I`.
    - The one mention of the pinned root in the speed check's code is its refusal of a
      checkout or an output folder under it.
    - Its takes import torch and the Rust core's wheel from the ROCm venv, and `wesnoth_ai`,
      `tools` and `scripts` from note 3's worktree (the ROCm venv holds no `wesnoth_ai`). They
      read the run's `state.pt` and `config.json` and the simple loop's stored games.
    - The run's session may move the pin while the pause runs, and installs nothing into the
      ROCm venv until `ENDED`.
  - **The STOP** (condition 7). The run's session writes it between steps, with text beginning
    "pause F, <date>:", once told that this entry is on `main` and the branch's CI is green.
    The runner refuses a STOP whose text does not begin with "pause F" followed by anything but
    a letter or a digit: a STOP the run wrote for a fault, pause E's, or a departure's is not
    pause F's. The speed check makes the same check. The stop comes when the group the teaching
    takes next is not among its chunk's last 7 (its number at most m - 8 of the chunk's m
    groups, counted from 0): the takes look for a group of at most 200 time steps from there to
    the chunk's end only, and in chunks 148 to 154 the last such group was never before the
    m - 8th.
  - **The hold.** Until the teaching has started again:
    - no other session's card job and no pytest runs, whatever it names (the process list
      cannot see them all: a pytest of the HIP kernels names none of the 31);
    - no python process names the pause's folder or one of the 31 names the runner's process
      list matches (`f_checks.RUN_TOOLS`: pause E's 30 and pause F's runner).

    The speed check's own list matches `run_pause_` too, and passes over the runner that
    starts it, its ancestor.
  - **What it does not show.** The run in the mode over a leg (it times one group six
    times); faults of the mode over longer runs; another driver than the one the order test
    read PASS on, which the speed check's gate refuses; and the card's room over a leg. The
    takes hold the run's present memory (departure 13's pass: 3,134 MB of the card in a process
    of its own after one take of 130 time steps, pause C), each in a fresh process on one
    group, where the run's own process on 9bb85614 read `own_mb` up to 3,818 MB. Nor does it
    time, in either way, the refresh of departure 13's float16 copy after a step's writes
    (96 casts and 48 card-to-card copies a step; note 3's README, "One part of a run's step
    the takes do not time"): no forward follows a take's writes. By note 3's estimate, at
    pause D's rate a copy, its copies take about 6 ms a step, about 0.01% of a take. They
    wait in the old way and not in the new, so this leaves out a little of the new mode's
    gain, not of its cost.
