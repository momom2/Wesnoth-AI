# Pause D's registration: the entry for `main`

The main session enters the text below in
`docs/large_network_prereg_20261204.md`, after the last entry, on `main`,
with `<commit>` and `<run>` filled in (this branch's head and its green CI
run), before the run's session is told to write the STOP file.

---

- **2026-12-19, written at 02:20: pause D, note 1's card check in departure 13's stop,
  registered before it runs.**
  About 10 minutes of the card (about 12 from the launch to `ENDED`), in the stop the run makes
  for departure 13's move. It is held to 36 minutes from the runner's start to `CARD_DONE`. Its
  detail is
  `training/metrics/pause_d_20261219/README.md` on `test/pause-d-20261219` at <commit> (CI
  green, run <run>). Where the two differ, this entry stands. The result lands here and there,
  whatever it says.
  - **Why.** Note 1 of the one-copy-staging study (`fix/exact-no-copies` at 409c7857, CI green,
    run 50391699308) removes 14 card-to-card copies a time step from the whole-game pass, in
    three forms that are exact by construction and, on the CPU, by test. Its card check,
    `training/metrics/exact_copies_20261219/one_group_old_new.py`, needs the card with the
    teaching stopped, so it rides departure 13's stop rather than cost one of its own. Its
    reading decides nothing about departure 13: a change it reads exact reaches the run only at a
    later pin move, through a departure of its own written first (its README, "The departure's
    text").
  - **What runs.** This session launches `run_pause_d.py` detached (`launch_pause_d.ps1`, the
    repository's CPU venv) within 3 minutes of the run's session's "stopped". It is pause C's
    runner with one part, and imports pause C's checks, watch and readings unchanged. In order:
    - **The checks before the pause:** the pause's own STOP file; no `LAUNCH_WAIT` or
      `LEG_OPEN`; no tool of the run, nor a runner of pause C or D, nor note 1's check alive; no
      display reset or driver start in the last hour; note 1's worktree (`wt\note1`) at
      409c7857 and clean; and the wheel the ROCm venv imports serving it. Each git call (20 s)
      and the run of `kernel_status.py` (60 s) is ended with its whole process tree past its
      timeout.
    - **The user's programs,** from Windows' counters: the engines' time and the card's memory,
      each query given up past 20 s. An engine at 25% or more, or 3,600 MB held by other
      programs, is theirs, and so are counters that cannot be read. If the card is theirs, the
      pause ends at once with nothing on the card, departure 13's move goes alone, and pause D
      waits for a later stop.
    - **The card probe,** a fresh process (pause C's `card_probe.py`, with `-I`, from an empty
      temporary folder), started only with 32.8 minutes of the pause left. It computes a product,
      an elementwise map and row sums in float32 and float16 on whole numbers each type holds
      exactly, and compares them bit for bit with the CPU's. If it does not read right, the
      check does not run.
    - **Note 1's check,** from its worktree with the ROCm venv, started only with 30.5 minutes
      left and the card free of the user's programs, and cut at 29 minutes:
      `one_group_old_new.py --run <the run's folder> --out <the pause's folder>\note1
      --games-run <the simple loop's folder> --rounds 609 1027`. It differentiates the group the
      teaching takes next from the run's saved state in five takes in one process (old, new,
      old, old, new), its takes cut at its own 15 minutes. About 10 minutes. While it runs, the
      runner reads its logs for a HIP error's text every 2 s, and Windows' display resets and
      starts of the display driver since the pause began every 10 s, in its own process through
      the event log's API (the teaching's guard's way, 3 to 12 ms a reading on the desktop, the
      same counts as PowerShell's); either kills the check on sight.
    - **`CARD_DONE`,** once no process of the pause is alive. Then on the CPU one reading of
      Windows since the pause began, given up past 100 s, the records and `ENDED`, within 2
      minutes.
  - **Every launch is waited for** (condition 1). The probe and the check run with
    `AMD_SERIALIZE_KERNEL=3` and without `AMD_SERIALIZE_COPY`, whatever the runner inherits: the
    runner starts the check through `run_tool(..., serialize=True)`, the check starts its worker
    the same way, and the worker refuses (exit 2) unless the setting is there before torch
    loads. Nothing passes `--wait-copies-only`. No call comes near 2 s: the check's calls are the
    teaching's own pass on one group of at most 200 time steps.
  - **What decides: note 1's own rule** (its README, "The decision rule", written before it
    runs). Exact: the loss and the six sums the same to the bit in all five takes; no parameter
    the old way repeats to the bit differs in any bit; a parameter the old way does not repeat,
    and `encoder.end_turn_token`, no wider in the new way than in the old (for the token, than
    32 spacings or the old way's, whichever is more), else exactness is open. Faster: the new
    way's mean over its two timed takes below the old way's by more than the takes of one way
    differ. ADOPT if exact and faster, DO NOT ADOPT if not exact, OPEN otherwise.
    - **Expected: OPEN, exact with the speed not resolved.** With every launch waited for, the
      copies removed are among the cheap commands. The speed is read in the run's own mode after
      a pin move, by the departure's own rule.
    - **What the verdicts do.** ADOPT, or OPEN read exact with the speed not resolved: the change
      may go into a later pin move, with its branch merged and its departure written first. OPEN
      with exactness open: run once more, in a pause of its own; open twice, it stays out. OPEN
      and slower: not moved in on it, the cause read first. DO NOT ADOPT: it stays out, and the
      cause is found. NOT RUN, NOT STARTED or STOPPED: run in a later pause. The verdict does not
      hold up departure 13's relaunch.
  - **How its ends are read.** Exit 0 with a decision in its `result.json`: that decision. Exit
    2: STOPPED when it says the card is the user's ("not started, the card is the user's" or
    "stopped ("), otherwise NOT RUN (a refusal, its worker's refusal, takes out of order; the
    pause's exit 3). A fault: its exit 5 or its `FAULT` (also when the runner's `ABORT` stopped it
    after it wrote its `FAULT`), its own `OPEN` left standing after its end, and any end none of
    its own (exit 0 with no decision, any other status), as its README's "After a fault" reads
    them. `ABORT` before its takes began is an ordinary stop; during them, a stop recorded as not
    ordinary (its takes' end unread), so `LAUNCH_WAIT` goes in.
  - **Kill criteria (pause A's)** (conditions 2 and 3).
    - **A fault ends the pause at once** (exit 5, `FAULT`). Nothing more runs on the card, and
      the run's session is told. A fault is any of:
      - a display reset or a start of the display driver since the pause began, read before the
        check, while it runs (every 10 s, the check ended on sight), or in the one reading after
        `CARD_DONE`. In that last reading, a count of the resets that cannot be read, or is not
        read within 100 s, counts as one. Before the check, a count that cannot be read stops
        the pause (exit 2, no fault); while it runs, one not read within 5 s is passed over. The
        reading after `CARD_DONE` covers both;
      - a HIP error's text in the check's console or logs, read every 2 s while it runs, the
        check ended on sight; in the probe's log, read once the probe has ended;
      - a crash's status; the check still alive at its cut (it may have hung); a process of it
        still alive 8 s after its end (`CARD_DONE` is then not written);
      - the probe's end that may be the card's;
      - an end of the check's read as a fault (above).
    - **After a fault.** The STOP file stays. The run's session relaunches nothing until the card
      is shown to compute. If its compute side is down, the restart of the machine is the run's
      session's to order, not this session's.
    - **The user's programs.** At the start, the pause ends at once with nothing on the card
      (exit 2). Before the check, it does not start and the pause ends (exit 2, no fault). In both
      places the runner takes counters it cannot read for the user's. During the check, it reads
      them itself (every 30 s) and stops its takes when they take the card (its exit 2, read as
      STOPPED).
    - **`OPEN` stands while a part runs on the card;** `NOT_ORDINARY` records every end not read
      as ordinary, `ABORT` during the check's takes included. Any of `FAULT`, `NOT_ORDINARY` or
      `OPEN` left standing in the pause's folder, the check's own `FAULT` or `OPEN` in
      `note1\`, or a runner that started and is gone with no `ENDED`, or with `ENDED` but no
      `CARD_DONE` where the start was not refused, means `LAUNCH_WAIT` in the run's folder
      before the teaching goes on, written with the text `--check-relaunch` prints. The run then
      goes on serialized until the cause is found and recorded.
  - **The relaunch check** (condition 4; `run_pause_d.py --check-relaunch`, after `ENDED` and
    before the STOP file goes):
    - 0: clear, and a fresh card probe read right. After an `ENDED` beginning `2 not started`,
      with no marker standing and no process of the run or the pause alive, 0 with no probe:
      nothing of the pause reached the card, so the user's programs do not hold the relaunch;
    - 4: something stands first, each line with what to do. A process of the run or of the
      pause alive, or a card that is the user's or whose counters were not read, gives 4 with no
      probe run. A marker above, the runner's unread end among them, gives 4 once the probe has
      read right;
    - 6: the probe did not read right or did not finish. The card is not shown to compute, and
      nothing is relaunched. When the probe runs, 6 comes before 4.
  - **The bound** (condition 5). The pause is launched within 3 minutes of the run's session's
    "stopped", with 1 more for the runner's start after the launch (seconds) and this
    session's noticing `ENDED` (it watches for it every few seconds); `CARD_DONE` stands within
    36 minutes of the runner's start, `ENDED` within 2 more, and `--check-relaunch`, started on
    `ENDED`, has ended within 3 more: 3 + 1 + 36 + 2 + 3 = 45 minutes. `runner.log`'s line
    `pause D started at` names the three times. A test asserts the arithmetic from the code.
    - The check's cut, 29 minutes, lies past its own latest end with every query of its own at
      its timeout: its process list (120 s), the user's programs before its takes (120 s) and in
      a poll begun just short of its cut (120 s), its `run_tool`'s git calls (60 s), its takes'
      cut (15 minutes), its kill's graces (20 s), Windows after its takes (240 s and 120 s), and
      40 s for its start and records. The runner keeps 1.5 minutes beside the cut for its own
      `run_tool`'s git calls, the kill and the process lists, so the check starts only with
      30.5 minutes left. The runner's readings of Windows while the check runs add nothing: none
      starts within 10 s (its two queries of 5 s) of the cut.
    - With every query answering just short of its timeout, the checks and the user's programs
      take 9.8 minutes, leaving 26.2: the probe and the check need 32.8, so neither runs, and
      `CARD_DONE` follows at once. A query that does not answer by its timeout refuses the start
      there (the card's counters read failing closed, as the user's): the pause ends `2 not
      started` with nothing on the card. When Windows answers, the check starts about a minute
      in.
    - `run_tool`'s own two git calls (`scripts/local_machine.py`, unchanged) hold their 30 s only
      while the real git under Git's launcher does not hang. A hang there holds the runner before
      the check starts, with nothing of the pause on the card.
    - With no `CARD_DONE` by its time, the pause is treated as faulted (an `ENDED` beginning `2
      not started` aside: nothing ran on the card, and no `CARD_DONE` comes).
    - At 75 minutes with no word, the run's session does not relaunch on the process list
      alone. If a program of the pause is alive (a python process naming `run_pause_d`,
      `one_group_old_new`, `card_probe` or `pause_d_20261219`), it messages this session and
      waits. Otherwise it runs `run_pause_d.py --check-relaunch` itself, from `wt\paused` with
      the repository's CPU venv, and follows its exit: 0, relaunch; 4 for a marker (the pause's
      or note 1's `OPEN`, `NOT_ORDINARY` or `FAULT`, or the runner's unread end), `LAUNCH_WAIT`
      with the printed text, then run it again and relaunch on 0; 4 for a process alive or the
      user's card, wait and run it again; 6, relaunch nothing, the STOP stays, and a restart is
      its own to order.
  - **The pinned worktree** (condition 6). No part of the pause reads it: the runner runs from
    `wt\paused`, the check from `wt\note1` with that worktree as its working folder, and the
    probe from an empty temporary folder with `-I`. The one mention of the pinned root in the
    check's code is its refusal of a checkout or an output folder under it. Nothing on either venv's
    import path points at a checkout. The run's session may move the pin while the pause runs,
    and installs nothing into either venv until `ENDED` (the check imports the ROCm venv's
    torch and Rust wheel, read once before the pause; departure 13 needs no new wheel).
  - **The STOP** (condition 7). The run's session writes it between steps, its text beginning
    "pause D, 2026-12-19:", once told that this entry is on `main` and the branch's CI is green.
    The runner refuses a STOP whose text does not begin with "pause D" (a STOP the run wrote for
    a fault is not a pause, and pause C's is not pause D's).
  - **The hold.** Until the teaching has started again, no other session's card job or pytest
    runs, and no python process names the pause's folder or one of the 25 names the runner's
    process list matches (`d_checks.RUN_TOOLS`, the README's "What the process list matches":
    the run's tools, the earlier checks', the card probe, pause A's, C's and D's runners and note
    1's check). In pause C, two pytest runs of this session's agents breached the hold.
  - **What it does not show.** The gradient and the time with every launch waited for, on one
    group, not the run's mode. Note 1's branch holds departure 12's pin (b4717c21) but not the
    dq kernel's rows of 65 nor the trunk's float16 copy, so its forms are read against
    departure 12's code, not on departure 13's pin. The loop's pass is not read.
