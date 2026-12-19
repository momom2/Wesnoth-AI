"""d_checks.py: pause D's checks (README.md), before it starts, before note
1's check and before the teaching is started again. Torch-free; it reads
the run's folder and never writes in it.

Pause C's checks (training/metrics/pause_c_20261219/checks.py, as at
64d6f1b4) are imported by their package path, not copied, for everything
that reads none of a pause's own constants: the git calls and the runs of
kernel_status.py ended with their process tree (`bounded_run`, `git`,
`worktree_problem`, `wheel_status`), the STOP file's text, the teaching's
last step, Windows' display resets and starts of the display driver
(`card_history`), the user's programs read failing closed (`card_theirs`),
the card probe (`run_probe`, which runs pause C's card_probe.py), the
output folder's preparation (`prepare_out`: a refused start writes the same
files) and the runner's priority. Pause C's file is unchanged.

What reads a pause's own constants is pause C's, with pause D's constants:
- PAUSE_STOP_PREFIX is "pause D" and RUNNER run_pause_d.py;
- RUN_TOOLS is pause C's with pause C's and pause D's runners and note 1's
  check (one_group_old_new) added;
- `run_problems` reads PAUSE_STOP_PREFIX, `tools_alive` RUN_TOOLS;
- `preflight` reads one check's worktree, through D's `run_problems` and
  `tools_alive`;
- `pause_alive` and `relaunch_check` read RUNNER, and `relaunch_check` also
  reads note 1's own markers in its folder (NOTE1): its FAULT, and its OPEN
  left standing (one_group_old_new.py's own, README.md "Stops"), and the
  runner's own end: ENDED missing with no runner alive, or ENDED without
  CARD_DONE where the start was not refused;
- `relaunch_status` is pause C's with its texts naming pause D and
  departure 13.

Pause D's own: `card_events_now`, Windows' display resets and starts of the
display driver read in this process while note 1's check runs (the
runner's poll).
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from scripts.local_machine import DISPLAY_CLASS
from scripts.windows_api import event_count
from training.metrics.pause_c_20261219 import checks as C

PAUSE_STOP_PREFIX = "pause D"            # how the orchestrator's STOP file begins (README.md, "Running it")
RUNNER = "run_pause_d.py"
# The run's tools and the pauses' own: none may be alive outside the asking process's tree.
RUN_TOOLS = C.RUN_TOOLS + ("run_pause_c", "run_pause_d", "one_group_old_new")
NOTE1 = "note1"                          # note 1's folder in --out: its own --out, with its OPEN, FAULT, result.json

# Pause C's, unchanged; read here by the runner and the tests.
HISTORY_S = C.HISTORY_S
COUNTERS_TIMEOUT_S = C.COUNTERS_TIMEOUT_S
GIT_TIMEOUT_S, WHEEL_TIMEOUT_S, CALL_GRACE_S = C.GIT_TIMEOUT_S, C.WHEEL_TIMEOUT_S, C.CALL_GRACE_S
PROBE, PROBE_TIMEOUT_S, PROBE_GRACE_S = C.PROBE, C.PROBE_TIMEOUT_S, C.PROBE_GRACE_S
AFTER_CARD_DONE_S = C.AFTER_CARD_DONE_S
ENDED_WAIT_S = C.ENDED_WAIT_S
OPEN, NOT_ORDINARY, FAULT, CARD_DONE, ENDED = C.OPEN, C.NOT_ORDINARY, C.FAULT, C.CARD_DONE, C.ENDED
BASELINE_PROBE_LOG, RELAUNCH_PROBE_LOG = C.BASELINE_PROBE_LOG, C.RELAUNCH_PROBE_LOG
ENGINE_PCT, LEVEL_MB = C.ENGINE_PCT, C.LEVEL_MB
card_history = C.card_history
card_theirs = C.card_theirs
git = C.git
last_log_row = C.last_log_row
prepare_out = C.prepare_out
run_probe = C.run_probe
set_priority = C.set_priority
stop_text = C.stop_text
wheel_status = C.wheel_status
worktree_problem = C.worktree_problem

# Each in-process reading of Windows' logs while note 1's check runs is given up past this. The teaching's guard
# reads the same way in 10 ms (scripts/teach_local.py, `display_resets`); a reading given up is left to end by
# itself, and while two of them hang the next is refused at once (scripts/windows_api.py, `answer_within`).
EVENTS_QUERY_S = 5.0
PNP_LOG = "Microsoft-Windows-Kernel-PnP/Configuration"    # the display driver's starts (display_driver_starts_since)


def card_events_now(since: float, timeout_s: float = EVENTS_QUERY_S,
                    unread: Optional[List[str]] = None) -> Optional[str]:
    """While note 1's check runs (run_pause_d.py, `Pause.poll`): the display
    resets (System event 4101) and the starts of the display driver (events
    400 and 410 of PNP_LOG for the display class) since `since` (epoch
    seconds), read in this process through the event log's API
    (windows_api.event_count), with the queries of the teaching's guard
    (scripts/teach_local.py, `display_resets`) and of
    scripts/local_machine.py's `display_driver_starts_since`. Their text
    when either count is above 0. None when both read 0, and when a count
    cannot be read or is not read within `timeout_s`: the reading after
    CARD_DONE (`card_history`, strict) covers the whole pause, an unread
    count there counted as a reset. A count not read is added to `unread`,
    when given, with why, so that the record shows whether the watch read
    anything (`Pause.poll`)."""
    start = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(since))
    queries = (("display reset(s)", "System", f"*[System[(EventID=4101) and TimeCreated[@SystemTime>='{start}']]]"),
               ("start(s) of the display driver", PNP_LOG,
                f"*[System[(EventID=400 or EventID=410) and TimeCreated[@SystemTime>='{start}']] and "
                f"EventData[Data[@Name='ClassGuid']='{DISPLAY_CLASS}']]"))
    seen = []
    for what, channel, xpath in queries:
        try:
            n = event_count(channel, xpath, timeout_s)
        except Exception as e:                  # not read in time, or an error of the reading's own: not read
            if unread is not None:
                unread.append(f"{what}: {type(e).__name__}: {e}"[:200])
            continue
        if n is None:
            if unread is not None:
                unread.append(f"{what}: no count")
            continue
        if n:
            seen.append(f"{n} {what} since {time.strftime('%H:%M', time.localtime(since))} (read while it ran)")
    return "; ".join(seen) or None


def tools_alive(names: Sequence[str] = RUN_TOOLS) -> List[str]:
    """Pause C's `tools_alive` over pause D's names: the command lines of
    the python processes outside this process's tree and its ancestors
    that name one of `names`."""
    return C.tools_alive(names)


def run_problems(run: Path) -> List[str]:
    """Why the run's folder does not hold a stopped run the pause may
    follow: its STOP file missing or not the pause's own, LAUNCH_WAIT, or
    LEG_OPEN (an end of a leg whose launches did not wait that no runner
    read). Empty when it does."""
    out = []
    text = stop_text(run)
    if text is None:
        out.append(f"no STOP file in {run}: the teaching is not stopped")
    elif not text.startswith(PAUSE_STOP_PREFIX):
        out.append(f"the STOP file in {run} is not the pause's (it does not begin with {PAUSE_STOP_PREFIX!r}): "
                   f"{text[:200]!r}. A STOP the run wrote for a fault is not a pause")
    for name, why in (("LAUNCH_WAIT", "the run is serialized until its cause is found"),
                      ("LEG_OPEN", "the end of a leg whose launches did not wait was not read by its runner")):
        if (run / name).exists():
            out.append(f"{name} stands in {run}: {why}")
    return out


def preflight(run: Path, python: Path, games_run: Path, worktrees: Sequence[Tuple[str, Path, str]]) -> Dict:
    """The checks before anything runs; `refused` names why the pause does
    not start (module docstring; pause C's `preflight` with D's names).
    `worktrees`: each check's name, worktree and commit (note 1's alone)."""
    f: Dict = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "refused": None}
    hip = os.environ.get("HIP_VISIBLE_DEVICES")
    if hip not in (None, "1"):
        f["refused"] = f"HIP_VISIBLE_DEVICES is {hip!r}: the RX 6600 is device 1 here (device 0 the integrated GPU)"
        return f
    os.environ["HIP_VISIBLE_DEVICES"] = "1"
    f["stop_file"] = (stop_text(run) or "")[:300]
    problems = run_problems(run)
    if problems:
        f["refused"] = "; ".join(problems)
        return f
    alive = tools_alive()
    f["tools_alive"] = alive
    if alive:
        f["refused"] = f"a tool of the run or another card job is alive: {alive[0]}"
        return f
    row = last_log_row(run)
    f["teaching_last_step"] = {k: row.get(k) for k in ("step", "chunk", "group", "seconds", "layers_together",
                                                        "others_mb", "own_mb", "time")}
    for what, path in (("the ROCm venv's interpreter", python), ("the simple loop's folder", games_run)):
        if not path.exists():
            f["refused"] = f"{what} is not at {path}"
            return f
    f["checks"] = {}
    for name, path, commit in worktrees:
        why = C.worktree_problem(path, commit)
        if why:
            f["refused"] = f"{name}: {why}"
            return f
        wheel = C.wheel_status(python, path)
        f["checks"][name] = {"worktree": str(path), "head": C.git(["rev-parse", "HEAD"], path), "wheel": wheel}
        if not (wheel.get("checks") or {}).get("GameCore"):
            # The check reads a take that fails, whatever failed, as a fault (its exit 5).
            f["refused"] = (f"{name}: the wheel {python} imports does not serve {path}'s code ({wheel}): a part "
                            f"that imports it would fail, and the check would read that as a fault")
            return f
    history = C.card_history(time.time() - HISTORY_S)
    f["card_last_hour"] = history
    if history["why"]:
        f["refused"] = (f"the card's last hour: {history['why']}. The pause does not run on a card that has just "
                        f"reset or whose driver has just started")
    return f


def pause_alive(out: Path) -> List[str]:
    """The processes of the run or of the pause alive (`tools_alive`): the
    run's tools and the pauses' programs, any python process whose command
    line names the pause's folder (note 1's check and its worker carry it;
    their replay's processes, started by spawn, do not: the runner counts
    those as its descendants while the check runs), and the pause's runner
    until it writes ENDED: after CARD_DONE it is on the CPU, but it still
    reads the check's end, which may be a fault."""
    names = RUN_TOOLS + (str(out), out.as_posix())
    if (out / ENDED).is_file():
        return [line for line in tools_alive(names) if RUNNER not in line]
    return tools_alive(names + (RUNNER,))


def relaunch_check(out: Path, run: Path) -> List[str]:
    """What stands between the pause's end and the teaching's start again
    (README.md, "Running it"), each with what to do; empty when the STOP
    file may be removed and the teaching started (once the card probe of
    `relaunch_status` has read right).
    - A process of the run or of the pause alive (`pause_alive`).
    - OPEN in --out with no runner alive: a part on the card whose end no
      runner read (the runner was killed, or the machine went down). While
      the runner lives, OPEN is the part it runs or whose end it reads.
    - Note 1's own OPEN in its folder (NOTE1) with no runner alive: its
      takes ended without the check reading their end; its own FAULT.
    - NOT_ORDINARY or FAULT in --out.
    - The runner's own end, once it has started (its runner.log in --out)
      and no runner lives: no ENDED (killed, or the machine went down,
      perhaps between a part's end and the readings that cover it), or
      ENDED without CARD_DONE where the start was not refused (ENDED
      beginning "2 not started": nothing ran on the card).
    Each stands until LAUNCH_WAIT is in the run's folder: whoever runs the
    pause writes it there (the pause never writes in that folder), after
    checking the card for a FAULT."""
    blockers = []
    alive = pause_alive(out)
    for line in alive:
        if RUNNER in line and (out / CARD_DONE).is_file():
            blockers.append(f"alive: {line}. The runner is reading the end of note 1's check (CARD_DONE stands: "
                            f"nothing of the pause is on the card). Run --check-relaunch again once ENDED stands in "
                            f"{out}")
        else:
            blockers.append(f"alive: {line}. The teaching starts again only once no process of the run or of the "
                            f"pause lives (a part of the pause killed on the card leaves OPEN)")
    waited = (run / "LAUNCH_WAIT").is_file()
    runner = any(RUNNER in line for line in alive)
    for path, what in ((out / OPEN, "a part on the card ended without the runner reading its end"),
                       (out / NOTE1 / OPEN, "note 1's takes ended without the check reading their end (its "
                                            "README, 'After a fault')")):
        if path.is_file() and not waited and not runner:
            text = path.read_text(encoding="utf-8", errors="replace").strip().replace("\n", ", ")
            blockers.append(f"{OPEN} stands in {path.parent} ({text[:300]}): {what}. Write LAUNCH_WAIT in {run} with "
                            f"that text before the teaching starts again; it then runs serialized until the cause is "
                            f"found and recorded")
    for path in (out / FAULT, out / NOT_ORDINARY, out / NOTE1 / FAULT):
        if path.is_file() and not waited:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            blockers.append(f"{path.name} in {path.parent}: {text[:400]}. "
                            + ("Check the card with a small serialized product; if HIP is wedged, restart the "
                               "machine with the STOP file in place. Then " if path.name == FAULT else "")
                            + f"write LAUNCH_WAIT in {run} with this text (CLAUDE.md, 'The desktop's GPU')")
    if (out / "runner.log").is_file() and not waited and not runner:
        ended = (out / ENDED).read_text(encoding="utf-8", errors="replace").strip() if (out / ENDED).is_file() \
            else None
        why = None
        if ended is None:
            why = (f"no {ENDED} in {out}, and no runner alive: the runner ended without writing it (killed, or the "
                   f"machine went down), so the readings after the card's last part (Windows since the pause "
                   f"began, the check's end) may be missing. Treat the pause as faulted")
        elif not (out / CARD_DONE).is_file() and not ended.startswith("2 not started"):
            why = (f"{ENDED} stands without {CARD_DONE} in {out} ({ended[:200]}): a process of the pause may have "
                   f"outlived it on the card. Treat the pause as faulted")
        if why:
            blockers.append(f"{why}; write LAUNCH_WAIT in {run} with this text (CLAUDE.md, 'The desktop's GPU')")
    return blockers


def relaunch_status(out: Path, run: Path, python: Path, timeout_s: float = PROBE_TIMEOUT_S) -> Tuple[int, List[str]]:
    """--check-relaunch (README.md, "Running it"): its exit status and its
    lines. With CARD_DONE standing, no ENDED and the runner alive, it waits
    up to ENDED_WAIT_S for ENDED. With a process of the run or of the pause
    alive (the runner until ENDED), the probe is not run: 4. Nor is it
    while the user's programs hold the card, or its counters cannot be
    read (`card_theirs`): 4. Otherwise a fresh card probe (`run_probe`, its
    log RELAUNCH_PROBE_LOG in `out`): 6 when it did not read right or did
    not finish, whatever else stands (the card is not shown to compute);
    else 4 when `relaunch_check` names something, and 0 when it names
    nothing. After an ENDED that begins "2 not started" with nothing
    standing and nothing alive, 0 without a probe: the pause put nothing
    on the card."""
    deadline = time.monotonic() + ENDED_WAIT_S
    while ((out / CARD_DONE).is_file() and not (out / ENDED).is_file() and time.monotonic() < deadline
           and tools_alive((RUNNER,))):
        time.sleep(1.0)
    blockers = relaunch_check(out, run)
    if pause_alive(out):
        return 4, blockers + ["the card probe was not run: a process of the run or of the pause is alive (above). "
                              "Run --check-relaunch again once none is"]
    ended = (out / ENDED).read_text(encoding="utf-8", errors="replace").strip() if (out / ENDED).is_file() else ""
    if ended.startswith("2 not started") and not blockers:
        # Only the refusals before anything reached the card write it (run_pause_d.py, `Pause.run`: the checks
        # before the pause, and the user's card at the start), so condition 4 has no part to follow.
        return 0, [f"clear: pause D did not start ({ended[:200]}), so nothing of it ran on the card and no probe is "
                   f"owed. The relaunch on departure 13's pin is the run's session's"]
    try:
        theirs = card_theirs()
    except Exception as e:                      # an error of the reading's own: no probe on an unread card
        theirs = f"its counters could not be read ({type(e).__name__}: {e}), so it is taken as the user's"
    if theirs:
        return 4, blockers + [f"the card probe was not run: the card is the user's ({theirs}). Run --check-relaunch "
                              f"again once it is free"]
    probe = run_probe(python, out / RELAUNCH_PROBE_LOG, timeout_s=timeout_s)
    if not probe["ok"]:
        lines = [f"the card is not shown to compute: the card probe {probe['why']} ({probe['log']}). Relaunch "
                 f"nothing: the card's compute side may be down, and the restart of the machine is the run's "
                 f"session's to order. After it, run --check-relaunch again"]
        return 6, lines + [f"also standing: {b}" for b in blockers]
    read = f"the card probe read right in {probe['seconds']} s ({probe['log']})"
    if blockers:
        return 4, blockers + [read]
    return 0, ["clear: nothing of pause D stands before the teaching starts again (its relaunch on departure 13's "
               "pin is the run's session's)", read]

