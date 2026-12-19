"""f_checks.py: pause F's checks (README.md), before it starts, before the
speed check and before the teaching is started again. Torch-free; it reads
the run's folder and never writes in it.

Pause E's `clean_environ` (training/metrics/pause_e_20261219/e_checks.py,
as at 62822536) is imported, unchanged: the GPU runtimes' variables taken
out of the runner's environment, so that each of the speed check's takes
runs under its way's settings and no other (speed_check.py's worker refuses
any other: `settings_refusal`). Pause D's checks, and through them pause
C's, are imported by their package path for everything that reads none of
a pause's own constants: the git calls ended with their process tree
(`git`, `worktree_problem`), the wheel the ROCm venv imports
(`wheel_status`), the STOP file's text, the teaching's last step, Windows'
display resets and starts of the display driver (`card_history`, and
`card_events_now` while the speed check runs), the user's programs read
failing closed (`card_theirs`), the card probe (`run_probe`, pause C's
card_probe.py with every launch waited for), the output folder's
preparation and the runner's priority. Pause C's, D's and E's files are
unchanged.

What reads a pause's own constants is pause E's code with pause F's:
- PAUSE_STOP_PREFIX is "pause F" (f_readings.stop_is_the_pauses: "pause F"
  with any date, and no other pause's) and RUNNER run_pause_f.py;
- RUN_TOOLS is pause E's with pause F's runner;
- `run_problems`, `tools_alive` and `pause_alive` read these;
- `preflight` is pause D's (the simple loop's folder, and the wheel the
  ROCm venv imports, which must serve note 3's code: the speed check's
  takes replay the stored games through the Rust core) with pause E's one
  worktree, note 3's, and reads the speed check's gate on the order test
  before anything reaches the card (`order_test_problem`: its
  verdict.json, the display driver against the one it recorded, read in
  process as note 3's `display_drivers` reads it, and the starts of the
  display driver since its end);
- `relaunch_check` reads the speed check's own markers in its folder
  (SPEED: its OPEN and its FAULT), its own LEG_OPEN left in the run's
  folder (f_readings.is_speed_leg_open) and the runner's own end;
- `relaunch_status` is pause E's with its texts naming pause F, and the
  lines of `run_folder_notes`: LEG_OPEN and LAUNCH_WAIT in the run's
  folder, each said when it stands, neither removed.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from scripts.local_machine import DISPLAY_CLASS
from training.metrics.pause_c_20261219 import checks as C
from training.metrics.pause_c_20261219.readings import load_json
from training.metrics.pause_d_20261219 import d_checks as D
from training.metrics.pause_e_20261219 import e_checks as E
from training.metrics.pause_f_20261219.f_readings import (LAUNCH_WAIT, LEG_OPEN, PAUSE_STOP_PREFIX, SPEED,
                                                          is_speed_leg_open, marker_text, stop_is_the_pauses)

RUNNER = "run_pause_f.py"
# The run's tools and the pauses' own (pause E's list: pause D's 25, pause E's runner and note 3's programs, the
# speed check among them), with pause F's runner: none may be alive outside the asking process's tree.
RUN_TOOLS = E.RUN_TOOLS + tuple(t for t in ("run_pause_f",) if t not in E.RUN_TOOLS)
# The display drivers the speed check's gate compares with the order test's (note 3's check_marks.py at 73269ce1,
# lines 79 and 80, and `display_drivers`, copied below unchanged).
DRIVERS_KEY = rf"SYSTEM\CurrentControlSet\Control\Class\{DISPLAY_CLASS}"
DRIVER_VALUES = ("DriverDesc", "DriverVersion", "DriverDate")

# Pause C's, D's and E's, unchanged; read here by the runner and the tests.
clean_environ = E.clean_environ
RUNTIME_PREFIXES, KEEP, KEEP_PREFIXES = E.RUNTIME_PREFIXES, E.KEEP, E.KEEP_PREFIXES
HISTORY_S = D.HISTORY_S
COUNTERS_TIMEOUT_S = D.COUNTERS_TIMEOUT_S
GIT_TIMEOUT_S, CALL_GRACE_S = D.GIT_TIMEOUT_S, D.CALL_GRACE_S
WHEEL_TIMEOUT_S = D.WHEEL_TIMEOUT_S
PROBE, PROBE_TIMEOUT_S, PROBE_GRACE_S = D.PROBE, D.PROBE_TIMEOUT_S, D.PROBE_GRACE_S
AFTER_CARD_DONE_S = D.AFTER_CARD_DONE_S
ENDED_WAIT_S = D.ENDED_WAIT_S
EVENTS_QUERY_S = D.EVENTS_QUERY_S
OPEN, NOT_ORDINARY, FAULT, CARD_DONE, ENDED = D.OPEN, D.NOT_ORDINARY, D.FAULT, D.CARD_DONE, D.ENDED
BASELINE_PROBE_LOG, RELAUNCH_PROBE_LOG = D.BASELINE_PROBE_LOG, D.RELAUNCH_PROBE_LOG
ENGINE_PCT, LEVEL_MB = D.ENGINE_PCT, D.LEVEL_MB
card_events_now = D.card_events_now
card_history = D.card_history
card_theirs = D.card_theirs
git = D.git
last_log_row = D.last_log_row
prepare_out = D.prepare_out
run_probe = D.run_probe
set_priority = D.set_priority
stop_text = D.stop_text
wheel_status = D.wheel_status
worktree_problem = D.worktree_problem


def tools_alive(names: Sequence[str] = RUN_TOOLS) -> List[str]:
    """Pause C's `tools_alive` over pause F's names: the command lines of
    the python processes outside this process's tree and its ancestors
    that name one of `names`."""
    return C.tools_alive(names)


def run_problems(run: Path) -> List[str]:
    """Why the run's folder does not hold a stopped run the pause may
    follow: its STOP file missing or not the pause's own
    (`stop_is_the_pauses`), LAUNCH_WAIT, or LEG_OPEN. Empty when it does."""
    out = []
    text = stop_text(run)
    if text is None:
        out.append(f"no STOP file in {run}: the teaching is not stopped")
    elif not stop_is_the_pauses(text):
        out.append(f"the STOP file in {run} is not the pause's (it does not begin with {PAUSE_STOP_PREFIX!r}): "
                   f"{text[:200]!r}. A STOP the run wrote for a fault, or another pause's, is not this pause's")
    for name, why in ((LAUNCH_WAIT, "the run is serialized until its cause is found, which comes first"),
                      (LEG_OPEN, "an end of a tool whose launches did not wait that no runner read")):
        if (run / name).exists():
            out.append(f"{name} stands in {run}: {why}")
    return out


def display_drivers() -> Optional[List[Dict[str, Optional[str]]]]:
    """The display adapters' drivers as Windows' registry holds them: for
    each numbered key of the display class (DRIVERS_KEY, under
    HKEY_LOCAL_MACHINE), its name and DRIVER_VALUES (None for a value it
    lacks, or a key that could not be opened). A driver update rewrites
    them. Read in process: nothing waits on another program. None off
    Windows, or when no key could be read."""
    if sys.platform != "win32":
        return None
    import winreg
    rows: List[Dict[str, Optional[str]]] = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, DRIVERS_KEY) as cls:
            names = [winreg.EnumKey(cls, i) for i in range(winreg.QueryInfoKey(cls)[0])]
            for name in sorted(n for n in names if n.isdigit()):
                row: Dict[str, Optional[str]] = {"key": name}
                try:
                    with winreg.OpenKey(cls, name) as k:
                        for v in DRIVER_VALUES:
                            try:
                                row[v] = str(winreg.QueryValueEx(k, v)[0])
                            except OSError:
                                row[v] = None
                except OSError:
                    row.update({v: None for v in DRIVER_VALUES})
                rows.append(row)
    except OSError:
        return None
    return rows or None


def order_test_problem(order: Path) -> Optional[str]:
    """Why the order test's verdict.json in `order` does not stand for the
    speed check as read before anything reaches the card, or None: PASS,
    its end recorded, its 16 MiB copy under the run session's bar (ruling
    (c)), the display driver now the one it recorded before its first
    program and after its last (`display_drivers`, note 3's
    check_marks.display_drivers at 73269ce1, read in process; one that
    cannot be read refuses), and no start of the display driver logged
    since its end (one query of Windows' log of at most 120 s; a count not
    read refuses). These are the speed check's own gate (speed_check.py,
    `order_test_refusal`, lines 267 to 298 at 73269ce1), read first here so
    that a refusal there does not spend the stop after the card probe; the
    gate also reads the verdict again from the order test's records
    (order_verdict.verdict), which this does not mirror."""
    path = order / "verdict.json"
    v = load_json(path)
    if not isinstance(v, dict) or v.get("verdict") != "PASS":
        got = v.get("verdict") if isinstance(v, dict) else None
        return f"the order test's {path} reads {got!r}, not PASS: the speed check runs only after it"
    if not isinstance(v.get("ended"), (int, float)):
        return f"the order test's {path} records no end: the speed check would refuse"
    bar = v.get("bar_for_pause_f") if isinstance(v.get("bar_for_pause_f"), dict) else {}
    if bar.get("under_the_bar") is not True:
        return f"the order test's 16 MiB copy was not timed under the bar for pause F ({bar}): the speed check refuses"
    held, began, now = v.get("display_drivers"), v.get("display_drivers_began"), display_drivers()
    if not held or not now:
        return (f"the display driver could not be read ({'now' if held else 'by the order test'}): the speed check "
                f"runs only on the driver the order test read PASS on, and would refuse")
    if began != held or now != held:
        return (f"the display driver is not the one the order test ran on (before its first program {began}, after "
                f"its last {held}, now {now}): the order test runs again on this driver first")
    ended = float(v["ended"])
    n = C.display_driver_starts_since(ended)
    if n != 0:
        return (f"{n} start(s) of the display driver since the order test ended at "
                f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ended))}"
                + (" (-1: the count could not be read)" if n < 0 else "")
                + ": the speed check would refuse; the order test runs again on this driver first")
    return None


def preflight(run: Path, python: Path, games_run: Path, order: Path,
              worktrees: Sequence[Tuple[str, Path, str]]) -> Dict:
    """The checks before anything runs; `refused` names why the pause does
    not start (README.md, "Stops"). `worktrees`: each part's name, worktree
    and commit (note 3's alone); `order`, the order test's folder (pause
    E's)."""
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
    why = order_test_problem(order)
    f["order_test"] = {"folder": str(order), "refused": why}
    if why:
        f["refused"] = why
        return f
    f["checks"] = {}
    for name, path, commit in worktrees:
        why = worktree_problem(path, commit)
        if why:
            f["refused"] = f"{name}: {why}"
            return f
        wheel = wheel_status(python, path)
        f["checks"][name] = {"worktree": str(path), "head": git(["rev-parse", "HEAD"], path), "wheel": wheel}
        if not (wheel.get("checks") or {}).get("GameCore"):
            # A take that cannot replay its games fails, and the check reads a take's failure as a fault (exit 5).
            f["refused"] = (f"{name}: the wheel {python} imports does not serve {path}'s code ({wheel}): the speed "
                            f"check's takes replay the stored games through it, and would fail")
            return f
    history = card_history(time.time() - HISTORY_S)
    f["card_last_hour"] = history
    if history["why"]:
        f["refused"] = (f"the card's last hour: {history['why']}. The pause does not run on a card that has just "
                        f"reset or whose driver has just started")
    return f


def pause_alive(out: Path) -> List[str]:
    """The processes of the run or of the pause alive (`tools_alive`): the
    run's tools, the pauses' programs and note 3's, any python process
    whose command line names the pause's folder (the speed check and each
    of its takes carry it; their replay's processes, started by spawn, do
    not: the runner counts those as its descendants while the check runs),
    and the pause's runner until it writes ENDED: after CARD_DONE it is on
    the CPU, but it still reads the speed check's end, which may be a
    fault."""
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
      runner read. While the runner lives, OPEN is the part it runs.
    - The speed check's own OPEN in its folder (SPEED), or its own LEG_OPEN
      in the run's folder, with no runner alive: its takes ended without
      the check reading their end.
    - NOT_ORDINARY or FAULT in --out, the speed check's FAULT in SPEED.
    - The runner's own end, once it has started (its runner.log in --out)
      and no runner lives: no ENDED, or ENDED without CARD_DONE where the
      start was not refused (ENDED beginning "2 not started").
    Each stands until LAUNCH_WAIT is in the run's folder: the speed check
    appends its own FAULT's text there; the session that runs the pause
    writes it for every other mark (the pause's runner writes nothing
    there)."""
    blockers = []
    alive = pause_alive(out)
    for line in alive:
        if RUNNER in line and (out / CARD_DONE).is_file():
            blockers.append(f"alive: {line}. The runner is reading the end of the speed check (CARD_DONE stands: "
                            f"nothing of the pause is on the card). Run --check-relaunch again once ENDED stands in "
                            f"{out}")
        else:
            blockers.append(f"alive: {line}. The teaching starts again only once no process of the run or of the "
                            f"pause lives (a part of the pause killed on the card leaves OPEN)")
    waited = (run / LAUNCH_WAIT).is_file()
    runner = any(RUNNER in line for line in alive)
    opened = [(out / OPEN, "a part on the card ended without the runner reading its end"),
              (out / SPEED / OPEN, "the speed check's takes ended without the check reading their end (note 3's "
                                   "README, 'After a fault')")]
    leg = run / LEG_OPEN
    if leg.is_file() and is_speed_leg_open(marker_text(leg, 2000, flat=False), out / SPEED):
        opened.append((leg, "the speed check's own LEG_OPEN: an end of its takes that no runner read"))
    for path, what in opened:
        if path.is_file() and not waited and not runner:
            blockers.append(f"{path.name} stands in {path.parent} ({marker_text(path)}): {what}. Write LAUNCH_WAIT "
                            f"in {run} with that text before the teaching starts again; it then runs serialized "
                            f"until the cause is found and recorded")
    for path in (out / FAULT, out / NOT_ORDINARY, out / SPEED / FAULT):
        if path.is_file() and not waited:
            blockers.append(f"{path.name} in {path.parent}: {marker_text(path, 400)}. "
                            + ("Check the card with a small serialized product; if HIP is wedged, restart the "
                               "machine with the STOP file in place. Then " if path.name == FAULT else "")
                            + f"write LAUNCH_WAIT in {run} with this text (CLAUDE.md, 'The desktop's GPU')")
    if (out / "runner.log").is_file() and not waited and not runner:
        ended = marker_text(out / ENDED, 200) if (out / ENDED).is_file() else None
        why = None
        if ended is None:
            why = (f"no {ENDED} in {out}, and no runner alive: the runner ended without writing it (killed, or the "
                   f"machine went down), so the readings after the card's last part (Windows since the pause "
                   f"began, the speed check's end) may be missing. Treat the pause as faulted")
        elif not (out / CARD_DONE).is_file() and not ended.startswith("2 not started"):
            why = (f"{ENDED} stands without {CARD_DONE} in {out} ({ended}): a process of the pause may have outlived "
                   f"it on the card. Treat the pause as faulted")
        if why:
            blockers.append(f"{why}; write LAUNCH_WAIT in {run} with this text (CLAUDE.md, 'The desktop's GPU')")
    return blockers


def run_folder_notes(out: Path, run: Path) -> List[str]:
    """The lines --check-relaunch adds whatever its exit, so that the run's
    session knows the relaunch will be serialized (the run session's
    rulings of 2026-12-19, 03:10, (b)): LEG_OPEN when it stands in the run's
    folder (whose it is), and LAUNCH_WAIT when it stands. Neither is removed
    here."""
    lines = []
    leg = run / LEG_OPEN
    if leg.is_file():
        own = is_speed_leg_open(marker_text(leg, 2000, flat=False), out / SPEED)
        lines.append(f"note: {LEG_OPEN} stands in {run} ({marker_text(leg)}), "
                     + ("the speed check's own: an end of its takes that no runner read. " if own else
                        "not the speed check's. ")
                     + "The relaunch will be serialized: the legs' next start writes LAUNCH_WAIT from it and removes "
                       "it (scripts/teach_legs_local.py, Legs.close_open_leg), and every leg then waits at each "
                       "launch. Nothing of the pause removes it")
    if (run / LAUNCH_WAIT).is_file():
        lines.append(f"note: {LAUNCH_WAIT} stands in {run} ({marker_text(run / LAUNCH_WAIT, 400)}): the relaunch will "
                     f"be serialized, every leg waiting at each launch while it stands. Removing it is the run "
                     f"session's, once its cause is found and recorded; nothing of the pause removes it")
    return lines


def relaunch_status(out: Path, run: Path, python: Path, timeout_s: float = PROBE_TIMEOUT_S) -> Tuple[int, List[str]]:
    """--check-relaunch (README.md, "Running it"): its exit status and its
    lines, pause E's with pause F's texts and the lines of
    `run_folder_notes` at the end, whatever the exit. With CARD_DONE
    standing, no ENDED and the runner alive, it waits up to ENDED_WAIT_S for
    ENDED. With a process of the run or of the pause alive (the runner until
    ENDED), the probe is not run: 4. Nor is it while the user's programs
    hold the card, or its counters cannot be read (`card_theirs`): 4.
    Otherwise a fresh card probe (`run_probe`, its log RELAUNCH_PROBE_LOG in
    `out`): 6 when it did not read right or did not finish, whatever else
    stands; else 4 when `relaunch_check` names something, and 0 when it
    names nothing. After an ENDED that begins "2 not started" with nothing
    standing and nothing alive, 0 without a probe: the pause put nothing on
    the card."""
    deadline = time.monotonic() + ENDED_WAIT_S
    while ((out / CARD_DONE).is_file() and not (out / ENDED).is_file() and time.monotonic() < deadline
           and tools_alive((RUNNER,))):
        time.sleep(1.0)
    blockers = relaunch_check(out, run)
    notes = run_folder_notes(out, run)
    if pause_alive(out):
        return 4, blockers + ["the card probe was not run: a process of the run or of the pause is alive (above). "
                              "Run --check-relaunch again once none is"] + notes
    ended = marker_text(out / ENDED, 200) if (out / ENDED).is_file() else ""
    if ended.startswith("2 not started") and not blockers:
        # Only the refusals before anything reached the card write it (run_pause_f.py, `Pause.run`: the checks
        # before the pause, and the user's card at the start), so condition 4 has no part to follow.
        return 0, [f"clear: pause F did not start ({ended}), so nothing of it ran on the card and no probe is owed. "
                   f"The teaching's relaunch is the run's session's"] + notes
    try:
        theirs = card_theirs()
    except Exception as e:                      # an error of the reading's own: no probe on an unread card
        theirs = f"its counters could not be read ({type(e).__name__}: {e}), so it is taken as the user's"
    if theirs:
        return 4, blockers + [f"the card probe was not run: the card is the user's ({theirs}). Run --check-relaunch "
                              f"again once it is free"] + notes
    probe = run_probe(python, out / RELAUNCH_PROBE_LOG, timeout_s=timeout_s)
    if not probe["ok"]:
        lines = [f"the card is not shown to compute: the card probe {probe['why']} ({probe['log']}). Relaunch "
                 f"nothing: the card's compute side may be down, and the restart of the machine is the run's "
                 f"session's to order. After it, run --check-relaunch again"]
        return 6, lines + [f"also standing: {b}" for b in blockers] + notes
    read = f"the card probe read right in {probe['seconds']} s ({probe['log']})"
    if blockers:
        return 4, blockers + [read] + notes
    return 0, ["clear: nothing of pause F stands before the teaching starts again (its relaunch is the run's "
               "session's)", read] + notes
