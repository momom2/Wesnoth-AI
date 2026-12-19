"""e_checks.py: pause E's checks (README.md), before it starts, before the
order test and before the teaching is started again, and the environment
the order test is given. Torch-free; it reads the run's folder and never
writes in it.

Pause D's checks (training/metrics/pause_d_20261219/d_checks.py, as at
1b9b63a0), and through them pause C's, are imported by their package path,
not copied, for everything that reads none of a pause's own constants: the
git calls ended with their process tree (`git`, `worktree_problem`), the
STOP file's text, the teaching's last step, Windows' display resets and
starts of the display driver (`card_history`, and `card_events_now` while
the order test runs), the user's programs read failing closed
(`card_theirs`), the card probe (`run_probe`, pause C's card_probe.py with
every launch waited for), the output folder's preparation (`prepare_out`)
and the runner's priority. Pause C's and pause D's files are unchanged.

What reads a pause's own constants is pause D's code with pause E's:
- PAUSE_STOP_PREFIX is "pause E" (e_readings.stop_is_the_pauses: "pause E"
  with any date, and no other pause's) and RUNNER run_pause_e.py;
- RUN_TOOLS is pause D's with pause E's runner and note 3's programs;
- `run_problems`, `tools_alive` and `pause_alive` read these;
- `preflight` reads one worktree, note 3's, and neither the simple loop's
  folder nor the Rust wheel: the order test reads no stored game, and its
  programs import no module of the Rust core (README.md, "Stops");
- `relaunch_check` reads the order test's own markers in its folder
  (ORDER: its OPEN and its FAULT), its own LEG_OPEN left in the run's
  folder (e_readings.is_order_leg_open), the runner's own end, and P4's
  records in ORDER every time (e_readings.p4_ruling, whether or not
  results.json stands), results.json's `no_mode_read_right` beside them: a
  hold stands for the run session whatever the run's folder holds;
- `relaunch_status` is pause D's with its texts naming pause E, and the
  lines of `run_folder_notes`: LEG_OPEN and LAUNCH_WAIT in the run's
  folder, each said when it stands, neither removed.

Pause E's own: `clean_environ`, the GPU runtimes' variables taken out of
the runner's environment, so that the order test's programs run under
their settings and no other.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from training.metrics.pause_c_20261219 import checks as C
from training.metrics.pause_c_20261219.readings import load_json
from training.metrics.pause_d_20261219 import d_checks as D
from training.metrics.pause_e_20261219.e_readings import (HOLD, HOLD_TAIL, LAUNCH_WAIT, LEG_OPEN, ORDER,
                                                          PAUSE_STOP_PREFIX, is_order_leg_open, marker_text,
                                                          p4_ruling, stop_is_the_pauses)

RUNNER = "run_pause_e.py"
# Note 3's programs (exp/no-drain-mode at 51280120): run_order_tests.py runs order_test.py (wait_cause_20261216, a
# name pause C's list holds already) and order_test_more.py, and reads order_verdict.py's rule; speed_check.py is
# its other card check, pause F's, not built: any of them alive is another job on the card.
NOTE3_PROGRAMS = ("run_order_tests", "order_test_more", "order_test", "order_verdict", "speed_check")
# The run's tools and the pauses' own: none may be alive outside the asking process's tree.
RUN_TOOLS = D.RUN_TOOLS + tuple(t for t in ("run_pause_e",) + NOTE3_PROGRAMS if t not in D.RUN_TOOLS)

# Pause C's and D's, unchanged; read here by the runner and the tests.
HISTORY_S = D.HISTORY_S
COUNTERS_TIMEOUT_S = D.COUNTERS_TIMEOUT_S
GIT_TIMEOUT_S, CALL_GRACE_S = D.GIT_TIMEOUT_S, D.CALL_GRACE_S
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
worktree_problem = D.worktree_problem

# The GPU runtimes' variables, and torch's allocator's (its caching decides where a freed block is handed out again,
# which the order test's `late` cases read), taken out of the runner's environment before anything starts
# (`clean_environ`). Kept: the card's pick, and the HIP SDK's location, which sets no behaviour.
RUNTIME_PREFIXES = ("AMD_", "PAL_", "GPU_", "HIP_", "HSA_", "ROC_", "ROCR_", "HCC_", "DEBUG_CLR_", "DEBUG_HIP_",
                    "CUDA_", "PYTORCH_")
KEEP = ("HIP_VISIBLE_DEVICES",)
KEEP_PREFIXES = ("HIP_PATH",)


def clean_environ() -> List[str]:
    """Takes every variable of RUNTIME_PREFIXES but KEEP and KEEP_PREFIXES
    out of this process's environment, and sets PYTHONDONTWRITEBYTECODE
    (the order test writes no bytecode in its worktree). The order test
    starts each program on this environment, without any of its SETTINGS
    and with its setting's own (run_order_tests.py, `label_env`); the probe
    gets every launch waited for (pause C's `probe_env`). A variable SETTINGS
    does not name (GPU_CP_DMA_COPY_SIZE, which moves the size under which a
    copy goes to the kernels' queue, among them) would otherwise reach every
    program. The names taken out, sorted."""
    gone = sorted(k for k in os.environ if k.upper() not in KEEP and not k.upper().startswith(KEEP_PREFIXES)
                  and k.upper().startswith(RUNTIME_PREFIXES))
    for k in gone:
        os.environ.pop(k)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    return gone


def tools_alive(names: Sequence[str] = RUN_TOOLS) -> List[str]:
    """Pause C's `tools_alive` over pause E's names: the command lines of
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


def preflight(run: Path, python: Path, worktrees: Sequence[Tuple[str, Path, str]]) -> Dict:
    """The checks before anything runs; `refused` names why the pause does
    not start (README.md, "Stops"). `worktrees`: each part's name, worktree
    and commit (note 3's alone)."""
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
    if not python.exists():
        f["refused"] = f"the ROCm venv's interpreter is not at {python}"
        return f
    f["checks"] = {}
    for name, path, commit in worktrees:
        why = worktree_problem(path, commit)
        if why:
            f["refused"] = f"{name}: {why}"
            return f
        f["checks"][name] = {"worktree": str(path), "head": git(["rev-parse", "HEAD"], path)}
    history = card_history(time.time() - HISTORY_S)
    f["card_last_hour"] = history
    if history["why"]:
        f["refused"] = (f"the card's last hour: {history['why']}. The pause does not run on a card that has just "
                        f"reset or whose driver has just started")
    return f


def pause_alive(out: Path) -> List[str]:
    """The processes of the run or of the pause alive (`tools_alive`): the
    run's tools, the pauses' programs and note 3's, any python process
    whose command line names the pause's folder (the order test and each of
    its programs carry it), and the pause's runner until it writes ENDED:
    after CARD_DONE it is on the CPU, but it still reads the order test's
    end, which may be a fault."""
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
    - The order test's own OPEN in its folder (ORDER), or its own LEG_OPEN
      in the run's folder, with no runner alive: its programs ended without
      the test reading their end.
    - NOT_ORDINARY or FAULT in --out, the order test's FAULT in ORDER.
    - The runner's own end, once it has started (its runner.log in --out)
      and no runner lives: no ENDED, or ENDED without CARD_DONE where the
      start was not refused (ENDED beginning "2 not started").
    - P4's records in ORDER (e_readings.p4_ruling), read every time,
      whether or not results.json stands (the runner may have died after
      the order test wrote them): k0c3 read wrong alone asks for
      LAUNCH_WAIT.
    Each stands until LAUNCH_WAIT is in the run's folder: the order test
    appends its own FAULT's text there; the session that runs the pause
    writes it for every other mark (the pause's runner writes nothing
    there). But the hold, from P4's records or from results.json's
    `no_mode_read_right` (either one), stands whatever the run's folder
    holds: LAUNCH_WAIT's relaunch would run in k3, which is not shown to
    read right, and the run session decides. results.json's line quotes the
    runner's reading then (its `p4_records`' `cause`), and names a record
    it could not read then that reads now, for the run session to weigh."""
    blockers = []
    alive = pause_alive(out)
    for line in alive:
        if RUNNER in line and (out / CARD_DONE).is_file():
            blockers.append(f"alive: {line}. The runner is reading the end of the order test (CARD_DONE stands: "
                            f"nothing of the pause is on the card). Run --check-relaunch again once ENDED stands in "
                            f"{out}")
        else:
            blockers.append(f"alive: {line}. The teaching starts again only once no process of the run or of the "
                            f"pause lives (a part of the pause killed on the card leaves OPEN)")
    waited = (run / LAUNCH_WAIT).is_file()
    runner = any(RUNNER in line for line in alive)
    opened = [(out / OPEN, "a part on the card ended without the runner reading its end"),
              (out / ORDER / OPEN, "the order test's programs ended without the test reading their end (note 3's "
                                   "README, 'After a fault')")]
    leg = run / LEG_OPEN
    if leg.is_file() and is_order_leg_open(marker_text(leg, 2000, flat=False), out / ORDER):
        opened.append((leg, "the order test's own LEG_OPEN: an end of its programs that no runner read"))
    for path, what in opened:
        if path.is_file() and not waited and not runner:
            blockers.append(f"{path.name} stands in {path.parent} ({marker_text(path)}): {what}. Write LAUNCH_WAIT "
                            f"in {run} with that text before the teaching starts again; it then runs serialized "
                            f"until the cause is found and recorded")
    for path in (out / FAULT, out / NOT_ORDINARY, out / ORDER / FAULT):
        if path.is_file() and not waited:
            blockers.append(f"{path.name} in {path.parent}: {marker_text(path, 400)}. "
                            + ("Check the card with a small serialized product; if HIP is wedged, restart the "
                               "machine with the STOP file in place. Then " if path.name == FAULT else "")
                            + f"write LAUNCH_WAIT in {run} with this text (CLAUDE.md, 'The desktop's GPU')")
    p4 = p4_ruling(out / ORDER)
    order = load_json(out / "results.json")
    order = ((order.get("parts") or {}).get(ORDER) or {}) if isinstance(order, dict) else {}
    if p4["no_mode_read_right"]:
        blockers.append(f"{p4['why']} (read in {out / ORDER})")
    elif order.get("no_mode_read_right"):
        then = order.get("p4_records") if isinstance(order.get("p4_records"), dict) else {}
        reads_now = [n for n in (then.get("unread") or {}) if n in p4["records"]]
        blockers.append(f"{HOLD}results.json ({out / 'results.json'}) records no_mode_read_right, though P4's records "
                        f"in {out / ORDER} do not show it now. The runner's reading then: "
                        f"{then.get('cause') or 'no cause recorded'}"
                        + (f" ({', '.join(reads_now)}, unread then, read now: the run session may weigh the records "
                           f"as they stand)" if reads_now else "") + f": {HOLD_TAIL}")
    elif p4["launch_wait"] and not waited:
        blockers.append(f"{p4['why']} (read in {out / ORDER}). Write LAUNCH_WAIT in {run} with this text (CLAUDE.md, "
                        f"'The desktop's GPU')")
    if (out / "runner.log").is_file() and not waited and not runner:
        ended = marker_text(out / ENDED, 200) if (out / ENDED).is_file() else None
        why = None
        if ended is None:
            why = (f"no {ENDED} in {out}, and no runner alive: the runner ended without writing it (killed, or the "
                   f"machine went down), so the readings after the card's last part (Windows since the pause "
                   f"began, the order test's end) may be missing. Treat the pause as faulted")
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
        own = is_order_leg_open(marker_text(leg, 2000, flat=False), out / ORDER)
        lines.append(f"note: {LEG_OPEN} stands in {run} ({marker_text(leg)}), "
                     + ("the order test's own: an end of its programs that no runner read. " if own else
                        "not the order test's. ")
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
    lines, pause D's with pause E's texts and the lines of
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
        # Only the refusals before anything reached the card write it (run_pause_e.py, `Pause.run`: the checks
        # before the pause, and the user's card at the start), so condition 4 has no part to follow.
        return 0, [f"clear: pause E did not start ({ended}), so nothing of it ran on the card and no probe is owed. "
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
    return 0, ["clear: nothing of pause E stands before the teaching starts again (its relaunch is the run's "
               "session's)", read] + notes
