"""checks.py: pause C's checks (README.md), before it starts, before each
of its parts, and before the teaching is started again. Torch-free; it
reads the run's folder and never writes in it.

- `preflight`: the pause starts only on a STOP file of its own (its text
  begins with PAUSE_STOP_PREFIX, so that a STOP the run wrote for a fault
  is never taken for a pause), with no LAUNCH_WAIT and no LEG_OPEN in the
  run's folder, no tool of the run alive, no display reset and no start of
  the display driver in the last hour (a count that cannot be read
  refuses too), each check's worktree at its commit with nothing changed
  or added in it, and a Rust wheel that serves each worktree's code.
- `run_problems` and `tools_alive`: the same markers and processes, read
  again before each part.
- `relaunch_check`: whether the teaching may be started again after the
  pause, and what to do first when not.

A copy of pause A's checks.py (training/metrics/pause_a_20261218/checks.py,
on main since the merge 6233017f; the file as it stands at 69a9ee73).
Copied, not imported: pause A's functions read its module's constants
(PAUSE_STOP_PREFIX, RUN_TOOLS, RUNNER), which pause C's differ from. Its
functions are byte-identical to pause A's, `preflight` aside. The
differences:
- this docstring;
- the imports: shutil out (pause A's preflight read the disk), Tuple in;
- PAUSE_STOP_PREFIX is "pause C" and RUNNER run_pause_c.py;
- RUN_TOOLS also names pause A's runner, the two checks and the
  in-process readings' check of 2026-12-18;
- `preflight` reads the two checks' worktrees and the wheel each would
  import, through two new functions, `worktree_problem` and
  `wheel_status`, where pause A's read the pinned worktree, main's code,
  the wheel, the disk and the latest leg. Its arguments differ
  accordingly.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from scripts.gpu_yield import tree_pids
from scripts.local_machine import display_driver_starts_since, display_resets_since

PAUSE_STOP_PREFIX = "pause C"            # how the orchestrator's STOP file begins (README.md, "Running it")
HISTORY_S = 3600.0                       # the card's history read before the pause: the last hour
# The run's tools and the pause's own: none may be alive outside the asking process's tree.
RUN_TOOLS = ("pg_teach", "teach_local", "teach_legs_local", "chain_20261207", "match_local", "simple_loop_local",
             "run_elo_batch", "pg_game_pass", "eval_inference_server", "elo_eval_game", "same_group_again",
             "two_steps_both_ways", "order_test", "async_hazard", "fault_stages", "profile_group", "pass_tokens",
             "run_pause_a", "dq_bins", "one_group_both_ways", "pdh_beside_hip")
RUNNER = "run_pause_c.py"
# Files in --out (README.md, "Outputs").
OPEN = "OPEN"                            # stands while a take runs with its launches not waited for
NOT_ORDINARY = "NOT_ORDINARY"            # an end of such a take that was not an ordinary one
FAULT = "FAULT"
CARD_DONE = "CARD_DONE"                  # nothing of the pause is on the card from here on
ENDED = "ENDED"                          # the runner's exit status and why
REFUSED_FILES = {"runner.log", "preflight.json", "results.json", "summary.txt", ENDED}


def git(args: List[str], cwd: Path) -> str:
    """A git command that writes nothing (--no-optional-locks: no index refresh)."""
    r = subprocess.run(["git", "--no-optional-locks", *args], cwd=cwd, capture_output=True, text=True, timeout=60)
    return r.stdout.strip() if r.returncode == 0 else f"(git failed: {r.stderr.strip()[:200]})"


def tools_alive(names: Sequence[str] = RUN_TOOLS) -> List[str]:
    """The command lines of the python processes outside this process's
    tree and its ancestors (a venv's python.exe is a launcher whose child
    is the interpreter, with the same command line) whose command line
    names one of `names`."""
    import psutil
    mine = tree_pids(os.getpid()) | {p.pid for p in psutil.Process().parents()}
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.info["pid"] in mine or not (p.info["name"] or "").lower().startswith("python"):
                continue
            line = " ".join(p.info["cmdline"] or [])
        except (psutil.Error, OSError):
            continue
        if any(t in line for t in names):
            out.append(f"pid {p.info['pid']}: {line[:300]}")
    return out


def stop_text(run: Path) -> Optional[str]:
    """The run's STOP file's text (a byte-order mark taken off), or None."""
    path = run / "STOP"
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8-sig", errors="replace").strip()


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


def card_history(since: float) -> Dict:
    """Display resets (strict: a count that cannot be read is -1) and
    starts of the display driver since `since` (epoch seconds), and why
    they refuse ("why", None when both read 0)."""
    resets = display_resets_since(since, strict=True)
    starts = display_driver_starts_since(since)
    whys = []
    if resets:
        whys.append(f"{resets} display reset(s) since {time.strftime('%H:%M', time.localtime(since))}"
                    + (" (-1: the count could not be read)" if resets < 0 else ""))
    if starts:
        whys.append(f"{starts} start(s) of the display driver since {time.strftime('%H:%M', time.localtime(since))}"
                    + (" (-1: the count could not be read)" if starts < 0 else ""))
    return {"display_resets": resets, "driver_starts": starts, "why": "; ".join(whys) or None}


def last_log_row(run: Path) -> Dict:
    """The teaching's last step in its log.jsonl (a last line cut short is
    passed over)."""
    path = run / "log.jsonl"
    if not path.is_file():
        return {}
    for line in reversed(path.read_text(encoding="utf-8").splitlines()[-2:]):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return {}


def worktree_problem(path: Path, commit: str) -> Optional[str]:
    """Why a check's worktree is not its registered code: not there, its
    HEAD not at `commit`, or a file changed or added in it (ignored files
    aside; a git that fails refuses too). None when it is."""
    if not path.is_dir():
        return f"{path} is not there"
    head = git(["rev-parse", "HEAD"], path)
    if not head.startswith(commit):
        return f"{path} is at {head[:60]}, not {commit}"
    changed = git(["status", "--porcelain"], path)
    if changed:
        return f"{path} has files changed or added: {changed[:200]}"
    return None


def wheel_status(python: Path, worktree: Path) -> Dict:
    """tools/kernel_status.py --json run by `python` in `worktree`: whether
    the wheel that interpreter imports serves that tree's code; "error"
    when it gave no answer."""
    try:
        r = subprocess.run([str(python), "tools/kernel_status.py", "--json"], cwd=worktree, capture_output=True,
                           text=True, timeout=300, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        return json.loads(r.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as e:
        return {"error": f"{type(e).__name__}: {e}"[:500]}


def preflight(run: Path, python: Path, games_run: Path, worktrees: Sequence[Tuple[str, Path, str]]) -> Dict:
    """The checks before anything runs; `refused` names why the pause does
    not start (module docstring). `worktrees`: each check's name, worktree
    and commit."""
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
        why = worktree_problem(path, commit)
        if why:
            f["refused"] = f"{name}: {why}"
            return f
        wheel = wheel_status(python, path)
        f["checks"][name] = {"worktree": str(path), "head": git(["rev-parse", "HEAD"], path), "wheel": wheel}
        if not (wheel.get("checks") or {}).get("GameCore"):
            # The checks read a part that fails, whatever failed, as a fault (their exit 5).
            f["refused"] = (f"{name}: the wheel {python} imports does not serve {path}'s code ({wheel}): a part "
                            f"that imports it would fail, and the check would read that as a fault")
            return f
    history = card_history(time.time() - HISTORY_S)
    f["card_last_hour"] = history
    if history["why"]:
        f["refused"] = (f"the card's last hour: {history['why']}. The pause does not run on a card that has just "
                        f"reset or whose driver has just started")
    return f


def prepare_out(out: Path) -> Optional[str]:
    """--out ready for a new pause: absent or empty; a start refused at
    the checks (its files only, results.json saying so) is moved aside
    into refused_<time>/. Why it cannot be used, or None."""
    if not out.exists():
        out.mkdir(parents=True)
        return None
    present = {p.name for p in out.iterdir() if not p.name.startswith("refused_")}
    if not present:
        return None
    results = out / "results.json"
    if present <= REFUSED_FILES and results.is_file():
        try:
            refused = json.loads(results.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            refused = {}
        if refused.get("exit") == 2 and str(refused.get("why", "")).startswith("not started"):
            aside = out / f"refused_{time.strftime('%Y%m%d_%H%M%S')}"
            aside.mkdir()
            for name in present:
                (out / name).replace(aside / name)
            return None
    return f"{out} is not empty ({', '.join(sorted(present)[:6])}): give a new --out"


def set_priority(idle: bool = False) -> None:
    """This process at below-normal priority (its tools inherit the class),
    or at Idle for the CPU-only readings after the card is let go, which
    may run beside the relaunched teaching (CLAUDE.md, "CPU diagnostics
    beside a run go at Idle priority")."""
    if sys.platform != "win32":
        os.nice(5 if not idle else 19)
        return
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.SetPriorityClass.restype = wintypes.BOOL
    # IDLE_PRIORITY_CLASS, BELOW_NORMAL_PRIORITY_CLASS
    if not k32.SetPriorityClass(k32.GetCurrentProcess(), 0x40 if idle else 0x4000):
        raise ctypes.WinError(ctypes.get_last_error())


def relaunch_check(out: Path, run: Path) -> List[str]:
    """What stands between the pause's end and the teaching's start again
    (README.md, "Running it"), each with what to do; empty when the STOP
    file may be removed and the chain started.
    - A process of the run or of the pause alive (the runner itself only
      until it writes CARD_DONE: after it, it reads files on the CPU).
    - OPEN in --out: a take whose launches were not waited for, whose end
      no runner read (the runner was killed, or the machine went down).
    - NOT_ORDINARY or FAULT in --out.
    The last two stand until LAUNCH_WAIT is in the run's folder: whoever
    runs the pause writes it there (the pause never writes in that
    folder), after checking the card for a FAULT."""
    blockers = []
    alive = tools_alive() if (out / CARD_DONE).is_file() else tools_alive(RUN_TOOLS + (RUNNER,))
    for line in alive:
        blockers.append(f"alive: {line}. The teaching starts again only once no process of the run or of the pause "
                        f"lives (a take of the pause killed while its launches were not waited for leaves OPEN)")
    waited = (run / "LAUNCH_WAIT").is_file()
    if (out / OPEN).is_file() and not waited:
        text = (out / OPEN).read_text(encoding="utf-8", errors="replace").strip().replace("\n", ", ")
        blockers.append(f"{OPEN} stands in {out} ({text}): a take whose launches were not waited for ended without "
                        f"the runner reading its end. Write LAUNCH_WAIT in {run} with that text before the teaching "
                        f"starts again; it then runs serialized until the cause is found and recorded")
    for name in (FAULT, NOT_ORDINARY):
        if (out / name).is_file() and not waited:
            text = (out / name).read_text(encoding="utf-8", errors="replace").strip()
            blockers.append(f"{name} in {out}: {text[:400]}. "
                            + ("Check the card with a small serialized product; if HIP is wedged, restart the "
                               "machine with the STOP file in place. Then " if name == FAULT else "")
                            + f"write LAUNCH_WAIT in {run} with this text (CLAUDE.md, 'The desktop's GPU')")
    return blockers
