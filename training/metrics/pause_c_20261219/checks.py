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
- `card_theirs`: whether the user's programs hold the card, read from
  Windows' counters, failing closed: a reading that cannot be taken takes
  the card as theirs.
- `run_probe`: the card probe (card_probe.py), in a fresh process, under
  a hard timeout, its process tree ended with every wait bounded
  (`end_tree`).
- `relaunch_check` and `relaunch_status`: whether the teaching may be
  started again after the pause, and what to do first when not, after a
  reading of the card's counters and a card probe of its own.

A copy of pause A's checks.py (training/metrics/pause_a_20261218/checks.py,
on main since the merge 6233017f; the file as it stands at 69a9ee73).
Copied, not imported: pause A's functions read its module's constants
(PAUSE_STOP_PREFIX, RUN_TOOLS, RUNNER), which pause C's differ from. The
functions it shares with pause A's file are byte-identical to pause A's,
but `git`, `preflight` and `relaunch_check`. The differences:
- this docstring;
- the imports: shutil out (pause A's preflight read the disk), tempfile,
  Tuple and scripts.gpu_yield in;
- PAUSE_STOP_PREFIX is "pause C" and RUNNER run_pause_c.py;
- the level of the user's programs (ENGINE_PCT, LEVEL_MB) and the
  counters' timeout (COUNTERS_TIMEOUT_S) are here, where pause A's runner
  held its level;
- RUN_TOOLS also names pause A's runner, the two checks, the card probe
  and the in-process readings' check of 2026-12-18;
- OPEN and NOT_ORDINARY stand for every part on the card, not only for a
  take whose launches do not wait (README.md, "Stops");
- `git` gives a call 20 s, not 60 (GIT_TIMEOUT_S), so that the checks fit
  the pause's bound, and ends its process tree past it (`bounded_run`,
  CALL_GRACE_S): Git's cmd\\git.exe is a launcher, and subprocess.run's
  timeout would not hold against its child;
- `preflight` reads the two checks' worktrees and the wheel each would
  import, through two new functions, `worktree_problem` and
  `wheel_status`, where pause A's read the pinned worktree, main's code,
  the wheel, the disk and the latest leg. Its arguments differ
  accordingly;
- `relaunch_check` takes its list of what is alive from `pause_alive`
  (pause A's own line, moved), which counts the runner until ENDED where
  pause A's counted it until CARD_DONE, and also counts any python
  process whose command line names the pause's folder; it names the
  runner reading the last part's end after CARD_DONE, gives OPEN only
  while no runner lives, and its texts name a part on the card where
  pause A's named a take whose launches did not wait;
- REFUSED_FILES, the files a refused start may hold, include the
  relaunch's probe log;
- `bounded_run`, `card_theirs`, `probe_env`, `probe_line`, `end_tree`,
  `run_probe` and `relaunch_status` are new.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from scripts import gpu_yield
from scripts.gpu_yield import tree_pids
from scripts.local_machine import display_driver_starts_since, display_resets_since

PAUSE_STOP_PREFIX = "pause C"            # how the orchestrator's STOP file begins (README.md, "Running it")
HISTORY_S = 3600.0                       # the card's history read before the pause: the last hour
# The run's tools and the pause's own: none may be alive outside the asking process's tree.
RUN_TOOLS = ("pg_teach", "teach_local", "teach_legs_local", "chain_20261207", "match_local", "simple_loop_local",
             "run_elo_batch", "pg_game_pass", "eval_inference_server", "elo_eval_game", "same_group_again",
             "two_steps_both_ways", "order_test", "async_hazard", "fault_stages", "profile_group", "pass_tokens",
             "run_pause_a", "dq_bins", "one_group_both_ways", "pdh_beside_hip", "card_probe")
RUNNER = "run_pause_c.py"
# The card is the user's while another program uses 25% of an engine or holds 3,600 MB: the checks' own level
# (training/metrics/wait_cause_20261216/two_steps_both_ways.py, OTHERS_MB), which each reads again.
ENGINE_PCT, LEVEL_MB = 25.0, 3600.0
# Each of the two readings of the card's counters (Get-Counter for the engines' time, PDH for the memory), at
# most: they answered in 1.6 s and 0.1 s on 2026-12-18. One that does not answer reads as no reading.
COUNTERS_TIMEOUT_S = 20.0
# Each git call and each run of kernel_status.py in the checks before the pause, at most: they answer in under
# a second here, and the pause's bound counts from the runner's start (README.md, "The bound"). Past it, the
# call's process tree is ended (`bounded_run`), with CALL_GRACE_S between the terminate and the kill and again
# after it.
GIT_TIMEOUT_S = 20.0
WHEEL_TIMEOUT_S = 60.0
CALL_GRACE_S = 2.0
# The card probe (card_probe.py): a card that computes answers in about 20 s (torch's import and the card's
# first use); past PROBE_TIMEOUT_S its process tree is killed, with PROBE_GRACE_S between the terminate and the
# kill and again after it.
PROBE = Path(__file__).resolve().parent / "card_probe.py"
PROBE_TIMEOUT_S = 120.0
PROBE_GRACE_S = 5.0
# The runner writes ENDED within AFTER_CARD_DONE_S of CARD_DONE: its one reading of Windows after the last part (a
# settle of 10 s, then the resets and the driver's starts since the pause began, given up past 100 s) and its
# records. --check-relaunch waits that long for ENDED, and 10 s more, when CARD_DONE stands and the runner lives.
AFTER_CARD_DONE_S = 120.0
ENDED_WAIT_S = AFTER_CARD_DONE_S + 10.0
# Files in --out (README.md, "Outputs").
OPEN = "OPEN"                            # stands while a part of the pause runs on the card
NOT_ORDINARY = "NOT_ORDINARY"            # an end of a part on the card that was not an ordinary one
FAULT = "FAULT"
CARD_DONE = "CARD_DONE"                  # nothing of the pause is on the card from here on
ENDED = "ENDED"                          # the runner's exit status and why
BASELINE_PROBE_LOG = "card_probe.log"    # the runner's probe, before the first check
RELAUNCH_PROBE_LOG = "relaunch_probe.log"    # --check-relaunch's probe
REFUSED_FILES = {"runner.log", "preflight.json", "results.json", "summary.txt", ENDED, RELAUNCH_PROBE_LOG}


def bounded_run(cmd: List[str], cwd: Path, timeout_s: float,
                env: Optional[Dict[str, str]] = None) -> Tuple[int, str, str]:
    """`cmd`'s status, output and errors. Past `timeout_s` its process tree
    is ended (`end_tree`, CALL_GRACE_S) and subprocess.TimeoutExpired
    raised. Not subprocess.run: on Windows its timeout kills the process
    alone, then reads its pipes with no bound, and a venv's python.exe and
    Git's cmd\\git.exe are launchers whose child holds those pipes, so a
    child that hangs would hold the caller. Here the output goes to
    temporary files, read once the process has ended."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        p = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=out, stderr=err, env=env)
        try:
            rc = p.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            end_tree(p, grace_s=CALL_GRACE_S)
            raise
        texts = []
        for f in (out, err):
            f.seek(0)
            texts.append(f.read().decode("utf-8", errors="replace"))
    return rc, texts[0], texts[1]


def git(args: List[str], cwd: Path) -> str:
    """A git command that writes nothing (--no-optional-locks: no index
    refresh), ended past GIT_TIMEOUT_S (`bounded_run`)."""
    rc, out, err = bounded_run(["git", "--no-optional-locks", *args], cwd, GIT_TIMEOUT_S)
    return out.strip() if rc == 0 else f"(git failed: {err.strip()[:200]})"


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
    when it gave no answer (ended past WHEEL_TIMEOUT_S: `bounded_run`)."""
    try:
        _rc, out, _err = bounded_run([str(python), "tools/kernel_status.py", "--json"], worktree, WHEEL_TIMEOUT_S,
                                     env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        return json.loads(out)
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


def pause_alive(out: Path) -> List[str]:
    """The processes of the run or of the pause alive (tools_alive): the
    run's tools and the pause's programs, any python process whose command
    line names the pause's folder (every process of a part carries it, the
    dq tests' pytest among them, whose own names none of RUN_TOOLS), and
    the pause's runner until it writes ENDED: after CARD_DONE it is on the
    CPU, but it still reads the last part's end (display resets, starts of
    the driver, HIP errors in its logs), which may be a fault."""
    names = RUN_TOOLS + (str(out), out.as_posix())
    if (out / ENDED).is_file():
        return [line for line in tools_alive(names) if RUNNER not in line]
    return tools_alive(names + (RUNNER,))


def relaunch_check(out: Path, run: Path) -> List[str]:
    """What stands between the pause's end and the teaching's start again
    (README.md, "Running it"), each with what to do; empty when the STOP
    file may be removed and the chain started (once the card probe of
    `relaunch_status` has read right).
    - A process of the run or of the pause alive (`pause_alive`).
    - OPEN in --out with no runner alive: a part on the card whose end no
      runner read (the runner was killed, or the machine went down). While
      the runner lives, OPEN is the part it runs or whose end it reads.
    - NOT_ORDINARY or FAULT in --out.
    The last two stand until LAUNCH_WAIT is in the run's folder: whoever
    runs the pause writes it there (the pause never writes in that
    folder), after checking the card for a FAULT."""
    blockers = []
    alive = pause_alive(out)
    for line in alive:
        if RUNNER in line and (out / CARD_DONE).is_file():
            blockers.append(f"alive: {line}. The runner is reading the end of the pause's last part (CARD_DONE "
                            f"stands: nothing of the pause is on the card). Run --check-relaunch again once ENDED "
                            f"stands in {out}")
        else:
            blockers.append(f"alive: {line}. The teaching starts again only once no process of the run or of the "
                            f"pause lives (a part of the pause killed on the card leaves OPEN)")
    waited = (run / "LAUNCH_WAIT").is_file()
    if (out / OPEN).is_file() and not waited and not any(RUNNER in line for line in alive):
        text = (out / OPEN).read_text(encoding="utf-8", errors="replace").strip().replace("\n", ", ")
        blockers.append(f"{OPEN} stands in {out} ({text}): a part on the card ended without the runner reading its "
                        f"end. Write LAUNCH_WAIT in {run} with that text before the teaching starts again; it then "
                        f"runs serialized until the cause is found and recorded")
    for name in (FAULT, NOT_ORDINARY):
        if (out / name).is_file() and not waited:
            text = (out / name).read_text(encoding="utf-8", errors="replace").strip()
            blockers.append(f"{name} in {out}: {text[:400]}. "
                            + ("Check the card with a small serialized product; if HIP is wedged, restart the "
                               "machine with the STOP file in place. Then " if name == FAULT else "")
                            + f"write LAUNCH_WAIT in {run} with this text (CLAUDE.md, 'The desktop's GPU')")
    return blockers


def card_theirs(timeout_s: float = COUNTERS_TIMEOUT_S) -> Optional[str]:
    """Why the card is the user's now, or None when it is free: Windows'
    counters (scripts/gpu_yield.py) read once, outside this process's tree,
    against ENGINE_PCT and LEVEL_MB. It fails closed. gpu_yield reads a
    counter that timed out or failed as no use (an engine reading with no
    process, a memory reading with no adapter), which would read as free:
    here such a reading says that the counters could not be read, and the
    card is taken as the user's. A reading that answers is never empty on
    this machine: on 2026-12-18 it named 16 processes on the card's engines
    and 3 adapters."""
    unread: List[str] = []

    def engines() -> Dict[int, float]:
        use = gpu_yield.gpu_use_by_pid(timeout_s)
        if not use:
            unread.append("the engines' time")
        return use

    def memory() -> gpu_yield.Memory:
        reading = gpu_yield.gpu_memory(timeout_s)
        if not reading[0]:
            unread.append("the adapters' memory")
        return reading

    policy = gpu_yield.GpuYield(threshold=ENGINE_PCT, memory_mb=LEVEL_MB, sample=engines, memory_sample=memory)
    why = policy.busy_now(tree_pids(os.getpid()))
    if why:
        return why
    if unread:
        return f"its counters could not be read ({' and '.join(unread)}), so it is taken as the user's"
    return None


def probe_env() -> Dict[str, str]:
    """The probe's environment: this process's, every launch waited for
    (AMD_SERIALIZE_KERNEL=3, no AMD_SERIALIZE_COPY), nothing of the
    runtime's log, and the RX 6600 picked (device 1 here; 0 is the
    integrated GPU)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AMD_SERIALIZE_", "AMD_LOG"))}
    env.update(HIP_VISIBLE_DEVICES="1", AMD_SERIALIZE_KERNEL="3")
    return env


def probe_line(log: Path) -> Dict:
    """The probe's JSON line in its last run's part of `log`, or {}."""
    text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    for line in reversed(text.rsplit("\n==== ", 1)[-1].splitlines()[1:]):
        try:
            reading = json.loads(line)
        except ValueError:
            continue
        if isinstance(reading, dict) and "ok" in reading:
            return reading
    return {}


def end_tree(p: subprocess.Popen, grace_s: float) -> List[int]:
    """`p` and every process under it ended as scripts/local_machine.py's
    kill_tree ends them (terminate, `grace_s`, kill, `grace_s`), with no
    wait past that: kill_tree's last wait, for `p` itself, has no bound,
    and a process stuck in the driver may not end. The ids of those still
    alive after it; empty when every one ended."""
    import psutil
    try:
        root = psutil.Process(p.pid)
        procs = [root] + root.children(recursive=True)     # listed before the root goes
    except psutil.NoSuchProcess:
        procs = []
    for q in procs:
        try:
            q.terminate()
        except psutil.NoSuchProcess:
            pass
    _gone, alive = psutil.wait_procs(procs, timeout=grace_s)
    for q in alive:
        try:
            q.kill()
        except psutil.NoSuchProcess:
            pass
    _gone, alive = psutil.wait_procs(alive, timeout=grace_s)
    try:
        p.wait(timeout=0.5)                     # its status, when it has ended
    except subprocess.TimeoutExpired:
        pass
    return sorted(q.pid for q in alive)


def run_probe(python: Path, log: Path, device: str = "cuda", timeout_s: float = PROBE_TIMEOUT_S,
              script: Path = PROBE) -> Dict:
    """The card probe (card_probe.py) in a fresh process: `python -I`, from
    an empty temporary folder, so that nothing of any checkout is on its
    path, in `probe_env`. Its output is appended to `log`. Past
    `timeout_s` its process tree is ended (`end_tree`), and "survivors"
    names the processes that would not end. "ok" only when it ended 0 and
    its line says every value read right; "why" otherwise."""
    cmd = [str(python), "-I", str(script), "--device", device]
    log.parent.mkdir(parents=True, exist_ok=True)
    t0, rc, survivors = time.monotonic(), None, []
    with tempfile.TemporaryDirectory(prefix="pause_c_probe_", ignore_cleanup_errors=True) as cwd:
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)} (in {cwd})\n")
            f.flush()
            p = subprocess.Popen(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=probe_env())
            try:
                rc = p.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                pass
            finally:
                if p.poll() is None or rc is None:
                    survivors = end_tree(p, grace_s=PROBE_GRACE_S)
    reading = probe_line(log)
    ok = rc == 0 and reading.get("ok") is True
    if ok:
        why = None
    elif survivors:
        why = (f"did not finish in {timeout_s:g} s, and its processes {survivors} could not be ended: they may hold "
               f"the card")
    elif rc is None:
        why = f"did not finish in {timeout_s:g} s: its process tree was killed"
    else:
        why = f"ended rc={rc}: {reading.get('why') or 'with no line of its reading'}"
    return {"ok": ok, "rc": rc, "seconds": round(time.monotonic() - t0, 1), "why": why, "reading": reading,
            "log": str(log), "survivors": survivors}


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
    nothing."""
    deadline = time.monotonic() + ENDED_WAIT_S
    while ((out / CARD_DONE).is_file() and not (out / ENDED).is_file() and time.monotonic() < deadline
           and tools_alive((RUNNER,))):
        time.sleep(1.0)
    blockers = relaunch_check(out, run)
    if pause_alive(out):
        return 4, blockers + ["the card probe was not run: a process of the run or of the pause is alive (above). "
                              "Run --check-relaunch again once none is"]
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
    return 0, ["clear: nothing of pause C stands before the teaching starts again (its relaunch on departure 12's "
               "pin is the run's session's)", read]
