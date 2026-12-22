"""Play the averaged weights' match at a leg's end with nobody there, then
start the run again (prereg.md beside this file; item 17 of
docs/large_network_prereg_20261204.md and its change 1).

Usage: unattended_match.py <pinned worktree> <its commit> <teaching folder> <step> <log folder> [--hours 24] [--fake]

One process from before the leg's match to the run's restart, started
outside any session: on 2026-12-21 the programs were a session's own tasks,
and closing it ended the match and the restart with it.

1. stop_at_match.py writes the STOP once the leg's match has started, so the
   legs' runner ends after that match.
2. This program waits for the run's programs to end.
3. It picks the decay by the registration's rule from probe_ema.jsonl's rows
   at the step, and logs the plain gap and the difference it leads to
   expect, before the match plays.
4. ema_match_run.py plays the match, with its own checks and its cut.
5. This program removes its STOP and starts the run's scheduled task,
   whatever came of the match, an error of its own included. It leaves the
   run standing only where a session must read something first: LAUNCH_WAIT
   or LEG_OPEN stands, the STOP is not its own, or the pinned worktree is
   not the clean commit it was given.

Exit 0: the run is alive again. 1: no STOP was written, and the run goes on
untouched. 3: the run stands, the last line says why.
--fake (a test, off the card): the match is ema_match_run.py's stand-in, the
run's real programs are not looked at, and the task is not started.
"""
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
WORDS = "ema match,"
TASK = "Wesnoth AI - restart training at sign-in"
# In parts, so that no command line that names this file's text holds them.
RUN_NAMES = ("chain" + "_20261207.py", "teach" + "_legs_local", "teach" + "_local", "simple_loop" + "_local",
             "match" + "_local")
SLOPES = (282.0, 435.0)      # Elo a nat: the registration's range for the expected difference
LOOK_S = 15.0


def say(*words) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *words, flush=True)


def run_alive():
    me = psutil.Process()
    mine = {me.pid, *[q.pid for q in me.parents()], *[q.pid for q in me.children(recursive=True)]}
    alive = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.info["pid"] not in mine and (p.info["name"] or "").lower().startswith("python") and any(
                    n in " ".join(p.info["cmdline"] or []) for n in RUN_NAMES):
                alive.append(p.info["pid"])
        except (psutil.Error, OSError):
            continue
    return alive


def child(cwd: Path, *args) -> int:
    env = dict(os.environ, HIP_VISIBLE_DEVICES="1", PYTHONUTF8="1")
    done = subprocess.run([sys.executable, "-u", *map(str, args)], cwd=cwd, env=env)
    return done.returncode


def pick(teaching: Path, step: int) -> str:
    """The decay with the lower KL at the step; 0.99 within 0.005 nats."""
    rows = {}
    for line in (teaching / "probe_ema.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line) if line.strip() else {}
        if r.get("step") == step:
            rows[str(r["decay"])] = r
    low, slow = rows["0.99"], rows["0.998"]
    d = "0.998" if slow["teacher_kl"] < low["teacher_kl"] - 0.005 else "0.99"
    gap = rows[d]["raw_teacher_kl"] - rows[d]["teacher_kl"]
    say(f"step {step}: KL {low['teacher_kl']:.4f} at 0.99, {slow['teacher_kl']:.4f} at 0.998, "
        f"{rows[d]['raw_teacher_kl']:.4f} for the weights of record: decay {d}, plain gap {gap:.4f} nats, "
        f"expected difference {SLOPES[0] * gap:+.0f} to {SLOPES[1] * gap:+.0f} Elo (written before the match plays)")
    return d


def stands(worktree: Path, commit: str, teaching: Path):
    """Why the run is left standing, or None."""
    try:
        text = (teaching / "STOP").read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return "the STOP is gone: someone else acted"
    if not text.startswith(WORDS):
        return f"the STOP is not this program's (it begins {text[:40]!r})"
    for name in ("LAUNCH_WAIT", "LEG_OPEN"):
        if (teaching / name).exists():
            return f"{name} stands: a session reads the cause first"

    def git(*args) -> str:
        return subprocess.run(["git", "-C", str(worktree), *args], capture_output=True, text=True, timeout=120,
                              check=True).stdout.strip()
    if not git("rev-parse", "HEAD").startswith(commit):
        return f"the pinned worktree is not at {commit}"
    if git("status", "--porcelain", "-uno"):
        return "the pinned worktree is not clean"
    return None


def restart(worktree: Path, commit: str, teaching: Path, fake: bool) -> int:
    why = stands(worktree, commit, teaching)
    if why:
        say("THE RUN STANDS:", why)
        return 3
    (teaching / "STOP").unlink()
    if fake:
        say("fake: the STOP is removed; the task would be started")
        return 0
    for attempt in (1, 2, 3):
        done = subprocess.run(["schtasks", "/Run", "/TN", TASK], capture_output=True, text=True, timeout=120)
        say(f"the STOP is removed; the task is started ({attempt}): rc {done.returncode} "
            f"{(done.stdout or done.stderr).strip()[:160]}")
        for _ in range(6):
            time.sleep(LOOK_S)
            alive = run_alive()
            if alive:
                say(f"the run is alive again ({alive})")
                return 0
    say("THE RUN STANDS: the task was started three times and no program of the run is alive")
    return 3


def main() -> int:
    worktree, commit, teaching, step, logs = (Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]),
                                              Path(sys.argv[5]))
    rest = sys.argv[6:]
    hours, fake = (rest[rest.index("--hours") + 1] if "--hours" in rest else "24"), "--fake" in rest
    assert len(commit) >= 8 and worktree.is_dir() and teaching.is_dir()
    rc = child(HERE, HERE / "stop_at_match.py", teaching, step, hours,
               f"{WORDS} {time.strftime('%Y-%m-%d')}: the averages of step {step} play after the leg's match "
               "(item 17, change 1); unattended_match.py removes this file and starts the run again")
    if rc != 0:
        say(f"no STOP written (rc {rc}): the run goes on untouched")
        return 1
    try:
        sys.path.insert(0, str(worktree))
        from scripts.local_machine import keep_awake
        keep_awake()
        while not fake and run_alive():
            time.sleep(LOOK_S)
        say("the run's programs have ended")
        rc = child(worktree, HERE / "ema_match_run.py", worktree, teaching, step, pick(teaching, step), logs, WORDS,
                   *(["--fake"] if fake else []))
        say(f"the averages' match ended rc={rc}")
    except Exception:                       # noqa: BLE001 - whatever failed, the run must start again
        say("an error of this program, the run starts again:\n" + traceback.format_exc())
    return restart(worktree, commit, teaching, fake)


if __name__ == "__main__":
    sys.exit(main())
