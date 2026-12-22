"""Play the averaged weights' match at a leg's end, as the legs' runner
plays the leg's own (training/metrics/ema_match_20261221/prereg.md).

Usage (cwd: the run's pinned worktree; HIP_VISIBLE_DEVICES=1; the main venv's python):
    ema_match_run.py <pinned worktree> <teaching folder> <step> <decay> <log folder> <the STOP's first words>
                     [--cut-min 115] [--dry] [--fake]

The command is the leg's own, read from the teaching's matches.log (the
header line of its start), with the label (e<step>), the checkpoint
(ema/step_<step>/pi_ema_<decay>.pt) and the folder (matches/ema_<step>)
changed. It runs through the runner's own run_match (scripts/local_machine.py
of the pinned worktree): the tool's environment, the stepping aside for the
user's programs at the match's level, the display resets counted while it
plays. Its lines go to <log folder>/runner.log and matches.log, outside the
run's folder; the match's games and result are in the run's
matches/ema_<step>.

Not started (exit 3, nothing run) unless: the planned STOP stands, no
program of the run is alive, LAUNCH_WAIT does not stand, the leg's match at
<step> is complete in legs.json, the average's file is there, and teach.log
holds no PG_EMA_SET_ASIDE since the tool's last start.

An end that is not an ordinary one (a display reset while it played, the
match stopping itself, attempts ended at a start of the display driver, or
any failed end that is not its cut) writes LAUNCH_WAIT in the teaching's
folder with the reason, as the runner does for a leg's match: the legs then
run with the wait at each launch until the session has read the cause, and
the program that would start the run again gives way.

Exit 0: the match ended complete. 124: cut. 5: not an ordinary end
(LAUNCH_WAIT written). Other: the match's own status. This program never
removes the STOP and never starts the run. It holds the machine awake
while it lives, as the runner does (keep_awake).
--dry: the command and the checks but the run's programs, nothing run. --fake (a test of this
program's path, off the card): a three-second stand-in for the tool, no
stepping aside, and LAUNCH_WAIT is not written.
"""
import json
import os
import sys
import time
from pathlib import Path

import psutil

RUN_NAMES = ("chain" + "_20261207.py", "teach" + "_legs_local", "teach" + "_local", "simple_loop" + "_local",
             "match" + "_local")
MATCH_MB, YIELD_PCT, QUIET_MIN = 4650.0, 25.0, 10.0      # the chain's YIELD_TEACH for a leg's match


def say(*words) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *words, flush=True)


def run_alive():
    """The run's programs alive, this program and its launchers left out (its
    own command line names the log folder, which holds one of the names so that
    the fallbacks count it as alive while it waits for the card)."""
    me = psutil.Process()
    mine = {me.pid, *[q.pid for q in me.parents()]}
    alive = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.info["pid"] in mine:
                continue
            if (p.info["name"] or "").lower().startswith("python") and any(
                    n in " ".join(p.info["cmdline"] or []) for n in RUN_NAMES):
                alive.append(p.info["pid"])
        except (psutil.Error, OSError):
            continue
    return alive


def leg_command(teaching: Path, step: int):
    """(python, cmd) of the leg's match at `step`, from matches.log's header line."""
    want = f"scripts/match_local.py --label t{step:06d} "
    found = None
    for ln in (teaching / "matches.log").read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("==== ") and want in ln:
            found = ln
    if found is None:
        raise SystemExit(f"no start of the leg's match at step {step} in matches.log")
    tokens = found.split()
    assert tokens[4] == "-u" and tokens[5] == "scripts/match_local.py", tokens[:7]
    return tokens[3], tokens[5:]


def swap(cmd, flag: str, value: str):
    i = cmd.index(flag)
    return cmd[:i + 1] + [value] + cmd[i + 2:]


def refusal(teaching: Path, step: int, ck: Path, words: str, alive_too: bool = True):
    """Why the match is not started, or None."""
    try:
        text = (teaching / "STOP").read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return "no STOP stands: the run is not stopped for this"
    if not text.startswith(words):
        return f"the STOP is not the planned one (it begins {text[:40]!r})"
    alive = run_alive() if alive_too else []
    if alive:
        return f"programs of the run are alive ({alive})"
    for name in ("LAUNCH_WAIT", "LEG_OPEN"):
        if (teaching / name).exists():
            return f"{name} stands"
    legs = json.loads((teaching / "legs.json").read_text(encoding="utf-8"))
    last = legs[-1] if legs else {}
    if int(last.get("step", -1)) != step or not last.get("complete"):
        return f"the leg's match at step {step} is not complete in legs.json (last: {last.get('step')}, " \
               f"complete {last.get('complete')})"
    if not ck.is_file():
        return f"the average's file is missing ({ck})"
    teach = (teaching / "teach.log").read_text(encoding="utf-8", errors="replace")
    since = teach[teach.rfind("\n==== "):] if "\n==== " in teach else teach
    if "PG_EMA_SET_ASIDE" in since:
        return "teach.log holds PG_EMA_SET_ASIDE since the tool's last start"
    return None


def main() -> int:
    if sys.argv[1] == "--alive":                   # a test: the run's programs as this program sees them
        print(sorted(run_alive()))
        return 0
    worktree, teaching, step, decay = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    logs, words, rest = Path(sys.argv[5]), sys.argv[6], sys.argv[7:]
    dry, fake = "--dry" in rest, "--fake" in rest
    cut = float(rest[rest.index("--cut-min") + 1]) if "--cut-min" in rest else 115.0
    assert Path.cwd().resolve() == worktree.resolve(), "run it from the pinned worktree"
    assert os.environ.get("HIP_VISIBLE_DEVICES") == "1", "HIP_VISIBLE_DEVICES=1 is the runner's"
    sys.path.insert(0, str(worktree))
    from scripts.gpu_yield import GpuYield
    from scripts.local_machine import (
        WatchedRunner, display_resets_since, keep_awake, log, reset_reason, run_match, run_tool,
    )
    from scripts.match_local import EXIT_HALTED, OWN_STOPS, driver_ends

    ck = teaching / "ema" / f"step_{step:06d}" / f"pi_ema_{decay}.pt"
    out = teaching / "matches" / f"ema_{step:06d}"
    python, cmd = leg_command(teaching, step)
    for flag, value in (("--label", f"e{step:06d}"), ("--checkpoint", str(ck)), ("--out", str(out))):
        cmd = swap(cmd, flag, value)
    say("the command:", python, "-u", " ".join(cmd))
    why = refusal(teaching, step, ck, words, alive_too=not (dry or fake))
    if why:
        say("NOT STARTED:", why)
        return 3
    if dry:
        say("dry: every check passes; nothing is run")
        return 0
    logs.mkdir(parents=True, exist_ok=True)
    keep_awake()
    policy = None if fake else GpuYield(threshold=YIELD_PCT, memory_mb=MATCH_MB, quiet_minutes=QUIET_MIN)
    if fake:
        cmd = ["-c", "import time; print('stand-in'); time.sleep(3)"]
    watched = WatchedRunner(run_tool, display_resets_since)
    name = f"match of the average at step {step}"
    rc = run_match(logs, name, cmd, "matches.log", cut, python, gpu_yield=policy, runner=watched, poll_s=60.0)
    n, ends = watched.n, driver_ends(out)
    result = {}
    try:
        result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    complete = rc == 0 and result.get("elo") is not None and bool(result.get("complete"))
    why = None
    if n:
        why = reset_reason(n, name)
    elif rc == EXIT_HALTED:
        why = f"the {name} stopped itself (rc {EXIT_HALTED})"
    elif ends:
        why = f"the {name} had {len(ends)} attempt(s) end at a start of the display driver (the last: {ends[-1]})"
    elif rc not in (0, 124, *OWN_STOPS):
        why = f"the {name} ended rc={rc}: a failed end whose cause is not read"
    if why:
        path = teaching / "LAUNCH_WAIT"
        if not path.exists() and not fake:
            path.write_text(why + " (written by the run session's program for that match)\n", encoding="utf-8")
        log(logs, f"LAUNCH_WAIT written in the teaching's folder: {why}")
        say("NOT AN ORDINARY END:", why)
        return 5
    if complete:
        log(logs, f"{name}: {result['elo']:+.1f} +- {result['se']:.1f} Elo against the reference "
                  f"({result.get('wins')} of {result.get('decisive')} decisive games)")
    else:
        log(logs, f"{name}: ended rc={rc} without all its games: recorded as it is, no difference is read")
    say("ended:", "complete" if complete else f"not complete (rc {rc})")
    return 0 if complete else (rc if rc else 1)


if __name__ == "__main__":
    sys.exit(main())
