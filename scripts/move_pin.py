"""Move the run's pinned worktree to another commit, at a stop of its own.

    python move_pin.py <pinned worktree> <its commit> <new commit> <the run's folder> "<why>" [-- <a program> ...]

The run's folder is the teaching's, or the one of the network's own games
(scripts/simple_loop_local.py, "the loop"). The teaching has two, that of
decisions and that of whole turns, and a move may lead from the one to the
other: both are looked at whichever is named (`folders`). The program writes
a STOP there, waits until the run's programs have ended, checks the new commit
out, removes the STOP and starts the run's scheduled task. Then it watches
until the new commit has shown that it works: a step of the teaching, or the
games, the pass and the step of a round of the loop (`done_so_far`). Where
the run ends before that, the old commit comes back and the task is started
again. Start it outside any session: closing a session ends the tasks it
started.

The teaching reads the STOP between two steps, the loop between two of its
programs: up to an hour and a quarter later. The watch on the loop then
takes up to a whole round, and a match where one is due. A pass of the loop
that was stopped for the user's programs has saved what it had summed, and
only the same code takes that up: a move to another commit deletes the save,
and the pass starts over.

Not for a commit that changes the rules or what the network reads: the pass
of the one refuses the games that the other has played in the round. Such a
change comes between two rounds, by hand.

A program named after `--` has the card between the run's end and its start,
for JOB_S at most, or for the H hours that `--hours=H` before its name gives
it, whatever comes of it. A display reset meanwhile writes LAUNCH_WAIT for the
run, as one of the run's own does. With <new commit> the same as <its commit>
that is all the stop is for.

Refused, with nothing touched, unless the run is at work from the clean
commit named, with no STOP and no LAUNCH_WAIT and no other program like this
one about. The teaching must be taking steps, more than 100 of them before
the next leg's end. Once its STOP is written, whatever fails is said and
tried again on the old commit. What leaves the run standing is a STOP that
someone else wrote or added a line to, a display reset's, the kill
criterion's, or that of a match which stopped itself.

Exit 0: the run goes on from the new commit. 1: refused. 2: it goes on from
the old one. 3: the run stands; the last line says why.

A program that has the card at a stop of its own (its STOP one line that
begins with WORDS) ends with `go_on`, which is everything after the STOP. Its
failure scenes are tests/test_move_pin.py. If the machine restarts while such
a STOP stands, the script that the run's scheduled task runs at the sign-in
removes it and starts the run (restart_chain_at_signin.ps1, beside the
launcher outside the repository).
"""
import json
import ntpath
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.local_machine import display_resets_since, keep_awake, kill_tree, reset_reason  # noqa: E402

WORDS = "pin move,"
TASK = "Wesnoth AI - restart training at sign-in"
# In parts, so that no command line that names this file's text holds them.
TOOL = "teach" + "_local.py"     # takes the steps
LOOP = "simple_loop" + "_local.py"
RUN_NAMES = ("chain" + "_20261207.py", "teach" + "_legs_local.py", TOOL, LOOP, "match" + "_local.py")
MOVERS = ("move_pin.py", "loop_trial.py")          # programs that stop the run and start it again
# How a runner repeats in its log the reason that it writes in STOP: (log, the words before, the words after).
OWN_WORDS = (("runner.log", "STOPPED: ", ""), ("teach.log", "PG_TEACH_STOPPED ", ""),
             ("runner.log", "FAILED: ", "; the STOP file is written"),
             ("runner.log", "STOPPED: ", "; delete the STOP file to resume"))
PARTS = ("_play.done", "_pass.done", "_step.done")               # the markers of a round of the loop
SHOWN = "a step of the teaching, or the games, the pass and the step of a round"
LEG, MARGIN = 1000, 100
LOOK_S, SAY_S, ALIVE_S, CHECKOUT_S, JOB_S = 5.0, 45 * 60.0, 90.0, 60.0, 2 * 3600.0
STARTS = 5                       # of one commit: the launcher refuses while it sees a python that bears a run's name


def say(*words) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *words, flush=True)


def run_alive(names=RUN_NAMES):
    """The run's programs: a python with a file of one of those very names among its arguments (a test of one is
    none)."""
    return [p.info["pid"] for p in psutil.process_iter(["pid", "name", "cmdline"])
            if (p.info["name"] or "").lower().startswith("python")
            and any(ntpath.basename(a) in names for a in p.info["cmdline"] or [])]


def ended() -> bool:
    return not (run_alive() or (time.sleep(LOOK_S), run_alive())[1])


def start_task() -> None:
    """The run's task asked to start. No answer is no error: whether the run comes alive decides."""
    try:
        done = subprocess.run(["schtasks", "/Run", "/TN", TASK], capture_output=True, text=True, timeout=120)
        say(f"the task is started: rc {done.returncode} {(done.stdout or done.stderr).strip()[:160]}")
    except (OSError, subprocess.SubprocessError) as error:
        say(f"the task's start gave no answer: {error!r}")


def git(worktree: Path, *args, check=True) -> str:
    done = subprocess.run(["git", "-C", str(worktree), *args], capture_output=True, text=True, timeout=120)
    if done.stderr.strip():
        say(f"git {args[0]}: rc {done.returncode} {done.stderr.strip()[:300]}")
    if check:
        done.check_returncode()
    return done.stdout.strip()


def at(worktree: Path, commit: str) -> bool:
    """Whether the worktree is at the commit, with no tracked file changed."""
    return git(worktree, "rev-parse", "HEAD").startswith(commit) and not git(worktree, "status", "--porcelain", "-uno")


def tail(path: Path) -> str:
    with open(path, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 20000))
        return f.read().decode("utf-8", errors="replace")


def last_step(teaching: Path) -> int:
    return int(json.loads(tail(teaching / "log.jsonl").strip().splitlines()[-1])["step"])


def is_loop(run: Path) -> bool:
    return (run / "r0000_step.done").exists()


def folders(run: Path) -> list:
    """`run` and, for a folder of the teaching, the other one beside it. The teaching of decisions stands in
    teaching/, that of whole turns, which goes on from it, in turns/ (item 26 of
    docs/large_network_prereg_20261204.md): the commits before that one work in teaching/ whichever is given."""
    beside = [] if is_loop(run) else [run.with_name(name) for name in ("teaching", "turns")]
    return [run, *(d for d in beside if d != run and d.is_dir())]


def at_work(run: Path) -> Path:
    """The folder that the run is at work in: the loop's beside the teaching once the network's own games have begun,
    which is the chain's rule too (`own_games_begun`)."""
    loop = run.with_name("loop")
    return loop if is_loop(loop) else run


def done_so_far(run: Path) -> int:
    """What the run has done, in thirds of what shows that a commit works (SHOWN): a round's games, its pass and its
    step, each of which can fail by itself, or a step of the teaching for all three. Three parts of the loop in a row
    are one of each, wherever in a round they begin. The loop beside the teaching counts too: it begins where the
    teaching ends, and no step comes after that. The marker of its start network's copy is no part. So does the
    teaching's other folder."""
    loop = run if is_loop(run) else run.with_name("loop")
    parts = sum(p.name.endswith(PARTS) and p.name != "r0000_step.done" for p in loop.glob("r*.done"))
    if loop == run:
        return parts
    return 3 * sum(last_step(d) for d in folders(run) if d == run or (d / "log.jsonl").exists()) + parts


def wait(until, seconds: float) -> bool:
    """Whether `until` came true in that many seconds of looks. A look that fails is no answer: the next is asked."""
    for _ in range(max(1, int(seconds / LOOK_S))):
        try:
            if until():
                return True
        except Exception:                   # noqa: BLE001 - said, and asked again
            say("a look failed, the next one decides:", traceback.format_exc().splitlines()[-1])
        time.sleep(LOOK_S)
    return False


def refusal(worktree: Path, old: str, new: str, run: Path, legs_end: bool = False):
    """Why nothing may be touched, or None. `legs_end`: the stop is to come after the leg's match, so the steps
    left to it are not read."""
    if any(name[:-3] in " ".join(sys.argv[1:]) for name in RUN_NAMES):
        return "an argument bears the name of a program of the run: the launcher would take this one for it"
    if not at(worktree, old):
        return f"the pinned worktree is not the clean {old}"
    if not git(worktree, "rev-parse", f"{new}^{{commit}}").startswith(new):
        return f"{new} is not a commit's own name"
    for folder in folders(run):
        for name in ("STOP", "LAUNCH_WAIT"):
            if (folder / name).exists():
                return f"{name} stands in {folder}"
    # A virtual environment's python starts another with the same arguments: this program's own are not another's.
    if set(run_alive(MOVERS)) - {os.getpid(), *(p.pid for p in psutil.Process().parents())}:
        return "another program that stops the run and starts it again is alive"
    if is_loop(run):
        return None if run_alive((LOOP,)) else "the loop is not running"
    if not run_alive((TOOL,)):               # a match plays, or the run waits for the card
        return "the run is not taking steps"
    logs = [d / "log.jsonl" for d in folders(run) if (d / "log.jsonl").exists()]
    if logs and (at_work_in := max(logs, key=lambda p: p.stat().st_mtime).parent) != run:
        return f"the run takes its steps in {at_work_in}"
    left = LEG - last_step(run) % LEG
    if not legs_end and (left <= MARGIN or left == LEG):
        return f"{left % LEG} steps are left to the leg's end"
    return None


def not_to_remove(run: Path, going_back: bool):
    """What the STOP that stands says, where it is neither this program's own line nor (going back) one that the
    failed start wrote itself, which its log repeats between words of its own (OWN_WORDS). A display reset's stands,
    and so does that of a match of the loop's that halted itself: its reason has a STOP of its own beside the
    games."""
    stop = run / "STOP"
    if not stop.exists():
        return None
    said = stop.read_text(encoding="utf-8", errors="replace").strip()
    if said.startswith(WORDS) and "\n" not in said:
        return None
    if going_back and not any(words in said for words in ("display-driver reset", "stopped itself")) and any(
            line.endswith(before + said + after)
            for name, before, after in OWN_WORDS if (run / name).exists()
            for line in tail(run / name).splitlines()):
        return None
    return said or "an empty STOP file"


def starts(worktree: Path, commit: str, run: Path) -> bool:
    """With no program of the run alive: the commit checked out (-f: the
    tree was read clean before the STOP, so this undoes only a checkout that
    stuck half-way), the STOP removed, the task started until the run is
    alive. Whether it lives until it has shown that it works
    (`done_so_far`), however long it waits for the card."""
    stop = run / "STOP"

    def words():
        return stop.read_bytes() if stop.exists() else None
    read = words()

    def out():
        if not at(worktree, commit):
            for save in run.glob("round_*/grad.partial.pt*"):
                save.unlink()
                say(f"{save} is deleted: only the code that wrote it goes on from it")
            git(worktree, "checkout", "-q", "-f", "--detach", commit, check=False)
        return at(worktree, commit)
    if not wait(out, CHECKOUT_S):
        raise RuntimeError(f"the worktree is not the clean {commit} after its checkouts")
    before = []
    if not wait(lambda: before.append(done_so_far(run)) or True, CHECKOUT_S):
        raise RuntimeError("what the run has done cannot be read")
    if words() not in (None, read):         # by a person, while the checkout waited for a file or a lock
        raise RuntimeError("the STOP was written to since it was read")
    stop.unlink(missing_ok=True)
    for _ in range(STARTS):
        start_task()
        if wait(run_alive, ALIVE_S):
            break
        say(f"no program of the run is alive {ALIVE_S:.0f} s later")
    else:
        return False
    say(f"the run is alive on {commit}")

    def works():
        return done_so_far(run) >= before[0] + 3
    while not wait(lambda: works() or ended(), SAY_S):
        say(f"the run is alive, still to come: {SHOWN}. Watching on")
    lives = wait(works, 2 * LOOK_S)
    say(f"{'done since' if lives else 'the run has ended before'}: {SHOWN}")
    return lives


def go_on(worktree: Path, old: str, new: str, stopped: Path) -> int:
    """From a STOP of this program's in the folder `stopped` to a run that works again, on the new commit or else on
    the old: the exit status."""
    commit, going_back = new, False
    for _ in range(20):
        try:
            if not wait(ended, SAY_S):
                say("the run's programs are alive: waiting on")
                continue
            run = at_work(stopped)                  # the teaching may have gone over to the loop since
            others = [d for d in folders(stopped) if d != run]      # or, on the new commit, to its other folder
            for other in others:
                if going_back and (other / "LAUNCH_WAIT").exists() and not (run / "LAUNCH_WAIT").exists():
                    # The old commit works in the folder given: what went wrong in the other one is not found yet.
                    (run / "LAUNCH_WAIT").write_bytes((other / "LAUNCH_WAIT").read_bytes())
            said = next(filter(None, (not_to_remove(d, going_back) for d in (run, *others))), None)
            if said:
                say(f"THE RUN STANDS on a STOP that is not this program's: {said[:300]}")
                return 3
            if starts(worktree, commit, run):
                if any((d / "LAUNCH_WAIT").exists() for d in (at_work(stopped), *folders(stopped))):
                    say("LAUNCH_WAIT stands: the run waits for each launch until a session has read its cause")
                return 2 if going_back else 0
            say(f"back to {old}")
        except Exception:                   # noqa: BLE001 - whatever failed, the run must start again
            say(f"an error, back to {old}:\n" + traceback.format_exc())
        commit, going_back = old, True
    say("given up after twenty tries.", "The run's programs are alive" if run_alive() else "THE RUN STANDS")
    return 3


def job(cmd, run: Path, seconds: float) -> None:
    """The program `cmd` run once the run has ended, its words in this one's log, and every process of it ended after
    `seconds`. Not started where another STOP stands by then: a person may want the card, or the run has halted."""
    while not wait(ended, SAY_S):
        say("the run's programs are alive: waiting on")
    if not_to_remove(run, going_back=False):
        say("the program is not started: a STOP that is not this one's stands")
        return
    say("the card is the program's:", " ".join(cmd))
    began = time.time()
    p = subprocess.Popen(cmd, stdout=sys.stdout.fileno(), stderr=subprocess.STDOUT)
    try:
        say(f"the program ended rc={p.wait(seconds)}")
    except subprocess.TimeoutExpired:
        kill_tree(p)
        say(f"the program was cut at {seconds / 60:.0f} min")
    resets = display_resets_since(began, strict=True)
    if resets:
        why = reset_reason(resets, "the program that had the card at a stop")
        say("LAUNCH_WAIT for the run:", why)
        with open(run / "LAUNCH_WAIT", "a", encoding="utf-8") as f:
            f.write(f"move_pin.py, {time.strftime('%Y-%m-%d %H:%M:%S')}: {why}\n")


def main() -> int:
    sys.stdout.reconfigure(errors="backslashreplace")
    worktree, old, new, run, why = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5]
    cmd, seconds = sys.argv[7:], JOB_S
    if cmd and cmd[0].startswith("--hours="):
        seconds = 3600 * float(cmd.pop(0).removeprefix("--hours="))
    assert min(len(old), len(new)) >= 8 and worktree.is_dir() and run.is_dir() and sys.argv[6:7] in ([], ["--"])
    no = refusal(worktree, old, new, run)
    if no:
        say("refused, nothing touched:", no)
        return 1
    keep_awake()                            # the run's programs asked for it, and they end at the STOP
    with open(run / "STOP", "x", encoding="utf-8", newline="\n") as f:
        f.write(f"{WORDS} {time.strftime('%Y-%m-%d %H:%M')}: {why}; move_pin.py removes this file and starts the run\n")
    say("STOP written")
    if cmd:
        try:
            job(cmd, run, seconds)
        except Exception:                   # noqa: BLE001 - whatever failed, the run must start again
            say("an error at the program's turn, the run starts again:\n" + traceback.format_exc())
    return go_on(worktree, old, new, run)


if __name__ == "__main__":
    sys.exit(main())
