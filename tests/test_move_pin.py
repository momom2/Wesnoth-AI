"""scripts/move_pin.py: whatever happens at a pin's move, the run takes steps again or stands on a STOP that is not the
program's. Scratch repositories and a stand-in run: no program of the real run is looked at. What holds a file or a lock
lets go after a while, as in life; a foreign program makes the launcher refuse and is not the run."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest

from scripts import move_pin as mp
from scripts.local_machine import write_stop

pytestmark = pytest.mark.slow
last_step, git = mp.last_step, mp.git


class Run:
    """The run: it steps once its STOP is there and ends; its start behaves as the scene says."""

    def __init__(self, worktree, teaching, behave, foreign, closing, reads_after):
        self.worktree, self.teaching, self.behave, self.foreign = worktree, teaching, behave, foreign
        self.closing, self.reads_after = closing, reads_after
        self.on, self.quit, self.ended_at = True, False, None
        self.tool = True               # its tool is alive: no match plays
        self.code = git(worktree, "rev-parse", "HEAD")[:8]
        threading.Thread(target=self.first, daemon=True).start()

    def step(self):
        s = last_step(self.teaching) + 1
        with open(self.teaching / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": s}) + "\n")

    def die(self):
        self.on, self.ended_at = False, self.ended_at or time.time()

    def first(self):
        while not self.quit and not (self.teaching / "STOP").exists():
            time.sleep(0.05)
        time.sleep(self.reads_after)
        if not self.quit:
            self.step()
            time.sleep(self.closing)
            (self.teaching / "LEG_OPEN").unlink(missing_ok=True)
            self.die()

    def halt(self, why, before="STOPPED: ", after=""):
        """The runner's own stop: its words in its log, and the STOP."""
        with open(self.teaching / "runner.log", "a", encoding="utf-8") as f:
            f.write(f"2026-12-23 04:00:00 {before}{why}{after}\n")
        write_stop(self.teaching, why)                          # the runners' own way

    def start(self):
        if self.on or self.foreign(self):
            return
        self.code, self.on = git(self.worktree, "rev-parse", "HEAD")[:8], True
        threading.Thread(target=self.behave, args=(self, self.code), daemon=True).start()


class LoopRun(Run):
    """The run at the network's own games: a step here is the next part of a round, in their order, with its marker."""

    def next_part(self):
        return next(f"r{k:04d}_{part}" for k in range(1, 99) for part in ("play", "pass", "step")
                    if not (self.teaching / f"r{k:04d}_{part}.done").exists())

    def step(self):
        (self.teaching / f"{self.next_part()}.done").write_text("done\n")

    def halt(self, why, before="FAILED: ", after="; the STOP file is written"):
        super().halt(why, before, after)


def steps(run, on):
    time.sleep(0.3)
    run.step()


def steps_late(run, on):
    time.sleep(1.2)
    run.step()


def dies(run, on):
    time.sleep(0.3)
    if on == "new":
        run.halt("the leg to step 8000 ended rc=1")
        (run.teaching / "LAUNCH_WAIT").write_text("x")
        run.die()
    else:
        run.step()


def waits_then_dies(run, on):
    if on == "new":
        time.sleep(4.0)
    dies(run, on)


def dies_silent(run, on):
    time.sleep(0.3)
    if on == "new":
        run.die()
    else:
        run.step()


def a_person_stops(run, on, said="Stopped on the user's word: I want the card"):
    time.sleep(0.3)
    (run.teaching / "STOP").write_text(said)
    run.die()


def a_person_stops_with_a_word(run, on):
    """STOP is a word that both logs hold."""
    for name in ("runner.log", "teach.log"):
        (run.teaching / name).write_text("2026-12-23 04:00:00 STOP found: not starting; PG_TEACH_STOP at step 7051\n")
    a_person_stops(run, on, "STOP")


def a_person_stops_without_a_word(run, on):
    a_person_stops(run, on, "")


def a_person_stops_before_the_leg_fails(run, on):
    time.sleep(0.3)
    (run.teaching / "STOP").write_text("I want the card")
    dies(run, on)


def a_person_stops_the_old(run, on):
    (dies if on == "new" else a_person_stops)(run, on)


def resets(run, on):
    time.sleep(0.3)
    run.halt("1 display-driver reset(s) (System event 4101) during the leg to step 8000")
    run.die()


def a_round(run, on, fails="none"):
    """The loop's next parts, one more than a round has. The part of the new commit that is named ends it."""
    for _ in range(4):
        time.sleep(0.15)
        if on == "new" and run.next_part().endswith(fails):
            run.halt(f"round 1's {fails} ended rc=1")
            return run.die()
        run.step()


def games_that_fail(run, on):
    a_round(run, on, "play")


def a_pass_that_fails(run, on):
    a_round(run, on, "pass")


def a_step_that_fails(run, on):
    a_round(run, on, "step")


def a_person_stops_before_it_fails(run, on, said="I want the card"):
    time.sleep(0.3)
    (run.teaching / "STOP").write_text(said)
    a_pass_that_fails(run, on)


def a_person_stops_without_a_word_before_it_fails(run, on):
    a_person_stops_before_it_fails(run, on, "")


def the_games_run_out(run, on, fails="none"):
    """The stored games were used up at the stop: no step comes any more, and the network's own games begin in the
    folder beside, where the run goes on from then on."""
    loop = run.teaching.with_name("loop")
    if not loop.exists():
        loop.mkdir()
        for marker in ("r0000_step", "m0000_match"):
            (loop / f"{marker}.done").write_text("done\n")
    run.teaching, run.__class__ = loop, LoopRun
    a_round(run, on, fails)


def the_games_run_out_and_the_pass_fails(run, on):
    the_games_run_out(run, on, "pass")


def the_games_run_out_and_the_step_fails(run, on):
    the_games_run_out(run, on, "step")


def goes_over_to_turns(run, on, then=lambda run: None):
    """The new commit's teaching reads whole turns, in a folder of its own beside; the old one knows its own alone."""
    time.sleep(0.3)
    run.teaching = run.teaching.with_name("turns" if on == "new" else "teaching")
    if on == "new":
        run.teaching.mkdir()
        then(run)
        if not run.on:
            return
        (run.teaching / "log.jsonl").write_text(json.dumps({"step": 1}) + "\n")
    else:
        run.step()


def fails_in_turns(run, on):
    def fail(run):
        run.halt("the leg to step 1000 ended rc=1")
        (run.teaching / "LAUNCH_WAIT").write_text("the leg failed")
        run.die()
    goes_over_to_turns(run, on, fail)


def a_person_stops_the_turns(run, on):
    def stop(run):
        (run.teaching / "STOP").write_text("I want the card")
        run.die()
    goes_over_to_turns(run, on, stop)


def goes_back_to_decisions(run, on, then=lambda run: run.step()):
    """The run is given by its folder of whole turns, and the new commit is one that knows the other folder alone."""
    time.sleep(0.3)
    run.teaching = run.teaching.with_name("teaching" if on == "new" else "turns")
    (then if on == "new" else lambda run: run.step())(run)


def a_person_stops_the_way_back(run, on):
    def stop(run):
        (run.teaching / "STOP").write_text("I want the card")
        run.die()
    goes_back_to_decisions(run, on, stop)


def stood_in_teaching(run):
    before = run.teaching.with_name("teaching")
    before.mkdir()
    (before / "log.jsonl").write_text(json.dumps({"step": 10793}) + "\n")
    os.utime(before / "log.jsonl", (time.time() - 9999,) * 2)


def tried_the_turns_before(run):
    run.teaching.with_name("turns").mkdir()
    (run.teaching.with_name("turns") / "STOP").write_text("the leg to step 1000 ended rc=1")


def is_in_the_turns(run):
    beside = run.teaching.with_name("turns")
    beside.mkdir()
    time.sleep(0.05)
    (beside / "log.jsonl").write_text(json.dumps({"step": 50}) + "\n")


def halts_in_a_match(run, on):
    """The loop's match halted itself: the reason has another STOP beside the match's games."""
    time.sleep(0.3)
    run.halt("the match at step 16 stopped itself (rc 5)", "STOPPED: ", "; delete the STOP file to resume")
    run.die()


def later(seconds, act):
    threading.Thread(target=lambda: (time.sleep(seconds), act()), daemon=True).start()


def hold_a_file(run):
    f = open(run.worktree / "f.txt", "rb")
    later(3.0, f.close)


def lock_the_index(run):
    lock = run.worktree / ".git" / "index.lock"
    lock.write_text("")
    later(3.0, lock.unlink)


def once_the_stop_is_written(run, act, seconds=0.0):
    """`act` so many seconds after the program's STOP holds its line, however slow the machine is."""
    stop = run.teaching / "STOP"

    def go():
        while not (stop.exists() and stop.stat().st_size):
            time.sleep(0.02)
        time.sleep(seconds)
        act(stop)
    threading.Thread(target=go, daemon=True).start()


def remove_the_stop(run):
    once_the_stop_is_written(run, lambda stop: stop.unlink(), 0.3)


def add_a_line(run):
    """A person adds a line under the program's STOP."""
    def add(stop):
        with open(stop, "a") as f:
            f.write("and leave it stopped\n")
    once_the_stop_is_written(run, add)


def reset_on_the_way(run):
    once_the_stop_is_written(run, lambda stop: run.halt("1 display-driver reset(s) during the leg to step 8000"))


def halts_on_the_way(run):
    once_the_stop_is_written(run, lambda stop: run.halt("the gradient of step 7052 is not finite"))


def fails_at(k, error, answer):
    """`answer`, but the k-th call raises."""
    calls = []

    def ask(*args):
        calls.append(1)
        if len(calls) == k:
            raise error
        return answer(*args)
    return ask


# (exit, alive, the code it runs, the worktree's commit, its changes, a STOP stands)
MOVED, WENT_BACK = (0, True, "new", "new", "", False), (2, True, "old", "old", "", False)
REFUSED = (1, True, "old", "old", "", False)
SCENES = {
    "plain": (MOVED, {}),
    "the run ends after the limit": (MOVED, {"closing": 1.0, "reads_after": 1.6}),
    "a look fails while it waits for the end": (MOVED, {"alive_fails_at": 4}),
    "a look fails after the start": (MOVED, {"behave": steps_late, "alive_fails_at": 9}),
    "the log cannot be read once": (MOVED, {"log_fails_at": 2}),
    "a file is held open": (MOVED, {"prepare": hold_a_file}),
    "the index is locked": (MOVED, {"prepare": lock_the_index}),
    "its STOP is removed by another": (MOVED, {"prepare": remove_the_stop, "closing": 0.8}),
    "a foreign program makes the launcher refuse": (
        MOVED, {"foreign": lambda r: r.ended_at and time.time() - r.ended_at < 1.5}),
    "the new tool dies at its start": (WENT_BACK, {"behave": dies}),
    "the new tool waits for the card, then dies": (WENT_BACK, {"behave": waits_then_dies}),
    "the new commit dies without a STOP": (WENT_BACK, {"behave": dies_silent}),
    "a person's STOP while the new one starts": ((3, False, "new", "new", "", True), {"behave": a_person_stops}),
    "a person's STOP while the old one starts again": (
        (3, False, "old", "old", "", True), {"behave": a_person_stops_the_old}),
    "a person's STOP that says STOP": ((3, False, "new", "new", "", True), {"behave": a_person_stops_with_a_word}),
    "a person's STOP that is empty": ((3, False, "new", "new", "", True), {"behave": a_person_stops_without_a_word}),
    "a person's STOP, then a leg that fails": (
        (3, False, "new", "new", "", True), {"behave": a_person_stops_before_the_leg_fails}),
    "a person's STOP during the checkout": (
        (3, False, "old", "new", "", True),
        {"at_the_checkout": lambda r: (r.teaching / "STOP").write_text("I want the card")}),
    "a person's line under the program's STOP": (
        (3, False, "old", "old", "", True), {"prepare": add_a_line, "closing": 0.5}),
    "the task's start gives no answer": (MOVED, {"no_answer": True}),
    "a display reset on the new commit": ((3, False, "new", "new", "", True), {"behave": resets}),
    "a display reset on the way to the stop": (
        (3, False, "old", "old", "", True), {"prepare": reset_on_the_way, "reads_after": 0.5}),
    "the run halts itself on the way to the stop": (
        (3, False, "old", "old", "", True), {"prepare": halts_on_the_way, "reads_after": 0.5}),
    "a STOP stands at the start": (
        (1, False, "old", "old", "", True), {"prepare": lambda r: (r.teaching / "STOP").write_text("mine"),
                                             "after": 0.8}),
    "a match plays": (REFUSED, {"prepare": lambda r: setattr(r, "tool", False)}),
    "another program like it is alive": (REFUSED, {"movers": [99]}),
    "the tool's launches wait": (MOVED, {"prepare": lambda r: (r.teaching / "LEG_OPEN").unlink()}),
    "the worktree is changed": (
        (1, True, "old", "old", "M f.txt", False), {"prepare": lambda r: (r.worktree / "f.txt").write_text("9")}),
    "the stored games run out at the stop": (MOVED, {"behave": the_games_run_out}),
    "they run out, and the new commit's pass fails": (WENT_BACK, {"behave": the_games_run_out_and_the_pass_fails}),
    "they run out, and the new commit's step fails": (WENT_BACK, {"behave": the_games_run_out_and_the_step_fails}),
    "the teaching goes over to whole turns": (MOVED, {"behave": goes_over_to_turns}),
    "it goes over, and the new commit's leg fails": (WENT_BACK, {"behave": fails_in_turns}),
    "it goes over, and a person stops it there": (
        (3, False, "new", "new", "", False), {"behave": a_person_stops_the_turns}),
    "it has gone over, and this is the folder before": (REFUSED, {"prepare": is_in_the_turns}),
    "a try before it has left its STOP": (REFUSED, {"prepare": tried_the_turns_before}),
    "back to the teaching of decisions": (
        MOVED, {"folder": "turns", "prepare": stood_in_teaching, "behave": goes_back_to_decisions}),
    "back to it, and a person stops it there": (
        (3, False, "new", "new", "", False),
        {"folder": "turns", "prepare": stood_in_teaching, "behave": a_person_stops_the_way_back}),
    "at a leg's last step": (REFUSED, {"step": 8000}),
    "near the leg's end": (REFUSED, {"step": 7900}),
}


def play(how, tmp_path, monkeypatch):
    """The scene from the program's start to its end: (exit, alive, the code the run takes steps on, the worktree's
    commit, its changes, whether a STOP stands)."""
    for limit, seconds in (("LOOK_S", 0.05), ("SAY_S", 2.0), ("ALIVE_S", 0.6), ("CHECKOUT_S", 6.0),
                           ("JOB_S", how.get("job_s", 30.0))):
        monkeypatch.setattr(mp, limit, seconds)
    worktree, teaching, ids = tmp_path / "worktree", tmp_path / how.get("folder", "teaching"), []
    worktree.mkdir(), teaching.mkdir()
    for args in (("init", "-q"), ("config", "user.email", "t@example.invalid"), ("config", "user.name", "t"),
                 ("config", "commit.gpgsign", "false")):
        git(worktree, *args)
    for k in "12":
        (worktree / "f.txt").write_text(k)
        git(worktree, "add", "f.txt")
        git(worktree, "commit", "-q", "-m", k)
        ids.append(git(worktree, "rev-parse", "HEAD")[:8])
    names = dict(zip(ids, ("old", "new")))
    git(worktree, "checkout", "-q", "--detach", ids[0])
    files = {"LEG_OPEN": "begun\n", "runner.log": "begun\n"}
    if how.get("loop"):
        files.update({"round_0001/grad.partial.pt": "a pass's save", "r0000_step.done": "",
                      **{f"r0001_{part}.done": "" for part in how.get("done", ["play"])}})
        (teaching / "round_0001").mkdir()
    else:
        files.update({"log.jsonl": json.dumps({"step": how.get("step", 7050)}) + "\n", "teach.log": "begun\n"})
    for file, text in files.items():
        (teaching / file).write_text(text)
    behave = how.get("behave", a_round if how.get("loop") else steps)
    run = (LoopRun if how.get("loop") else Run)(
        worktree, teaching, lambda r, commit: behave(r, names[commit]), how.get("foreign", lambda r: False),
        how.get("closing", 0.1), how.get("reads_after", 0.1))
    alive = fails_at(how.get("alive_fails_at"), OSError(1450, "no resources"),
                     lambda names: [1] if run.on and (run.tool or names == mp.RUN_NAMES) else [])
    monkeypatch.setattr(mp, "run_alive", lambda names=mp.RUN_NAMES: (
        how.get("movers", []) if names == mp.MOVERS else alive(names)))
    monkeypatch.setattr(mp, "last_step", fails_at(how.get("log_fails_at"), PermissionError(13, "denied"), last_step))
    unlink, held = Path.unlink, ["grad.partial.pt"] if how.get("save_is_held") else []

    def unlink_unless_held(path, missing_ok=False):
        if path.name in held:
            held.remove(path.name)
            raise PermissionError(13, "another program has it open", str(path))
        unlink(path, missing_ok=missing_ok)
    monkeypatch.setattr(Path, "unlink", unlink_unless_held)
    real = subprocess.run

    def ran(cmd, **kw):
        if cmd[0] != "schtasks":
            if "checkout" in cmd:
                how.get("at_the_checkout", lambda r: None)(run)
            return real(cmd, **kw)
        run.start()
        if how.get("no_answer"):
            raise subprocess.TimeoutExpired(cmd, 120)
        return subprocess.CompletedProcess(cmd, 0, "started", "")
    monkeypatch.setattr(mp.subprocess, "run", ran)
    monkeypatch.setattr(mp, "display_resets_since", lambda t0, strict: how.get("resets", 0))
    awake = []
    monkeypatch.setattr(mp, "keep_awake", lambda: awake.append((teaching / "STOP").exists()))
    how.get("prepare", lambda r: None)(run)
    commits = ids[:1] * 2 if how.get("the_same_commit") else ids
    monkeypatch.setattr(mp.sys, "argv", ["move_pin.py", str(worktree), *commits, str(teaching), "a test",
                                         *how.get("program", [])])
    try:
        rc = mp.main()
        assert awake == ([] if rc == 1 else [False])               # held awake from before the STOP
        time.sleep(how.get("after", 0.3))
        return (rc, run.on, names[run.code], names[git(worktree, "rev-parse", "HEAD")[:8]],
                git(worktree, "status", "--porcelain", "-uno"),
                any((d / "STOP").exists() for d in (teaching, teaching.with_name("loop"))))
    finally:
        run.quit = True


@pytest.mark.parametrize("name", SCENES)
def test_the_run_takes_steps_again_or_stands_on_anothers_stop(name, tmp_path, monkeypatch):
    want, how = SCENES[name]
    assert play(how, tmp_path, monkeypatch) == want
    if how.get("behave") is fails_in_turns:                 # the old commit waits for its launches too
        assert (tmp_path / "teaching" / "LAUNCH_WAIT").read_text() == "the leg failed"


# (what `play` gives, whether the partial save of the loop's pass still stands, the scene)
LOOP_SCENES = {
    "plain": (MOVED, False, {}),
    "the commit stays": ((0, True, "old", "old", "", False), True, {"the_same_commit": True}),
    "the save is held open for a moment": (MOVED, False, {"save_is_held": True}),
    # The part that was at work at the STOP is the old commit's: the first of these runs the new one's step first.
    "the new commit's pass fails, the STOP in a pass": (WENT_BACK, False, {"behave": a_pass_that_fails}),
    "the new commit's pass fails, the STOP in a step": (
        WENT_BACK, False, {"behave": a_pass_that_fails, "done": ["play", "pass"]}),
    "the new commit's pass fails, the STOP in the games": (
        WENT_BACK, False, {"behave": a_pass_that_fails, "done": []}),
    "the new commit's step fails after its pass": (
        WENT_BACK, False, {"behave": a_step_that_fails, "done": []}),
    "the new commit's games fail after its pass and step": (
        WENT_BACK, False, {"behave": games_that_fail, "done": []}),
    "a person's STOP, then a part that fails": (
        (3, False, "new", "new", "", True), False, {"behave": a_person_stops_before_it_fails}),
    "a person's empty STOP, then a part that fails": (
        (3, False, "new", "new", "", True), False, {"behave": a_person_stops_without_a_word_before_it_fails}),
    "a match halts itself on the new commit": (
        (3, False, "new", "new", "", True), False, {"behave": halts_in_a_match}),
    "the loop is not running": (REFUSED, True, {"prepare": lambda r: setattr(r, "tool", False)}),
}


@pytest.mark.parametrize("name", LOOP_SCENES)
def test_the_networks_own_games_go_on_or_stand_on_anothers_stop(name, tmp_path, monkeypatch):
    """The same program on the loop's folder. The save that a pass left when it was stopped goes with a move to
    another commit: the pass refuses one that other code wrote."""
    want, saved, how = LOOP_SCENES[name]
    assert play({**how, "loop": True}, tmp_path, monkeypatch) == want
    assert (tmp_path / "teaching" / "round_0001" / "grad.partial.pt").exists() == saved


# A program that has the card at the stop: it notes its process, whether the run has ended (LEG_OPEN goes just before)
# and the STOP that stands, then does as the scene says.
PROGRAM = ("import json, os, pathlib, sys, time; t = pathlib.Path(sys.argv[1]); "
           "(t / 'program').write_text(json.dumps([os.getpid(), not (t / 'LEG_OPEN').exists(), "
           "(t / 'STOP').read_text()[:9]])); ")
PROGRAMS = {
    "it ends": (MOVED, True, "", {"closing": 1.0}),
    "it fails": (MOVED, True, "sys.exit(3)", {}),
    "it outlasts its time": (MOVED, True, "time.sleep(60)", {"job_s": 2.0}),
    "it has more hours than others": (MOVED, True, "time.sleep(3); (t / 'late').write_text('done')",
                                      {"job_s": 1.0, "hours": ["--hours=0.01"]}),
    "it cannot be started": (MOVED, False, None, {}),
    "the commit stays": ((0, True, "old", "old", "", False), True, "", {"the_same_commit": True}),
    "the commit stays and the run halts itself on the way": (
        (3, False, "old", "old", "", True), False, "",
        {"the_same_commit": True, "prepare": halts_on_the_way, "reads_after": 0.5}),
    "the display resets meanwhile": (MOVED, True, "", {"resets": 1}),
    "a person's line under the STOP comes first": (
        (3, False, "old", "old", "", True), False, "", {"prepare": add_a_line, "closing": 0.5}),
}


@pytest.mark.parametrize("name", PROGRAMS)
def test_a_program_has_the_card_between_the_runs_end_and_its_start(name, tmp_path, monkeypatch):
    want, runs, does, how = PROGRAMS[name]
    python = [sys.executable, "-c", PROGRAM + (does or ""), str(tmp_path / "teaching")]
    cmd = ["no_such_program_here"] if does is None else python
    assert play({**how, "program": ["--", *how.get("hours", []), *cmd]}, tmp_path, monkeypatch) == want
    assert (tmp_path / "teaching" / "late").exists() == bool(how.get("hours"))
    note = tmp_path / "teaching" / "program"
    assert note.exists() == runs
    if runs:
        pid, the_run_had_ended, stop = json.loads(note.read_text())
        assert the_run_had_ended and stop == "pin move," and not psutil.pid_exists(pid)
    assert (tmp_path / "teaching" / "LAUNCH_WAIT").exists() == bool(how.get("resets"))


def test_a_stop_after_the_legs_match_is_not_refused_for_the_steps_left(tmp_path, monkeypatch):
    """`refusal` for a program whose stop comes after the leg's match (legs_end) reads all but the steps left."""
    git(tmp_path, "init", "-q")
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c",
                    "commit.gpgsign=false", "commit", "-q", "--allow-empty", "-m", "1"], check=True)
    commit = git(tmp_path, "rev-parse", "HEAD")[:8]
    monkeypatch.setattr(mp, "run_alive", lambda names: [] if names == mp.MOVERS else [1])
    monkeypatch.setattr(mp.sys, "argv", ["loop_trial.py"])
    (tmp_path / "log.jsonl").write_text(json.dumps({"step": 7950}) + "\n")
    assert "50 steps are left" in mp.refusal(tmp_path, commit, commit, tmp_path)
    assert mp.refusal(tmp_path, commit, commit, tmp_path, legs_end=True) is None
    (tmp_path / "LAUNCH_WAIT").write_text("x")
    assert mp.refusal(tmp_path, commit, commit, tmp_path, legs_end=True) == f"LAUNCH_WAIT stands in {tmp_path}"
