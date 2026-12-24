"""scripts/local_machine.py's DriverRideout: how the runners read a part
that failed as Windows configured or started the display driver (a driver
update), the teaching's legs' reading of a match that played on after
one (scripts/teach_legs_local.py), and a match riding out the driver
inside a runner that rides it out too (scripts/match_local.py inside the
legs and the simple loop). Stand-ins for the driver's starts and for the
tools: no GPU, no Windows API."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import scripts.local_machine as lm  # noqa: E402
import scripts.match_local as ml  # noqa: E402
import scripts.simple_loop_local as sl  # noqa: E402
from scripts import teach_legs_local as tl  # noqa: E402
from scripts.local_machine import (  # noqa: E402
    DRIVER_CHECK_FAILED, DRIVER_ENDS_MAX, DRIVER_WINDOW_MIN, UNWAITED_LAUNCHES, DriverRideout, ToolStopped,
    display_driver_starts_since,
)
from scripts.unwaited import LAUNCH_WAIT  # noqa: E402
from tools.reference_player import batch_flags, load as load_reference  # noqa: E402


def _said(path: Path):
    """The messages of a log written by local_machine.log, without their time."""
    return [line.split(" ", 2)[2] for line in path.read_text(encoding="utf-8").splitlines()]


def test_the_starts_are_read_since_the_part_began_or_over_the_window_whichever_is_later(tmp_path):
    asked = []
    driver = DriverRideout(tmp_path, lambda t0: asked.append(t0) or 2)
    now = time.time()
    assert driver.started(now - 5) == 2 and driver.started(0.0) == 2
    assert asked[0] == now - 5 and abs(asked[1] - (now - DRIVER_WINDOW_MIN * 60)) < 5
    assert DriverRideout(tmp_path).starts is display_driver_starts_since


def test_ends_in_a_row_at_one_place_stop_the_run_and_progress_counts_them_again(tmp_path):
    """Each end is logged with what it was. The DRIVER_ENDS_MAX-th in a row
    with the run at the same place gives the STOP text; an end at another
    place counts from one again."""
    driver = DriverRideout(tmp_path, lambda t0: 0)
    assert driver.ended("first", 10, "step") is None and driver.ended("second", 10, "step") is None
    assert driver.ended("after a step", 11, "step") is None
    more = [f"again {k}" for k in range(2, DRIVER_ENDS_MAX)]
    assert all(driver.ended(why, 11, "step") is None for why in more)
    halt = driver.ended("the last", 11, "step")
    assert halt == (f"{DRIVER_ENDS_MAX} parts in a row failed at a start of the display driver with no step "
                    f"between them (the last: the last): the card does not come back by itself")
    whys = ["first", "second", "after a step", *more, "the last"]
    assert _said(tmp_path / "warnings.log") == whys
    assert _said(tmp_path / "runner.log") == [
        f"{why}: such a start ends every job on the card, so this end is not the tool's, and the part runs again"
        for why in whys[:-1]] + [
        f"the last: such a start ends every job on the card, so this end is not the tool's, but it is the end number "
        f"{DRIVER_ENDS_MAX} in a row with no step between them: the part does not run again"]


def test_the_driver_settles_before_the_part_runs_again(tmp_path, monkeypatch):
    """The starts are read over the last quiet_s seconds until none is
    logged, every poll_s; a reading that gives no count is not waited on,
    and a stop asked for during the wait ends it with its reason."""
    slept = []
    monkeypatch.setattr(lm.time, "sleep", slept.append)
    answers, asked = [2, 1, 0], []
    driver = DriverRideout(tmp_path, lambda t0: asked.append(t0) or answers.pop(0))
    now = time.time()
    assert driver.settle(120.0, 7.0, lambda: None) is None
    assert slept == [7.0, 7.0] and answers == [] and all(abs(t - (now - 120.0)) < 5 for t in asked)
    assert DriverRideout(tmp_path, lambda t0: DRIVER_CHECK_FAILED).settle(120.0, 7.0, lambda: None) is None
    assert DriverRideout(tmp_path, lambda t0: 1).settle(120.0, 7.0, lambda: "a STOP file") == "a STOP file"
    assert slept == [7.0, 7.0]


class Tools:
    """run_tool's stand-in for the legs: the teaching tool takes steps up
    to the 10th, the last of its games; a match reads 0 Elo with all its
    games, `ends` in its warnings.log and its result, as match_local
    records the attempts that ended at a start of the driver."""

    def __init__(self, ends):
        self.ends, self.calls = list(ends), []

    def __call__(self, out, name, cmd, log_name, timeout_min, python, **kw):
        self.calls.append((name, list(cmd)))

        def arg(flag):
            return cmd[cmd.index(flag) + 1]
        d = Path(arg("--out"))
        if cmd[0] == tl.TOOL:
            step, _ = tl.taught(d)
            with open(d / "log.jsonl", "a", encoding="utf-8") as f:
                while step < min(int(arg("--until-step")), 10):
                    step += 1
                    f.write(json.dumps({"step": step, "decisions": 1}) + "\n")
            (d / "pi.pt").write_text(f"the network after {step} steps", encoding="utf-8")
            return 0
        assert cmd[0] == tl.MATCH and arg("--per-game-timeout-min") == str(tl.MATCH_GAME_TIMEOUT_MIN)
        d.mkdir(parents=True, exist_ok=True)
        if self.ends:
            (d / "warnings.log").write_text("".join(f"{e}\n" for e in self.ends), encoding="utf-8")
        (d / "result.json").write_text(json.dumps({"elo": 0.0, "se": 10.0, "complete": True, "decisive": 800,
                                                   "wins": 400, "driver_ends": self.ends}), encoding="utf-8")
        return 0


@pytest.mark.parametrize("flag", [(), *((f,) for f in UNWAITED_LAUNCHES)])
def test_a_match_that_played_on_after_a_start_of_the_driver_puts_the_wait_back(tmp_path, flag):
    """The match ran an attempt again by itself after a start of the
    display driver and ended well: its reading stands, the end is in the
    legs' warnings.log, and under --wait-copies-only the next leg runs
    serialized (LAUNCH_WAIT), as after a match that failed at one. A match
    with no such end changes nothing."""
    for name, ends in (("driver", ["2026-12-18 12:00:00 match attempt 1 ended rc=1 as Windows configured or "
                                   "started the display driver (2 such event(s))"]), ("none", [])):
        args = tl.parse_args(["--out", str(tmp_path / name), "--leg-steps", "10", "--python", "gpu-python",
                              "--tools-python", "cpu-python", *_with_order_test(flag, tmp_path)])
        args.out.mkdir(parents=True)
        tools = Tools(ends)
        legs = tl.Legs(args, ["--start", "fresh.pt"], runner=tools, resets=lambda t0: 0)
        legs.poll_s, legs.settle_s = 0.01, 0.0
        assert legs.run() == 0 and (legs.out / "ENDED").exists() and not (legs.out / "STOP").exists()
        assert [n for n, _ in tools.calls] == ["leg to step 10", "match at step 10", "leg to step 20"]
        assert [(r["step"], r["complete"]) for r in json.loads((legs.out / "legs.json").read_text(encoding="utf-8"))] == [(10, True)]
        waits = [cmd[1:cmd.index("--")] == list(flag) != [] for n, cmd in tools.calls if n.startswith("leg")]
        if not ends:
            assert waits == [bool(flag)] * 2 and not (legs.out / "warnings.log").exists()
            assert not (legs.out / LAUNCH_WAIT).exists()
            continue
        why = "the match at step 10 had 1 attempt(s) end at a start of the display driver (the last: "
        assert why in (legs.out / "warnings.log").read_text(encoding="utf-8")
        assert waits == [bool(flag), False]
        assert (legs.out / LAUNCH_WAIT).exists() == bool(flag)
        if flag:
            text = (legs.out / LAUNCH_WAIT).read_text(encoding="utf-8")
            assert why in text and "the order test is owed on this driver" in text


# What match_local's STOP says when a reset stops it (EXIT_HALTED).
MATCH_STOP = "1 display-driver reset(s) (System event 4101) during the match"


class MatchEnds(Tools):
    """Tools whose first match ends `rc` with no result, after adding
    `logged` lines to its warnings.log as match_local adds one for each
    attempt it played again after a start of the driver (`rc` None: it is
    stopped, as for the user's programs; EXIT_HALTED: it writes its STOP
    first, as match_local does); the next reads 0 Elo whole."""

    def __init__(self, rc, logged=0):
        super().__init__([])
        self.rc, self.logged, self.first = rc, logged, True

    def __call__(self, out, name, cmd, log_name, timeout_min, python, **kw):
        if cmd[0] != tl.MATCH or not self.first:
            return super().__call__(out, name, cmd, log_name, timeout_min, python, **kw)
        self.first = False
        self.calls.append((name, list(cmd)))
        d = Path(cmd[cmd.index("--out") + 1])
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "warnings.log", "a", encoding="utf-8") as f:
            f.writelines(f"match attempt {k + 1} ended rc=1 as Windows configured or started the display driver "
                         f"(1 such event(s))\n" for k in range(self.logged))
        if self.rc == ml.EXIT_HALTED:
            (d / "STOP").write_text(MATCH_STOP + "\n", encoding="utf-8")
        if self.rc is None:
            raise ToolStopped("a STOP file")
        return self.rc


def _with_order_test(flag, folder):
    """`flag`, with the order test's folder that --copies-in-queue goes with
    (scripts/teach_legs_local.py, parse_args). The driver the mode runs on
    is not read here: with a stand-in for the resets, a runner reads it only
    when given stand-ins of its own (tests/test_teach_legs_local.py)."""
    return (*flag, "--order-test", str(folder / "order")) if tl.COPIES_IN_QUEUE in flag else tuple(flag)


def _legs(tmp_path, tools, starts, *flag, resets=lambda t0: 0):
    args = tl.parse_args(["--out", str(tmp_path), "--leg-steps", "10", "--python", "gpu-python",
                          "--tools-python", "cpu-python", *_with_order_test(flag, tmp_path)])
    args.out.mkdir(parents=True, exist_ok=True)
    legs = tl.Legs(args, ["--start", "fresh.pt"], runner=tools, resets=resets, driver_starts=starts)
    legs.poll_s, legs.settle_s, legs.driver_quiet_s = 0.01, 0.0, 0.0
    return legs


def test_the_legs_do_not_play_again_a_match_that_stopped_itself_or_rode_out_a_start(tmp_path):
    """With a start of the driver logged as the match ended, the legs play
    it again only when the match did not do so itself: never after its own
    stops (OWN_STOPS: a STOP file, 2; its display reset or its own
    DRIVER_ENDS_MAX-th end at a start, 5, which stop the run), nor after
    an end that followed an attempt it played again itself (its
    warnings.log grew). The starts are not even asked for. A match that
    rode one out writes LAUNCH_WAIT under --wait-copies-only. The run's
    STOP names the match's own, which a resumed run must find gone too."""
    flag = (tl.WAIT_COPIES_ONLY,)
    answers = [3]
    halted = _legs(tmp_path / "halted", MatchEnds(ml.EXIT_HALTED), lambda t0: answers.pop(0), *flag)
    assert halted.run() == tl.EXIT_FAILED and [n for n, _ in halted.runner.calls] == [
        "leg to step 10", "match at step 10"]
    assert "the match at step 10 stopped itself (rc 5)" in (halted.out / "STOP").read_text(encoding="utf-8")
    assert answers == [3] and (halted.out / LAUNCH_WAIT).exists()
    own = halted.out / "matches" / "step_000010" / "STOP"
    assert (halted.out / "STOP").read_text(encoding="utf-8") == (
        f"the match at step 10 stopped itself (rc 5): {MATCH_STOP}; the match's own STOP file {own} stands too: "
        f"delete both to resume\n")

    stopped = _legs(tmp_path / "stopped", MatchEnds(ml.EXIT_STOP), lambda t0: answers.pop(0), *flag)
    assert stopped.run() == 0 and [n for n, _ in stopped.runner.calls] == [
        "leg to step 10", "match at step 10", "leg to step 20"]
    assert [r["complete"] for r in json.loads((stopped.out / "legs.json").read_text(encoding="utf-8"))] == [False]
    assert answers == [3] and not (stopped.out / LAUNCH_WAIT).exists()

    rode = _legs(tmp_path / "rode", MatchEnds(1, logged=1), lambda t0: answers.pop(0), *flag)
    assert rode.run() == 0 and [n for n, _ in rode.runner.calls] == [
        "leg to step 10", "match at step 10", "leg to step 20"]
    assert answers == [3] and not (rode.out / "STOP").exists()
    why = "the match at step 10 had 1 attempt(s) end at a start of the display driver (the last: match attempt 1"
    assert why in (rode.out / LAUNCH_WAIT).read_text(encoding="utf-8")
    assert why in (rode.out / "warnings.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("cause", ["reset", "halted", "both"])
def test_launch_wait_names_the_stop_at_a_match_before_the_starts_it_rode_out(tmp_path, cause):
    """The match played an attempt again after a start of the driver, then
    the run stopped at it: for a display reset while it ran (it ended
    rc=1), for its own stop (rc 5, its STOP written), or for both, as when
    the match saw the reset too. LAUNCH_WAIT names that stop, the first
    cause; the match's end at the start is in warnings.log all the same,
    and the run's STOP names the match's own when it stands."""
    tools = MatchEnds(1 if cause == "reset" else ml.EXIT_HALTED, logged=1)
    asked = []
    legs = _legs(tmp_path, tools, asked.append, tl.WAIT_COPIES_ONLY,
                 resets=lambda t0: int(cause != "halted" and tools.calls[-1][0].startswith("match")))
    assert legs.run() == tl.EXIT_FAILED and [n for n, _ in tools.calls] == ["leg to step 10", "match at step 10"]
    first = ("1 display-driver reset(s) (System event 4101) during the match at step 10" if cause != "halted"
             else f"the match at step 10 stopped itself (rc 5): {MATCH_STOP}")
    assert (legs.out / LAUNCH_WAIT).read_text(encoding="utf-8") == first + "\n" and asked == []
    assert "the match at step 10 had 1 attempt(s) end at a start of the display driver (the last: match attempt 1" in (
        legs.out / "warnings.log").read_text(encoding="utf-8")
    own = legs.out / "matches" / "step_000010" / "STOP"
    stop = {"reset": first,
            "halted": f"{first}; the match's own STOP file {own} stands too: delete both to resume",
            "both": f"{first}; the match's own STOP file {own} stands too ({MATCH_STOP}): delete both to resume"}
    assert (legs.out / "STOP").read_text(encoding="utf-8") == stop[cause] + "\n"


@pytest.mark.parametrize("flag", [(), *((f,) for f in UNWAITED_LAUNCHES)])
def test_a_match_stopped_after_it_rode_out_a_start_puts_the_wait_back_however_it_ended(tmp_path, flag):
    """The match played an attempt again after a start of the driver, then
    its tool was stopped and a STOP file ended the legs' wait for the card:
    no result to read, but its warnings.log is, so under
    --wait-copies-only the next leg runs serialized all the same."""
    legs = _legs(tmp_path, MatchEnds(None, logged=1), lambda t0: 0, *flag)
    assert legs.run() == tl.EXIT_STOP
    why = "the match at step 10 had 1 attempt(s) end at a start of the display driver"
    assert why in (legs.out / "warnings.log").read_text(encoding="utf-8")
    assert (legs.out / LAUNCH_WAIT).exists() == bool(flag)
    if flag:
        assert why in (legs.out / LAUNCH_WAIT).read_text(encoding="utf-8")


# ---- match_local inside a runner: the two ride-outs do not multiply

class Windows:
    """The log of the display driver's starts as display_driver_starts_since
    reads it (the times one was logged), and run_elo_batch's stand-in: the
    k-th attempt ends rc=1 with no game, a start of the driver logged as it
    ends when `plan[k]` says so (a driver update ends it), and the
    reference's --ensure answers 0."""

    def __init__(self, plan):
        self.plan, self.times, self.attempts = list(plan), [], 0

    def starts(self, t0: float) -> int:
        return sum(t >= t0 for t in self.times)

    def run_tool(self, out, name, cmd, log_name, timeout_min, python, **kw):
        if cmd[0] == "tools/reference_player.py":
            return 0
        assert cmd[0] == "tools/run_elo_batch.py", cmd[:2]
        self.attempts += 1
        if self.plan.pop(0):
            self.times.append(time.time())
        return 1


def _real_match(monkeypatch, plan) -> Windows:
    """scripts/match_local.py run in process by a runner's stand-in, on
    Windows' stand-in, settling at once."""
    windows = Windows(plan)
    ref = load_reference()
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(ml, "reference_flags", lambda side, python: batch_flags(side))
    monkeypatch.setattr(ml, "memory_slots_of", lambda spec, python: int(ref["memory_slots"]))
    monkeypatch.setattr(ml, "display_resets_since", lambda t0: 0)
    monkeypatch.setattr(ml, "display_driver_starts_since", windows.starts)
    monkeypatch.setattr(ml, "run_tool", windows.run_tool)
    monkeypatch.setattr(ml.Match, "poll_s", 0.01)
    monkeypatch.setattr(ml.Match, "driver_quiet_s", 0.0)
    return windows


class Runner(Tools):
    """The legs' and the loop's tools, the match the real one."""

    def __call__(self, out, name, cmd, log_name, timeout_min, python, **kw):
        if cmd[0] == tl.MATCH:
            self.calls.append((name, list(cmd)))
            return ml.main(cmd[1:])
        return super().__call__(out, name, cmd, log_name, timeout_min, python, **kw)


# Every attempt ends at a start of the driver: the match stops itself at the
# DRIVER_ENDS_MAX-th. One does, then the match's attempt and its replay end
# short for their own reasons: the match ends short (1).
PLANS = {"halted": [True] * DRIVER_ENDS_MAX, "rode_then_short": [True, False, False]}


@pytest.mark.parametrize("plan", sorted(PLANS))
def test_a_match_inside_the_legs_is_not_played_again_for_a_start_it_rode_out(tmp_path, monkeypatch, plan):
    """A start the match rode out is not ridden out again by the legs
    around it, though it lies in their window: run_elo_batch runs
    len(plan) times in all, at most DRIVER_ENDS_MAX. Stopped by its starts,
    the match stops the run as at a reset; ended short after one, it is
    recorded as it is, and the next leg runs serialized."""
    windows = _real_match(monkeypatch, PLANS[plan])
    legs = _legs(tmp_path / "teach", Runner([]), windows.starts, tl.WAIT_COPIES_ONLY)
    assert legs.run() == (tl.EXIT_FAILED if plan == "halted" else 0)
    assert windows.attempts == len(PLANS[plan]) <= DRIVER_ENDS_MAX and windows.plan == []
    assert [n for n, _ in legs.runner.calls].count("match at step 10") == 1
    assert "the match at step 10 ended rc=1 as Windows" not in (legs.out / "runner.log").read_text(encoding="utf-8")
    d = legs.out / "matches" / "step_000010"
    assert len(ml.driver_ends(d)) == sum(PLANS[plan])
    assert "display driver" in (legs.out / LAUNCH_WAIT).read_text(encoding="utf-8")
    if plan == "halted":
        assert "the card does not come back by itself" in (d / "STOP").read_text(encoding="utf-8")
        assert "stopped itself (rc 5)" in (legs.out / "STOP").read_text(encoding="utf-8")
    else:
        assert [r["complete"] for r in json.loads((legs.out / "legs.json").read_text(encoding="utf-8"))] == [False]


@pytest.mark.parametrize("plan", sorted(PLANS))
def test_a_match_inside_the_loop_is_not_played_again_for_a_start_it_rode_out(tmp_path, monkeypatch, plan):
    """The same inside the simple loop, whose first part is the start
    network's match: run_elo_batch runs len(plan) times in all, and the
    run stops (the match stopped itself; a match short of its games)."""
    windows = _real_match(monkeypatch, PLANS[plan])
    start = tmp_path / "start.pt"
    start.write_text("the start network", encoding="utf-8")
    args = sl.parse_args(["--out", str(tmp_path / "run"), "--start", str(start), "--lr", "1e-5", "--games", "16",
                          "--past-games", "4", "--max-rounds", "1", "--python", "gpu-python",
                          "--tools-python", "cpu-python"])
    args.out.mkdir()
    loop = sl.Loop(args, runner=Runner([]), resets=lambda t0: 0, driver_starts=windows.starts)
    loop.poll_s, loop.driver_quiet_s = 0.01, 0.0
    error, said = (sl.Stopped, "stopped itself") if plan == "halted" else (sl.RunFailed, "ended rc=1 without")
    with pytest.raises(error, match=said):
        loop.run()
    assert windows.attempts == len(PLANS[plan]) <= DRIVER_ENDS_MAX and windows.plan == []
    assert [n for n, _ in loop.runner.calls] == ["match at step 0"]
    log_ = loop.out / "runner.log"            # the loop logs nothing of its own before the match stops it
    assert not log_.exists() or "match at step 0 ended rc=1 as Windows" not in log_.read_text(encoding="utf-8")
    assert said in (loop.out / "STOP").read_text(encoding="utf-8")
