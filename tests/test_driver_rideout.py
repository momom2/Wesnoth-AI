"""scripts/local_machine.py's DriverRideout: how the runners read a part
that failed as Windows configured or started the display driver (a driver
update), and the teaching's legs' reading of a match that played on after
one (scripts/teach_legs_local.py). Stand-ins for the driver's starts and
for the tools: no GPU, no Windows API."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import scripts.local_machine as lm  # noqa: E402
from scripts import teach_legs_local as tl  # noqa: E402
from scripts.local_machine import (  # noqa: E402
    DRIVER_CHECK_FAILED, DRIVER_ENDS_MAX, DRIVER_WINDOW_MIN, DriverRideout, display_driver_starts_since,
)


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
        for why in whys]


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
    games, its result listing `ends` (match_local's driver_ends)."""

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
        (d / "result.json").write_text(json.dumps({"elo": 0.0, "se": 10.0, "complete": True, "decisive": 800,
                                                   "wins": 400, "driver_ends": self.ends}), encoding="utf-8")
        return 0


@pytest.mark.parametrize("flag", [(), (tl.WAIT_COPIES_ONLY,)])
def test_a_match_that_played_on_after_a_start_of_the_driver_puts_the_wait_back(tmp_path, flag):
    """The match ran an attempt again by itself after a start of the
    display driver and ended well: its reading stands, the end is in the
    legs' warnings.log, and under --wait-copies-only the next leg runs
    serialized (LAUNCH_WAIT), as after a match that failed at one. A match
    with no such end changes nothing."""
    for name, ends in (("driver", ["2026-12-18 12:00:00 match attempt 1 ended rc=1 as Windows configured or "
                                   "started the display driver (2 such event(s))"]), ("none", [])):
        args = tl.parse_args(["--out", str(tmp_path / name), "--leg-steps", "10", "--python", "gpu-python",
                              "--tools-python", "cpu-python", *flag])
        args.out.mkdir(parents=True)
        tools = Tools(ends)
        legs = tl.Legs(args, ["--start", "fresh.pt"], runner=tools, resets=lambda t0: 0)
        legs.poll_s, legs.settle_s = 0.01, 0.0
        assert legs.run() == 0 and (legs.out / "ENDED").exists() and not (legs.out / "STOP").exists()
        assert [n for n, _ in tools.calls] == ["leg to step 10", "match at step 10", "leg to step 20"]
        assert [(r["step"], r["complete"]) for r in json.loads((legs.out / "legs.json").read_text(encoding="utf-8"))] == [(10, True)]
        waits = [cmd[1:cmd.index("--")] == [tl.WAIT_COPIES_ONLY] for n, cmd in tools.calls if n.startswith("leg")]
        if not ends:
            assert waits == [bool(flag)] * 2 and not (legs.out / "warnings.log").exists()
            assert not (legs.out / tl.LAUNCH_WAIT).exists()
            continue
        why = "the match at step 10 had 1 attempt(s) end at a start of the display driver (the last: "
        assert why in (legs.out / "warnings.log").read_text(encoding="utf-8")
        assert waits == [bool(flag), False]
        assert (legs.out / tl.LAUNCH_WAIT).exists() == bool(flag)
        if flag:
            text = (legs.out / tl.LAUNCH_WAIT).read_text(encoding="utf-8")
            assert why in text and "the order test is owed on this driver" in text
