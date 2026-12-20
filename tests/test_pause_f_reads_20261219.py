"""Pause F's runner (training/metrics/pause_f_20261219) on the CPU, with
test_pause_f_20261219.py's harness (the speed check replaced by a fake that
does as it is told, the card probe and Windows' readings stood in for):
what it reads again before the speed check (`Pause.may_start`: the run's
folder, its processes, Windows since the pause began, ABORT, the user's
programs read twice, its minutes twice), the ends it reads itself after it
(a HIP error's text found at its end, a start of the display driver or a
count not read in the one reading after CARD_DONE), its own error, and
main's refusals of an --out it may not use. Nothing runs on a card: where a
refusal could fail, the pause itself is stood in for."""
from __future__ import annotations

import dataclasses
import sys
import time
from types import SimpleNamespace

import pytest

import test_pause_f_20261219 as H                  # the harness
from test_pause_f_20261219 import (RESET, SPEED_READ, STOP_TEXT, C, R, checks, environ_kept, pause,  # noqa: F401
                                   results, seen)


@pytest.fixture
def windows(monkeypatch):
    """test_pause_f_20261219.py's `windows`: the checks before the pause
    passed, Windows' readings, the process list and the card probe stood
    in for (`environ_kept`, imported, gives the test's environment back)."""
    return H.stand_in_windows(H.stand_in_machine(monkeypatch), monkeypatch)


def other_hand(name: str, body: str):
    return lambda w, a: (a.run / name).write_text(body, encoding="utf-8")


@pytest.mark.parametrize("change, code, says, not_ordinary", [
    # A display reset, or a start of the driver, while the probe ran: a fault (FAULT, whose LAUNCH_WAIT
    # --check-relaunch asks for), and the speed check never starts.
    (lambda w, a: (w.out / RESET).write_text("x"), 5, "speed: not started: 1 display reset(s)", False),
    (lambda w, a: setattr(w, "starts", 1), 5, "speed: not started: 1 start(s) of the display driver", False),
    # A count that could not be read: nothing more starts; the reading after CARD_DONE records it as not ordinary.
    (lambda w, a: setattr(w, "starts", -1), 2, "speed: not started: -1 start(s) of the display driver", True),
    # The run's processes or folder changed: the pause stops.
    (lambda w, a: w.alive.append("pid 7: python scripts/teach_legs_local.py"), 2, "speed: not started: alive: pid 7",
     False),
    (other_hand("STOP", "departure 14, 2026-12-19: the move\n"), 2, "is not the pause's", False),
    (other_hand("LEG_OPEN", "2026-12-19 11:01:00\nleg 6 (scripts/teach_legs_local.py)\n"), 2, "LEG_OPEN stands",
     False),
    (other_hand("LAUNCH_WAIT", "a fault of another tool\n"), 2, "LAUNCH_WAIT stands", False),
    # The runner's own stop.
    (lambda w, a: (a.out / "ABORT").write_text("x"), 2, "speed: not started, an ABORT file", False),
])
def test_what_changed_while_the_probe_ran_is_read_before_the_speed_check(tmp_path, windows, change, code, says,
                                                                          not_ordinary):
    """The probe reads right, and the machine changes as it ends: the
    checks read again before the speed check (`Pause.recheck`, ABORT) stop
    the pause, or end it as a fault, with the speed check not started and
    CARD_DONE standing."""
    a, part = pause(tmp_path, windows)
    windows.probe_then = lambda: change(windows, a)
    assert R.Pause(a, part).run() == code
    assert windows.probes and seen(a) is None
    ended = (a.out / checks.ENDED).read_text()
    assert ended.startswith({5: "5 FAULT: ", 2: "2 stopped: "}[code]) and says in ended, ended
    assert results(a)["parts"]["speed"]["verdict"] == "NOT STARTED"
    assert (a.out / checks.CARD_DONE).is_file() and not (a.out / checks.OPEN).exists()
    assert (a.out / checks.FAULT).is_file() == (code == 5)
    assert (a.out / checks.NOT_ORDINARY).is_file() == not_ordinary
    if code == 5:
        assert says in (a.out / checks.FAULT).read_text()


def test_a_hip_error_found_at_its_end_is_a_fault(tmp_path, windows, monkeypatch):
    """A HIP error's text in its console that no poll read (it ended before
    the first): read at its end, a fault whatever its decision."""
    monkeypatch.setattr(R, "POLL_S", 30.0)
    speed = {**SPEED_READ, "print": "RuntimeError: HIP error: an illegal memory access was encountered"}
    a, part = pause(tmp_path, windows, speed=speed)
    assert R.Pause(a, part).run() == 5
    p = results(a)["parts"]["speed"]
    assert "speed.log names a HIP error" in (a.out / checks.FAULT).read_text()
    assert p["verdict"] == "FAULT" and "hip_seen" not in p and "reset_seen" not in p
    assert (a.out / checks.NOT_ORDINARY).is_file() and (a.out / checks.CARD_DONE).is_file()


@pytest.mark.parametrize("starts", [1, -1])
def test_the_driver_in_the_one_reading_after_card_done(tmp_path, windows, monkeypatch, starts):
    """A start of the display driver read once CARD_DONE stands (the only
    reading that sees it): a fault, whose summary says the order test runs
    again first. A count of the starts that could not be read there: not
    ordinary (LAUNCH_WAIT), the decision kept, and no start named."""
    monkeypatch.setattr(C, "display_driver_starts_since",
                        lambda t0: starts if (windows.out / checks.CARD_DONE).exists() else 0)
    a, part = pause(tmp_path, windows)
    if starts > 0:
        assert R.Pause(a, part).run() == 5
        fault = (a.out / checks.FAULT).read_text()
        assert "Windows since the pause began: 1 start(s) of the display driver" in fault
        summary = (a.out / "summary.txt").read_text()
        assert "A start of the display driver is named above" in summary and "the order test runs again" in summary
        assert "the order test runs again on the new driver" in summary
        return
    assert R.Pause(a, part).run() == 0
    assert results(a)["parts"]["speed"]["verdict"] == "ADOPT" and not (a.out / checks.FAULT).exists()
    assert "Windows since the pause began: -1 start(s)" in (a.out / checks.NOT_ORDINARY).read_text()
    assert "with an end not read as ordinary" in (a.out / checks.ENDED).read_text()
    assert any("NOT_ORDINARY in" in b and "LAUNCH_WAIT" in b for b in checks.relaunch_check(a.out, a.run))
    summary = (a.out / "summary.txt").read_text()
    assert "A start of the display driver is named above" not in summary
    assert "LAUNCH_WAIT before the teaching goes on: NOT_ORDINARY" in summary


def test_the_users_card_is_read_again_and_the_second_reading_decides(tmp_path, windows, monkeypatch):
    """A first reading that says the card is the user's is taken again
    THEIRS_AGAIN_S later (`Pause.theirs`): free then, the pause goes on."""
    monkeypatch.setattr(R.Pause, "theirs", H.REAL_THEIRS)
    monkeypatch.setattr(R, "THEIRS_AGAIN_S", 0.0)
    answers = iter(["a game at 90% of a GPU engine"])
    asked = []
    monkeypatch.setattr(checks, "card_theirs",
                        lambda timeout_s=checks.COUNTERS_TIMEOUT_S: asked.append(1) or next(answers, None))
    a, part = pause(tmp_path, windows)
    assert R.Pause(a, part).run() == 0
    assert seen(a) is not None and len(asked) == 3          # twice at the start, once before the speed check


def test_its_minutes_are_read_again_after_the_users_programs(tmp_path, windows, monkeypatch):
    """The minutes are read again after the reading of the user's
    programs, which may take its counters' time: short of them, the speed
    check does not start."""
    monkeypatch.setattr(R, "PROBE_MIN", 0.0)
    calls = []

    def theirs(self):
        calls.append(1)
        if len(calls) == 2:                     # before the speed check, not at the start
            time.sleep(4.0)
        return None

    monkeypatch.setattr(R.Pause, "theirs", theirs)
    a, part = pause(tmp_path, windows, pause_min=0.1)
    assert R.Pause(a, dataclasses.replace(part, needs_min=0.04)).run() == 2
    assert len(calls) == 2 and windows.probes and seen(a) is None
    r = results(a)["parts"]["speed"]
    assert r["verdict"] == "NOT STARTED" and "where it needs 0.04" in r["why"]
    assert (a.out / checks.CARD_DONE).is_file() and not (a.out / checks.NOT_ORDINARY).exists()


def test_the_runners_own_error_is_exit_3_and_not_ordinary(tmp_path, windows, monkeypatch):
    """An error of the runner's own (here in the probe's call): exit 3,
    "the runner failed", recorded as not ordinary, CARD_DONE once nothing
    lives, and nothing more started."""
    def probe(*args, **kw):
        raise ValueError("a stand-in's own error")

    monkeypatch.setattr(checks, "run_probe", probe)
    a, part = pause(tmp_path, windows)
    assert R.Pause(a, part).run() == 3
    assert (a.out / checks.ENDED).read_text().startswith("3 the runner failed: ValueError")
    assert "the runner's own error (ValueError: a stand-in's own error)" in (a.out / checks.NOT_ORDINARY).read_text()
    assert seen(a) is None and (a.out / checks.CARD_DONE).is_file() and not (a.out / checks.OPEN).exists()
    assert any("NOT_ORDINARY in" in b for b in checks.relaunch_check(a.out, a.run))


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """The folders the runner reads, and main with the pause itself stood
    in for (`f.ran`: whether it was started), its priority and the machine
    held awake left alone."""
    f = {k: tmp_path / k for k in ("run", "note3", "games", "order")}
    for path in f.values():
        path.mkdir()
    (f["run"] / "STOP").write_text(STOP_TEXT, encoding="utf-8")
    ran = []
    monkeypatch.setattr(R.Pause, "run", lambda self: ran.append(self.out) or 0)
    monkeypatch.setattr(checks, "set_priority", lambda idle=False: None)
    monkeypatch.setattr(R, "keep_awake", lambda: None)

    def main(out):
        return R.main(["--out", str(out), "--run", str(f["run"]), "--python", sys.executable, "--note3-worktree",
                       str(f["note3"]), "--games-run", str(f["games"]), "--order-test", str(f["order"])])
    return SimpleNamespace(f=f, ran=ran, main=main)


@pytest.mark.parametrize("where", ["run", "note3", "games", "order"])
def test_main_refuses_an_out_in_a_folder_it_reads(folders, where):
    out = folders.f[where] / "pause_f"
    with pytest.raises(SystemExit) as e:
        folders.main(out)
    assert e.value.code == 2 and not folders.ran and not out.exists()
    assert sorted(p.name for p in folders.f["run"].iterdir()) == ["STOP"]


def test_main_refuses_an_out_that_holds_a_pause_and_takes_a_new_one(folders, tmp_path):
    out = tmp_path / "pause_f"
    out.mkdir()
    for name, body in (("runner.log", "pause F started at 11:00\n"), (checks.ENDED, "5 FAULT: x\n")):
        (out / name).write_text(body)
    with pytest.raises(SystemExit) as e:
        folders.main(out)
    assert e.value.code == 2 and not folders.ran
    assert sorted(p.name for p in out.iterdir()) == [checks.ENDED, "runner.log"]
    new = tmp_path / "pause_f_new"
    assert folders.main(new) == 0 and folders.ran == [new] and new.is_dir()
