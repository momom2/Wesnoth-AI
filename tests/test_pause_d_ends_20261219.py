"""Pause D's runner (training/metrics/pause_d_20261219) on the CPU: how it
reads note 1's check's end, with test_pause_d_20261219.py's harness (the
check replaced by a fake that does as it is told, the card probe and
Windows' readings stood in for): each of the check's exits, its OPEN left
standing, its FAULT and its text (d_readings.read_note1), and the card
probe's ends before the check. Nothing runs on a card."""
from __future__ import annotations

import pytest

import test_pause_d_20261219 as H                  # the harness
from scripts.local_machine import kill_tree
from test_pause_d_20261219 import NOTE1_READ, OPEN_TEXT, RESET, R, checks, decided, pause, results, seen
from training.metrics.pause_d_20261219 import d_readings


@pytest.fixture
def windows(monkeypatch):
    """test_pause_d_20261219.py's `windows`: the checks before the pause
    passed, Windows' readings, the process list and the card probe stood
    in for."""
    return H.stand_in_windows(H.stand_in_machine(monkeypatch), monkeypatch)


THEIRS_BEFORE = "not started, the card is the user's (python.exe (pid 7) at 90% of a GPU engine)"
THEIRS_DURING = "stopped (other programs hold 4,000 MB of the card's memory (the most: game.exe (pid 8) 3,900 MB))"
REFUSED = "the run is not stopped: a STOP file in its directory first, and its tool gone"
ITS_FAULT = ("2026-12-19 10:20:00 the card check of fix/exact-no-copies (training/metrics/exact_copies_20261219/"
             "one_group_old_new.py, out x) ended in a fault: exit status 124, display resets 0, display driver "
             "starts 0\n")


@pytest.mark.parametrize("note1, code, verdict", [
    (decided("ADOPT", speed="faster"), 0, "ADOPT"),
    (decided("DO NOT ADOPT", exact="no"), 0, "DO NOT ADOPT"),
    (decided("OPEN", exact="open"), 0, "OPEN"),
    # Its exit 2 for the user's programs, before its takes or during them (its poll): an ordinary stop.
    ({"rc": 2, "print": THEIRS_BEFORE}, 2, "STOPPED"),
    ({"rc": 2, "print": THEIRS_DURING}, 2, "STOPPED"),
    # Its other exits 2: a refusal, its worker's own refusal, takes not in the registered order.
    ({"rc": 2, "print": REFUSED}, 3, "NOT RUN"),
    ({"rc": 2, "print": "not run (takes.log)", "logs": {"takes.log": "refused: AMD_SERIALIZE_KERNEL is not 3\n"}},
     3, "NOT RUN"),
    ({"rc": 2, "print": "not read: the takes ran ['old', 'new'], not ['old', 'new', 'old', 'old', 'new']"},
     3, "NOT RUN"),
])
def test_each_ordinary_end_of_note1(tmp_path, windows, note1, code, verdict):
    a, part = pause(tmp_path, windows, note1=note1)
    assert R.Pause(a, part).run() == code
    p = results(a)["parts"]["note1"]
    assert p["verdict"] == verdict and seen(a) is not None
    for name in (checks.NOT_ORDINARY, checks.FAULT, checks.OPEN):
        assert not (a.out / name).exists(), name
    assert (a.out / checks.CARD_DONE).is_file() and checks.relaunch_check(a.out, a.run) == []
    assert f"note1 (fix/exact-no-copies at 409c7857, rc={note1['rc']}" in (a.out / "summary.txt").read_text()


@pytest.mark.parametrize("note1, why", [
    # Its own fault: FAULT in OPEN's place, its text carried into the pause's FAULT.
    ({"rc": 5, "fault": ITS_FAULT, "print": "FAULT: the takes ended exit status 124"}, "exit status 124"),
    # Its OPEN left standing after an end of its own: the check did not read its takes' end.
    ({**NOTE1_READ, "open": OPEN_TEXT}, "its OPEN stands after its end (exit 0)"),
    ({"rc": 2, "print": THEIRS_DURING, "open": OPEN_TEXT}, "its OPEN stands after its end (exit 2)"),
    # An end none of its own, a fault by its README ("After a fault").
    ({"rc": 0, "print": "OPEN"}, "with no decision in its result.json"),
    ({**NOTE1_READ, "result": {"decision": {"decision": "MAYBE"}}}, "with no decision in its result.json"),
    ({"rc": 1, "print": "Traceback (most recent call last):\nFileNotFoundError: takes.jsonl"},
     "it ended rc=1, none of its own ends"),
    ({"rc": 3, "print": ""}, "it ended rc=3, none of its own ends"),
    # A status a process dies with: a crash.
    ({"crash": True, "print": ""}, "(a crash)"),
])
def test_an_end_of_note1_that_may_be_the_cards_is_a_fault(tmp_path, windows, note1, why):
    a, part = pause(tmp_path, windows, note1=note1)
    assert R.Pause(a, part).run() == 5
    fault = (a.out / checks.FAULT).read_text()
    assert why in fault, fault
    assert results(a)["parts"]["note1"]["verdict"] == "FAULT"
    assert (a.out / checks.NOT_ORDINARY).is_file() and (a.out / checks.CARD_DONE).is_file()
    assert not (a.out / checks.OPEN).exists()
    assert (a.out / checks.ENDED).read_text().startswith("5 FAULT")
    blockers = checks.relaunch_check(a.out, a.run)
    assert blockers and all("LAUNCH_WAIT" in b for b in blockers)
    if "fault" in note1:
        assert ITS_FAULT.strip()[:60] in fault and any(b.startswith("FAULT in ") and "note1" in b for b in blockers)
    (a.run / "LAUNCH_WAIT").write_text("pause D: note 1's check faulted\n")
    assert checks.relaunch_check(a.out, a.run) == []


def test_abort_after_note1s_own_fault_is_its_fault(tmp_path, windows):
    """ABORT read after the check wrote its FAULT in its OPEN's place and
    before it exited: the runner kills it, and reads its FAULT as the fault
    it is, not as a stop."""
    a, part = pause(tmp_path, windows, note1={**NOTE1_READ, "fault": ITS_FAULT, "touch": ["ABORT"], "sleep": 60})
    assert R.Pause(a, part).run() == 5
    fault = (a.out / checks.FAULT).read_text()
    assert "stopped by the runner (an ABORT file) after its own FAULT" in fault and "exit status 124" in fault
    assert results(a)["parts"]["note1"]["verdict"] == "FAULT" and (a.out / checks.NOT_ORDINARY).is_file()
    assert (a.out / checks.ENDED).read_text().startswith("5 FAULT")


@pytest.mark.parametrize("p, says", [
    ({"verdict": "OPEN", "exact": "yes", "speed": "not resolved"}, "the expected reading"),
    ({"verdict": "OPEN", "exact": "open", "speed": "faster"}, "run once more, in a pause of its own"),
    ({"verdict": "OPEN", "exact": "yes", "speed": "slower"}, "the cause of the slower takes is read first"),
    ({"verdict": "ADOPT"}, "may go into a later pin move"),
    ({"verdict": "DO NOT ADOPT"}, "against_the_first_"),
    ({"verdict": "FAULT"}, "LAUNCH_WAIT"),
])
def test_what_the_session_does_with_each_verdict(p, says):
    """Note 1's own rule (its README, "The decision rule"): an OPEN read as
    exact with the speed not resolved is the expected reading; open on
    exactness is run once more; slower is not moved in on."""
    assert says in d_readings.next_step(p)


def test_a_probe_that_does_not_read_right_ends_the_pause_before_note1(tmp_path, windows):
    windows.probe_ok = False
    a, part = pause(tmp_path, windows)
    assert R.Pause(a, part).run() == 2
    ended = (a.out / checks.ENDED).read_text()
    assert ended.startswith("2 stopped: the card probe before the check did not read right")
    assert seen(a) is None and results(a)["parts"]["note1"]["verdict"] == "NOT STARTED"
    assert (a.out / checks.NOT_ORDINARY).is_file() and not (a.out / checks.OPEN).exists()
    assert (a.out / checks.CARD_DONE).is_file() and not (a.out / checks.FAULT).exists()
    assert windows.reads == [True]                  # Windows since the pause began, read after CARD_DONE
    assert any("LAUNCH_WAIT" in b for b in checks.relaunch_check(a.out, a.run))


@pytest.mark.parametrize("end, why", [
    ({"reset": True}, "display reset"),
    ({"rc": None, "why": "did not finish in 120 s: its process tree was killed"}, "it may have hung"),
    ({"rc": 2, "why": "ended rc=2: RuntimeError: x", "log_text": '{"ok": false, "why": "RuntimeError: HIP error: '
                                                                 'an illegal memory access was encountered"}\n'},
     "card_probe.log names a HIP error"),
    ({"rc": 3221225477, "why": "ended rc=3221225477: with no line of its reading"}, "a crash's"),
])
def test_a_probe_whose_end_may_be_the_cards_is_a_fault(tmp_path, windows, end, why):
    windows.probe_ok = False
    a, part = pause(tmp_path, windows)
    if end.pop("reset", False):
        (a.out / RESET).write_text("x")
    windows.probe_end = end
    assert R.Pause(a, part).run() == 5
    assert why in (a.out / checks.FAULT).read_text() and (a.out / checks.NOT_ORDINARY).is_file()
    assert seen(a) is None and (a.out / checks.ENDED).read_text().startswith("5 FAULT")


def test_a_probe_process_that_would_not_end_leaves_no_card_done(tmp_path, windows):
    stuck = H.subprocess.Popen([H.sys.executable, "-c", "import time; time.sleep(60)"],
                               stdin=H.subprocess.DEVNULL, stdout=H.subprocess.DEVNULL, stderr=H.subprocess.DEVNULL)
    try:
        windows.probe_ok = False
        windows.probe_end = {"rc": None, "survivors": [stuck.pid],
                             "why": f"did not finish in 120 s, and its processes [{stuck.pid}] could not be ended"}
        a, part = pause(tmp_path, windows)
        assert R.Pause(a, part).run() == 5
        assert "could not be ended" in (a.out / checks.FAULT).read_text()
        assert "no CARD_DONE" in (a.out / checks.FAULT).read_text() and not (a.out / checks.CARD_DONE).exists()
        assert results(a)["alive_at_the_end"][0].startswith(f"pid {stuck.pid}:")
    finally:
        kill_tree(stuck, grace_s=2.0)
