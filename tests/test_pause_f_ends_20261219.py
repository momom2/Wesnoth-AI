"""Pause F's runner (training/metrics/pause_f_20261219) on the CPU: how it
reads the speed check's end, with test_pause_f_20261219.py's harness (the
speed check replaced by a fake that does as it is told, the card probe and
Windows' readings stood in for): each decision and each other exit of
speed_check.py, its FAULT with the run's LAUNCH_WAIT, its OPEN and its
LEG_OPEN left standing, what another hand changed in the run's folder
(f_readings.read_speed, run_folder_after), the takes it recorded read on
every end (f_readings.read_takes), what the session does with each outcome
and the summary's lines, and the card probe's ends before the speed check.
Nothing runs on a card."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import test_pause_f_20261219 as H                  # the harness
from scripts.local_machine import kill_tree
from test_pause_f_20261219 import (SPEED_READ, TAKES, R, RESET, checks, decided, environ_kept, pause,  # noqa: F401
                                   results, seen, take)
from training.metrics.pause_f_20261219 import f_readings


@pytest.fixture
def windows(monkeypatch):
    """test_pause_f_20261219.py's `windows`: the checks before the pause
    passed, Windows' readings, the process list and the card probe stood
    in for (`environ_kept`, imported, gives the test's environment back)."""
    return H.stand_in_windows(H.stand_in_machine(monkeypatch), monkeypatch)


# speed_check.py's lines for its exits 2 (`main` at 51280120: lines 386, 394, 403, 412, 433 and 435).
THEIRS_BEFORE = "not started, the card is the user's (python.exe (pid 7) at 90% of a GPU engine)"
THEIRS_DURING = ("stopped at take 3 (other programs hold 4,000 MB of the card's memory (the most: game.exe (pid 8) "
                 "3,900 MB))")
REFUSED = ("not started: the extended order test on C:/x/order reads FAIL, not PASS (order_verdict.py)")
DRIVER = ("not started: 1 start(s) of the display driver logged since the order test ended (-1: the count could not "
          "be read): run it again on this driver")
LEG_TAKEN = "not started: a LEG_OPEN stands in C:/x/run: an end of a tool no runner read"
NOT_RUN = "take 2 (new) was not run (takes.log)"
BEFORE_TAKE = "stopped before take 4: the STOP file in C:/x/run is not the pause's"
ITS_FAULT = ("2026-12-19 11:20:00 the copies-in-queue speed check (training/metrics/no_drain_20261219/speed_check.py, "
             "out x) ended in a fault: take 4 (old) ended with exit status 3221225477, display resets 0, display "
             "driver starts 0")


@pytest.mark.parametrize("speed, code, word", [
    (SPEED_READ, 0, "ADOPT"),
    (decided("OPEN", speed="faster, under the bar"), 0, "OPEN"),
    (decided("DO NOT ADOPT", exact="no", differ_where_the_old_way_repeats=["trunk.0.w"]), 0, "DO NOT ADOPT"),
    # Its exit 2 for the user's programs, before its takes or during one: an ordinary stop.
    ({"rc": 2, "print": THEIRS_BEFORE}, 2, "STOPPED"),
    ({"rc": 2, "marks": True, "takes": TAKES[:2], "print": THEIRS_DURING}, 2, "STOPPED"),
    # Its other exits 2: a refusal (its gate among them), its LEG_OPEN not created, a take that refused.
    ({"rc": 2, "print": REFUSED}, 3, "NOT RUN"),
    ({"rc": 2, "print": DRIVER}, 3, "NOT RUN"),
    ({"rc": 2, "print": LEG_TAKEN}, 3, "NOT RUN"),
    ({"rc": 2, "marks": True, "takes": TAKES[:1], "print": NOT_RUN}, 3, "NOT RUN"),
])
def test_each_ordinary_end_of_the_speed_check(tmp_path, windows, speed, code, word):
    a, part = pause(tmp_path, windows, speed=speed)
    assert R.Pause(a, part).run() == code
    p = results(a)["parts"]["speed"]
    assert p["verdict"] == word and seen(a) is not None
    for name in (checks.NOT_ORDINARY, checks.FAULT, checks.OPEN):
        assert not (a.out / name).exists(), name
    assert not (a.run / checks.LEG_OPEN).exists() and not (a.run / checks.LAUNCH_WAIT).exists()
    assert (a.out / checks.CARD_DONE).is_file() and checks.relaunch_check(a.out, a.run) == []
    assert len(p["takes"]) == len(speed.get("takes", [])) and p["takes_in_order"]
    summary = (a.out / "summary.txt").read_text()
    assert f"speed (exp/no-drain-mode at 51280120, rc={speed['rc']}" in summary
    assert ("speed: exact " in summary) == (word in f_readings.DECISIONS)
    assert (a.out / checks.ENDED).read_text().startswith({0: "0 read", 2: "2 stopped", 3: "3 speed gave no decision"}
                                                         [code])


@pytest.mark.parametrize("speed, why, appended", [
    # Its own fault: its FAULT, the same text appended to the run's LAUNCH_WAIT, its marks removed.
    ({"marks": True, "rc": 5, "fault": ITS_FAULT, "takes": TAKES[:3], "print": "FAULT: take 4 (old) ended"},
     "its text appended to the run's LAUNCH_WAIT", True),
    # Its exit 5 with no FAULT of its own: the session writes LAUNCH_WAIT.
    ({"marks": True, "rc": 5, "print": "FAULT: x"}, "the run's LAUNCH_WAIT does not hold its text", False),
    # Its OPEN left standing after an end: it did not read its takes' end (an error of its own after its marks, a
    # traceback, leaves both its marks: no `finally` closes them).
    ({**SPEED_READ, "leave": True}, "its OPEN stands after its end (exit 0)", False),
    ({"rc": 2, "marks": True, "leave": True, "print": THEIRS_DURING}, "its OPEN stands after its end (exit 2)", False),
    ({"rc": 1, "marks": True, "leave": True, "takes": TAKES, "print": "Traceback (most recent call last):\n"
      "ValueError: the takes ran ['old', 'new'], not ['old', 'new', 'new', 'old', 'old', 'new']"},
     "its OPEN stands after its end (exit 1)", False),
    # Its own LEG_OPEN left in the run's folder, its OPEN removed: the same end seen from the run's side.
    ({**SPEED_READ, "leave_leg": True}, "its own LEG_OPEN stands in the run's folder after its end (exit 0)", False),
    # An end none of its own: exit 1 before its marks (a traceback), exit 0 without a decision, another exit.
    ({"rc": 1, "print": "Traceback (most recent call last):\nImportError: x"},
     "it ended rc=1 with no decision in result.json, none of its own ends", False),
    ({**SPEED_READ, "result": {"takes": TAKES}}, "it ended rc=0 with no decision in result.json", False),
    ({**SPEED_READ, "result": {"decision": {**H.decision(), "decision": "MAYBE"}}},
     "it ended rc=0 with decision 'MAYBE', none of its own ends", False),
    ({**SPEED_READ, "rc": 2}, "it ended rc=2 with decision 'ADOPT'", False),   # a decision beside its exit 2: no end
    ({"rc": 3, "print": ""}, "it ended rc=3", False),
    # A status a process dies with: a crash.
    ({"crash": True, "marks": True, "print": ""}, "(a crash)", False),
])
def test_an_end_that_may_be_the_cards_is_a_fault(tmp_path, windows, speed, why, appended):
    a, part = pause(tmp_path, windows, speed=speed)
    assert R.Pause(a, part).run() == 5
    fault = (a.out / checks.FAULT).read_text()
    assert why in fault, fault
    assert results(a)["parts"]["speed"]["verdict"] == "FAULT"
    assert (a.out / checks.NOT_ORDINARY).is_file() and (a.out / checks.CARD_DONE).is_file()
    assert not (a.out / checks.OPEN).exists() and (a.out / checks.ENDED).read_text().startswith("5 FAULT")
    after = results(a)["parts"]["speed"]["run_folder_after"]
    assert after["not_ordinary"] == [] and bool(after["launch_wait_is_its_fault"]) == appended
    assert len(results(a)["parts"]["speed"]["takes"]) == len(speed.get("takes", []))
    if appended:                                    # its LAUNCH_WAIT stands: the relaunch, serialized, is the run's
        assert ITS_FAULT in fault and (a.run / checks.LAUNCH_WAIT).read_text().strip() == ITS_FAULT
        assert checks.relaunch_check(a.out, a.run) == []
        assert any("LAUNCH_WAIT stands" in n and "the run session's" in n for n in checks.run_folder_notes(a.out, a.run))
        assert "LAUNCH_WAIT stands in" in (a.out / "summary.txt").read_text()
        return
    blockers = checks.relaunch_check(a.out, a.run)
    assert blockers and all("LAUNCH_WAIT" in b for b in blockers)
    summary = (a.out / "summary.txt").read_text()
    head = "LAUNCH_WAIT before the teaching goes on: FAULT, NOT_ORDINARY"
    wait = [x for x in summary.splitlines() if x.startswith(head)]
    assert wait and f" in {a.out}" in wait[0] and "Nothing of this pause asks for LAUNCH_WAIT" not in summary
    (a.run / checks.LAUNCH_WAIT).write_text("pause F: the speed check faulted\n")
    assert checks.relaunch_check(a.out, a.run) == []


def test_abort_after_its_own_fault_is_its_fault(tmp_path, windows):
    """ABORT read after the speed check wrote its FAULT and before it
    exited: the runner kills it, and reads its FAULT as the fault it is,
    not as a stop."""
    speed = {"marks": True, "fault": ITS_FAULT, "fault_early": True, "touch": ["ABORT"], "sleep": 60}
    a, part = pause(tmp_path, windows, speed=speed)
    assert R.Pause(a, part).run() == 5
    fault = (a.out / checks.FAULT).read_text()
    assert "stopped by the runner (an ABORT file) after its own FAULT" in fault and "exit status 3221225477" in fault
    assert results(a)["parts"]["speed"]["verdict"] == "FAULT" and (a.out / checks.NOT_ORDINARY).is_file()


OTHER_LEG = "2026-12-19 11:01:00\nleg 6, steps 5,001 to 6,000 (scripts/teach_legs_local.py)\n"


@pytest.mark.parametrize("files, says", [
    ({"LEG_OPEN": OTHER_LEG}, "a LEG_OPEN that is not the speed check's stands"),
    ({"LAUNCH_WAIT": "a fault of another tool\n"}, "was written while the pause ran, and not as the speed check's FAULT"),
    ({"STOP": "departure 14, 2026-12-19: the move\n"}, "the run's STOP changed while the speed check ran"),
])
def test_what_another_hand_changed_in_the_runs_folder_is_not_ordinary(tmp_path, windows, files, says):
    """The run's folder read as the speed check began and after it: a
    LEG_OPEN not its own, LAUNCH_WAIT not its FAULT's, the STOP changed are
    each recorded as not ordinary (something of the run may have run beside
    the pause), the speed check's decision kept; nothing there is removed."""
    a, part = pause(tmp_path, windows, speed={**SPEED_READ, "run_files": files})
    assert R.Pause(a, part).run() == 0
    p = results(a)["parts"]["speed"]
    assert p["verdict"] == "ADOPT" and any(says in x for x in p["run_folder_after"]["not_ordinary"])
    assert says in (a.out / checks.NOT_ORDINARY).read_text()
    assert "with an end not read as ordinary" in (a.out / checks.ENDED).read_text()
    for name, body in files.items():
        assert (a.run / name).read_text() == body, name
    notes = checks.run_folder_notes(a.out, a.run)
    if "LAUNCH_WAIT" in files:                      # it stands: the relaunch is serialized, and its cause the run's
        assert checks.relaunch_check(a.out, a.run) == []
        assert any(n.startswith("note: LAUNCH_WAIT stands") for n in notes)
        return
    assert any("NOT_ORDINARY in" in b for b in checks.relaunch_check(a.out, a.run))
    if "LEG_OPEN" in files:
        assert any("not the speed check's" in n and "will be serialized" in n for n in notes)


def test_a_stop_before_a_take_for_the_runs_folder_is_not_ordinary(tmp_path, windows):
    """Its exit 2 "stopped before take <n>" (the run's STOP no longer the
    pause's, or its LEG_OPEN not its own): STOPPED, and not ordinary."""
    speed = {"rc": 2, "marks": True, "takes": TAKES[:3], "run_files": {"STOP": "a STOP of the run's\n"},
             "print": BEFORE_TAKE}
    a, part = pause(tmp_path, windows, speed=speed)
    assert R.Pause(a, part).run() == 2
    p = results(a)["parts"]["speed"]
    assert p["verdict"] == "STOPPED" and len(p["takes"]) == 3
    marks = (a.out / checks.NOT_ORDINARY).read_text()
    assert "stopped before a take because the run's folder changed" in marks and "STOP changed" in marks
    assert "once the change to the run's folder is explained" in f_readings.next_step(p)


@pytest.mark.parametrize("rows, unread, in_order", [
    (TAKES[:4], None, True),
    ([TAKES[0], TAKES[3]], None, False),                     # old, then old: not the registered order
    (TAKES[:2] + ["{trunc"], "takes.jsonl line 3: JSONDecodeError", True),
    ([take(1, "old", settings={"AMD_SERIALIZE_COPY": "3", "AMD_LOG_LEVEL": "4"})], None, True),
])
def test_the_takes_recorded_are_read_on_every_end(tmp_path, windows, rows, unread, in_order):
    """takes.jsonl is read whatever ended the speed check (here its own
    fault after some takes): each take's way, seconds and settings, a line
    that cannot be read named, the order against speed_rule.ORDER, and
    whether each ran under its way's settings alone. Informative: no
    decision is read from them."""
    speed = {"marks": True, "rc": 5, "fault": ITS_FAULT, "takes": rows, "print": "FAULT: x"}
    a, part = pause(tmp_path, windows, speed=speed)
    assert R.Pause(a, part).run() == 5
    p = results(a)["parts"]["speed"]
    good = [r for r in rows if isinstance(r, dict)]
    assert [t["take"] for t in p["takes"]] == [r["take"] for r in good] and p["takes_in_order"] == in_order
    assert (p["takes_unread"] or "").startswith(unread or "") and (p["takes_unread"] is None) == (unread is None)
    assert [t["under_its_ways_settings"] for t in p["takes"]] == [r["settings"] == H.WAYS[r["way"]] for r in good]
    summary = (a.out / "summary.txt").read_text()
    assert f"the takes recorded ({len(good)} of 6)" in summary
    assert ("in the registered order: yes" in summary) == in_order
    assert ("a line of takes.jsonl could not be read" in summary) == (unread is not None)


@pytest.mark.parametrize("p, says", [
    ({"verdict": "ADOPT"}, "the mode's departure"),
    ({"verdict": "ADOPT"}, "Before it takes effect"),
    ({"verdict": "DO NOT ADOPT", "exact": "no"}, "the parameters that differ"),
    ({"verdict": "DO NOT ADOPT", "acts": "no"}, "the cause of the copy engine's use or of the spill"),
    ({"verdict": "DO NOT ADOPT", "speed": "slower"}, "the cause of the slower takes"),
    ({"verdict": "OPEN"}, "recorded; the mode is not used"),
    ({"verdict": "OPEN", "old_take_spilled": True}, "an old take spilled"),
    ({"verdict": "NOT RUN"}, "the order test runs again first"),
    ({"verdict": "NOT RUN"}, "a later stop earlier in a chunk"),
    ({"verdict": "NOT STARTED"}, "run in a later pause"),
    ({"verdict": "STOPPED"}, "run in a later pause"),
    ({"verdict": "FAULT"}, "LAUNCH_WAIT in the run's folder"),
    ({"verdict": "FAULT", "why": "speed: Windows since the pause began: 1 start(s) of the display driver since 11:00"},
     "the order test runs again on the new driver, in a pause of its own, before LAUNCH_WAIT is removed"),
    ({"verdict": "FAULT", "why": f"speed: its own fault (exit 5; x): {ITS_FAULT.replace('starts 0', 'starts 2')}"},
     "the order test runs again on the new driver"),
    ({"verdict": "ADOPT", "old_takes_repeat": False}, "the old takes, the run's own mode, did not repeat"),
    ({"verdict": "DO NOT ADOPT", "old_takes_repeat": False}, "LAUNCH_WAIT before the teaching goes on"),
])
def test_what_the_session_does_with_each_outcome(p, says):
    """Note 3's own rule (its README, "The speed check": ADOPT, DO NOT
    ADOPT, OPEN) and its departure's draft, and what each other end asks."""
    assert says in f_readings.next_step(p)
    assert "the copies-in-queue mode is not used" in f_readings.next_step({"verdict": "DO NOT ADOPT"})


@pytest.mark.parametrize("text, named", [
    ("Windows since the pause began: 1 start(s) of the display driver since 11:00", True),
    ("speed: not started: 12 start(s) of the display driver since 11:00 since the pause began", True),
    (ITS_FAULT.replace("starts 0", "starts 1"), True),
    # No start: a count that could not be read (-1), or the speed check's count of none.
    ("Windows since the pause began: -1 start(s) of the display driver since 11:00 (-1: the count could not be read)",
     False),
    (ITS_FAULT, False),
    (ITS_FAULT.replace("starts 0", "starts -1"), False),
    ("1 display reset(s) since 11:00", False),
])
def test_a_start_of_the_display_driver_is_named_only_when_counted(text, named):
    """The faults after which the order test runs again on the new driver
    first (f_readings.DRIVER_STARTED): a count of starts above 0 in the
    runner's readings or in the speed check's FAULT, and nothing else."""
    assert bool(f_readings.DRIVER_STARTED.search(text)) is named
    assert ("the order test runs again on the new driver" in f_readings.next_step({"verdict": "FAULT",
                                                                                     "why": text})) is named


def old_takes(differ: dict = None) -> list:
    """The six takes, with the fields `differ` maps each take's number to."""
    differ = differ or {}
    return [take(t["take"], t["way"], **differ.get(t["take"], {})) for t in TAKES]


@pytest.mark.parametrize("rows, repeat", [
    (old_takes(), True),
    (old_takes({4: {"loss_hex": "3ff4000000000001"}}), False),             # the second old take's loss
    (old_takes({5: {"sums_hex": ["3ff0000000000001"]}}), False),           # the third old take's sums
    (old_takes({2: {"loss_hex": "3ff4000000000001"}}), True),              # a new take's: the rule's, not this
])
def test_old_takes_that_do_not_repeat_are_not_ordinary(tmp_path, windows, rows, repeat):
    """The old takes are the run's own mode (copies waited for, launches
    not), whose loss and sums repeated to the bit in pauses C and D: when
    they do not, it is a reading of the mode the run teaches in, recorded
    as not ordinary (LAUNCH_WAIT, the run session to rule), whatever the
    decision; a new take's difference is the rule's to read (exact no)."""
    speed = {**decided("DO NOT ADOPT", exact="no", loss_and_sums_the_same=False), "takes": rows}
    a, part = pause(tmp_path, windows, speed=speed)
    assert R.Pause(a, part).run() == 0
    p = results(a)["parts"]["speed"]
    assert p["verdict"] == "DO NOT ADOPT" and p["old_takes_repeat"] is repeat
    assert (a.out / checks.NOT_ORDINARY).is_file() != repeat
    assert ("with an end not read as ordinary" in (a.out / checks.ENDED).read_text()) != repeat
    summary = (a.out / "summary.txt").read_text()
    assert ("did not repeat their loss and sums" in summary) != repeat
    if not repeat:
        assert "a reading of the mode the run teaches in" in (a.out / checks.NOT_ORDINARY).read_text()
        assert any("NOT_ORDINARY in" in b for b in checks.relaunch_check(a.out, a.run))


def test_old_takes_are_compared_on_every_end(tmp_path, windows):
    """Two old takes recorded before a fault, their loss not the same: also
    recorded as not ordinary, beside the fault."""
    rows = old_takes({4: {"loss_hex": "3ff4000000000001"}})[:4]
    speed = {"marks": True, "rc": 5, "fault": ITS_FAULT, "takes": rows, "print": "FAULT: x"}
    a, part = pause(tmp_path, windows, speed=speed)
    assert R.Pause(a, part).run() == 5
    assert results(a)["parts"]["speed"]["old_takes_repeat"] is False
    assert "did not repeat their loss and sums" in (a.out / checks.NOT_ORDINARY).read_text()
    assert f_readings.old_takes_repeat(rows[:1]) is None


def summary_of(tmp_path, files) -> str:
    """summary_lines on a pause that read ADOPT, with `files` (paths under
    the pause's folder, or "run/..." under the run's) standing."""
    out, run = tmp_path / "out", tmp_path / "run"
    for name, body in files.items():
        path = run / name[4:] if name.startswith("run/") else out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    part = {"branch": "exp/no-drain-mode", "commit": "51280120", "verdict": "ADOPT", "why": "x", "seconds": 1.0,
            "rc": 0}
    r = {"run": str(run), "started": "11:00", "ended": "11:20", "exit": 0, "why": "read", "parts": {"speed": part}}
    return "\n".join(f_readings.summary_lines(out, r))


def test_the_summary_says_what_asks_for_launch_wait(tmp_path):
    """Each marker --check-relaunch holds on is named in the summary's
    LAUNCH_WAIT line, alone too: the speed check's OPEN in its folder, and
    its own LEG_OPEN in the run's; another's LEG_OPEN is not."""
    opened = summary_of(tmp_path / "a", {"speed/OPEN": "x\n"})
    assert f"LAUNCH_WAIT before the teaching goes on: {Path('speed') / 'OPEN'} in {tmp_path / 'a' / 'out'}" in opened
    leg = (f"2026-12-19 11:00:00\nthe copies-in-queue speed check (training/metrics/no_drain_20261219/speed_check.py, "
           f"out {tmp_path / 'b' / 'out' / 'speed'})\n")
    text = summary_of(tmp_path / "b", {"run/LEG_OPEN": leg})
    assert f"LAUNCH_WAIT before the teaching goes on: the speed check's own LEG_OPEN in {tmp_path / 'b' / 'run'}" in text
    other = summary_of(tmp_path / "c", {"run/LEG_OPEN": "2026-12-19 11:00:00\nleg 6 (teach_legs_local.py)\n"})
    assert "Nothing of this pause asks for LAUNCH_WAIT" in other


def test_a_probe_that_does_not_read_right_ends_the_pause_before_the_speed_check(tmp_path, windows):
    windows.probe_ok = False
    a, part = pause(tmp_path, windows)
    assert R.Pause(a, part).run() == 2
    assert (a.out / checks.ENDED).read_text().startswith("2 stopped: the card probe before the speed check did not "
                                                          "read right")
    assert seen(a) is None and results(a)["parts"]["speed"]["verdict"] == "NOT STARTED"
    assert (a.out / checks.NOT_ORDINARY).is_file() and not (a.out / checks.OPEN).exists()
    assert (a.out / checks.CARD_DONE).is_file() and not (a.out / checks.FAULT).exists()
    assert windows.reads == [True]                  # Windows since the pause began, read after CARD_DONE
    assert any("LAUNCH_WAIT" in b for b in checks.relaunch_check(a.out, a.run))
    summary = (a.out / "summary.txt").read_text()
    assert f"LAUNCH_WAIT before the teaching goes on: NOT_ORDINARY in {a.out}" in summary
    assert "Nothing of this pause asks for LAUNCH_WAIT" not in summary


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


def test_read_speed_reads_each_marker_before_the_exit(tmp_path):
    """f_readings.read_speed on its own, without the runner: its FAULT over
    any exit, then its OPEN, then its own LEG_OPEN, then its exit with
    result.json; each takes the end for a fault whatever the exit says."""
    d = tmp_path / "speed"
    d.mkdir()
    (d / "result.json").write_text(json.dumps({"decision": H.decision(), "takes": TAKES}))
    assert f_readings.read_speed(d, 0, {}, {})["verdict"] == "ADOPT"
    assert f_readings.read_speed(d, 0, {}, {"leg_open_own": True})["verdict"] == "FAULT"
    (d / checks.OPEN).write_text("x\n")
    assert "its OPEN stands" in f_readings.read_speed(d, 0, {}, {})["why"]
    (d / checks.FAULT).write_text("its fault\n")
    r = f_readings.read_speed(d, 0, {}, {"launch_wait_is_its_fault": True})
    assert r["verdict"] == "FAULT" and r["its_fault"] == "its fault" and "appended" in r["why"]
    assert f_readings.read_speed(tmp_path / "none", 5, {}, {})["verdict"] == "FAULT"
    console = tmp_path / "other.log"
    console.write_text(THEIRS_BEFORE + "\n")
    assert f_readings.read_speed(tmp_path / "other", 2, {}, {})["verdict"] == "STOPPED"
