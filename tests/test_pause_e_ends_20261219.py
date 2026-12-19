"""Pause E's runner (training/metrics/pause_e_20261219) on the CPU: how it
reads the order test's end, with test_pause_e_20261219.py's harness (the
order test replaced by a fake that does as it is told, the card probe and
Windows' readings stood in for): each verdict and each other exit of
run_order_tests.py, its FAULT with the run's LAUNCH_WAIT, its OPEN and its
LEG_OPEN left standing, what another hand changed in the run's folder
(e_readings.read_order, run_folder_after), P4's records under k3 and k0c3
read on every end (e_readings.p4_ruling, read_p4), what the session does
with each verdict and the summary's lines (a 16 MiB copy skipped from a
smaller size's warm-up among them), and the card probe's ends before the
order test. Nothing runs on a card."""
from __future__ import annotations

import dataclasses
import json

import pytest

import test_pause_e_20261219 as H                  # the harness
from scripts.local_machine import kill_tree
from test_pause_e_20261219 import (ORDER_READ, R, RESET, checks, ended, environ_kept, pause, results,  # noqa: F401
                                   row, seen, verdict)
from training.metrics.pause_e_20261219 import e_readings


@pytest.fixture
def windows(monkeypatch):
    """test_pause_e_20261219.py's `windows`: the checks before the pause
    passed, Windows' readings, the process list and the card probe stood
    in for (`environ_kept`, imported, gives the test's environment back)."""
    return H.stand_in_windows(H.stand_in_machine(monkeypatch), monkeypatch)


THEIRS_BEFORE = "not started, the card is the user's (python.exe (pid 7) at 90% of a GPU engine)"
THEIRS_DURING = ("k0.more: stopped (other programs hold 4,000 MB of the card's memory (the most: game.exe (pid 8) "
                 "3,900 MB)) (k0.more.log)")
REFUSED = "not started: the run is not stopped, or a check is on the card: pid 7: python scripts/match_local.py"
ITS_FAULT = ("2026-12-19 11:20:00 the extended order test (k0nosdma, out x) ended in a fault: exit status 3221225477, "
             "display resets 0, display driver starts 0")
INCOMPLETE = {"verdict": "INCOMPLETE", "problems": ["k0 more: ran under {'PAL_DISABLE_SDMA': '1'}, not {}"],
              "began": 1.0, "ended": 2.0, "display_drivers_began": H.DRIVERS, "display_drivers": H.DRIVERS}
FAIL_P4 = ended("FAIL", held={"P1": True, "P2": True, "P3": True, "P4": False})


@pytest.mark.parametrize("order, code, word", [
    (ORDER_READ, 0, "PASS"),
    (ended("NOT INFORMATIVE"), 0, "NOT INFORMATIVE"),
    (ended("FAIL"), 0, "FAIL"),
    # Its exit 1 with INCOMPLETE: the rule could not be read on what ran, an ordinary end with no verdict.
    ({**ORDER_READ, "verdict": INCOMPLETE, "rc": 1}, 3, "INCOMPLETE"),
    # Its exit 2 for the user's programs, before its programs or during them: an ordinary stop.
    ({"rc": 2, "print": THEIRS_BEFORE}, 2, "STOPPED"),
    ({"rc": 2, "marks": True, "print": THEIRS_DURING}, 2, "STOPPED"),
    # Its other exits 2: a refusal, or a program that could not run (its exit 3).
    ({"rc": 2, "print": REFUSED}, 3, "NOT RUN"),
    ({"rc": 2, "marks": True, "print": "k0nosdma.more: not run (k0nosdma.more.log)"}, 3, "NOT RUN"),
])
def test_each_ordinary_end_of_the_order_test(tmp_path, windows, order, code, word):
    a, part = pause(tmp_path, windows, order=order)
    assert R.Pause(a, part).run() == code
    p = results(a)["parts"]["order"]
    assert p["verdict"] == word and seen(a) is not None
    for name in (checks.NOT_ORDINARY, checks.FAULT, checks.OPEN):
        assert not (a.out / name).exists(), name
    assert not (a.run / checks.LEG_OPEN).exists() and not (a.run / checks.LAUNCH_WAIT).exists()
    assert (a.out / checks.CARD_DONE).is_file() and checks.relaunch_check(a.out, a.run) == []
    summary = (a.out / "summary.txt").read_text()
    assert f"order (exp/no-drain-mode at 51280120, rc={order['rc']}" in summary
    assert ("the copies under k0nosdma" in summary) == (word in e_readings.VERDICTS)


def test_a_fail_with_a_wrong_reading_in_the_runs_own_mode_is_not_ordinary(tmp_path, windows):
    """FAIL is a verdict (exit 0), and ends the mode; with P4 not held under
    k0c3 alone (the run's own mode) it is recorded as not ordinary, so
    LAUNCH_WAIT goes in before the teaching goes on: every leg then waits at
    each launch, k3, which read right."""
    a, part = pause(tmp_path, windows, order=FAIL_P4)
    assert R.Pause(a, part).run() == 0
    p = results(a)["parts"]["order"]
    assert p["verdict"] == "FAIL" and not p.get("no_mode_read_right")
    assert "k0c3, the run's own mode, and none under k3" in (a.out / checks.NOT_ORDINARY).read_text()
    assert "with an end not read as ordinary" in (a.out / checks.ENDED).read_text()
    assert "LAUNCH_WAIT before the teaching goes on" in e_readings.next_step(p)
    assert any("NOT_ORDINARY in" in b for b in checks.relaunch_check(a.out, a.run))
    (a.run / checks.LAUNCH_WAIT).write_text("pause E: k0c3 read wrong\n")
    assert checks.relaunch_check(a.out, a.run) == []


K3_WRONG = {"k3 order_test": {}, "k3 more": {"late:copy:x": 1}, "k0c3 order_test": {}, "k0c3 more": {}}


@pytest.mark.parametrize("p4_wrong", [K3_WRONG, {**K3_WRONG, "k0c3 more": {"late:copy:x": 2}}, None])
def test_a_fail_with_a_wrong_reading_under_k3_holds_the_relaunch_for_the_run_session(tmp_path, windows, p4_wrong):
    """P4 not held under k3, every launch waited for (with k0c3 wrong or
    not), or readings that do not say k0c3 alone: no mode has read right,
    and LAUNCH_WAIT's relaunch would run in k3. The verdict stands (FAIL,
    exit 0), not ordinary, and --check-relaunch holds the relaunch whatever
    the run's folder holds: the run session decides."""
    order = ended("FAIL", held={"P1": True, "P2": True, "P3": True, "P4": False})
    order["verdict"] = {**order["verdict"], "P4_wrong": p4_wrong}
    a, part = pause(tmp_path, windows, order=order)
    assert R.Pause(a, part).run() == 0
    p = results(a)["parts"]["order"]
    assert p["verdict"] == "FAIL" and p["no_mode_read_right"] is True
    marks = (a.out / checks.NOT_ORDINARY).read_text()
    assert e_readings.HOLD + ("the order test read wrong under k3" if p4_wrong else "the order test's verdict.json "
                              "says P4 did not hold") in marks and e_readings.HOLD_TAIL in marks
    assert "relaunch nothing until the run session decides" in e_readings.next_step(p)
    assert e_readings.HOLD in (a.out / checks.ENDED).read_text()
    for standing in (None, "pause E: k3 read wrong\n"):
        if standing:
            (a.run / checks.LAUNCH_WAIT).write_text(standing)
        blockers = checks.relaunch_check(a.out, a.run)
        assert any(b.startswith(e_readings.HOLD) and "the run session's to decide" in b
                   for b in blockers), (standing, blockers)


record = H.p4_record                               # a record as order_test.py or order_test_more.py writes one
K3_READ_WRONG = {"k3.json": record(program="order_test"), "k3.more.json": record(wrong=3)}
K0C3_ALONE = {"k3.json": record(program="order_test"), "k3.more.json": record(),
              "k0c3.json": record("k0c3", "order_test", event=2)}
K3_UNREAD = {"k3.json": record(program="order_test"), "k3.more.json": '{"cases": {"x": {"trials": 20, '}
THEIRS_K0NOSDMA = "k0nosdma: stopped (python.exe (pid 7) at 90% of a GPU engine) (k0nosdma.log)"
# Ends of the order test after k3's and k0c3's programs wrote their records, none with a verdict that reads P4: the
# user's programs, a program that could not run, INCOMPLETE, its own fault, the runner's cut, ABORT.
ENDS = {"stopped": ({"rc": 2, "marks": True, "print": THEIRS_K0NOSDMA}, 2, "STOPPED"),
        "not run": ({"rc": 2, "marks": True, "print": "k0nosdma.more: not run (k0nosdma.more.log)"}, 3, "NOT RUN"),
        "incomplete": ({**ORDER_READ, "verdict": INCOMPLETE, "rc": 1}, 3, "INCOMPLETE"),
        "its fault": ({"marks": True, "rc": 5, "fault": ITS_FAULT, "print": "FAULT: k0nosdma"}, 5, "FAULT"),
        "cut": ({**ORDER_READ, "sleep": 60}, 5, "FAULT"),
        "abort": ({"marks": True, "touch": ["ABORT"], "sleep": 60}, 2, "STOPPED")}


@pytest.mark.parametrize("end", list(ENDS))
@pytest.mark.parametrize("records", ["k3 wrong", "unread"])
def test_a_reading_wrong_under_k3_holds_the_relaunch_on_every_end(tmp_path, windows, end, records):
    """P4's records are read whatever ended the order test (README.md,
    "P4's records, on every end"): a record of k3 that read wrong, or one
    that stands but cannot be read, holds the relaunch for the run session
    on a stop, a refusal, INCOMPLETE, a fault or a cut as on a FAIL, the
    end's own exit kept, LAUNCH_WAIT written or not."""
    order, code, word = ENDS[end]
    order = {**order, "logs": {**order.get("logs", {}), **(K3_READ_WRONG if records == "k3 wrong" else K3_UNREAD)},
             "labels": H.RAN}
    a, part = pause(tmp_path, windows, order=order)
    assert R.Pause(a, dataclasses.replace(part, bound_min=0.02) if end == "cut" else part).run() == code
    p = results(a)["parts"]["order"]
    assert p["verdict"] == word and p["no_mode_read_right"] is True and p["p4_records"]["no_mode_read_right"]
    says = ("the order test read wrong under k3" if records == "k3 wrong" else
            "a record of the order test under k3 or k0c3 stands but could not be read (k3 more: k3.more.json")
    marks = (a.out / checks.NOT_ORDINARY).read_text()
    assert e_readings.HOLD + says in marks and e_readings.HOLD_TAIL in marks
    assert e_readings.HOLD in (a.out / checks.ENDED).read_text()
    summary = (a.out / "summary.txt").read_text()
    assert "P4's records show no mode reading right" in summary and "relaunch nothing until the run session" in summary
    if not (a.run / checks.LAUNCH_WAIT).is_file():
        (a.run / checks.LAUNCH_WAIT).write_text("pause E: an end not read as ordinary\n")
    holds = [b for b in checks.relaunch_check(a.out, a.run) if b.startswith(e_readings.HOLD)]
    assert len(holds) == 1 and says in holds[0], holds


@pytest.mark.parametrize("end", list(ENDS))
def test_a_reading_wrong_under_k0c3_alone_asks_for_launch_wait_on_every_end(tmp_path, windows, end):
    """k0c3 (the run's own mode) read wrong and k3 right (its records read
    nothing wrong and pass order_verdict.py's checks, labels.json's
    included), on an end with no verdict that reads P4: not ordinary,
    LAUNCH_WAIT before the teaching goes on, no hold; --check-relaunch asks
    for it until it stands."""
    order, code, word = ENDS[end]
    order = {**order, "logs": {**order.get("logs", {}), **K0C3_ALONE}, "labels": H.RAN}
    a, part = pause(tmp_path, windows, order=order)
    assert R.Pause(a, dataclasses.replace(part, bound_min=0.02) if end == "cut" else part).run() == code
    p = results(a)["parts"]["order"]
    assert p["verdict"] == word and not p.get("no_mode_read_right") and p["p4_records"]["launch_wait"] is True
    assert "k0c3, the run's own mode, and none under k3" in (a.out / checks.NOT_ORDINARY).read_text()
    assert "LAUNCH_WAIT before the teaching goes on" in e_readings.next_step(p)
    assert e_readings.HOLD not in (a.out / checks.ENDED).read_text()
    blockers = checks.relaunch_check(a.out, a.run)
    if (a.run / checks.LAUNCH_WAIT).is_file():      # its own fault appended its text there
        assert blockers == []
        return
    assert any("k0c3, the run's own mode" in b and "Write LAUNCH_WAIT" in b for b in blockers), blockers
    (a.run / checks.LAUNCH_WAIT).write_text("pause E: k0c3 read wrong\n")
    assert checks.relaunch_check(a.out, a.run) == []


# order_test.py's records as they were on the card on 2026-12-16 (training/metrics/wait_cause_20261216/order_test):
# k0 read its late temporary copy wrong 109 times, the other settings nothing.
RECORDED = H.ROOT / "training" / "metrics" / "wait_cause_20261216" / "order_test"


RAN = json.dumps(H.RAN)                            # labels.json once k3's and k0c3's programs ended ordinarily
K3_RAN = {"k3.json": "k3", "k3.more.json": record(), "labels.json": RAN}
K0C3_WRONG = {"k0c3.json": "k0"}                   # k0's record of 2026-12-16 standing for k0c3's, read wrong


def ran(label: str, program: str, **run) -> str:
    """labels.json once k3's and k0c3's programs ended, `label` `program`'s run changed by `run`."""
    runs = json.loads(RAN)
    runs[label][program].update(run)
    return json.dumps(runs)


@pytest.mark.parametrize("files, verdict_json, hold, launch_wait", [
    ({}, None, False, False),                                       # nothing recorded: nothing read
    (K3_RAN, None, False, False),
    ({**K3_RAN, **K0C3_WRONG}, None, False, True),
    ({**K3_RAN, "k0c3.more.json": record("k0c3", event=1)}, None, False, True),
    # k0c3 wrong, and k3's records not shown right as order_verdict.py checks a record (its lines 101 to 116): no
    # labels.json, a run of k3's not ended 0 or with a display reset or a driver start, a record under another
    # setting, one that counts a display reset, order_test_more.py's not every case.
    ({**K3_RAN, **K0C3_WRONG, "labels.json": None}, None, True, False),
    ({**K3_RAN, **K0C3_WRONG, "labels.json": ran("k3", "more", exit=1)}, None, True, False),
    ({**K3_RAN, **K0C3_WRONG, "labels.json": ran("k3", "order_test", resets=1)}, None, True, False),
    ({**K3_RAN, **K0C3_WRONG, "labels.json": ran("k3", "more", starts=1)}, None, True, False),
    ({**K3_RAN, **K0C3_WRONG, "labels.json": json.dumps({"k0c3": H.RAN["k0c3"]})}, None, True, False),
    ({**K3_RAN, **K0C3_WRONG, "labels.json": "{trunc"}, None, True, False),
    ({**K3_RAN, **K0C3_WRONG, "k3.more.json": record("k0c3")}, None, True, False),
    ({**K3_RAN, **K0C3_WRONG, "k3.more.json": record(settings={"AMD_SERIALIZE_KERNEL": "3",
                                                                "PAL_DISABLE_SDMA": "1"})}, None, True, False),
    ({**K3_RAN, **K0C3_WRONG, "k3.json": record(program="order_test", display_resets=1)}, None, True, False),
    ({**K3_RAN, **K0C3_WRONG, "k3.more.json": record(cases_run=["fill", "copy"])}, None, True, False),
    ({**K3_RAN, **K0C3_WRONG, "k3.more.json": record(settings=[])}, None, True, False),
    # The same records with k0c3 right: nothing read wrong, so nothing asked.
    ({**K3_RAN, "k3.more.json": record("k0c3"), "labels.json": None}, None, False, False),
    ({"k3.json": "k0"}, None, True, False),                         # k3 wrong, whatever else
    ({"k3.json": "k0", "k3.more.json": record(), "k0c3.json": "k0"}, None, True, False),
    ({"k3.json": "k3", "k0c3.json": "k0"}, None, True, False),      # k0c3 wrong, k3's more not recorded
    ({"k3.json": "k3", "k3.more.json": "[]"}, None, True, False),   # a record that cannot be read
    ({"k3.json": "k3", "k3.more.json": '{"cases": {"x": {"trials": 1}}}'}, None, True, False),
    ({}, "{trunc", True, False),                                    # verdict.json that cannot be read
    ({}, json.dumps({"verdict": "FAIL", "held": {"P4": False}, "P4_wrong": None}), True, False),
    ({}, json.dumps(verdict("FAIL", held={"P1": True, "P2": True, "P3": True, "P4": False})), False, True),
    ({}, json.dumps(verdict("PASS")), False, False),
    ({}, json.dumps(INCOMPLETE), False, False),
])
def test_p4s_ruling_on_what_was_recorded(tmp_path, files, verdict_json, hold, launch_wait):
    """e_readings.p4_ruling on records as order_test.py and
    order_test_more.py write them (two of them read on the card on
    2026-12-16), on labels.json and on verdict.json: the hold, LAUNCH_WAIT,
    or neither. k0c3 read wrong asks for LAUNCH_WAIT only when k3's two
    records read nothing wrong and pass order_verdict.py's checks of a
    record (or verdict.json's P4 gives them); else it holds, saying why."""
    d = tmp_path / "order"
    d.mkdir()
    for name, body in files.items():
        if body is not None:                        # None: the file does not stand
            (d / name).write_text((RECORDED / f"{body}.json").read_text() if body in ("k0", "k3") else body)
    if verdict_json is not None:
        (d / "verdict.json").write_text(verdict_json)
    r = e_readings.p4_ruling(d)
    assert (r["no_mode_read_right"], r["launch_wait"]) == (hold, launch_wait), r
    assert (r["why"] or "").startswith(e_readings.HOLD) == hold and (r["why"] is None) == (not hold and not launch_wait)
    assert (r["cause"] is None) == (r["why"] is None) and (r["cause"] or "") in (r["why"] or "")
    if "k0" in files.values():
        assert {"late:temporary:marker:torch:1 KiB and over": 109} in r["wrong"].values()
    if launch_wait:
        assert r["k3_not_shown_right"] == [], r
    if hold and r["cause"].startswith("the order test read wrong under k0c3"):
        assert r["k3_not_shown_right"] and "k3's two readings are not both shown to read right" in r["why"], r
        assert r["k3_not_shown_right"][0] in r["why"]


@pytest.mark.parametrize("order, why, appended", [
    # Its own fault: its FAULT, the same text appended to the run's LAUNCH_WAIT, its marks removed.
    ({"marks": True, "rc": 5, "fault": ITS_FAULT, "print": "FAULT: k0nosdma ended exit status 3221225477"},
     "its text appended to the run's LAUNCH_WAIT", True),
    # Its exit 5 with no FAULT of its own: the session writes LAUNCH_WAIT.
    ({"marks": True, "rc": 5, "print": "FAULT: x"}, "the run's LAUNCH_WAIT does not hold its text", False),
    # Its OPEN left standing after an end of its own: it did not read its programs' end.
    ({**ORDER_READ, "leave": True}, "its OPEN stands after its end (exit 0)", False),
    ({"rc": 2, "marks": True, "leave": True, "print": THEIRS_DURING}, "its OPEN stands after its end (exit 2)", False),
    # Its own LEG_OPEN left in the run's folder, its OPEN removed: the same end seen from the run's side.
    ({**ORDER_READ, "leave_leg": True}, "its own LEG_OPEN stands in the run's folder after its end (exit 0)", False),
    # An end none of its own: exit 1 with no verdict.json (a traceback), a verdict against its exit, another exit.
    ({"rc": 1, "marks": True, "print": "Traceback (most recent call last):\nKeyError: 'cases'"},
     "with no verdict.json, none of its own ends", False),
    ({**ORDER_READ, "rc": 0, "verdict": verdict("FAIL")}, "with verdict 'FAIL', none of its own ends", False),
    ({**ORDER_READ, "rc": 1}, "with verdict 'PASS', none of its own ends", False),
    ({**ORDER_READ, "rc": 0, "verdict": INCOMPLETE}, "with verdict 'INCOMPLETE', none of its own ends", False),
    ({"rc": 3, "print": ""}, "it ended rc=3", False),
    # A status a process dies with: a crash.
    ({"crash": True, "marks": True, "print": ""}, "(a crash)", False),
])
def test_an_end_that_may_be_the_cards_is_a_fault(tmp_path, windows, order, why, appended):
    a, part = pause(tmp_path, windows, order=order)
    assert R.Pause(a, part).run() == 5
    fault = (a.out / checks.FAULT).read_text()
    assert why in fault, fault
    assert results(a)["parts"]["order"]["verdict"] == "FAULT"
    assert (a.out / checks.NOT_ORDINARY).is_file() and (a.out / checks.CARD_DONE).is_file()
    assert not (a.out / checks.OPEN).exists() and (a.out / checks.ENDED).read_text().startswith("5 FAULT")
    after = results(a)["parts"]["order"]["run_folder_after"]
    assert after["not_ordinary"] == [] and bool(after["launch_wait_is_its_fault"]) == appended
    if appended:                                    # its LAUNCH_WAIT stands: the relaunch, serialized, is the run's
        assert ITS_FAULT in fault and (a.run / checks.LAUNCH_WAIT).read_text().strip() == ITS_FAULT
        assert checks.relaunch_check(a.out, a.run) == []
        assert any("LAUNCH_WAIT stands" in n and "the run session's" in n for n in checks.run_folder_notes(a.out, a.run))
        assert "LAUNCH_WAIT stands in" in (a.out / "summary.txt").read_text()
        return
    blockers = checks.relaunch_check(a.out, a.run)
    assert blockers and all("LAUNCH_WAIT" in b for b in blockers)
    (a.run / checks.LAUNCH_WAIT).write_text("pause E: the order test faulted\n")
    assert checks.relaunch_check(a.out, a.run) == []


def test_abort_after_its_own_fault_is_its_fault(tmp_path, windows):
    """ABORT read after the order test wrote its FAULT and before it
    exited: the runner kills it, and reads its FAULT as the fault it is,
    not as a stop."""
    order = {"marks": True, "fault": ITS_FAULT, "fault_early": True, "touch": ["ABORT"], "sleep": 60}
    a, part = pause(tmp_path, windows, order=order)
    assert R.Pause(a, part).run() == 5
    fault = (a.out / checks.FAULT).read_text()
    assert "stopped by the runner (an ABORT file) after its own FAULT" in fault and "exit status 3221225477" in fault
    assert results(a)["parts"]["order"]["verdict"] == "FAULT" and (a.out / checks.NOT_ORDINARY).is_file()


OTHER_LEG = "2026-12-19 11:01:00\nleg 6, steps 5,001 to 6,000 (scripts/teach_legs_local.py)\n"


@pytest.mark.parametrize("files, says", [
    ({"LEG_OPEN": OTHER_LEG}, "a LEG_OPEN that is not the order test's stands"),
    ({"LAUNCH_WAIT": "a fault of another tool\n"}, "was written while the pause ran, and not as the order test's FAULT"),
    ({"STOP": "departure 13, 2026-12-19: the move\n"}, "the run's STOP changed while the order test ran"),
])
def test_what_another_hand_changed_in_the_runs_folder_is_not_ordinary(tmp_path, windows, files, says):
    """The run's folder read as the order test began and after it: a
    LEG_OPEN not its own, LAUNCH_WAIT not its FAULT's, the STOP changed are
    each recorded as not ordinary (something of the run may have run beside
    the pause), the order test's verdict kept; nothing there is removed."""
    a, part = pause(tmp_path, windows, order={**ORDER_READ, "run_files": files})
    assert R.Pause(a, part).run() == 0
    p = results(a)["parts"]["order"]
    assert p["verdict"] == "PASS" and any(says in x for x in p["run_folder_after"]["not_ordinary"])
    assert says in (a.out / checks.NOT_ORDINARY).read_text()
    for name, body in files.items():
        assert (a.run / name).read_text() == body, name
    notes = checks.run_folder_notes(a.out, a.run)
    if "LAUNCH_WAIT" in files:                      # it stands: the relaunch is serialized, and its cause the run's
        assert checks.relaunch_check(a.out, a.run) == []
        assert any(n.startswith("note: LAUNCH_WAIT stands") for n in notes)
        return
    assert any("NOT_ORDINARY in" in b for b in checks.relaunch_check(a.out, a.run))
    if "LEG_OPEN" in files:
        assert any("not the order test's" in n and "will be serialized" in n for n in notes)


def test_a_stop_before_a_program_for_the_runs_folder_is_not_ordinary(tmp_path, windows):
    """Its exit 2 "stopped before <program>" (the run's STOP no longer the
    pause's, or its LEG_OPEN not its own): STOPPED, and not ordinary."""
    order = {"rc": 2, "marks": True, "run_files": {"STOP": "a STOP of the run's\n"},
             "print": "stopped before k0: the STOP file in run is not the pause's"}
    a, part = pause(tmp_path, windows, order=order)
    assert R.Pause(a, part).run() == 2
    assert results(a)["parts"]["order"]["verdict"] == "STOPPED"
    marks = (a.out / checks.NOT_ORDINARY).read_text()
    assert "stopped before a program because the run's folder changed" in marks and "STOP changed" in marks


@pytest.mark.parametrize("p, says", [
    ({"verdict": "PASS", "bar_for_pause_f": {"under_the_bar": True}}, "schedules pause F"),
    ({"verdict": "PASS", "bar_for_pause_f": {"under_the_bar": True}}, "here met"),
    ({"verdict": "PASS", "bar_for_pause_f": {"under_the_bar": False}}, "here not met"),
    ({"verdict": "NOT INFORMATIVE"}, "waits for a run that informs"),
    ({"verdict": "FAIL"}, "the copies-in-queue mode ends"),
    ({"verdict": "INCOMPLETE"}, "runs again in a later pause"),
    ({"verdict": "FAULT"}, "LAUNCH_WAIT"),
])
def test_what_the_session_does_with_each_verdict(p, says):
    """Note 3's own rule (its README, "The order test, extended") and the
    run session's bar for pause F (its rulings, (c))."""
    assert says in e_readings.next_step(p)


def test_the_summary_names_a_size_cut_and_each_sizes_warm_up():
    """Each size's warm-up copies beside its mean and slowest; a size the
    guard cut (a copy past 200 ms, the warm-up's included) named with that
    copy, not under the bar, and listed among the sizes the guard stopped."""
    cut = {**row(5.0), "first_to_card_ms": 7.5, "first_to_host_ms": 6.25, "cut": True, "skip_ms": 200.0,
           "over": {"way": "to_host", "copy": 3, "ms": 240.0}}
    p = {**verdict("PASS", big=cut), "verdict": "PASS"}
    p["bar_for_pause_f"] = {**p["bar_for_pause_f"], "under_the_bar": False, "cut": cut["over"]}
    lines = "\n".join(e_readings.result_lines("order", p))
    assert "(warm-up 7.50 and 6.25), cut at copy 3 to_host (240.00 ms)" in lines
    assert "k0nosdma 16 MiB (cut: a copy took 240.00 ms)" in lines and "past the warm-up; cut: " in lines
    assert "): not met (" in lines and not e_readings.bar_met(p)
    assert "(warm-up none and none)" in "\n".join(e_readings.result_lines("order", {**verdict("PASS"),
                                                                                     "verdict": "PASS"}))


def test_the_summary_names_a_size_not_timed_and_the_bar_not_met():
    """A 16 MiB copy not timed (order_test_more.py's guard) is not under
    the bar; a 16 MiB copy past 200 ms either way is not either."""
    skipped = {"skipped": True, "predicted_ms": 260.0, "from_bytes": 1 << 20, "from_ms": 16.3, "skip_ms": 200.0}
    p = {**verdict("PASS", big=skipped), "verdict": "PASS"}
    lines = "\n".join(e_readings.result_lines("order", p))
    assert "16 MiB not timed (260 ms predicted from 1 MiB, past 200 ms)" in lines
    assert "k0nosdma 16 MiB (260 ms predicted)" in lines and "): not met (" in lines
    slow = {**verdict("PASS", big=row(150.0)), "verdict": "PASS"}         # its slowest to the host 240 ms
    assert not e_readings.bar_met(slow) and e_readings.bar_met({**verdict("PASS"), "verdict": "PASS"})
    assert "): not met (slowest to the card 225.0 ms, to the host " in "\n".join(e_readings.result_lines("o", slow))


def warm(first_ms: float, slowest_ms: float = 0.5) -> dict:
    """A size timed, its warm-up copy to the card `first_ms`."""
    return {"first_to_card_ms": first_ms, "first_to_host_ms": 0.3, "to_card_ms": 0.4, "to_card_max_ms": slowest_ms,
            "to_host_ms": 0.4, "to_host_max_ms": 0.45}


def skipped(from_bytes: int, from_ms: float) -> dict:
    """order_test_more.py's row for a size the guard did not time (lines 426 and 427 at 51280120)."""
    return {"skipped": True, "predicted_ms": from_ms * (16 << 20) / from_bytes, "from_bytes": from_bytes,
            "from_ms": from_ms, "skip_ms": 200.0}


@pytest.mark.parametrize("rows, says", [
    # A 1 MiB warm-up over 12.5 ms: 16 MiB predicted past 200 ms from it, though its timed copies were fast.
    ({"65536": warm(0.2, 0.05), "1048576": warm(14.0), "16777216": skipped(1 << 20, 14.0)},
     "16 MiB not timed: a skip predicted from 1 MiB's warm-up copy (14.00 ms, past the 12.50 ms that scales to 200 ms "
     "at 16 MiB), no 16 MiB copy measured"),
    # A 64 KiB warm-up over 12.5 ms skips 1 MiB, and 16 MiB from it.
    ({"65536": warm(13.0, 0.05), "1048576": skipped(64 << 10, 13.0), "16777216": skipped(64 << 10, 13.0)},
     "a skip predicted from 64 KiB's warm-up copy (13.00 ms, past the 0.78 ms"),
    # The 1 MiB copies past the warm-up themselves slow: not the warm-up's.
    ({"65536": warm(0.2, 0.05), "1048576": warm(1.0, 13.0), "16777216": skipped(1 << 20, 13.0)},
     "a skip predicted from 1 MiB's slowest copy past its warm-up (13.00 ms"),
])
def test_the_summary_says_when_a_smaller_sizes_copy_skipped_the_16_mib_one(rows, says):
    """The warm-up kept apart holds for the 16 MiB size's own copies only:
    the guard predicts 16 MiB from the slowest copy of the size timed
    before it, that size's warm-up included (order_test_more.py, lines 425
    to 427 and 459 at 51280120), so a slow 1 MiB or 64 KiB warm-up leaves
    the bar unmet with no 16 MiB copy measured. The summary's bar line says
    which (e_readings.skip_cause)."""
    p = {**verdict("PASS"), "verdict": "PASS"}
    p["speed"] = {**p["speed"], "k0nosdma": rows}
    p["bar_for_pause_f"] = {"bytes": 16 << 20, "bar_ms": 200.0, "under_the_bar": False, "not_timed": rows["16777216"]}
    bar = next(x for x in e_readings.result_lines("order", p) if "the run session's bar for pause F" in x)
    assert "): not met (" in bar and says in bar, bar
    assert not e_readings.bar_met(p) and e_readings.skip_cause({**p, "speed": {"k0nosdma": {}}}) is None


def test_a_probe_that_does_not_read_right_ends_the_pause_before_the_order_test(tmp_path, windows):
    windows.probe_ok = False
    a, part = pause(tmp_path, windows)
    assert R.Pause(a, part).run() == 2
    assert (a.out / checks.ENDED).read_text().startswith("2 stopped: the card probe before the order test did not "
                                                          "read right")
    assert seen(a) is None and results(a)["parts"]["order"]["verdict"] == "NOT STARTED"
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
