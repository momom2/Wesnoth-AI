"""Pause C's runner (training/metrics/pause_c_20261219) on the CPU: how it
reads each part's end, with test_pause_c_20261219.py's harness (each check
replaced by a fake that does as it is told, the card probe and Windows'
readings stood in for): dq's ends by its exits, its result.json and its
logs (readings.read_dq), dq ended on sight of its tests skipped for want of
the card (readings.dq_sight), a HIP error's text in a check's log, and the
card probe's ends before the checks. Nothing runs on a card."""
from __future__ import annotations

import json
import time

import pytest

import test_pause_c_20261219 as H                  # the harness
from test_pause_c_20261219 import (DQ_BOUND, DQ_BOUNDS_REFUSED, DQ_LDS_SHORT, DQ_MODES, DQ_READ, DQ_REJECTED,
                                   DQ_THEIRS_START, DQ_THEIRS_TIMING, FP16_READ, LOCK_WAIT, RESET, SHORT, R, checks,
                                   pause, results, seen, sleeper, watch)
from scripts.local_machine import kill_tree


@pytest.fixture
def windows(monkeypatch):
    """test_pause_c_20261219.py's `windows`: the checks before the pause
    passed, Windows' readings, the process list and the card probe stood
    in for."""
    return H.stand_in_windows(H.stand_in_machine(monkeypatch), monkeypatch)


@pytest.mark.parametrize("error", ["E   RuntimeError: HIP error: an illegal memory access was encountered",
                                   # wesnoth_ai/hip_kernels.py's check_hip, which the project's kernels launch through
                                   "E   RuntimeError: hipModuleLaunchKernel returned hipError 719"])
def test_a_hip_error_in_a_checks_log_is_a_fault(tmp_path, windows, error):
    """The dq check's own rule: a failed test whose log names a HIP error is
    handled as its exit 5."""
    dq = {**DQ_REJECTED, "logs": {"tests.log": f"F\n{error}\n1 failed, 42 passed in 20.12s\n"}}
    a, parts = pause(tmp_path, windows, dq=dq)
    assert R.Pause(a, parts).run() == 5
    assert "tests.log names a HIP error" in (a.out / checks.FAULT).read_text()
    assert seen(a, "fp16") is None


def test_dq_naming_an_occupancy_it_could_not_read_is_no_fault():
    """dq_bins.py writes "hipError <n>" in card.log for a resident-blocks
    query that failed: no fault, so not FAULT_TEXT's."""
    assert not watch.FAULT_TEXT.search('{"old": {"d64": {"resident_blocks": "hipError 98"}}}')
    assert watch.FAULT_TEXT.search("RuntimeError: hipModuleLaunchKernel returned hipError 719")


# The kernels' tests skipped without the card: dq's first condition was not read there.
CARD_SKIPPED = {"tests.log": "SKIPPED [12] tests/test_hip_kernels.py:92: needs a ROCm GPU the HIP kernel serves\n"
                             "31 passed, 12 skipped in 3.10s\n"}


@pytest.mark.parametrize("dq, fp16_rc, code, verdicts, not_ordinary", [
    (DQ_REJECTED, 0, 0, ("DO NOT ADOPT", "OPEN"), False),    # the kernels' tests failed: its rejection
    (DQ_BOUND, 0, 3, ("NO VERDICT", "OPEN"), False),         # its launch bound, by its own line: not a fault
    # Its tests skipped for want of the card, whatever its decision: the kernels' library caught an error there.
    ({**DQ_READ, "logs": CARD_SKIPPED}, 0, 3, ("NOT READ", "NOT STARTED"), True),
    ({**DQ_READ, "logs": CARD_SKIPPED, "result": {**DQ_READ["result"], "adopt_new": False}}, 0, 3,
     ("NOT READ", "NOT STARTED"), True),
    ({**DQ_BOUND, "logs": {**DQ_BOUND["logs"], **CARD_SKIPPED}}, 0, 3, ("NOT READ", "NOT STARTED"), True),
    # Its refusals before a launch: no verdict, an ordinary end, and fp16 runs.
    (DQ_BOUNDS_REFUSED, 0, 3, ("NOT RUN", "OPEN"), False),
    (DQ_LDS_SHORT, 0, 3, ("NOT RUN", "OPEN"), False),
    (DQ_MODES, 0, 3, ("NOT RUN", "OPEN"), False),
    # An end it did not read itself: recorded, and nothing more on the card.
    ({**DQ_READ, "rc": 1}, 0, 3, ("NOT READ", "NOT STARTED"), True),
    # Its exit 4 with its tests ended 2 (pytest's for a collection error, or interrupted): not their failure.
    ({**DQ_REJECTED, "result": {"tests": {"rc": 2}}, "logs": {"tests.log": "1 error in 4.20s\n"}}, 0, 3,
     ("NOT READ", "NOT STARTED"), True),
    # The same of fp16: recorded too, since every part on the card holds OPEN.
    (DQ_READ, 1, 3, ("ADOPT", "NOT READ"), True),
])
def test_each_end_of_a_check(tmp_path, windows, dq, fp16_rc, code, verdicts, not_ordinary):
    a, parts = pause(tmp_path, windows, dq=dq, fp16={**FP16_READ, "rc": fp16_rc})
    assert R.Pause(a, parts).run() == code
    r = results(a)
    assert (r["parts"]["dq"]["verdict"], r["parts"]["fp16"]["verdict"]) == verdicts
    assert (seen(a, "fp16") is not None) == (verdicts[1] != "NOT STARTED")
    assert (a.out / checks.NOT_ORDINARY).exists() == not_ordinary
    assert bool(checks.relaunch_check(a.out, a.run)) == not_ordinary
    assert not (a.out / checks.FAULT).exists() and (a.out / checks.CARD_DONE).is_file()


# The kernels' tests all skipped for want of the card, as pytest -rfEs reports them as it ends.
ALL_SKIPPED = ("sss\nSKIPPED [20] tests\\test_hip_kernels.py:68: needs a ROCm GPU the HIP kernel serves\n"
               "SKIPPED [23] tests\\test_hip_distance.py:109: needs a ROCm GPU the HIP kernel serves\n"
               "43 skipped in 3.10s\n")


@pytest.mark.parametrize("gained, why", [
    (ALL_SKIPPED, "needs a ROCm GPU the HIP kernel serves"),
    ("SKIPPED [1] tests/test_hip_kernels.py:165: the digests are of gfx1032's code\n", "gfx1032"),
    ("SKIPPED [2] tests/test_hip_kernels.py:337: this torch's CPU autocast does not cast matmul to fp16\n", None),
    ("hip varlen attention unavailable: needs a ROCm GPU the HIP kernel serves\n", None),     # not pytest's report
    ("43 passed in 20.12s\n", None),
])
def test_dq_sight_reads_only_the_tests_skipped_for_want_of_the_card(gained, why):
    got = R.dq_sight(gained)
    assert (got is None) if why is None else (why in got and got.startswith("the kernels' tests skipped")), got


@pytest.mark.parametrize("timing_started", [False, True])
def test_dq_is_ended_on_sight_of_its_tests_skipped_for_want_of_the_card(tmp_path, windows, timing_started):
    """Tests that all skip end 0, and dq_bins.py at 79c2da0e then goes on to
    its timing on the card, after an error the kernels' library may have
    caught there and kept out of tests.log. The runner reads the skips in
    what tests.log gained and ends dq at once (the fake sleeps where the
    timing would run, its result.json an adoption): NOT READ, NOT_ORDINARY
    and nothing more on the card. Whether the timing's process had been
    started is recorded: dq's run_tool writes card.log's first line before
    it starts that process."""
    logs = {"tests.log": ALL_SKIPPED, **({"card.log": "==== 2026-12-19 10:05:00 dq_bins.py card --worker\n"}
                                         if timing_started else {})}
    a, parts = pause(tmp_path, windows, dq={**DQ_READ, "logs": logs, "sleep": 60})
    t0 = time.monotonic()
    assert R.Pause(a, parts).run() == 3
    assert time.monotonic() - t0 < 20
    r = results(a)
    p = r["parts"]["dq"]
    assert p["verdict"] == "NOT READ" and p["timing_started"] == timing_started
    assert p["ended_on_sight"].startswith("the kernels' tests skipped for want of the card")
    assert ("after its timing's process had been started" if timing_started else
            "before its timing's process was started") in p["why"]
    assert r["parts"]["fp16"]["verdict"] == "NOT STARTED" and seen(a, "fp16") is None
    assert (a.out / checks.NOT_ORDINARY).is_file() and not (a.out / checks.FAULT).exists()
    assert (a.out / checks.CARD_DONE).is_file() and checks.relaunch_check(a.out, a.run)


def test_a_refusal_on_the_card_is_recorded_with_its_reason(tmp_path, windows):
    a, parts = pause(tmp_path, windows, dq=DQ_LDS_SHORT)
    assert R.Pause(a, parts).run() == 3
    p = results(a)["parts"]["dq"]
    assert p["refused"] == {"guard_timing": SHORT} and p["why"] == f"{SHORT} (the timing; card.log)"


@pytest.mark.parametrize("dq", [DQ_THEIRS_TIMING, DQ_THEIRS_START])
def test_dq_stopped_for_the_users_programs_ends_the_pause(tmp_path, windows, dq):
    """dq_bins.py's exit 2 when the user's programs take the card: an
    ordinary end, and fp16 does not start."""
    a, parts = pause(tmp_path, windows, dq=dq)
    assert R.Pause(a, parts).run() == 2
    r = results(a)
    assert r["parts"]["dq"]["verdict"] == "STOPPED" and "the card is the user's" in r["parts"]["dq"]["why"]
    assert r["parts"]["fp16"]["verdict"] == "NOT STARTED" and seen(a, "fp16") is None
    assert not (a.out / checks.NOT_ORDINARY).exists() and not (a.out / checks.FAULT).exists()
    assert (a.out / checks.CARD_DONE).is_file() and checks.relaunch_check(a.out, a.run) == []


@pytest.mark.parametrize("dq, why", [
    # A test process that died (0xC0000409, a fast fail), or ended with abort()'s 3, which pytest's internal
    # error shares: a crash, whatever its log lost with pytest's capture.
    ({**DQ_REJECTED, "result": {"tests": {"rc": 3221226505}}, "logs": {"tests.log": ""}}, "a crash's"),
    ({**DQ_REJECTED, "result": {"tests": {"rc": 3}}, "logs": {"tests.log": ""}}, "a crash's"),
    # Its timing's worker ended 3 with no line of the launch bound: abort()'s status, not the bound.
    ({**DQ_BOUND, "logs": {"card.log": "64x16 {}\n"}}, "no line of its launch bound"),
    # The tests cut at --cut-min without waiting for the lock: they take about 20 s.
    ({"rc": 4, "result": {"tests": {"rc": 124}}, "logs": {"tests.log": ""}}, "no wait for the machine's pytest lock"),
])
def test_an_end_of_dq_that_may_be_the_cards_is_a_fault(tmp_path, windows, dq, why):
    a, parts = pause(tmp_path, windows, dq=dq)
    assert R.Pause(a, parts).run() == 5
    assert why in (a.out / checks.FAULT).read_text()
    assert results(a)["parts"]["dq"]["verdict"] == "FAULT" and seen(a, "fp16") is None
    assert (a.out / checks.NOT_ORDINARY).is_file() and (a.out / checks.CARD_DONE).is_file()


@pytest.mark.parametrize("ran, printed", [(False, ""), (True, ""), (False, "..")])
@pytest.mark.parametrize("beside", [None, "refused"])
def test_the_dq_tests_cut_waiting_for_the_pytest_lock(tmp_path, windows, monkeypatch, ran, printed, beside):
    """dq_bins.py's exit 4 takes any status of its tests' but 0; its exit 2
    carries them too beside a refusal. Cut at --cut-min (124) once their
    pytest ran (the runner's poll saw it, or it printed after the lock's
    line), the cut may be a hang on the card: a fault. Cut while they
    waited for the machine's lock, with no sight and no output of their
    pytest, they may have taken the lock in the last seconds: an end not
    read as ordinary, and nothing more runs on the card."""
    monkeypatch.setattr(R, "pytest_running", lambda: ran)
    dq = {"rc": 4, "sleep": 1, "result": {"ended": "the kernels' tests ended rc=124", "tests": {"rc": 124}},
          "logs": {"tests.log": LOCK_WAIT + printed}}
    if beside:
        dq = {**dq, "rc": 2, "logs": {**dq["logs"], "guard_tests/refused.json": json.dumps({"why": "not run: q"})}}
    a, parts = pause(tmp_path, windows, dq=dq)
    fault = ran or bool(printed)
    assert R.Pause(a, parts).run() == (5 if fault else 3)
    p = results(a)["parts"]["dq"]
    assert p["verdict"] == ("FAULT" if fault else "NOT READ")
    assert ("may have hung" if fault else "cannot be told apart") in p["why"]
    assert bool(p.get("tests_pytest_seen")) == ran
    assert (a.out / checks.NOT_ORDINARY).exists() and seen(a, "fp16") is None


@pytest.mark.parametrize("timing, verdict, code", [
    ({"rc": 3221225477, "refused": SHORT}, "FAULT", 5),             # a crash beside the refusal (0xC0000005)
    ({"rc": 124, "refused": SHORT}, "FAULT", 5),                    # the timing cut beside it: it may have hung
    ({"rc": 1, "refused": SHORT}, "NOT READ", 3),                   # an error it did not catch: none of its ends
    ({"rc": 2, "refused": SHORT}, "NOT RUN", 3),                    # its own refusal's status
])
def test_what_dqs_exit_2_carries_beside_a_refusal(tmp_path, windows, timing, verdict, code):
    """dq_bins.py gives 2 whenever a guard's refused.json stands, before it
    reads the part's status: a crash or a cut beside a refusal is a fault,
    a status none of a refusal's is not read as ordinary."""
    dq = {**DQ_LDS_SHORT, "result": {**DQ_LDS_SHORT["result"], "timing": {"display_resets": 0, **timing}}}
    a, parts = pause(tmp_path, windows, dq=dq)
    assert R.Pause(a, parts).run() == code
    r = results(a)
    assert r["parts"]["dq"]["verdict"] == verdict
    assert (seen(a, "fp16") is not None) == (verdict == "NOT RUN")
    assert (a.out / checks.NOT_ORDINARY).exists() == (verdict != "NOT RUN")
    assert (a.out / checks.FAULT).exists() == (verdict == "FAULT")


def test_a_probe_that_does_not_read_right_ends_the_pause_before_any_check(tmp_path, windows):
    windows.probe_ok = False
    a, parts = pause(tmp_path, windows)
    assert R.Pause(a, parts).run() == 2
    ended = (a.out / checks.ENDED).read_text()
    assert ended.startswith("2 stopped: the card probe before the checks did not read right")
    assert "the card did not compute, or the probe is broken" in ended
    assert seen(a, "dq") is None and seen(a, "fp16") is None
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
    """The probe is a part on the card: a display reset since the pause
    began, its process cut at its timeout, a HIP error in its log or a
    crash's status ends the pause as a fault, not as a stop."""
    windows.probe_ok = False
    a, parts = pause(tmp_path, windows)
    if end.pop("reset", False):
        (a.out / RESET).write_text("x")
    windows.probe_end = end
    assert R.Pause(a, parts).run() == 5
    assert why in (a.out / checks.FAULT).read_text() and (a.out / checks.NOT_ORDINARY).is_file()
    assert seen(a, "dq") is None and (a.out / checks.ENDED).read_text().startswith("5 FAULT")


def test_a_probe_process_that_would_not_end_leaves_no_card_done(tmp_path, windows):
    """A process of the probe still alive after its kill may hold the card:
    a fault, and CARD_DONE is not written."""
    stuck = sleeper()
    try:
        windows.probe_ok = False
        windows.probe_end = {"rc": None, "survivors": [stuck.pid],
                             "why": f"did not finish in 120 s, and its processes [{stuck.pid}] could not be ended"}
        a, parts = pause(tmp_path, windows)
        assert R.Pause(a, parts).run() == 5
        assert "could not be ended" in (a.out / checks.FAULT).read_text()
        assert "no CARD_DONE" in (a.out / checks.FAULT).read_text() and not (a.out / checks.CARD_DONE).exists()
        assert results(a)["alive_at_the_end"][0].startswith(f"pid {stuck.pid}:")
    finally:
        kill_tree(stuck, grace_s=2.0)
