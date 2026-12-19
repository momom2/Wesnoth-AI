"""Pause E's relaunch check (e_checks.relaunch_status, run_pause_e.py
--check-relaunch) and its process lists on the CPU: --check-relaunch's
exits 0, 4 and 6, the order test's own OPEN, FAULT and LEG_OPEN and the
runner's own end read there, P4's records read there with or without
results.json (the hold, and LAUNCH_WAIT for k0c3 alone), its lines on
LEG_OPEN and LAUNCH_WAIT in the
run's folder (said, never removed), the STOP check, the processes of the
pause and of the run matched with real processes, and what pause E takes
from pause C's and D's checks unchanged. Nothing runs on a card."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.metrics.pause_c_20261219 import checks as C  # noqa: E402
from training.metrics.pause_d_20261219 import d_checks as D  # noqa: E402
from training.metrics.pause_e_20261219 import e_checks as checks  # noqa: E402
from training.metrics.pause_e_20261219 import e_readings  # noqa: E402
from training.metrics.pause_e_20261219 import run_pause_e as R  # noqa: E402
from test_pause_e_20261219 import RAN, RUNTIME, environ_kept, p4_record  # noqa: E402, F401 (autouse: the environment given back)


@pytest.fixture
def relaunch(tmp_path, monkeypatch):
    """--check-relaunch with the probe stood in for (it reads right unless
    `s.ok` is False; `s.probes` counts its runs), the process list
    (`s.alive`, matched by the names asked) and the card's counters
    (`s.theirs`, card_theirs)."""
    s = SimpleNamespace(ok=True, alive=[], probes=0, out=tmp_path / "out", run=tmp_path / "run", theirs=None)
    s.out.mkdir()
    s.run.mkdir()

    def probe(python, log, device="cuda", timeout_s=checks.PROBE_TIMEOUT_S, script=checks.PROBE):
        s.probes += 1
        s.env = C.probe_env()                      # the environment the probe would be started with
        return {"ok": s.ok, "rc": 0 if s.ok else None, "seconds": 0.1, "reading": {}, "log": str(log),
                "why": None if s.ok else f"did not finish in {timeout_s:g} s: its process tree was killed"}

    monkeypatch.setattr(checks, "run_probe", probe)
    monkeypatch.setattr(checks, "tools_alive",
                        lambda names=checks.RUN_TOOLS: [x for x in s.alive if any(t in x for t in names)])

    def theirs(timeout_s=checks.COUNTERS_TIMEOUT_S):
        if isinstance(s.theirs, Exception):
            raise s.theirs
        return s.theirs

    monkeypatch.setattr(checks, "card_theirs", theirs)
    return s


def check(s, capsys):
    code = R.main(["--check-relaunch", "--out", str(s.out), "--run", str(s.run)])
    return code, capsys.readouterr().out


def own_leg(s) -> str:
    """The order test's LEG_OPEN for the pause's folder, as check_marks.open_marks writes it."""
    return (f"2026-12-19 11:00:00\nthe extended order test (training/metrics/no_drain_20261219/run_order_tests.py, "
            f"out {s.out / checks.ORDER})\n")


def test_check_relaunch_clear(relaunch, capsys):
    code, text = check(relaunch, capsys)
    assert code == 0 and relaunch.probes == 1
    assert text.startswith("clear: nothing of pause E stands") and "note:" not in text


def test_check_relaunch_probes_with_no_runtime_variable_of_its_callers(relaunch, capsys, monkeypatch):
    """The relaunch probe runs under the environment the pause's first
    probe ran under (e_checks.clean_environ): none of the GPU runtimes'
    variables or torch's allocator's that the session running it may hold,
    every launch waited for, the card picked."""
    for k, v in {**RUNTIME, "PYTORCH_HIP_ALLOC_CONF": "x", "HSA_ENABLE_SDMA": "0"}.items():
        monkeypatch.setenv(k, v)
    code, _ = check(relaunch, capsys)
    assert code == 0 and relaunch.probes == 1
    held = {k for k in relaunch.env if k.upper().startswith(checks.RUNTIME_PREFIXES)}
    assert held == {"AMD_SERIALIZE_KERNEL", "HIP_VISIBLE_DEVICES"} | {k for k in held if k.upper().startswith("HIP_PATH")}
    assert (relaunch.env["AMD_SERIALIZE_KERNEL"], relaunch.env["HIP_VISIBLE_DEVICES"]) == ("3", "1")


@pytest.mark.parametrize("where, name, says", [
    ("", checks.OPEN, "a part on the card ended without the runner reading its end"),
    ("order", checks.OPEN, "the order test's programs ended without the test reading their end"),
    ("order", checks.FAULT, "FAULT in "),
    ("", checks.FAULT, "Check the card with a small serialized product"),
    ("", checks.NOT_ORDINARY, "NOT_ORDINARY in "),
])
def test_check_relaunch_asks_for_launch_wait(relaunch, capsys, where, name, says):
    """The pause's OPEN, NOT_ORDINARY and FAULT, and the order test's own
    OPEN and FAULT in its folder, stand before the teaching until
    LAUNCH_WAIT is in the run's folder; LAUNCH_WAIT then stands, and is
    said."""
    folder = relaunch.out / where
    folder.mkdir(exist_ok=True)
    (folder / name).write_text("2026-12-19 11:00:00 the order test runs on the card\n")
    code, text = check(relaunch, capsys)
    assert code == 4 and says in text and "LAUNCH_WAIT" in text and "the card probe read right" in text, text
    (relaunch.run / checks.LAUNCH_WAIT).write_text("pause E: an end not read as ordinary\n")
    code, text = check(relaunch, capsys)
    assert code == 0 and text.splitlines()[-1].startswith("note: LAUNCH_WAIT stands")


def test_the_order_tests_own_leg_open_stands_until_launch_wait_and_is_never_removed(relaunch, capsys):
    """The order test's LEG_OPEN left in the run's folder (killed, or the
    machine down): 4 until LAUNCH_WAIT, and said whatever the exit; the
    check removes neither file."""
    leg = relaunch.run / checks.LEG_OPEN
    leg.write_bytes(own_leg(relaunch).encode())
    code, text = check(relaunch, capsys)
    assert code == 4 and "the order test's own LEG_OPEN: an end of its programs that no runner read" in text
    note = next(x for x in text.splitlines() if x.startswith("note: LEG_OPEN stands"))
    assert "the order test's own" in note and "The relaunch will be serialized" in note
    assert "Nothing of the pause removes it" in note
    (relaunch.run / checks.LAUNCH_WAIT).write_text("pause E: the order test's LEG_OPEN left\n")
    code, text = check(relaunch, capsys)
    notes = [x for x in text.splitlines() if x.startswith("note: ")]
    assert code == 0 and len(notes) == 2 and "run session's, once its cause is found and recorded" in notes[1]
    assert leg.read_bytes() == own_leg(relaunch).encode()
    assert (relaunch.run / checks.LAUNCH_WAIT).read_text() == "pause E: the order test's LEG_OPEN left\n"


@pytest.mark.parametrize("body", [
    "2026-12-19 11:01:00\nleg 6, steps 5,001 to 6,000 (scripts/teach_legs_local.py)\n",
    # The order test's form for another folder (another pause's): not this pause's.
    "2026-12-19 11:01:00\nthe extended order test (training/metrics/no_drain_20261219/run_order_tests.py, out "
    "C:/x/pause_f/order)\n",
])
def test_a_leg_open_not_the_order_tests_is_said_not_held(relaunch, capsys, body):
    """A LEG_OPEN that is not the order test's does not hold the relaunch
    by itself (the pause's own reading records it as not ordinary when it
    appeared while the order test ran), but is said, and left."""
    (relaunch.run / checks.LEG_OPEN).write_text(body)
    code, text = check(relaunch, capsys)
    assert code == 0 and "not the order test's" in text and "The relaunch will be serialized" in text
    assert (relaunch.run / checks.LEG_OPEN).read_text() == body


def test_launch_wait_is_said_whatever_the_exit(relaunch, capsys, monkeypatch):
    monkeypatch.setattr(checks, "ENDED_WAIT_S", 0.5)
    (relaunch.run / checks.LAUNCH_WAIT).write_text("a fault's text\n")
    assert check(relaunch, capsys)[1].splitlines()[-1].startswith("note: LAUNCH_WAIT stands")
    relaunch.ok = False
    code, text = check(relaunch, capsys)
    assert code == 6 and "note: LAUNCH_WAIT stands" in text and "will be serialized" in text
    relaunch.ok, relaunch.alive = True, [RUNNER_LINE]
    code, text = check(relaunch, capsys)
    assert code == 4 and "note: LAUNCH_WAIT stands" in text
    assert (relaunch.run / checks.LAUNCH_WAIT).read_text() == "a fault's text\n"


@pytest.mark.parametrize("files, says", [
    ({"runner.log": "x"}, f"no {checks.ENDED} in"),
    ({"runner.log": "x", checks.ENDED: "5 FAULT: x"}, f"{checks.ENDED} stands without {checks.CARD_DONE}"),
    ({"runner.log": "x", checks.ENDED: "2 not started: no STOP file"}, None),
    ({"runner.log": "x", checks.CARD_DONE: "x", checks.ENDED: "0 read"}, None),
    ({}, None),                                     # never started
])
def test_check_relaunch_reads_the_runners_own_end(relaunch, capsys, files, says):
    for name, body in files.items():
        (relaunch.out / name).write_text(body + "\n")
    code, text = check(relaunch, capsys)
    if says is None:
        assert code == 0, text
        return
    assert code == 4 and says in text and "Treat the pause as faulted" in text and "LAUNCH_WAIT" in text, text
    (relaunch.run / checks.LAUNCH_WAIT).write_text("pause E: the runner's end not read\n")
    assert check(relaunch, capsys)[0] == 0


WRONG = json.dumps({"cases": {"late:copy:marker:torch:1 KiB and over": {"trials": 20, "wrong": 2}}, "event": {}})
RIGHT = json.dumps({"cases": {"late:copy:marker:torch:1 KiB and over": {"trials": 20, "wrong": 0}}, "event": {}})


@pytest.mark.parametrize("records, says", [
    ({"k3.json": RIGHT, "k3.more.json": WRONG}, "the order test read wrong under k3"),
    ({"k3.json": RIGHT, "k3.more.json": "{trunc"}, "stands but could not be read"),
    ({"verdict.json": json.dumps({"verdict": "FAIL", "held": {"P4": False}, "P4_wrong": None})},
     "verdict.json says P4 did not hold"),
])
def test_check_relaunch_holds_on_p4s_records_with_no_results_json(relaunch, capsys, records, says):
    """The runner died after the order test wrote its records and before
    results.json: --check-relaunch reads the records itself, and their hold
    stands once LAUNCH_WAIT is written for the runner's end not read."""
    (relaunch.out / "runner.log").write_text("pause E started at 11:00\n")
    (relaunch.out / "order").mkdir()
    for name, body in records.items():
        (relaunch.out / "order" / name).write_text(body)
    code, text = check(relaunch, capsys)
    assert code == 4 and f"no {checks.ENDED} in" in text, text
    hold = [x for x in text.splitlines() if x.startswith(e_readings.HOLD)]
    assert len(hold) == 1 and says in hold[0] and "the run session's to decide" in hold[0], text
    (relaunch.run / checks.LAUNCH_WAIT).write_text("pause E: the runner's end not read\n")
    code, text = check(relaunch, capsys)
    assert code == 4 and f"no {checks.ENDED} in" not in text and [x for x in text.splitlines()
                                                                 if x.startswith(e_readings.HOLD)] == hold, text
    assert not (relaunch.out / "results.json").exists()


def test_check_relaunch_asks_for_launch_wait_on_k0c3s_records_alone(relaunch, capsys):
    """k0c3 read wrong and k3 right (read nothing wrong, and passed
    order_verdict.py's checks of a record), read from the records with no
    results.json and the runner's end otherwise clear: LAUNCH_WAIT, then 0."""
    (relaunch.out / "order").mkdir()
    for name, body in {"k3.json": p4_record(program="order_test"), "k3.more.json": p4_record(),
                       "k0c3.json": p4_record("k0c3", "order_test", wrong=2), "labels.json": json.dumps(RAN)}.items():
        (relaunch.out / "order" / name).write_text(body)
    code, text = check(relaunch, capsys)
    assert code == 4 and "k0c3, the run's own mode, and none under k3" in text and "Write LAUNCH_WAIT" in text, text
    assert e_readings.HOLD not in text
    (relaunch.run / checks.LAUNCH_WAIT).write_text("pause E: k0c3 read wrong\n")
    assert check(relaunch, capsys)[0] == 0


def test_check_relaunch_holds_on_results_json_as_a_second_source(relaunch, capsys):
    """results.json's no_mode_read_right holds the relaunch too, records or
    none, LAUNCH_WAIT written or not."""
    (relaunch.out / "results.json").write_text(json.dumps({"parts": {"order": {"no_mode_read_right": True}}}))
    for standing in (False, True):
        if standing:
            (relaunch.run / checks.LAUNCH_WAIT).write_text("pause E: hold\n")
        code, text = check(relaunch, capsys)
        assert code == 4 and any(x.startswith(e_readings.HOLD + "results.json") for x in text.splitlines()), text
        assert "The runner's reading then: no cause recorded" in text and "read now" not in text


def test_results_jsons_hold_says_what_the_runner_read_then(relaunch, capsys):
    """A hold the runner recorded for a record it could not read, which
    reads now (written later by a process still alive, or read at a bad
    moment): results.json's line still holds, quoting the runner's reading
    then and naming the record that reads now, for the run session to
    weigh."""
    order = relaunch.out / "order"
    order.mkdir()
    for name, body in {"k3.json": p4_record(program="order_test"), "k3.more.json": '{"cases": {"x": ',
                       "labels.json": json.dumps(RAN)}.items():
        (order / name).write_text(body)
    res: dict = {}
    then = e_readings.read_p4(res, order)
    assert res["no_mode_read_right"] and then.startswith(e_readings.HOLD + "a record of the order test")
    (relaunch.out / "results.json").write_text(json.dumps({"parts": {"order": res}}, default=str))
    (order / "k3.more.json").write_text(p4_record())
    assert not e_readings.p4_ruling(order)["no_mode_read_right"]
    code, text = check(relaunch, capsys)
    hold = [x for x in text.splitlines() if x.startswith(e_readings.HOLD)]
    assert code == 4 and len(hold) == 1 and hold[0].startswith(e_readings.HOLD + "results.json"), text
    assert f"The runner's reading then: {res['p4_records']['cause']}" in hold[0]
    assert "k3.more.json: JSONDecodeError" in hold[0] and "(k3 more, unread then, read now: " in hold[0]
    assert hold[0].endswith(e_readings.HOLD_TAIL)


@pytest.mark.parametrize("ended, probed", [
    ("2 not started: the card is the user's (a game at 90% of a GPU engine). Nothing ran", False),
    ("2 not started: no STOP file", False),
    ("2 stopped: order: not started, 20.1 min left of the pause's 36 where it needs 30.5", True),
])
def test_check_relaunch_after_a_start_refused_owes_no_probe(relaunch, capsys, ended, probed):
    (relaunch.out / "runner.log").write_text("pause E started at 11:00\n")
    (relaunch.out / checks.ENDED).write_text(ended + "\n")
    if probed:
        (relaunch.out / checks.CARD_DONE).write_text("no process of its parts lives\n")
    relaunch.theirs = "a game at 90% of a GPU engine"
    code, text = check(relaunch, capsys)
    if probed:
        assert code == 4 and "the card is the user's" in text and relaunch.probes == 0
        relaunch.theirs = None
        assert check(relaunch, capsys)[0] == 0 and relaunch.probes == 1
    else:
        assert code == 0 and relaunch.probes == 0 and text.startswith("clear: pause E did not start")


def test_check_relaunch_is_6_when_the_probe_does_not_read_right_whatever_else_stands(relaunch, capsys):
    relaunch.ok = False
    code, text = check(relaunch, capsys)
    assert code == 6 and text.startswith("the card is not shown to compute: the card probe did not finish in 120 s")
    (relaunch.out / "order").mkdir()
    (relaunch.out / "order" / checks.FAULT).write_text("2026-12-19 11:05:00 the extended order test ended in a fault\n")
    (relaunch.run / checks.LEG_OPEN).write_bytes(own_leg(relaunch).encode())
    code, text = check(relaunch, capsys)
    lines = text.splitlines()
    assert code == 6 and lines[0].startswith("the card is not shown to compute")
    assert any(x.startswith("also standing: FAULT in") and "order" in x for x in lines[1:])
    assert lines[-1].startswith("note: LEG_OPEN stands")


@pytest.mark.parametrize("theirs", ["python.exe (pid 7) at 90% of a GPU engine", OSError("no answer")])
def test_check_relaunch_does_not_probe_on_the_users_card(relaunch, capsys, theirs):
    relaunch.theirs = theirs
    code, text = check(relaunch, capsys)
    assert code == 4 and relaunch.probes == 0 and "the card probe was not run: the card is the user's (" in text
    relaunch.theirs = None
    assert check(relaunch, capsys)[0] == 0 and relaunch.probes == 1


RUNNER_LINE = "pid 9: python -u training/metrics/pause_e_20261219/run_pause_e.py --out x"
ORDER_LINE = ("pid 11: python -u training/metrics/no_drain_20261219/order_test_more.py --label k0 --out y "
              "--device cuda")


@pytest.mark.parametrize("alive", [RUNNER_LINE, ORDER_LINE])
def test_check_relaunch_does_not_probe_beside_a_program_of_the_pause(relaunch, capsys, monkeypatch, alive):
    """The runner counts until ENDED: after CARD_DONE it still reads the
    order test's end, which may be a fault. While it lives, OPEN is its
    part and asks for no LAUNCH_WAIT. A program of the order test left
    alive counts always."""
    monkeypatch.setattr(checks, "ENDED_WAIT_S", 0.5)
    relaunch.alive = [alive]
    (relaunch.out / checks.OPEN).write_text("2026-12-19 11:00:00\norder: exp/no-drain-mode at 51280120\n")
    code, text = check(relaunch, capsys)
    assert code == 4 and relaunch.probes == 0 and "the card probe was not run" in text
    assert ("Write LAUNCH_WAIT" in text) == (alive != RUNNER_LINE)
    (relaunch.out / checks.CARD_DONE).write_text("2026-12-19 11:30:00 the pause has let the card go\n")
    code, text = check(relaunch, capsys)
    assert code == 4 and ("Run --check-relaunch again once ENDED stands" in text) == (alive == RUNNER_LINE)
    (relaunch.out / checks.OPEN).unlink()
    (relaunch.out / checks.ENDED).write_text("0 read\n")
    code, text = check(relaunch, capsys)
    assert (code, relaunch.probes) == ((0, 1) if alive == RUNNER_LINE else (4, 0))


def test_check_relaunch_waits_for_the_runners_end_after_card_done(relaunch, capsys, monkeypatch):
    monkeypatch.setattr(checks, "ENDED_WAIT_S", 20.0)
    relaunch.alive = [RUNNER_LINE]
    (relaunch.out / checks.CARD_DONE).write_text("2026-12-19 11:30:00 the pause has let the card go\n")
    timer = threading.Timer(1.0, lambda: (relaunch.out / checks.ENDED).write_text("0 read\n"))
    timer.start()
    try:
        t0 = time.monotonic()
        code, text = check(relaunch, capsys)
    finally:
        timer.cancel()
    assert (code, relaunch.probes) == (0, 1) and 0.9 <= time.monotonic() - t0 < 10.0, text


@pytest.mark.parametrize("text, its", [
    ("pause E, 2026-12-19: the registered pause", True),
    ("pause E, 2026-12-20: a later stop", True),
    ("pause E: no date", True),
    ("pause E", True),
    ("pause D, 2026-12-19: the registered pause", False),
    ("pause E2, 2026-12-19", False),
    ("pause Every", False),
    ("pause F, 2026-12-20: the speed check", False),
    ("departure 13, 2026-12-19: the move", False),
    ("LAUNCH_WAIT: a fault of the leg", False),
    ("", False),
    (None, False),
])
def test_the_stop_check_takes_pause_e_with_any_date_and_no_other(text, its):
    assert e_readings.stop_is_the_pauses(text) is its


ORPHAN = ("import subprocess, sys; d = subprocess.DEVNULL; p = subprocess.Popen([sys.executable, '-c', "
          "'import time; time.sleep(60)', *sys.argv[1:]], stdin=d, stdout=d, stderr=d); print(p.pid)")


def orphan(*args: str) -> int:
    """A python process that sleeps with `args` in its command line, outside
    this process's tree (its parent has exited)."""
    out = subprocess.run([sys.executable, "-c", ORPHAN, *args], capture_output=True, text=True, timeout=60).stdout
    return int(out.split()[-1])


def family(pid: int) -> set:
    psutil = pytest.importorskip("psutil")
    try:
        return {pid} | {c.pid for c in psutil.Process(pid).children(recursive=True)}
    except psutil.NoSuchProcess:
        return set()


def end(pids: set) -> None:
    psutil = pytest.importorskip("psutil")
    for pid in pids:
        try:
            psutil.Process(pid).kill()
        except psutil.NoSuchProcess:
            pass


def listed(lines) -> set:
    return {int(line.split(":")[0].split()[1]) for line in lines}


def test_the_process_list_matches_pause_e_s_names():
    """e_checks.tools_alive, read before the pause and before the order
    test: pause E's runner (another one), note 3's programs and pause D's
    runner are matched; a CPU command that names the pinned worktree,
    kernel_status.py or git is not."""
    pytest.importorskip("psutil")
    pinned = r"C:\Users\momom2\wesnoth_runs\worktrees\run-20261207"
    quiet = orphan(pinned + r"\tools\kernel_status.py", "--json", "git", "-C", pinned, "status")
    named = [orphan(f"training/metrics/{p}", "--out", "x") for p in
             ("pause_e_20261219/run_pause_e.py", "pause_d_20261219/run_pause_d.py",
              "no_drain_20261219/run_order_tests.py", "no_drain_20261219/order_test_more.py",
              "no_drain_20261219/speed_check.py", "no_drain_20261219/order_verdict.py")]
    try:
        time.sleep(1.0)                             # a venv's launcher starts the interpreter as its child
        ours, ds = listed(checks.tools_alive()), listed(D.tools_alive())
        assert family(quiet) and not ours & family(quiet)
        for pid in named:
            assert ours & family(pid), pid
        for pid in (named[0], named[4], named[5]):  # pause D's list has none of these names
            assert not ds & family(pid), pid
    finally:
        end(family(quiet).union(*(family(pid) for pid in named)))


def test_the_relaunch_check_counts_a_process_that_names_the_pauses_folder(tmp_path):
    """A program of the order test whose parent died is still the pause's
    when it names the folder; the runner's own line counts only until
    ENDED."""
    pytest.importorskip("psutil")
    out = tmp_path / "pause_out"
    out.mkdir()
    stray = orphan("training/metrics/wait_cause_20261216/order_test.py", "--label", "k0", "--out",
                   str(out / "order" / "k0.json"))
    runner = orphan("training/metrics/pause_e_20261219/run_pause_e.py", "--out", str(tmp_path / "elsewhere"))
    try:
        time.sleep(1.0)
        assert listed(checks.pause_alive(out)) & family(stray)
        assert listed(checks.pause_alive(out)) & family(runner)
        (out / checks.ENDED).write_text("5 FAULT: x\n")
        assert listed(checks.pause_alive(out)) & family(stray)
        assert not listed(checks.pause_alive(out)) & family(runner)
    finally:
        end(family(stray) | family(runner))


def test_pause_e_takes_pause_c_and_ds_checks_unchanged():
    """What reads no constant of a pause's own is pause C's or D's function
    itself; what reads one is pause E's, with pause E's constants. The hold
    is pause D's 25 names with pause E's runner and note 3's programs."""
    for name in ("card_history", "card_theirs", "git", "last_log_row", "prepare_out", "run_probe", "set_priority",
                 "stop_text", "worktree_problem"):
        assert getattr(checks, name) is getattr(C, name), name
    assert checks.card_events_now is D.card_events_now and checks.EVENTS_QUERY_S == D.EVENTS_QUERY_S
    assert checks.PROBE == C.PROBE and C.PROBE.name == "card_probe.py" and C.PROBE.parent.name == "pause_c_20261219"
    assert (checks.PAUSE_STOP_PREFIX, checks.RUNNER) == ("pause E", "run_pause_e.py")
    assert len(D.RUN_TOOLS) == 25
    assert checks.RUN_TOOLS == D.RUN_TOOLS + ("run_pause_e", "run_order_tests", "order_test_more", "order_verdict",
                                              "speed_check")
    assert "order_test" in D.RUN_TOOLS and len(checks.RUN_TOOLS) == 30
    assert (D.PAUSE_STOP_PREFIX, D.RUNNER, C.PAUSE_STOP_PREFIX) == ("pause D", "run_pause_d.py", "pause C")
