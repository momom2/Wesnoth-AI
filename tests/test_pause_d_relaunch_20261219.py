"""Pause D's relaunch check (d_checks.relaunch_status, run_pause_d.py
--check-relaunch) and its process lists on the CPU: --check-relaunch's
exits 0, 4 and 6, note 1's own OPEN and FAULT and the runner's own end read
there, the processes of the pause and of the run matched with real
processes, the queries of Windows' logs read while the check runs
(d_checks.card_events_now), and what pause D takes from pause C's checks
unchanged. Nothing runs on a card."""
from __future__ import annotations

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
from training.metrics.pause_d_20261219 import d_checks as checks  # noqa: E402
from training.metrics.pause_d_20261219 import run_pause_d as R  # noqa: E402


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


def test_check_relaunch_clear(relaunch, capsys):
    code, text = check(relaunch, capsys)
    assert code == 0 and relaunch.probes == 1
    assert text.startswith("clear: nothing of pause D stands") and "departure 13's pin" in text


@pytest.mark.parametrize("where, name, says", [
    ("", checks.OPEN, "a part on the card ended without the runner reading its end"),
    ("note1", checks.OPEN, "note 1's takes ended without the check reading their end"),
    ("note1", checks.FAULT, "FAULT in "),
    ("", checks.FAULT, "Check the card with a small serialized product"),
    ("", checks.NOT_ORDINARY, "NOT_ORDINARY in "),
])
def test_check_relaunch_asks_for_launch_wait(relaunch, capsys, where, name, says):
    """The pause's OPEN, NOT_ORDINARY and FAULT, and note 1's own OPEN and
    FAULT in its folder, stand before the teaching until LAUNCH_WAIT is in
    the run's folder."""
    folder = relaunch.out / where
    folder.mkdir(exist_ok=True)
    (folder / name).write_text("2026-12-19 10:00:00 the takes run on the card\n")
    code, text = check(relaunch, capsys)
    assert code == 4 and says in text and "LAUNCH_WAIT" in text and "the card probe read right" in text, text
    (relaunch.run / "LAUNCH_WAIT").write_text("pause D: an end not read as ordinary\n")
    assert check(relaunch, capsys)[0] == 0


@pytest.mark.parametrize("files, says", [
    # The runner killed, or the machine down, after a part's end and before the readings that cover it.
    ({"runner.log": "x"}, f"no {checks.ENDED} in"),
    ({"runner.log": "x", checks.ENDED: "5 FAULT: x"}, f"{checks.ENDED} stands without {checks.CARD_DONE}"),
    # A refused start: nothing ran on the card, and no CARD_DONE comes.
    ({"runner.log": "x", checks.ENDED: "2 not started: no STOP file"}, None),
    ({"runner.log": "x", checks.CARD_DONE: "x", checks.ENDED: "0 read"}, None),
    ({}, None),                                     # never started
])
def test_check_relaunch_reads_the_runners_own_end(relaunch, capsys, files, says):
    """Once the runner has started (its runner.log) and none lives: no
    ENDED, or ENDED without CARD_DONE where the start was not refused,
    stands until LAUNCH_WAIT, the pause treated as faulted."""
    for name, body in files.items():
        (relaunch.out / name).write_text(body + "\n")
    code, text = check(relaunch, capsys)
    if says is None:
        assert code == 0, text
        return
    assert code == 4 and says in text and "Treat the pause as faulted" in text and "LAUNCH_WAIT" in text, text
    assert "the card probe read right" in text
    if checks.ENDED not in files:                   # while a runner lives before ENDED, its end is its own to read
        relaunch.alive = [RUNNER_LINE]
        code, text = check(relaunch, capsys)
        assert code == 4 and says not in text and "the card probe was not run" in text
        relaunch.alive = []
    (relaunch.run / "LAUNCH_WAIT").write_text("pause D: the runner's end not read\n")
    assert check(relaunch, capsys)[0] == 0


def test_the_readings_while_note1_runs_are_the_guards_queries(monkeypatch):
    """d_checks.card_events_now asks Windows in this process the teaching's
    guard's query of the display resets (scripts/teach_local.py) and
    scripts/local_machine.py's of the display driver's starts, each given
    up past EVENTS_QUERY_S. A count above 0 is its text; one not read (no
    count, no answer in time, an error) is none, the reading after
    CARD_DONE covering the pause."""
    from scripts import local_machine, teach_local
    asked, answers = [], {}

    def count(channel, xpath, timeout_s):
        asked.append((channel, xpath, timeout_s))
        answer = answers.get(channel, 0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(checks, "event_count", count)
    t0 = 1_766_000_000.0
    assert checks.card_events_now(t0) is None and [x[2] for x in asked] == [checks.EVENTS_QUERY_S] * 2
    guard = []
    monkeypatch.setattr(teach_local, "event_count", lambda channel, xpath, timeout_s: guard.append((channel, xpath)))
    teach_local.display_resets(t0)
    assert asked[0][:2] == guard[0] and guard[0][0] == "System"
    ran = []
    monkeypatch.setattr(local_machine, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(local_machine, "subprocess", SimpleNamespace(
        run=lambda cmd, **kw: ran.append(cmd) or SimpleNamespace(stdout="0\n"), TimeoutExpired=TimeoutError))
    assert local_machine.display_driver_starts_since(t0) == 0
    assert asked[1][0] == checks.PNP_LOG and f"-LogName '{checks.PNP_LOG}'" in ran[0][-1]
    assert "-FilterXPath '" + asked[1][1].replace("'", "''") + "' -ErrorAction" in ran[0][-1]
    answers["System"] = 2
    assert checks.card_events_now(t0).startswith("2 display reset(s) since")
    answers.update({"System": None, checks.PNP_LOG: 1})
    assert checks.card_events_now(t0).startswith("1 start(s) of the display driver since")
    answers.update({"System": TimeoutError("no answer within 5 s"), checks.PNP_LOG: OSError("no such log")})
    assert checks.card_events_now(t0) is None
    unread = []
    assert checks.card_events_now(t0, unread=unread) is None
    assert unread == ["display reset(s): TimeoutError: no answer within 5 s",
                      "start(s) of the display driver: OSError: no such log"]
    answers.update({"System": None, checks.PNP_LOG: 0})
    unread = []
    assert checks.card_events_now(t0, unread=unread) is None and unread == ["display reset(s): no count"]


@pytest.mark.parametrize("ended, probed", [
    ("2 not started: the card is the user's (a game at 90% of a GPU engine). Nothing ran", False),
    ("2 not started: no STOP file", False),
    ("2 stopped: not started: 20.1 min left of the pause's 36 where the probe needs 32.8", True),
])
def test_check_relaunch_after_a_start_refused_owes_no_probe(relaunch, capsys, ended, probed):
    """An ENDED that begins "2 not started" is written only before anything
    reaches the card: with nothing standing and nothing alive,
    --check-relaunch is 0 with no probe, even while the user's programs
    hold the card. "2 stopped: not started" comes after the checks passed,
    and its probe is still owed."""
    (relaunch.out / "runner.log").write_text("pause D started at 03:00\n")
    (relaunch.out / checks.ENDED).write_text(ended + "\n")
    if probed:
        (relaunch.out / checks.CARD_DONE).write_text("no process of its parts lives\n")
    relaunch.theirs = "a game at 90% of a GPU engine"
    code, text = check(relaunch, capsys)
    if probed:
        assert code == 4 and "the card is the user's" in text and relaunch.probes == 0
        relaunch.theirs = None
        code, text = check(relaunch, capsys)
        assert code == 0 and relaunch.probes == 1
    else:
        assert code == 0 and relaunch.probes == 0 and text.startswith("clear: pause D did not start")
        (relaunch.out / checks.OPEN).write_text("note1: fix/exact-no-copies at 409c7857\n")
        code, text = check(relaunch, capsys)
        assert code == 4 and relaunch.probes == 0 and "the card probe was not run: the card is the user's" in text


def test_check_relaunch_is_6_when_the_probe_does_not_read_right_whatever_else_stands(relaunch, capsys):
    relaunch.ok = False
    code, text = check(relaunch, capsys)
    assert code == 6 and text.startswith("the card is not shown to compute: the card probe did not finish in 120 s")
    (relaunch.out / "note1").mkdir()
    (relaunch.out / "note1" / checks.FAULT).write_text("2026-12-19 10:05:00 the card check ... ended in a fault\n")
    code, text = check(relaunch, capsys)
    lines = text.splitlines()
    assert code == 6 and lines[0].startswith("the card is not shown to compute")
    assert any(x.startswith("also standing: FAULT in") and "note1" in x for x in lines[1:])


@pytest.mark.parametrize("theirs", ["python.exe (pid 7) at 90% of a GPU engine", OSError("no answer")])
def test_check_relaunch_does_not_probe_on_the_users_card(relaunch, capsys, theirs):
    relaunch.theirs = theirs
    code, text = check(relaunch, capsys)
    assert code == 4 and relaunch.probes == 0 and "the card probe was not run: the card is the user's (" in text
    relaunch.theirs = None
    assert check(relaunch, capsys)[0] == 0 and relaunch.probes == 1


RUNNER_LINE = "pid 9: python -u training/metrics/pause_d_20261219/run_pause_d.py --out x"
CHECK_LINE = ("pid 11: python -u training/metrics/exact_copies_20261219/one_group_old_new.py --part paired --run "
              "x --out y")


@pytest.mark.parametrize("alive", [RUNNER_LINE, CHECK_LINE])
def test_check_relaunch_does_not_probe_beside_a_program_of_the_pause(relaunch, capsys, monkeypatch, alive):
    """The runner counts until ENDED: after CARD_DONE it still reads the
    check's end, which may be a fault. While it lives, OPEN is its part and
    asks for no LAUNCH_WAIT. Note 1's check left alive counts always."""
    monkeypatch.setattr(checks, "ENDED_WAIT_S", 0.5)
    relaunch.alive = [alive]
    (relaunch.out / checks.OPEN).write_text("2026-12-19 10:00:00\nnote1: fix/exact-no-copies at 409c7857\n")
    code, text = check(relaunch, capsys)
    assert code == 4 and relaunch.probes == 0 and "the card probe was not run" in text
    assert ("Write LAUNCH_WAIT" in text) == (alive != RUNNER_LINE)
    (relaunch.out / checks.CARD_DONE).write_text("2026-12-19 10:30:00 the pause has let the card go\n")
    code, text = check(relaunch, capsys)
    assert code == 4 and relaunch.probes == 0
    assert ("Run --check-relaunch again once ENDED stands" in text) == (alive == RUNNER_LINE)
    (relaunch.out / checks.OPEN).unlink()
    (relaunch.out / checks.ENDED).write_text("0 read\n")
    code, text = check(relaunch, capsys)
    assert (code, relaunch.probes) == ((0, 1) if alive == RUNNER_LINE else (4, 0))


def test_check_relaunch_waits_for_the_runners_end_after_card_done(relaunch, capsys, monkeypatch):
    monkeypatch.setattr(checks, "ENDED_WAIT_S", 20.0)
    relaunch.alive = [RUNNER_LINE]
    (relaunch.out / checks.CARD_DONE).write_text("2026-12-19 10:30:00 the pause has let the card go\n")
    timer = threading.Timer(1.0, lambda: (relaunch.out / checks.ENDED).write_text("0 read\n"))
    timer.start()
    try:
        t0 = time.monotonic()
        code, text = check(relaunch, capsys)
    finally:
        timer.cancel()
    assert (code, relaunch.probes) == (0, 1) and 0.9 <= time.monotonic() - t0 < 10.0, text


# Its child holds none of the parent's pipes, so that the parent's output ends when the parent does.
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


def test_the_process_list_matches_pause_d_s_names():
    """d_checks.tools_alive, read before the pause and before the check:
    a runner of pause C, note 1's check and pause D's own runner (another
    one) are matched where pause C's list matched none of them; a CPU
    command that names the pinned worktree, kernel_status.py or git is
    not."""
    pytest.importorskip("psutil")
    pinned = r"C:\Users\momom2\wesnoth_runs\worktrees\run-20261207"
    quiet = orphan(pinned + r"\tools\kernel_status.py", "--json", "git", "-C", pinned, "status")
    named = [orphan("training/metrics/pause_c_20261219/run_pause_c.py", "--out", "x"),
             orphan("training/metrics/exact_copies_20261219/one_group_old_new.py", "--out", "y"),
             orphan("training/metrics/pause_d_20261219/run_pause_d.py", "--out", "z")]
    try:
        time.sleep(1.0)                             # a venv's launcher starts the interpreter as its child
        mine_quiet = family(quiet)
        ours, theirs = listed(checks.tools_alive()), listed(C.tools_alive())
        assert mine_quiet and not ours & mine_quiet
        for pid in named:
            assert ours & family(pid) and not theirs & family(pid), pid
    finally:
        end(family(quiet).union(*(family(pid) for pid in named)))


def test_the_relaunch_check_counts_a_process_that_names_the_pauses_folder(tmp_path):
    """A process of note 1's check whose parent died (its replay's
    processes name nothing of it) is still the pause's when it names the
    folder; the runner's own line counts only until ENDED."""
    pytest.importorskip("psutil")
    out = tmp_path / "pause_out"
    out.mkdir()
    stray = orphan("training/metrics/exact_copies_20261219/one_group_old_new.py", "--part", "paired", "--out",
                   str(out / "note1"))
    runner = orphan("training/metrics/pause_d_20261219/run_pause_d.py", "--out", str(tmp_path / "elsewhere"))
    try:
        time.sleep(1.0)
        assert listed(checks.pause_alive(out)) & family(stray)
        assert listed(checks.pause_alive(out)) & family(runner)
        (out / checks.ENDED).write_text("5 FAULT: x\n")
        assert listed(checks.pause_alive(out)) & family(stray)
        assert not listed(checks.pause_alive(out)) & family(runner)
    finally:
        end(family(stray) | family(runner))


def test_pause_d_takes_pause_cs_checks_unchanged():
    """What reads no constant of a pause's own is pause C's function
    itself; what reads one is pause D's, with pause D's constants."""
    for name in ("card_history", "card_theirs", "git", "last_log_row", "prepare_out", "run_probe", "set_priority",
                 "stop_text", "wheel_status", "worktree_problem"):
        assert getattr(checks, name) is getattr(C, name), name
    assert checks.PROBE == C.PROBE and C.PROBE.name == "card_probe.py" and C.PROBE.parent.name == "pause_c_20261219"
    assert (checks.PAUSE_STOP_PREFIX, checks.RUNNER) == ("pause D", "run_pause_d.py")
    assert set(C.RUN_TOOLS) < set(checks.RUN_TOOLS)
    assert {"run_pause_c", "run_pause_d", "one_group_old_new"} <= set(checks.RUN_TOOLS)
    assert (C.PAUSE_STOP_PREFIX, C.RUNNER) == ("pause C", "run_pause_c.py")
