"""Pause D's runner (training/metrics/pause_d_20261219) on the CPU: its
refusals before anything runs, and its order, markers, bound and records
with note 1's check replaced by a fake that does as it is told (writes its
reading, its OPEN or its FAULT and logs, prints, touches a file, sleeps,
exits), and the card probe stood in for. Nothing runs on a card: Windows'
readings and the process list are stood in for. How each of note 1's ends
is read, and the probe's before it, is in test_pause_d_ends_20261219.py,
which uses this harness (`stand_in_machine`, `stand_in_windows`, `pause`);
--check-relaunch and the process lists are in
test_pause_d_relaunch_20261219.py."""
from __future__ import annotations

import dataclasses
import inspect
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training" / "metrics" / "wait_cause_20261216"))

import two_steps_both_ways  # noqa: E402
from scripts import gpu_yield, local_machine  # noqa: E402
from training.metrics.pause_c_20261219 import checks as C  # noqa: E402
from training.metrics.pause_c_20261219 import watch  # noqa: E402
from training.metrics.pause_d_20261219 import d_checks as checks  # noqa: E402
from training.metrics.pause_d_20261219 import run_pause_d as R  # noqa: E402

REAL_THEIRS = R.Pause.theirs

# Note 1's check's stand-in, put at its own path in a fake worktree: it does what behaviour.json at the worktree's
# root says, and notes what it saw in seen.json in its --out. "open" and "fault" write its own markers there;
# "crash" ends it as a process that died.
FAKE = """
import json, os, sys, time
from pathlib import Path
root = Path(__file__).resolve().parents[3]
do = json.loads((root / "behaviour.json").read_text())
args = sys.argv[1:]
out = Path(args[args.index("--out") + 1])
out.mkdir(parents=True, exist_ok=True)
seen = {"t": time.time(), "argv": args, "open": (out.parent / "OPEN").exists(), "cwd": os.getcwd(),
        "env": {k: os.environ.get(k) for k in ("AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY", "PYTHONDONTWRITEBYTECODE")}}
(out / "seen.json").write_text(json.dumps(seen))
if "open" in do:
    (out / "OPEN").write_text(do["open"])
for name, body in do.get("logs", {}).items():
    (out / name).write_text(body)
if "result" in do:
    (out / "result.json").write_text(json.dumps(do["result"]))
if "fault" in do:
    (out / "FAULT").write_text(do["fault"])
for name in do.get("touch", []):
    (out.parent / name).write_text("x")
print(do.get("print", ""), flush=True)
time.sleep(do.get("sleep", 0))
if do.get("crash"):              # a status a process dies with: Windows' access violation, a signal elsewhere
    sys.exit(0xC0000005) if sys.platform == "win32" else os.kill(os.getpid(), 9)
sys.exit(do.get("rc", 0))
"""
TAKES = [{"take": k, "way": w, "chunk": 150, "group": 4, "game_sides": 4, "decisions": 610, "time_steps": 170,
          "forms": {"wesnoth_ai.own_loss._log_softmax_masked": "helpers.copy_forms" if w == "old" else
                    "wesnoth_ai.own_loss"}} for k, w in enumerate(("old", "new", "old", "old", "new"), start=1)]


def decided(decision: str, exact: str = "yes", speed: str = "not resolved") -> dict:
    """one_group_old_new.py's exit 0: result.json with its decision, OPEN removed, the decision printed."""
    return {"rc": 0, "print": decision, "logs": {"takes.log": "{}\n"},
            "result": {"decision": {"decision": decision, "exact": exact, "speed": speed,
                                    "loss_and_sums_the_same": True, "differ_where_the_old_way_repeats": [],
                                    "past_the_old_ways_spread": [],
                                    "not_repeated_by_the_old_way": {"encoder.end_turn_token": 16.0},
                                    "seconds_old": 60.1, "seconds_new": 60.0, "seconds_within_a_way": 0.3,
                                    "time_saved": 0.0017},
                       "display_resets": 0, "display_driver_starts": 0, "takes": TAKES}}


NOTE1_READ = decided("OPEN")
OPEN_TEXT = "2026-12-19 10:00:00 the takes run on the card. Left standing with no check alive: a fault\n"
RESET = "RESET_SEEN"           # a fake that touches this in --out stands for a display reset logged while it ran
EVENT = "EVENT_SEEN"           # one that only the runner's poll reads (card_events_now), not the reading after


def stand_in_machine(monkeypatch) -> SimpleNamespace:
    """Windows' readings and the process list stood in for: a display
    reset is counted once a file RESET_SEEN stands in the pause's folder
    (`w.out`), `w.starts` starts of the driver, `w.alive` the tools
    alive, `w.theirs` the card's counters (card_theirs); `w.reads` notes,
    at each reading of the resets, whether CARD_DONE stood. Pause C's
    card_history, which pause D's checks call, reads them in pause C's
    module. The poll's reading while the check runs (card_events_now)
    sees RESET_SEEN or EVENT_SEEN; `w.events` notes when it was asked."""
    w = SimpleNamespace(unread=[], out=None, starts=0, alive=[], reads=[], theirs=None, events=[])

    def resets(t0, strict=False):
        if w.out is None:
            return 0
        w.reads.append((w.out / checks.CARD_DONE).exists())
        return 1 if (w.out / RESET).exists() else 0

    def events(since, timeout_s=checks.EVENTS_QUERY_S, unread=None):
        w.events.append(time.monotonic())
        if unread is not None and w.unread:
            unread.extend(w.unread)
        if w.out is not None and ((w.out / RESET).exists() or (w.out / EVENT).exists()):
            return "1 display reset(s) since 10:00 (read while it ran)"
        return None

    monkeypatch.setattr(checks, "card_events_now", events)
    monkeypatch.setattr(C, "display_resets_since", resets)
    monkeypatch.setattr(C, "display_driver_starts_since", lambda t0: w.starts)
    monkeypatch.setattr(checks, "tools_alive", lambda names=checks.RUN_TOOLS: list(w.alive))
    monkeypatch.setattr(checks, "card_theirs", lambda timeout_s=checks.COUNTERS_TIMEOUT_S: w.theirs)
    return w


@pytest.fixture
def machine(monkeypatch):
    return stand_in_machine(monkeypatch)


def stand_in_windows(machine, monkeypatch) -> SimpleNamespace:
    """`machine`, with the checks before the pause passed, the card free
    of the user's programs, no settling, and the card probe stood in for:
    it reads right unless `w.probe_ok` is False (then it ends 1, or as
    `w.probe_end` says: its rc, why, survivors and the text of its log),
    and notes in `w.probes` whether OPEN stood while it ran; it takes
    `w.probe_s` seconds."""
    machine.probe_ok, machine.probes, machine.probe_end, machine.probe_s = True, [], {}, 0.0

    def probe(python, log, device="cuda", timeout_s=checks.PROBE_TIMEOUT_S, script=checks.PROBE):
        machine.probes.append({"log": log.name, "open": (log.parent / checks.OPEN).exists(), "t": time.time()})
        time.sleep(machine.probe_s)
        log.parent.mkdir(parents=True, exist_ok=True)
        end = {"rc": 1, "why": "ended rc=1: differ: matmul_float16", "survivors": [], "log_text": "x\n",
               **machine.probe_end}
        log.write_text(f"\n==== 2026-12-19 10:00:00 python -I card_probe.py\n{end['log_text']}")
        ok = machine.probe_ok
        return {"ok": ok, "rc": 0 if ok else end["rc"], "seconds": 0.1, "reading": {}, "log": str(log),
                "why": None if ok else end["why"], "survivors": [] if ok else end["survivors"]}

    monkeypatch.setattr(checks, "run_probe", probe)
    monkeypatch.setattr(checks, "preflight", lambda *args, **kw: {"refused": None})
    monkeypatch.setattr(R, "SETTLE_S", 0.0)
    monkeypatch.setattr(R, "POLL_S", 0.2)
    monkeypatch.setattr(R, "SURVIVOR_WAIT_S", 0.5)
    monkeypatch.setattr(R.Pause, "theirs", lambda self: None)
    return machine


@pytest.fixture
def windows(machine, monkeypatch):
    return stand_in_windows(machine, monkeypatch)


def pause(tmp_path: Path, w, note1=NOTE1_READ, **args):
    """The run's folder with the pause's STOP, a fake worktree whose check
    does as `note1` says, and the runner's arguments."""
    run = tmp_path / "run"
    run.mkdir()
    (run / "STOP").write_text("pause D, 2026-12-19: the registered pause\n", encoding="utf-8")
    games = tmp_path / "games"
    games.mkdir()
    part = R.registered_part(tmp_path / "wt_note1", games)
    script = part.worktree / part.script
    script.parent.mkdir(parents=True)
    script.write_text(FAKE, encoding="utf-8")
    (part.worktree / "behaviour.json").write_text(json.dumps(note1), encoding="utf-8")
    w.out = tmp_path / "out"
    w.out.mkdir()
    a = SimpleNamespace(out=w.out, run=run, games_run=games, python=Path(sys.executable), pause_min=R.PAUSE_MIN)
    for k, v in args.items():
        setattr(a, k, v)
    return a, part


def seen(a):
    path = a.out / checks.NOTE1 / "seen.json"
    return json.loads(path.read_text()) if path.is_file() else None


def results(a):
    return json.loads((a.out / "results.json").read_text(encoding="utf-8"))


def test_the_probe_then_note1_serialized(tmp_path, windows, monkeypatch):
    """The probe once, then note 1's check from its worktree, every launch
    waited for (whatever the runner inherits), OPEN standing around each;
    CARD_DONE as soon as its processes are gone, then Windows read once."""
    monkeypatch.setenv("AMD_SERIALIZE_COPY", "3")
    monkeypatch.delenv("AMD_SERIALIZE_KERNEL", raising=False)
    a, part = pause(tmp_path, windows)
    assert R.Pause(a, part).run() == 0
    r, note1 = results(a), seen(a)
    assert r["parts"]["note1"]["verdict"] == "OPEN" and r["parts"]["note1"]["exact"] == "yes"
    assert [p["log"] for p in windows.probes] == [checks.BASELINE_PROBE_LOG]
    assert windows.probes[0]["open"] and note1["open"] and windows.probes[0]["t"] < note1["t"]
    assert note1["env"]["AMD_SERIALIZE_KERNEL"] == "3" and note1["env"]["AMD_SERIALIZE_COPY"] is None
    assert Path(note1["cwd"]).resolve() == part.worktree.resolve()
    assert note1["argv"] == ["--run", str(a.run), "--out", str(a.out / "note1"), "--games-run", str(a.games_run),
                             "--rounds", "609", "1027"]
    assert r["parts"]["note1"]["cut_min"] == R.NOTE1_BOUND_MIN == 29.0
    assert r["parts"]["note1"]["group"] == {"chunk": 150, "group": 4, "game_sides": 4, "decisions": 610,
                                            "time_steps": 170}
    for name in (checks.OPEN, checks.NOT_ORDINARY, checks.FAULT):
        assert not (a.out / name).exists(), name
    # Before the check (the recheck), then once after CARD_DONE since the pause began.
    assert windows.reads == [False, True], windows.reads
    assert "no process of its parts lives" in (a.out / checks.CARD_DONE).read_text()
    clock_line = next(x for x in (a.out / "runner.log").read_text().splitlines() if "pause D started at" in x)
    assert f"CARD_DONE must stand by {r['card_done_by']}" in clock_line and f"ENDED by {r['ended_by']}" in clock_line
    started, done_by, ended_by = (time.mktime(time.strptime(r[k], "%Y-%m-%d %H:%M:%S"))
                                  for k in ("started", "card_done_by", "ended_by"))
    assert done_by - started == 60 * 36 and ended_by - done_by == 120
    assert (a.out / checks.ENDED).read_text().startswith("0 read")
    summary = (a.out / "summary.txt").read_text()
    assert "note1 (fix/exact-no-copies at 409c7857" in summary and "the expected reading" in summary
    assert "Nothing of this pause asks for LAUNCH_WAIT" in summary
    assert checks.relaunch_check(a.out, a.run) == []
    ended_line = next(x for x in (a.out / "runner.log").read_text().splitlines() if "note1: ended rc=0" in x)
    assert f"Windows read {r['parts']['note1'].get('windows_reads', 0)} time(s) while it ran" in ended_line
    assert "not read" not in ended_line and "windows_unread" not in r["parts"]["note1"]


def test_counts_not_read_while_note1_runs_are_recorded_not_faults(tmp_path, windows, monkeypatch):
    """A count the poll's reading of Windows could not read (no answer in
    time, a refusal) is passed over, the reading after CARD_DONE covering
    the pause: it is counted in the part's record, with why (at most
    UNREAD_KEPT of them), and named on the line of the check's end."""
    monkeypatch.setattr(R, "EVENTS_EVERY_S", 0.0)
    windows.unread = [f"display reset(s): TimeoutError: no answer within 5 s ({k})" for k in range(7)]
    a, part = pause(tmp_path, windows, note1={**NOTE1_READ, "sleep": 1.5})   # lives through a few polls
    assert R.Pause(a, part).run() == 0
    r = results(a)["parts"]["note1"]
    assert r["verdict"] == "OPEN" and r["windows_reads"] >= 1
    assert r["windows_unread"] == 7 * r["windows_reads"]
    assert len(r["windows_unread_why"]) == min(R.UNREAD_KEPT, 7 * r["windows_reads"])
    ended_line = next(x for x in (a.out / "runner.log").read_text().splitlines() if "note1: ended rc=0" in x)
    assert f"{r['windows_unread']} count(s) not read" in ended_line
    for name in (checks.OPEN, checks.NOT_ORDINARY, checks.FAULT):
        assert not (a.out / name).exists(), name


def test_note1_is_registered_from_its_worktree_at_409c7857():
    a = R.parser().parse_args([])
    assert a.note1_worktree == R.HOME / "wt" / "note1" and a.out == R.HOME / "wesnoth_runs" / "pause_d_20261219"
    assert a.python == R.HOME / "venvs" / "wesnoth_rocm" / "Scripts" / "python.exe"
    part = R.registered_part(a.note1_worktree, a.games_run)
    assert (part.branch, part.commit, part.name) == ("fix/exact-no-copies", "409c7857", "note1")
    assert part.script == "training/metrics/exact_copies_20261219/one_group_old_new.py"
    argv = part.argv(R.RUN, a.out)
    assert argv[argv.index("--out") + 1] == str(a.out / "note1")
    assert argv[argv.index("--games-run") + 1] == str(R.GAMES_RUN) and argv[-3:] == ["--rounds", "609", "1027"]
    assert "--wait-copies-only" not in argv and "--part" not in argv


def test_a_display_reset_while_note1_ran_is_a_fault(tmp_path, windows):
    a, part = pause(tmp_path, windows, note1={**NOTE1_READ, "touch": [RESET]})
    assert R.Pause(a, part).run() == 5
    r = results(a)
    assert r["parts"]["note1"]["verdict"] == "FAULT"
    assert "Windows since the pause began: 1 display reset(s)" in (a.out / checks.FAULT).read_text()
    assert (a.out / checks.NOT_ORDINARY).is_file() and (a.out / checks.CARD_DONE).is_file()
    assert any("LAUNCH_WAIT" in b for b in checks.relaunch_check(a.out, a.run))


def test_a_hip_error_seen_while_note1_runs_ends_it_at_once(tmp_path, windows):
    """A HIP error's text in what its takes.log gained ends the check at
    once, as a fault, where its worker would go on."""
    note1 = {**NOTE1_READ, "logs": {"takes.log": "RuntimeError: HIP error: an illegal memory access was "
                                                  "encountered\n"}, "sleep": 60}
    a, part = pause(tmp_path, windows, note1=note1)
    t0 = time.monotonic()
    assert R.Pause(a, part).run() == 5
    assert time.monotonic() - t0 < 20
    assert "takes.log names a HIP error" in (a.out / checks.FAULT).read_text()
    assert "names a HIP error" in results(a)["parts"]["note1"]["hip_seen"]


def test_a_display_reset_read_while_note1_runs_ends_it_at_once(tmp_path, windows, monkeypatch):
    """Windows' resets and starts of the driver, read in the runner's
    process while the check runs (d_checks.card_events_now), end it at once
    as a fault, where its worker would go on; also when the reading after
    CARD_DONE does not see it."""
    monkeypatch.setattr(R, "EVENTS_EVERY_S", 0.2)
    a, part = pause(tmp_path, windows, note1={**NOTE1_READ, "touch": [EVENT], "sleep": 60})
    t0 = time.monotonic()
    assert R.Pause(a, part).run() == 5
    assert time.monotonic() - t0 < 20 and windows.events
    assert "(read while it ran)" in (a.out / checks.FAULT).read_text()
    assert "display reset(s)" in results(a)["parts"]["note1"]["reset_seen"]
    assert (a.out / checks.NOT_ORDINARY).is_file() and (a.out / checks.CARD_DONE).is_file()
    assert results(a)["card_since_the_pause_began"]["display_resets"] == 0


CHILD = ("import subprocess, sys, time; d = subprocess.DEVNULL; "
         "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)', sys.argv[1]], stdin=d, stdout=d, "
         "stderr=d); time.sleep(60)")


def end_naming(folder: Path) -> None:
    """Kills every python process that names `folder` (a test's leftovers)."""
    psutil = pytest.importorskip("psutil")
    for line in watch.survivors({}, (str(folder),), "\0"):
        try:
            psutil.Process(int(line.split(":")[0].split()[1])).kill()
        except psutil.NoSuchProcess:
            pass


def test_a_process_of_note1_that_outlives_it_leaves_no_card_done(tmp_path, windows, monkeypatch):
    """A process of the check that does not end when its tree is killed
    (stood in for: only the root is killed, as when a launcher dies and the
    interpreter under it is stuck in the driver) is a fault, and CARD_DONE
    is not written."""
    psutil = pytest.importorskip("psutil")
    monkeypatch.setattr(local_machine, "kill_tree", lambda p, grace_s=10.0: (p.kill(), p.wait()))
    a, part = pause(tmp_path, windows, note1={"rc": 0})
    (part.worktree / part.script).write_text(f"import sys\nsys.argv[1:] = [{str(a.out)!r}]\n" + CHILD,
                                             encoding="utf-8")
    try:
        assert R.Pause(a, dataclasses.replace(part, bound_min=0.05)).run() == 5
        r = results(a)
        left = [int(x.split(":")[0].split()[1]) for x in r["parts"]["note1"]["alive_after_its_end"]]
        assert left and all(psutil.pid_exists(pid) for pid in left)
        assert "still alive after its end" in (a.out / checks.FAULT).read_text()
        assert not (a.out / checks.CARD_DONE).exists() and r["parts"]["note1"]["verdict"] == "FAULT"
    finally:
        end_naming(a.out)


def test_the_reading_after_card_done_is_bounded(tmp_path, windows, monkeypatch):
    """ENDED stands within AFTER_MIN of CARD_DONE: Windows' reading after
    it is given up past AFTER_READ_S, and a count of the resets not read is
    counted as one."""
    monkeypatch.setattr(R, "AFTER_READ_S", 0.5)
    real = C.card_history

    def history(since):
        if (windows.out / checks.CARD_DONE).exists():
            time.sleep(3)
            return {"display_resets": 0, "driver_starts": 0, "why": None}
        return real(since)

    monkeypatch.setattr(checks, "card_history", history)
    a, part = pause(tmp_path, windows)
    assert R.Pause(a, part).run() == 5
    done, ended = ((a.out / n).stat().st_mtime for n in (checks.CARD_DONE, checks.ENDED))
    assert ended - done < 2.5
    assert "not read within 0.5 s" in (a.out / checks.FAULT).read_text()


@pytest.mark.parametrize("when", ["start", "before note1"])
def test_counters_that_cannot_be_read_take_the_card_for_the_users(tmp_path, windows, monkeypatch, when):
    """scripts/gpu_yield.py reads a counter that timed out or failed as no
    use and no memory: the runner's reading (pause C's card_theirs) takes
    that for the user's card, and starts nothing on it."""
    monkeypatch.setattr(R.Pause, "theirs", REAL_THEIRS)
    monkeypatch.setattr(checks, "card_theirs", C.card_theirs)
    monkeypatch.setattr(R, "THEIRS_AGAIN_S", 0.0)
    a, part = pause(tmp_path, windows)
    reads = []

    def engines(timeout_s=60.0):
        reads.append(1)
        return {} if when == "start" or len(reads) > 1 else {1: 0.0}

    monkeypatch.setattr(gpu_yield, "gpu_use_by_pid", engines)
    monkeypatch.setattr(gpu_yield, "gpu_memory", lambda timeout_s=60.0: ({"0x0_0x1": 100.0}, {}))
    assert R.Pause(a, part).run() == 2
    could_not = "its counters could not be read (the engines' time)"
    assert seen(a) is None
    if when == "start":
        assert (a.out / checks.ENDED).read_text().startswith(f"2 not started: the card is the user's ({could_not}")
        assert not windows.probes and "departure 13's move goes alone" in results(a)["why"]
    else:
        r = results(a)
        assert windows.probes and r["parts"]["note1"]["verdict"] == "NOT STARTED"
        assert could_not in r["parts"]["note1"]["why"] and (a.out / checks.CARD_DONE).is_file()
        assert not (a.out / checks.NOT_ORDINARY).exists()


@pytest.mark.parametrize("before_takes", [True, False])
def test_abort_stops_note1(tmp_path, windows, before_takes):
    """ABORT is the runner's stop. Before the check's takes began (no OPEN
    of its own) it is an ordinary end; once they ran, the check was killed
    with its OPEN standing, an end of its takes it did not read: recorded
    as not ordinary, so LAUNCH_WAIT goes in."""
    note1 = {**NOTE1_READ, "touch": ["ABORT"], "sleep": 60, **({} if before_takes else {"open": OPEN_TEXT})}
    a, part = pause(tmp_path, windows, note1=note1)
    assert R.Pause(a, part).run() == 2
    r = results(a)
    assert r["parts"]["note1"]["verdict"] == "STOPPED" and "an ABORT file" in r["parts"]["note1"]["why"]
    assert not (a.out / checks.FAULT).exists() and not (a.out / checks.OPEN).exists()
    assert (a.out / checks.NOT_ORDINARY).exists() != before_takes
    assert bool(checks.relaunch_check(a.out, a.run)) != before_takes


def test_note1_alive_at_its_bound_is_killed_as_a_fault(tmp_path, windows):
    """Cut at its bound. The poll reads Windows only until two of its
    queries' time before the cut, so that a reading given up past its time
    cannot hold the cut back: with a cut of 1.2 s, never."""
    a, part = pause(tmp_path, windows, note1={**NOTE1_READ, "sleep": 60})
    assert R.Pause(a, dataclasses.replace(part, bound_min=0.02)).run() == 5
    assert "its bound of 0.02 min): killed, it may have hung" in (a.out / checks.FAULT).read_text()
    assert (a.out / checks.NOT_ORDINARY).exists() and not (a.out / checks.OPEN).exists()
    assert results(a)["parts"]["note1"]["verdict"] == "FAULT"
    assert 60 * 0.02 < 2 * checks.EVENTS_QUERY_S and windows.events == []


def test_note1_alive_at_the_pauses_bound_is_killed_as_a_fault(tmp_path, windows, monkeypatch):
    """Cut at what is left of the pause less KILL_RESERVE_MIN when that
    comes first; CARD_DONE stands within the pause's bound."""
    monkeypatch.setattr(R, "PROBE_MIN", 0.0)
    monkeypatch.setattr(R, "KILL_RESERVE_MIN", 0.5)
    a, part = pause(tmp_path, windows, note1={**NOTE1_READ, "sleep": 60}, pause_min=0.6)
    t0 = time.time()
    assert R.Pause(a, dataclasses.replace(part, needs_min=0.0)).run() == 5
    assert "what was left of the pause's 0.6 min): killed, it may have hung" in (a.out / checks.FAULT).read_text()
    done = time.mktime(time.strptime((a.out / checks.CARD_DONE).read_text()[:19], "%Y-%m-%d %H:%M:%S"))
    assert done - t0 < 0.6 * 60


@pytest.mark.parametrize("pause_min, probed, ran", [(32.5, False, False), (33.0, True, True)])
def test_note1_starts_only_with_its_minutes_left(tmp_path, windows, pause_min, probed, ran):
    """The probe and note 1 need 32.8 minutes from the probe's start: in
    32.5 nothing runs on the card, not even the probe, and CARD_DONE stands
    at once; in 33 both run."""
    assert 32.5 < R.PROBE_MIN + R.NOTE1_NEEDS_MIN < 33.0
    a, part = pause(tmp_path, windows, pause_min=pause_min)
    assert R.Pause(a, part).run() == (0 if ran else 2)
    assert bool(windows.probes) == probed and (seen(a) is not None) == ran
    r = results(a)
    if not ran:
        assert r["parts"]["note1"]["verdict"] == "NOT STARTED" and "min left of the pause's" in r["parts"]["note1"]["why"]
        assert windows.reads == [True]                  # once, after CARD_DONE
    assert (a.out / checks.CARD_DONE).is_file()


def test_note1s_minutes_are_read_again_after_the_probe(tmp_path, windows, monkeypatch):
    """The minutes left are read again before note 1, after the probe and
    the reads after it: a probe that started with the minutes for both, but
    left fewer than note 1 needs, leaves it NOT STARTED."""
    monkeypatch.setattr(R, "PROBE_MIN", 0.0)
    windows.probe_s = 4.0
    a, part = pause(tmp_path, windows, pause_min=0.05)
    assert R.Pause(a, dataclasses.replace(part, needs_min=0.04)).run() == 2
    assert windows.probes and seen(a) is None
    r = results(a)["parts"]["note1"]
    assert r["verdict"] == "NOT STARTED" and "min left of the pause's 0.05 where it needs 0.04" in r["why"]
    assert (a.out / checks.CARD_DONE).is_file() and not (a.out / checks.NOT_ORDINARY).exists()


def test_the_users_programs_at_the_start_end_it_at_once(tmp_path, windows, monkeypatch):
    """Nothing runs, not even the probe; the start is a refusal, whose
    folder the next start may take."""
    monkeypatch.setattr(R.Pause, "theirs", lambda self: "a game at 90% of a GPU engine")
    a, part = pause(tmp_path, windows)
    assert R.Pause(a, part).run() == 2
    assert (a.out / checks.ENDED).read_text().startswith("2 not started: the card is the user's (a game at 90%")
    assert not windows.probes and seen(a) is None and not (a.out / checks.CARD_DONE).exists()
    # Nothing of the pause reached the card: --check-relaunch owes no probe, so the user's programs, still on the
    # card, do not hold the teaching's relaunch.
    windows.theirs = "a game at 90% of a GPU engine"
    assert R.main(["--check-relaunch", "--out", str(a.out), "--run", str(a.run)]) == 0 and not windows.probes
    assert checks.prepare_out(a.out) is None and list(a.out.glob("refused_*"))


def refuse(*args, **kw):
    return {"refused": "no STOP file"}


def hang(*args, **kw):
    raise subprocess.TimeoutExpired(["git", "status"], 20)


@pytest.mark.parametrize("preflight, why", [(refuse, "no STOP file"), (hang, "the checks before the pause failed")])
def test_a_refused_start_runs_nothing_and_leaves_out_reusable(tmp_path, windows, monkeypatch, preflight, why):
    monkeypatch.setattr(checks, "preflight", preflight)
    a, part = pause(tmp_path, windows)
    assert R.Pause(a, part).run() == 2
    assert (a.out / checks.ENDED).read_text().startswith(f"2 not started: {why}")
    assert seen(a) is None and not windows.probes and not (a.out / checks.CARD_DONE).exists()
    assert R.main(["--check-relaunch", "--out", str(a.out), "--run", str(a.run)]) == 0
    assert checks.prepare_out(a.out) is None and list(a.out.glob("refused_*"))


def git_tree(path: Path) -> str:
    """A git repository at `path` with one commit: its hash."""
    path.mkdir()
    (path / "a.py").write_text("x = 1\n")
    run = lambda *args: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=path,
                                       check=True, capture_output=True, text=True).stdout.strip()
    run("init", "-q")
    run("add", "a.py")
    run("commit", "-q", "-m", "c")
    return run("rev-parse", "HEAD")


@pytest.mark.parametrize("change, refusal", [
    (None, None),
    (lambda t: (t.run / "STOP").unlink(), "no STOP file"),
    (lambda t: (t.run / "STOP").write_text("pause C, 2026-12-19: the registered pause"), "is not the pause's"),
    (lambda t: (t.run / "STOP").write_text("LAUNCH_WAIT: a fault of the leg"), "is not the pause's"),
    (lambda t: (t.run / "LAUNCH_WAIT").write_text("x"), "LAUNCH_WAIT stands"),
    (lambda t: (t.run / "LEG_OPEN").write_text("x"), "LEG_OPEN stands"),
    (lambda t: t.w.alive.append("pid 7: python scripts/teach_legs_local.py"), "is alive"),
    (lambda t: setattr(t.w, "starts", 1), "start(s) of the display driver"),
    (lambda t: (t.w.out / RESET).write_text("x"), "display reset(s)"),
    (lambda t: t.monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0"), "HIP_VISIBLE_DEVICES is '0'"),
    (lambda t: t.games.rmdir(), "the simple loop's folder is not at"),
    (lambda t: (t.tree / "new.py").write_text("y = 2\n"), "has files changed or added"),
    (lambda t: setattr(t, "commit", "0000000"), "not 0000000"),
    (lambda t: t.monkeypatch.setattr(C, "wheel_status", lambda python, tree: {"error": "x"}), "does not serve"),
])
def test_preflight_refuses(tmp_path, machine, monkeypatch, change, refusal):
    """Pause D's checks before the pause: its own STOP (pause C's is not
    taken), and pause C's other checks, on note 1's worktree alone."""
    monkeypatch.setattr(C, "wheel_status", lambda python, tree: {"checks": {"GameCore": True}})
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    run, games = tmp_path / "run", tmp_path / "games"
    run.mkdir()
    games.mkdir()
    (run / "STOP").write_text("pause D, 2026-12-19\n")
    machine.out = tmp_path / "out"
    machine.out.mkdir()
    tree = tmp_path / "note1"
    t = SimpleNamespace(run=run, games=games, w=machine, tree=tree, commit=git_tree(tree)[:8], monkeypatch=monkeypatch)
    if change is not None:
        change(t)
    f = checks.preflight(run, Path(sys.executable), games, [("note1", tree, t.commit)])
    if refusal is None:
        assert f["refused"] is None and set(f["checks"]) == {"note1"}
    else:
        assert refusal in (f["refused"] or ""), f["refused"]


def test_the_bound_holds_on_every_path():
    """README.md, "The bound", from the timeouts in the code: the pause is
    launched within 3 minutes of the run's session's "stopped", with 1 more
    for the runner's start after the launch and the session's noticing
    ENDED; CARD_DONE stands within PAUSE_MIN of the runner's start, ENDED
    within AFTER_MIN more, and the relaunch check ends within RELAUNCH_MIN
    of ENDED: 45 minutes (condition 5). Note 1's check is cut past its own
    latest end."""
    assert 3 + 1 + R.PAUSE_MIN + R.AFTER_MIN + R.RELAUNCH_MIN == 45
    assert (R.PAUSE_MIN, R.AFTER_MIN, R.RELAUNCH_MIN) == (36, 2, 3)
    windows_s = 2 * 120 + 120                       # the resets' two queries, the driver's one
    counters_s = 2 * (2 * checks.COUNTERS_TIMEOUT_S) + R.THEIRS_AGAIN_S
    ended_s = 2 * checks.CALL_GRACE_S + 0.5         # a call's process tree ended (checks.bounded_run)
    # One worktree: two git calls in worktree_problem and one more for its head; one run of kernel_status.py.
    preflight_s = 3 * (checks.GIT_TIMEOUT_S + ended_s) + (checks.WHEEL_TIMEOUT_S + ended_s) + windows_s
    assert preflight_s == 498.0                     # 8.3 minutes
    # Every query answering just short of its timeout (at it, the start is refused, with no CARD_DONE): the probe
    # needs PROBE_MIN + NOTE1_NEEDS_MIN left, which the checks and the counters leave no room for; and were it run,
    # the reads again before note 1 leave less than its 30.5.
    assert 60 * R.PAUSE_MIN - (preflight_s + counters_s) < 60 * (R.PROBE_MIN + R.NOTE1_NEEDS_MIN)
    before_note1_s = preflight_s + counters_s + 60 * R.PROBE_MIN + windows_s + counters_s
    assert before_note1_s == 1178.0 and 60 * R.PAUSE_MIN - before_note1_s < 60 * R.NOTE1_NEEDS_MIN
    # Started with NOTE1_NEEDS_MIN left, note 1 is cut at NOTE1_BOUND_MIN, and KILL_RESERVE_MIN holds run_tool's two
    # git calls of 30 s, kill_tree's two graces of 10 s, the wait for its processes and 2 s for the lists: CARD_DONE
    # stands by PAUSE_MIN.
    assert R.NOTE1_NEEDS_MIN == R.NOTE1_BOUND_MIN + R.KILL_RESERVE_MIN == 30.5
    assert 2 * 30 + 2 * 10 + R.SURVIVOR_WAIT_S + 2 <= 60 * R.KILL_RESERVE_MIN
    # After CARD_DONE: the settle, the one reading of Windows given up past AFTER_READ_S, 10 s for the records.
    assert R.SETTLE_S + R.AFTER_READ_S + 10 <= 60 * R.AFTER_MIN == checks.AFTER_CARD_DONE_S
    assert checks.ENDED_WAIT_S > checks.AFTER_CARD_DONE_S
    # The relaunch check from ENDED: the counters read once, the probe cut and ended, 10 s for the process lists.
    assert 2 * checks.COUNTERS_TIMEOUT_S + checks.PROBE_TIMEOUT_S + 2 * checks.PROBE_GRACE_S + 10 <= 60 * R.RELAUNCH_MIN
    # Note 1's check's own latest end: its takes cut at 15 minutes, every query of its own at its timeout (a poll of
    # the user's programs begun just short of its cut included), and 40 s for its start, imports and records: 29
    # minutes, the runner's cut. In the usual course (checks, counters and probe in about a minute) it starts with
    # about 35 minutes left, so the cut is 29, not what is left.
    assert R.NOTE1_CUT_MIN == 15 and sum(R.NOTE1_OWN_S.values()) == 1700.0
    assert sum(R.NOTE1_OWN_S.values()) + R.NOTE1_START_S == 60 * R.NOTE1_BOUND_MIN == 60 * 29
    assert R.PAUSE_MIN - 1.0 - R.NOTE1_NEEDS_MIN > 4.0


def test_note1s_own_timeouts_are_the_codes():
    """The timeouts NOTE1_OWN_S counts, read from the modules note 1's
    check imports (identical at 409c7857 and here): two_steps_both_ways'
    query of the run's processes, GpuYield's two samplers, run_tool's git
    calls and kill's graces, the two queries of Windows' logs."""
    assert "timeout=120" in inspect.getsource(two_steps_both_ways.tools_alive)
    for sampler in (gpu_yield.gpu_use_by_pid, gpu_yield.gpu_memory):
        assert inspect.signature(sampler).parameters["timeout_s"].default == 60.0
    defaults = inspect.signature(gpu_yield.GpuYield.__init__).parameters
    assert defaults["sample"].default is gpu_yield.gpu_use_by_pid
    assert defaults["memory_sample"].default is gpu_yield.gpu_memory
    version = inspect.getsource(local_machine.code_version)
    assert version.count("timeout=30") == 2
    assert inspect.signature(local_machine.kill_tree).parameters["grace_s"].default == 10.0
    resets = inspect.getsource(local_machine.display_resets_since)
    assert "for _ in range(2)" in resets and "timeout=120" in resets
    assert "timeout=120" in inspect.getsource(local_machine.display_driver_starts_since)
    # Its poll (GpuYield.busy_now: one sample of each) is asked whenever run_tool is short of the cut, and the cut
    # comes once it has answered: a poll begun just short of it adds its two samplers' 120 s.
    busy = inspect.getsource(gpu_yield.GpuYield.busy_now)
    assert "self._sample()" in busy and "self._memory_sample()" in busy
    assert "poll() if poll is not None and time.monotonic() < deadline" in inspect.getsource(local_machine.run_tool)


def test_no_command_line_of_the_pause_names_a_tool_of_the_run():
    """The check refuses to start while a python process's command line
    names a tool of the run (two_steps_both_ways.tools_alive, which reads
    every one, the runner's included): none of the pause's does. It waits
    at the checks' own level."""
    assert checks.LEVEL_MB == two_steps_both_ways.OTHERS_MB
    part = R.registered_part(R.HOME / "wt" / "note1", R.GAMES_RUN)
    out = R.HOME / "wesnoth_runs" / "pause_d_20261219"
    runner = ["training/metrics/pause_d_20261219/run_pause_d.py", "--out", str(out)]
    probe = [str(R.ROCM), "-I", str(checks.PROBE), "--device", "cuda"]
    for line in (runner, probe, part.argv(R.RUN, out)):
        named = [t for t in two_steps_both_ways.RUN_TOOLS if t in " ".join(line)]
        assert not named, (named, line)
