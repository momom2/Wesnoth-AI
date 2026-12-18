"""Pause C's runner (training/metrics/pause_c_20261219) on the CPU: its
refusals before anything runs, and its order, markers, bounds and records
with each check replaced by a fake that does as it is told (writes its
reading and logs, touches a file, sleeps, exits). Nothing runs on a card:
Windows' readings and the process list are stood in for."""
from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training" / "metrics" / "pause_c_20261219"))
sys.path.insert(0, str(ROOT / "training" / "metrics" / "wait_cause_20261216"))

import checks  # noqa: E402
import run_pause_c as R  # noqa: E402
import two_steps_both_ways  # noqa: E402
from scripts.local_machine import kill_tree  # noqa: E402

# A check's stand-in, put at the check's own path in a fake worktree: it does what behaviour.json at the
# worktree's root says, and notes what it saw in seen.json in its --out.
FAKE = """
import json, os, sys, time
from pathlib import Path
root = Path(__file__).resolve().parents[3]
do = json.loads((root / "behaviour.json").read_text())
args = sys.argv[1:]
out = Path(args[args.index("--out") + 1])
out.mkdir(parents=True, exist_ok=True)
seen = {"t": time.time(), "argv": args, "open": (out.parent / "OPEN").exists(),
        "env": {k: os.environ.get(k) for k in ("AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY")}}
(out / "seen.json").write_text(json.dumps(seen))
for name, body in do.get("logs", {}).items():
    (out / name).write_text(body)
if "result" in do:
    (out / "result.json").write_text(json.dumps(do["result"]))
for name in do.get("touch", []):
    (out.parent / name).write_text("x")
time.sleep(do.get("sleep", 0))
sys.exit(do.get("rc", 0))
"""
DQ_READ = {"rc": 0, "logs": {"tests.log": "43 passed in 20.12s\n", "card.log": "64x16 {}\n"},
           "result": {"ended": "adopt the checked-out kernel: True", "adopt_new": True, "pad3_better_than_new": False,
                      "conditions": {"1 the kernels' tests pass": True, "2 new_bit_identical": True},
                      "shapes": {"64x16": {"new": {"over_old_by_repeat": [0.97] * 5}}}}}
FP16_READ = {"rc": 0, "logs": {"takes.log": "{}\n"},
             "result": {"decision": {"decision": "OPEN", "exact": "yes", "speed": "not resolved", "time_saved": 0.004,
                                     "seconds_old": 80.0, "seconds_new": 79.7, "seconds_within_a_way": 0.5,
                                     "own_mb": {"old": 3100.0, "new": 2900.0}},
                        "takes": [{"chunk": 140, "group": 3, "game_sides": 4, "decisions": 700, "time_steps": 180}]}}
# The kernels' tests failed: dq_bins.py's exit 4, with its tests' status 1 and their failure in their summary.
DQ_REJECTED = {"rc": 4, "logs": {"tests.log": "F" + "." * 42 + "\nFAILED tests/test_hip_distance.py::test_x - "
                                              "AssertionError\n1 failed, 42 passed in 20.12s\n"},
               "result": {"ended": "the kernels' tests ended rc=1 (tests.log): rejected", "tests": {"rc": 1}}}
DQ_BOUND = {"rc": 3, "logs": {"tests.log": "43 passed in 20.12s\n",
                              "card.log": "stopped at the launch bound: a launch of 140 ms at time step 9\n"},
            "result": {"ended": "the launch bound stopped the timing (card.log): no verdict", "tests": {"rc": 0}}}
LOCK_WAIT = "pytest_locked: another pytest holds the lock; waiting\n"
RESET = "RESET_SEEN"           # a fake that touches this in --out stands for a display reset logged while it ran


@pytest.fixture
def machine(monkeypatch):
    """Windows' readings and the process list stood in for: a display
    reset is counted once a file RESET_SEEN stands in the pause's folder
    (`w.out`), `w.starts` starts of the driver, `w.alive` the tools
    alive; `w.reads` notes, at each reading of the resets, whether
    CARD_DONE stood."""
    w = SimpleNamespace(out=None, starts=0, alive=[], reads=[])

    def resets(t0, strict=False):
        if w.out is None:
            return 0
        w.reads.append((w.out / checks.CARD_DONE).exists())
        return 1 if (w.out / RESET).exists() else 0

    for module in (checks, R):
        monkeypatch.setattr(module, "display_resets_since", resets)
        monkeypatch.setattr(module, "display_driver_starts_since", lambda t0: w.starts)
    monkeypatch.setattr(checks, "tools_alive", lambda names=checks.RUN_TOOLS: list(w.alive))
    return w


@pytest.fixture
def windows(machine, monkeypatch):
    """`machine`, with the checks before the pause passed, the card free
    of the user's programs, and no settling."""
    monkeypatch.setattr(checks, "preflight", lambda *args, **kw: {"refused": None})
    monkeypatch.setattr(R, "SETTLE_S", 0.0)
    monkeypatch.setattr(R, "POLL_S", 0.2)
    monkeypatch.setattr(R.Pause, "theirs", lambda self: None)
    return machine


def pause(tmp_path: Path, w, dq=DQ_READ, fp16=FP16_READ, **args):
    """The run's folder with the pause's STOP, two fake worktrees whose
    checks do as `dq` and `fp16` say, and the runner's arguments."""
    run = tmp_path / "run"
    run.mkdir()
    (run / "STOP").write_text("pause C, 2026-12-19: the registered pause\n", encoding="utf-8")
    games = tmp_path / "games"
    games.mkdir()
    parts = R.registered_parts(tmp_path / "wt_dq", tmp_path / "wt_fp16", games)
    for part, do in ((parts["dq"], dq), (parts["fp16"], fp16)):
        script = part.worktree / part.script
        script.parent.mkdir(parents=True)
        script.write_text(FAKE, encoding="utf-8")
        (part.worktree / "behaviour.json").write_text(json.dumps(do), encoding="utf-8")
    w.out = tmp_path / "out"
    w.out.mkdir()
    a = SimpleNamespace(out=w.out, run=run, games_run=games, python=Path(sys.executable), card_wait_min=0.0,
                        pause_min=R.PAUSE_MIN)
    for k, v in args.items():
        setattr(a, k, v)
    return a, list(parts.values())


def seen(a, name):
    path = a.out / name / "seen.json"
    return json.loads(path.read_text()) if path.is_file() else None


def results(a):
    return json.loads((a.out / "results.json").read_text(encoding="utf-8"))


def test_both_checks_read_in_order(tmp_path, windows):
    a, parts = pause(tmp_path, windows)
    assert R.Pause(a, parts).run() == 0
    r, dq, fp16 = results(a), seen(a, "dq"), seen(a, "fp16")
    assert (r["parts"]["dq"]["verdict"], r["parts"]["fp16"]["verdict"]) == ("ADOPT", "OPEN")
    assert dq["t"] < fp16["t"]
    # OPEN stands while the check whose timing waits at copies only runs, and not around the other.
    assert dq["open"] and not fp16["open"]
    # Each check's own process waits at every launch; its tools' waits are its own (run_tool's tool_env).
    assert dq["env"]["AMD_SERIALIZE_KERNEL"] == "3" and fp16["env"]["AMD_SERIALIZE_KERNEL"] == "3"
    assert dq["argv"][:3] == ["card", "--run", str(a.run)] and dq["argv"][-2:] == ["--cut-min", "20"]
    assert fp16["argv"][-3:] == ["--rounds", "609", "1027"]
    assert r["parts"]["dq"]["tests_summary"] == "43 passed in 20.12s"
    for name in (checks.OPEN, checks.NOT_ORDINARY, checks.FAULT):
        assert not (a.out / name).exists(), name
    # CARD_DONE as soon as the last check's processes are gone: before its reads of Windows and the whole
    # pause's, not before any reading of an earlier part's.
    assert (a.out / checks.CARD_DONE).is_file()
    assert windows.reads[-2:] == [True, True] and not any(windows.reads[:-2]), windows.reads
    # The pause's clock, from the checks' end: the line the session reads its bound from.
    assert "the pause's 150 minutes start now. No CARD_DONE by" in (a.out / "runner.log").read_text()
    assert (a.out / checks.ENDED).read_text().startswith("0 read")
    summary = (a.out / "summary.txt").read_text()
    assert "dq (fix/dq-bins-padding at bf8a1577" in summary and "Nothing of this pause asks for LAUNCH_WAIT" in summary
    assert checks.relaunch_check(a.out, a.run) == []


def test_a_fault_ends_the_pause_and_asks_for_launch_wait(tmp_path, windows):
    a, parts = pause(tmp_path, windows, dq={**DQ_READ, "rc": 5})
    assert R.Pause(a, parts).run() == 5
    r = results(a)
    assert r["parts"]["dq"]["verdict"] == "FAULT" and r["parts"]["fp16"]["verdict"] == "NOT STARTED"
    assert seen(a, "fp16") is None
    assert (a.out / checks.FAULT).is_file() and (a.out / checks.NOT_ORDINARY).is_file()
    assert not (a.out / checks.OPEN).exists()
    blockers = checks.relaunch_check(a.out, a.run)
    assert len(blockers) == 2 and all("LAUNCH_WAIT" in b for b in blockers)
    (a.run / "LAUNCH_WAIT").write_text("pause C: its dq part faulted\n")
    assert checks.relaunch_check(a.out, a.run) == []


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
    assert not R.FAULT_TEXT.search('{"old": {"d64": {"resident_blocks": "hipError 98"}}}')
    assert R.FAULT_TEXT.search("RuntimeError: hipModuleLaunchKernel returned hipError 719")


def test_a_display_reset_during_a_waited_check_is_a_fault(tmp_path, windows):
    a, parts = pause(tmp_path, windows, fp16={**FP16_READ, "touch": [RESET]})
    assert R.Pause(a, parts).run() == 5
    r = results(a)
    assert r["parts"]["dq"]["verdict"] == "ADOPT" and r["parts"]["fp16"]["verdict"] == "FAULT"
    assert "display reset" in (a.out / checks.FAULT).read_text()
    assert not (a.out / checks.NOT_ORDINARY).exists()          # every launch of that check waited


# The kernels' tests skipped without the card: dq's first condition was not read there.
CARD_SKIPPED = {"tests.log": "SKIPPED [12] tests/test_hip_kernels.py:92: needs a ROCm GPU the HIP kernel serves\n"
                             "31 passed, 12 skipped in 3.10s\n"}


@pytest.mark.parametrize("dq, fp16_rc, code, verdicts, not_ordinary", [
    (DQ_REJECTED, 0, 0, ("DO NOT ADOPT", "OPEN"), False),    # the kernels' tests failed: its rejection
    (DQ_BOUND, 0, 3, ("NO VERDICT", "OPEN"), False),         # its launch bound, by its own line: not a fault
    ({**DQ_READ, "logs": CARD_SKIPPED}, 0, 3, ("NO VERDICT", "OPEN"), False),
    ({**DQ_READ, "rc": 2}, 0, 3, ("NOT RUN", "OPEN"), False),
    # An end it did not read itself, launches not all waited for: recorded, and nothing more on the card.
    ({**DQ_READ, "rc": 1}, 0, 3, ("NOT READ", "NOT STARTED"), True),
    # Its exit 4 with its tests ended 2 (pytest's for a collection error, or interrupted): not their failure.
    ({**DQ_REJECTED, "result": {"tests": {"rc": 2}}, "logs": {"tests.log": "1 error in 4.20s\n"}}, 0, 3,
     ("NOT READ", "NOT STARTED"), True),
    (DQ_READ, 1, 3, ("ADOPT", "NOT READ"), False),            # the same of a check whose launches all waited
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


@pytest.mark.parametrize("dq, why", [
    # A test process that died (0xC0000409, a fast fail), or ended with abort()'s 3, which pytest's internal
    # error shares: a crash, whatever its log lost with pytest's capture.
    ({**DQ_REJECTED, "result": {"tests": {"rc": 3221226505}}, "logs": {"tests.log": ""}}, "a crash's"),
    ({**DQ_REJECTED, "result": {"tests": {"rc": 3}}, "logs": {"tests.log": ""}}, "a crash's"),
    # Its timing's worker ended 3 with no line of the launch bound: abort()'s status, not the bound.
    ({**DQ_BOUND, "logs": {"card.log": "64x16 {}\n"}}, "no line of its launch bound"),
    # The tests cut at 20 minutes without waiting for the lock: they take about 20 s.
    ({"rc": 4, "result": {"tests": {"rc": 124}}, "logs": {"tests.log": ""}}, "no wait for the machine's pytest lock"),
])
def test_an_end_of_dq_that_may_be_the_cards_is_a_fault(tmp_path, windows, dq, why):
    a, parts = pause(tmp_path, windows, dq=dq)
    assert R.Pause(a, parts).run() == 5
    assert why in (a.out / checks.FAULT).read_text()
    assert results(a)["parts"]["dq"]["verdict"] == "FAULT" and seen(a, "fp16") is None
    assert (a.out / checks.NOT_ORDINARY).is_file() and (a.out / checks.CARD_DONE).is_file()


@pytest.mark.parametrize("ran", [False, True])
def test_the_dq_tests_cut_waiting_for_the_pytest_lock(tmp_path, windows, monkeypatch, ran):
    """dq_bins.py's exit 4 takes any status of its tests' but 0. Cut at
    their 20 minutes (124) while they waited for the machine's lock, no
    pytest of theirs having run, they did not fail: no verdict, and the
    next check runs. Once their pytest ran (the runner's poll saw it), the
    cut may be a hang on the card: a fault."""
    monkeypatch.setattr(R, "pytest_running", lambda: ran)
    dq = {"rc": 4, "sleep": 1, "result": {"ended": "the kernels' tests ended rc=124", "tests": {"rc": 124}},
          "logs": {"tests.log": LOCK_WAIT}}
    a, parts = pause(tmp_path, windows, dq=dq)
    assert R.Pause(a, parts).run() == (5 if ran else 3)
    p = results(a)["parts"]["dq"]
    assert p["verdict"] == ("FAULT" if ran else "NO VERDICT")
    assert ("may have hung" if ran else "pytest lock") in p["why"]
    assert bool(p.get("tests_pytest_seen")) == ran
    assert (a.out / checks.NOT_ORDINARY).exists() == ran and (seen(a, "fp16") is None) == ran


def test_pytest_running_sees_a_pytest_under_the_runner():
    """The poll's sight of a check's tests: a process under this one whose
    command line runs `-m pytest`, which pytest_locked.py starts once it
    holds the lock."""
    assert not R.pytest_running()
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "-m", "pytest"])
    try:
        for _ in range(100):
            if R.pytest_running():
                break
            time.sleep(0.1)
        assert R.pytest_running()
    finally:
        kill_tree(p, grace_s=2.0)
    assert not R.pytest_running()


def test_abort_stops_a_check_as_an_ordinary_end(tmp_path, windows):
    a, parts = pause(tmp_path, windows, dq={**DQ_READ, "touch": ["ABORT"], "sleep": 60})
    assert R.Pause(a, parts).run() == 2
    r = results(a)
    assert r["parts"]["dq"]["verdict"] == "STOPPED" and seen(a, "fp16") is None
    for name in (checks.OPEN, checks.NOT_ORDINARY, checks.FAULT):
        assert not (a.out / name).exists(), name


def test_a_check_past_the_runners_bound_is_a_fault(tmp_path, windows):
    a, parts = pause(tmp_path, windows, dq={**DQ_READ, "sleep": 60})
    parts[0] = dataclasses.replace(parts[0], cuts_min=(0.02,), overhead_min=0.0)
    assert R.Pause(a, parts).run() == 5
    assert "may have hung" in (a.out / checks.FAULT).read_text()
    assert (a.out / checks.NOT_ORDINARY).exists() and not (a.out / checks.OPEN).exists()


@pytest.mark.parametrize("dq_cuts, ran", [(None, ()), ((5.0,), ("dq",))])
def test_a_check_whose_bound_does_not_fit_does_not_start(tmp_path, windows, dq_cuts, ran):
    """In a pause of 30 minutes, the dq check as registered (82.5) does not
    start; with a bound of 27.5 it runs, and the fp16 check's 61.5 do not
    fit after it."""
    a, parts = pause(tmp_path, windows, pause_min=30.0)
    if dq_cuts:
        parts[0] = dataclasses.replace(parts[0], cuts_min=dq_cuts)
    assert R.Pause(a, parts).run() == 2
    assert tuple(n for n in ("dq", "fp16") if seen(a, n)) == ran
    r = results(a)
    stopped = "fp16" if ran else "dq"
    assert r["parts"][stopped]["verdict"] == "NOT STARTED" and "min left of the pause" in r["parts"][stopped]["why"]


def test_the_users_programs_hold_a_check_back(tmp_path, windows, monkeypatch):
    monkeypatch.setattr(R.Pause, "theirs", lambda self: "a game at 90% of a GPU engine")
    a, parts = pause(tmp_path, windows)
    assert R.Pause(a, parts).run() == 2
    assert seen(a, "dq") is None and "the card is the user's" in results(a)["why"]


def refuse(*args, **kw):
    return {"refused": "no STOP file"}


def hang(*args, **kw):
    raise subprocess.TimeoutExpired(["git", "status"], 60)


@pytest.mark.parametrize("preflight, why", [(refuse, "no STOP file"), (hang, "the checks before the pause failed")])
def test_a_refused_start_runs_nothing_and_leaves_out_reusable(tmp_path, windows, monkeypatch, preflight, why):
    monkeypatch.setattr(checks, "preflight", preflight)
    a, parts = pause(tmp_path, windows)
    assert R.Pause(a, parts).run() == 2
    assert (a.out / checks.ENDED).read_text().startswith(f"2 not started: {why}")
    assert seen(a, "dq") is None and not (a.out / checks.CARD_DONE).exists()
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
    (lambda t: (t.run / "STOP").write_text("LAUNCH_WAIT: a fault of the leg"), "is not the pause's"),
    (lambda t: (t.run / "LAUNCH_WAIT").write_text("x"), "LAUNCH_WAIT stands"),
    (lambda t: (t.run / "LEG_OPEN").write_text("x"), "LEG_OPEN stands"),
    (lambda t: t.w.alive.append("pid 7: python scripts/teach_legs_local.py"), "is alive"),
    (lambda t: setattr(t.w, "starts", 1), "start(s) of the display driver"),
    (lambda t: (t.w.out / RESET).write_text("x"), "display reset(s)"),
    (lambda t: t.monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0"), "HIP_VISIBLE_DEVICES is '0'"),
    (lambda t: t.games.rmdir(), "the simple loop's folder is not at"),
    (lambda t: (t.trees[1][1] / "new.py").write_text("y = 2\n"), "has files changed or added"),
    (lambda t: t.trees.__setitem__(0, ("dq", t.trees[0][1], "0000000")), "not 0000000"),
    (lambda t: t.monkeypatch.setattr(checks, "wheel_status", lambda python, tree: {"error": "x"}),
     "does not serve"),
])
def test_preflight_refuses(tmp_path, machine, monkeypatch, change, refusal):
    monkeypatch.setattr(checks, "wheel_status", lambda python, tree: {"checks": {"GameCore": True}})
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    run, games = tmp_path / "run", tmp_path / "games"
    run.mkdir()
    games.mkdir()
    (run / "STOP").write_text("pause C, 2026-12-19\n")
    machine.out = tmp_path / "out"
    machine.out.mkdir()
    trees = [(name, tmp_path / name, git_tree(tmp_path / name)[:8]) for name in ("dq", "fp16")]
    t = SimpleNamespace(run=run, games=games, w=machine, trees=trees, monkeypatch=monkeypatch)
    if change is not None:
        change(t)
    f = checks.preflight(run, Path(sys.executable), games, t.trees)
    if refusal is None:
        assert f["refused"] is None and set(f["checks"]) == {"dq", "fp16"}
    else:
        assert refusal in (f["refused"] or ""), f["refused"]


def test_check_relaunch(tmp_path, windows, capsys):
    a, _ = pause(tmp_path, windows)
    argv = ["--check-relaunch", "--out", str(a.out), "--run", str(a.run)]
    assert R.main(argv) == 0
    (a.out / checks.OPEN).write_text("2026-12-19 10:00:00\ndq\n")
    assert R.main(argv) == 4 and "Write LAUNCH_WAIT" in capsys.readouterr().out
    (a.run / "LAUNCH_WAIT").write_text("pause C: OPEN stood\n")
    assert R.main(argv) == 0


def test_the_registered_parts_fit_and_name_no_tool_of_the_run():
    """The pause's bound holds both checks' bounds, the runner waits at the
    checks' own level, and no command line of the pause names a tool of the
    run: each check refuses to start while a python process's does
    (two_steps_both_ways.tools_alive reads every one, its parents
    included)."""
    parts = R.registered_parts(R.HOME / "wt" / "dq", R.HOME / "wt" / "fp16", R.GAMES_RUN)
    assert (parts["dq"].bound_min, parts["fp16"].bound_min) == (3 * 20 + 22.5, 27 + 34.5)
    assert sum(p.bound_min for p in parts.values()) <= R.PAUSE_MIN
    assert R.LEVEL_MB == two_steps_both_ways.OTHERS_MB
    runner = ["training/metrics/pause_c_20261219/run_pause_c.py", "--out", str(R.HOME / "wesnoth_runs" /
                                                                                "pause_c_20261219")]
    for line in [runner] + [p.argv(R.RUN, R.HOME / "wesnoth_runs" / "pause_c_20261219") for p in parts.values()]:
        named = [t for t in two_steps_both_ways.RUN_TOOLS if t in " ".join(line)]
        assert not named, (named, line)
