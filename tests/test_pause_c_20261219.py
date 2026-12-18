"""Pause C's runner (training/metrics/pause_c_20261219) on the CPU: its
refusals before anything runs, and its order, markers, bounds and records
with each check replaced by a fake that does as it is told (writes its
reading and logs, prints, touches a file, sleeps, exits), and the card
probe stood in for. Nothing runs on a card: Windows' readings and the
process list are stood in for. The probe itself and --check-relaunch are
in test_pause_c_probe_20261219.py."""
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
import watch  # noqa: E402
from scripts import gpu_yield, local_machine  # noqa: E402
from scripts.local_machine import kill_tree  # noqa: E402

REAL_THEIRS, REAL_CARD_THEIRS = R.Pause.theirs, checks.card_theirs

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
    (out / name).parent.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(body)
if "result" in do:
    (out / "result.json").write_text(json.dumps(do["result"]))
for name in do.get("touch", []):
    (out.parent / name).write_text("x")
print(do.get("print", ""), flush=True)
time.sleep(do.get("sleep", 0))
sys.exit(do.get("rc", 0))
"""
DQ_READ = {"rc": 0, "logs": {"tests.log": "43 passed in 20.12s\n", "card.log": "64x16 {}\n"},
           "result": {"ended": "adopt the checked-out kernel: True", "adopt_new": True, "pad3_better_than_new": False,
                      "bounds": {"launches": 474, "checks": 1896, "violations": 0},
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
# dq_bins.py's exits 2 at 79c2da0e: refusals before a launch, and its stops for the user's programs.
DQ_BOUNDS_REFUSED = {"rc": 2, "result": {"ended": "not run: bounds: q: layout ... (1 in all, result.json's bounds)",
                                         "bounds": {"launches": 474, "checks": 1896, "violations": 1}}}
SHORT = "not run: static shared memory: the runtime's 14000 bytes, under the 14784 its source declares"
DQ_LDS_SHORT = {"rc": 2, "logs": {"guard_timing/refused.json": json.dumps({"part": "the timing", "why": SHORT})},
                "result": {"ended": f"{SHORT} (the timing; card.log)", "tests": {"rc": 0, "refused": None},
                           "timing": {"rc": 2, "display_resets": 0, "refused": SHORT}}}
DQ_MODES = {"rc": 2, "print": "not run: every part waits for every launch, and these would not: {...}"}
DQ_THEIRS_TIMING = {"rc": 2, "result": {"ended": "stopped during the timing: the card is the user's",
                                        "tests": {"rc": 0}, "timing": {"rc": None, "refused": None}}}
DQ_THEIRS_START = {"rc": 2, "print": "not started, the card is the user's (a game at 90% of a GPU engine)"}
LOCK_WAIT = "pytest_locked: another pytest holds the lock; waiting\n"
RESET = "RESET_SEEN"           # a fake that touches this in --out stands for a display reset logged while it ran


@pytest.fixture
def machine(monkeypatch):
    """Windows' readings and the process list stood in for: a display
    reset is counted once a file RESET_SEEN stands in the pause's folder
    (`w.out`), `w.starts` starts of the driver, `w.alive` the tools
    alive, `w.theirs` the card's counters (checks.card_theirs); `w.reads`
    notes, at each reading of the resets, whether CARD_DONE stood."""
    w = SimpleNamespace(out=None, starts=0, alive=[], reads=[], theirs=None)

    def resets(t0, strict=False):
        if w.out is None:
            return 0
        w.reads.append((w.out / checks.CARD_DONE).exists())
        return 1 if (w.out / RESET).exists() else 0

    for module in (checks, R):
        monkeypatch.setattr(module, "display_resets_since", resets)
        monkeypatch.setattr(module, "display_driver_starts_since", lambda t0: w.starts)
    monkeypatch.setattr(checks, "tools_alive", lambda names=checks.RUN_TOOLS: list(w.alive))
    monkeypatch.setattr(checks, "card_theirs", lambda timeout_s=checks.COUNTERS_TIMEOUT_S: w.theirs)
    return w


@pytest.fixture
def windows(machine, monkeypatch):
    """`machine`, with the checks before the pause passed, the card free
    of the user's programs, no settling, and the card probe stood in for:
    it reads right unless `w.probe_ok` is False (then it ends 1, or as
    `w.probe_end` says: its rc, why, survivors and the text of its log),
    and notes in `w.probes` whether OPEN stood while it ran."""
    machine.probe_ok, machine.probes, machine.probe_end = True, [], {}

    def probe(python, log, device="cuda", timeout_s=checks.PROBE_TIMEOUT_S, script=checks.PROBE):
        machine.probes.append({"log": log.name, "open": (log.parent / checks.OPEN).exists(), "t": time.time()})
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
    a = SimpleNamespace(out=w.out, run=run, games_run=games, python=Path(sys.executable), pause_min=R.PAUSE_MIN)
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
    # The probe once, before the first check, then dq, then fp16; OPEN stands around each part on the card.
    assert [p["log"] for p in windows.probes] == [checks.BASELINE_PROBE_LOG]
    assert windows.probes[0]["t"] < dq["t"] < fp16["t"]
    assert windows.probes[0]["open"] and dq["open"] and fp16["open"]
    # Each check's own process waits at every launch, and none at copies only.
    for check in (dq, fp16):
        assert check["env"] == {"AMD_SERIALIZE_KERNEL": "3", "AMD_SERIALIZE_COPY": None}
    assert dq["argv"][:3] == ["card", "--run", str(a.run)] and dq["argv"][-2:] == ["--cut-min", "8"]
    assert "--wait-copies-only" not in dq["argv"]
    assert fp16["argv"][-3:] == ["--rounds", "609", "1027"]
    assert r["parts"]["dq"]["tests_summary"] == "43 passed in 20.12s"
    assert r["parts"]["dq"]["bounds"] == {"launches": 474, "checks": 1896, "violations": 0, "refused": None}
    assert r["parts"]["dq"]["cut_min"] == R.DQ_BOUND_MIN
    for name in (checks.OPEN, checks.NOT_ORDINARY, checks.FAULT):
        assert not (a.out / name).exists(), name
    # CARD_DONE as soon as the last check's processes are gone, before the one reading of Windows since the pause
    # began; before it, the reads before dq, after dq, and before fp16.
    assert "no process of its parts lives" in (a.out / checks.CARD_DONE).read_text()
    assert windows.reads == [False, False, False, True], windows.reads
    # The pause's clock, from the runner's start: the line the session reads its bound from.
    clock_line = next(x for x in (a.out / "runner.log").read_text().splitlines() if "pause C started at" in x)
    assert f"CARD_DONE must stand by {r['card_done_by']}" in clock_line and f"ENDED by {r['ended_by']}" in clock_line
    started, done_by, ended_by = (time.mktime(time.strptime(r[k], "%Y-%m-%d %H:%M:%S"))
                                  for k in ("started", "card_done_by", "ended_by"))
    assert done_by - started == 60 * R.PAUSE_MIN == 60 * 36 and ended_by - done_by == 60 * R.AFTER_MIN == 120
    assert (a.out / checks.ENDED).read_text().startswith("0 read")
    summary = (a.out / "summary.txt").read_text()
    assert "dq (fix/dq-serialized at 79c2da0e" in summary and "Nothing of this pause asks for LAUNCH_WAIT" in summary
    assert "the card probe before the checks: read right" in summary
    assert checks.relaunch_check(a.out, a.run) == []


def test_dq_runs_from_dq2_at_79c2da0e():
    """The dq check runs from fix/dq-serialized at 79c2da0e in wt/dq2,
    whose every part waits for every launch, with --cut-min 8."""
    a = R.parser().parse_args([])
    assert a.dq_worktree == R.HOME / "wt" / "dq2" and a.fp16_worktree == R.HOME / "wt" / "fp16"
    assert a.python == R.HOME / "venvs" / "wesnoth_rocm" / "Scripts" / "python.exe"
    parts = R.registered_parts(a.dq_worktree, a.fp16_worktree, a.games_run)
    assert (parts["dq"].branch, parts["dq"].commit) == ("fix/dq-serialized", "79c2da0e")
    assert (parts["fp16"].branch, parts["fp16"].commit) == ("feature/fp16-trunk-weights", "1b213ef2")
    argv = parts["dq"].argv(R.RUN, a.out)
    assert argv[argv.index("--group-dir") + 1] == str(R.HOME / "wt" / "dq2" / "training" / "metrics" /
                                                     "dq_bins_20261218" / "step3880")
    assert argv[argv.index("--cut-min") + 1] == "8" and "--wait-copies-only" not in argv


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
    assert not watch.FAULT_TEXT.search('{"old": {"d64": {"resident_blocks": "hipError 98"}}}')
    assert watch.FAULT_TEXT.search("RuntimeError: hipModuleLaunchKernel returned hipError 719")


def test_a_display_reset_during_fp16_is_a_fault_and_not_ordinary(tmp_path, windows):
    """Every part on the card holds OPEN, so an end of fp16 not read as
    ordinary is recorded too (c4edab5f recorded only dq's)."""
    a, parts = pause(tmp_path, windows, fp16={**FP16_READ, "touch": [RESET]})
    assert R.Pause(a, parts).run() == 5
    r = results(a)
    assert r["parts"]["dq"]["verdict"] == "ADOPT" and r["parts"]["fp16"]["verdict"] == "FAULT"
    assert "display reset" in (a.out / checks.FAULT).read_text()
    # The last part's resets are read once, after CARD_DONE, since the pause began (`Pause.windows_after`).
    assert "fp16: Windows since the pause began: 1 display reset(s)" in (a.out / checks.NOT_ORDINARY).read_text()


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


def test_a_hip_error_seen_while_a_part_runs_ends_it_at_once(tmp_path, windows):
    """The runner reads what a running part's logs gained at each poll: a
    HIP error's text there ends the part at once, as a fault, where the
    part itself would go on launching (a library that catches the error and
    logs it)."""
    dq = {**DQ_READ, "logs": {"card.log": "hip distance attention backward unavailable on cuda:0: HIP error: an "
                                          "illegal memory access was encountered\n"}, "sleep": 60}
    a, parts = pause(tmp_path, windows, dq=dq)
    t0 = time.monotonic()
    assert R.Pause(a, parts).run() == 5
    assert time.monotonic() - t0 < 20
    assert "card.log names a HIP error" in (a.out / checks.FAULT).read_text()
    assert "names a HIP error" in results(a)["parts"]["dq"]["hip_seen"] and seen(a, "fp16") is None


CHILD = ("import subprocess, sys, time; d = subprocess.DEVNULL; "
         "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)', sys.argv[1]], stdin=d, stdout=d, "
         "stderr=d); time.sleep(60)")


def test_a_part_whose_processes_outlive_it_leaves_no_card_done(tmp_path, windows, monkeypatch):
    """A part's process that does not end when its tree is killed (stood in
    for: only the root is killed, as when a launcher dies and the
    interpreter under it is stuck in the driver) is a fault, and CARD_DONE
    is not written."""
    psutil = pytest.importorskip("psutil")
    monkeypatch.setattr(local_machine, "kill_tree", lambda p, grace_s=10.0: (p.kill(), p.wait()))
    a, parts = pause(tmp_path, windows, fp16={"rc": 0})
    script = parts[1].worktree / parts[1].script
    script.write_text(f"import sys\nsys.argv[1:] = [{str(a.out)!r}]\n" + CHILD, encoding="utf-8")
    fp16 = dataclasses.replace(parts[1], bound_min=0.05)
    try:
        assert R.Pause(a, [parts[0], fp16]).run() == 5
        r = results(a)
        left = [int(x.split(":")[0].split()[1]) for x in r["parts"]["fp16"]["alive_after_its_end"]]
        assert left and all(psutil.pid_exists(pid) for pid in left)
        assert "still alive after its end" in (a.out / checks.FAULT).read_text()
        assert not (a.out / checks.CARD_DONE).exists() and r["parts"]["fp16"]["verdict"] == "FAULT"
    finally:
        end_naming(a.out)


def test_a_process_under_the_runner_from_before_a_part_is_not_the_parts(tmp_path, windows):
    """Only the processes a part started are counted after its end: one
    the runner had under it before the part began (on Linux, a
    multiprocessing resource tracker of the process) is not the part's."""
    before = sleeper()
    try:
        time.sleep(0.5)
        a, parts = pause(tmp_path, windows, dq={**DQ_READ, "sleep": 1})      # polled while it runs
        assert R.Pause(a, parts).run() == 0
        assert (a.out / checks.CARD_DONE).is_file() and not (a.out / checks.FAULT).exists()
    finally:
        kill_tree(before, grace_s=2.0)


def test_the_reading_after_card_done_is_bounded(tmp_path, windows, monkeypatch):
    """ENDED stands within AFTER_MIN of CARD_DONE: Windows' reading after
    it is given up past AFTER_READ_S, and a count of the resets not read is
    counted as one."""
    monkeypatch.setattr(R, "AFTER_READ_S", 0.5)
    real = checks.card_history

    def history(since):
        if (windows.out / checks.CARD_DONE).exists():
            time.sleep(3)
            return {"display_resets": 0, "driver_starts": 0, "why": None}
        return real(since)

    monkeypatch.setattr(checks, "card_history", history)
    a, parts = pause(tmp_path, windows)
    assert R.Pause(a, parts[:1]).run() == 5
    done, ended = ((a.out / n).stat().st_mtime for n in (checks.CARD_DONE, checks.ENDED))
    assert ended - done < 2.5
    assert "not read within 0.5 s" in (a.out / checks.FAULT).read_text()
    assert results(a)["parts"]["dq"]["verdict"] == "FAULT"


@pytest.mark.parametrize("when", ["start", "before fp16"])
def test_counters_that_cannot_be_read_take_the_card_for_the_users(tmp_path, windows, monkeypatch, when):
    """scripts/gpu_yield.py reads a counter that timed out or failed as no
    use and no memory: the runner's reading takes that for the user's card,
    and starts nothing on it."""
    monkeypatch.setattr(R.Pause, "theirs", REAL_THEIRS)
    monkeypatch.setattr(checks, "card_theirs", REAL_CARD_THEIRS)
    monkeypatch.setattr(R, "THEIRS_AGAIN_S", 0.0)
    a, parts = pause(tmp_path, windows)

    def unread() -> bool:
        return when == "start" or seen(a, "dq") is not None

    monkeypatch.setattr(gpu_yield, "gpu_use_by_pid", lambda timeout_s=60.0: {} if unread() else {1: 0.0})
    monkeypatch.setattr(gpu_yield, "gpu_memory",
                        lambda timeout_s=60.0: ({}, {}) if unread() else ({"0x0_0x1": 100.0}, {}))
    assert R.Pause(a, parts).run() == 2
    could_not = "its counters could not be read (the engines' time and the adapters' memory)"
    if when == "start":
        assert (a.out / checks.ENDED).read_text().startswith(f"2 not started: the card is the user's ({could_not}")
        assert not windows.probes and seen(a, "dq") is None
    else:
        r = results(a)
        assert r["parts"]["dq"]["verdict"] == "ADOPT" and r["parts"]["fp16"]["verdict"] == "NOT STARTED"
        assert could_not in r["parts"]["fp16"]["why"] and seen(a, "fp16") is None


@pytest.mark.parametrize("engines, memory, why", [
    ({1: 0.0}, ({"a": 100.0}, {}), None),
    ({}, ({"a": 100.0}, {}), "could not be read (the engines' time)"),
    ({1: 0.0}, ({}, {}), "could not be read (the adapters' memory)"),
    ({1: 90.0}, ({}, {}), "at 90% of a GPU engine"),
    ({1: 0.0}, ({"a": 4000.0}, {}), "hold 4,000 MB"),
])
def test_card_theirs_fails_closed(monkeypatch, engines, memory, why):
    monkeypatch.setattr(gpu_yield, "gpu_use_by_pid", lambda timeout_s=60.0: engines)
    monkeypatch.setattr(gpu_yield, "gpu_memory", lambda timeout_s=60.0: memory)
    got = checks.card_theirs()
    assert (got is None) if why is None else (why in got), got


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


def test_a_check_past_its_bound_is_a_fault(tmp_path, windows):
    a, parts = pause(tmp_path, windows, dq={**DQ_READ, "sleep": 60})
    parts[0] = dataclasses.replace(parts[0], bound_min=0.02)
    assert R.Pause(a, parts).run() == 5
    assert "its bound of 0.02 min): killed, it may have hung" in (a.out / checks.FAULT).read_text()
    assert (a.out / checks.NOT_ORDINARY).exists() and not (a.out / checks.OPEN).exists()


def test_a_part_alive_at_the_pauses_bound_is_killed_as_a_fault(tmp_path, windows, monkeypatch):
    """fp16 is cut at what is left of the pause, less KILL_RESERVE_MIN for
    run_tool's git calls and the kill's graces, and read as a fault;
    CARD_DONE stands within the pause's bound."""
    monkeypatch.setattr(R, "PROBE_MIN", 0.0)
    monkeypatch.setattr(R, "KILL_RESERVE_MIN", 0.5)
    a, parts = pause(tmp_path, windows, fp16={**FP16_READ, "sleep": 60}, pause_min=0.6)
    fp16 = dataclasses.replace(parts[1], needs_min=0.0)
    t0 = time.time()
    assert R.Pause(a, [fp16]).run() == 5
    assert "what was left of the pause's 0.6 min): killed, it may have hung" in (a.out / checks.FAULT).read_text()
    done = time.mktime(time.strptime((a.out / checks.CARD_DONE).read_text()[:19], "%Y-%m-%d %H:%M:%S"))
    assert done - t0 < 0.6 * 60


@pytest.mark.parametrize("pause_min, ran", [(10.0, ()), (18.0, ("dq",)), (21.0, ("dq", "fp16"))])
def test_a_part_starts_only_with_its_minutes_left(tmp_path, windows, pause_min, ran):
    """The probe and dq need 17.8 minutes, fp16 20. In 10 nothing runs, not
    even the probe; in 18 dq runs and CARD_DONE stands as soon as its
    processes are gone, since fp16 cannot follow, and fp16's minutes are
    read before any query of Windows; in 21 fp16 runs, cut at what is left
    less KILL_RESERVE_MIN."""
    assert 17.0 < R.PROBE_MIN + R.DQ_BOUND_MIN + R.KILL_RESERVE_MIN < 18.0
    a, parts = pause(tmp_path, windows, pause_min=pause_min)
    assert R.Pause(a, parts).run() == (0 if len(ran) == 2 else 2)
    assert tuple(n for n in ("dq", "fp16") if seen(a, n)) == ran
    assert bool(windows.probes) == bool(ran)
    r = results(a)
    left_out = [n for n in ("dq", "fp16") if n not in ran]
    assert all(r["parts"][n]["verdict"] == "NOT STARTED" for n in left_out)
    if left_out:
        assert "min left of the pause's" in r["parts"][left_out[0]]["why"]
    if ran == ("dq",):
        assert windows.reads == [False, True], windows.reads    # before dq, then once after CARD_DONE
    if "fp16" in ran:
        assert R.FP16_NEEDS_MIN - R.KILL_RESERVE_MIN < r["parts"]["fp16"]["cut_min"] <= 21.0 - R.KILL_RESERVE_MIN
    assert (a.out / checks.CARD_DONE).is_file()


def test_the_users_programs_at_the_start_end_it_at_once(tmp_path, windows, monkeypatch):
    """Nothing runs, not even the probe; the start is a refusal, whose
    folder the next start may take."""
    monkeypatch.setattr(R.Pause, "theirs", lambda self: "a game at 90% of a GPU engine")
    a, parts = pause(tmp_path, windows)
    assert R.Pause(a, parts).run() == 2
    assert (a.out / checks.ENDED).read_text().startswith("2 not started: the card is the user's (a game at 90%")
    assert "departure 12's move goes alone" in results(a)["why"]
    assert not windows.probes and seen(a, "dq") is None and not (a.out / checks.CARD_DONE).exists()
    assert checks.prepare_out(a.out) is None and list(a.out.glob("refused_*"))


def test_the_users_programs_before_fp16_end_it_ordinarily(tmp_path, windows, monkeypatch):
    calls = []

    def theirs(self):
        calls.append(1)
        return "other programs hold 4,000 MB of the card's memory" if len(calls) > 2 else None

    monkeypatch.setattr(R.Pause, "theirs", theirs)
    a, parts = pause(tmp_path, windows)
    assert R.Pause(a, parts).run() == 2
    r = results(a)
    assert r["parts"]["dq"]["verdict"] == "ADOPT" and r["parts"]["fp16"]["verdict"] == "NOT STARTED"
    assert "fp16: not started, the card is the user's" in r["parts"]["fp16"]["why"] and seen(a, "fp16") is None
    assert not (a.out / checks.NOT_ORDINARY).exists() and (a.out / checks.CARD_DONE).is_file()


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


def sleeper(*args: str) -> subprocess.Popen:
    """A python process that sleeps with `args` in its command line."""
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", *args],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def end_naming(folder: Path) -> None:
    """Kills every python process that names `folder` (a test's leftovers)."""
    psutil = pytest.importorskip("psutil")
    for line in watch.survivors({}, (str(folder),), "\0"):
        try:
            psutil.Process(int(line.split(":")[0].split()[1])).kill()
        except psutil.NoSuchProcess:
            pass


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


def refuse(*args, **kw):
    return {"refused": "no STOP file"}


def hang(*args, **kw):
    raise subprocess.TimeoutExpired(["git", "status"], 20)


@pytest.mark.parametrize("preflight, why", [(refuse, "no STOP file"), (hang, "the checks before the pause failed")])
def test_a_refused_start_runs_nothing_and_leaves_out_reusable(tmp_path, windows, monkeypatch, preflight, why):
    monkeypatch.setattr(checks, "preflight", preflight)
    a, parts = pause(tmp_path, windows)
    assert R.Pause(a, parts).run() == 2
    assert (a.out / checks.ENDED).read_text().startswith(f"2 not started: {why}")
    assert seen(a, "dq") is None and not windows.probes and not (a.out / checks.CARD_DONE).exists()
    # The relaunch check's probe log beside a refused start does not hold the folder.
    assert R.main(["--check-relaunch", "--out", str(a.out), "--run", str(a.run)]) == 0
    assert (a.out / checks.RELAUNCH_PROBE_LOG).is_file()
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


def test_the_bound_holds_on_every_path():
    """README.md, "The bound", from the timeouts in the code: the pause is
    launched within 4 minutes of the run's session's "stopped", CARD_DONE
    stands within PAUSE_MIN of the launch, ENDED within AFTER_MIN more, and
    the relaunch check ends within RELAUNCH_MIN of ENDED, so within 45
    minutes of "stopped" (condition 5). Windows' queries in
    scripts/local_machine.py: the resets' two of 120 s, the driver's one of
    120 s; the card's counters (checks.card_theirs): two of
    COUNTERS_TIMEOUT_S a reading, read twice THEIRS_AGAIN_S apart when they
    say the card is the user's."""
    assert 4 + R.PAUSE_MIN + R.AFTER_MIN + R.RELAUNCH_MIN == 45
    assert (R.PAUSE_MIN, R.AFTER_MIN, R.RELAUNCH_MIN) == (36, 2, 3)
    windows_s = 2 * 120 + 120
    counters_s = 2 * (2 * checks.COUNTERS_TIMEOUT_S) + R.THEIRS_AGAIN_S
    preflight_s = 6 * checks.GIT_TIMEOUT_S + 2 * checks.WHEEL_TIMEOUT_S + windows_s
    # With every query at its timeout, the reads before dq (the checks, the counters, the probe and its settle,
    # then the reads again before dq) end inside the bound: dq then starts only if its 15.5 minutes are left, and
    # CARD_DONE follows at once if not.
    before_dq_s = preflight_s + counters_s + 60 * R.PROBE_MIN + windows_s + counters_s
    assert before_dq_s < 60 * R.PAUSE_MIN
    # After a part another may follow (fp16's 20 minutes left), the reads before it (the settle, the part's
    # strict resets and the driver's starts, the recheck's history, the counters) end before the pause's bound:
    # CARD_DONE then stands in time whether fp16 starts or not. With fewer left, it is written as soon as dq's
    # processes are gone, and fp16's minutes are read before any query.
    gap_s = R.SURVIVOR_WAIT_S + R.SETTLE_S + windows_s + windows_s + counters_s
    assert gap_s < 60 * (R.FP16_NEEDS_MIN - R.KILL_RESERVE_MIN)
    # A part's cut leaves room for run_tool's two git calls of 30 s, made before its cut's clock starts, for
    # kill_tree's two graces of 10 s after it, and for the wait for its processes to be gone, with 2 s for the
    # process lists.
    assert 2 * 30 + 2 * 10 + R.SURVIVOR_WAIT_S + 2 <= 60 * R.KILL_RESERVE_MIN
    # After CARD_DONE: the settle, the one reading of Windows given up past AFTER_READ_S, 10 s for the records.
    assert R.SETTLE_S + R.AFTER_READ_S + 10 <= 60 * R.AFTER_MIN == checks.AFTER_CARD_DONE_S
    assert checks.ENDED_WAIT_S > checks.AFTER_CARD_DONE_S
    # The relaunch check from ENDED: the counters read once, the probe cut and ended, 10 s for the process lists.
    assert 2 * checks.COUNTERS_TIMEOUT_S + checks.PROBE_TIMEOUT_S + 2 * checks.PROBE_GRACE_S + 10 <= 60 * R.RELAUNCH_MIN
    # Each part of dq is cut at 8 minutes, dq at 14 (about 5 expected); fp16 needs 20 (about 12 to 13 expected).
    assert (R.DQ_CUT_MIN, R.DQ_BOUND_MIN, R.FP16_NEEDS_MIN) == (8, 14, 20)


def test_no_command_line_of_the_pause_names_a_tool_of_the_run():
    """The runner waits at the checks' own level, and no command line of
    the pause names a tool of the run: each check refuses to start while a
    python process's does (two_steps_both_ways.tools_alive reads every one,
    its parents included)."""
    parts = R.registered_parts(R.HOME / "wt" / "dq2", R.HOME / "wt" / "fp16", R.GAMES_RUN)
    assert checks.LEVEL_MB == two_steps_both_ways.OTHERS_MB
    out = R.HOME / "wesnoth_runs" / "pause_c_20261219"
    runner = ["training/metrics/pause_c_20261219/run_pause_c.py", "--out", str(out)]
    probe = [str(R.ROCM), "-I", str(checks.PROBE), "--device", "cuda"]
    for line in [runner, probe] + [p.argv(R.RUN, out) for p in parts.values()]:
        named = [t for t in two_steps_both_ways.RUN_TOOLS if t in " ".join(line)]
        assert not named, (named, line)
