"""Pause E's bound, checks before the pause, environment and hold on the
CPU (training/metrics/pause_e_20261219, README.md "The bound"): the
arithmetic from the code's constants, the order test's own worst case
against the runner's cut, the timeouts it counts read from the modules,
note 3's code at 51280120 as the runner reads it (where this clone holds
that commit), the checks before the pause (`preflight`), the GPU runtimes'
variables taken out (`clean_environ`), and the order test's process list
passing over the pause's runner, its ancestor, with real processes.
Nothing runs on a card."""
from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import test_pause_e_20261219 as H                  # the harness
from scripts import gpu_yield, local_machine
from test_pause_e_20261219 import RESET, R, checks, environ_kept, machine  # noqa: F401
from training.metrics.pause_a_20261218 import checks as A
from training.metrics.pause_e_20261219 import e_readings

ROOT = Path(__file__).resolve().parent.parent
NOTE3 = "51280120"
# The names note 3's check_marks.py adds to pause A's list (its RUN_TOOLS, check_marks.py:75-76 at 51280120): the
# list run_order_tests.py refuses to start beside (`refusal`, through pause A's tools_alive).
NOTE3_ADDED = ("run_pause_", "card_probe", "one_group_old_new", "run_order_tests", "order_test_more", "speed_check")


def test_the_bound_holds_on_every_path():
    """README.md, "The bound", from the timeouts in the code: launched
    within 3 minutes of the run's session's "stopped", 1 more for the
    runner's start and the session's noticing ENDED, CARD_DONE within
    PAUSE_MIN of the runner's start, ENDED within AFTER_MIN more, the
    relaunch check within RELAUNCH_MIN: 45 minutes (condition 5). The order
    test's own cuts do not bound it within the pause; the runner's does."""
    assert 3 + 1 + R.PAUSE_MIN + R.AFTER_MIN + R.RELAUNCH_MIN == 45
    assert (R.PAUSE_MIN, R.AFTER_MIN, R.RELAUNCH_MIN) == (36, 2, 3)
    windows_s = 2 * 120 + 120                       # the resets' two queries, the driver's one
    counters_s = 2 * (2 * checks.COUNTERS_TIMEOUT_S) + R.THEIRS_AGAIN_S
    ended_s = 2 * checks.CALL_GRACE_S + 0.5         # a git call's process tree ended (pause C's bounded_run)
    # One worktree: two git calls in worktree_problem and one for its head; no wheel (the order test imports none).
    preflight_s = 3 * (checks.GIT_TIMEOUT_S + ended_s) + windows_s
    assert preflight_s == 433.5                     # 7.2 minutes
    # Every query answering just short of its timeout: the probe needs PROBE_MIN + ORDER_NEEDS_MIN left, which the
    # checks and the counters leave no room for; were it run, the reads again before the order test leave less than
    # its 30.5. Either way nothing more starts and CARD_DONE follows at once.
    assert 60 * R.PAUSE_MIN - (preflight_s + counters_s) < 60 * (R.PROBE_MIN + R.ORDER_NEEDS_MIN)
    before_order_s = preflight_s + counters_s + 60 * R.PROBE_MIN + windows_s + counters_s
    assert before_order_s == 1113.5 and 60 * R.PAUSE_MIN - before_order_s < 60 * R.ORDER_NEEDS_MIN
    # Started with ORDER_NEEDS_MIN left, the order test is cut at ORDER_BOUND_MIN; KILL_RESERVE_MIN holds run_tool's
    # two git calls of 30 s, kill_tree's two graces of 10 s, the wait for its processes and 2 s for the lists.
    assert R.ORDER_NEEDS_MIN == R.ORDER_BOUND_MIN + R.KILL_RESERVE_MIN == 30.5
    assert 2 * 30 + 2 * 10 + R.SURVIVOR_WAIT_S + 2 <= 60 * R.KILL_RESERVE_MIN
    # After CARD_DONE: the settle, the one reading of Windows given up past AFTER_READ_S, 10 s for the records.
    assert R.SETTLE_S + R.AFTER_READ_S + 10 <= 60 * R.AFTER_MIN == checks.AFTER_CARD_DONE_S
    assert checks.ENDED_WAIT_S > checks.AFTER_CARD_DONE_S
    # The relaunch check from ENDED: the counters read once, the probe cut and ended, 10 s for the process lists.
    assert 2 * checks.COUNTERS_TIMEOUT_S + checks.PROBE_TIMEOUT_S + 2 * checks.PROBE_GRACE_S + 10 <= 60 * R.RELAUNCH_MIN
    # run_order_tests.py's worst case: its nine processes (four settings of two programs, and the reduction under the
    # API log), each at its cut with a poll of the user's programs begun just short of it, killed, settled (all but
    # k3's two) and read by Windows at its queries' timeouts, after its start: 133 minutes, past the pause. So the
    # runner's cut is what bounds it, and a cut is a fault.
    assert R.ORDER_PROCESSES == 4 * 2 + 1 and R.ORDER_UNWAITED == R.ORDER_PROCESSES - 2
    assert sum(R.ORDER_EACH_S.values()) == 360 + 120 + 20 + 240 + 120 == 860.0
    assert R.ORDER_LATEST_S == 160 + 9 * 860 + 7 * 10 == 7970.0
    assert R.ORDER_LATEST_S > 60 * R.ORDER_BOUND_MIN
    # One program's own latest end, its start's included, lies within the cut: a program that hangs is cut and read
    # as a fault by the order test itself (FAULT, LAUNCH_WAIT), unless the runner's cut comes first.
    assert R.ORDER_START_S + sum(R.ORDER_EACH_S.values()) + R.ORDER_SETTLE_S < 60 * R.ORDER_BOUND_MIN
    # The cut is about twice the estimate's top, and in the usual course (the checks, the counters and the probe in
    # about a minute) the order test starts with about 35 minutes left, so its cut is 29, not what is left.
    assert R.ORDER_BOUND_MIN >= 1.9 * R.ORDER_EXPECTED_MIN[1] and R.PAUSE_MIN - 1.0 - R.ORDER_NEEDS_MIN > 4.0
    # No reading of Windows by the poll starts within its two queries' time of the cut.
    assert 2 * checks.EVENTS_QUERY_S == 10.0 and checks.EVENTS_QUERY_S < 60 * R.KILL_RESERVE_MIN


def test_the_order_tests_own_timeouts_are_the_codes():
    """The timeouts ORDER_EACH_S and ORDER_START_S count, read from the
    modules run_order_tests.py imports (the same functions at 51280120:
    test_note3s_code_at_51280120_is_what_the_runner_reads): GpuYield's two
    samplers, kill_tree's graces, the two queries of Windows' logs; and
    run_tool's git calls and kill, which the runner's reserve counts."""
    for sampler in (gpu_yield.gpu_use_by_pid, gpu_yield.gpu_memory):
        assert inspect.signature(sampler).parameters["timeout_s"].default == 60.0
    defaults = inspect.signature(gpu_yield.GpuYield.__init__).parameters
    assert defaults["sample"].default is gpu_yield.gpu_use_by_pid
    assert defaults["memory_sample"].default is gpu_yield.gpu_memory
    busy = inspect.getsource(gpu_yield.GpuYield.busy_now)
    assert "self._sample()" in busy and "self._memory_sample()" in busy
    assert inspect.signature(local_machine.kill_tree).parameters["grace_s"].default == 10.0
    resets = inspect.getsource(local_machine.display_resets_since)
    assert "for _ in range(2)" in resets and "timeout=120" in resets
    assert "timeout=120" in inspect.getsource(local_machine.display_driver_starts_since)
    assert inspect.getsource(local_machine.code_version).count("timeout=30") == 2
    assert "poll() if poll is not None and time.monotonic() < deadline" in inspect.getsource(local_machine.run_tool)


def note3_file(path: str) -> str:
    """`path` at note 3's commit; the test skips where this clone lacks it (CI's checkout holds one commit)."""
    has = subprocess.run(["git", "cat-file", "-e", f"{NOTE3}^{{commit}}"], cwd=ROOT, capture_output=True)
    if has.returncode:
        pytest.skip(f"note 3's commit {NOTE3} is not in this clone")
    return subprocess.run(["git", "show", f"{NOTE3}:{path}"], cwd=ROOT, capture_output=True, check=True,
                          encoding="utf-8").stdout


def test_note3s_code_at_51280120_is_what_the_runner_reads():
    """What the runner counts and reads of note 3's code, against the code
    at 51280120: the order test's cuts, polls and settles (ORDER_EACH_S),
    its nine processes, its LEG_OPEN's text (e_readings.LEG_WHAT), its
    lines for exit 2 (THEIRS, "stopped before"), its exits, its marks in
    the run's folder, its list of programs, its verdicts and its bar; and
    the functions of scripts/ it imports, the same as here."""
    src = note3_file("training/metrics/no_drain_20261219/run_order_tests.py")
    for line in ("CUT_MIN = 6.0", "poll_s: float = 30.0", "policy = GpuYield(threshold=25.0, memory_mb=OTHERS_MB)",
                 'if "AMD_SERIALIZE_KERNEL" not in LABELS[label]:\n            time.sleep(SETTLE_S)',
                 'run["resets"], run["starts"] = resets(t0, strict=True), starts(t0)', "LABELS = order_verdict.LABELS",
                 'PROGRAMS = {"order_test": WAIT_CAUSE / "order_test.py", "more": HERE / "order_test_more.py"}',
                 'LOGGED = ("k0nosdma", "reduce_log")', 'print(f"not started: {why}")\n        return 2',
                 "print(f\"not started, the card is the user's ({why})\")\n        return 2",
                 '_said(f"stopped before {stem}: {why}", close_marks(a.out, a.run, leg))\n            return 2',
                 "_said(f\"{stem}: {'stopped (' + run['stopped'] + ')' if run['stopped'] else 'not run'} ({stem}.log)\"",
                 "            return 5\n", 'return 0 if v["verdict"] == "PASS" else 1',
                 '"display_drivers_began": drivers_began, "display_drivers": drivers()}'):
        assert line in src, line
    what = next(x for x in src.splitlines() if "f\"the extended order test (" in x).strip()
    assert what == 'f"the extended order test (training/metrics/no_drain_20261219/run_order_tests.py, out {a.out})",'
    assert e_readings.LEG_WHAT.fullmatch(what[2:-2].replace("{a.out}", "C:/x/pause_e/order"))
    assert e_readings.THEIRS.match("not started, the card is the user's (x)")
    assert e_readings.THEIRS.match("k0nosdma.more: stopped (other programs hold 4,000 MB) (k0nosdma.more.log)")
    # A display driver it cannot read is a refusal ("not started: ...", read as NOT RUN), and its lines print escaped.
    assert 'if why is None and drivers_began is None:\n        why = ("the display driver cannot be read' in src
    assert src.index("drivers_began = drivers()") < src.index('print(f"not started: {why}")') < src.index("keep_awake()")
    assert "    safe_stdout()\n    why = refusal(a)" in src
    marks = note3_file("training/metrics/no_drain_20261219/check_marks.py")
    # Its STOP check as pause E's (e_readings.stop_is_the_pauses): the prefix, then no letter or digit.
    assert "if not text.startswith(prefix) or text[len(prefix):len(prefix) + 1].isalnum():" in marks
    added = ", ".join(f'"{t}"' for t in NOTE3_ADDED[:4]) + ",\n" + " " * 34 + ", ".join(f'"{t}"' for t in NOTE3_ADDED[4:])
    assert f"RUN_TOOLS = _pause_a.RUN_TOOLS + ({added})" in marks
    for line in ("SETTLE_S = 10.0", 'OPEN, FAULT, STOP = "OPEN", "FAULT", "STOP"',
                 "text = f\"{time.strftime('%Y-%m-%d %H:%M:%S')}\\n{what}\\n\"", 'with open(Path(run) / LEG_OPEN, "xb")',
                 '(Path(out) / FAULT).write_text(text + "\\n", encoding="utf-8")',
                 'with open(Path(run) / LAUNCH_WAIT, "a", encoding="utf-8") as f:\n        f.write(text + "\\n")'):
        assert line in marks, line
    rule = note3_file("training/metrics/no_drain_20261219/order_verdict.py")
    for line in ('LABELS = {"k3": {"AMD_SERIALIZE_KERNEL": "3"}, "k0c3": {"AMD_SERIALIZE_COPY": "3"},\n'
                 '          "k0nosdma": {"PAL_DISABLE_SDMA": "1"}, "k0": {}}', 'PROGRAMS = ("order_test", "more")',
                 "F_BYTES, F_BAR_MS = 16 << 20, 200.0", 'return {"verdict": "INCOMPLETE", "problems": problems}',
                 'word = "PASS"', 'word = "NOT INFORMATIVE"', 'word = "FAIL"'):
        assert line in rule, line
    assert e_readings.F_BYTES == 16 << 20 and e_readings.MODE == "k0nosdma"
    more = note3_file("training/metrics/no_drain_20261219/order_test_more.py")
    assert "SKIP_MS = 200.0" in more and "SPEED_BYTES = (64 * 1024, 1 << 20, 16 << 20)" in more
    # The speed rows e_readings.copy_times reads: the warm-up apart, a size cut at a copy past SKIP_MS.
    for line in ('row = {f"first_{way}_ms": ms for way, ms in first.items()}', "row.update(cut=True, over=over, "
                 "skip_ms=SKIP_MS)", 'if row.get("cut"):\n        return {**out, "under_the_bar": False, "cut": '
                 'row.get("over")}'):
        assert line in more + rule, line
    machine_src = note3_file("scripts/local_machine.py")
    for fn in (local_machine.display_resets_since, local_machine.display_driver_starts_since, local_machine.kill_tree,
               local_machine.keep_awake, local_machine.require_visible_gpu):
        assert inspect.getsource(fn) in machine_src, fn.__name__
    assert note3_file("scripts/gpu_yield.py") == (ROOT / "scripts" / "gpu_yield.py").read_text(encoding="utf-8")


# A process whose command line names pause E's runner, as the runner's does when it starts the order test: its child
# reads pause A's process list with note 3's names, as run_order_tests.py's refusal does (check_marks.py puts pause
# A's folder first on its path and imports its checks), and prints it with its own ancestors that name the runner.
CHILD_LIST = """
import json, sys
sys.path[:0] = [sys.argv[2], sys.argv[1]]
import checks, psutil
def line(p):
    try:
        return " ".join(p.cmdline())
    except psutil.Error:
        return ""
named = [p.pid for p in psutil.Process().parents() if "run_pause_e.py" in line(p)]
print(json.dumps({"seen": checks.tools_alive(tuple(json.loads(sys.argv[3]))), "named_ancestors": named}))
"""
PARENT = """
import subprocess, sys
print(subprocess.run([sys.executable, "-c", sys.argv[1], *sys.argv[2:5]], capture_output=True, text=True,
                     timeout=60).stdout)
"""


def test_the_order_tests_list_passes_over_pause_es_runner_its_ancestor():
    """run_order_tests.py refuses to start while a python process outside
    its tree and its ancestors names a tool of its list, "run_pause_"
    among them (pause A's tools_alive): pause E's runner, which starts it,
    is its ancestor and is passed over; another runner of pause E is not."""
    pytest.importorskip("psutil")
    from test_pause_e_relaunch_20261219 import end, family, orphan
    names = json.dumps(list(A.RUN_TOOLS) + list(NOTE3_ADDED))
    sibling = orphan("training/metrics/pause_e_20261219/run_pause_e.py", "--out", "elsewhere")
    try:
        time.sleep(1.0)
        out = subprocess.run([sys.executable, "-c", PARENT, CHILD_LIST, str(ROOT),
                              str(ROOT / "training" / "metrics" / "pause_a_20261218"), names,
                              "training/metrics/pause_e_20261219/run_pause_e.py", "--out", "x"],
                             capture_output=True, text=True, timeout=120).stdout
        read = json.loads(out.strip().splitlines()[-1])
        seen = {int(line.split(":")[0].split()[1]) for line in read["seen"]}
        assert read["named_ancestors"] and not seen & set(read["named_ancestors"]), read
        assert family(sibling) and seen & family(sibling), read
    finally:
        end(family(sibling))


def test_clean_environ_takes_the_runtimes_variables_out():
    """The runner's environment loses every GPU runtime's variable and
    torch's allocator's, whatever note 3's SETTINGS names, the card's pick
    and the SDK's location kept; the order test then gives each program its
    setting's alone (run_order_tests.py, `label_env`)."""
    set_ = {**H.RUNTIME, "HIP_VISIBLE_DEVICES": "1", "HIP_PATH": "C:/hip", "HIP_PATH_57": "C:/hip57",
            "ROCR_VISIBLE_DEVICES": "0", "HSA_OVERRIDE_GFX_VERSION": "10.3.0", "DEBUG_HIP_X": "1",
            "OTHER_VARIABLE": "kept"}
    os.environ.update(set_)
    gone = checks.clean_environ()
    assert set(gone) >= set(H.RUNTIME) | {"ROCR_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION", "DEBUG_HIP_X"}
    assert gone == sorted(gone)
    for k in ("HIP_VISIBLE_DEVICES", "HIP_PATH", "HIP_PATH_57", "OTHER_VARIABLE"):
        assert os.environ[k] == set_[k], k
    assert not [k for k in os.environ if k.upper().startswith(checks.RUNTIME_PREFIXES)
                and k.upper() not in checks.KEEP and not k.upper().startswith(checks.KEEP_PREFIXES)]
    assert os.environ["PYTHONDONTWRITEBYTECODE"] == "1"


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
    (lambda t: (t.run / "STOP").write_text("pause E, 2026-12-20: a later stop"), None),
    (lambda t: (t.run / "STOP").unlink(), "no STOP file"),
    (lambda t: (t.run / "STOP").write_text("pause D, 2026-12-19: the registered pause"), "is not the pause's"),
    (lambda t: (t.run / "STOP").write_text("departure 13, 2026-12-19: the move"), "is not the pause's"),
    (lambda t: (t.run / "STOP").write_text("pause E2, 2026-12-19"), "is not the pause's"),
    (lambda t: (t.run / "STOP").write_text("LAUNCH_WAIT: a fault of the leg"), "is not the pause's"),
    (lambda t: (t.run / "LAUNCH_WAIT").write_text("x"), "LAUNCH_WAIT stands"),
    (lambda t: (t.run / "LEG_OPEN").write_text("x"), "LEG_OPEN stands"),
    (lambda t: t.w.alive.append("pid 7: python scripts/teach_legs_local.py"), "is alive"),
    (lambda t: setattr(t.w, "starts", 1), "start(s) of the display driver"),
    (lambda t: (t.w.out / RESET).write_text("x"), "display reset(s)"),
    (lambda t: t.monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0"), "HIP_VISIBLE_DEVICES is '0'"),
    (lambda t: setattr(t, "python", t.run / "no_python.exe"), "the ROCm venv's interpreter is not at"),
    (lambda t: (t.tree / "new.py").write_text("y = 2\n"), "has files changed or added"),
    (lambda t: setattr(t, "commit", "0000000"), "not 0000000"),
])
def test_preflight_refuses(tmp_path, machine, monkeypatch, change, refusal):  # noqa: F811
    """Pause E's checks before the pause: its own STOP, with any date (pause
    D's, departure 13's or a fault's is not taken), and pause C's other
    checks on note 3's worktree alone, with no wheel read."""
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    run = tmp_path / "run"
    run.mkdir()
    (run / "STOP").write_text("pause E, 2026-12-19\n")
    machine.out = tmp_path / "out"
    machine.out.mkdir()
    tree = tmp_path / "note3"
    t = SimpleNamespace(run=run, w=machine, tree=tree, commit=git_tree(tree)[:8], monkeypatch=monkeypatch,
                        python=Path(sys.executable))
    if change is not None:
        change(t)
    f = checks.preflight(run, t.python, [("order", tree, t.commit)])
    if refusal is None:
        assert f["refused"] is None and set(f["checks"]) == {"order"} and "wheel" not in f["checks"]["order"]
    else:
        assert refusal in (f["refused"] or ""), f["refused"]
