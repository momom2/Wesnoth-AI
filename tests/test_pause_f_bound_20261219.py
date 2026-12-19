"""Pause F's bound, checks before the pause and environment on the CPU
(training/metrics/pause_f_20261219, README.md "The bound"): the arithmetic
from the code's constants, the speed check's own worst case against the
runner's cut, the timeouts it counts read from the modules, note 3's code
at 51280120 as the runner reads it (where this clone holds that commit:
the speed check's ends, its LEG_OPEN, its ways' settings and speed_rule.py's
decisions), the checks before the pause (`preflight`), the GPU runtimes'
variables taken out (`clean_environ`, against note 3's list of the settings
a take must hold exactly), and the speed check's process list passing over
the pause's runner, its ancestor, with real processes. Nothing runs on a
card."""
from __future__ import annotations

import ast
import inspect
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

import test_pause_f_20261219 as H                  # the harness
from scripts import gpu_yield, local_machine
from test_pause_f_20261219 import RESET, C, R, checks, environ_kept, machine  # noqa: F401
from training.metrics.pause_a_20261218 import card_sampler
from training.metrics.pause_a_20261218 import checks as A
from training.metrics.pause_f_20261219 import f_readings

ROOT = Path(__file__).resolve().parent.parent
NOTE3 = "51280120"
# The names note 3's check_marks.py adds to pause A's list (its RUN_TOOLS, check_marks.py:75-76 at 51280120): the
# list speed_check.py refuses to start beside (`refusal`, through pause A's tools_alive).
NOTE3_ADDED = ("run_pause_", "card_probe", "one_group_old_new", "run_order_tests", "order_test_more", "speed_check")
SPEED = "training/metrics/no_drain_20261219/speed_check.py"


def test_the_bound_holds_on_every_path():
    """README.md, "The bound", from the timeouts in the code: launched
    within 3 minutes of the run's session's "stopped", 1 more for the
    runner's start and the session's noticing ENDED, CARD_DONE within
    PAUSE_MIN of the runner's start, ENDED within AFTER_MIN more, the
    relaunch check within RELAUNCH_MIN: 45 minutes (condition 5). The speed
    check's own cuts do not bound it within the pause; the runner's does."""
    assert 3 + 1 + R.PAUSE_MIN + R.AFTER_MIN + R.RELAUNCH_MIN == 45
    assert (R.PAUSE_MIN, R.AFTER_MIN, R.RELAUNCH_MIN) == (36, 2, 3)
    windows_s = 2 * 120 + 120                       # the resets' two queries, the driver's one
    counters_s = 2 * (2 * checks.COUNTERS_TIMEOUT_S) + R.THEIRS_AGAIN_S
    ended_s = 2 * checks.CALL_GRACE_S + 0.5         # a call's process tree ended (pause C's bounded_run)
    # One worktree: two git calls in worktree_problem and one for its head, kernel_status.py for its wheel (pause
    # D's checks); the order test's verdict.json is a file read, the display drivers a read of the registry in
    # process, and the starts of the display driver since the order test ended one query of 120 s.
    preflight_s = 3 * (checks.GIT_TIMEOUT_S + ended_s) + (checks.WHEEL_TIMEOUT_S + ended_s) + windows_s + 120
    assert preflight_s == 618.0                     # 10.3 minutes: pause D's 8.3 and the order test's driver
    assert "timeout=120" in inspect.getsource(local_machine.display_driver_starts_since)
    # Every query answering just short of its timeout: the probe needs PROBE_MIN + SPEED_NEEDS_MIN left, which the
    # checks and the counters leave no room for; were it run, the reads again before the speed check leave less than
    # its 31. Either way nothing more starts and CARD_DONE follows at once.
    assert preflight_s + counters_s == 708.0        # 11.8 minutes, which leaves 24.2
    assert 60 * R.PAUSE_MIN - (preflight_s + counters_s) < 60 * (R.PROBE_MIN + R.SPEED_NEEDS_MIN)
    before_speed_s = preflight_s + counters_s + 60 * R.PROBE_MIN + windows_s + counters_s
    assert before_speed_s == 1298.0 and 60 * R.PAUSE_MIN - before_speed_s < 60 * R.SPEED_NEEDS_MIN
    # Started with SPEED_NEEDS_MIN left, the speed check is cut at what is left less KILL_RESERVE_MIN, at least 29
    # minutes, and at SPEED_BOUND_MIN at most, the pause's whole length less the reserve. So CARD_DONE stands within
    # PAUSE_MIN. KILL_RESERVE_MIN holds run_tool's two git calls of 30 s, kill_tree's two graces of 10 s and the wait
    # for its processes, with 30 s or more for what is bounded by no timeout of its own: the runner's reads between
    # the cut's reckoning and run_tool's start, and the process lists' passes after the kill (about 1 to 2 s each).
    assert R.SPEED_NEEDS_MIN - R.KILL_RESERVE_MIN == 29.0 and R.SPEED_BOUND_MIN == 34.0
    assert R.SPEED_BOUND_MIN == R.PAUSE_MIN - R.KILL_RESERVE_MIN
    assert 60 * R.KILL_RESERVE_MIN - (2 * 30 + 2 * 10 + R.SURVIVOR_WAIT_S) >= 30
    assert 33.3 < R.PROBE_MIN + R.SPEED_NEEDS_MIN < 33.4
    # After CARD_DONE: the settle, the one reading of Windows given up past AFTER_READ_S, 10 s for the records.
    assert R.SETTLE_S + R.AFTER_READ_S + 10 <= 60 * R.AFTER_MIN == checks.AFTER_CARD_DONE_S
    assert checks.ENDED_WAIT_S > checks.AFTER_CARD_DONE_S
    # The relaunch check from ENDED: the counters read once, the probe cut and ended, 10 s for the process lists.
    assert 2 * checks.COUNTERS_TIMEOUT_S + checks.PROBE_TIMEOUT_S + 2 * checks.PROBE_GRACE_S + 10 <= 60 * R.RELAUNCH_MIN
    # speed_check.py's worst case: its six takes, each a process at its cut, with its git calls, a poll of the user's
    # programs begun just short of the cut, its kill, its settle and Windows' readings at their queries' timeouts,
    # after its start and before its end: 153 minutes, past the pause. So the runner's cut is what bounds it, and a
    # cut is a fault.
    assert R.SPEED_TAKES == len(f_readings.ORDER) == 6
    assert sum(R.SPEED_EACH_S.values()) == 60 + 900 + 120 + 20 + 10 + 240 + 120 == 1470.0
    assert R.SPEED_LATEST_S == 280 + 6 * 1470 + 60 == 9160.0 > 60 * R.SPEED_BOUND_MIN
    # One take's own latest end lies within the usual cut, and, with the start's queries answering (its 40 s alone),
    # within the least: a take that hangs is cut and read as a fault by the check itself (FAULT, LAUNCH_WAIT),
    # unless the runner's cut comes first.
    least_s, usual_s = 60 * (R.SPEED_NEEDS_MIN - R.KILL_RESERVE_MIN), 60 * (R.PAUSE_MIN - 20 / 60 - R.KILL_RESERVE_MIN)
    assert R.SPEED_START_S + sum(R.SPEED_EACH_S.values()) < usual_s           # 1,750 s against about 2,020
    assert 40 + sum(R.SPEED_EACH_S.values()) < least_s                       # 1,510 s against 1,740
    # Expected: six takes of two gradients and about 40 s more each, 14.7 to 21.6 minutes. The least cut is 1.3
    # times the top; the usual cut (started about 20 s in) leaves room for note 3's own estimate, about 30 minutes.
    assert R.SPEED_EXPECTED_MIN == (14.7, 21.6)
    assert R.SPEED_NEEDS_MIN - R.KILL_RESERVE_MIN >= 1.3 * R.SPEED_EXPECTED_MIN[1]
    assert usual_s > 60 * 30.0 and R.MAX_TIME_STEPS == 200
    # Pause D's take (every launch waited for: 64.06 s on 167 time steps), scaled to 200: inside the range.
    pause_d = R.SPEED_TAKES * (2 * R.PAUSE_D_TAKE[0] * R.MAX_TIME_STEPS / R.PAUSE_D_TAKE[1] + R.EXPECTED_TAKE_S) / 60
    assert round(pause_d, 1) == 19.3 and R.SPEED_EXPECTED_MIN[0] <= pause_d <= R.SPEED_EXPECTED_MIN[1]
    # A take that hangs is cut and read as a fault by the check itself (its own cut, kill and settle: 930 s, its
    # queries answering) before the runner's cut: at the run's rate, any of the six under the least cut; at note
    # 3's, the first five under the usual cut and the first four under the least. A later one meets the runner's.
    each = [2 * r * t + R.EXPECTED_TAKE_S for r, t in zip(R.SECONDS_PER_TIME_STEP,
                                                          (R.TYPICAL_TIME_STEPS, R.MAX_TIME_STEPS))]
    hung = [[40 + (k - 1) * e + 900 + 20 + 10 for k in range(1, 7)] for e in each]
    assert all(s < least_s for s in hung[0])
    assert [s < usual_s for s in hung[1]] == [True] * 5 + [False]
    assert [s < least_s for s in hung[1]] == [True] * 4 + [False] * 2
    # No reading of Windows by the poll starts within its two queries' time of the cut.
    assert 2 * checks.EVENTS_QUERY_S == 10.0 and checks.EVENTS_QUERY_S < 60 * R.KILL_RESERVE_MIN


def test_the_speed_checks_own_timeouts_are_the_codes():
    """The timeouts SPEED_EACH_S, SPEED_START_S and SPEED_END_S count, read
    from the modules speed_check.py imports (the same functions at 51280120:
    test_note3s_code_at_51280120_is_what_the_runner_reads): GpuYield's two
    samplers, kill_tree's graces, the two queries of Windows' logs, the
    git calls before a take's cut; and the engines' sampler's query."""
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
    assert inspect.signature(card_sampler.counter_text).parameters["timeout_s"].default == 30.0


def note3_file(path: str) -> str:
    """`path` at note 3's commit. CI fetches it after its checkout of one commit (.github/workflows/tests.yml,
    "Note 3's pinned commit"), so there a clone without it fails the test, where its fetch failed: the gate does not
    stay green with these tests skipped. Elsewhere (a copy without .git) the test skips."""
    has = subprocess.run(["git", "cat-file", "-e", f"{NOTE3}^{{commit}}"], cwd=ROOT, capture_output=True)
    if has.returncode:
        if os.environ.get("CI"):
            pytest.fail(f"note 3's commit {NOTE3} is not in this clone: CI's fetch of it failed")
        pytest.skip(f"note 3's commit {NOTE3} is not in this clone")
    return subprocess.run(["git", "show", f"{NOTE3}:{path}"], cwd=ROOT, capture_output=True, check=True,
                          encoding="utf-8").stdout


def assigned(src: str, name: str):
    """The literal assigned to `name` at a module's top level in `src`."""
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def test_note3s_code_at_51280120_is_what_the_runner_reads():
    """What the runner counts and reads of note 3's code, against the code
    at 51280120: the speed check's cuts, polls, settles and Windows'
    readings after each take (SPEED_EACH_S), its start and its end, its
    LEG_OPEN's text (f_readings.LEG_WHAT), its lines for exit 2 (THEIRS,
    STOPPED_BEFORE), its exits and result.json, its marks in the run's
    folder, its ways' settings (f_readings.WAYS), the group it takes; and
    the functions of scripts/ it imports, the same as here."""
    src = note3_file(SPEED)
    for line in ('TOOL = "training/metrics/no_drain_20261219/speed_check.py"', "MAX_TIME_STEPS = 200",
                 "CUT_MIN = 15.0", 'FLAG = {"old": WAIT_COPIES_ONLY, "new": COPIES_IN_QUEUE}',
                 'ENV = {"old": COPIES_WAIT_ENV, "new": COPIES_IN_QUEUE_ENV}',
                 "policy = GpuYield(threshold=25.0, memory_mb=OTHERS_MB)",
                 'CUT_MIN, a.python, poll=theirs, poll_s=30.0, cwd=REPO, serialize=True)',
                 "time.sleep(SETTLE_S)                        # both ways' launches do not wait",
                 "n_resets, n_starts = resets(t0, strict=True), starts(t0)", "n = starts(float(ended))",
                 "engines.join(timeout=60)", 'print(f"not started: {why}")\n        return 2',
                 "print(f\"not started, the card is the user's ({why})\")\n        return 2",
                 'print(f"not started: {e}")\n        return 2',
                 'return _closed(a, leg, f"stopped before take {take}: {why}")',
                 'return _closed(a, leg, f"stopped at take {take} ({stopped})")',
                 'return _closed(a, leg, f"take {take} ({way}) was not run (takes.log)")', "    return 5\n",
                 '(a.out / "result.json").write_text(json.dumps(result, indent=1) + "\\n", encoding="utf-8")',
                 'print(d["decision"])\n    return 0', "p.keep_layers_together(True)",
                 "if time_steps(k) <= MAX_TIME_STEPS", 'with open(a.out / "takes.jsonl", "a", encoding="utf-8") as f:'):
        assert line in src, line
    assert src.index('(a.out / "result.json").write_text(') < src.index("note = close_marks(a.out, a.run, leg)\n    if")
    what = next(x for x in src.splitlines() if 'f"the copies-in-queue speed check (' in x).strip()
    assert what.startswith('leg = open_marks(a.out, a.run, a.stop_prefix, f"the copies-in-queue speed check ({TOOL}, '
                           'out {a.out})",')
    said = what.split('f"', 1)[1].split('",', 1)[0].replace("{TOOL}", SPEED).replace("{a.out}", "C:/x/pause_f/speed")
    assert f_readings.LEG_WHAT.fullmatch(said) and f_readings.TOOL == SPEED
    assert f_readings.THEIRS.match("not started, the card is the user's (x)")
    assert f_readings.THEIRS.match("stopped at take 3 (other programs hold 4,000 MB)")
    assert f_readings.STOPPED_BEFORE.match("stopped before take 4: the STOP file is not the pause's")
    assert not f_readings.THEIRS.match("not started: x") and not f_readings.STOPPED_BEFORE.match("stopped at take 3 (x)")
    rule = note3_file("training/metrics/no_drain_20261219/speed_rule.py")
    assert assigned(rule, "ORDER") == f_readings.ORDER
    words = {line.split('"')[1] for line in rule.splitlines() if line.strip().startswith('decision = "')}
    assert words == set(f_readings.DECISIONS)
    marks = note3_file("training/metrics/no_drain_20261219/check_marks.py")
    # Its STOP check as pause F's (f_readings.stop_is_the_pauses): the prefix, then no letter or digit.
    assert "if not text.startswith(prefix) or text[len(prefix):len(prefix) + 1].isalnum():" in marks
    added = ", ".join(f'"{t}"' for t in NOTE3_ADDED[:4]) + ",\n" + " " * 34 + ", ".join(f'"{t}"' for t in NOTE3_ADDED[4:])
    assert f"RUN_TOOLS = _pause_a.RUN_TOOLS + ({added})" in marks
    for line in ("SETTLE_S = 10.0", 'OPEN, FAULT, STOP = "OPEN", "FAULT", "STOP"',
                 "text = f\"{time.strftime('%Y-%m-%d %H:%M:%S')}\\n{what}\\n\"", 'with open(Path(run) / LEG_OPEN, "xb")',
                 '(Path(out) / FAULT).write_text(text + "\\n", encoding="utf-8")',
                 'with open(Path(run) / LAUNCH_WAIT, "a", encoding="utf-8") as f:\n        f.write(text + "\\n")',
                 # close_marks removes its OPEN before its LEG_OPEN (the runner's reading of a kill between them).
                 '    (Path(out) / OPEN).unlink(missing_ok=True)\n    path = Path(run) / LEG_OPEN\n'
                 '    if leg_open_is(run, text):\n        path.unlink()',
                 # The display drivers its gate compares, as pause F's checks before the pause read them.
                 'DRIVERS_KEY = rf"SYSTEM\\CurrentControlSet\\Control\\Class\\{DISPLAY_CLASS}"',
                 'DRIVER_VALUES = ("DriverDesc", "DriverVersion", "DriverDate")'):
        assert line in marks, line
    assert inspect.getsource(checks.display_drivers) in marks
    assert (checks.DRIVERS_KEY, checks.DRIVER_VALUES) == (
        rf"SYSTEM\CurrentControlSet\Control\Class\{local_machine.DISPLAY_CLASS}", ("DriverDesc", "DriverVersion",
                                                                                   "DriverDate"))
    # Its gate, as the checks before the pause read it first (f_checks.order_test_problem), LAUNCH_WAIT read in
    # `refusal`; its fault for a stop past half a take's cut; its gradients removed after a decision only; its refusal
    # of a chunk with no group of at most MAX_TIME_STEPS from the teaching's next on.
    for line in ('held, began, now = record.get("display_drivers"), record.get("display_drivers_began"), drivers()',
                 "if began != held or now != held:", "n = starts(float(ended))\n    if n != 0:",
                 'if (a.run / "LAUNCH_WAIT").exists():',
                 "late = stopped is not None and suspect_stop(ran_s, CUT_MIN)",
                 'if not a.keep_gradients:\n        for way in ("old", "new"):\n'
                 '            (a.out / f"first_{way}.pt").unlink(missing_ok=True)',
                 "if group >= len(p.groups):", 'pass --chunk and --group", flush=True)\n            return 2'):
        assert line in src, line
    assert src.index('(a.out / "result.json").write_text(') < src.index('(a.out / f"first_{way}.pt").unlink(')
    machine_src = note3_file("scripts/local_machine.py")
    ways = {"old": assigned(machine_src, "COPIES_WAIT_ENV"), "new": assigned(machine_src, "COPIES_IN_QUEUE_ENV")}
    assert ways == f_readings.WAYS
    for fn in (local_machine.display_resets_since, local_machine.display_driver_starts_since, local_machine.kill_tree,
               local_machine.keep_awake, local_machine.require_visible_gpu, local_machine.code_version):
        assert inspect.getsource(fn) in machine_src, fn.__name__
    assert "poll() if poll is not None and time.monotonic() < deadline" in machine_src
    assert note3_file("scripts/gpu_yield.py") == (ROOT / "scripts" / "gpu_yield.py").read_text(encoding="utf-8")
    sampler = note3_file("training/metrics/pause_a_20261218/card_sampler.py")
    assert sampler == (ROOT / "training" / "metrics" / "pause_a_20261218" / "card_sampler.py").read_text(encoding="utf-8")


def speed_rule_at_51280120():
    """Note 3's speed_rule.py at 51280120, from this clone's objects (not from its worktree), as a module."""
    module = types.ModuleType("speed_rule_51280120")
    exec(compile(note3_file("training/metrics/no_drain_20261219/speed_rule.py"), "speed_rule.py", "exec"),
         module.__dict__)
    return module


def rows(new_s: float, copy_new: float = 0.0, spill_old: float = 0.0, differ: tuple = ()) -> list:
    """Six takes' rows as speed_check.py leaves them for speed_rule.decide: the old way's 70 s a take, the new
    way's `new_s`, the copy engine busy in the old takes and `copy_new` in the new, the old takes' rise in shared
    memory `spill_old`, and `differ` parameters differing from the first old take in the new takes."""
    out = []
    for n, way in enumerate(f_readings.ORDER, start=1):
        r = H.take(n, way, seconds=(70.0 if way == "old" else new_s) + 0.01 * n)
        if "against_the_first_old" in r:
            r["against_the_first_old"] = {"parameters": [], "bits_differ": list(differ) if way == "new" else []}
        r["engines"] = {"readings": 5, "engines_max": {"copy": copy_new if way == "new" else 12.0},
                        "own_shared_rise_mb": spill_old if way == "old" else 0.0}
        out.append(r)
    return out


@pytest.mark.parametrize("takes, word", [
    (rows(62.0), "ADOPT"),
    (rows(69.5), "OPEN"),                                    # faster, under the bar
    (rows(62.0, spill_old=40.0), "OPEN"),                    # an old take spilled
    (rows(80.0), "DO NOT ADOPT"),                            # slower
    (rows(62.0, copy_new=3.0), "DO NOT ADOPT"),              # the mode did not take
    (rows(62.0, differ=("trunk.0.w",)), "DO NOT ADOPT"),     # a parameter the old way repeats differs
])
def test_speed_rules_decisions_are_read_as_they_are_written(tmp_path, takes, word):
    """speed_rule.decide at 51280120 on six takes' rows: its decision is one
    of f_readings.DECISIONS, every key of its result is one the runner
    keeps or one it leaves deliberately (the new takes' comparisons, whole
    in result.json), and f_readings.read_speed reads result.json written as
    speed_check.py writes it (line 446) as that decision, with its three
    answers."""
    d = speed_rule_at_51280120().decide(takes)
    assert d["decision"] == word and word in f_readings.DECISIONS
    assert set(d) <= set(f_readings.DECISION_KEYS) | {"new_against_the_first_old"}, set(d) - set(f_readings.DECISION_KEYS)
    out = tmp_path / "speed"
    out.mkdir()
    (out / "result.json").write_text(json.dumps({"decision": d, "takes": takes}, indent=1) + "\n", encoding="utf-8")
    r = f_readings.read_speed(out, 0, {}, {})
    assert (r["verdict"], r["exact"], r["acts"], r["speed"]) == (word, d["exact"], d["acts"], d["speed"])
    lines = "\n".join(f_readings.result_lines("speed", r))
    assert f"exact {d['exact']}" in lines and f"acts {d['acts']}" in lines and f"speed {d['speed']}" in lines


def test_clean_environ_takes_every_setting_a_take_must_hold_exactly_out():
    """The runner's environment loses every GPU runtime's variable and
    torch's allocator's, note 3's RUNTIME_MODE_SETTINGS (which a take must
    hold exactly its way's of, else it refuses) among them, the card's pick
    and the SDK's location kept; the speed check then gives each take its
    way's alone (scripts/local_machine.py's tool_env at 51280120)."""
    settings = assigned(note3_file("scripts/local_machine.py"), "RUNTIME_MODE_SETTINGS")
    assert settings and all(k.upper().startswith(checks.RUNTIME_PREFIXES) and k.upper() not in checks.KEEP
                            and not k.upper().startswith(checks.KEEP_PREFIXES) for k in settings)
    set_ = {**H.RUNTIME, **{k: "1" for k in settings}, "HIP_VISIBLE_DEVICES": "1", "HIP_PATH": "C:/hip",
            "HIP_PATH_57": "C:/hip57", "ROCR_VISIBLE_DEVICES": "0", "HSA_OVERRIDE_GFX_VERSION": "10.3.0",
            "OTHER_VARIABLE": "kept"}
    os.environ.update(set_)
    gone = checks.clean_environ()
    assert set(gone) >= set(H.RUNTIME) | set(settings) | {"ROCR_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION"}
    for k in ("HIP_VISIBLE_DEVICES", "HIP_PATH", "HIP_PATH_57", "OTHER_VARIABLE"):
        assert os.environ[k] == set_[k], k
    assert not [k for k in os.environ if k in settings]
    assert os.environ["PYTHONDONTWRITEBYTECODE"] == "1"


# A process whose command line names pause F's runner, as the runner's does when it starts the speed check: its
# child reads pause A's process list with note 3's names, as speed_check.py's refusal does (check_marks.py puts pause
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
named = [p.pid for p in psutil.Process().parents() if "run_pause_f.py" in line(p)]
print(json.dumps({"seen": checks.tools_alive(tuple(json.loads(sys.argv[3]))), "named_ancestors": named}))
"""
PARENT = """
import subprocess, sys
print(subprocess.run([sys.executable, "-c", sys.argv[1], *sys.argv[2:5]], capture_output=True, text=True,
                     timeout=60).stdout)
"""


def test_the_speed_checks_list_passes_over_pause_fs_runner_its_ancestor():
    """speed_check.py refuses to start while a python process outside its
    tree and its ancestors names a tool of its list, "run_pause_" among
    them (pause A's tools_alive): pause F's runner, which starts it, is its
    ancestor and is passed over; another runner of pause F is not."""
    pytest.importorskip("psutil")
    from test_pause_f_relaunch_20261219 import end, family, orphan
    names = json.dumps(list(A.RUN_TOOLS) + list(NOTE3_ADDED))
    sibling = orphan("training/metrics/pause_f_20261219/run_pause_f.py", "--out", "elsewhere")
    try:
        time.sleep(1.0)
        out = subprocess.run([sys.executable, "-c", PARENT, CHILD_LIST, str(ROOT),
                              str(ROOT / "training" / "metrics" / "pause_a_20261218"), names,
                              "training/metrics/pause_f_20261219/run_pause_f.py", "--out", "x"],
                             capture_output=True, text=True, timeout=120).stdout
        read = json.loads(out.strip().splitlines()[-1])
        seen = {int(line.split(":")[0].split()[1]) for line in read["seen"]}
        assert read["named_ancestors"] and not seen & set(read["named_ancestors"]), read
        assert family(sibling) and seen & family(sibling), read
    finally:
        end(family(sibling))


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


# Pause E's verdict.json as the checks before the pause read it (its end is put two hours back in each test, so that
# the reading since it and the reading of the last hour are told apart), with the display drivers it recorded.
DRIVERS = [{"key": "0000", "DriverDesc": "AMD Radeon(TM) Graphics", "DriverVersion": "32.0.21045.35002",
            "DriverDate": "12-10-2026"},
           {"key": "0001", "DriverDesc": "AMD Radeon RX 6600", "DriverVersion": "32.0.21045.35002",
            "DriverDate": "12-10-2026"}]
PASS = {"verdict": "PASS", "bar_for_pause_f": {"under_the_bar": True}, "display_drivers": DRIVERS,
        "display_drivers_began": DRIVERS}
NEWER = [{**d, "DriverVersion": "32.0.21100.1"} for d in DRIVERS]


def verdict_json(t, body) -> None:
    (t.order / "verdict.json").write_text(json.dumps({"ended": t.ended, **body}))


@pytest.mark.parametrize("change, refusal", [
    (None, None),
    (lambda t: (t.run / "STOP").write_text("pause F, 2026-12-20: a later stop"), None),
    (lambda t: (t.run / "STOP").unlink(), "no STOP file"),
    (lambda t: (t.run / "STOP").write_text("pause E, 2026-12-19: the registered pause"), "is not the pause's"),
    (lambda t: (t.run / "STOP").write_text("departure 14, 2026-12-19: the move"), "is not the pause's"),
    (lambda t: (t.run / "STOP").write_text("pause F2, 2026-12-19"), "is not the pause's"),
    (lambda t: (t.run / "STOP").write_text("LAUNCH_WAIT: a fault of the leg"), "is not the pause's"),
    (lambda t: (t.run / "LAUNCH_WAIT").write_text("x"), "LAUNCH_WAIT stands"),
    (lambda t: (t.run / "LEG_OPEN").write_text("x"), "LEG_OPEN stands"),
    (lambda t: t.w.alive.append("pid 7: python scripts/teach_legs_local.py"), "is alive"),
    (lambda t: setattr(t.w, "starts", 1), "start(s) of the display driver"),
    (lambda t: setattr(t.w, "starts", -1), "(-1: the count could not be read)"),
    (lambda t: (t.w.out / RESET).write_text("x"), "display reset(s)"),
    (lambda t: t.monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0"), "HIP_VISIBLE_DEVICES is '0'"),
    (lambda t: setattr(t, "python", t.run / "no_python.exe"), "the ROCm venv's interpreter is not at"),
    (lambda t: setattr(t, "games", t.run / "no_simple_loop"), "the simple loop's folder is not at"),
    (lambda t: (t.order / "verdict.json").unlink(), "reads None, not PASS"),
    (lambda t: verdict_json(t, {**PASS, "verdict": "FAIL"}), "reads 'FAIL', not PASS"),
    (lambda t: (t.order / "verdict.json").write_text("{trunc"), "reads None, not PASS"),
    (lambda t: verdict_json(t, {**PASS, "ended": None}), "records no end"),
    (lambda t: verdict_json(t, {**PASS, "bar_for_pause_f": {"under_the_bar": False}}), "not timed under the bar"),
    (lambda t: verdict_json(t, {k: v for k, v in PASS.items() if k != "bar_for_pause_f"}), "not timed under the bar"),
    # The speed check's gate on the order test, read first: the display driver it recorded, and none started since.
    (lambda t: verdict_json(t, {**PASS, "display_drivers": None}), "could not be read (by the order test)"),
    (lambda t: setattr(t, "drivers", None), "could not be read (now)"),
    (lambda t: setattr(t, "drivers", NEWER), "is not the one the order test ran on"),
    (lambda t: verdict_json(t, {**PASS, "display_drivers_began": NEWER}), "is not the one the order test ran on"),
    (lambda t: setattr(t, "order_starts", 1), "1 start(s) of the display driver since the order test ended"),
    (lambda t: setattr(t, "order_starts", -1), "since the order test ended at"),
    (lambda t: setattr(t, "order_starts", -1), "(-1: the count could not be read)"),
    (lambda t: (t.tree / "new.py").write_text("y = 2\n"), "has files changed or added"),
    (lambda t: setattr(t, "commit", "0000000"), "not 0000000"),
    (lambda t: setattr(t, "wheel", {"error": "TimeoutExpired: 60 s"}), "does not serve"),
    (lambda t: setattr(t, "wheel", {"checks": {"GameCore": False}}), "does not serve"),
])
def test_preflight_refuses(tmp_path, machine, monkeypatch, change, refusal):  # noqa: F811
    """Pause F's checks before the pause: its own STOP, with any date (pause
    E's, departure 14's or a fault's is not taken), pause D's simple loop's
    folder and wheel (the takes replay the stored games through the Rust
    core), the order test's verdict.json (PASS, its end, the bar), and
    pause C's other checks on note 3's worktree alone."""
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    run = tmp_path / "run"
    run.mkdir()
    (run / "STOP").write_text("pause F, 2026-12-19\n")
    machine.out = tmp_path / "out"
    machine.out.mkdir()
    tree, games, order = tmp_path / "note3", tmp_path / "simple_loop", tmp_path / "order"
    games.mkdir()
    order.mkdir()
    t = SimpleNamespace(run=run, w=machine, tree=tree, commit=git_tree(tree)[:8], monkeypatch=monkeypatch,
                        python=Path(sys.executable), games=games, order=order, wheel={"checks": {"GameCore": True}},
                        ended=time.time() - 7200.0, drivers=DRIVERS, order_starts=0, since=[])
    verdict_json(t, PASS)
    asked = []
    monkeypatch.setattr(checks, "wheel_status", lambda python, path: asked.append((python, path)) or t.wheel)
    monkeypatch.setattr(checks, "display_drivers", lambda: t.drivers)

    def starts(since):                          # since the order test's end, or in the last hour (`machine`)
        t.since.append(since)
        return t.order_starts if since <= t.ended + 1.0 else machine.starts

    monkeypatch.setattr(C, "display_driver_starts_since", starts)
    if change is not None:
        change(t)
    f = checks.preflight(run, t.python, t.games, t.order, [("speed", tree, t.commit)])
    if refusal is None:
        assert f["refused"] is None and set(f["checks"]) == {"speed"} and f["checks"]["speed"]["wheel"] == t.wheel
        assert asked == [(t.python, tree)] and f["order_test"] == {"folder": str(order), "refused": None}
        # Read since the order test's end, then over the last hour (HISTORY_S), each once.
        assert len(t.since) == 2 and t.since[0] == t.ended and abs(t.since[1] - (time.time() - checks.HISTORY_S)) < 60
    else:
        assert refusal in (f["refused"] or ""), f["refused"]


def test_preflight_sets_the_cards_pick_when_none_is_set(tmp_path, machine, monkeypatch):  # noqa: F811
    """With HIP_VISIBLE_DEVICES unset, the checks set it to 1 (the RX 6600;
    device 0 is the integrated GPU) for everything the runner starts."""
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    f = checks.preflight(tmp_path / "no_run", Path(sys.executable), tmp_path, tmp_path, [])
    assert os.environ["HIP_VISIBLE_DEVICES"] == "1" and "no STOP file" in f["refused"]


def test_the_launcher_starts_the_runner_on_the_card_it_names():
    """launch_pause_f.ps1: the runner from the repository's CPU venv, with
    HIP_VISIBLE_DEVICES=1, its --out without a trailing backslash, refused
    while a runner of pause A, C, D, E or F lives."""
    text = (ROOT / "training" / "metrics" / "pause_f_20261219" / "launch_pause_f.ps1").read_text(encoding="utf-8")
    assert "$Out = $Out.TrimEnd('\\')" in text and "set HIP_VISIBLE_DEVICES=1&& " in text
    assert "\\.venv\\Scripts\\python.exe'" in text and "training\\metrics\\pause_f_20261219\\run_pause_f.py" in text
    for letter in "acdef":
        assert f"*run_pause_{letter}.py*" in text, letter
    assert text.index("$Out = $Out.TrimEnd") < text.index("$console =") < text.index("$cmd =")
