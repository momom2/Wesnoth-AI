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
import types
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
    """`path` at note 3's commit; the test skips where this clone lacks it (CI fetches it after its checkout of one
    commit: .github/workflows/tests.yml, "Note 3's pinned commit")."""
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
    # The guard e_readings.skip_cause reads: a size predicted from the slowest copy of the size timed before it, its
    # warm-up included (lines 425 to 427 and 459).
    at = more.splitlines()
    assert at[424].strip() == "if timed is not None and timed[1] * nbytes / timed[0] > SKIP_MS:"
    assert '"from_bytes": timed[0], "from_ms": timed[1], "skip_ms": SKIP_MS}' in at[426]
    assert at[458].strip() == "timed = (nbytes, max([*first.values(), *(t for ts in times.values() for t in ts)]))"
    machine_src = note3_file("scripts/local_machine.py")
    for fn in (local_machine.display_resets_since, local_machine.display_driver_starts_since, local_machine.kill_tree,
               local_machine.keep_awake, local_machine.require_visible_gpu):
        assert inspect.getsource(fn) in machine_src, fn.__name__
    assert note3_file("scripts/gpu_yield.py") == (ROOT / "scripts" / "gpu_yield.py").read_text(encoding="utf-8")


# Records of order_test.py's and order_test_more.py's form, and four as order_test.py wrote them on the card on
# 2026-12-16 (training/metrics/wait_cause_20261216/order_test: k0's read wrong, the others not).
RECORDED = ROOT / "training" / "metrics" / "wait_cause_20261216" / "order_test"
CASE = "late:copy:marker:torch:1 KiB and over"
FORMS = {
    "right": {"cases": {CASE: {"trials": 20, "wrong": 0}}, "event": {"m:16x64": {"trials": 20,
                                                                                 "of_those_the_copy_had_not_been_made": 0}}},
    "a case": {"cases": {CASE: {"trials": 20, "wrong": 3}}, "event": {}},
    "an event": {"cases": {CASE: {"trials": 20, "wrong": 0}}, "event": {"m:16x64": {"of_those_the_copy_had_not_been_made": 2}}},
    "both": {"cases": {CASE: {"trials": 20, "wrong": 1}}, "event": {"m:1x8": {"of_those_the_copy_had_not_been_made": 1}}},
    "no cases": {},
    "no count": {"cases": {CASE: {"trials": 20}}},
    "a word": {"cases": {CASE: {"trials": 20, "wrong": "x"}}},
    "an event not a table": {"cases": {}, "event": {"m:16x64": 3}},
    "a list": [],
}


def order_verdict_at_51280120():
    """Note 3's order_verdict.py at 51280120, from this clone's objects (not from its worktree), as a module."""
    module = types.ModuleType("order_verdict_51280120")
    exec(compile(note3_file("training/metrics/no_drain_20261219/order_verdict.py"), "order_verdict.py", "exec"),
         module.__dict__)
    return module


def outcome(fn, record):
    try:
        return fn(record)
    except Exception as e:
        return type(e)


def test_p4s_reading_is_order_verdicts_at_51280120(tmp_path):
    """Pause E's P4 rule for a record (e_readings.record_path, wrong_cases,
    P4_LABELS, PROGRAMS) against note 3's order_verdict.py at 51280120, run
    on fixture records: the same lines at the lines cited, the same cases
    read wrong or the same error on each record, and, on full sets of
    records, note 3's own P4_wrong and P4 from e_readings.p4_records."""
    ov = order_verdict_at_51280120()
    src = note3_file("training/metrics/no_drain_20261219/order_verdict.py").splitlines()
    # The lines cited (1-based): record_path 61 and 62, wrong_cases 65 to 72, PROGRAMS 49, json.loads 109, P4 135.
    assert src[60].startswith("def record_path(") and src[64].startswith("def wrong_cases(")
    assert src[48] == 'PROGRAMS = ("order_test", "more")' and ov.PROGRAMS == e_readings.PROGRAMS
    assert src[108].strip() == 'record = json.loads(path.read_text(encoding="utf-8"))'
    assert src[134].strip() == ('p4 = {f"{label} {p}": bad(label, p) for label in ("k3", "k0c3") for p in PROGRAMS}')
    assert e_readings.P4_LABELS == ("k3", "k0c3") and set(e_readings.P4_LABELS) <= set(ov.LABELS)
    # Their code after the docstrings, line for line: record_path's line 62, wrong_cases' lines 68 to 72.
    for fn, first, last in ((e_readings.record_path, 62, 62), (e_readings.wrong_cases, 68, 72)):
        body = inspect.getsource(fn).split('"""')[-1].strip("\n").splitlines()
        assert body == src[first - 1:last], fn.__name__
    records = [*FORMS.values(), *(json.loads(p.read_text()) for p in sorted(RECORDED.glob("*.json")))]
    for r in records:
        assert outcome(ov.wrong_cases, r) == outcome(e_readings.wrong_cases, r), r
    assert {"late:temporary:marker:torch:1 KiB and over": 109} in [outcome(ov.wrong_cases, r) for r in records]
    for label in ov.LABELS:
        for program in ov.PROGRAMS:
            assert ov.record_path(tmp_path, label, program) == e_readings.record_path(tmp_path, label, program)
    for k, wrong in enumerate([{}, {"k3 more": "a case"}, {"k0c3 order_test": "an event"}, {"k0 more": "both"},
                               {"k3 order_test": "both", "k0c3 more": "a case"}]):
        d = tmp_path / f"set{k}"
        d.mkdir()
        runs = {}
        for label, setting in ov.LABELS.items():
            for program in ov.PROGRAMS:
                r = {**FORMS[wrong.get(f"{label} {program}", "right")], "settings": setting,
                     "cases_run": list(ov.MORE_CASES)}
                ov.record_path(d, label, program).write_text(json.dumps(r))
                runs.setdefault(label, {})[program] = {"exit": 0, "resets": 0, "starts": 0}
        (d / "labels.json").write_text(json.dumps(runs))
        theirs = ov.verdict(d)
        ours, unread = e_readings.p4_records(d)
        assert theirs["verdict"] != "INCOMPLETE" and not unread, theirs
        assert ours == theirs["P4_wrong"] and theirs["held"]["P4"] == (not any(ours.values())), (ours, theirs)
        ruling = e_readings.p4_ruling(d)
        assert ruling["no_mode_read_right"] == any(n.startswith("k3 ") for n in wrong)
        assert ruling["launch_wait"] == (any(n.startswith("k0c3 ") for n in wrong) and not ruling["no_mode_read_right"])
        assert ruling["k3_not_shown_right"] == []


# Changes to one record's run in labels.json or to the record itself, each of which _ran reads as a problem, and some
# it does not.
RUN_CHANGES = [{}, {"exit": 1}, {"exit": None}, {"resets": 1}, {"starts": 1}, {"starts": None}, {"resets": None}]
RECORD_CHANGES = [{}, {"settings": {}}, {"settings": {"AMD_SERIALIZE_KERNEL": "3", "PAL_DISABLE_SDMA": "1"}},
                  {"settings": {"AMD_SERIALIZE_KERNEL": "3", "AMD_SERIALIZE_COPY": None}}, {"display_resets": 2},
                  {"display_resets": 0}, {"cases_run": ["fill", "copy"]}, {"cases_run": None}]


def test_k3s_checks_of_a_record_are_order_verdicts_at_51280120(tmp_path):
    """What makes k3 shown to read right beside k0c3 read wrong
    (e_readings.ran_problems, K3_SETTING, MORE_CASES, k3_not_shown) against
    note 3's order_verdict.py at 51280120: the lines cited, and the same
    problems as its _ran on each change to a run or a record of k3's, or
    to none, and on a record or a run missing."""
    ov = order_verdict_at_51280120()
    src = note3_file("training/metrics/no_drain_20261219/order_verdict.py").splitlines()
    # The lines cited (1-based): LABELS 47, MORE_CASES 50, _ran 101 to 116, labels.json 125, INCOMPLETE 127 and 128.
    assert src[46].startswith('LABELS = {"k3": {"AMD_SERIALIZE_KERNEL": "3"},') and ov.LABELS["k3"] == e_readings.K3_SETTING
    assert src[49].startswith("MORE_CASES = (") and ov.MORE_CASES == e_readings.MORE_CASES
    assert src[100].strip() == "run = runs.get(label, {}).get(program)"
    assert src[102].strip() == "if run is None or not path.is_file():"
    assert src[103].strip() == 'problems.append(f"{label} {program}: not run")'
    assert src[124].strip() == 'runs = json.loads(labels.read_text(encoding="utf-8")) if labels.is_file() else {}'
    assert src[126].strip() == "if problems:" and src[127].strip() == 'return {"verdict": "INCOMPLETE", "problems": problems}'
    # ran_problems' lines, line for line with lines 106 to 108 and 110 to 116 (their indent there, 12, is 4 here).
    mine = inspect.getsource(e_readings.ran_problems).splitlines()
    theirs = [x[8:] for x in src[105:108] + src[109:116]]
    assert all(x.startswith(" " * 12) for x in src[105:108] + src[109:116])
    k = mine.index(theirs[0])
    assert mine[k:k + len(theirs)] == theirs
    cases = [("run", p, c) for p in ov.PROGRAMS for c in RUN_CHANGES] + \
        [("record", p, c) for p in ov.PROGRAMS for c in RECORD_CHANGES] + \
        [("no run", p, {}) for p in ov.PROGRAMS] + [("no record", p, {}) for p in ov.PROGRAMS]
    for n, (what, program, change) in enumerate(cases):
        d = tmp_path / f"case{n}"
        d.mkdir()
        runs, records = {}, {}
        for label, setting in ov.LABELS.items():
            for prog in ov.PROGRAMS:
                r = {**FORMS["right"], "settings": dict(setting), "cases_run": list(ov.MORE_CASES)}
                run = {"exit": 0, "resets": 0, "starts": 0}
                if (label, prog) == ("k3", program):
                    if what == "run":
                        run.update(change)
                    elif what == "record":
                        r.update(change)
                        r = {k: v for k, v in r.items() if v is not None or k != "cases_run"}
                if (label, prog, what) != ("k3", program, "no record"):
                    ov.record_path(d, label, prog).write_text(json.dumps(r))
                    records[f"{label} {prog}"] = r
                if (label, prog, what) != ("k3", program, "no run"):
                    runs.setdefault(label, {})[prog] = run
        (d / "labels.json").write_text(json.dumps(runs))
        theirs = [x for x in ov._ran(d, runs)[1] if x.startswith(f"k3 {program}:")]
        ours = e_readings.ran_problems(runs, "k3", program, records.get(f"k3 {program}"), e_readings.K3_SETTING)
        assert ours == theirs, (what, program, change, ours, theirs)
        assert e_readings.k3_not_shown(d, records, {}) == [x for x in ov._ran(d, runs)[1] if x.startswith("k3 ")]
        if ours:                                    # beside k0c3 read wrong, the hold, not LAUNCH_WAIT
            bad = {**FORMS["a case"], "settings": dict(ov.LABELS["k0c3"])}
            ov.record_path(d, "k0c3", "order_test").write_text(json.dumps(bad))
            ruling = e_readings.p4_ruling(d)
            assert ruling["no_mode_read_right"] and not ruling["launch_wait"] and ruling["k3_not_shown_right"] == ours


def test_reading_p4s_records_fits_the_bound(tmp_path):
    """P4's records are read once after CARD_DONE, inside the 10 s the
    bound keeps there for the records (AFTER_MIN: SETTLE_S, AFTER_READ_S,
    10 s), and in --check-relaunch, inside the 10 s RELAUNCH_MIN keeps for
    its lists: four records of about 2.4 MB each (about twenty-five times order_test.py's
    on the card, 97 KB) and verdict.json are read well within either, and
    the bound's split is unchanged."""
    d = tmp_path / "order"
    d.mkdir()
    big = {"cases": {f"{CASE}:{k}": {"trials": 20, "wrong": 0} for k in range(32_000)}, "event": {}}
    for label in e_readings.P4_LABELS:
        for program in e_readings.PROGRAMS:
            e_readings.record_path(d, label, program).write_text(json.dumps(big))
    (d / "verdict.json").write_text(json.dumps(H.verdict("PASS")))
    assert min(p.stat().st_size for p in d.glob("k*.json")) > 20 * (RECORDED / "k3.json").stat().st_size
    t0 = time.perf_counter()
    ruling = e_readings.p4_ruling(d)
    took = time.perf_counter() - t0
    assert not ruling["no_mode_read_right"] and len(ruling["records"]) == 4 and took < 2.0, (took, ruling["why"])
    assert R.SETTLE_S + R.AFTER_READ_S + 10 <= 60 * R.AFTER_MIN and 3 + 1 + R.PAUSE_MIN + R.AFTER_MIN + R.RELAUNCH_MIN == 45
    assert 2 * checks.COUNTERS_TIMEOUT_S + checks.PROBE_TIMEOUT_S + 2 * checks.PROBE_GRACE_S + 10 <= 60 * R.RELAUNCH_MIN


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
