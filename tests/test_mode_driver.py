"""scripts/mode_driver.py, the driver the copies-in-queue mode runs on, and
the legs runner's reading of it before each start of the tool
(scripts/unwaited.py, LaunchWaits.refused; the chain's teaching command,
training/metrics/large_network_20261204/chain_20261207.py). On stand-ins
for Windows' registry, its event log and the tool: no torch, no GPU."""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import teach_legs_local as tl, unwaited  # noqa: E402
from scripts.mode_driver import AGAIN, MODE_DRIVER, ModeDriver  # noqa: E402
from scripts.unwaited import LAUNCH_WAIT, LEG_OPEN  # noqa: E402
from helpers.driver_readings import DRIVER, NEW_DRIVER, write_verdict  # noqa: E402

ENDED = 1000.0                                      # the order test's end in these tests, epoch seconds


class Starts:
    """display_driver_starts_since's stand-in: `count`, and the times asked from."""

    def __init__(self, count=0):
        self.count, self.asked = count, []

    def __call__(self, t0):
        self.asked.append(t0)
        return self.count


def _driver(tmp_path, drivers=lambda: DRIVER, starts=None, verdict=DRIVER):
    """A ModeDriver of a run in tmp_path/teach, its order test PASS on
    `verdict` and ended at ENDED (no verdict.json when None)."""
    out = tmp_path / "teach"
    out.mkdir(parents=True, exist_ok=True)
    if verdict is not None:
        write_verdict(tmp_path / "order", verdict, ENDED)
    return ModeDriver(out, tmp_path / "order", drivers, starts if starts is not None else Starts())


def _anchor_file(md: ModeDriver):
    path = md.out / MODE_DRIVER
    return path.read_bytes() if path.is_file() else None


# ---- the readings ---------------------------------------------------------------------------------------------

def test_a_clean_reading_moves_the_anchor(tmp_path):
    """The order test's driver and no start since its end: the start runs
    in the mode, and the reading becomes the anchor, from which the next
    counts the starts."""
    starts = Starts()
    md = _driver(tmp_path, starts=starts)
    assert md.anchor()[0]["since"] == ENDED
    assert md.read() == (None, False)
    record = json.loads((md.out / MODE_DRIVER).read_text(encoding="utf-8"))
    assert record["drivers"] == DRIVER and record["since"] > ENDED
    anchor, why = md.anchor()
    assert why is None and anchor["since"] == record["since"] and "this runner's reading" in anchor["what"]
    assert md.read() == (None, False)
    assert starts.asked == [ENDED, record["since"]]


def test_a_changed_driver_is_refused_and_the_anchor_never_moves_to_it(tmp_path):
    """Another driver than the anchor's owes LAUNCH_WAIT and writes
    nothing: the next reading, whatever stood or was removed between,
    refuses the same way. Also with no reading of this runner's before."""
    now, starts = [DRIVER], Starts()
    md = _driver(tmp_path, drivers=lambda: now[0], starts=starts)
    assert md.read() == (None, False)
    anchor = _anchor_file(md)
    now[0] = NEW_DRIVER
    for _ in range(2):
        why, owed = md.read()
        assert owed and "is not the one of this runner's reading at" in why and "0 start(s)" in why
        assert _anchor_file(md) == anchor
    assert starts.asked[1] == starts.asked[2] == json.loads(anchor)["since"]

    fresh = _driver(tmp_path / "fresh", drivers=lambda: NEW_DRIVER)
    why, owed = fresh.read()
    assert owed and "is not the one of the order test's end" in why and _anchor_file(fresh) is None


def test_a_start_logged_since_the_anchor_is_refused_and_the_anchor_stays(tmp_path):
    """The same driver with a start logged since the anchor (a driver
    installed again) owes LAUNCH_WAIT; the anchor stays, and the next
    reading counts from it again."""
    starts = Starts()
    md = _driver(tmp_path, starts=starts)
    assert md.read() == (None, False)
    anchor = _anchor_file(md)
    starts.count = 1
    for _ in range(2):
        why, owed = md.read()
        assert owed and "is still the one of this runner's reading at" in why and "1 start(s)" in why
    assert _anchor_file(md) == anchor and starts.asked[1:] == [json.loads(anchor)["since"]] * 2


@pytest.mark.parametrize("mine", [
    {"drivers": NEW_DRIVER, "since": "LATER"},       # the old code's anchor on a driver the order test did not read
    {"drivers": DRIVER, "since": True},              # a bool is not a time
    {"drivers": DRIVER, "since": "2000"},
    {"drivers": DRIVER, "since": ENDED},             # not after the order test's end
    {"drivers": DRIVER, "since": "FUTURE"},          # after the reading itself
    {"drivers": DRIVER, "since": None},
    {"drivers": DRIVER, "since": 10 ** 400},         # a number no float holds
    {"drivers": 5, "since": "LATER"},
    {"since": "LATER"},
    [DRIVER, "LATER"],
    "LATER",
])
def test_a_reading_of_this_runners_that_does_not_hold_the_order_tests_driver_is_ignored(tmp_path, mine):
    """mode_driver.json counts only with the order test's driver and a
    number after its end and not after the reading. Any other is ignored
    for the stricter anchor, the order test's end; one the old code wrote
    on a new driver is not taken for that driver's PASS."""
    def when(v):
        return {"LATER": time.time() - 10.0, "FUTURE": time.time() + 3600.0}.get(v, v) if isinstance(v, str) else v
    value = ({k: when(v) for k, v in mine.items()} if isinstance(mine, dict)
             else [when(v) for v in mine] if isinstance(mine, list) else when(mine))
    starts = Starts()
    md = _driver(tmp_path, drivers=lambda: NEW_DRIVER, starts=starts)
    (md.out / MODE_DRIVER).write_text(json.dumps(value), encoding="utf-8")
    anchor, why = md.anchor()
    assert why is None and anchor["since"] == ENDED and anchor["drivers"] == DRIVER
    why, owed = md.read()
    assert owed and "is not the one of the order test's end" in why and starts.asked == [ENDED]
    assert json.loads((md.out / MODE_DRIVER).read_text(encoding="utf-8")) == value


@pytest.mark.parametrize("verdict", [
    None,                                                                      # no verdict.json
    b"{not json",
    b"\xff\xfe\x00",                                                           # not text
    b"[]",
    {"verdict": "pass"},
    {"verdict": True},
    {"ended": True},                                                           # a bool is not an end
    {"ended": "1000"},
    {"ended": None},
    {"ended": 10 ** 400},                                                      # a number no float holds
    {"display_drivers": 5, "display_drivers_began": 5},                         # raised in names() before
    {"display_drivers": [], "display_drivers_began": []},
    {"display_drivers": ["a display adapter"], "display_drivers_began": ["a display adapter"]},
    {"display_drivers": DRIVER[0], "display_drivers_began": DRIVER[0]},
    {"display_drivers_began": NEW_DRIVER},                                     # the driver changed under the test
])
def test_an_order_test_that_does_not_hold_what_is_needed_does_not_stand(tmp_path, verdict):
    """A verdict.json that is absent, unreadable, not an object, or that
    lacks a PASS, a numeric end or one list of drivers before and after:
    LAUNCH_WAIT is owed, nothing is read from Windows and nothing is
    written."""
    read = []
    md = _driver(tmp_path, drivers=lambda: read.append(1) or DRIVER, verdict=None)
    if verdict is not None:
        md.order_test.mkdir(parents=True)
        whole = {"verdict": "PASS", "ended": ENDED, "display_drivers": DRIVER, "display_drivers_began": DRIVER}
        content = verdict if isinstance(verdict, bytes) else json.dumps({**whole, **verdict}).encode()
        (md.order_test / "verdict.json").write_bytes(content)
    assert md.anchor()[0] is None
    why, owed = md.read()
    assert owed and "does not stand for the copies-in-queue mode" in why
    assert not read and md.starts.asked == [] and _anchor_file(md) is None


@pytest.mark.parametrize("drivers, count", [
    (None, 0), ([], 0), (["a display adapter"], 0), ({"key": "0001"}, 0),   # no reading of the registry
    (DRIVER, -1), (DRIVER, None), (DRIVER, True), (DRIVER, "0"),            # no count of the starts
])
def test_no_answer_leaves_the_anchor_and_owes_nothing(tmp_path, drivers, count):
    """A reading of the registry that gives no list of drivers, or a count
    of the starts that is not a count: that start runs serialized, nothing
    is owed and nothing is written, and the next reading counts from the
    same anchor."""
    now, starts = [DRIVER], Starts()
    md = _driver(tmp_path, drivers=lambda: now[0], starts=starts)
    assert md.read() == (None, False)
    anchor = _anchor_file(md)
    now[0], starts.count = drivers, count
    why, owed = md.read()
    assert not owed and "could not be" in why and "this start runs serialized" in why
    assert _anchor_file(md) == anchor
    now[0], starts.count = DRIVER, 0
    assert md.read() == (None, False)
    assert starts.asked[-1] == json.loads(anchor)["since"]


# ---- the runner's reading before each start ---------------------------------------------------------------------

class Tool:
    """run_tool's stand-in for the teaching tool: it records each command
    and ends well."""

    def __init__(self):
        self.cmds = []

    def __call__(self, out, name, cmd, log_name, timeout_min, python, **kw):
        self.cmds.append(list(cmd))
        return 0

    def in_mode(self):
        """For each start: whether the tool was given --copies-in-queue."""
        return [tl.COPIES_IN_QUEUE in cmd[:cmd.index("--")] for cmd in self.cmds]


def _legs(tmp_path, drivers, starts, tool=None):
    """The runner under --copies-in-queue on the stand-ins, its order test
    PASS on DRIVER and ended at ENDED."""
    write_verdict(tmp_path / "order", DRIVER, ENDED)
    args = tl.parse_args(["--out", str(tmp_path / "teach"), "--leg-steps", "10", "--python", "gpu-python",
                          "--tools-python", "cpu-python", tl.COPIES_IN_QUEUE, "--order-test", str(tmp_path / "order")])
    args.out.mkdir(parents=True, exist_ok=True)
    tool = tool or Tool()
    legs = tl.Legs(args, ["--start", "fresh.pt"], runner=tool, resets=lambda t0: 0, drivers=drivers,
                   mode_starts=starts)
    legs.poll_s, legs.settle_s = 0.01, 0.0
    return legs, tool


def _text(legs, name):
    path = legs.out / name
    return path.read_text(encoding="utf-8") if path.is_file() else None


def test_a_runner_that_dies_between_a_refused_reading_and_launch_wait_leaves_no_new_anchor(tmp_path):
    """Fix 1's order. A refused reading writes nothing, so a runner killed
    after it and before LAUNCH_WAIT leaves the anchor as it was: the next
    runner's start refuses again and writes LAUNCH_WAIT then. And when
    LAUNCH_WAIT cannot be written, that start runs serialized with a
    warning, the anchor unmoved, and the next start writes it."""
    now = [DRIVER]
    legs, tool = _legs(tmp_path, lambda: now[0], Starts())
    assert legs.teach(10) == 0 and tool.in_mode() == [True]
    anchor = _text(legs, MODE_DRIVER)
    now[0] = NEW_DRIVER
    why, owed = legs.waits.mode_driver.read()                   # the reading, then the runner is killed
    assert owed and _text(legs, MODE_DRIVER) == anchor and _text(legs, LAUNCH_WAIT) is None

    again, tool = _legs(tmp_path, lambda: now[0], Starts(), tool)
    assert again.teach(20) == 0 and tool.in_mode() == [True, False]
    assert why in _text(again, LAUNCH_WAIT) and _text(again, MODE_DRIVER) == anchor

    (again.out / LAUNCH_WAIT).unlink()                 # removed by hand, and now it cannot be written

    def unwritable(why, whatever_the_option=False):
        raise PermissionError(13, "the file cannot be written", "LAUNCH_WAIT")
    again.waits.put_back = unwritable
    assert again.teach(30) == 0 and tool.in_mode() == [True, False, False]
    assert _text(again, LAUNCH_WAIT) is None and _text(again, MODE_DRIVER) == anchor
    assert "failed (PermissionError" in _text(again, "warnings.log")
    assert f"while owing {LAUNCH_WAIT} for: {why}" in _text(again, "warnings.log")   # the refusal is named
    del again.waits.put_back
    assert again.teach(40) == 0 and tool.in_mode() == [True, False, False, False]
    assert why in _text(again, LAUNCH_WAIT) and _text(again, MODE_DRIVER) == anchor


@pytest.mark.parametrize("case", ["the anchor cannot be written", "a time no clock holds"])
def test_a_reading_that_fails_runs_that_start_serialized_with_a_warning(tmp_path, case):
    """Fix 4: any error of the reading, here an anchor that cannot be
    written (a folder in its place) or a verdict.json whose end passes the
    checks as a number but no clock can show (stamp raises), refuses that
    start: the flag is taken out, a warning naming the error goes to
    warnings.log and runner.log, no LAUNCH_WAIT is written and the leg
    runs."""
    legs, tool = _legs(tmp_path, lambda: DRIVER, Starts())
    if case == "the anchor cannot be written":
        (legs.out / MODE_DRIVER).mkdir()
    else:
        write_verdict(tmp_path / "order", DRIVER, 1e300)
    assert legs.teach(10) == 0 and tool.in_mode() == [False]
    warned = _text(legs, "warnings.log")
    assert "the reading of the driver the copies-in-queue mode runs on failed (" in warned
    assert "this start runs serialized" in warned
    assert "WARNING: the reading of the driver" in _text(legs, "runner.log")
    assert _text(legs, LAUNCH_WAIT) is None and _text(legs, LEG_OPEN) is None


def test_a_wrong_typed_verdict_that_raised_before_is_refused_without_an_error(tmp_path):
    """The verdict.json that made the reading raise before the fix (its
    drivers a number, the same before and after: names() iterated it) is
    now an order test that does not stand: that start serialized, with
    LAUNCH_WAIT, and no error."""
    legs, tool = _legs(tmp_path, lambda: DRIVER, Starts())
    write_verdict(tmp_path / "order", 5, ENDED)
    assert legs.teach(10) == 0 and tool.in_mode() == [False]
    assert "does not stand for the copies-in-queue mode" in _text(legs, LAUNCH_WAIT)
    assert "failed (" not in (_text(legs, "warnings.log") or "")


def test_a_log_that_cannot_be_written_does_not_crash_the_reading(tmp_path, monkeypatch):
    """Fix 4's warning cannot fail: the runner's log raises after
    LAUNCH_WAIT is written. That start runs serialized, the warning is in
    both logs, and nothing is raised."""
    legs, _ = _legs(tmp_path, lambda: NEW_DRIVER, Starts())

    def denied(*args, **kw):
        raise PermissionError(13, "denied")
    monkeypatch.setattr(unwaited, "log", denied)
    why = legs.waits.refused()
    assert "failed (PermissionError" in why and "this start runs serialized" in why
    assert "is not the one of the order test's end" in _text(legs, LAUNCH_WAIT)
    assert "failed (PermissionError" in _text(legs, "warnings.log")
    assert "WARNING: the reading of the driver" in _text(legs, "runner.log")
    assert _text(legs, MODE_DRIVER) is None


def test_a_driver_whose_name_the_console_lacks_is_read_as_any_other(tmp_path, monkeypatch):
    """cp1252 has no U+2212: the runner's log prints an escape of it
    (scripts/local_machine.py, `log`), and the reading ends as it does for
    another name."""
    odd = [{**NEW_DRIVER[0], "DriverDesc": "a display adapter \u2212 2"}]
    legs, _ = _legs(tmp_path, lambda: odd, Starts())
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict"))
    why = legs.waits.refused()
    assert why.startswith("the display driver is not the one of the order test's end") and "adapter \u2212 2" in why
    assert why in _text(legs, LAUNCH_WAIT) and "failed (" not in (_text(legs, "warnings.log") or "")


def test_a_start_of_the_same_driver_is_lifted_only_by_an_order_test_ended_after_it(tmp_path):
    """The same driver with a start of the display driver logged since the
    anchor (installed again): LAUNCH_WAIT names what lifts it (AGAIN), an
    order test that ended after the start. The one that stood, though it
    read PASS on this driver, does not, LAUNCH_WAIT removed by hand or not;
    a fresh one ended after the start brings the mode back."""
    start_at = []                                         # when the driver was installed again

    def starts(t0):
        return 1 if start_at and t0 < start_at[0] else 0
    legs, tool = _legs(tmp_path, lambda: DRIVER, starts)
    assert legs.teach(10) == 0 and tool.in_mode() == [True]
    anchor = _text(legs, MODE_DRIVER)
    start_at.append(json.loads(anchor)["since"] + 0.5)
    assert legs.teach(20) == 0 and tool.in_mode() == [True, False]
    wait = _text(legs, LAUNCH_WAIT)
    assert "is still the one of this runner's reading at" in wait and "1 start(s)" in wait and AGAIN in wait
    (legs.out / LAUNCH_WAIT).unlink()                  # removed by hand on the order test that stood
    assert legs.teach(30) == 0 and tool.in_mode() == [True, False, False]
    assert _text(legs, LAUNCH_WAIT) == wait and _text(legs, MODE_DRIVER) == anchor
    write_verdict(tmp_path / "order", DRIVER, start_at[0] + 1.0)   # a fresh order test, ended after the start
    (legs.out / LAUNCH_WAIT).unlink()
    assert legs.teach(40) == 0 and tool.in_mode() == [True, False, False, True]


# ---- through the chain's teaching command -----------------------------------------------------------------------

def test_the_chains_teaching_reads_the_tracked_verdict_through_the_runners_reading(tmp_path, monkeypatch):
    """The chain's teaching command names the order test's verdict.json as
    tracked in the chain's own checkout (not the runs' folder, not the
    current directory), and the legs runner's real reading reads it: the
    starts are counted from that verdict's end, the flag is kept on its
    driver with no start since, and taken out with LAUNCH_WAIT written on
    another, the anchor left where it was. Only the registry, the event
    log and the tool are stood in for."""
    from training.metrics.large_network_20261204 import chain_20261207 as chain
    teach, chained = tmp_path / "teach", []
    verdict = chain.MODE_ORDER_TEST / "verdict.json"
    assert chain.MODE_ORDER_TEST == chain.REPO / "training" / "metrics" / "pause_e_20261219" / "result" / "order"
    assert chain.REPO == ROOT and verdict.is_file()
    record = json.loads(verdict.read_text(encoding="utf-8"))
    assert record["verdict"] == "PASS" and record["display_drivers"] == record["display_drivers_began"]
    now, starts, tool, built = [record["display_drivers"]], Starts(), Tool(), []

    class OneLeg(tl.Legs):
        settle_s = 0.0

        def __init__(self, args, tool_args):
            super().__init__(args, tool_args, runner=tool, resets=lambda t0: 0, drivers=lambda: now[0],
                             mode_starts=starts)
            built.append(self)

        def run(self):
            return self.teach(1000)

    def part(self, name, python, cmd, env=None):
        chained.append(cmd)
        return tl.main(cmd[1:])
    monkeypatch.chdir(tmp_path)                          # the path does not hang on the current directory
    monkeypatch.setattr(chain, "TEACH", teach)
    monkeypatch.setattr(chain, "BEFORE", tmp_path)
    monkeypatch.setattr(chain, "LAWS", tmp_path / "laws")
    (tmp_path / "pi_ema_0.998.pt").write_bytes(b"what the teaching before left")
    monkeypatch.setattr(chain.Chain, "run", part)
    for name in ("require_visible_gpu", "below_normal_priority", "keep_awake"):
        monkeypatch.setattr(tl, name, lambda: None)
    monkeypatch.setattr(tl, "Legs", OneLeg)
    monkeypatch.setattr(tl, "run_match", lambda out, name, cmd, log_name, cut, python, runner, **kw:
                        runner(out, name, cmd, log_name, cut, python))

    assert chain.Chain(tmp_path).teaching() == 0
    [cmd] = chained
    assert cmd[cmd.index("--order-test") + 1] == str(chain.MODE_ORDER_TEST)
    assert built[0].waits.mode_driver.order_test == chain.MODE_ORDER_TEST
    assert starts.asked == [float(record["ended"])] and tool.in_mode() == [True]
    anchor = (teach / MODE_DRIVER).read_bytes()
    assert json.loads(anchor)["drivers"] == record["display_drivers"]

    now[0] = [{**d, "DriverVersion": "99.0.0.1"} for d in record["display_drivers"]]
    assert chain.Chain(tmp_path).teaching() == 0
    assert tool.in_mode() == [True, False] and (teach / MODE_DRIVER).read_bytes() == anchor
    assert "is not the one of this runner's reading at" in (teach / LAUNCH_WAIT).read_text(encoding="utf-8")
