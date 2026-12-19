"""The speed check of the copies-in-queue mode
(training/metrics/no_drain_20261219), on the CPU: the engines' reading, its
decision rule on made-up takes, its refusals and ends, and its takes on the
suite's games."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from helpers.no_drain import DRIVERS, faults_in_the_run, listing, load, quiet, refusals, stop_line  # noqa: E402
from helpers.no_drain import stopped_run as make_stopped_run  # noqa: E402
from wesnoth_ai import game_core as gc  # noqa: E402

needs_core = pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")
TOKEN = "encoder.end_turn_token"


@pytest.fixture(scope="module")
def rule():
    return load("speed_rule")


@pytest.fixture(scope="module")
def engines():
    return load("engine_share")


@pytest.fixture(scope="module")
def check():
    return load("speed_check")


@pytest.fixture
def stopped_run(tmp_path):
    return make_stopped_run(tmp_path, "pause F")


# ---- the engines' reading

def _counters(copy_own=12.5, copy_other=50.0):
    card, other = "luid_0x00000000_0x0000aaaa_phys_0", "luid_0x00000000_0x0000bbbb_phys_0"
    rows = [(r"\\pc\gpu adapter memory({a})\dedicated usage", card, 8 << 30),
            (r"\\pc\gpu adapter memory({a})\dedicated usage", other, 100 << 20),
            (r"\\pc\gpu process memory({a})\dedicated usage", f"pid_10_{card}", 1 << 30),
            (r"\\pc\gpu process memory({a})\shared usage", f"pid_10_{card}", 64 << 20),
            (r"\\pc\gpu engine({a})\utilization percentage", f"pid_10_{card}_eng_1_engtype_copy", copy_own),
            (r"\\pc\gpu engine({a})\utilization percentage", f"pid_10_{card}_eng_0_engtype_3d", 80.0),
            (r"\\pc\gpu engine({a})\utilization percentage", f"pid_10_{card}_eng_2_engtype_compute 0", 0.0),
            (r"\\pc\gpu engine({a})\utilization percentage", f"pid_20_{card}_eng_1_engtype_copy", copy_other),
            (r"\\pc\gpu engine({a})\utilization percentage", f"pid_10_{other}_eng_1_engtype_copy", 99.0)]
    return "\n".join(f"{p.format(a=i)}|{i}={v}" for p, i, v in rows)


def test_the_engines_are_read_by_kind_for_the_checks_own_processes(tmp_path, engines):
    """The busiest engine of each kind the check's processes keep busy on
    the card: another process's use, and another adapter's, are not the
    check's. A window's readings give each kind's most and the rise of
    the shared memory; readings outside it, or with no figures, do not
    count."""
    assert engines.engine_kinds(_counters(), {10}) == {"copy": 12.5, "3d": 80.0, "compute 0": 0.0}
    assert engines.engine_kinds(_counters(), {30}) == {"copy": 0.0, "3d": 0.0, "compute 0": 0.0}
    assert engines.engine_kinds("nothing", {10}) is None
    texts = [_counters(copy_own=4.0), None, _counters(copy_own=0.0)]
    path = tmp_path / "engines.jsonl"
    sampler = engines.EngineSampler(path, every_s=0.0, own=lambda: {10},
                                    read=lambda: texts.pop(0) if texts else time.sleep(0.01))
    sampler.start()
    deadline = time.monotonic() + 10
    while len(engines.load(path)) < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    sampler.stop()
    sampler.join(timeout=10)
    rows = engines.load(path)[:3]
    assert [("error" in r) for r in rows] == [False, True, False]
    assert rows[0]["engines"]["copy"] == 4.0 and rows[0]["own_shared_mb"] == 64.0
    w = engines.window(rows, rows[0]["t0"], rows[2]["t1"])
    assert w["readings"] == 2 and w["engines_max"]["copy"] == 4.0 and w["own_shared_rise_mb"] == 0.0
    assert engines.window(rows, 0.0, 1.0) == {"readings": 0}


# ---- the speed check's rule

def _against(differ=None, bits=()):
    differ = differ or {}
    return {"parameters": [{"parameter": n, "largest_ulps": u} for n, u in differ.items()],
            "bits_differ": sorted(set(differ) | set(bits))}


def _takes(seconds, sums=None, across=None, within_old=None, within_new=None, copy=(5.0, 0.0), spill=(0.0, 0.0)):
    """Six takes in the registered order with their seconds; the sums of
    each (the same unless given); what differs against the first old take
    in the new takes (`across`) and in the old ones (`within_old`), and
    against the first new take in the later new ones (`within_new`); the
    copy engine's busiest share and the rise of the main memory the card
    reads through in the old and the new takes (None: no reading)."""
    rows, first_new = [], None
    for i, (way, s) in enumerate(zip(("old", "new", "new", "old", "old", "new"), seconds)):
        row = {"take": i + 1, "way": way, "seconds": s, "gradient_s": s - 0.5, "reads_s": 0.3, "writes_s": 0.2,
               "loss_hex": "00", "sums_hex": list((sums or {}).get(i, ["01"] * 6))}
        if i >= 1:
            row["against_the_first_old"] = _against(within_old if way == "old" else across)
        if first_new is not None:
            row["against_the_first_new"] = _against(within_new if way == "new" else None)
        if way == "new" and first_new is None:
            first_new = i
        busy, rise = (copy[0], spill[0]) if way == "old" else (copy[1], spill[1])
        row["engines"] = {"readings": 0} if busy is None else {"readings": 3, "engines_max": {"copy": busy},
                                                                "own_shared_rise_mb": rise}
        rows.append(row)
    return rows


def test_the_speed_rule_adopts_only_what_is_exact_acts_and_is_faster_past_the_bar(rule):
    """ADOPT: the same bits, the copy engine idle and no spill out of the
    card's memory in the new takes, and the new mode at least MIN_GAIN
    faster by more than one way's takes differ. The engines not shown is no
    bar; a new take on the copy engine, or one whose memory spilled, is DO
    NOT ADOPT; an old take whose memory spilled is OPEN. Faster under the
    bar, or not resolved, is OPEN; slower past the spread is DO NOT ADOPT.
    A sum, or a parameter the old way repeats, that differs anywhere (a new
    take against the first new one too) is DO NOT ADOPT; the token row past
    the old way's spread is OPEN. The takes must run in the registered
    order."""
    assert rule.MIN_GAIN == 0.02 and rule.ORDER == ("old", "new", "new", "old", "old", "new")
    fast = [10.0, 9.0, 9.05, 10.05, 10.1, 9.1]
    d = rule.decide(_takes(fast))
    assert (d["decision"], d["exact"], d["acts"], d["speed"]) == ("ADOPT", "yes", "yes", "faster")
    assert d["seconds"] == {"old": [10.0, 10.05, 10.1], "new": [9.0, 9.05, 9.1]}
    assert d["time_saved"] == pytest.approx(1 - 9.05 / 10.05) and d["parts"]["new_reads_s"] == pytest.approx(0.3)
    assert rule.decide(_takes(fast, copy=(None, None)))["decision"] == "ADOPT"
    assert rule.decide(_takes(fast, copy=(0.0, 0.0)))["acts"] == "not shown"
    on_copy = rule.decide(_takes(fast, copy=(5.0, 1.0)))
    assert (on_copy["decision"], on_copy["acts"]) == ("DO NOT ADOPT", "no")
    spilled = rule.decide(_takes(fast, spill=(0.0, 24.5)))
    assert (spilled["decision"], spilled["acts"]) == ("DO NOT ADOPT", "no")
    assert spilled["shared_rise_mb"] == {"old": [0.0] * 3, "new": [24.5] * 3}
    old_spilled = rule.decide(_takes(fast, spill=(24.5, 0.0)))
    assert (old_spilled["decision"], old_spilled["acts"], old_spilled["old_take_spilled"]) == ("OPEN", "yes", True)
    under = rule.decide(_takes([10.0, 9.9, 9.9, 10.0, 10.0, 9.9]))
    assert (under["decision"], under["speed"]) == ("OPEN", "faster, under the bar")
    assert rule.decide(_takes([10.0, 9.0, 10.5, 10.05, 10.1, 9.1]))["speed"] == "not resolved"
    slower = rule.decide(_takes([10.0, 11.0, 11.05, 10.05, 10.1, 11.1]))
    assert (slower["decision"], slower["speed"]) == ("DO NOT ADOPT", "slower")
    assert rule.decide(_takes(fast, sums={5: ["01"] * 5 + ["02"]}))["decision"] == "DO NOT ADOPT"
    assert rule.decide(_takes(fast, across={"model.actor_head.weight": 1.0}))["decision"] == "DO NOT ADOPT"
    among_new = rule.decide(_takes(fast, within_new={"model.actor_head.weight": 1.0}))
    assert (among_new["decision"], among_new["differ_where_the_old_way_repeats"]) == (
        "DO NOT ADOPT", ["model.actor_head.weight"])
    zero = rule.decide(_takes(fast, across={}, within_old={}))
    assert zero["decision"] == "ADOPT"
    as_the_card = rule.decide(_takes(fast, within_old={"model.layer": 2.0, TOKEN: 8.0},
                                     across={"model.layer": 2.0, TOKEN: 30.0}))
    assert (as_the_card["decision"], as_the_card["exact"]) == ("ADOPT", "yes")
    token = rule.decide(_takes(fast, within_old={TOKEN: 8.0}, across={TOKEN: 40.0}))
    assert (token["decision"], token["exact"], token["past_the_old_ways_spread"]) == ("OPEN", "open", [TOKEN])
    with pytest.raises(ValueError):
        rule.decide(_takes(fast)[:5])


# ---- the speed check's runner

class _Sampler:
    """EngineSampler's stand-in: at its stop, a reading inside each take's
    timed window, the copy engine at `busy[way]`."""
    busy = {"old": 5.0, "new": 0.0}

    def __init__(self, path):
        self.path = Path(path)

    def start(self):
        pass

    def stop(self):
        takes = self.path.parent / "takes.jsonl"
        rows = [json.loads(x) for x in takes.read_text(encoding="utf-8").splitlines()] if takes.exists() else []
        with open(self.path, "a", encoding="utf-8") as f:
            for r in rows:
                mid = (r["gradient_t0"] + r["gradient_t1"]) / 2
                f.write(json.dumps({"t0": mid, "t1": mid, "engines": {"copy": self.busy[r["way"]]},
                                    "own_shared_mb": 10.0, "others_mb": 900.0}) + "\n")

    def join(self, timeout=None):
        pass


def _speed_args(tmp_path, run):
    return ["--run", str(run), "--stop-prefix", "pause F", "--games-run", str(tmp_path / "loop"), "--rounds", "1",
            "2", "--order-test", str(tmp_path / "order"), "--pinned-root", str(tmp_path / "worktrees")]


# order_verdict.verdict on a PASS whose 16 MiB copy under k0nosdma took under 200 ms each way, made up.
PASSED = {"verdict": "PASS", "bar_for_pause_f": {"bytes": 16 << 20, "bar_ms": 200.0, "to_card_max_ms": 9.0,
                                                 "to_host_max_ms": 11.0, "under_the_bar": True}}


def _order_test_ended(tmp_path, ended=None, **fields):
    """The order test's verdict.json, as run_order_tests.py writes it at its
    end (now, unless `ended`; "" for none recorded), the display driver
    DRIVERS before its first program and after its last, unless `fields`
    say otherwise (None: not recorded)."""
    folder = tmp_path / "order"
    folder.mkdir(exist_ok=True)
    record = {"verdict": "PASS", "began": time.time() - 600, "display_drivers_began": DRIVERS,
              "display_drivers": DRIVERS}
    if ended != "":
        record["ended"] = time.time() if ended is None else ended
    record.update(fields)
    record = {k: v for k, v in record.items() if v is not None}
    (folder / "verdict.json").write_text(json.dumps(record), encoding="utf-8")


def test_the_speed_check_does_not_start_unless_the_run_is_stopped_the_order_test_passed_and_the_card_free(
        tmp_path, check, monkeypatch, stopped_run):
    """The refusals the order test's runner has (the pause's own STOP file:
    "pause F" here), and: LAUNCH_WAIT standing in the run's folder; an
    order test that did not read PASS on this driver (the run session's
    rulings of 2026-12-19, 03:10, (c)): its records not PASS, its
    verdict.json missing or not PASS, no end recorded, its 16 MiB copy
    under k0nosdma not under 200 ms each way, the display driver not
    recorded, not read now, or not the one it recorded before its first
    program and after its last, a start of the display driver logged since
    its end, or a count of the starts that could not be read. An order test
    of an earlier stop of the run stands."""
    ran, events, asked = [], [], []
    quiet(check, monkeypatch, events)
    monkeypatch.setattr(check.order_verdict, "verdict", lambda out: PASSED)

    def call(out, pinned, ended=None, driver=0, now=DRIVERS, **fields):
        _order_test_ended(tmp_path, ended, **fields)
        return check.main(_speed_args(tmp_path, stopped_run)[:-1] + [str(pinned), "--out", str(out)],
                          runner=lambda *a, **k: ran.append(a) or 2, resets=lambda t0, strict=False: 0,
                          starts=lambda t0: asked.append(t0) or driver, sampler=_Sampler, drivers=lambda: now)
    refusals(tmp_path, stopped_run, check, monkeypatch, call, prefix="pause F")
    worktrees = tmp_path / "worktrees"
    (stopped_run / "STOP").write_text(stop_line("pause E"), encoding="utf-8")         # the order test's pause
    assert call(tmp_path / "pause_e", worktrees) == 2
    (stopped_run / "STOP").write_text(stop_line("pause F"), encoding="utf-8")
    (stopped_run / "LAUNCH_WAIT").write_text("a driver update\n", encoding="utf-8")
    assert call(tmp_path / "waits", worktrees) == 2
    (stopped_run / "LAUNCH_WAIT").unlink()
    del asked[:]
    other = [{**DRIVERS[0], "DriverVersion": "1.2.3.5"}]
    for n, kw in enumerate([{"ended": ""}, {"verdict": "NOT INFORMATIVE"}, {"display_drivers": None},
                            {"display_drivers_began": None}, {"now": None}, {"now": other},
                            {"display_drivers_began": other}, {"display_drivers": other, "display_drivers_began": other}]):
        assert call(tmp_path / f"record{n}", worktrees, **kw) == 2, kw
    assert asked == []                                   # each refused before Windows' log was asked
    (tmp_path / "order" / "verdict.json").unlink()
    assert check.order_test_refusal(check.argparse.Namespace(order_test=tmp_path / "order"), lambda t0: 0,
                                    lambda: DRIVERS) is not None
    stop = (stopped_run / "STOP").stat().st_mtime
    for driver in (1, -1):
        assert call(tmp_path / f"driver{driver}", worktrees, ended=stop + 1, driver=driver) == 2
        assert asked[-1] == stop + 1
    for bar in ({**PASSED["bar_for_pause_f"], "under_the_bar": False}, {"under_the_bar": False, "not_timed": {}}):
        monkeypatch.setattr(check.order_verdict, "verdict", lambda out, bar=bar: {"verdict": "PASS",
                                                                                  "bar_for_pause_f": bar})
        assert call(tmp_path / f"bar{len(asked)}{bar['under_the_bar']}{len(bar)}", worktrees) == 2
    monkeypatch.setattr(check.order_verdict, "verdict", lambda out: {"verdict": "NOT INFORMATIVE"})
    assert call(tmp_path / "blind", worktrees) == 2
    assert ran == [] and events == []
    monkeypatch.setattr(check.order_verdict, "verdict", lambda out: PASSED)
    before = listing(stopped_run)
    # Started (its first take, which refuses here: exit 2 after it), though the order test ended before this STOP.
    assert call(tmp_path / "earlier_stop", worktrees, ended=stop - 3600) == 2 and len(ran) == 1
    assert asked[-2] == stop - 3600 and events == ["awake"] and listing(stopped_run) == before


def test_the_speed_checks_takes_alternate_and_a_fault_leaves_its_text(tmp_path, check, monkeypatch, stopped_run):
    """Six takes in the registered order, each a process of its own run
    serialized with its mode's flag (so `tool_env` gives it the mode's
    settings), the group the first names passed to the others; OPEN while
    they run, the machine held awake first. Ends:
    - six takes: result.json with the rule's decision, the engines' readings
      of each take's window in its row, OPEN removed, the saved gradients
      removed unless --keep-gradients (0);
    - a fault (5), FAULT naming the take and its end, its text in the run's
      LAUNCH_WAIT, no take after it: a failed take, a cut (124), a display
      reset or a reset count that could not be read (asked strictly), a
      start of the display driver, each read after a stop for the user's
      programs too; a stop past half the take's cut; a driver count that
      could not be read is no start;
    - a take that refused (2), or a stop for the user's programs with none
      of those: exit 2, no FAULT.
    LEG_OPEN stands in the run's folder while the takes run, naming the
    check; an ordinary end, or one of exit 2, leaves the run's folder as it
    was. A check interrupted leaves OPEN and LEG_OPEN standing."""
    from scripts.local_machine import COPIES_IN_QUEUE, RESET_CHECK_TIMED_OUT, WAIT_COPIES_ONLY, ToolStopped
    from scripts.teach_legs_local import LEG_OPEN
    events = []
    quiet(check, monkeypatch, events)
    monkeypatch.setattr(check.order_verdict, "verdict", lambda out: PASSED)
    fast = _takes([10.0, 9.0, 9.05, 10.05, 10.1, 9.1])

    def fake(end=None, at=None):
        def run_tool(out, name, cmd, log_name, timeout_min, python, **kw):
            take = int(cmd[cmd.index("--take") + 1])
            marker = stopped_run / LEG_OPEN
            written = {n for n, _, _ in listing(stopped_run)} - {n for n, _, _ in before}
            events.append((take, cmd, kw, (out / "OPEN").exists() and marker.exists() and written == {LEG_OPEN}
                           and f"out {out})" in marker.read_text(encoding="utf-8")
                           and cmd[cmd.index("--stop-prefix") + 1] == "pause F"))
            if take == at and end == "stopped":
                raise ToolStopped("a game at 80% of a GPU engine")
            if take == at and end not in (0, None):
                return end
            row = {k: v for k, v in fast[take - 1].items() if k != "engines"}
            row.update({"chunk": 4, "group": 7, "gradient_t0": 1000.0 * take, "gradient_t1": 1000.0 * take + 1})
            way = "old" if WAIT_COPIES_ONLY in cmd else "new"
            (out / f"first_{way}.pt").write_bytes(b"g")
            with open(out / "takes.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            return 0
        return run_tool
    args = _speed_args(tmp_path, stopped_run)
    _order_test_ended(tmp_path)
    before = listing(stopped_run)
    out = tmp_path / "six"
    asked = []
    assert check.main(args + ["--out", str(out)], runner=fake(),
                      resets=lambda t0, strict=False: asked.append(strict) or 0, starts=lambda t0: 0,
                      sampler=_Sampler, drivers=lambda: DRIVERS) == 0
    assert events[0] == "awake" and all(asked) and len(asked) == 6
    takes = events[1:]
    assert [WAIT_COPIES_ONLY in cmd for _, cmd, _, _ in takes] == [True, False, False, True, True, False]
    assert [COPIES_IN_QUEUE in cmd for _, cmd, _, _ in takes] == [False, True, True, False, False, True]
    assert all(kw["serialize"] is True and kw["cwd"] == check.REPO and marked for _, _, kw, marked in takes)
    assert "--group" not in takes[0][1] and all(cmd[cmd.index("--group") + 1] == "7" for _, cmd, _, _ in takes[1:])
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["decision"]["decision"] == "ADOPT" and result["decision"]["acts"] == "yes"
    assert result["takes"][0]["engines"]["engines_max"] == {"copy": 5.0}
    assert not (out / "OPEN").exists() and not list(out.glob("first_*.pt")) and listing(stopped_run) == before
    del events[:]
    # A driver count that could not be read after a take is no start (before the check, it refuses: above).
    assert check.main(args + ["--out", str(tmp_path / "kept"), "--keep-gradients"], runner=fake(),
                      resets=lambda t0, strict=False: 0, starts=lambda t0: -1 if events else 0,
                      sampler=_Sampler, drivers=lambda: DRIVERS) == 0
    assert len(list((tmp_path / "kept").glob("first_*.pt"))) == 2

    cases = [  # (the end, the take it ends, resets, starts, exit, a fault)
        (1, 3, 0, 0, 5, True), (124, 1, 0, 0, 5, True), (0, 2, 1, 0, 5, True),
        (0, 4, RESET_CHECK_TIMED_OUT, 0, 5, True), (0, 5, 0, 1, 5, True),
        (2, 2, 0, 0, 2, False), ("stopped", 3, 0, 0, 2, False), ("stopped", 2, 0, -1, 2, False),
        ("stopped", 3, 1, 0, 5, True), ("stopped", 6, RESET_CHECK_TIMED_OUT, 0, 5, True),
        ("stopped", 4, 0, 1, 5, True)]
    for n, (end, at, resets, starts, want, fault) in enumerate(cases):
        del events[:]
        out = tmp_path / f"end{n}"
        _order_test_ended(tmp_path)

        def reset_reading(t0, strict=False, v=resets, at=at):
            return v if events[-1][0] == at else 0

        def start_reading(t0, v=starts, at=at):
            return v if events and events[-1][0] == at else 0
        assert check.main(args + ["--out", str(out)], runner=fake(end, at), resets=reset_reading,
                          starts=start_reading, sampler=_Sampler, drivers=lambda: DRIVERS) == want, n
        assert events[-1][0] == at and not (out / "OPEN").exists() and (out / "FAULT").exists() == fault, n
        assert not (out / "result.json").exists() and all(e[3] for e in events[1:]), n
        if fault:
            text = (out / "FAULT").read_text(encoding="utf-8")
            assert check.TOOL in text and f"take {at}" in text and f"display resets {resets}" in text, n
            assert ("a stop (a game at 80% of a GPU engine)" in text) == (end == "stopped"), n
            faults_in_the_run(stopped_run, text)
        assert listing(stopped_run) == before, n
    del events[:]
    _order_test_ended(tmp_path)
    monkeypatch.setattr(check, "CUT_MIN", 0.0)                # any stop is past half the take's cut
    assert check.main(args + ["--out", str(tmp_path / "late")], runner=fake("stopped", 2),
                      resets=lambda t0, strict=False: 0, starts=lambda t0: 0, sampler=_Sampler,
                      drivers=lambda: DRIVERS) == 5
    text = (tmp_path / "late" / "FAULT").read_text(encoding="utf-8")
    assert "take 2" in text and "past half its cut" in text
    faults_in_the_run(stopped_run, text)

    def interrupted(*a, **k):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        check.main(args + ["--out", str(tmp_path / "killed")], runner=interrupted, resets=lambda t0, strict=False: 0,
                   starts=lambda t0: 0, sampler=_Sampler, drivers=lambda: DRIVERS)
    assert (tmp_path / "killed" / "OPEN").exists() and not (tmp_path / "killed" / "FAULT").exists()
    marker = (stopped_run / LEG_OPEN).read_text(encoding="utf-8").splitlines()
    assert marker[1] == f"the copies-in-queue speed check ({check.TOOL}, out {tmp_path / 'killed'})"
    (stopped_run / LEG_OPEN).unlink()
    assert listing(stopped_run) == before

    # Before each take the STOP file must still be the pause's and LEG_OPEN the check's own: else no later take.
    for n, (name, text) in enumerate([("STOP", stop_line("pause E")), (LEG_OPEN, "2026-12-19 03:00:00\nanother\n")]):
        del events[:]
        _order_test_ended(tmp_path)
        inner = fake()

        def changing(out, title, cmd, *a, name=name, text=text, **kw):
            rc = inner(out, title, cmd, *a, **kw)
            if int(cmd[cmd.index("--take") + 1]) == 2:
                (stopped_run / name).write_text(text, encoding="utf-8")
            return rc
        out = tmp_path / f"held{n}"
        assert check.main(args + ["--out", str(out)], runner=changing, resets=lambda t0, strict=False: 0,
                          starts=lambda t0: 0, sampler=_Sampler, drivers=lambda: DRIVERS) == 2, n
        assert [e[0] for e in events[1:]] == [1, 2] and not (out / "OPEN").exists(), n
        assert not (out / "FAULT").exists() and not (out / "result.json").exists(), n
        assert (stopped_run / name).read_text(encoding="utf-8") == text, n
        assert (stopped_run / LEG_OPEN).exists() == (name == LEG_OPEN) and not (stopped_run / "LAUNCH_WAIT").exists()
        (stopped_run / LEG_OPEN).unlink(missing_ok=True)
        (stopped_run / "STOP").write_text(stop_line("pause F"), encoding="utf-8")


@pytest.mark.parametrize("way, env, refused", [
    ("old", {"AMD_SERIALIZE_COPY": "3"}, False), ("new", {"PAL_DISABLE_SDMA": "1"}, False),
    ("old", {"AMD_SERIALIZE_COPY": "3", "AMD_SERIALIZE_KERNEL": "3"}, True),
    ("new", {"PAL_DISABLE_SDMA": "1", "AMD_LOG_LEVEL": "3"}, True),
    ("new", {"PAL_DISABLE_SDMA": "1", "AMD_DIRECT_DISPATCH": "1"}, True),
    ("new", {"PAL_DISABLE_SDMA": "1", "HIP_LAUNCH_BLOCKING": "1"}, True),
    ("new", {"AMD_SERIALIZE_COPY": "3"}, True), ("old", {}, True)])
def test_a_take_runs_under_its_modes_settings_exactly(check, way, env, refused):
    """The settings a take is held to are those scripts/teach_local.py holds
    the mode to in the run."""
    from scripts.local_machine import RUNTIME_MODE_SETTINGS
    assert check.WATCHED == RUNTIME_MODE_SETTINGS
    assert (check.settings_refusal(way, {"PATH": "x", **env}) is not None) is refused


def test_a_take_refuses_before_loading_anything_without_its_mode(tmp_path, check, monkeypatch):
    """Without a mode's flag, or with settings not its mode's, a take
    refuses (2) and writes nothing; on the card, also when torch was
    loaded before the settings were read."""
    from scripts.local_machine import COPIES_IN_QUEUE
    for k in check.WATCHED:
        monkeypatch.delenv(k, raising=False)
    args = ["--part", "take", "--run", str(tmp_path), "--stop-prefix", "pause F", "--games-run", str(tmp_path),
            "--rounds", "1", "1", "--order-test", str(tmp_path), "--out", str(tmp_path)]
    assert check.main(args) == 2
    assert check.main(args + [COPIES_IN_QUEUE, "--device", "cpu"]) == 2
    monkeypatch.setenv("PAL_DISABLE_SDMA", "1")
    assert "torch" in sys.modules and check.main(args + [COPIES_IN_QUEUE]) == 2
    assert list(tmp_path.iterdir()) == []


@needs_core
def test_the_takes_read_the_teachings_next_group_and_its_gradient_alike_both_ways_on_the_cpu(tmp_path, check,
                                                                                            monkeypatch):
    """On the suite's games, from a teaching's state after one step: an old
    take and a new one, each under its mode's settings, take the group the
    teaching takes next, time its gradient and the step's reads and writes,
    and read the same loss, sums and gradient, by value and by bits (the
    second against the first's saved gradient). The weights written back
    are the ones read, and nothing is written in the run's folder."""
    from scripts.local_machine import COPIES_IN_QUEUE, WAIT_COPIES_ONLY
    from test_pg_teach import _fresh, _run_dir, _teaching
    games, run = _run_dir(tmp_path, 1)
    teach = tmp_path / "teach"
    t = _teaching(teach, _fresh(tmp_path, games), run, 1, streams=2, packed=True)
    assert t.run(steps=1) == 0
    state = torch.load(teach / "state.pt", weights_only=True)
    before = listing(teach)
    out = tmp_path / "check"
    out.mkdir()
    for k in check.WATCHED:
        monkeypatch.delenv(k, raising=False)
    base = ["--part", "take", "--run", str(teach), "--stop-prefix", "pause F", "--games-run", str(run), "--rounds",
            "1", "1", "--workers", "0", "--order-test", str(tmp_path), "--out", str(out), "--device", "cpu"]
    monkeypatch.setenv("AMD_SERIALIZE_COPY", "3")
    assert check.main(base + [WAIT_COPIES_ONLY, "--take", "1"]) == 0
    monkeypatch.delenv("AMD_SERIALIZE_COPY")
    monkeypatch.setenv("PAL_DISABLE_SDMA", "1")
    assert check.main(base + [COPIES_IN_QUEUE, "--take", "2"]) == 0
    rows = [json.loads(line) for line in (out / "takes.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["way"] for r in rows] == ["old", "new"]
    assert rows[0]["settings"] == {"AMD_SERIALIZE_COPY": "3"} and rows[1]["settings"] == {"PAL_DISABLE_SDMA": "1"}
    assert {r["group"] for r in rows} == {int(state["group"])} and {r["chunk"] for r in rows} == {int(state["chunk"])}
    assert all(r["gradient_s"] > 0 and r["reads_s"] >= 0 and r["writes_s"] >= 0 and r["time_steps"] > 0
               and r["seconds"] == pytest.approx(r["gradient_s"] + r["reads_s"] + r["writes_s"]) for r in rows)
    assert rows[0]["parameters"] == rows[1]["parameters"] > 0 and not any(r["reads_wait"] for r in rows)
    assert (rows[0]["loss_hex"], rows[0]["sums_hex"]) == (rows[1]["loss_hex"], rows[1]["sums_hex"])
    against = rows[1]["against_the_first_old"]
    assert against["same"] and against["bits_differ"] == [] and "against_the_first_old" not in rows[0]
    assert (out / "first_old.pt").is_file() and (out / "first_new.pt").is_file()
    assert listing(teach) == before
