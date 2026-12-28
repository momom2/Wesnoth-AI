"""scripts/teach_legs_local.py: the teaching in legs with a match after
each, on stand-ins for the tool and the match (no GPU, no network)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import teach_legs_local as tl  # noqa: E402
from scripts.gpu_yield import GpuYield  # noqa: E402
from scripts.local_machine import RESET_CHECK_TIMED_OUT, UNWAITED_LAUNCHES, ToolStopped  # noqa: E402
from scripts.mode_driver import MODE_DRIVER  # noqa: E402
from scripts.unwaited import LAUNCH_WAIT, LEG_OPEN  # noqa: E402
from helpers.driver_readings import DRIVER, NEW_DRIVER  # noqa: E402
from helpers.driver_readings import readings as _readings  # noqa: E402
from helpers.driver_readings import write_verdict as _order_test  # noqa: E402

TOOL_ARGS = ["--start", "fresh.pt", "--run", "loop", "--rounds", "609", "1027", "--lr", "1e-4", "--warmup", "100",
             "--seed", "20261204", "--group-decisions", "2600", "--probe-every", "100", "--device", "cuda",
             "--fp16", "--packed-trunk"]
STEP_DECISIONS = 100


class FakeTools:
    """run_tool's stand-in. The teaching tool takes steps until
    --until-step or until its games end (`games_end` steps), writing its
    log and its network; a match reads `elo(step)`, with all its games
    unless `short` names its step; `fail` maps a part's name to the exit
    status it ends with instead."""

    def __init__(self, elo, games_end=10 ** 9, short=(), fail=None):
        self.calls = []
        self.elo, self.games_end, self.short, self.fail = elo, games_end, set(short), dict(fail or {})

    def names(self):
        return [name for name, _, _ in self.calls]

    def network(self, step):
        """What the checkpoint of the match at `step` says."""
        return f"the network after {step} steps"

    def __call__(self, out, name, cmd, log_name, timeout_min, python, **kw):
        self.calls.append((name, list(cmd), timeout_min))
        if name in self.fail:
            return self.fail.pop(name)

        def arg(flag):
            return cmd[cmd.index(flag) + 1]
        if cmd[0] == "scripts/teach_local.py":
            assert cmd[1:cmd.index("--")] in ([], *([f] for f in UNWAITED_LAUNCHES)) and python == "gpu-python"
            d, target = Path(arg("--out")), int(arg("--until-step"))
            step, _ = tl.taught(d)
            with open(d / "log.jsonl", "a", encoding="utf-8") as f:
                while step < min(target, self.games_end):
                    step += 1
                    f.write(json.dumps({"step": step, "decisions": STEP_DECISIONS}) + "\n")
            (d / "pi.pt").write_text(f"the network after {step} steps", encoding="utf-8")
            return 0
        if cmd[0] == "scripts/match_local.py":
            d = Path(arg("--out"))
            d.mkdir(parents=True, exist_ok=True)
            step = int(d.name.split("_")[1])
            assert Path(arg("--checkpoint")).read_text(encoding="utf-8") == self.network(step)
            whole = step not in self.short
            (d / "result.json").write_text(json.dumps({
                "elo": self.elo(step), "se": 14.5, "complete": whole, "decisive": 800 if whole else 500,
                "wins": 300}), encoding="utf-8")
            return 0 if whole else 3
        raise AssertionError(f"an unexpected tool: {cmd[:2]}")


def _legs(tmp_path, fake, *extra, resets=None, gpu_yield=None, match_yield=None, driver_starts=None,
          drivers=None, mode_starts=None):
    """The runner on the stand-ins. Under --copies-in-queue its order test
    is a folder of tmp_path's unless `extra` names one; the driver is read
    only when `drivers` and `mode_starts` are given."""
    if tl.COPIES_IN_QUEUE in extra and "--order-test" not in extra:
        extra = (*extra, "--order-test", str(tmp_path / "order"))
    args = tl.parse_args(["--out", str(tmp_path / "teach"), "--leg-steps", "10", "--threshold", "167",
                          "--python", "gpu-python", "--tools-python", "cpu-python", *extra])
    args.out.mkdir(parents=True, exist_ok=True)
    legs = tl.Legs(args, TOOL_ARGS, runner=fake, resets=resets or (lambda t0: 0), gpu_yield=gpu_yield,
                   match_yield=match_yield, driver_starts=driver_starts, drivers=drivers, mode_starts=mode_starts)
    legs.poll_s, legs.settle_s, legs.driver_quiet_s = 0.01, 0.0, 0.0
    return legs


def _reset_during(fake, part):
    """display_resets_since's stand-in: one reset while the stand-in's last
    tool was a `part` ("leg" or "match"), none otherwise."""
    return lambda t0: int(fake.names()[-1].startswith(part))


def _records(out: Path):
    return json.loads((out / "legs.json").read_text(encoding="utf-8"))


def test_legs_and_matches_until_a_match_reads_the_threshold(tmp_path):
    """Each leg runs the tool to the next ten steps, its network is kept
    and matched, and the run ends at the first match at or above the
    threshold. A later start runs nothing."""
    fake = FakeTools(elo={10: -400.0, 20: 20.0, 30: 170.5}.get)
    legs = _legs(tmp_path, fake)
    out = legs.out
    assert legs.run() == 0
    assert fake.names() == ["leg to step 10", "match at step 10", "leg to step 20", "match at step 20",
                            "leg to step 30", "match at step 30"]
    recs = _records(out)
    assert [(r["step"], r["decisions"], r["elo"], r["complete"]) for r in recs] == [
        (10, 1000, -400.0, True), (20, 2000, 20.0, True), (30, 3000, 170.5, True)]
    assert "+170.5" in (out / "REACHED").read_text(encoding="utf-8") and not (out / "ENDED").exists()
    assert (out / "legs" / "step_000020" / "pi.pt").read_text(encoding="utf-8") == "the network after 20 steps"
    assert recs[1]["checkpoint"] == str(out / "legs" / "step_000020" / "pi.pt")
    _, teach, cut = fake.calls[0]
    assert teach == (["scripts/teach_local.py", "--"] + TOOL_ARGS
                     + ["--out", str(out), "--until-step", "10", "--save-minutes", "30.0"])
    assert cut == 60.0                                      # ten steps at 6 minutes each
    match = " ".join(fake.calls[1][1])
    for part in ("scripts/match_local.py --label t000010", f"--out {out / 'matches' / 'step_000010'}",
                 "--games 800 --sampled-candidate --python gpu-python --tools-python cpu-python",
                 "--jobs 64 --worker-games 8 --max-batch 32 --games-per-h 600.0 --normal-priority"):
        assert part in match, part
    assert _legs(tmp_path, fake).run() == 0 and len(fake.calls) == 6


def test_what_a_person_wrote_in_stop_stays_above_the_runs_own_reason(tmp_path):
    """The leg fails by itself before its tool has read the STOP."""
    class Stopped(FakeTools):
        def __call__(self, out, name, *rest, **kw):
            (Path(out) / "STOP").write_text("I want the card\n", encoding="utf-8")
            return super().__call__(out, name, *rest, **kw)
    legs = _legs(tmp_path, Stopped(elo=lambda step: 0.0, fail={"leg to step 10": 1}))
    assert legs.run() == tl.EXIT_FAILED
    said = (legs.out / "STOP").read_text(encoding="utf-8").split("A STOP stood here when the run wrote: ")
    assert said[0].strip() == "I want the card" and said[1].startswith("the leg to step 10 ended rc=1")


def test_without_a_threshold_no_reading_ends_the_teaching(tmp_path):
    """The user's word of 2026-12-08: no reading ends the teaching. Without
    --threshold a match far above any level is one more reading, and the
    legs go on until the stored games are used up."""
    fake = FakeTools(elo=lambda step: 900.0, games_end=25)
    args = tl.parse_args(["--out", str(tmp_path / "teach"), "--leg-steps", "10", "--python", "gpu-python",
                          "--tools-python", "cpu-python"])
    assert args.threshold is None
    args.out.mkdir(parents=True)
    legs = tl.Legs(args, TOOL_ARGS, runner=fake, resets=lambda t0: 0)
    legs.poll_s = 0.01
    assert legs.run() == 0
    assert fake.names() == ["leg to step 10", "match at step 10", "leg to step 20", "match at step 20",
                            "leg to step 30", "match at step 25"]
    assert [r["elo"] for r in _records(legs.out)] == [900.0, 900.0, 900.0]
    assert not (legs.out / "REACHED").exists() and "used up" in (legs.out / "ENDED").read_text(encoding="utf-8")


@pytest.mark.parametrize("games_end, names, last", [
    (25, ["leg to step 10", "match at step 10", "leg to step 20", "match at step 20", "leg to step 30",
          "match at step 25"], "its match is the last"),
    (20, ["leg to step 10", "match at step 10", "leg to step 20", "match at step 20", "leg to step 30"],
     "which a match has read"),
])
def test_the_teaching_ends_when_the_stored_games_are_used_up(tmp_path, games_end, names, last):
    """The tool ends short of a leg's steps when it has no game left: its
    last network is matched once, and the run ends."""
    fake = FakeTools(elo=lambda step: -100.0, games_end=games_end)
    legs = _legs(tmp_path, fake)
    assert legs.run() == 0
    assert fake.names() == names
    assert [r["step"] for r in _records(legs.out)] == sorted({10, 20, games_end})
    assert last in (legs.out / "ENDED").read_text(encoding="utf-8") and not (legs.out / "REACHED").exists()
    assert _legs(tmp_path, fake).run() == 0 and fake.names() == names


def test_the_teaching_ends_after_the_match_at_its_last_step(tmp_path):
    """--last-step: the match at that leg's end is the last, whatever it
    reads, with stored games left. A start with no ENDED, as after a stop
    between the match and the file, writes it and runs nothing; one with a
    later last step, or none, goes on with the teaching. A last step inside
    a leg is refused."""
    names = ["leg to step 10", "match at step 10", "leg to step 20", "match at step 20"]
    fake = FakeTools(elo=lambda step: -100.0, short={20})
    legs = _legs(tmp_path, fake, "--last-step", "20")
    ended = legs.out / "ENDED"
    assert legs.run() == 0 and fake.names() == names
    assert "--last-step 20" in ended.read_text(encoding="utf-8") and not (legs.out / "REACHED").exists()
    ended.unlink()
    assert _legs(tmp_path, fake, "--last-step", "20").run() == 0 and fake.names() == names and ended.is_file()
    ended.unlink()
    (legs.out / "STOP").write_text("not yet\n", encoding="utf-8")
    assert _legs(tmp_path, fake, "--last-step", "20").run() == tl.EXIT_STOP and not ended.exists()
    (legs.out / "STOP").unlink()
    assert _legs(tmp_path, fake, "--last-step", "30").run() == 0
    assert fake.names() == [*names, "leg to step 30", "match at step 30"] and ended.is_file()
    for inside in ("15", "0", "-10"):
        with pytest.raises(SystemExit):
            _legs(tmp_path, fake, "--last-step", inside)


def test_the_tools_stops_are_passed_on_and_any_other_end_writes_a_stop(tmp_path):
    from tools.pg_teach import EXIT_BARRIER, EXIT_FAILED, EXIT_STOP
    assert (tl.EXIT_STOP, tl.EXIT_FAILED, tl.EXIT_BARRIER) == (EXIT_STOP, EXIT_FAILED, EXIT_BARRIER)
    for status in (EXIT_STOP, EXIT_FAILED, EXIT_BARRIER):          # the tool wrote its own STOP, or was asked
        fake = FakeTools(elo=lambda step: 0.0, fail={"leg to step 10": status})
        legs = _legs(tmp_path / str(status), fake)
        assert legs.run() == status and fake.names() == ["leg to step 10"]
        assert not (legs.out / "STOP").exists()
    for status, word in ((1, "rc=1"), (124, "past its cut")):
        fake = FakeTools(elo=lambda step: 0.0, fail={"leg to step 10": status})
        legs = _legs(tmp_path / str(status), fake)
        assert legs.run() == tl.EXIT_FAILED
        assert word in (legs.out / "STOP").read_text(encoding="utf-8")
        assert _legs(tmp_path / str(status), fake).run() == tl.EXIT_STOP and len(fake.calls) == 1


def _waits(fake):
    """For each leg the stand-in ran: whether the tool was given one of
    the options under which its launches do not wait (at each copy only,
    or with its copies in the kernels' queue)."""
    return [cmd[1:cmd.index("--")] in ([f] for f in UNWAITED_LAUNCHES)
            for name, cmd, _ in fake.calls if name.startswith("leg")]


def _given(fake):
    """The options the stand-in's legs were given, each once."""
    return {tuple(cmd[1:cmd.index("--")]) for name, cmd, _ in fake.calls if name.startswith("leg")}


@pytest.mark.parametrize("flag", UNWAITED_LAUNCHES)
def test_copies_only_until_something_goes_wrong_and_then_serialized_for_good(tmp_path, flag):
    """Under --wait-copies-only, or --copies-in-queue, the tool gets the
    flag before its `--`. Its stop on request (2) and its end for the
    card's room (7) change nothing. Any other end of a leg, or a display
    reset during a match, writes LAUNCH_WAIT, and every leg after it runs
    without the flag, across restarts. Without the option nothing is
    written."""
    fake = FakeTools(elo=lambda step: 0.0, games_end=20, fail={"leg to step 10": tl.EXIT_ROOM})
    legs = _legs(tmp_path / "clean", fake, flag)
    assert legs.run() == 0 and (legs.out / "ENDED").exists()
    assert _waits(fake) == [True, True, True, True] and not (legs.out / LAUNCH_WAIT).exists()
    assert _given(fake) == {(flag,)}
    fake = FakeTools(elo=lambda step: 0.0, fail={"leg to step 10": tl.EXIT_STOP})
    legs = _legs(tmp_path / "asked", fake, flag)
    assert legs.run() == tl.EXIT_STOP and not (legs.out / LAUNCH_WAIT).exists()

    for status in (tl.EXIT_FAILED, tl.EXIT_BARRIER, 1, 124):
        fake = FakeTools(elo=lambda step: 0.0, games_end=10, fail={"leg to step 10": status})
        legs = _legs(tmp_path / f"rc{status}", fake, flag)
        assert legs.run() in (status, tl.EXIT_FAILED)
        assert f"rc={status}" in (legs.out / LAUNCH_WAIT).read_text(encoding="utf-8")
        assert "every leg runs serialized" in (legs.out / "runner.log").read_text(encoding="utf-8")
        (legs.out / "STOP").unlink(missing_ok=True)                 # a person looked, and starts it again
        assert _legs(tmp_path / f"rc{status}", fake, flag).run() == 0
        assert _waits(fake) == [True, False, False] and _given(fake) == {(flag,), ()}

    fake = FakeTools(elo=lambda step: 0.0, games_end=20)
    legs = _legs(tmp_path / "match", fake, flag, resets=_reset_during(fake, "match"))
    assert legs.run() == tl.EXIT_FAILED and fake.names() == ["leg to step 10", "match at step 10"]
    assert "4101" in (legs.out / LAUNCH_WAIT).read_text(encoding="utf-8")
    (legs.out / "STOP").unlink()
    again = _legs(tmp_path / "match", fake, flag)
    assert again.run() == 0 and _waits(fake) == [True, False, False, False]

    fake = FakeTools(elo=lambda step: 0.0, fail={"leg to step 10": 1})
    legs = _legs(tmp_path / "without", fake)
    assert legs.run() == tl.EXIT_FAILED and _waits(fake) == [False]
    assert not (legs.out / LAUNCH_WAIT).exists()


def _driver_starts(answers):
    """display_driver_starts_since's stand-in: `answers` in the order they
    are asked for, then none."""
    return lambda t0: answers.pop(0) if answers else 0


class FailingLegs(FakeTools):
    """Its first `n` legs end rc=1 without a step."""

    def __init__(self, n, **kw):
        super().__init__(**kw)
        self.left = n

    def __call__(self, out, name, cmd, log_name, timeout_min, python, **kw):
        if name.startswith("leg") and self.left:
            self.left -= 1
            self.calls.append((name, list(cmd), timeout_min))
            return 1
        return super().__call__(out, name, cmd, log_name, timeout_min, python, **kw)


@pytest.mark.parametrize("flag", [(), *((f,) for f in UNWAITED_LAUNCHES)])
def test_a_leg_that_fails_at_a_start_of_the_display_driver_runs_again(tmp_path, flag):
    """A driver update ends every job on the card: on 2026-12-17 the tool
    ended rc=1 as the vendor's installer replaced the driver, with no
    display reset. Such an end is not the tool's and does not stop the
    run: no STOP file, and the leg runs again once no start is logged any
    more (here at the second asking). Under either option it runs again
    serialized: LAUNCH_WAIT is written with the driver named in it, since
    the option's order test is owed on the new driver (under
    --copies-in-queue the extended one)."""
    fake = FailingLegs(1, elo=lambda step: 0.0, games_end=10)
    answers = [4, 2, 0]                     # at the failed end, then twice while the driver settles
    legs = _legs(tmp_path, fake, *flag, driver_starts=_driver_starts(answers))
    assert legs.run() == 0 and (legs.out / "ENDED").exists() and answers == []
    assert fake.names() == ["leg to step 10", "leg to step 10", "match at step 10", "leg to step 20"]
    assert _waits(fake) == [bool(flag), False, False]
    assert not (legs.out / "STOP").exists() and not (legs.out / LEG_OPEN).exists()
    assert (legs.out / LAUNCH_WAIT).exists() == bool(flag)
    if flag:
        why = (legs.out / LAUNCH_WAIT).read_text(encoding="utf-8")
        assert "display driver" in why and "the order test is owed on this driver" in why
        assert ("training/metrics/no_drain_20261219/run_order_tests.py" in why) == (flag == (tl.COPIES_IN_QUEUE,))
        assert ("training/metrics/wait_cause_20261216/run_copy_tests.ps1" in why) == (flag == (tl.WAIT_COPIES_ONLY,))
    said = (legs.out / "runner.log").read_text(encoding="utf-8")
    assert "ended rc=1 as Windows configured or started the display driver (4 such event(s))" in said
    assert "display driver" in (legs.out / "warnings.log").read_text(encoding="utf-8")


def test_a_failed_leg_with_no_start_of_the_driver_stops_as_before(tmp_path):
    """No start logged, or a reading that gave no count: the failed end is
    the tool's, with its STOP file and, under --wait-copies-only,
    LAUNCH_WAIT."""
    from scripts.local_machine import DRIVER_CHECK_FAILED
    for k, answer in enumerate((0, DRIVER_CHECK_FAILED)):
        fake = FailingLegs(1, elo=lambda step: 0.0, games_end=10)
        legs = _legs(tmp_path / str(k), fake, tl.WAIT_COPIES_ONLY, driver_starts=_driver_starts([answer]))
        assert legs.run() == tl.EXIT_FAILED and fake.names() == ["leg to step 10"]
        assert "rc=1" in (legs.out / "STOP").read_text(encoding="utf-8")
        assert "rc=1" in (legs.out / LAUNCH_WAIT).read_text(encoding="utf-8")


def test_three_ends_in_a_row_at_a_start_of_the_driver_stop_the_run(tmp_path):
    """A card that does not come back after the driver's start: the third
    such end with no step between them stops the run, with a STOP file
    that says so. Two of them, and then a leg that takes its steps, do
    not."""
    fake = FailingLegs(3, elo=lambda step: 0.0, games_end=10)
    legs = _legs(tmp_path / "three", fake, tl.WAIT_COPIES_ONLY, driver_starts=_driver_starts([1, 0, 1, 0, 1]))
    assert legs.run() == tl.EXIT_FAILED and fake.names() == ["leg to step 10"] * 3
    why = (legs.out / "STOP").read_text(encoding="utf-8")
    assert "3 parts in a row failed at a start of the display driver" in why and "come back" in why
    assert _waits(fake) == [True, False, False]

    fake = FailingLegs(2, elo=lambda step: 0.0, games_end=10)
    legs = _legs(tmp_path / "two", fake, tl.WAIT_COPIES_ONLY, driver_starts=_driver_starts([1, 0, 1, 0]))
    assert legs.run() == 0 and fake.names()[:3] == ["leg to step 10"] * 3 and not (legs.out / "STOP").exists()


@pytest.mark.parametrize("flag", [(), *((f,) for f in UNWAITED_LAUNCHES)])
def test_a_reset_or_the_tools_own_stop_stands_whatever_the_driver_did(tmp_path, flag):
    """A display reset during the leg stops the run even with a start of
    the driver logged, and so do the tool's own stops (5, 6): the starts
    are not even asked for."""
    fake = FailingLegs(1, elo=lambda step: 0.0, games_end=10)
    answers = [5]
    legs = _legs(tmp_path / "reset", fake, *flag, resets=lambda t0: 1, driver_starts=_driver_starts(answers))
    assert legs.run() == tl.EXIT_FAILED and fake.names() == ["leg to step 10"] and answers == [5]
    assert "4101" in (legs.out / "STOP").read_text(encoding="utf-8")
    assert (legs.out / LAUNCH_WAIT).exists() == bool(flag)
    for status in (tl.EXIT_FAILED, tl.EXIT_BARRIER):
        fake = FakeTools(elo=lambda step: 0.0, fail={"leg to step 10": status})
        legs = _legs(tmp_path / str(status), fake, *flag, driver_starts=_driver_starts(answers))
        assert legs.run() == status and fake.names() == ["leg to step 10"] and answers == [5]
        assert (legs.out / LAUNCH_WAIT).exists() == bool(flag)


def test_a_match_that_fails_at_a_start_of_the_display_driver_is_played_on(tmp_path):
    """The match's tool fails as the driver starts: the same command runs
    again (it plays on from its games on disk) and its reading is
    recorded whole; under --wait-copies-only the next leg runs
    serialized. With no start logged, a failed match is recorded as it
    is, as before."""
    fake = FakeTools(elo=lambda step: 12.0, games_end=10, fail={"match at step 10": 1})
    legs = _legs(tmp_path / "driver", fake, tl.WAIT_COPIES_ONLY, driver_starts=_driver_starts([2, 0]))
    assert legs.run() == 0
    assert fake.names() == ["leg to step 10", "match at step 10", "match at step 10", "leg to step 20"]
    assert [(r["step"], r["complete"], r["elo"]) for r in _records(legs.out)] == [(10, True, 12.0)]
    assert not (legs.out / "STOP").exists() and _waits(fake) == [True, False]
    assert "the match at step 10 ended rc=1" in (legs.out / LAUNCH_WAIT).read_text(encoding="utf-8")

    fake = FakeTools(elo=lambda step: 12.0, games_end=10, fail={"match at step 10": 1})
    legs = _legs(tmp_path / "none", fake)
    assert legs.run() == 0 and fake.names() == ["leg to step 10", "match at step 10", "leg to step 20"]
    assert [(r["step"], r["complete"]) for r in _records(legs.out)] == [(10, False)]


@pytest.mark.parametrize("flag", [(), *((f,) for f in UNWAITED_LAUNCHES)])
def test_a_display_reset_while_the_tool_runs_ends_the_leg_whatever_its_status(tmp_path, flag):
    """The tool reads the resets once a step, before its update, so one in
    its last moments goes unseen and it ends well. The runner reads them
    over the tool's whole life: the run stops with a STOP file, and under
    --wait-copies-only the launches' wait is back for good."""
    fake = FakeTools(elo=lambda step: 0.0, games_end=20)
    legs = _legs(tmp_path, fake, *flag, resets=_reset_during(fake, "leg"))
    assert legs.run() == tl.EXIT_FAILED and fake.names() == ["leg to step 10"]
    why = "1 display-driver reset(s) (System event 4101) during the leg to step 10"
    assert why in (legs.out / "STOP").read_text(encoding="utf-8")
    assert (legs.out / LAUNCH_WAIT).exists() == bool(flag) and not (legs.out / LEG_OPEN).exists()
    if flag:
        assert why in (legs.out / LAUNCH_WAIT).read_text(encoding="utf-8")
        (legs.out / "STOP").unlink()
        assert _legs(tmp_path, fake, *flag).run() == 0 and _waits(fake) == [True, False, False, False]


class AskedFirst(FakeTools):
    """A stand-in that asks its poll before the tool does anything, as
    run_tool asks it while the tool runs: a reason ends the tool there."""

    def __call__(self, out, name, cmd, log_name, timeout_min, python, **kw):
        why = kw["poll"]() if kw.get("poll") else None
        if why:
            self.calls.append((name, list(cmd), timeout_min))
            raise ToolStopped(why)
        return super().__call__(out, name, cmd, log_name, timeout_min, python, **kw)


def _taken_once(poll: int = 1):
    """A policy under which the user's programs take the card at the
    `poll`-th reading of a tool's life and have left it at every other."""
    card = "0x00000000_0x0000cb34"
    held = [900.0] * poll + [4400.0]
    return GpuYield(threshold=0, busy_samples=1, memory_mb=2600, quiet_minutes=0.001,
                    memory_sample=lambda: ({card: held.pop(0) if held else 900.0}, {}))


@pytest.mark.parametrize("flag", UNWAITED_LAUNCHES)
def test_a_leg_stopped_for_the_users_programs_is_not_run_again_after_a_reset(tmp_path, flag):
    """A tool stopped for the user's programs is run again as it was once
    they have left. Not after a display reset during the stopped run: the
    new process would count resets from its own start, and under
    --wait-copies-only would run with its launches not waiting again."""
    fake = AskedFirst(elo=lambda step: 0.0, games_end=10)
    legs = _legs(tmp_path / "quiet", fake, flag, "--yield-gpu-mb", "2600", gpu_yield=_taken_once())
    assert legs.run() == 0 and fake.names() == ["leg to step 10", "leg to step 10", "match at step 10",
                                                "leg to step 20"]
    assert _waits(fake) == [True, True, True] and not (legs.out / LAUNCH_WAIT).exists()

    fake = AskedFirst(elo=lambda step: 0.0, games_end=10)
    legs = _legs(tmp_path / "reset", fake, flag, "--yield-gpu-mb", "2600", gpu_yield=_taken_once(),
                 resets=_reset_during(fake, "leg"))
    assert legs.run() == tl.EXIT_FAILED and fake.names() == ["leg to step 10"]
    assert "display-driver reset" in (legs.out / LAUNCH_WAIT).read_text(encoding="utf-8")
    assert "display-driver reset" in (legs.out / "STOP").read_text(encoding="utf-8")


@pytest.mark.parametrize("flag", [(), *((f,) for f in UNWAITED_LAUNCHES)])
def test_a_tool_that_takes_no_step_is_cut_and_one_that_takes_steps_is_not(tmp_path, flag):
    """A tool hung on the card takes no step and never ends: the leg's own
    cut is hours away. After --step-stall-min minutes of the tool's
    running without a step, the leg is cut and the run stops; under
    --wait-copies-only the launches' wait is back. A tool that takes a
    step between two polls is left alone however long it runs."""
    fake = FakeTools(elo=lambda step: 0.0, games_end=10)
    polls = []

    def hung(out, name, cmd, *a, **kw):
        fake.calls.append((name, list(cmd), 0))
        for _ in range(50):
            polls.append(1)
            why = kw["poll"]()
            if why:
                raise ToolStopped(why)
        raise AssertionError("fifty polls without a step and no cut")
    legs = _legs(tmp_path / "hung", hung, *flag, "--step-stall-min", "0.001")       # 0.06 s: six polls of 0.01 s
    assert legs.run() == tl.EXIT_FAILED and len(polls) == 6
    why = "the leg to step 10 took no step for 0 min of the tool's running"
    assert why in (legs.out / "STOP").read_text(encoding="utf-8")
    assert (legs.out / LAUNCH_WAIT).exists() == bool(flag) and not (legs.out / LEG_OPEN).exists()

    def slow(out, name, cmd, *a, **kw):
        if name.startswith("leg"):
            d = Path(cmd[cmd.index("--out") + 1])
            for step in range(1, 31):                          # thirty polls, a step before every third
                if step % 3 == 0:
                    with open(d / "log.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"step": 100 + step, "decisions": 1}) + "\n")
                    os.utime(d / "log.jsonl", (step, step))    # each step a time of its own, whatever the clock's grain
                assert kw["poll"]() is None
        return fake(out, name, cmd, *a, **kw)
    legs = _legs(tmp_path / "slow", slow, *flag, "--step-stall-min", "0.001")
    assert legs.run() == 0 and not (legs.out / "STOP").exists() and not (legs.out / LAUNCH_WAIT).exists()


@pytest.mark.parametrize("flag", UNWAITED_LAUNCHES)
def test_the_marker_of_a_leg_whose_launches_do_not_wait_stands_while_the_tool_runs(tmp_path, flag):
    """LEG_OPEN holds when the tool began and which leg it is, only under
    the flag, only while the tool runs, and not once LAUNCH_WAIT stands."""
    fake = FakeTools(elo=lambda step: 0.0, games_end=10)
    seen = []

    def spy(out, name, cmd, *a, **kw):
        marker = Path(out) / LEG_OPEN
        seen.append((name, marker.read_text(encoding="utf-8").splitlines() if marker.exists() else None))
        return fake(out, name, cmd, *a, **kw)
    legs = _legs(tmp_path / "with", spy, flag)
    t0 = time.time()
    assert legs.run() == 0 and not (legs.out / LEG_OPEN).exists()
    assert [name for name, _ in seen] == ["leg to step 10", "match at step 10", "leg to step 20"]
    (_, first), (_, during_match), (_, last) = seen
    assert first[1] == "leg to step 10" and last[1] == "leg to step 20" and during_match is None
    began = [time.mktime(time.strptime(m[0], "%Y-%m-%d %H:%M:%S")) for m in (first, last)]
    assert t0 - 5 <= began[0] <= began[1] <= t0 + 60
    seen.clear()
    assert _legs(tmp_path / "without", spy).run() == 0 and all(marker is None for _, marker in seen)
    seen.clear()
    back = _legs(tmp_path / "back", spy, flag)
    (back.out / LAUNCH_WAIT).write_text("a person has not removed it\n", encoding="utf-8")
    assert back.run() == 0 and all(marker is None for _, marker in seen) and _waits(fake)[-2:] == [False, False]


@pytest.mark.parametrize("marker", ["2026-12-16 03:00:00\nleg to step 10\n", ""])
@pytest.mark.parametrize("flag", UNWAITED_LAUNCHES)
def test_a_tool_whose_end_no_runner_saw_puts_the_wait_back(tmp_path, marker, flag):
    """The runner was killed, or the machine went down or was restarted,
    while a tool's launches did not wait: LEG_OPEN still stands at the next
    start. Nothing tells such an end from a fault of the card's, so the
    launches' wait is back for good, whatever ended the tool, whatever the
    marker holds, and with the option or without it on this start. No
    marker, nothing held."""
    for name, extra in (("with", (flag,)), ("without", ())):
        fake = FakeTools(elo=lambda step: 0.0, games_end=10)
        legs = _legs(tmp_path / name, fake, *extra)
        (legs.out / LEG_OPEN).write_text(marker, encoding="utf-8")
        assert legs.run() == 0 and not (legs.out / LEG_OPEN).exists()
        assert _waits(fake) == [False, False]
        why = (legs.out / LAUNCH_WAIT).read_text(encoding="utf-8")
        assert "no runner saw the end" in why
        assert ("leg to step 10, begun 2026-12-16 03:00:00" in why) == bool(marker)
        assert why.strip() in (legs.out / "warnings.log").read_text(encoding="utf-8")
    fake = FakeTools(elo=lambda step: 0.0, games_end=10)
    legs = _legs(tmp_path / "none", fake, flag)
    assert legs.run() == 0 and _waits(fake) == [True, True] and not (legs.out / LAUNCH_WAIT).exists()
    assert not (legs.out / "warnings.log").exists()


@pytest.mark.parametrize("flag", UNWAITED_LAUNCHES)
@pytest.mark.parametrize("error", [OSError("no room left on the disk"), KeyboardInterrupt()])
def test_an_error_or_an_interruption_of_the_runners_during_a_leg_puts_the_wait_back(tmp_path, error, flag):
    """An error on the runner's side while the tool's launches do not wait
    (it could not write its log, say), or its interruption, tells nothing
    of how the tool ended: the wait at each launch is back, and the error
    is raised as it was."""
    def broken(out, name, cmd, *a, **kw):
        raise error
    legs = _legs(tmp_path, broken, flag)
    with pytest.raises(type(error)):
        legs.run()
    why = (legs.out / LAUNCH_WAIT).read_text(encoding="utf-8")
    assert f"an error of the runner's ({type(error).__name__}: {error})" in why
    assert not (legs.out / LEG_OPEN).exists()
    plain = _legs(tmp_path / "without", broken)
    with pytest.raises(type(error)):
        plain.run()
    assert not (plain.out / LAUNCH_WAIT).exists()


class HungAtFirst(FakeTools):
    """A stand-in whose first tool takes no step and asks its poll, as
    run_tool does while a tool runs, until a reason ends it."""

    def __call__(self, out, name, cmd, log_name, timeout_min, python, **kw):
        if self.calls:
            return super().__call__(out, name, cmd, log_name, timeout_min, python, **kw)
        self.calls.append((name, list(cmd), timeout_min))
        for _ in range(50):
            why = kw["poll"]()
            if why:
                raise ToolStopped(why)
        raise AssertionError("fifty polls and no reason to stop")


@pytest.mark.parametrize("flag", UNWAITED_LAUNCHES)
def test_a_tool_stopped_after_long_without_a_step_is_run_again_serialized(tmp_path, flag):
    """A tool that hangs is stopped for the user's programs before the
    stall's cut. Its stop is not taken for that of a tool that was taking
    steps: under --wait-copies-only the launches' wait is back, and the
    same leg's next start is serialized. (A tool stopped at its first
    poll is run again as it was: the test of the reset, above.)"""
    fake = HungAtFirst(elo=lambda step: 0.0, games_end=10)
    # The stall's cut is at six polls without a step (0.06 s of 0.01 s polls); the user's programs take the
    # card at the fourth, past half of it.
    legs = _legs(tmp_path / "with", fake, flag, "--yield-gpu-mb", "2600", "--step-stall-min", "0.001",
                 gpu_yield=_taken_once(poll=4))
    assert legs.run() == 0
    assert fake.names() == ["leg to step 10", "leg to step 10", "match at step 10", "leg to step 20"]
    assert _waits(fake) == [True, False, False]
    why = (legs.out / LAUNCH_WAIT).read_text(encoding="utf-8")
    assert "the leg to step 10 was stopped (the GPU yielded to the user" in why and "without a step" in why
    assert not (legs.out / "STOP").exists() and not (legs.out / LEG_OPEN).exists()

    fake = HungAtFirst(elo=lambda step: 0.0, games_end=10)
    plain = _legs(tmp_path / "without", fake, "--yield-gpu-mb", "2600", "--step-stall-min", "0.001",
                  gpu_yield=_taken_once(poll=4))
    assert plain.run() == 0 and len(fake.calls) == 4 and not (plain.out / LAUNCH_WAIT).exists()


@pytest.mark.parametrize("flag", UNWAITED_LAUNCHES)
def test_a_reset_count_that_cannot_be_read_is_not_taken_for_none(tmp_path, monkeypatch, flag):
    """After a tool whose launches did not wait, the resets are read once
    the log has had time to hold one, and strictly: no count is not
    "none". A reading that gives none ends the leg and puts the wait back.
    A match's tool, and a serialized leg's, are read as before."""
    fake = FakeTools(elo=lambda step: 0.0, games_end=10)
    legs = _legs(tmp_path / "unread", fake, flag, resets=lambda t0: RESET_CHECK_TIMED_OUT)
    assert legs.run() == tl.EXIT_FAILED and fake.names() == ["leg to step 10"]
    for name in ("STOP", LAUNCH_WAIT):
        assert "the display-reset check gave no count twice after the leg to step 10" in (
            legs.out / name).read_text(encoding="utf-8")

    asked, slept = [], []
    monkeypatch.setattr(tl, "display_resets_since", lambda t0, strict=False: asked.append(strict) or 0)
    monkeypatch.setattr(tl.time, "sleep", slept.append)
    order = tmp_path / "order"                     # the copies-in-queue mode's order test, read on this driver
    _order_test(order, DRIVER, ended=time.time() - 60)
    monkeypatch.setattr(tl, "display_drivers", lambda: DRIVER)
    monkeypatch.setattr(tl, "display_driver_starts_since", lambda t0: 0)
    given = [flag] + (["--order-test", str(order)] if flag == tl.COPIES_IN_QUEUE else [])
    for name, extra, strict, settled in (("with", given, [True, False, True], [7.0, 7.0]),
                                         ("without", [], [False, False, False], [])):
        fake = FakeTools(elo=lambda step: 0.0, games_end=10)
        args = tl.parse_args(["--out", str(tmp_path / name), "--leg-steps", "10", "--python", "gpu-python",
                              "--tools-python", "cpu-python", *extra])
        args.out.mkdir(parents=True)
        legs = tl.Legs(args, TOOL_ARGS, runner=fake)
        legs.settle_s = 7.0
        assert legs.run() == 0 and fake.names() == ["leg to step 10", "match at step 10", "leg to step 20"]
        assert (asked, slept) == (strict, settled)
        asked.clear()
        slept.clear()


class LeftDuringTheWait:
    """A policy under which the user's programs hold the card when a part
    is due and leave it during the wait; `at` is when they left."""
    quiet_s = 0.0

    def __init__(self):
        self.at = None

    def busy_now(self, own):
        return "a program of the user's" if self.at is None else None

    def step_aside(self, own):
        return None

    def wait_until_quiet(self, own, every_s, log, stop):
        time.sleep(0.05)
        self.at = time.time()
        return None


def test_a_display_reset_while_a_match_waits_for_the_card_is_not_the_matchs(tmp_path):
    """The user's programs hold the card when the match is due, and the
    display driver is reset while the match waits (a program of theirs,
    not this run's tool, which is not running): the run goes on. A
    match's resets are counted from the start of its tool."""
    fake = FakeTools(elo=lambda step: 0.0, games_end=10)
    free, held = LeftDuringTheWait(), LeftDuringTheWait()
    free.at = 0.0
    legs = _legs(tmp_path, fake, tl.WAIT_COPIES_ONLY, gpu_yield=free, match_yield=held,
                 resets=lambda t0: int(held.at is not None and t0 < held.at))      # one reset, during the wait
    assert legs.run() == 0 and held.at is not None
    assert not (legs.out / "STOP").exists() and not (legs.out / LAUNCH_WAIT).exists()
    assert "match at step 10: not started, the GPU is the user's" in (legs.out / "runner.log").read_text(
        encoding="utf-8")


@pytest.mark.parametrize("flag", UNWAITED_LAUNCHES)
def test_a_reset_during_a_match_is_not_lost_behind_a_stop(tmp_path, flag):
    """A match's tool stopped (a STOP file) after a display reset while it
    ran: the reset is read first, so the run stops for it, with its
    reason, and the launches' wait is back."""
    fake = FakeTools(elo=lambda step: 0.0, games_end=10)

    def stopped_match(out, name, cmd, *a, **kw):
        if name.startswith("match"):
            fake.calls.append((name, list(cmd), 0))
            raise ToolStopped("a STOP file")
        return fake(out, name, cmd, *a, **kw)
    legs = _legs(tmp_path / "reset", stopped_match, flag, resets=_reset_during(fake, "match"))
    assert legs.run() == tl.EXIT_FAILED
    for name in ("STOP", LAUNCH_WAIT):
        assert "display-driver reset(s) (System event 4101) during the match at step 10" in (
            legs.out / name).read_text(encoding="utf-8")
    quiet = _legs(tmp_path / "quiet", stopped_match, flag)
    assert quiet.run() == tl.EXIT_STOP and not (quiet.out / LAUNCH_WAIT).exists()
    assert not (quiet.out / "STOP").exists()


def test_a_tool_that_ends_for_the_cards_room_is_started_again(tmp_path):
    """Status 7 is the tool ending for a fresh process to hold less of the
    card (tools/pg_teach.py, "The card's room"): the leg is started again
    at once, with no STOP file and no match in between."""
    fake = FakeTools(elo={10: 170.5}.get, fail={"leg to step 10": tl.EXIT_ROOM})
    legs = _legs(tmp_path, fake)
    assert legs.run() == 0
    assert fake.names() == ["leg to step 10", "leg to step 10", "match at step 10"]
    assert not (legs.out / "STOP").exists() and (legs.out / "REACHED").exists()


def test_a_run_goes_on_where_it_stopped(tmp_path):
    """A display reset during a match stops the run with a STOP file. The
    next start asks the tool for the same leg, which has nothing left to
    teach, plays that match, and goes on."""
    fake = FakeTools(elo={10: 0.0, 20: 200.0}.get)
    reset = _legs(tmp_path, fake, resets=_reset_during(fake, "match"))
    assert reset.run() == tl.EXIT_FAILED
    assert "display-driver reset" in (reset.out / "STOP").read_text(encoding="utf-8")
    assert fake.names() == ["leg to step 10", "match at step 10"] and not (reset.out / "legs.json").exists()
    (reset.out / "STOP").unlink()
    again = _legs(tmp_path, fake)
    assert again.run() == 0
    assert fake.names()[2:] == ["leg to step 10", "match at step 10", "leg to step 20", "match at step 20"]
    assert [r["step"] for r in _records(again.out)] == [10, 20] and (again.out / "REACHED").exists()
    assert tl.taught(again.out) == (20, 20 * STEP_DECISIONS)

    stopped = FakeTools(elo=lambda step: 0.0, fail={"match at step 10": 5})
    legs = _legs(tmp_path / "second", stopped)
    assert legs.run() == tl.EXIT_FAILED
    assert "stopped itself" in (legs.out / "STOP").read_text(encoding="utf-8")


def test_a_match_without_all_its_games_is_recorded_and_decides_nothing(tmp_path):
    fake = FakeTools(elo={10: 300.0, 20: 200.0}.get, short={10})
    legs = _legs(tmp_path, fake)
    assert legs.run() == 0
    recs = _records(legs.out)
    assert [(r["step"], r["elo"], r["complete"], r["decisive"]) for r in recs] == [
        (10, 300.0, False, 500), (20, 200.0, True, 800)]
    assert "step 20" in (legs.out / "REACHED").read_text(encoding="utf-8")
    assert "the match at step 10 ended rc=3" in (legs.out / "warnings.log").read_text(encoding="utf-8")


class Averaging(FakeTools):
    """FakeTools whose teaching tool leaves the 0.998 average after its
    network, as the tool does, at each of its ends but those of `without`
    (a file it could not write), saying `leaves`. The average is to play
    each match but those of `last`. A match that fails has begun."""

    def __init__(self, without=(), last=(), leaves="average", **kw):
        super().__init__(**kw)
        self.without, self.last, self.leaves = set(without), set(last), leaves

    def network(self, step):
        return f"the {'network' if step in self.last else 'average'} after {step} steps"

    def __call__(self, out, name, cmd, *a, **kw):
        if name in self.fail and cmd[0] == "scripts/match_local.py":
            Path(cmd[cmd.index("--out") + 1]).mkdir(parents=True)
        rc = super().__call__(out, name, cmd, *a, **kw)
        if cmd[0] == "scripts/teach_local.py":
            step, _ = tl.taught(out)
            at = 1_800_000_000 + 10 * len(self.calls)       # each end's files a second apart, whatever the clock's grain
            os.utime(out / "pi.pt", (at, at))
            if step not in self.without:
                average = out / "pi_ema_0.998.pt"
                average.write_text(f"the {self.leaves} after {step} steps", encoding="utf-8")
                os.utime(average, (at + 1, at + 1))
        return rc


def test_the_average_of_the_weights_plays_the_matches(tmp_path):
    """Under --match-average the average the tool left beside pi.pt plays
    the leg's match, from the leg's own copy, under a label and in a folder
    of its own, at the stored games' end too; legs.json and the log name it,
    and pi.pt is kept as before. Where the tool left no average, or only an
    earlier end's, or where the last weights' match has begun, the last
    weights play and the log says why. Without the flag they always do."""
    fake = Averaging(elo=lambda step: 0.0, games_end=45, without={10, 30}, last={10, 30, 40})
    legs = _legs(tmp_path, fake, "--match-average", "0.998")
    out = legs.out
    (out / "matches" / "step_000040").mkdir(parents=True)
    assert legs.run() == 0 and (out / "ENDED").exists()
    plays = {step: (out / "legs" / f"step_{step:06d}" / "pi.pt", f"t{step:06d}", f"step_{step:06d}", "the last weights")
             for step in (10, 30, 40)}
    plays |= {step: (out / "legs" / f"step_{step:06d}" / "pi_ema_0.998.pt", f"e{step:06d}", f"ema_{step:06d}",
                     "the 0.998 average") for step in (20, 45)}
    matches = {int(name.split()[-1]): cmd for name, cmd, _ in fake.calls if name.startswith("match")}
    assert sorted(matches) == [10, 20, 30, 40, 45]
    said = (out / "runner.log").read_text(encoding="utf-8")
    for line in _records(out):
        step, cmd = line["step"], matches[line["step"]]
        checkpoint, label, folder, weights = plays[step]
        assert (line["checkpoint"], line["weights"]) == (str(checkpoint), weights), step
        assert [cmd[cmd.index(f) + 1] for f in ("--label", "--checkpoint", "--out")] == [
            label, str(checkpoint), str(out / "matches" / folder)], step
        assert re.search(rf"match at step {step}: \+0\.0 .*{weights}", said), step
        kept = (out / "legs" / f"step_{step:06d}" / "pi.pt").read_text(encoding="utf-8")
        assert kept == f"the network after {step} steps"
    average = out / "pi_ema_0.998.pt"
    for step, why in ((10, f"there is no {average}"), (30, f"{average} is older than pi.pt"),
                      (40, f"their match has begun ({out / 'matches' / 'step_000040'})")):
        assert f"the last weights play the match at step {step}, not the 0.998 average: {why}" in said
    assert said.count("the last weights play") == 3

    plain = Averaging(elo=lambda step: 0.0, games_end=10, last={10})
    assert _legs(tmp_path / "plain", plain).run() == 0 and plain.names()[:2] == ["leg to step 10", "match at step 10"]


@pytest.mark.parametrize("left", ["the same average", "another", "none"])
def test_an_averages_match_that_was_cut_goes_on_from_the_same_file(tmp_path, left):
    """The next start runs the tool first, which leaves its files again:
    the same average; another, where its own state of them did not read; or
    none. The match goes on from the leg's copy, in its folder and under its
    label (scripts/match_local.py refuses another file there), and the
    record names the average."""
    cut = Averaging(elo=lambda step: 200.0, fail={"match at step 10": 5})
    legs = _legs(tmp_path, cut, "--match-average", "0.998")
    assert legs.run() == tl.EXIT_FAILED
    (legs.out / "STOP").unlink()
    fake = Averaging(elo=lambda step: 200.0, without={10} if left == "none" else (),
                     leaves="other" if left == "another" else "average")
    assert _legs(tmp_path, fake, "--match-average", "0.998").run() == 0
    assert fake.names() == ["leg to step 10", "match at step 10"]
    assert fake.calls[1][1] == cut.calls[1][1]
    [line] = _records(legs.out)
    assert (line["elo"], line["weights"]) == (200.0, "the 0.998 average")


def test_no_part_starts_while_the_users_programs_hold_the_card(tmp_path):
    """The leg waits until the others have left the card's memory, and a
    STOP file written during a wait ends the run, nothing started."""
    card = "0x00000000_0x0000cb34"
    held = [4400.0, 4400.0]

    def memory():
        return ({card: held.pop(0) if held else 900.0}, {})
    fake = FakeTools(elo=lambda step: 200.0)
    y = GpuYield(threshold=0, memory_mb=2600, quiet_minutes=0.001, memory_sample=memory)
    legs = _legs(tmp_path, fake, "--yield-gpu-mb", "2600", gpu_yield=y)
    assert legs.run() == 0 and not held and fake.names() == ["leg to step 10", "match at step 10"]
    assert not any(tok.startswith("--yield") for _, cmd, _ in fake.calls for tok in cmd)
    text = (legs.out / "runner.log").read_text(encoding="utf-8")
    assert "leg to step 10: not started, the GPU is the user's (other programs hold 4,400 MB" in text

    seen, idle = [], FakeTools(elo=lambda step: 0.0)

    def stop_at_the_second_reading():
        seen.append(1)
        if len(seen) == 2:
            (waiting.out / "STOP").write_text("asked\n", encoding="utf-8")
        return ({card: 4400.0}, {})
    y2 = GpuYield(threshold=0, memory_mb=2600, quiet_minutes=60, memory_sample=stop_at_the_second_reading)
    waiting = _legs(tmp_path / "second", idle, "--yield-gpu-mb", "2600", gpu_yield=y2)
    assert waiting.run() == tl.EXIT_STOP and idle.calls == []


def test_a_match_waits_at_its_own_memory_level_while_the_teaching_runs(tmp_path):
    """Other programs hold 4,400 MB: under the teaching's level, so the
    leg runs beside them; at the match's level or over, so the match
    waits until they have left. Without a level of its own the match has
    the teaching's policy."""
    card = "0x00000000_0x0000cb34"
    held = [4400.0, 4400.0]

    def leaving():
        return ({card: held.pop(0) if held else 900.0}, {})
    fake = FakeTools(elo=lambda step: 200.0)
    teaching = GpuYield(threshold=0, memory_mb=5100, quiet_minutes=0.001,
                        memory_sample=lambda: ({card: 4400.0}, {}))
    match = GpuYield(threshold=0, memory_mb=3500, quiet_minutes=0.001, memory_sample=leaving)
    legs = _legs(tmp_path, fake, gpu_yield=teaching, match_yield=match)
    assert legs.run() == 0 and not held and fake.names() == ["leg to step 10", "match at step 10"]
    text = (legs.out / "runner.log").read_text(encoding="utf-8")
    assert "match at step 10: not started, the GPU is the user's (other programs hold 4,400 MB" in text
    assert "leg to step 10: not started" not in text

    def built(*extra):
        args = tl.parse_args(["--out", str(tmp_path / "built"), "--leg-steps", "10", "--yield-gpu", "25",
                              "--yield-gpu-mb", "5100", *extra])
        return tl.Legs(args, TOOL_ARGS, runner=fake)
    own = built("--match-yield-gpu-mb", "3500")
    assert (own.gpu_yield.memory_mb, own.match_yield.memory_mb) == (5100.0, 3500.0)
    assert own.match_yield.threshold == own.gpu_yield.threshold == 25.0
    same = built()
    assert same.match_yield is same.gpu_yield


def _declared(tool: str) -> set:
    src = (ROOT / tool).read_text(encoding="utf-8")
    return set(re.findall(r"add_argument\(\s*f?\"(--[a-z0-9-]+)\"", src))


def test_every_flag_the_runner_passes_is_one_its_tool_declares(tmp_path):
    fake = FakeTools(elo=lambda step: 200.0)
    assert _legs(tmp_path, fake).run() == 0
    (_, teach, _), (_, match, _) = fake.calls
    for tok in teach[2:]:
        if tok.startswith("--"):
            assert tok in _declared("tools/pg_teach.py"), tok
    for tok in match[1:]:
        if tok.startswith("--"):
            assert tok in _declared("scripts/match_local.py"), tok


def test_the_runner_takes_the_tools_arguments_and_refuses_those_it_sets(tmp_path, monkeypatch):
    base = ["--out", str(tmp_path / "teach"), "--leg-steps", "10", "--threshold", "167"]
    with pytest.raises(SystemExit, match="after `--`"):
        tl.main(base)
    for flag in tl.RESERVED:
        with pytest.raises(SystemExit, match=f"{flag}: set by this runner"):
            tl.main(base + ["--"] + TOOL_ARGS + [flag, "1"])
    average = base + ["--match-average", "0.998", "--"] + TOOL_ARGS
    for kept in ([], ["--ema-decays", "0.99"], ["--ema-decays", "0.99", "--probe-games", "0.998"]):
        with pytest.raises(SystemExit, match="keeps no such average"):
            tl.main(average + kept)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    for taken in (base + ["--"] + TOOL_ARGS, average + ["--ema-decays", "0.99", "0.998", "--workers", "1"]):
        with pytest.raises(SystemExit, match="HIP_VISIBLE_DEVICES"):
            tl.main(taken)


def test_the_runner_imports_no_torch():
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); import scripts.teach_legs_local; "
            f"print('torch' in sys.modules)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip() == "False"


def test_one_way_of_waiting_at_a_time(tmp_path):
    """--wait-copies-only and --copies-in-queue are refused together; either
    alone is read as itself."""
    base = ["--out", str(tmp_path / "teach"), "--leg-steps", "10", "--python", "gpu-python",
            "--tools-python", "cpu-python"]
    order = ["--order-test", str(tmp_path / "order")]
    with pytest.raises(SystemExit):
        tl.parse_args(base + [tl.WAIT_COPIES_ONLY, tl.COPIES_IN_QUEUE] + order)
    a = tl.parse_args(base + [tl.COPIES_IN_QUEUE] + order)
    assert a.copies_in_queue and not a.wait_copies_only and a.order_test == tmp_path / "order"
    # The mode runs only on the driver its order test read PASS on: the flag and the test's folder go together.
    for alone in ([tl.COPIES_IN_QUEUE], order, [tl.WAIT_COPIES_ONLY] + order):
        with pytest.raises(SystemExit):
            tl.parse_args(base + alone)


def _mode(tmp_path, fake, drivers, starts, asked=None, ended=1000.0):
    """The runner under --copies-in-queue, its order test PASS on DRIVER
    and ended at `ended`; `asked` collects the times the starts are
    counted from."""
    _order_test(tmp_path / "order", DRIVER, ended)
    count = _readings(starts)
    return _legs(tmp_path, fake, tl.COPIES_IN_QUEUE, drivers=_readings(drivers),
                 mode_starts=lambda t0: (asked.append(t0) if asked is not None else None) or count(t0))


def test_the_copies_in_queue_mode_runs_only_on_the_driver_its_order_test_read(tmp_path):
    """Before each start under --copies-in-queue the runner reads the
    display driver and the starts of the display driver since its anchor:
    the order test's end at first, then its own last reading
    (MODE_DRIVER). The same driver with no start: the mode, each start
    counting from the last reading."""
    asked = []
    fake = FakeTools(elo=lambda step: 0.0, games_end=20, fail={"leg to step 10": tl.EXIT_ROOM})
    legs = _mode(tmp_path, fake, [DRIVER], [0], asked)
    assert legs.run() == 0 and (legs.out / "ENDED").exists()
    assert _waits(fake) == [True, True, True, True] and not (legs.out / LAUNCH_WAIT).exists()
    record = json.loads((legs.out / MODE_DRIVER).read_text(encoding="utf-8"))
    assert record["drivers"] == DRIVER and record["since"] >= asked[-1]
    assert asked[0] == 1000.0 and len(asked) == 4 and asked[1] > 1000.0
    assert all(a <= b for a, b in zip(asked, asked[1:]))         # each from the reading before it


def test_a_driver_installed_while_no_tool_ran_puts_the_launches_wait_back(tmp_path):
    """A driver installed between two starts (while the user's programs
    held the card, at a stop, across a restart of the machine) ends no
    tool: the next start reads it, runs serialized and writes LAUNCH_WAIT
    naming the extended order test. The anchor stays the order test's
    driver (scripts/mode_driver.py: only a clean reading moves it), so
    with the file removed by hand the next start is refused again; the
    starts run in the mode again once the order test's verdict.json names
    the new driver. A start logged with the same driver (a driver
    installed again) is read the same way."""
    fake, now, count = FakeTools(elo=lambda step: 0.0), [DRIVER], [0]
    _order_test(tmp_path / "new" / "order", DRIVER, 1000.0)
    legs = _legs(tmp_path / "new", fake, tl.COPIES_IN_QUEUE, drivers=lambda: now[0], mode_starts=lambda t0: count[0])
    assert legs.teach(10) == 0 and not (legs.out / LAUNCH_WAIT).exists()
    anchor = (legs.out / MODE_DRIVER).read_bytes()
    now[0], count[0] = NEW_DRIVER, 2
    assert legs.teach(20) == 0                                  # the driver changed since the first start
    why = (legs.out / LAUNCH_WAIT).read_text(encoding="utf-8")
    assert "is not the one of this runner's reading at" in why and "2 start(s) of the display driver" in why
    assert "the order test is owed on this driver (training/metrics/no_drain_20261219/run_order_tests.py)" in why
    assert (legs.out / MODE_DRIVER).read_bytes() == anchor
    assert legs.teach(30) == 0                                  # serialized while the file stands, nothing added
    assert (legs.out / LAUNCH_WAIT).read_text(encoding="utf-8") == why
    (legs.out / LAUNCH_WAIT).unlink()                        # removed by hand with no order test on the new driver
    assert legs.teach(40) == 0
    assert (legs.out / LAUNCH_WAIT).read_text(encoding="utf-8") == why
    assert (legs.out / MODE_DRIVER).read_bytes() == anchor
    _order_test(tmp_path / "new" / "order", NEW_DRIVER, time.time() - 1.0)   # it read PASS on the new driver
    (legs.out / LAUNCH_WAIT).unlink()
    count[0] = 0
    assert legs.teach(50) == 0
    assert _waits(fake) == [True, False, False, False, True]
    assert json.loads((legs.out / MODE_DRIVER).read_text(encoding="utf-8"))["drivers"] == NEW_DRIVER
    assert "is not the one" in (legs.out / "warnings.log").read_text(encoding="utf-8")

    fake = FakeTools(elo=lambda step: 0.0)
    again = _mode(tmp_path / "again", fake, [DRIVER], [1, 0])  # installed again since the order test's end
    assert again.teach(10) == 0 and _waits(fake) == [False]
    why = (again.out / LAUNCH_WAIT).read_text(encoding="utf-8")
    assert "is still the one of the order test's end" in why and "1 start(s)" in why


def test_a_driver_reading_that_gives_no_answer_runs_that_start_serialized(tmp_path):
    """No driver from the registry, or no count of the starts: that start
    runs serialized, with no LAUNCH_WAIT and the anchor where it was, and
    the next start reads again from the same anchor."""
    asked = []
    fake = FakeTools(elo=lambda step: 0.0)
    legs = _mode(tmp_path, fake, [DRIVER, None, DRIVER], [0, -1, 0], asked)
    for target in (10, 20, 30, 40):
        assert legs.teach(target) == 0
    assert _waits(fake) == [True, False, False, True] and not (legs.out / LAUNCH_WAIT).exists()
    assert len(asked) == 3 and asked[0] == 1000.0 and asked[1] == asked[2] > 1000.0
    said = (legs.out / "warnings.log").read_text(encoding="utf-8")
    assert "could not be read from Windows' registry" in said and "could not be counted" in said


def test_an_order_test_that_does_not_stand_for_the_mode_writes_launch_wait(tmp_path):
    """No verdict.json, a verdict other than PASS, no end, or a driver
    that changed under the test: LAUNCH_WAIT, and the start runs
    serialized. A LAUNCH_WAIT that stands for another cause gets the line
    added, once."""
    cases = {"none": None, "open": dict(verdict="NOT INFORMATIVE"), "moved": dict(began=NEW_DRIVER)}
    for name, kw in cases.items():
        fake = FakeTools(elo=lambda step: 0.0)
        legs = _legs(tmp_path / name, fake, tl.COPIES_IN_QUEUE, drivers=lambda: DRIVER, mode_starts=lambda t0: 0)
        if kw is not None:
            _order_test(tmp_path / name / "order", DRIVER, 1000.0, **kw)
        assert legs.teach(10) == 0 and _waits(fake) == [False], name
        assert "does not stand for the copies-in-queue mode" in (legs.out / LAUNCH_WAIT).read_text(
            encoding="utf-8")
        assert not (legs.out / MODE_DRIVER).exists()

    fake = FakeTools(elo=lambda step: 0.0)
    legs = _mode(tmp_path / "standing", fake, [NEW_DRIVER], [0])
    (legs.out / LAUNCH_WAIT).write_text("a cause not yet found\n", encoding="utf-8")
    assert legs.teach(10) == 0 and legs.teach(20) == 0 and _waits(fake) == [False, False]
    lines = (legs.out / LAUNCH_WAIT).read_text(encoding="utf-8").splitlines()
    assert lines[0] == "a cause not yet found" and len(lines) == 2 and "is not the one" in lines[1]
