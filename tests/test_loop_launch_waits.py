"""scripts/simple_loop_local.py --copies-in-queue: the loop's pass runs with
its launches not waited for until something goes wrong
(scripts/unwaited.py). What the guard itself reads is held by the legs'
tests (tests/test_teach_legs_local.py, tests/test_driver_rideout.py,
tests/test_mode_driver.py); here is what the loop gives it: which of its
tools runs in the mode, the pass's ordinary ends, its progress, and what
the loop does after each end. Every tool is faked
(tests/test_simple_loop_local.py). Last, the chain's command for the
larger network's own games, which asks for the mode."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import scripts.local_machine as lm  # noqa: E402
import scripts.simple_loop_local as sl  # noqa: E402
import scripts.teach_legs_local as tl  # noqa: E402
from scripts.gpu_yield import GpuYield  # noqa: E402
from scripts.local_machine import (  # noqa: E402
    COPIES_IN_QUEUE, COPIES_IN_QUEUE_ENV, RUNTIME_MODE_SETTINGS, SERIALIZE_ENV, Stopped, ToolStopped,
)
from scripts.unwaited import LAUNCH_WAIT, LEG_OPEN  # noqa: E402
from helpers.driver_readings import DRIVER, NEW_DRIVER, write_verdict  # noqa: E402
from test_simple_loop_local import FakeTools, _args  # noqa: E402

PASS = "round 1 pass"
A_ROUND = ["match at step 0", "round 1 games (self)", "round 1 games (past)", PASS, "round 1 step"]


class Seen(FakeTools):
    """The loop's fake tools, with what stood as each began: (its name,
    whether its command asks for the mode, whether LEG_OPEN stood). `during`
    maps a tool's name to what its first run does instead."""

    def __init__(self, during=None, **kw):
        super().__init__(**kw)
        self.seen, self.during = [], dict(during or {})

    def __call__(self, out, name, cmd, log_name, timeout_min, python, **kw):
        self.seen.append((name, COPIES_IN_QUEUE in cmd, (out / LEG_OPEN).exists()))
        if name in self.during:
            self.calls.append((name, list(cmd)))
            return self.during.pop(name)(out / log_name, kw["poll"])
        return super().__call__(out, name, cmd, log_name, timeout_min, python, **kw)

    def names(self):
        return [name for name, _, _ in self.seen]

    def passes(self):
        """Each pass: whether it was in the mode, and LEG_OPEN stood."""
        return [(asked, open_) for name, asked, open_ in self.seen if name == PASS]


IN_MODE, SERIALIZED = (True, True), (False, False)


def _mode_loop(tmp_path, fake, *extra, resets=lambda t0: 0, starts=None, drivers=lambda: DRIVER,
               mode_starts=lambda t0: 0, gpu_yield=None, mode=True):
    """The loop for one round under --copies-in-queue, its order test PASS
    on DRIVER; without the option when `mode` is False."""
    write_verdict(tmp_path / "order", DRIVER, ended=1000.0)
    given = [COPIES_IN_QUEUE, "--order-test", str(tmp_path / "order")] if mode else []
    loop = sl.Loop(_args(tmp_path, "--max-rounds", "1", *given, *extra), runner=fake, resets=resets,
                   gpu_yield=gpu_yield, driver_starts=starts, drivers=drivers, mode_starts=mode_starts)
    loop.poll_s, loop.settle_s, loop.driver_quiet_s = 0.01, 0.0, 0.0
    return loop


def _text(loop, name):
    path = loop.out / name
    return path.read_text(encoding="utf-8") if path.exists() else None


def _reset_during(fake, part):
    """One display reset while the last tool begun was a `part`."""
    return lambda t0: int(part in fake.names()[-1])


def test_the_pass_alone_runs_in_the_mode(tmp_path):
    """Of the loop's tools the pass alone carries the flag, and LEG_OPEN
    stands while it runs. run_tool gives the pass's command the mode's
    settings and no other; the play's and the match's are as before. After
    ordinary ends no file is left. Without the option nothing changes."""
    fake = Seen()
    loop = _mode_loop(tmp_path / "with", fake)
    assert loop.run() == 0
    assert fake.seen == [(name, name == PASS, name == PASS) for name in A_ROUND]
    assert _text(loop, LAUNCH_WAIT) is None and _text(loop, LEG_OPEN) is None
    for name, cmd in fake.calls:
        env = lm.tool_env(cmd)
        held = {k: env[k] for k in RUNTIME_MODE_SETTINGS if env.get(k)}
        assert held == {PASS: COPIES_IN_QUEUE_ENV, "round 1 step": SERIALIZE_ENV}.get(name, {}), name

    fake = Seen()
    loop = _mode_loop(tmp_path / "without", fake, mode=False)
    assert loop.run() == 0 and fake.passes() == [SERIALIZED]


@pytest.mark.parametrize("rc", [1, sl.PASS_REFUSED, 124])
def test_a_pass_that_does_not_end_well_puts_the_wait_back(tmp_path, rc):
    """A failure, a failed exact check (in this mode the numbers it refuses
    may be the mode's doing) and the cut stop the run, as before, and write
    LAUNCH_WAIT. Once the STOP file is removed, the pass runs serialized;
    the file stays. Without the option none is written."""
    fake = Seen(fail={PASS: rc})
    loop = _mode_loop(tmp_path / "with", fake)
    with pytest.raises(sl.RunFailed, match=f"rc={rc}"):
        loop.run()
    assert _text(loop, LAUNCH_WAIT) == f"the {PASS} ended rc={rc} while its launches did not wait\n"
    assert _text(loop, LEG_OPEN) is None and f"rc={rc}" in _text(loop, "STOP")
    assert "every pass runs serialized from here" in _text(loop, "runner.log")
    (loop.out / "STOP").unlink()
    assert _mode_loop(tmp_path / "with", fake).run() == 0
    assert fake.passes() == [IN_MODE, SERIALIZED] and _text(loop, LAUNCH_WAIT) is not None

    fake = Seen(fail={PASS: rc})
    loop = _mode_loop(tmp_path / "without", fake, mode=False)
    with pytest.raises(sl.RunFailed):
        loop.run()
    assert _text(loop, LAUNCH_WAIT) is None


@pytest.mark.parametrize("part", ["pass", "games (self)", "match"])
def test_a_display_reset_during_any_tool_of_the_card_puts_the_wait_back(tmp_path, part):
    """A display reset while a tool has the card stops the run, as before.
    Under the option it writes LAUNCH_WAIT with the same reason, whichever
    tool it was."""
    fake = Seen()
    loop = _mode_loop(tmp_path / "with", fake, resets=_reset_during(fake, part))
    with pytest.raises(Stopped, match="display-driver reset"):
        loop.run()
    assert part in fake.names()[-1]
    assert _text(loop, LAUNCH_WAIT) == _text(loop, "STOP") and "display-driver reset" in _text(loop, "STOP")
    assert _text(loop, LEG_OPEN) is None

    fake = Seen()
    loop = _mode_loop(tmp_path / "without", fake, resets=_reset_during(fake, part), mode=False)
    with pytest.raises(Stopped, match="display-driver reset"):
        loop.run()
    assert _text(loop, LAUNCH_WAIT) is None


@pytest.mark.parametrize("mode", [True, False])
def test_a_pass_whose_end_no_runner_saw_puts_the_wait_back(tmp_path, mode):
    """LEG_OPEN at a start: the runner was killed, or the machine went down
    during a pass whose launches did not wait. The wait is back, with or
    without the option on this start."""
    fake = Seen()
    loop = _mode_loop(tmp_path, fake, mode=mode)
    (loop.out / LEG_OPEN).write_text("2026-12-24 12:00:00\nround 1 pass\n", encoding="utf-8")
    assert loop.run() == 0 and fake.passes() == [SERIALIZED]
    assert _text(loop, LEG_OPEN) is None
    assert _text(loop, LAUNCH_WAIT) == ("no runner saw the end of the tool whose launches did not wait (round 1 pass, "
                                        "begun 2026-12-24 12:00:00)\n")


def test_a_start_that_a_stop_file_ends_reads_what_the_last_runner_left(tmp_path):
    """LEG_OPEN beside a STOP file: the start runs nothing, and still puts
    the wait back. The order test and scripts/restart_desktop.ps1 refuse a
    folder where LEG_OPEN stands, and nothing else would take it away."""
    out = _args(tmp_path).out
    (out / LEG_OPEN).write_text("2026-12-24 12:00:00\nround 1 pass\n", encoding="utf-8")
    (out / "STOP").write_text("Paused by the session\n", encoding="utf-8")
    assert sl.main(["--out", str(out), "--start", str(tmp_path / "start.pt"), "--lr", "1e-5",
                    "--tools-python", "cpu-python"]) == sl.EXIT_STOP
    assert not (out / LEG_OPEN).exists() and (out / "STOP").exists()
    assert "no runner saw the end" in (out / LAUNCH_WAIT).read_text(encoding="utf-8")


def test_a_pass_that_a_driver_update_ends_runs_again_serialized(tmp_path):
    """The pass fails as Windows starts the display driver: it runs again by
    itself once the driver has settled, serialized, and LAUNCH_WAIT names
    the driver and the order test owed."""
    fake, starts = Seen(fail={PASS: 1}), [3, 0]
    loop = _mode_loop(tmp_path, fake, starts=lambda t0: starts.pop(0))
    assert loop.run() == 0 and starts == []
    assert fake.passes() == [IN_MODE, SERIALIZED] and _text(loop, "STOP") is None
    why = f"the {PASS} ended rc=1 as Windows configured or started the display driver (3 such event(s))"
    assert _text(loop, LAUNCH_WAIT) == (f"{why}: the order test is owed on this driver "
                                        "(training/metrics/no_drain_20261219/run_order_tests.py)\n")
    assert why in _text(loop, "warnings.log")


def test_a_driver_start_while_the_pass_waited_for_the_card_is_ridden_out(tmp_path):
    """The user's programs hold the card, the display driver starts while
    they do, and the pass that begins after fails: the card was not ready.
    It runs again once the driver has settled, as it does without the
    option, and the run goes on."""
    for mode in (True, False):
        fake, started, polls = Seen(fail={PASS: 1}), [], [0]

        def reading():
            """The other programs' memory: theirs before the first pass."""
            waiting = "round 1 games (past)" in fake.names() and not fake.passes()
            polls[0] += waiting
            if waiting and polls[0] == 2:
                started.append(time.time())
            return {"card": 4400.0 if waiting and polls[0] <= 2 else 900.0}, {}

        def starts(t0):
            return sum(t >= t0 for t in started)
        policy = GpuYield(threshold=0, busy_samples=1, memory_mb=2600, quiet_minutes=0.001, memory_sample=reading)
        loop = _mode_loop(tmp_path / str(mode), fake, starts=starts, mode_starts=starts, gpu_yield=policy, mode=mode)
        assert loop.run() == 0 and _text(loop, "STOP") is None
        assert len(started) == 1 and fake.passes() == [SERIALIZED, SERIALIZED]
        assert "ended rc=1 as Windows configured or started the display driver (1 such event(s))" in _text(
            loop, "warnings.log")


def test_the_mode_runs_only_on_the_driver_its_order_test_read(tmp_path):
    """Another display driver than the order test's, installed while no
    pass ran (during a play, say): the pass reads it before it starts and
    runs serialized."""
    fake = Seen()
    loop = _mode_loop(tmp_path, fake, drivers=lambda: NEW_DRIVER)
    assert loop.run() == 0 and fake.passes() == [SERIALIZED]
    assert "is not the one of the order test's end" in _text(loop, LAUNCH_WAIT)


def _polled(times, line=None):
    """A tool that runs for `times` polls, writing `line` in its log before
    each when one is given, and ends well."""
    def run(log_path, poll):
        for _ in range(times):
            if line is not None:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            why = poll()
            if why:
                raise ToolStopped(why)
        return 0
    return run


def test_a_pass_that_finishes_no_group_is_cut_and_one_that_does_is_not(tmp_path):
    """The round's log grows with each group the pass finishes. One that
    does not grow for the stall's minutes ends the run with its reason in
    STOP and LAUNCH_WAIT."""
    fake = Seen(during={PASS: _polled(50)})
    loop = _mode_loop(tmp_path / "hung", fake)
    loop.pass_stall_min = 0.001                                      # six polls at 0.01 s
    with pytest.raises(Stopped, match=f"the {PASS} finished no group for"):
        loop.run()
    assert _text(loop, LAUNCH_WAIT) == _text(loop, "STOP") and "finished no group for" in _text(loop, "STOP")
    assert fake.names()[-1] == PASS

    fake = Seen(during={PASS: _polled(50, line="group 1 of 30: 4 game-sides, 2600 decisions")})
    loop = _mode_loop(tmp_path / "at_work", fake)
    loop.pass_stall_min = 0.001
    with pytest.raises(FileNotFoundError, match="grad.json"):        # it ended well (this stand-in writes no gradient)
        loop.run()
    assert _text(loop, LAUNCH_WAIT) is None and _text(loop, "STOP") is None


@pytest.mark.parametrize("line", ["group 1 of 30", None])
def test_a_pass_stopped_for_the_users_programs_goes_on_after(tmp_path, line):
    """The user's programs take the card during the pass: it is stopped, and
    runs again once they have left it. A pass that was at work runs in the
    mode again. One stopped after half the stall's minutes without a group
    is not taken for one at work, and runs again serialized."""
    card = "0x00000000_0x0000cb34"

    def reading():
        """The other programs' memory: theirs at the pass's fourth poll."""
        taken = fake.names()[-1:] == [PASS] and len(fake.passes()) == 1 and polls[0] == 4
        polls[0] += fake.names()[-1:] == [PASS] and len(fake.passes()) == 1
        return {card: 4400.0 if taken else 900.0}, {}
    fake, polls = Seen(during={PASS: _polled(50, line=line)}), [0]
    policy = GpuYield(threshold=0, busy_samples=1, memory_mb=2600, quiet_minutes=0.001, memory_sample=reading)
    loop = _mode_loop(tmp_path, fake, gpu_yield=policy)
    loop.pass_stall_min = 0.0014                                     # half of it is 4.2 polls at 0.01 s
    assert loop.run() == 0 and _text(loop, "STOP") is None
    if line:
        assert fake.passes() == [IN_MODE, IN_MODE] and _text(loop, LAUNCH_WAIT) is None
    else:
        assert fake.passes() == [IN_MODE, SERIALIZED]
        assert "of its running without a group" in _text(loop, LAUNCH_WAIT)


def test_the_resets_of_a_pass_in_the_mode_are_read_strictly(tmp_path, monkeypatch):
    """After a pass whose launches did not wait, a count that cannot be read
    is not "none" (display_resets_since's `strict`), and it is read after
    the settle time. The other tools' resets are read as before."""
    asked, slept = [], []
    monkeypatch.setattr(sl, "display_resets_since", lambda t0, strict=False: asked.append(strict) or 0)
    monkeypatch.setattr(sl, "display_driver_starts_since", lambda t0: 0)
    monkeypatch.setattr(sl, "display_drivers", lambda: DRIVER)
    monkeypatch.setattr(time, "sleep", slept.append)
    fake = Seen()
    loop = _mode_loop(tmp_path, fake, resets=None, drivers=None, mode_starts=None)
    loop.settle_s = 7.0
    assert loop.run() == 0 and fake.passes() == [IN_MODE]
    assert asked == [False, False, False, True] and slept == [7.0]   # a match, two plays, the pass


@pytest.fixture
def chain(tmp_path, monkeypatch):
    """The chain (training/metrics/large_network_20261204/
    chain_20261207.py) on folders of its own, its runners stood in for:
    `chain.own(legs)` runs its step 7 on that legs.json and gives the loop's
    arguments, and `chain.go()` runs all of it and gives its status and the
    commands of the runners it started."""
    from training.metrics.large_network_20261204 import chain_20261207 as chain
    chained = []
    monkeypatch.setattr(chain, "BEFORE", tmp_path / "teaching")
    monkeypatch.setattr(chain, "TEACH", tmp_path / "turns")
    monkeypatch.setattr(chain, "BIG_LOOP", tmp_path / "loop")
    monkeypatch.setattr(chain, "LOOP", tmp_path / "simple_loop")
    monkeypatch.setattr(chain, "PAST", tmp_path / "past.json")
    chain.PAST.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(chain, "JUDGE", tmp_path / "judge")
    chain.JUDGE.mkdir()
    (chain.JUDGE / "critic.pt").write_bytes(b"the judge")
    monkeypatch.setattr(chain.Chain, "run", lambda self, name, python, cmd, env=None: chained.append(cmd) or 0)
    chain.TEACH.mkdir()
    chain.BEFORE.mkdir()
    (chain.BEFORE / "pi_ema_0.998.pt").write_bytes(b"the average")

    def own(legs):
        (chain.TEACH / "legs.json").write_text(json.dumps(legs), encoding="utf-8")
        assert chain.Chain(tmp_path).own_games() == 0
        cmd = chained.pop()
        assert cmd[0] == "scripts/simple_loop_local.py" and chained == []
        return sl.parse_args(cmd[1:])

    def go():
        chained.clear()
        return chain.Chain(tmp_path).go(), list(chained)
    monkeypatch.setattr(chain, "commands", chained, raising=False)
    monkeypatch.setattr(chain, "own", own, raising=False)
    monkeypatch.setattr(chain, "go", go, raising=False)
    return chain


# legs.json's lines: one written before the averages played the matches, one the average played, one where the
# average could not be written.
OLD = {"step": 7000, "checkpoint": "legs/step_007000/pi.pt"}
AVERAGE = {"step": 8000, "checkpoint": "legs/step_008000/pi_ema_0.99.pt", "weights": "the 0.99 average"}
LAST = {"step": 9000, "checkpoint": "legs/step_009000/pi.pt", "weights": "the last weights"}


def test_the_chains_own_games_start_from_the_last_average_that_played_a_match(tmp_path, chain):
    """The chain's step 7 starts the loop from the average that played the
    teaching's last match, in the mode, on the order test the chain's
    checkout tracks. When the last weights played it, it starts from the
    average before and says so. It does not start before the teaching has
    ended, nor when no average played a match."""
    def stopped():
        with pytest.raises(SystemExit):
            chain.own([OLD])
        return (tmp_path / "STOP").read_text(encoding="utf-8")
    assert "without its ENDED file" in stopped()
    (chain.TEACH / "ENDED").write_text("the stored games are used up\n", encoding="utf-8")
    assert "no leg's match was played by the 0.99 average" in stopped()
    args = chain.own([OLD, AVERAGE])
    assert args.start == Path(AVERAGE["checkpoint"]) and (args.past_from, args.critic) == (chain.PAST, chain.JUDGE)
    assert args.copies_in_queue and args.order_test == chain.MODE_ORDER_TEST
    assert "starts from the average" not in (tmp_path / "runner.log").read_text(encoding="utf-8")
    assert chain.own([OLD, AVERAGE, LAST]).start == Path(AVERAGE["checkpoint"])
    assert ("the last weights played the match at step 9000: the loop starts from the average of step 8000"
            in (tmp_path / "runner.log").read_text(encoding="utf-8"))


def test_the_teaching_of_turns_starts_from_the_average_the_one_before_left(tmp_path, chain):
    """Item 26: that average is copied and taught, with the wait for the
    card where one stands, and nothing is written where it came from: the
    commit before goes on there. A later start keeps the copy, and the
    rate that the folder was begun with (the trial of two)."""
    from tools.pg_teach import main as teach
    (chain.BEFORE / LAUNCH_WAIT).write_text("why", encoding="utf-8")
    there = sorted(p.name for p in chain.BEFORE.iterdir())
    assert chain.Chain(tmp_path).teaching() == 0
    assert (chain.TEACH / LAUNCH_WAIT).read_text(encoding="utf-8") == "why"
    (chain.BEFORE / "pi_ema_0.998.pt").write_bytes(b"another")
    (chain.TEACH / LAUNCH_WAIT).unlink()
    assert chain.Chain(tmp_path).teaching() == 0
    assert (chain.TEACH / "start.pt").read_bytes() == b"the average" and not (chain.TEACH / LAUNCH_WAIT).exists()
    assert sorted(p.name for p in chain.BEFORE.iterdir()) == there
    (chain.TEACH / "config.json").write_text(json.dumps({"lr": 3e-4}), encoding="utf-8")
    assert chain.Chain(tmp_path).teaching() == 0
    first, cmd, tried = chain.commands
    at = cmd.index("--lr") + 1
    assert float(cmd[at]) == chain.RATE and float(tried[at]) == 3e-4 and tried[:at] + tried[at + 1:] == cmd[:at] + cmd[at + 1:]
    (chain.TEACH / "config.json").unlink()
    assert first == cmd and cmd[0] == "scripts/teach_legs_local.py"
    cut = cmd.index("--")
    args = tl.parse_args(cmd[1:cut])
    assert (args.out, args.last_step, args.match_average) == (chain.TEACH, chain.LAST_STEP, float(chain.MATCH_AVERAGE))
    # The tool takes every argument: it gets as far as looking for the games.
    cmd[cmd.index("--run") + 1] = str(tmp_path / "no_games")
    with pytest.raises(FileNotFoundError, match="no_games"):
        teach([*cmd[cut + 1:], "--out", str(chain.TEACH)])


def test_the_teachings_launch_wait_goes_with_the_run_into_its_own_games(tmp_path, chain):
    """LAUNCH_WAIT in the teaching's folder as the loop begins: what wrote
    it is not found, and the loop's pass runs on the same card. So it stands
    in the loop's folder too, where it takes the mode out of each pass
    (scripts/unwaited.py) until it is removed. A later start does not bring
    it back."""
    why = "the leg to step 9000 ended rc=1\n"
    (chain.TEACH / "ENDED").write_text("the stored games are used up\n", encoding="utf-8")
    (chain.TEACH / LAUNCH_WAIT).write_text(why, encoding="utf-8")
    copy = chain.BIG_LOOP / LAUNCH_WAIT
    assert chain.own([AVERAGE]).copies_in_queue and copy.read_text(encoding="utf-8") == why
    (chain.BIG_LOOP / "r0000_step.done").write_text("begun\n", encoding="utf-8")
    copy.unlink()
    assert chain.own([AVERAGE]).copies_in_queue and not copy.exists()


def test_the_chain_goes_on_with_its_own_games_without_the_parts_before_them(tmp_path, chain):
    """A STOP in the teaching's folder at its end holds the network's own
    games back. Once they have begun, a start goes straight on with them
    from the loop's own copy of its start network, whatever has become of
    the parts before: a teaching without its ENDED would teach again."""
    result = chain.LOOP / "switch_rows3" / "match" / "result.json"
    result.parent.mkdir(parents=True)
    result.write_text(json.dumps({"elo": 200.0, "se": 14.0, "complete": True}), encoding="utf-8")
    before = [tmp_path / name for name in ("1_kernel_tests.done", "2_widen.done", "3_switch_match.done",
                                           "4_rounds.done", "level.json")]
    before += [chain.TEACH / "ENDED", chain.TEACH / "STOP", chain.BEFORE / "STOP", chain.BEFORE / "pi_ema_0.998.pt"]
    for path in before:
        path.write_text("done\n", encoding="utf-8")
    (chain.TEACH / "legs.json").write_text(json.dumps([AVERAGE]), encoding="utf-8")

    def started():
        rc, commands = chain.go()
        return rc, [cmd[0] for cmd in commands]
    teaching, loop = "scripts/teach_legs_local.py", "scripts/simple_loop_local.py"
    assert started() == (2, [])                             # someone stopped the teaching before, and has the card
    (chain.BEFORE / "STOP").unlink()
    cmd = chain.go()[1][0]
    args = tl.parse_args(cmd[1:cmd.index("--")])
    assert args.last_step == chain.LAST_STEP and args.threshold is None        # a leg's end, whatever a match reads
    assert started() == (2, [teaching])
    (chain.TEACH / "STOP").unlink()
    assert started() == (0, [teaching, loop])
    chain.BIG_LOOP.mkdir()
    (chain.BIG_LOOP / "r0000_step.done").write_text("begun\n", encoding="utf-8")
    for path in (*before, result, chain.TEACH / "legs.json"):
        path.unlink(missing_ok=True)
    rc, (cmd,) = chain.go()
    assert rc == 0 and cmd[0] == loop
    assert sl.parse_args(cmd[1:]).start == chain.BIG_LOOP / "round_0000" / "pi.pt"


def test_the_mode_and_its_order_test_go_together(tmp_path):
    for alone in ([COPIES_IN_QUEUE], ["--order-test", str(tmp_path)]):
        with pytest.raises(SystemExit):
            _args(tmp_path, *alone)
    args = _args(tmp_path, COPIES_IN_QUEUE, "--order-test", str(tmp_path))
    assert args.copies_in_queue and args.order_test == tmp_path
