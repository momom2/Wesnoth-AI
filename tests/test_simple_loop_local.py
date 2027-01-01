"""scripts/simple_loop_local.py, the simple training loop's runner: what a
CPU can check. Every tool is faked (it writes the files the runner reads);
the runner's own order, markers, pool, matches, kill criterion, warning
and pruning are real. The play's tests (tests/test_simple_loop_play.py)
use the fakes and _loop from here."""
from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import scripts.local_machine as lm  # noqa: E402
import scripts.simple_loop_local as sl  # noqa: E402

GAMES, PAST = 16, 4


class FakeTools:
    """run_tool's stand-in: each tool writes what the runner reads of it.
    `elo(step)` gives a match's (Elo, standard error), `norm(round)` a
    pass's gradient norm, and `fail` maps a step's name to the exit status
    it ends with instead."""

    def __init__(self, elo=None, norm=None, fail=None):
        self.calls = []
        self.elo = elo or (lambda step: (0.0, 10.0))
        self.norm = norm or (lambda k: 1.0)
        self.fail = dict(fail or {})
        self.stood = None                       # what the last critic found in its folder

    def tools(self):
        return [cmd[0] for _, cmd in self.calls]

    def __call__(self, out, name, cmd, log_name, timeout_min, python, **kw):
        self.calls.append((name, list(cmd)))
        if name in self.fail:
            return self.fail.pop(name)

        def arg(flag):
            return cmd[cmd.index(flag) + 1]
        tool = cmd[0]
        if tool == "tools/run_elo_batch.py":
            d = Path(arg("--outdir"))
            d.mkdir(parents=True, exist_ok=True)
            for i in range(int(arg("--games"))):
                (d / f"game_x_{int(arg('--seed-base')) + i}.json").write_text("{}", encoding="utf-8")
            if "--log-memories" in cmd:
                (d / "game_x_1.side1.memory.npy").write_bytes(b"rows")
            return 4
        if tool == "tools/critic.py":
            d = Path(arg("--out"))
            d.mkdir(parents=True, exist_ok=True)
            self.stood = sorted(p.name for p in d.iterdir())
            for name in ("critic.pt", "state.pt", "games.npz"):
                (d / name).write_text(f"{name} of {d.parent.name}", encoding="utf-8")
            steps = 5 * int(d.parent.name.split("_")[1])
            (d / "log.jsonl").write_text("".join(json.dumps({"name": name, "steps": at}) + "\n" for name, at in (
                ("games", steps - 5), ("taught", steps))), encoding="utf-8")
            return 0
        if tool == "tools/pg_game_pass.py":
            grad = Path(arg("--out"))
            k = int(grad.parent.name.split("_")[1])
            grad.write_bytes(b"grad")
            lam = float(arg("--lam"))
            grad.with_suffix(".json").write_text(json.dumps({
                "game_sides": 2 * GAMES - PAST, "skipped_sides": PAST, "decisions": 4000, "norm": self.norm(k),
                "replay": {"kl": 1e-6}, "value": {"cross_entropy": 0.4, "squared_error": 0.5},
                "weight": {"lam": lam, "both_estimates": "--both-estimates" in cmd, "mean_square": 0.8 * lam,
                           "critic": "--critic-estimates" in cmd,
                           "mean_square_at_1": 0.8},
                "norm_by_group": {"trunk": 0.6 * self.norm(k), "value_head": 0.8 * self.norm(k)},
                "rate": {"decisions_per_second": 80.0}, "peak_memory_mb": 2000.0,
                "natural": {"kl": float(arg("--natural-kl"))} if "--natural-kl" in cmd else None,
                "loss_scale": {"overflows": 0}, "groups": [{"scale": 1024.0}]}), encoding="utf-8")
            return 0
        if tool == "tools/pg_adam_step.py":
            pi = Path(arg("--out"))
            pi.write_text(f"network after {pi.parent.name}", encoding="utf-8")
            Path(arg("--state-out")).write_bytes(b"adam")
            natural = json.loads(Path(arg("--grad")).with_suffix(".json").read_text(encoding="utf-8"))["natural"]
            pi.with_name("pi.step.json").write_text(json.dumps({"update_norm": 0.1, **({"natural": natural} if natural else {})}),
                                                    encoding="utf-8")
            return 0
        if tool == "scripts/match_local.py":
            d = Path(arg("--out"))
            d.mkdir(parents=True, exist_ok=True)
            elo, se = self.elo(int(d.name.split("_")[1]))
            (d / "result.json").write_text(json.dumps({"elo": elo, "se": se, "complete": True, "decisive": 800,
                                                       "wins": 400}), encoding="utf-8")
            return 0
        raise AssertionError(f"an unexpected tool: {cmd[:2]}")


def _args(tmp_path, *extra):
    start = tmp_path / "start.pt"
    if not start.exists():
        start.write_text("the start network", encoding="utf-8")
    args = sl.parse_args(["--out", str(tmp_path / "run"), "--start", str(start), "--lr", "1e-5",
                          "--games", str(GAMES), "--past-games", str(PAST), "--match-every", "2",
                          "--python", "gpu-python", "--tools-python", "cpu-python", *extra])
    args.out.mkdir(parents=True, exist_ok=True)
    return args


def _loop(tmp_path, fake, *extra, gpu_yield=None):
    """The loop on the fake tools. Asked to yield, it reads `gpu_yield`, or
    a card nothing else uses: never the machine's own counters."""
    from scripts.gpu_yield import GpuYield
    args = _args(tmp_path, *extra)
    if gpu_yield is None and (args.yield_gpu > 0 or args.yield_gpu_mb > 0):
        gpu_yield = GpuYield(threshold=args.yield_gpu, memory_mb=args.yield_gpu_mb, sample=lambda: {},
                             memory_sample=lambda: ({}, {}))
    loop = sl.Loop(args, runner=fake, resets=lambda t0: 0, gpu_yield=gpu_yield)
    loop.poll_s = 0.01
    return loop


def _flag(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_a_round_plays_passes_and_steps_and_a_match_reads_every_second(tmp_path):
    """The first match reads the start network. A round plays its games
    against itself and against a past self, passes over both and steps from
    the network before it; the optimizer's state is carried from the second
    round on. A matched network joins the pool."""
    fake = FakeTools()
    loop = _loop(tmp_path, fake, "--max-rounds", "4")
    assert loop.run() == 0
    out = loop.out
    a_round = ["tools/run_elo_batch.py", "tools/run_elo_batch.py", "tools/pg_game_pass.py", "tools/pg_adam_step.py"]
    match = ["scripts/match_local.py"]
    assert fake.tools() == match + a_round * 2 + match + a_round * 2 + match
    assert [m["step"] for m in loop.pool()] == [0, 2, 4] and [m["step"] for m in loop.matches()] == [0, 2, 4]
    assert [p["round"] for p in loop.progress()] == [1, 2, 3, 4]

    by_name = dict(fake.calls)
    own, past = by_name["round 1 games (self)"], by_name["round 1 games (past)"]
    start = str(sl.checkpoint_of(out, 0))
    assert _flag(own, "--spec-a") == _flag(own, "--spec-b") == _flag(past, "--spec-a") == start
    assert (_flag(own, "--games"), _flag(past, "--games")) == (str(GAMES - PAST), str(PAST))
    assert _flag(own, "--label-a") == "s0000" and _flag(own, "--label-b") == "s0000b"
    assert _flag(past, "--label-b") == "p0000" and _flag(past, "--spec-b") == start
    for cmd in (own, past):
        line = " ".join(cmd)
        assert "--raw-temperature-a 1 --raw-temperature-b 1 --log-decisions" in line
        assert "--max-extra-games 0" in line and "--raw-end-turn-offset" not in line
        assert f"--memory-a {sl.SLOTS}" in line and f"--memory-b {sl.SLOTS}" in line
    seeds = [int(_flag(cmd, "--seed-base")) for name, cmd in fake.calls if "games" in name]
    assert len(set(seeds)) == len(seeds) == 8 and min(seeds) >= sl.SEED_BASE

    the_pass = by_name["round 3 pass"]
    assert _flag(the_pass, "--checkpoint") == str(sl.checkpoint_of(out, 2))
    games = the_pass[the_pass.index("--games") + 1:the_pass.index("--out")]
    assert games == [str(sl.round_dir(out, 3) / "games_self"), str(sl.round_dir(out, 3) / "games_past")]
    assert "--fp16" in the_pass and "--packed-trunk" in the_pass and _flag(the_pass, "--lam") == "1.0"
    assert [(p["lam"], p["weight_mean_square"]) for p in loop.progress()] == [(1.0, 0.8)] * 4
    assert loop.progress()[0]["grad_norm_by_group"] == {"trunk": 0.6, "value_head": 0.8}
    assert _flag(the_pass, "--loss-scale-from") == str(sl.round_dir(out, 2) / "grad.json")
    assert "--loss-scale-from" not in by_name["round 1 pass"]
    assert "--state" not in by_name["round 1 step"]
    step = by_name["round 3 step"]
    assert _flag(step, "--state") == str(sl.round_dir(out, 2) / "adam.pt") and _flag(step, "--lr") == "1e-05"
    assert _flag(step, "--checkpoint") == str(sl.checkpoint_of(out, 2))
    a_match = by_name["match at step 2"]
    assert "--sampled-candidate" in a_match and _flag(a_match, "--checkpoint") == str(sl.checkpoint_of(out, 2))
    past_of_round_4 = json.loads((sl.round_dir(out, 4) / "past.json").read_text(encoding="utf-8"))
    assert past_of_round_4["step"] in (0, 2)


def test_a_power_cut_while_a_round_is_written_down_leaves_the_rounds_before(tmp_path, monkeypatch):
    out = _loop(tmp_path, FakeTools(), "--max-rounds", "1")
    assert out.run() == 0
    first = (out.out / "progress.jsonl").read_text(encoding="utf-8")

    def cut(part, path):
        part.write_text(part.read_text(encoding="utf-8")[:-40], encoding="utf-8")
        raise KeyboardInterrupt
    monkeypatch.setattr(sl, "put_in_place", cut)
    with pytest.raises(KeyboardInterrupt):
        _loop(tmp_path, FakeTools(), "--max-rounds", "2").run()
    monkeypatch.undo()
    assert (out.out / "progress.jsonl").read_text(encoding="utf-8") == first
    again = _loop(tmp_path, FakeTools(), "--max-rounds", "2")
    assert again.run() == 0 and [p["round"] for p in again.progress()] == [1, 2]


def test_the_weights_settings_reach_the_pass_and_a_round_records_those_its_pass_used(tmp_path):
    """--lam and --both-estimates go to the pass. A round's line carries
    what its pass recorded: a pass run before a stop keeps the settings it
    used when the step after it runs under others."""
    class StopAfterPass(FakeTools):
        def __call__(self, out, name, cmd, *rest, **kw):
            rc = super().__call__(out, name, cmd, *rest, **kw)
            if name == "round 2 pass":
                (Path(out) / "STOP").write_text("asked\n", encoding="utf-8")
            return rc
    fake = StopAfterPass()
    loop = _loop(tmp_path, fake, "--max-rounds", "3")
    with pytest.raises(lm.Stopped):
        loop.run()
    (loop.out / "STOP").unlink()
    again = FakeTools()
    assert _loop(tmp_path, again, "--max-rounds", "3", "--lam", "0.99", "--both-estimates", "--opponent-edge",
                 "--value-sweeps", "8", "--value-lam", "0.9").run() == 0
    assert [name for name, _ in again.calls][0] == "round 2 step"
    assert "--opponent-edge" in dict(again.calls)["round 3 pass"] and "--opponent-edge" not in dict(fake.calls)["round 2 pass"]
    assert _flag(dict(again.calls)["round 3 pass"], "--lam") == "0.99"
    assert "--both-estimates" in dict(again.calls)["round 3 pass"]
    assert "--value-sweeps 8 --value-lam 0.9" in " ".join(dict(again.calls)["round 3 pass"])
    assert "--value-sweeps" not in dict(fake.calls)["round 2 pass"]
    assert "--both-estimates" not in dict(fake.calls)["round 2 pass"]
    progress = loop.progress()
    assert [(p["lam"], p["both_estimates"]) for p in progress] == [(1.0, False), (1.0, False), (0.99, True)]
    assert progress[2]["weight_mean_square"] == pytest.approx(0.8 * 0.99) and progress[2]["weight_mean_square_at_1"] == 0.8
    with pytest.raises(SystemExit):
        _args(tmp_path, "--lam", "1.5")


def test_a_critic_goes_over_a_rounds_games_between_its_play_and_its_pass(tmp_path):
    """Under --critic each round's critic starts from the round before's, the
    first from the one named; it reads the games and then learns from them, and
    the pass weighs by what it wrote. Of the
    critics the last round's stays, and every round's estimates. One cut short,
    which may have learned from the round's games, leaves nothing to go on from."""
    taught = tmp_path / "taught"
    taught.mkdir()
    for name in ("critic.pt", "state.pt"):
        (taught / name).write_text("the first", encoding="utf-8")
    fake = FakeTools(fail={"round 2 critic": 1})
    loop = _loop(tmp_path, fake, "--max-rounds", "2", "--critic", str(taught), "--critic-lam", "0.9", "--critic-lr", "1e-4",
                 "--critic-rows-under", "0.05", "--critic-both-ends", "--critic-sweeps", "2", "--critic-readings", "0.25",
                 "--critic-throws", "3", "--beside", "4", "--came-after", "0.05", "--natural-kl", "0.02", "--settled", str(taught / "critic.pt"), str(taught / "state.pt"))
    with pytest.raises(sl.RunFailed, match="critic"):
        loop.run()
    (loop.out / "STOP").unlink()
    (loop.out / "round_0002" / "critic").mkdir()
    for name in ("critic.pt", "state.pt", "games.npz"):
        (loop.out / "round_0002" / "critic" / name).write_text("cut short", encoding="utf-8")
    again = FakeTools()
    assert _loop(tmp_path, again, "--max-rounds", "2", "--critic", str(taught)).run() == 0
    assert again.stood == []
    assert [name for name, _ in again.calls][:3] == ["round 2 critic", "round 2 pass", "round 2 step"]
    first, second = dict(fake.calls)["round 1 critic"], dict(again.calls)["round 2 critic"]
    one, two = loop.out / "round_0001", loop.out / "round_0002"
    assert [_flag(first, f) for f in ("--start", "--out", "--lam", "--lr", "--rows-under")] == [
        str(taught), str(one / "critic"), "0.9", "0.0001", "0.05"]
    games = f"{one / 'games_self'},{one / 'games_past'}"
    assert _flag(second, "--start") == str(one / "critic") and first[-2:] == [f"read:games={games}", f"taught={games}"]
    assert _flag(dict(again.calls)["round 2 pass"], "--critic-estimates") == str(two / "critic" / "games.npz")
    assert _flag(dict(fake.calls)["round 1 pass"], "--came-after") == "0.05"
    assert "--came-after" not in dict(again.calls)["round 2 pass"]
    assert "--both-ends" in first and "--both-ends" not in second
    assert [[_flag(cmd, f) for f in ("--sweeps", "--readings", "--throws")] for cmd in (first, second)] == [
        ["2", "0.25", "3"], ["1", "1.0", "0"]]
    passed = dict(fake.calls)["round 1 pass"]
    at = passed.index("--settled")
    assert passed[at + 1:at + 3] == [str(taught / "critic.pt"), str(taught / "state.pt")]
    assert "--settled" not in dict(again.calls)["round 2 pass"]
    plays = {name: cmd for name, cmd in fake.calls if "games (" in name}
    assert len(plays) == 4 and all(_flag(cmd, "--log-beside") == "4" for cmd in plays.values())
    assert [[p["critic"][name]["steps"] for name in ("games", "taught")] for p in loop.progress()] == [[0, 5], [5, 10]]
    assert sorted(p.name for p in (one / "critic").iterdir()) == ["games.npz", "log.jsonl"]
    assert (two / "critic" / "critic.pt").exists() and (two / "critic" / "state.pt").exists()
    with pytest.raises(SystemExit):
        _args(tmp_path, "--critic", str(tmp_path / "none"))
    with pytest.raises(SystemExit):
        _args(tmp_path, "--critic", str(taught), "--critic-readings", "0")
    with pytest.raises(SystemExit):
        _args(tmp_path, "--critic", str(taught), "--critic-throws", "-1")
    with pytest.raises(SystemExit):
        _args(tmp_path, "--beside", "4")                    # no one would say what they lead to
    with pytest.raises(SystemExit):
        _args(tmp_path, "--critic", str(taught), "--came-after", "0.05")        # without drawn moves --lam alone weighs what came
    with pytest.raises(SystemExit):
        _args(tmp_path, "--settled", str(taught / "critic.pt"))                 # without a natural step there is nothing to leave it out of


class KeepsMemories(FakeTools):
    """A play that leaves the memories of each of its games beside it, as the true one does."""

    def __call__(self, out, name, cmd, *args, **kw):
        rc = super().__call__(out, name, cmd, *args, **kw)
        if "--log-memories" in cmd:
            for game in list(Path(_flag(cmd, "--outdir")).glob("game_*.json")):
                game.with_suffix(".side1.memory.npy").write_bytes(b"rows")
        return rc


def test_the_critic_learns_first_from_games_of_its_own(tmp_path):
    """Under --judge-games the first of a round's games against itself stand apart, without their memories, once they are
    played: the critic learns from them before it reads the others, and the pass reads those others alone. A critic cut short
    finds them where they are."""
    taught = tmp_path / "taught"
    taught.mkdir()
    (taught / "critic.pt").write_text("a critic", encoding="utf-8")
    options = ("--max-rounds", "1", "--critic", str(taught), "--judge-games", "3", "--played-memories")
    fake = KeepsMemories(fail={"round 1 critic": 1, "round 1 pass": 1})
    for left in ("critic", "pass"):
        with pytest.raises(sl.RunFailed, match=left):
            _loop(tmp_path, fake, *options).run()
        (tmp_path / "run" / "STOP").unlink()
        d, seed = tmp_path / "run" / "round_0001", sl.round_seeds(1)["self"]
        assert sorted(p.name for p in (d / "games_first").iterdir()) == [f"game_x_{seed + i}.json" for i in range(3)]
        own = [f"game_x_{seed + i}" for i in range(3, GAMES - PAST)]
        assert sorted(p.name for p in (d / "games_self").iterdir()) == sorted(f"{n}{end}" for n in own for end in (".json", ".side1.memory.npy"))
    calls, dirs = dict(fake.calls), [str(d / "games_self"), str(d / "games_past")]
    both = ",".join(dirs)
    assert calls["round 1 critic"][-3:] == [f"first={d / 'games_first'}", f"read:games={both}", f"taught={both}"]
    at = calls["round 1 pass"].index("--games")
    assert calls["round 1 pass"][at + 1:at + 4] == [*dirs, "--out"]
    for refused in (("--judge-games", "3"), ("--critic", str(taught), "--judge-games", str(GAMES - PAST))):
        with pytest.raises(SystemExit):
            _args(tmp_path, *refused)


def test_a_run_can_begin_with_the_past_of_earlier_ones(tmp_path):
    """The networks of --past-from are past selves from round 1 on, numbered
    past this run's rounds, and the file is read at the first start alone."""
    members = []
    for i in range(3):
        (tmp_path / f"old_{i}.pt").write_bytes(b"network %d" % i)
        members.append({"step": i, "checkpoint": str(tmp_path / f"old_{i}.pt"), "sha256": f"{i}"})
    past = tmp_path / "past.json"
    past.write_text(json.dumps(members), encoding="utf-8")
    fake = FakeTools()
    loop = _loop(tmp_path, fake, "--max-rounds", "3", "--past-from", str(past))
    assert loop.run() == 0
    earlier = [(sl.EARLIER + i, str(i)) for i in range(3)]
    assert [(m["step"], m["sha256"]) for m in loop.pool() if m["step"] >= sl.EARLIER] == earlier
    drawn = [json.loads((loop.out / f"round_{k:04d}" / "past.json").read_text(encoding="utf-8")) for k in (1, 2, 3)]
    assert any(m["step"] >= sl.EARLIER for m in drawn) and all(m in loop.pool() for m in drawn)
    past.write_text("[]", encoding="utf-8")
    assert _loop(tmp_path, FakeTools(), "--max-rounds", "4", "--past-from", str(past)).run() == 0
    assert [(m["step"], m["sha256"]) for m in loop.pool() if m["step"] >= sl.EARLIER] == earlier
    members[1]["checkpoint"] = str(tmp_path / "gone.pt")
    past.write_text(json.dumps(members), encoding="utf-8")
    with pytest.raises(SystemExit):
        _args(tmp_path, "--past-from", str(past))


def test_the_pass_makes_the_natural_step_and_the_tool_takes_it(tmp_path):
    for refused in (["--natural-kl", "-1"], ["--natural-products", "0"]):
        with pytest.raises(SystemExit):
            _args(tmp_path, *refused)
    fake = FakeTools()
    loop = _loop(tmp_path, fake, "--max-rounds", "2", "--natural-kl", "1e-3", "--natural-products", "3", "--natural-games", "24")
    assert loop.run() == 0
    by_name = dict(fake.calls)
    for k in (1, 2):
        made = by_name[f"round {k} pass"]
        assert (_flag(made, "--natural-kl"), _flag(made, "--natural-products"), _flag(made, "--natural-games")) == ("0.001", "3", "24")
    assert "--state" not in by_name["round 1 step"]
    assert _flag(by_name["round 2 step"], "--state") == str(tmp_path / "run" / "round_0001" / "adam.pt")
    assert [p["natural"] for p in loop.progress()] == [{"kl": 0.001}] * 2


def test_a_failed_pass_stops_the_run_and_the_same_command_resumes_after_it(tmp_path):
    """A pass that an exact check refuses writes STOP and ends the run. With
    STOP gone, the run goes on at that pass: no game is played again and no
    finished round repeated. What a person wrote in STOP while the pass ran
    stays there, above the run's own reason."""
    class Stopped(FakeTools):
        def __call__(self, out, name, *rest, **kw):
            if name == "round 2 pass":
                (Path(out) / "STOP").write_text("I want the card\n", encoding="utf-8")
            return super().__call__(out, name, *rest, **kw)
    loop = _loop(tmp_path, Stopped(fail={"round 2 pass": sl.PASS_REFUSED}), "--max-rounds", "3")
    with pytest.raises(sl.RunFailed, match="exact check"):
        loop.run()
    stop = loop.out / "STOP"
    said = stop.read_text(encoding="utf-8").split("A STOP stood here when the run wrote: ")
    assert said[0].strip() == "I want the card" and said[1].startswith("round 2's pass ended")
    with pytest.raises(lm.Stopped):
        _loop(tmp_path, FakeTools(), "--max-rounds", "3").run()
    stop.unlink()
    again = FakeTools()
    assert _loop(tmp_path, again, "--max-rounds", "3").run() == 0
    names = [name for name, _ in again.calls]
    assert names[:3] == ["round 2 pass", "round 2 step", "match at step 2"]
    assert not any(n.startswith("round 1") or n == "match at step 0" for n in names)
    assert [p["round"] for p in _loop(tmp_path, FakeTools()).progress()] == [1, 2, 3]


def test_two_matches_in_a_row_far_below_the_first_end_the_run(tmp_path):
    """One low match does not stop the run; the second in a row does, with
    the reason in STOP."""
    readings = {0: (0.0, 10.0), 2: (-60.0, 10.0), 4: (-10.0, 10.0), 6: (-70.0, 10.0), 8: (-80.0, 10.0)}
    fake = FakeTools(elo=lambda step: readings[step])
    loop = _loop(tmp_path, fake, "--max-rounds", "20")
    with pytest.raises(SystemExit) as stopped:
        loop.run()
    assert stopped.value.code == sl.EXIT_KILL
    assert [m["step"] for m in loop.matches()] == [0, 2, 4, 6, 8]
    assert "kill criterion" in (loop.out / "STOP").read_text(encoding="utf-8")
    first = {"step": 0, "elo": 0.0, "se": 10.0}
    low, fine = {"step": 2, "elo": -43.0, "se": 10.0}, {"step": 4, "elo": -42.0, "se": 10.0}
    assert sl.below_first(low, first) and not sl.below_first(fine, first)       # 3 SE of the difference: 42.4
    assert sl.kill_reason([first, low]) is None and sl.kill_reason([first, low, fine]) is None
    assert sl.kill_reason([first, fine, low, low]) is not None


def test_an_early_match_reads_one_more_round(tmp_path):
    loop = _loop(tmp_path, FakeTools(), "--max-rounds", "4", "--early-match", "1")
    assert loop.run() == 0
    assert [m["step"] for m in loop.matches()] == [0, 1, 2, 4] == [m["step"] for m in loop.pool()]


def test_a_match_the_run_stopped_before_is_played_at_the_next_start(tmp_path):
    """A STOP written while round 2's step ran leaves its match unplayed;
    the next start plays it before round 3."""
    class StopAfter(FakeTools):
        def __call__(self, out, name, cmd, *rest, **kw):
            rc = super().__call__(out, name, cmd, *rest, **kw)
            if name == "round 2 step":
                (Path(out) / "STOP").write_text("asked\n", encoding="utf-8")
            return rc
    loop = _loop(tmp_path, StopAfter(), "--max-rounds", "3")
    with pytest.raises(lm.Stopped):
        loop.run()
    assert [m["step"] for m in loop.matches()] == [0]
    (loop.out / "STOP").unlink()
    again = FakeTools()
    assert _loop(tmp_path, again, "--max-rounds", "3").run() == 0
    assert [name for name, _ in again.calls][0] == "match at step 2"
    assert [m["step"] for m in loop.matches()] == [0, 2]


def test_a_blown_up_gradient_is_warned_of_and_stops_nothing(tmp_path):
    """From the sixth round on, a gradient norm past ten times the median of
    the rounds before it is logged in warnings.log; the run goes on."""
    fake = FakeTools(norm=lambda k: 25.0 if k in (3, 7) else 2.0)
    loop = _loop(tmp_path, fake, "--max-rounds", "8")
    assert loop.run() == 0
    warnings = (loop.out / "warnings.log").read_text(encoding="utf-8").splitlines()
    assert len(warnings) == 1 and "round 7" in warnings[0] and "12.5 times the median" in warnings[0]
    assert [bool(p["warning"]) for p in loop.progress()] == [False] * 6 + [True, False]
    assert sl.blowup(100.0, [1.0] * (sl.BLOWUP_MIN_ROUNDS - 1)) is None
    assert sl.blowup(10.0, [1.0] * sl.BLOWUP_MIN_ROUNDS) is None


def test_a_finished_round_keeps_the_pool_and_the_latest_checkpoints_only(tmp_path):
    """After round 5 with a match every second round: the pool's networks
    (0, 2, 4) and the latest two (4, 5) are kept, the others' checkpoints
    are gone, the optimizer's state is the latest round's alone and no
    gradient file is left."""
    loop = _loop(tmp_path, FakeTools(), "--max-rounds", "5")
    assert loop.run() == 0
    kept = sorted(int(p.parent.name.split("_")[1]) for p in loop.out.glob("round_*/pi.pt"))
    assert kept == [0, 2, 4, 5]
    assert [p.parent.name for p in loop.out.glob("round_*/adam.pt")] == ["round_0005"]
    assert not list(loop.out.glob("round_*/grad.pt")) and len(list(loop.out.glob("round_*/grad.json"))) == 5
    assert sl.prunable(5, [0, 2, 4]) == [1, 3] and sl.prunable(1, [0]) == []


def test_a_pass_walks_back_over_the_memories_its_rounds_play_kept(tmp_path):
    """Under --played-memories a round's play keeps them and its pass walks
    back over them; they are gone when the round is done. A round played
    before the option came has the pass with two forwards."""
    loop = _loop(tmp_path, FakeTools(fail={"round 1 pass": sl.PASS_REFUSED}), "--max-rounds", "2")
    with pytest.raises(sl.RunFailed):
        loop.run()
    (loop.out / "STOP").unlink()
    fake = FakeTools()
    assert _loop(tmp_path, fake, "--max-rounds", "2", "--played-memories").run() == 0
    by_name = dict(fake.calls)
    assert "round 1 games (self)" not in by_name and "--played-memories" not in by_name["round 1 pass"]
    assert all("--log-memories" in by_name[f"round 2 games ({name})"] for name in ("self", "past"))
    assert "--played-memories" in by_name["round 2 pass"]
    assert not list(loop.out.glob("round_*/" + sl.PLAYED_MEMORIES))


def test_a_file_that_cannot_be_deleted_waits_for_the_next_rounds_prune(tmp_path, monkeypatch):
    """Windows refuses to delete a file another program has open. The run
    goes on, says so, and the next round deletes it."""
    unlink, refused = Path.unlink, []

    def held_open_in_round_1(path, missing_ok=False):
        if path.exists() and not any(r.name == path.name for r in refused):
            refused.append(path)
            raise PermissionError(13, "The process cannot access the file", str(path))
        unlink(path, missing_ok=missing_ok)
    monkeypatch.setattr(Path, "unlink", held_open_in_round_1)
    loop = _loop(tmp_path, FakeTools(), "--max-rounds", "4", "--played-memories")
    assert loop.run() == 0
    assert {p.name for p in refused} == {"grad.pt", "adam.pt", "pi.pt", "game_x_1.side1.memory.npy"}
    assert not any(p.exists() for p in refused)
    assert "left for the next round's prune" in (loop.out / "runner.log").read_text(encoding="utf-8")


def test_a_letter_the_console_lacks_ends_no_run(tmp_path, monkeypatch):
    """A runner's output goes to a file in Windows' code page, and its log
    may name a program of the user's: the log has the name, the output an
    escape of it."""
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)
    lm.log(tmp_path, "not started, the GPU is in use by \u65e5\u672c.exe")
    console.flush()
    assert "by \u65e5\u672c.exe" in (tmp_path / "runner.log").read_text(encoding="utf-8")
    assert b"by \\u65e5\\u672c.exe" in console.buffer.getvalue()


def test_a_round_short_of_its_games_is_played_again_once_then_refused(tmp_path):
    """A set of games that ends short is played again once from the games on
    disk; more than LOST_MAX still missing ends the run."""
    class Short(FakeTools):
        def __call__(self, out, name, cmd, *rest, **kw):
            if cmd[0] == "tools/run_elo_batch.py" and "(self)" in name:
                self.calls.append((name, list(cmd)))
                Path(cmd[cmd.index("--outdir") + 1]).mkdir(parents=True, exist_ok=True)
                return 1
            return super().__call__(out, name, cmd, *rest, **kw)
    fake = Short()
    with pytest.raises(sl.RunFailed, match="games missing"):
        _loop(tmp_path, fake, "--max-rounds", "1").run()
    assert [n for n, _ in fake.calls if "games" in n] == ["round 1 games (self)", "round 1 games (self) again"]


def _driven(tmp_path, fake, answers, *extra, then=None):
    """The loop on `fake`, display_driver_starts_since's stand-in giving
    `answers` in the order they are asked for (then none), `then(k)` called
    at the k-th asking; it settles at once."""
    asked = []

    def starts(t0):
        asked.append(t0)
        if then is not None:
            then(len(asked))
        return answers.pop(0) if answers else 0
    tmp_path.mkdir(parents=True, exist_ok=True)
    loop = sl.Loop(_args(tmp_path, "--max-rounds", "1", *extra), runner=fake, resets=lambda t0: 0,
                   driver_starts=starts)
    loop.poll_s, loop.driver_quiet_s = 0.01, 0.0
    return loop


class FailsTimes(FakeTools):
    """The step `name` ends rc=1 its first `n` times."""

    def __init__(self, name, n, **kw):
        super().__init__(**kw)
        self.name, self.left = name, n

    def __call__(self, out, name, cmd, *rest, **kw):
        if name == self.name and self.left:
            self.left -= 1
            self.calls.append((name, list(cmd)))
            return 1
        return super().__call__(out, name, cmd, *rest, **kw)


@pytest.mark.parametrize("part", ["round 1 pass", "round 1 games (self)", "match at step 0"])
def test_a_tool_that_fails_at_a_start_of_the_display_driver_runs_again(tmp_path, part):
    """A driver update ends every job on the card. A tool that fails with a
    start logged runs again as it was once no start is logged any more
    (here at the second asking): no STOP file, the end in warnings.log.
    The pass runs again serialized, as it ran."""
    fake = FailsTimes(part, 1)
    answers = [4, 2, 0]                     # at the failed end, then twice while the driver settles
    loop = _driven(tmp_path, fake, answers)
    assert loop.run() == 0 and answers == []
    names = [n for n, _ in fake.calls]
    assert names.count(part) == 2 and not (loop.out / "STOP").exists()
    said = f"{part} ended rc=1 as Windows configured or started the display driver (4 such event(s))"
    assert said in (loop.out / "runner.log").read_text(encoding="utf-8")
    assert said in (loop.out / "warnings.log").read_text(encoding="utf-8")
    first, again = [cmd for n, cmd in fake.calls if n == part]
    assert first == again
    assert lm.tool_env(again).get("AMD_SERIALIZE_KERNEL") == ("3" if "pass" in part else None)


def test_a_tools_own_ends_are_never_the_drivers(tmp_path):
    """The pass's refusal stops the run whatever the driver did, the
    match's own stops too (a display reset or its own last end at a start
    of the driver, 5; a STOP file in its directory, 2), and a play with
    every slot played is not run again: the starts are not even asked for.
    A failure with no start logged, or a reading that gives no count,
    stops the run as before."""
    from scripts.local_machine import DRIVER_CHECK_FAILED
    answers = [5]
    with pytest.raises(sl.RunFailed, match="exact check"):
        _driven(tmp_path / "refused", FakeTools(fail={"round 1 pass": sl.PASS_REFUSED}), answers).run()
    with pytest.raises(sl.Stopped, match="stopped itself"):
        _driven(tmp_path / "reset", FakeTools(fail={"match at step 0": 5}), answers).run()
    with pytest.raises(sl.RunFailed, match="ended rc=2 without a complete fit"):
        _driven(tmp_path / "stop", FakeTools(fail={"match at step 0": 2}), answers).run()
    assert answers == [5]
    for k, answer in enumerate((0, DRIVER_CHECK_FAILED)):
        fake = FailsTimes("round 1 pass", 1)
        with pytest.raises(sl.RunFailed, match="pass ended rc=1"):
            _driven(tmp_path / str(k), fake, [answer]).run()
        assert [n for n, _ in fake.calls].count("round 1 pass") == 1


def test_three_ends_in_a_row_at_a_start_of_the_driver_stop_the_run(tmp_path):
    """A card that does not come back: the third end of one tool in a row
    at a start of the driver writes STOP and ends the run. Two, then an
    end of the tool's own, do not. A STOP file while the driver settles
    ends the run as a STOP file does."""
    fake = FailsTimes("round 1 pass", 3)
    loop = _driven(tmp_path / "three", fake, [1, 0, 1, 0, 1])
    with pytest.raises(sl.RunFailed, match="come back"):
        loop.run()
    assert "3 parts in a row failed at a start of the display driver with no other part between them" in (
        loop.out / "STOP").read_text(encoding="utf-8")
    assert [n for n, _ in fake.calls].count("round 1 pass") == 3
    assert _driven(tmp_path / "two", FailsTimes("round 1 pass", 2), [1, 0, 1, 0]).run() == 0

    def stop_at_the_second(k):
        if k == 2:
            (tmp_path / "stopped" / "run" / "STOP").write_text("asked\n", encoding="utf-8")
    stopped = _driven(tmp_path / "stopped", FailsTimes("round 1 pass", 1), [1, 1], then=stop_at_the_second)
    with pytest.raises(sl.Stopped, match="STOP found while the display driver settled after round 1 pass"):
        stopped.run()


def test_a_set_of_games_played_again_counts_its_ends_at_the_driver_as_one_part(tmp_path):
    """A set's first call ends twice at a start of the driver, then short
    for its own reason (no start), and is played again once: that call's
    end at a start is the third of the same set in a row, so the run
    stops. Counted by the call's name, the replay would have started from
    one again."""
    class Again(FailsTimes):
        def __call__(self, out, name, cmd, *rest, **kw):
            if name == "round 1 games (self) again":
                self.calls.append((name, list(cmd)))
                return 1
            return super().__call__(out, name, cmd, *rest, **kw)
    fake = Again("round 1 games (self)", 3)
    # At the first end, settling; the second end, settling; the third (none); the replay's end.
    loop = _driven(tmp_path, fake, [1, 0, 1, 0, 0, 1])
    with pytest.raises(sl.RunFailed, match="come back"):
        loop.run()
    assert [n for n, _ in fake.calls if "games" in n] == ["round 1 games (self)"] * 3 + ["round 1 games (self) again"]
    stop = (loop.out / "STOP").read_text(encoding="utf-8")
    assert "3 parts in a row failed at a start of the display driver" in stop
    assert "(the last: round 1 games (self) again ended rc=1" in stop


def test_another_configuration_is_refused_and_the_rate_lambda_and_games_may_change(tmp_path, monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(sl, "below_normal_priority", lambda: None)
    monkeypatch.setattr(sl, "Loop", lambda args: type("L", (), {"run": lambda self: 0})())
    start = tmp_path / "start.pt"
    start.write_text("the start network", encoding="utf-8")
    base = ["--out", str(tmp_path / "run"), "--start", str(start)]
    assert sl.main(base + ["--lr", "1e-5"]) == 0
    assert sl.main(base + ["--lr", "3e-5", "--max-rounds", "10"]) == 0
    assert sl.main(base + ["--lr", "1e-5", "--lam", "0.99", "--games", "500", "--past-games", "0"]) == 0
    with pytest.raises(SystemExit, match="CONFIG_DIFFERS.*match_every"):
        sl.main(base + ["--lr", "1e-5", "--match-every", "7"])
    # The matches of a run are against one player. A folder from before the entry gets it, and one that newer code
    # gave an entry is not refused by this one: the run can come back from that code.
    path = tmp_path / "run" / "config.json"
    held = json.loads(path.read_text(encoding="utf-8"))
    for text in ({k: v for k, v in held.items() if k != "reference"}, {**held, "of_newer_code": 1}):
        path.write_text(json.dumps(text), encoding="utf-8")
        assert sl.main(base + ["--lr", "1e-5"]) == 0
        assert json.loads(path.read_text(encoding="utf-8")) == {**text, **held}
    said = (path.parent / "runner.log").read_text(encoding="utf-8")
    assert "new entry from this start on: {'reference'" in said
    assert "entries that this code does not compare: {'of_newer_code': 1}" in said
    with monkeypatch.context() as m, pytest.raises(SystemExit, match="CONFIG_DIFFERS.*reference"):
        m.setattr(sl.reference_player, "load", lambda: {"label": "new", "checkpoint_sha256": "f" * 64, "decode": {}})
        sl.main(base + ["--lr", "1e-5"])
    (tmp_path / "run" / "STOP").write_text("asked\n", encoding="utf-16")          # as PowerShell's `>` writes it
    assert sl.main(base + ["--lr", "1e-5"]) == sl.EXIT_STOP
    # A round's games against itself and those against its past have 2,000 seeds each.
    assert sl.parse_args(base + ["--lr", "1e-5", "--games", "2400", "--past-games", "400"]).games == 2400
    for games, past in (("2401", "400"), ("2001", "0"), ("4001", "2001")):
        with pytest.raises(SystemExit):
            sl.parse_args(base + ["--lr", "1e-5", "--games", games, "--past-games", past])


def _declared(tool: str) -> set:
    src = (ROOT / tool).read_text(encoding="utf-8")
    flags = set(re.findall(r"add_argument\(\s*f?\"(--[a-z0-9-]+)\"", src))
    for side in ("a", "b"):
        flags |= {f.replace("{side}", side) for f in re.findall(r"add_argument\(\s*f\"(--[a-z0-9{}-]+)\"", src)}
    return flags


def test_the_larger_shapes_settings_reach_the_play_and_the_match_and_are_absent_by_default(tmp_path):
    """--max-batch caps a forward of the round's games and of the match,
    --match-games-per-h sets the match's own time limits, and
    --recompute-layers-from goes to the pass; without them no command
    changes."""
    for name in ("large", "plain"):
        (tmp_path / name).mkdir()
    fake = FakeTools()
    assert _loop(tmp_path / "large", fake, "--max-rounds", "1", "--max-batch", "32", "--jobs", "64",
                 "--match-games-per-h", "600", "--recompute-layers-from", "2750", "--turn-rows", "4000").run() == 0
    by_name = dict(fake.calls)
    assert _flag(by_name["round 1 pass"], "--recompute-layers-from") == "2750"
    assert _flag(by_name["round 1 pass"], "--turn-rows") == "4000"
    for name in ("round 1 games (self)", "round 1 games (past)"):
        assert _flag(by_name[name], "--inference-max-batch") == "32"
    match = by_name["match at step 0"]
    assert (_flag(match, "--max-batch"), _flag(match, "--games-per-h"), _flag(match, "--jobs")) == (
        "32", "600.0", "64")

    plain = FakeTools()
    assert _loop(tmp_path / "plain", plain, "--max-rounds", "1").run() == 0
    for _, cmd in plain.calls:
        assert not {"--inference-max-batch", "--max-batch", "--games-per-h", "--recompute-layers-from", "--turn-rows",
                    "--log-memories", "--played-memories", "--stop-decided", "--critic-estimates", "--log-beside",
                    "--natural-kl"} & set(cmd), cmd


def test_every_flag_the_loop_passes_is_one_its_tool_declares(tmp_path):
    fake = FakeTools()
    (tmp_path / "critic.pt").write_text("a critic", encoding="utf-8")
    assert _loop(tmp_path, fake, "--max-rounds", "2", "--yield-gpu", "20", "--max-batch", "32", "--critic", str(tmp_path), "--beside", "4",
                 "--natural-kl", "1e-3", "--match-games-per-h", "600", "--recompute-layers-from", "2750", "--turn-rows", "4000",
                 "--played-memories", "--stop-decided", "0.9", "--both-estimates", "--opponent-edge").run() == 0
    seen = set()
    for _, cmd in fake.calls:
        seen.add(cmd[0])
        declared = _declared(cmd[0])
        for tok in cmd[1:]:
            if tok.startswith("--"):
                assert tok in declared or (tok.startswith("--no-") and "--" + tok[5:] in declared), (cmd[0], tok)
    assert seen == {"tools/run_elo_batch.py", "tools/critic.py", "tools/pg_game_pass.py", "tools/pg_adam_step.py",
                    "scripts/match_local.py"}


def test_the_driver_imports_no_torch():
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); import scripts.simple_loop_local; "
            f"print('torch' in sys.modules)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip() == "False"


def test_no_tool_starts_while_the_users_programs_hold_the_card(tmp_path):
    """Under --yield-gpu-mb the run's first tool, the start network's
    match, waits until the others have left the card's memory, and the
    match is not told to yield a second time. A STOP file ends such a
    wait, the tool not started."""
    from scripts.gpu_yield import GpuYield
    card = "0x00000000_0x0000cb34"
    held = [4400.0, 4400.0, 4400.0]

    def memory():
        return ({card: held.pop(0) if held else 900.0}, {})
    fake = FakeTools()
    y = GpuYield(threshold=0, memory_mb=2600, quiet_minutes=0.001, memory_sample=memory)
    loop = _loop(tmp_path, fake, "--max-rounds", "1", "--yield-gpu-mb", "2600", gpu_yield=y)
    assert loop.run() == 0
    assert not held and fake.calls[0][0] == "match at step 0"
    assert not any(tok.startswith("--yield") for _, cmd in fake.calls for tok in cmd)
    text = (loop.out / "runner.log").read_text(encoding="utf-8")
    assert "match at step 0: not started, the GPU is the user's (other programs hold 4,400 MB" in text

    def stop_at_the_second_reading():
        seen.append(1)
        if len(seen) == 2:
            (again.out / "STOP").write_text("asked\n", encoding="utf-8")
        return ({card: 4400.0}, {})
    seen, fake2 = [], FakeTools()
    (tmp_path / "second").mkdir()
    y2 =GpuYield(threshold=0, memory_mb=2600, quiet_minutes=60, memory_sample=stop_at_the_second_reading)
    again = _loop(tmp_path / "second", fake2, "--max-rounds", "1", "--yield-gpu-mb", "2600", gpu_yield=y2)
    with pytest.raises(sl.Stopped, match="STOP found while match at step 0 waited for the GPU"):
        again.run()
    assert fake2.calls == []


def test_a_display_reset_is_the_tools_while_it_runs_and_not_while_it_waits(tmp_path):
    """The user's programs hold the card when the run's first tool is due,
    and the display driver is reset during the wait: the tool is not
    running, the reset is not its own, and the run goes on. A reset while
    the tool runs stops the run with a STOP file that names it."""
    from scripts.gpu_yield import GpuYield
    card = "0x00000000_0x0000cb34"
    held, started = [4400.0, 4400.0, 4400.0], []

    def memory():
        return ({card: held.pop(0) if held else 900.0}, {})

    class Fake(FakeTools):
        def __call__(self, *a, **kw):
            started.append(time.time())
            return super().__call__(*a, **kw)
    (tmp_path / "waits").mkdir()
    (tmp_path / "runs").mkdir()
    t_run = time.time()
    y = GpuYield(threshold=0, memory_mb=2600, quiet_minutes=0.001, memory_sample=memory)
    loop = _loop(tmp_path / "waits", Fake(), "--max-rounds", "1", "--yield-gpu-mb", "2600", gpu_yield=y)
    # One reset, before any tool started: a count from the run's start sees it, a count from a tool's does not.
    loop.resets = loop.steps.resets = lambda t0: int(t0 <= t_run + 0.5 * (started[0] - t_run))
    assert loop.run() == 0 and not held
    assert not (loop.out / "STOP").exists()

    during = _loop(tmp_path / "runs", FakeTools(), "--max-rounds", "1")
    during.resets = lambda t0: 1
    with pytest.raises(sl.Stopped, match="display-driver reset"):
        during.run()
    assert "during match at step 0" in (during.out / "STOP").read_text(encoding="utf-8")


def test_a_reset_while_a_tool_ran_is_not_lost_behind_a_stop(tmp_path):
    """A tool stopped (a STOP file found while it waited to run again)
    after a display reset while it ran: the reset is read first, and the
    run stops for it. Without a reset the stop is passed on as it was."""
    def stopped(out, name, cmd, *a, **kw):
        raise lm.ToolStopped("a STOP file")
    (tmp_path / "reset").mkdir()
    (tmp_path / "quiet").mkdir()
    reset = _loop(tmp_path / "reset", stopped, "--max-rounds", "1")
    reset.resets = lambda t0: 1
    with pytest.raises(sl.Stopped, match="display-driver reset"):
        reset.run()
    assert "during match at step 0" in (reset.out / "STOP").read_text(encoding="utf-8")
    quiet = _loop(tmp_path / "quiet", stopped, "--max-rounds", "1")
    with pytest.raises(sl.Stopped, match="STOP found while match at step 0 waited for the GPU"):
        quiet.run()
    assert not (quiet.out / "STOP").exists()
