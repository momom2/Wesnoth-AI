"""scripts/simple_loop_play.py, the simple loop's play: its past self, a
game's time limit within the play's budget, and the games of a set the
pass can train on, read on their own and through the loop on the fake
tools of tests/test_simple_loop_local.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import scripts.simple_loop_local as sl  # noqa: E402
import scripts.simple_loop_play as slp  # noqa: E402
from test_simple_loop_local import GAMES, PAST, FakeTools, _flag, _loop  # noqa: E402


def test_the_past_self_is_a_pure_draw_that_covers_the_pool():
    pool = [{"step": s, "checkpoint": f"c{s}", "sha256": ""} for s in (0, 24, 48)]
    draws = [slp.draw_past(pool, 7, k)["step"] for k in range(1, 200)]
    assert draws == [slp.draw_past(list(reversed(pool)), 7, k)["step"] for k in range(1, 200)]
    assert set(draws) == {0, 24, 48} and min(draws.count(s) for s in (0, 24, 48)) > 40
    assert draws != [slp.draw_past(pool, 8, k)["step"] for k in range(1, 200)]
    with pytest.raises(ValueError):
        slp.draw_past([], 7, 1)


def test_the_two_sets_at_once_are_one_tool_and_a_short_set_plays_again_alone(tmp_path):
    """Under --sets-at-once one tool plays both sets, by the command lines
    each has alone; a set left short is then played again by itself."""
    alone, both = FakeTools(), AtOnce(short="games_past")
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
    one, two = _loop(tmp_path / "one", alone, "--max-rounds", "1"), _loop(tmp_path / "two", both, "--max-rounds", "1",
                                                                         "--sets-at-once")
    assert one.run() == two.run() == 0
    played = [(n, c) for n, c in both.calls if "games" in n]
    assert [n for n, _ in played] == ["round 1 games", "round 1 games (past) again"]
    cmd = played[0][1]
    assert cmd[0] == slp.AT_ONCE and cmd.count(slp.AND) == 1
    at = cmd.index(slp.AND)
    want = {n: [str(x).replace(str(tmp_path / "one"), str(tmp_path / "two")) for x in c] for n, c in alone.calls}
    assert [slp.PLAYER, *cmd[1:at]] == want["round 1 games (self)"]
    assert [slp.PLAYER, *cmd[at + 1:]] == want["round 1 games (past)"] == played[1][1]


def test_each_part_of_a_round_is_started_while_the_one_before_it_runs(tmp_path):
    """The critic with the play, the pass with the critic, the step and the
    next play with the pass; the play after a match, whose pool grows, and a
    round that is not played, are not. What starts early is what is then
    asked for."""
    fake, started = AtOnce(short=None), []
    for name in ("critic.pt", "state.pt"):
        (tmp_path / name).write_text("taught", encoding="utf-8")
    loop = _loop(tmp_path, fake, "--max-rounds", "3", "--critic", str(tmp_path), "--sets-at-once")
    loop.early = lambda out, name, cmd, log_name, python: started.append((len(fake.calls), name, cmd, log_name, python))
    assert loop.run() == 0
    names, asked = [name for name, _ in fake.calls], dict(fake.calls)
    while_ran = {name: names[at] for at, name, *_ in started}
    assert while_ran == {
        **{f"round {k} critic": f"round {k} games" for k in (1, 2, 3)}, **{f"round {k} pass": f"round {k} critic" for k in (1, 2, 3)},
        **{f"round {k} step": f"round {k} pass" for k in (1, 2, 3)}, "round 2 games": "round 1 pass"}
    assert len(started) == 10
    for _, name, cmd, log_name, python in started:
        assert cmd == asked[name] and log_name == f"round_000{name.split()[1]}.log"
        assert python == ("cpu-python" if name.endswith("step") else "gpu-python")
    like = _flag(asked["round 2 games"], "--spec-like")
    assert like == str(sl.checkpoint_of(loop.out, 0)) and _flag(asked["round 2 games"], "--spec-a") != like


def test_a_rounds_games_end_as_decided_and_the_loop_says_what_the_others_show(tmp_path):
    """--stop-decided reaches both sets of a round and no match, and the
    games played out are counted a round and held against the estimates."""
    class Wrong(FakeTools):
        def __call__(self, out, name, cmd, *rest, **kw):
            rc = super().__call__(out, name, cmd, *rest, **kw)
            if cmd[0] == slp.PLAYER:
                for i, p in enumerate(sorted(Path(_flag(cmd, "--outdir")).glob("game_*.json"))):
                    p.write_text(json.dumps({"side_a": 1, "outcome_a": "loss", "decided": {
                        "estimate": 0.95, "played_out": i < 2}}), encoding="utf-8")
            return rc
    fake = Wrong()
    loop = _loop(tmp_path, fake, "--max-rounds", "1", "--stop-decided", "0.9", "--play-out", "0.25",
                 "--stop-after", "2000")
    assert loop.run() == 0
    by_name = dict(fake.calls)
    for name in ("self", "past"):
        cmd = by_name[f"round 1 games ({name})"]
        assert (_flag(cmd, "--stop-decided"), _flag(cmd, "--play-out")) == ("0.9", "0.25")
        assert _flag(cmd, "--stop-after") == "2000"
    assert not {"--stop-decided", "--stop-after"} & set(by_name["match at step 0"])
    assert loop.progress()[0]["decided"] == {"ended": GAMES - 4, "played_out": 4, "wrong": 4}
    assert "surer than they are right" in (loop.out / "warnings.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("ends, rc", [((4, 0), 4), ((0, 4), 4), ((4, 7), 7), ((3, 0), 3)])
def test_sets_at_once_end_with_the_first_end_that_is_not_a_plays_own(tmp_path, monkeypatch, ends, rc):
    """The program plays its sets side by side: each waits for the other to
    have begun."""
    player = tmp_path / "player.py"
    player.write_text("import sys, time, pathlib\n"
                      "me, other, rc = sys.argv[1:]\n"
                      "pathlib.Path(me).write_text('')\n"
                      "end = time.time() + 60\n"
                      "while not pathlib.Path(other).exists() and time.time() < end:\n"
                      "    time.sleep(0.02)\n"
                      "sys.exit(int(rc) if pathlib.Path(other).exists() else 99)\n", encoding="utf-8")
    monkeypatch.setattr(slp, "PLAYER", str(player))
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    assert slp.main([a, b, str(ends[0]), slp.AND, b, a, str(ends[1])]) == rc


class AtOnce(FakeTools):
    """Plays sets at once as the program does, the set in the folder `short`
    three games short."""

    def __init__(self, short, **kw):
        super().__init__(**kw)
        self.short = short

    def __call__(self, out, name, cmd, *rest, **kw):
        if cmd[0] != slp.AT_ONCE:
            return super().__call__(out, name, cmd, *rest, **kw)
        self.calls.append((name, list(cmd)))
        at = cmd.index(slp.AND)
        for one in (cmd[1:at], cmd[at + 1:]):
            super().__call__(out, name, [slp.PLAYER, *one], *rest, **kw)
            self.calls.pop()
            folder = Path(_flag(one, "--outdir"))
            for p in sorted(folder.glob("game_*.json"))[:3] if folder.name == self.short else []:
                p.unlink()
        return 1


class TimedOut(FakeTools):
    """The first `plays` plays of its self-play set have their first `n`
    games killed past their time, as run_elo_batch records them: a result
    file and no record. `held` is how many results each play found."""

    def __init__(self, n, plays=2, **kw):
        super().__init__(**kw)
        self.n, self.plays, self.held = n, plays, []

    def __call__(self, out, name, cmd, *rest, **kw):
        ours = cmd[0] == "tools/run_elo_batch.py" and "(self)" in name
        folder = Path(cmd[cmd.index("--outdir") + 1]) if ours else None
        if ours:
            self.held.append(len(list(folder.glob("game_*.json"))))
        rc = super().__call__(out, name, cmd, *rest, **kw)
        if ours and len(self.held) <= self.plays:
            for p in sorted(folder.glob("game_*.json"))[:self.n]:
                p.write_text(json.dumps({"outcome_a": slp.TIMED_OUT, "timeout_min": slp.GAME_TIMEOUT_MIN}),
                             encoding="utf-8")
        return rc


def test_a_game_killed_past_its_time_is_a_missing_game(tmp_path):
    """The play kills a game past its own limit (`play_limits`), not
    run_elo_batch's 20 minutes. Such a game leaves no record for the pass,
    so it counts as missing: up to LOST_MAX the set is accepted and says
    so. Past it, though every slot was played (status 4), the killed games
    are played again once, their results deleted before; still past it, the
    run ends."""
    for name in ("few", "many", "once"):
        (tmp_path / name).mkdir()
    fake = TimedOut(slp.LOST_MAX)
    loop = _loop(tmp_path / "few", fake, "--max-rounds", "1")
    assert loop.run() == 0
    own = dict(fake.calls)["round 1 games (self)"]
    budget, limit = slp.play_limits(loop.a.play_cut_min)
    assert (_flag(own, "--per-game-timeout-min"), _flag(own, "--time-budget-min")) == (f"{limit:g}", str(budget))
    assert (f"round 1 games (self): accepted with {slp.LOST_MAX} of {GAMES - PAST} games missing"
            in (loop.out / "runner.log").read_text(encoding="utf-8"))

    fake = TimedOut(slp.LOST_MAX + 1)
    with pytest.raises(sl.RunFailed, match=f"{slp.LOST_MAX + 1} of {GAMES - PAST} games missing"):
        _loop(tmp_path / "many", fake, "--max-rounds", "1").run()
    assert [n for n, _ in fake.calls if "games" in n] == ["round 1 games (self)", "round 1 games (self) again"]

    fake = TimedOut(slp.LOST_MAX + 1, plays=1)
    assert _loop(tmp_path / "once", fake, "--max-rounds", "1").run() == 0
    assert fake.held == [0, GAMES - PAST - slp.LOST_MAX - 1]

    d = tmp_path / "count"
    d.mkdir()
    for name, text in (("game_a.json", "{}"), ("game_b.json", json.dumps({"outcome_a": "win"})),
                       ("game_c.json", json.dumps({"outcome_a": slp.TIMED_OUT})), ("game_d.json", '{"outc'),
                       ("failed_e.json", "{}")):
        (d / name).write_text(text, encoding="utf-8")
    assert slp.count_results(d) == 2


def test_a_killed_games_result_that_is_held_open_stays_a_missing_game(tmp_path, monkeypatch):
    """Windows refuses to delete a file another program has open. The other
    killed games are played again, and the count decides."""
    unlink, refused = Path.unlink, []

    def held(path, missing_ok=False):
        if path.name.startswith("game_x_") and path.name.endswith(".json") and refused in ([], [path]):
            refused[:] = [path]
            raise PermissionError(13, "The process cannot access the file", str(path))
        unlink(path, missing_ok=missing_ok)
    monkeypatch.setattr(Path, "unlink", held)
    fake = TimedOut(slp.LOST_MAX + 1, plays=1)
    loop = _loop(tmp_path, fake, "--max-rounds", "1")
    assert loop.run() == 0
    assert refused and fake.held == [0, GAMES - PAST - slp.LOST_MAX]
    assert (f"({slp.LOST_MAX + 1} killed past their time, 1 of them held open by another program and left out)"
            in (loop.out / "runner.log").read_text(encoding="utf-8"))


def test_a_games_time_limit_sits_within_the_plays_budget(tmp_path):
    """At the default cut (45 min) the play's budget is 35 min, and a
    game's limit is that budget, not GAME_TIMEOUT_MIN, which could never
    fire there: a hung game ends before the cut, its set one game short.
    At the larger shape's cut (120 min, step 7) the limit is
    GAME_TIMEOUT_MIN and the command is the one played before
    (`--per-game-timeout-min 60`, `--time-budget-min 110.0`). A cut that
    leaves no budget is refused."""
    assert sl.parse_args(["--out", "o", "--start", "s.pt", "--lr", "1e-5"]).play_cut_min == 45.0
    assert slp.play_limits(45.0) == (45.0 - slp.PLAY_DRAIN_MIN, 45.0 - slp.PLAY_DRAIN_MIN)
    assert slp.play_limits(45.0)[1] < slp.GAME_TIMEOUT_MIN
    assert slp.play_limits(120.0) == (110.0, float(slp.GAME_TIMEOUT_MIN)) and slp.GAME_TIMEOUT_MIN == 60
    fake = FakeTools()
    loop = _loop(tmp_path, fake, "--max-rounds", "1", "--play-cut-min", "120")
    assert loop.run() == 0
    line = " ".join(dict(fake.calls)["round 1 games (past)"])
    assert "--per-game-timeout-min 60 --seed-base" in line and line.endswith("--time-budget-min 110.0")
    for cut in ("10", "5"):
        with pytest.raises(SystemExit):
            sl.parse_args(["--out", "o", "--start", "s.pt", "--lr", "1e-5", "--play-cut-min", cut])
