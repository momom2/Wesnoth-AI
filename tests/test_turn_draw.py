"""A pass that learns from a weighted draw of the turns (tools/turn_draw.py): on
average over the draws its gradient is the whole one, the memories' part too."""
from __future__ import annotations

import itertools
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai import game_core as gc  # noqa: E402

pytestmark = pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")
CPU = torch.device("cpu")
ALIKE = dict(lam=0.95, both_estimates=True, streams=8, played_memories=True)


@pytest.fixture(scope="module")
def games(tmp_path_factory):
    from helpers.pg_games import played_turn_games
    from test_pg_game_pass import with_results
    played = played_turn_games(2)
    records, _ = with_results(played.records, dict(zip(sorted(played.records), ("win", "loss"))),
                              tmp_path_factory.mktemp("turn_draw") / "games")
    return played, records


def _pass(games, records=None, **config):
    from tools.pg_game_pass import GamePass, GamePassConfig
    return GamePass(games[0].checkpoint, records or games[1], CPU, GamePassConfig(**{**ALIKE, **config}))


def test_the_chances_take_the_share_asked_and_the_larger_lessons_first():
    from tools.turn_draw import LEAST, chances
    rng = np.random.default_rng(1)
    size, cost = np.exp(2 * rng.normal(size=500)), rng.uniform(500, 4000, size=500)
    for share in (0.2, 0.5, 0.9):
        p = chances(size, cost, share)
        assert (p * cost).sum() == pytest.approx(share * cost.sum(), rel=1e-6) and LEAST <= p.min() and p.max() <= 1
        inside = (p > LEAST) & (p < 1)
        ratio = p[inside] / (size[inside] / np.sqrt(cost[inside]))
        assert np.ptp(ratio) < 1e-9 * ratio.max()
    assert np.all(chances(size, cost, LEAST / 2) == pytest.approx(LEAST))              # no less than its least chance
    assert np.all(chances(np.zeros(5), np.ones(5), 0.5) == pytest.approx(0.5))         # no lesson anywhere: all alike


def test_the_turns_of_a_log_are_the_games(games):
    from tools.turn_draw import side_logs, turns_in
    made = _pass(games)
    for g, log in side_logs(games[1]).items():
        rows = made.loader.side(g.file, g.side)
        assert log.place.tolist() == [p.index for p in rows] and log.v.tolist() == [p.v for p in rows]
        assert [t.stop - t.start for t in turns_in(log.place)] == [len(list(x)) for _, x in
                                                                   itertools.groupby(rows, key=lambda p: p.turn)]


def _walked(made, group, times):
    """The gradient of a walk back over the turns that count, summed over the group."""
    from tools.memory_log import read_memories
    rows, weights, _ = made._rows_of(group)
    kept = [read_memories(made.records[g.file].parent, g.file, g.side, (len({p.turn for p in r}), 64, made.model.d_model))
            for g, r in zip(group, rows)]
    made.turns.walk_back(rows, weights, [made.z[g] for g in group], kept, 1.0, times)
    out = torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad.clone()).flatten() for _, p in made.named])
    for _, p in made.named:
        p.grad = None
    return out


def test_over_every_draw_the_mean_gradient_is_the_whole_one(games):
    """Every way to draw a side's turns, weighed by its chance: exactly the
    gradient of all of them, though no draw's memories reach past a turn that
    was not drawn."""
    from wesnoth_ai.param_groups import group_of
    made = _pass(games)
    (group,) = made.groups
    turns = [len({p.turn for p in made.loader.side(g.file, g.side)}) for g in group]
    whole = _walked(made, group, None)
    chance = np.array([0.5, 0.25, 0.8])[:max(turns)]
    mean, apart = torch.zeros_like(whole, dtype=torch.float64), 0.0
    for drawn in itertools.product((0, 1), repeat=len(chance)):
        drawn = np.array(drawn)
        odds = float(np.where(drawn, chance, 1 - chance).prod())
        one = _walked(made, group, [(drawn / chance)[:n] for n in turns])
        mean += odds * one.double()
        apart = max(apart, float((one - whole).norm()))
    assert max(turns) == 3 and apart > 0.5 * float(whole.norm())
    assert float((mean - whole.double()).norm()) < 1e-5 * float(whole.norm())
    # The memories' part is in it: only a later turn's loss reaches what writes them.
    writes = np.repeat([group_of(n) == "memory_write" for n, _ in made.named], [p.numel() for _, p in made.named])
    assert float(whole[torch.from_numpy(writes)].norm()) > 0


def test_the_pass_learns_from_its_draw_and_draws_alike_each_time(games, monkeypatch):
    import tools.pg_game_pass as pgp
    from test_pg_game_pass import _flat
    from tools.turn_draw import LEAST
    whole = _pass(games).run()
    names = whole["names"]
    first, again = _pass(games, turn_share=0.5), _pass(games, turn_share=0.5)
    a, b = first.run(), again.run()
    assert all(np.array_equal(first.times[g], again.times[g]) for g in first.sides)
    assert torch.equal(_flat(a["total"], names), _flat(b["total"], names))
    drawn, of = a["draw"]["turns"]
    assert 0 < drawn < of and a["draw"]["decisions"] == [a["decisions"], whole["decisions"]]
    assert 1.0 <= a["draw"]["most"] <= 1.0 / LEAST and a["game_sides"] == whole["game_sides"] == 4
    assert a["weight"]["mean_square"] == pytest.approx(whole["weight"]["mean_square"]) and whole["draw"] is None
    (group,) = first.groups
    want = -_walked(first, group, [first.times[g] for g in group]) / 4
    assert torch.allclose(_flat(a["total"], [n for n, _ in first.named]), want, rtol=1e-5, atol=1e-8)
    # A draw in which every turn counts once is the pass over every turn.
    monkeypatch.setattr(pgp, "draw_turns", lambda logs, weights, share, seed: {})
    assert torch.equal(_flat(_pass(games, turn_share=0.5).run()["total"], names), _flat(whole["total"], names))


def test_a_side_without_the_plays_memories_is_taken_whole(games, tmp_path):
    from tools.memory_log import memory_path
    from wesnoth_ai.sequence_streams import GameSide
    folder = tmp_path / "games"
    shutil.copytree(next(iter(games[1].values())).parent, folder)
    mine = {g: folder / p.name for g, p in games[1].items()}
    game = min(mine)
    memory_path(folder, game, 2).unlink()
    made = _pass(games, mine, turn_share=0.3)
    assert np.all(made.times[GameSide(game, 2)] == 1.0) and [GameSide(game, 2)] in made.groups
    assert made.run()["finite"]
    with pytest.raises(ValueError, match="memories the play kept"):
        _pass(games, played_memories=False, turn_share=0.5)


def test_the_command_tells_of_its_draw(games, tmp_path):
    from tools.pg_game_pass import main
    grad = tmp_path / "grad.pt"
    common = ["--checkpoint", str(games[0].checkpoint), "--games", str(next(iter(games[1].values())).parent),
              "--out", str(grad), "--device", "cpu", "--turn-share", "0.4"]
    with pytest.raises(SystemExit):
        main(common)
    assert main([*common, "--played-memories"]) == 0
    told = json.loads(grad.with_suffix(".json").read_text(encoding="utf-8"))
    assert told["draw"]["share"] == 0.4 and told["decisions"] == told["draw"]["decisions"][0]


def test_the_turns_are_drawn_by_the_lesson_that_is_taught(games, tmp_path, monkeypatch):
    import tools.pg_game_pass as pgp
    from tools.pg_positions import decisions_of, read_record
    from tools.turn_draw import turns_in
    read = {g: np.linspace(-0.9, 0.9, len(decisions_of(read_record(p)))).astype(np.float32) for g, p in games[1].items()}
    np.savez(tmp_path / "critic.npz", **read, critic_step=np.array(3))
    asked = {}

    def draw(logs, weights, share, seed):
        asked.update(weights)
        return {g: np.arange(len(turns_in(logs[g].place))) * 2.0 for g in weights}             # 0, 2, 4 times
    monkeypatch.setattr(pgp, "draw_turns", draw)
    made = _pass(games, turn_share=0.5, critic_estimates=str(tmp_path / "critic.npz"))
    square = 0.0
    for side in made.sides:
        rows = made.loader.side(side.file, side.side)
        taught = made._weights(side, rows)
        assert asked[side] == pytest.approx(taught, abs=1e-12) and np.abs(taught).max() > 0.01
        spans = turns_in(np.array([p.index for p in rows]))
        square += sum((2.0 * k * w) ** 2 for k, t in enumerate(spans) for w in taught[t])
    assert made.draw["square"] == pytest.approx(square, rel=1e-9)
