"""The critic (tools/critic.py): what it reads of a stored game, the returns it
learns from, and its teaching."""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai import game_core as gc  # noqa: E402
from wesnoth_ai.pg_loss import result_cross_entropy  # noqa: E402
from wesnoth_ai.pg_records import decisions_of  # noqa: E402

pytestmark = pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")
CPU = torch.device("cpu")


@functools.lru_cache(maxsize=None)
def _suite():
    """Two games of a turn-form network with a winner each, the network's checkpoint, and both as a critic reads them."""
    from helpers.pg_games import played_turn_games
    from test_pg_game_pass import with_results
    from tools.critic import open_game
    played = played_turn_games()
    records, _ = with_results(played.records, dict(zip(sorted(played.records), ("win", "loss"))), played.root / "with_winners")
    ck = torch.load(played.checkpoint, map_location="cpu", weights_only=True)
    paths = sorted(records.values())
    return SimpleNamespace(played=played, ck=ck, paths=paths, games=[open_game(p, ck) for p in paths])


def _critic(**config):
    from tools.critic import Critic, CriticConfig
    return Critic(_suite().ck, CPU, CriticConfig(**{"step_games": 2, **config}))


def test_an_open_view_shows_every_unit_and_the_other_faction_and_leaves_the_game_alone():
    from tools.critic import open_view
    from tools.pg_positions import read_record, replayed
    from tools.preencode_sequences import ENCODING
    s = _suite()
    types, factions = s.ck["unit_type_to_id"], s.ck["faction_to_id"]
    hidden = 0
    for path in s.paths:
        rec = read_record(path)
        for _, cs in replayed(rec, decisions_of(rec)):
            before, state = cs.state_key(), cs.to_state()
            raw = open_view(cs, types, factions, 3)
            fogged = cs.encode_raw(type_to_id=types, faction_to_id=factions, unit_row_version=3, **ENCODING)
            assert cs.state_key() == before and bool(cs.core.globals_export()["fog_on"])
            side = state.global_info.current_side
            on_board = sorted((u.position.x, u.position.y, u.side == side) for u in state.map.units)
            assert sorted(zip(raw.unit_xs, raw.unit_ys, raw.unit_is_ours == 1.0)) == on_board
            their = state.sides[2 - side].faction
            assert raw.their_faction_probs[factions[their]] == 1.0 == raw.their_faction_probs.sum()
            assert raw.sight_type_ids is None or len(raw.sight_type_ids) == 0
            hidden += len(on_board) - len(fogged.unit_xs)
    assert hidden > 0                                       # the player did not see them all


def test_a_games_turns_hold_each_decision_once_and_know_whose_they_are():
    from tools.pg_positions import read_record
    s = _suite()
    for path, game in zip(s.paths, s.games):
        rec = read_record(path)
        decisions = decisions_of(rec)
        assert [side for side, t in zip(game.sides, game.turns) for _ in range(t.decisions)] == [d.side for d in decisions]
        assert game.z == (1.0 if rec["winner"] == 1 else -1.0)
        assert game.logged.tolist() == pytest.approx([d.v if d.side == 1 else -d.v for d in decisions])


def _returns(v: np.ndarray, z: float, lam: float) -> np.ndarray:
    """The lambda-returns of one game, straight from their definition."""
    out, onward, later = np.empty(len(v)), z, z
    for i in reversed(range(len(v))):
        onward = (1 - lam) * later + lam * onward
        out[i], later = onward, v[i]
    return out


@pytest.mark.parametrize("lam", [0.0, 0.7, 1.0])
def test_a_walk_reads_each_turn_by_itself_and_learns_from_the_later_estimates(lam):
    critic, games = _critic(lam=lam, rows=6000), _suite().games
    estimates, sums = critic.walk(games, teach=True)
    got = {n: p.grad.clone() for n, p in critic.model.named_parameters() if p.grad is not None}
    assert "value_head.0.weight" in got and any(n.startswith("turn_age_embed") for n in got)
    critic.opt.zero_grad(set_to_none=True)

    total, ce, se = 0.0, 0.0, 0.0
    for game, v in zip(games, estimates):
        logits = torch.cat([critic.logits([t]) for t in game.turns])
        sign = torch.tensor([1.0 if side == 1 else -1.0 for side, t in zip(game.sides, game.turns) for _ in range(t.decisions)])
        alone = (torch.softmax(logits, 1) * critic.atoms).sum(1) * sign
        np.testing.assert_allclose(v, alone.detach().numpy(), atol=1e-5)
        target = torch.from_numpy(_returns(alone.detach().numpy().astype(np.float64), game.z, lam)).float()
        loss = result_cross_entropy(logits, target * sign)
        total = total + loss.sum()
        ce, se = ce + loss.sum().item(), se + ((alone - game.z) ** 2).sum().item()
    assert sums == {"decisions": sum(g.decisions for g in games), "ce": pytest.approx(ce, rel=1e-5), "se": pytest.approx(se, rel=1e-5)}
    total.backward()
    want = {name: p.grad for name, p in critic.model.named_parameters() if p.grad is not None}
    assert want.keys() == got.keys()
    largest = max(float(g.abs().max()) for g in want.values())
    for name, g in want.items():
        np.testing.assert_allclose(got[name].numpy(), g.numpy(), atol=2e-5 * largest, err_msg=name)


def test_a_critic_taken_up_goes_on_as_if_it_had_not_stopped(tmp_path):
    games = _suite().games
    whole = _critic(lr=1e-3)
    first, before = whole.teach(games)
    whole.save(tmp_path)
    second, after = whole.teach(games)
    assert after["ce"] < before["ce"]                       # it learns
    from tools.critic import Critic
    again = Critic(torch.load(tmp_path / "critic.pt", weights_only=True), CPU, whole.config)
    again.take_up(torch.load(tmp_path / "state.pt", weights_only=True))
    here, row = again.teach(games)
    assert all((a == b).all() for a, b in zip(here, second)) and row == after
    assert all(torch.equal(a, b) for a, b in zip(again.params, whole.params))


def test_the_program_reads_before_it_learns_and_leaves_a_finished_folder_alone(tmp_path):
    from tools.critic import main
    s = _suite()
    folder = s.paths[0].parent
    args = ["--start", str(s.played.checkpoint), "--out", str(tmp_path), "--device", "cpu", "--workers", "0", "--lr", "1e-3",
            "--step-games", "1", "--sweeps", "2"]
    main([*args, f"one={folder}"])
    untaught, _ = _critic().walk(s.games)
    rows = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [(r["name"], r["games"], r["steps"], r["taught"]) for r in rows] == [("one", 2, 4, True)]
    with np.load(tmp_path / "one.npz") as f:
        assert list(f["names"]) == [g.name for g in s.games]
        same = [np.allclose(f["critic"][f["game"] == i], v, atol=1e-5) for i, v in enumerate(untaught)]
        assert sum(same) == 1                               # the first game of the first sweep; the other was read a step later
        assert (f["side"] == np.concatenate([[d.side for d in decisions_of(_record(p))] for p in s.paths])).all()
    main([*args, f"one={folder}", f"read:two={folder}"])
    rows = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [(r["name"], r["steps"], r["taught"]) for r in rows] == [("one", 4, True), ("two", 4, False)]


def test_the_pass_weighs_a_games_decisions_by_the_critics_word(tmp_path):
    """Each side's weights are the lambda-weights of the critic's estimates at
    its decisions, side 2's with the sign turned, and in a game against another
    network of those as they are for the better player."""
    from tools.critic import estimates_in, go_over
    from tools.pg_game_pass import GamePass, GamePassConfig
    from tools.pg_positions import RECORD_SUFFIX, result_path
    from wesnoth_ai.pg_loss import lambda_weights, own_turns, with_edge
    s = _suite()
    go_over(_critic(), [s.paths[0].parent], tmp_path / "games.npz", teach=False)
    said = estimates_in(tmp_path / "games.npz")
    assert {n: len(v) for n, v in said.items()} == {g.name: g.decisions for g in s.games}
    records = {p.name.removesuffix(RECORD_SUFFIX): p for p in s.paths}
    other = result_path(s.paths[1])
    before = other.read_text(encoding="utf-8")
    try:
        other.write_text(json.dumps({**json.loads(before), "checkpoint_sha256_b": "0" * 64}), encoding="utf-8")
        run = GamePass(s.played.checkpoint, records, CPU,
                       GamePassConfig(lam=0.6, opponent_edge=True, critic_estimates=str(tmp_path / "games.npz")))
        run.loader.close()
    finally:
        other.write_text(before, encoding="utf-8")
    assert len(run.sides) == 3 and len(run.edges) == 1 and abs(next(iter(run.edges.values()))) > 0.01
    for side in run.sides:
        rows = [SimpleNamespace(index=i, v=99.0) for i, d in enumerate(decisions_of(_record(records[side.file]))) if d.side == side.side]
        v = [(1 if side.side == 1 else -1) * float(said[side.file][p.index]) for p in rows]
        if side.file in run.edges:
            v = with_edge(v, own_turns([p.index for p in rows]), run.edges[side.file])
        assert run._weights(side, rows) == pytest.approx(lambda_weights(v, run.z[side], 0.6))


def _record(path):
    from tools.pg_positions import read_record
    return read_record(path)
