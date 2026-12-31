"""The critic (tools/critic.py): what it reads of a stored game, the returns it
learns from, and its teaching."""
from __future__ import annotations

import dataclasses
import functools
import json
import os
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
    """Two games of a turn-form network with a winner each, the network's checkpoint, and both as a critic reads them; and one
    whose play drew more moves beside those it made."""
    from helpers.pg_games import played_turn_games
    from test_moves_beside import beside_games
    from test_pg_game_pass import with_results
    from tools.critic import open_game
    played = played_turn_games()
    records, _ = with_results(played.records, dict(zip(sorted(played.records), ("win", "loss"))), played.root / "with_winners")
    ck = torch.load(played.checkpoint, map_location="cpu", weights_only=True)
    paths = sorted(records.values())
    return SimpleNamespace(played=played, ck=ck, paths=paths, games=[open_game(p, ck) for p in paths],
                           beside=open_game(min(beside_games().records.values()), ck))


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


def test_a_turn_that_is_over_is_read_with_nothing_left_for_its_units_to_do():
    from tools.critic import open_view
    from tools.pg_positions import read_record, replayed
    s = _suite()
    types, factions = s.ck["unit_type_to_id"], s.ck["faction_to_id"]
    rec, moved, stayed = read_record(s.paths[0]), 0, 0
    for _, cs in replayed(rec, decisions_of(rec)):
        side, before = cs.to_state().global_info.current_side, cs.state_key()
        spent = cs.fork()
        for u in spent.core.units_export():
            if u["side"] == side:
                stays = u["current_moves"] == u["max_moves"]
                moved, stayed = moved + (0 < u["current_moves"] < u["max_moves"]), stayed + stays
                spent.core.update_unit(u["id"], {"has_attacked": True, "current_moves": 0})
        raw, want = open_view(cs, types, factions, 3, over=True), open_view(spent, types, factions, 3)
        assert cs.state_key() == before
        for field in dataclasses.fields(raw):
            np.testing.assert_array_equal(getattr(raw, field.name), getattr(want, field.name), err_msg=field.name)
    assert moved > 0 and stayed > 0


def test_a_games_turns_hold_each_decision_once_and_know_whose_they_are():
    from tools.pg_positions import read_record
    s = _suite()
    for path, game in zip(s.paths, s.games):
        rec = read_record(path)
        decisions = decisions_of(rec)
        assert game.side_of.tolist() == [d.side for d in decisions]
        assert sum(len(x) for x in game.lines) == len(decisions) + len(game.turns) - 1 and len(game.turns) > 2
        assert [t.decisions - len(x) for t, x in zip(game.turns, game.lines)] == [0] * (len(game.turns) - 1) + [1]
        assert game.stopped == game.turns[-1].decisions - 1                     # and the board that it stopped on
        assert game.z == (1.0 if rec["winner"] == 1 else -1.0)
        assert game.logged.tolist() == pytest.approx([d.v if d.side == 1 else -d.v for d in decisions])


def test_what_a_turn_says_of_a_decision_is_said_before_and_right_after_it():
    """Two decisions, then one, then two of the turn that the game ends in, by a
    leader's death or not; and of four moves drawn beside: at the first decision
    a fight, twice, one of them the game's end, and a move; at the third the one
    played; at the last another that ends the game."""
    from tools.critic import Drawn, OpenGame
    drawn = Drawn(at=np.array([0, 0, 2, 4]), boards=np.array([2, 1, 0, 1]), won=np.array([-1.0, 0.0, 0.0, 1.0]),
                  read=np.array([[1, 0], [2, 1]]))
    for stopped, end in ((-1, 1.0), (2, 0.9)):
        game = OpenGame(name="g", turns=[], lines=[np.array([0, 3, 4]), np.arange(2), np.arange(2)], made=[], drawn=drawn, stopped=stopped,
                        sides=[1, 2, 1], z=1.0, logged=np.zeros(5))
        (before, after), ended, beside = game.told([np.array([0.1, -0.4, 0.8, 0.2, 0.3]), np.array([0.4, 0.5]), np.array([0.6, 0.7, 0.9])])
        assert before.tolist() == pytest.approx([0.1, 0.2, 0.4, 0.6, 0.7])
        assert after.tolist() == pytest.approx([0.2, 0.3, 0.5, 0.7, 1.0])
        assert ended.tolist() == pytest.approx([0.3, 0.3, 0.5, end, end])
        assert beside.tolist() == pytest.approx([(-1.0 - 0.4) / 2, 0.8, 0.5, 1.0])


def test_a_players_moves_are_the_same_ones_in_the_open_view():
    """The same unit, type, hex and weapon, though the numbers may differ; and nothing stands at the readings of the turns' ends."""
    from tools.critic import open_game, open_view
    from tools.pg_positions import action_is_legal, read_record, replayed
    from tools.preencode_sequences import ENCODING
    from wesnoth_ai.server_priors import CompactActions, compact_action
    s, renumbered, kinds = _suite(), 0, set()

    def meant(action, view):
        return compact_action(CompactActions(*(np.array([x]) for x in action), prior=np.ones(1)), 0, view)

    how = {"type_to_id": s.ck["unit_type_to_id"], "faction_to_id": s.ck["faction_to_id"], "unit_row_version": 3}
    for path, plain in zip(s.paths, s.games):
        rec, game = read_record(path), open_game(path, s.ck, moves=True)
        decisions = decisions_of(rec)
        assert [len(m) for m in game.made] == [len(x) for x in game.lines] and not any(m for turn in plain.made for m in turn)
        assert all(turn[-1] is None for turn in game.made[:-1]) and all(r.core_masks is None for t in game.turns for r in t.raws)
        made = [m for turn in game.made for m in turn[:len(turn) - (turn is not game.made[-1])]]
        assert len(made) == len(decisions)
        for i, cs in replayed(rec, decisions):
            masks, action = made[i]
            view = open_view(cs, how["type_to_id"], how["faction_to_id"], 3)
            assert action_is_legal(masks, action)
            assert meant(action, view) == meant(decisions[i].action, cs.encode_raw(**how, **ENCODING))
            renumbered, kinds = renumbered + (action != decisions[i].action), kinds | {action[1]}
    assert renumbered > 0 and kinds == {0, 1, 2, 3}


def test_a_critic_that_learns_the_players_moves_reads_and_weighs_them_where_they_were_made():
    """The value's part is as without them; the moves' is the sum of each one's -log p, read by itself in its turn; it learns both."""
    from tools.critic import open_game
    s, weight = _suite(), 0.3
    games = [open_game(p, s.ck, moves=True) for p in s.paths]
    plain, critic = _critic(rows=6000), _critic(rows=6000, moves=weight)

    def grads(of):
        out = {n: p.grad.clone() for m in (of.model, of.encoder) for n, p in m.named_parameters() if p.grad is not None}
        of.opt.zero_grad(set_to_none=True)
        return out

    said, alone = plain.walk(games, teach=True)
    value = grads(plain)
    estimates, sums = critic.walk(games, teach=True)
    both = grads(critic)
    assert all(np.allclose(a, b, atol=1e-5) for x, y in zip(said, estimates) for a, b in zip(x, y))
    assert sums["ce"] == pytest.approx(alone["ce"], rel=1e-5) and (alone["moves"], alone["moves_ce"]) == (0, 0.0)
    assert sums["moves"] == sum(g.decisions for g in games)
    missed = 0.0
    for game in games:
        for turn, line, made in zip(game.turns, game.lines, game.made):
            for at, m in zip(line, made):
                if m is not None:
                    missed = missed + critic.logits([turn], [m if i == at else None for i in range(turn.decisions)])[1]
    assert sums["moves_ce"] == pytest.approx(missed.item(), rel=1e-5)
    (missed * weight).backward()
    moves = grads(critic)
    largest = max(float(g.abs().max()) for g in both.values())
    for name, g in both.items():
        want = sum(x[name] for x in (value, moves) if name in x)
        np.testing.assert_allclose(g.numpy(), want.numpy(), atol=2e-5 * largest, err_msg=name)
    assert any(n.startswith("target_q_proj") and float(g.abs().max()) > 0 for n, g in both.items())
    assert plain.walk(games)[1]["moves"] == critic.walk(games)[1]["moves"] == 0                   # only what is taught is foretold
    learner = _critic(lr=1e-3, moves=weight)
    first, second = (learner.teach(games)[1] for _ in range(2))
    assert second["moves_ce"] < first["moves_ce"] and second["ce"] < first["ce"]


def _returns(v: np.ndarray, z: float, lam: float) -> np.ndarray:
    """The lambda-returns of one game, straight from their definition."""
    out, onward, later = np.empty(len(v)), z, z
    for i in reversed(range(len(v))):
        onward = (1 - lam) * later + lam * onward
        out[i], later = onward, v[i]
    return out


@pytest.mark.parametrize("lam", [0.0, 0.7, 1.0])
def test_a_walk_reads_each_turn_by_itself_and_learns_from_the_later_estimates(lam):
    critic, games = _critic(lam=lam, rows=6000), [*_suite().games, _suite().beside]
    estimates, sums = critic.walk(games, teach=True)
    got = {n: p.grad.clone() for n, p in critic.model.named_parameters() if p.grad is not None}
    assert "value_head.0.weight" in got and any(n.startswith("turn_age_embed") for n in got)
    critic.opt.zero_grad(set_to_none=True)

    total, ce, se, readings, beside = 0.0, 0.0, 0.0, 0, 0
    for game, said in zip(games, estimates):
        logits = torch.cat([critic.logits([t])[0] for t in game.turns])
        sign = torch.tensor([1.0 if side == 1 else -1.0 for side, t in zip(game.sides, game.turns) for _ in range(t.decisions)])
        alone = (torch.softmax(logits, 1) * critic.atoms).sum(1) * sign
        starts = np.cumsum([0, *(t.decisions for t in game.turns)])
        np.testing.assert_allclose(np.concatenate(said), alone.detach().numpy(), atol=1e-5)
        on = torch.from_numpy(np.concatenate([a + x for a, x in zip(starts, game.lines)]))     # the moves drawn beside teach nothing
        target = torch.from_numpy(_returns(alone[on].detach().numpy().astype(np.float64), game.z, lam)).float()
        loss = result_cross_entropy(logits[on], target * sign[on])
        total = total + loss.sum()
        ce, se = ce + loss.sum().item(), se + ((game.told(said)[0][0] - game.z) ** 2).sum()
        readings, beside = readings + len(on), beside + len(alone) - len(on)
    assert sums == {"decisions": sum(g.decisions for g in games), "readings": readings, "beside": beside,
                    "ce": pytest.approx(ce, rel=1e-5), "se": pytest.approx(se, rel=1e-5), "moves": 0, "moves_ce": 0.0}
    assert beside > 0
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
    assert all((a == b).all() for g, h in zip(here, second) for a, b in zip(g, h)) and row == after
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
        same = [np.allclose(np.stack([f["critic"], f["after"]])[:, f["game"] == i], g.told(v)[0], atol=1e-5)
                for i, (g, v) in enumerate(zip(s.games, untaught))]
        assert sum(same) == 1                               # the first game of the first sweep; the other was read a step later
        assert (f["side"] == np.concatenate([[d.side for d in decisions_of(_record(p))] for p in s.paths])).all()
    main([*args, f"one={folder}", f"read:two={folder}"])
    rows = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [(r["name"], r["steps"], r["taught"]) for r in rows] == [("one", 4, True), ("two", 4, False)]
    main([*args, "--moves", "0.5", f"one={folder}", f"three={folder}"])                          # and the players' moves from here on
    last = json.loads((tmp_path / "log.jsonl").read_text().splitlines()[-1])
    assert last["steps"] == 8 and 0 < last["moves_ce"] < 20 and not any("moves_ce" in r for r in rows)
    assert torch.load(tmp_path / "critic.pt", weights_only=True)["critic"]["moves"] == 0.5


def test_a_critic_whose_estimates_cannot_be_written_has_not_learned_from_the_games(tmp_path, monkeypatch):
    from tools.critic import main
    s = _suite()
    args = ["--start", str(s.played.checkpoint), "--out", str(tmp_path), "--device", "cpu", "--workers", "0", f"one={s.paths[0].parent}"]

    def full(*_a, **_k):
        raise OSError("no room on the disk")
    with monkeypatch.context() as m:
        m.setattr("tools.critic.np.savez", full)
        with pytest.raises(OSError):
            main(args)
    assert not list(tmp_path.glob("*.pt"))                  # so the next start reads them as if for the first time
    main(args)
    assert (tmp_path / "one.npz").exists() and (tmp_path / "critic.pt").exists()


def test_a_critic_may_go_on_with_another_distance_for_the_hexes_it_reads_again(tmp_path):
    from tools.critic import main, open_game
    s = _suite()
    main(["--start", str(s.played.checkpoint), "--out", str(tmp_path), "--device", "cpu", "--workers", "0", "--near", "2",
          "--games", "1", f"one={s.paths[0].parent}"])
    ck = torch.load(tmp_path / "critic.pt", weights_only=True)
    assert (s.ck["turn_form"], ck["turn_form"]) == (1, 2)
    farther = open_game(s.paths[0], ck)
    assert sum(t.rows for t in farther.turns) > sum(t.rows for t in s.games[0].turns)
    assert [t.decisions for t in farther.turns] == [t.decisions for t in s.games[0].turns]


def test_the_pass_weighs_a_games_decisions_by_the_critics_word(tmp_path):
    """A decision weighs what the critic said after it less what it said before,
    and so for the later ones of both sides, each lam times less; side 2's with
    the sign turned, and in a game against another network by the estimates as
    they are for the better player."""
    from tools.critic import estimates_in, go_over
    from tools.pg_game_pass import GamePass, GamePassConfig
    from tools.pg_positions import RECORD_SUFFIX, result_path
    from wesnoth_ai.pg_loss import own_turns, with_edge
    s = _suite()
    go_over(_critic(), [s.paths[0].parent], tmp_path / "games.npz", teach=False)
    said = estimates_in(tmp_path / "games.npz")
    assert {n: v.shape for n, v in said.items()} == {g.name: (2, g.decisions) for g in s.games}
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
        decisions = decisions_of(_record(records[side.file]))
        mine = [i for i, d in enumerate(decisions) if d.side == side.side]
        before, after = (said[side.file].astype(float) * (1 if side.side == 1 else -1)).tolist()
        assert after[-1] == run.z[side]
        if side.file in run.edges:
            turn = dict(zip(mine, own_turns(mine)))
            for i in range(len(decisions)):                 # the side's own turn that is on, or was the last
                turn.setdefault(i, turn.get(i - 1, 0))
                before[i], after[i] = with_edge([before[i], after[i]], [turn[i]] * 2, run.edges[side.file])
        want = [sum(0.6 ** (j - i) * (after[j] - before[j]) for j in range(i, len(decisions))) for i in mine]
        weights = run._weights(side, [SimpleNamespace(index=i, v=99.0, beside=None) for i in mine])
        assert weights == pytest.approx(want, abs=1e-5)
        assert {type(w) for w in weights} == {float}        # the step loads grad.pt with weights_only, which no numpy number passes


def test_a_pass_started_early_does_what_any_does(tmp_path, monkeypatch):
    """It has dealt its groups and asked for the first ones' games when it comes to wait for its turn; the critic's
    file is there after that."""
    from tools import pg_game_pass
    from tools.critic import go_over
    from tools.early import EARLY
    from tools.pg_positions import RECORD_SUFFIX, PositionLoader
    s, file, asked, waited = _suite(), tmp_path / "games.npz", [], []
    records = {p.name.removesuffix(RECORD_SUFFIX): p for p in s.paths}
    config = pg_game_pass.GamePassConfig(lam=0.6, streams=1, critic_estimates=str(file))

    def the_critic_ends():
        if EARLY in os.environ:
            waited.append(list(asked))
            go_over(_critic(), [s.paths[0].parent], file, teach=False)
            monkeypatch.delenv(EARLY)

    monkeypatch.setattr(pg_game_pass, "wait_for_turn", the_critic_ends)
    prefetch = PositionLoader.prefetch
    monkeypatch.setattr(PositionLoader, "prefetch", lambda self, games: (asked.extend(games := list(games)), prefetch(self, games)))
    monkeypatch.setenv(EARLY, "1")
    early = pg_game_pass.GamePass(s.played.checkpoint, records, CPU, config)
    assert waited == [sorted({g.file for group in early.groups[:2] for g in group})]
    results = [run.run() for run in (early, pg_game_pass.GamePass(s.played.checkpoint, records, CPU, config))]
    assert len(waited) == 1 and results[0]["weight"]["critic"]
    assert all(torch.equal(results[0]["total"][n], results[1]["total"][n]) for n in results[0]["total"])


def _record(path):
    from tools.pg_positions import read_record
    return read_record(path)
