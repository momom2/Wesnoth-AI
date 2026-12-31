"""Moves drawn beside the one played, and weighed with it: the play logs them
(tools/decision_log.py), the simulator says where each leads
(`WesnothSim.led_to`) and on which board the turn then ends
(tools/finished_turns.py), the critic reads those boards (tools/critic.py), and
the pass weighs each move against the one played (`pg_loss.weights_beside`)."""
from __future__ import annotations

import dataclasses
import functools
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai import game_core as gc  # noqa: E402
from wesnoth_ai.pg_records import decisions_of  # noqa: E402
from wesnoth_ai.server_priors import KIND_ATTACK, KIND_END_TURN, KIND_MOVE, KIND_RECRUIT  # noqa: E402

pytestmark = pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")
CPU = torch.device("cpu")
MORE = 4


@functools.lru_cache(maxsize=None)
def beside_games():
    """The turn-form network's two games (tests/helpers/pg_games.py) played again with `MORE` moves drawn at each decision,
    and the same with a winner each."""
    from helpers.pg_games import played_turn_games, selfplay_games
    from test_pg_game_pass import with_results
    played = played_turn_games()
    drawn = selfplay_games(played.checkpoint, played.root / "beside", [(1, 13), (1, 52)], {52: (0, 2)},
                           extra=("--log-beside", str(MORE)))
    records, z = with_results(drawn, dict(zip(sorted(drawn), ("win", "loss"))), played.root / "beside_won")
    ck = torch.load(played.checkpoint, map_location="cpu", weights_only=True)
    return SimpleNamespace(played=played, drawn=drawn, records=records, z=z, ck=ck,
                           how={"types": ck["unit_type_to_id"], "factions": ck["faction_to_id"],
                                "unit_row_version": int(ck["unit_row_version"])})


def _read(path):
    from tools.pg_positions import read_record
    return read_record(path)


# ---- the play --------------------------------------------------------------------------------------------------
def test_the_draws_change_no_game_and_stand_beside_each_decision():
    s = beside_games()
    alone = found = 0
    for name, path in s.drawn.items():
        with_them, without = _read(path), _read(s.played.records[name])
        assert with_them["commands"] == without["commands"]
        assert [{k: v for k, v in d.items() if k != "beside"} for d in with_them["decisions"]] == without["decisions"]
        for d in decisions_of(with_them):
            assert sum(b[4] for b in d.beside) == (MORE if d.beside else 0)
            assert len({b[:4] for b in d.beside}) == len(d.beside) and d.beside != ((*d.action, MORE),)
            alone, found = alone + (not d.beside), found + any(b[:4] == d.action for b in d.beside)
        assert all(d.beside is None for d in decisions_of(without))
        assert [d.to_dict()["beside"] for d in decisions_of(with_them)] == [d["beside"] for d in with_them["decisions"]]
    assert alone > 0 and found > 0


def test_the_draws_follow_the_law_and_say_nothing_where_all_are_the_move_played():
    from tools.decision_log import drawn_beside
    law = np.array([0.5, 0.0, 0.3, 0.1])                    # its mass is not 1: the server's priors are float32
    actor, kind, target, weapon = np.array([[3, 3, 5, 9], [KIND_MOVE, KIND_ATTACK, KIND_MOVE, KIND_END_TURN], [7, 8, 2, -1],
                                            [-1, 0, -1, -1]])
    rng, times = np.random.default_rng(1), 90_000
    rows = drawn_beside(actor, kind, target, weapon, law, 0, times, rng)
    assert [tuple(r[:4]) for r in rows] == [(3, KIND_MOVE, 7, -1), (5, KIND_MOVE, 2, -1), (9, KIND_END_TURN, -1, -1)]
    np.testing.assert_allclose([r[4] / times for r in rows], law[[0, 2, 3]] / 0.9, atol=0.01)
    sure = np.array([0.0, 0.0, 1.0, 0.0])
    assert drawn_beside(actor, kind, target, weapon, sure, 2, 5, rng) == []
    assert drawn_beside(actor, kind, target, weapon, sure, 0, 5, rng) == [[5, KIND_MOVE, 2, -1, 5]]


# ---- the simulator -----------------------------------------------------------------------------------------------
def _stepped(cs, scenario_id, order, salt):
    """The simulator after the order as a game takes it, its dice those of `salt`."""
    from tools.wesnoth_sim import WesnothSim
    sim = WesnothSim.on_core(cs.fork(), scenario_id)
    sim._seed_salt = salt
    sim.step(order)
    return sim


def test_an_order_leads_where_the_game_would_have_gone():
    """Every move drawn at the decisions of the two games: the same board as after a whole step, the simulator asked left as it
    was, and the orders read from the player's view the same as with its masks."""
    from tools.preencode_sequences import ENCODING
    from tools.pg_positions import replayed
    from tools.wesnoth_sim import WesnothSim
    from wesnoth_ai.server_priors import CompactActions, compact_action
    s, kinds = beside_games(), Counter()
    for path in s.records.values():
        rec = _read(path)
        decisions = decisions_of(rec)
        for i, cs in replayed(rec, decisions):
            rows = np.array([b for b in decisions[i].beside if b[1] != KIND_END_TURN], dtype=np.int32).reshape(-1, 5)
            drawn, before = CompactActions(*rows.T), cs.state_key()
            plain, masked = (cs.encode_raw(type_to_id=s.how["types"], faction_to_id=s.how["factions"], masks=masks,
                                           unit_row_version=s.how["unit_row_version"], **ENCODING) for masks in (False, True))
            sim = WesnothSim.on_core(cs.fork(), rec["scenario_id"])
            for j, (_, kind, *_) in enumerate(rows):
                order = compact_action(drawn, j, plain)
                assert order == compact_action(drawn, j, masked)
                core, winner = sim.led_to(order, f"{i} {j}")
                whole = _stepped(cs, rec["scenario_id"], order, f"{i} {j}")
                assert core.state_key() == whole.core.state_key() and (winner is not None) == whole.done
                assert sim.core.state_key() == before
                kinds[kind] += 1
    assert min(kinds[k] for k in (KIND_ATTACK, KIND_MOVE, KIND_RECRUIT)) > 0


def _duel(hp=(30, 30)):
    """Two leaders side by side, side 1 to move; and its attack on the other."""
    from helpers.parity_games import core_of, record, unit_id_at
    from wesnoth_ai.classes import Position
    cs = core_of(record([("Spearman", 1, 3, 3, True), ("Spearman", 2, 3, 4, True)], fog=False))
    for y, h in zip((3, 4), hp):
        cs.core.update_unit(unit_id_at(cs, 3, y), {"current_hp": h})
    return cs, {"type": "attack", "start_hex": Position(3, 3), "target_hex": Position(3, 4), "attack_index": 0}


def test_a_fight_that_kills_a_leader_says_who_won():
    from tools.wesnoth_sim import WesnothSim
    cs, order = _duel(hp=(1, 1))
    sim, ends = WesnothSim.on_core(cs.fork(), ""), Counter()
    for k in range(40):
        core, winner = sim.led_to(order, str(k))
        whole = _stepped(cs, "", order, str(k))
        assert core.state_key() == whole.core.state_key() and winner == (whole.winner if whole.done else None)
        ends[winner] += 1
    assert ends[1] > ends[2] > 0 and ends[None] >= 0


def test_a_recruit_onto_a_unit_it_does_not_see_leaves_the_simulator_as_it_was():
    """The board that the order leads to knows of the hex; the one it was asked of does not, nor the orders after it."""
    from test_recruit_rejection import _castle_sim, _u
    from wesnoth_ai.classes import Position
    for castles, placed in ((((1, 2), (3, 2)), (1, 2)), (((3, 2),), None)):          # it goes elsewhere; no room: refused
        sim = _castle_sim(castles=castles, units=[_u("hidden_enemy", 2, 3, 2)]).fork()
        order = {"type": "recruit", "unit_type": "Spearman", "target_hex": Position(3, 2)}
        before = sim.core.state_key()
        for salt in ("a", "a", "b"):
            core, winner = sim.led_to(order, salt)
            assert winner is None and sim.core.state_key() == before and not sim.recruit_rejections
            assert core.state_key() == _stepped(sim.core, sim.scenario_id, order, salt).core.state_key() != before
            assert (placed is None) == (len(core.core.units_export()) == len(sim.core.core.units_export()))


# ---- the critic --------------------------------------------------------------------------------------------------
def _same_rows(a, b):
    for field in dataclasses.fields(a):
        np.testing.assert_array_equal(getattr(a, field.name), getattr(b, field.name), err_msg=field.name)


def test_the_critic_reads_the_board_that_the_turn_leaves_with_each_drawn_move(monkeypatch):
    """As the other side finds it, behind the one that it did find; one board a move, a fight one for each time it was drawn but
    where it has the dice of an order of the turn's; none for the move played, nor where the end of the turn was. The game's own
    readings are those of the game without draws."""
    from tools.critic import open_game, open_view, side_turns
    from tools.finished_turns import exchanged, handed_on, order_of
    from tools.pg_positions import replayed
    s, kinds = beside_games(), Counter()
    monkeypatch.setattr("tools.critic.whole_turn", lambda raws, near: SimpleNamespace(raws=raws, decisions=len(raws)))
    for name, path in s.records.items():
        rec = _read(path)
        decisions, game = decisions_of(rec), open_game(path, s.ck)
        plain = open_game(s.played.records[name], s.ck)
        assert game.decisions == plain.decisions and game.side_of.tolist() == plain.side_of.tolist()
        assert [len(x) for x in game.lines] == [t.decisions - (i == len(plain.turns) - 1) for i, t in enumerate(plain.turns)]
        for turn, line, alone in zip(game.turns, game.lines, plain.turns):
            assert line[0] == 0
            for a, b in zip(line, alone.raws):
                _same_rows(turn.raws[a], b)
        _same_rows(game.turns[-1].raws[game.stopped], plain.turns[-1].raws[-1])
        starts, found = np.cumsum([0, *(t.decisions for t in game.turns)]), {}
        for at, move in game.drawn.read.tolist():
            turn = int(np.searchsorted(starts, at, side="right")) - 1
            found.setdefault(move, []).append((turn, game.turns[turn].raws[at - starts[turn]]))
        first = np.cumsum([0, *(len(d.beside) for d in decisions)])
        assert game.drawn.at.tolist() == [i for i, d in enumerate(decisions) for _ in d.beside] and not game.drawn.won.any()
        assert game.drawn.boards.tolist() == [len(found.get(m, ())) for m in range(first[-1])]
        last, orders, held, turn = {t[-1] for t in side_turns(decisions)}, [], [], 0
        for i, cs in replayed(rec, decisions):
            d = decisions[i]
            held.append((i, len(orders), cs.fork()))
            if not d.refused:
                orders.append(order_of(cs.core, rec["commands"][d.cmd], d.side))
            for m, b in enumerate(d.beside):
                kinds[b[1], b[:4] == d.action] += 1
                assert (first[i] + m in found) == (d.kind != KIND_END_TURN and b[:4] != d.action)
            if i not in last:
                continue
            ends = turn == len(game.turns) - 1
            for j, begun, board in held:
                want = {}
                if decisions[j].beside and decisions[j].kind != KIND_END_TURN:
                    for m, core, _ in exchanged(board, orders[begun:], rec["scenario_id"], decisions[j], f"{name} {j}", s.how):
                        view = open_view(core, over=True, **s.how) if ends else open_view(handed_on(core, d.side), **s.how)
                        want.setdefault(first[j] + m, []).append(view)
                for m, boards in want.items():
                    assert [t for t, _ in found[m]] == [turn + (not ends)] * len(boards)
                    for (_, x), y in zip(found[m], boards):
                        _same_rows(x, y)
            orders, held, turn = [], [], turn + 1
    assert {(KIND_ATTACK, False), (KIND_MOVE, False), (KIND_MOVE, True), (KIND_RECRUIT, False), (KIND_END_TURN, False)} <= set(kinds)


# ---- the pass ----------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def judged(tmp_path_factory):
    """What a critic says of the games, of the moves not played too, in the file it leaves."""
    from tools.critic import Critic, CriticConfig, go_over
    s, out = beside_games(), tmp_path_factory.mktemp("judged") / "games.npz"
    row = go_over(Critic(s.ck, CPU, CriticConfig(step_games=2)), [next(iter(s.records.values())).parent], out, teach=False)
    assert row["moves_beside"] > row["games"] and row["boards_beside"] > 0
    return out


def _weights(judged, records, edges):
    """For the turn walk's own reference: each decision's moves with their weights, straight from the definition: the policy
    gradient by two draws, the move played and another, by the boards that the turn ends on, the mean over the others drawn. Of the
    pairs that hold the turn's end only those where it was the one drawn count, twice."""
    from tools.critic import beside_in
    from wesnoth_ai.pg_loss import own_turns, with_edge
    beside = beside_in(judged)

    def weigh(game, side, rows):
        sign, decisions = (1.0 if side == 1 else -1.0), decisions_of(_read(records[game]))
        at, others, ended = beside[game]
        others, ended = others.astype(float) * sign, ended.astype(float) * sign
        if game in edges:
            mine = [i for i, d in enumerate(decisions) if d.side == side]
            turn = np.array(own_turns(mine))[np.maximum(np.searchsorted(mine, np.arange(len(decisions)), side="right") - 1, 0)]
            ended, others = np.array(with_edge(ended, turn, edges[game])), np.array(with_edge(others, turn[at], edges[game]))
        out = []
        for p in rows:
            i, by = p.index, []
            draws = [(b[:4], q) for b, q in zip(decisions[i].beside, others[at == i]) for _ in range(b[4])]
            for a, q in draws:
                count = 1.0 if KIND_END_TURN not in (p.action[1], a[1]) else 0.0 if p.action[1] == KIND_END_TURN else 2.0
                half = count * (ended[i] - q) / 2 / len(draws)
                by += [(p.action, half), (a, -half)]
            out.append(by or [(p.action, 0.0)])
        return out
    return weigh


def test_the_pass_weighs_each_drawn_move_against_the_one_played(judged):
    from test_pg_game_pass import _flat
    from test_turn_walk import _pass, _reference
    s = beside_games()
    settings = dict(lam=0.6, critic_estimates=str(judged))
    whole = _pass(s.played, s.records, streams=8, group_decisions=10 ** 6, **settings)
    names = whole["names"]
    want = _flat(_reference(s.played, s.records, s.z, _weights(judged, s.records, {})), names)
    got = _flat(whole["total"], names)
    near = dict(rtol=2e-4, atol=2e-6 * float(want.abs().max()))
    assert want.norm() > 0 and torch.allclose(got, want, **near)
    assert whole["replay"]["max_abs"] < 1e-3                # still the played moves' own log probabilities
    # Every turn in a forward of its own: some hold several moves a decision, some do not.
    split = _pass(s.played, s.records, rows=1, streams=8, recompute=True, **settings)
    assert torch.allclose(_flat(split["total"], names), got, **near)


def test_the_gain_of_the_turn_as_it_was_played_falls_out():
    """Pairs of a law's draws, one played and one drawn, where the turn as it was played reads better than any other by a gain of
    its own: what they tell on average is the policy gradient, nothing for moves that are equally good."""
    from wesnoth_ai.pg_loss import weights_beside
    law, gain = np.array([0.6, 0.3, 0.1]), 0.07
    for good in (np.zeros(3), np.array([0.0, 0.2, -0.1])):
        told = np.zeros(3)
        for played in range(3):
            for other in range(3):
                own = good[played] + gain
                w = weights_beside(own, [own if other == played else good[other]], [1], [False])
                np.add.at(told, [played, other], law[played] * law[other] * np.array(w))
        np.testing.assert_allclose(told, law * (good - law @ good), atol=1e-12)


def test_a_decisions_weights_sum_to_nought_and_know_the_opponent(judged, tmp_path):
    """In the game against another network the drawn moves too are read as they are for the better player."""
    from tools.pg_game_pass import GamePass, GamePassConfig
    from tools.pg_positions import result_path
    s = beside_games()
    records, game = dict(s.records), sorted(s.records)[1]
    folder = tmp_path / "against"
    folder.mkdir()
    for path in (records[game], result_path(records[game])):
        (folder / path.name).write_bytes(path.read_bytes())
    records[game] = folder / records[game].name
    result = result_path(records[game])
    result.write_text(json.dumps({**json.loads(result.read_text(encoding="utf-8")), "checkpoint_sha256_b": "0" * 64}), encoding="utf-8")
    run = GamePass(s.played.checkpoint, records, CPU, GamePassConfig(lam=0.6, opponent_edge=True, critic_estimates=str(judged)))
    assert list(run.edges) == [game] and abs(run.edges[game]) > 0.01
    weigh, several = _weights(judged, records, run.edges), 0
    for side in run.sides:
        rows = run.loader.side(side.file, side.side)
        for p, w, by_hand in zip(rows, run._weights(side, rows), weigh(side.file, side.side, rows)):
            want = {a: 0.0 for a, _ in by_hand}
            for a, x in by_hand:
                want[a] += x
            if not p.beside:
                assert w == 0.0
                continue
            got = Counter()
            for a, x in zip((p.action, *(b[:4] for b in p.beside)), w):
                got[a] += x
            assert got == pytest.approx(want, abs=1e-6) and sum(w) == pytest.approx(0.0, abs=1e-12)
            assert {type(x) for x in w} == {float}          # the step loads grad.pt with weights_only
            several += 1
    run.loader.close()
    assert several > 0
    with np.load(judged) as f:
        cut = {k: f[k] for k in f.files}
    cut["beside_at"] = cut["beside_at"] + 1                 # of another log
    np.savez(tmp_path / "cut.npz", **cut)
    broken = GamePass(s.played.checkpoint, records, CPU, GamePassConfig(lam=0.6, critic_estimates=str(tmp_path / "cut.npz")))
    with pytest.raises(ValueError, match="drawn beside decision"):
        for side in broken.sides:
            broken._weights(side, broken.loader.side(side.file, side.side))
    broken.loader.close()


def test_the_three_programs_hand_the_drawn_moves_on(tmp_path):
    from tools.critic import main as critic
    from tools.pg_adam_step import main as step
    from tools.pg_game_pass import main as learn
    s = beside_games()
    folder, net, grad = next(iter(s.records.values())).parent, str(s.played.checkpoint), tmp_path / "grad.pt"
    assert critic(["--start", net, "--out", str(tmp_path / "critic"), "--device", "cpu", "--workers", "0", f"games={folder}"]) == 0
    said = ["--critic-estimates", str(tmp_path / "critic" / "games.npz"), "--lam", "0", "--natural-kl", "0.01"]
    assert learn(["--checkpoint", net, "--games", str(folder), "--out", str(grad), "--device", "cpu", *said]) == 0
    told = json.loads(grad.with_suffix(".json").read_text(encoding="utf-8"))
    assert told["weight"]["critic"] and told["weight"]["mean_square"] > 0
    assert step(["--checkpoint", net, "--grad", str(grad), "--out", str(tmp_path / "pi.pt"), "--state-out", str(tmp_path / "adam.pt"),
                 "--lr", "1e-3"]) == 0
