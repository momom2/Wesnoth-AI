"""Moves drawn beside the one played, and weighed with it: the play logs them
(tools/decision_log.py), the simulator says where each leads
(`WesnothSim.led_to`), the critic reads those boards (tools/critic.py) and
completes its words on them (tools/completed_words.py), and the pass weighs
every move of a decision against the mean of them all
(`pg_loss.weights_beside`)."""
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


def test_the_critic_reads_what_each_drawn_move_leads_to_right_behind_its_decision(monkeypatch):
    """One board a move, a fight one for each time it was drawn, no two of them with the same dice, and none for the move played
    but a fight; the game's own readings are those of the game without draws."""
    from tools.critic import boards_beside, open_game, open_view
    from tools.pg_positions import replayed
    s, kinds, unlike = beside_games(), Counter(), 0
    monkeypatch.setattr("tools.critic.whole_turn", lambda raws, near: SimpleNamespace(raws=raws, decisions=len(raws)))
    for name, path in s.records.items():
        rec = _read(path)
        decisions, game = decisions_of(rec), open_game(path, s.ck)
        plain = open_game(s.played.records[name], s.ck)
        assert game.decisions == plain.decisions and game.side_of.tolist() == plain.side_of.tolist()
        assert [len(x) for x in game.lines] == [t.decisions for t in plain.turns]
        for turn, line, alone in zip(game.turns, game.lines, plain.turns):
            for a, b in zip(line, alone.raws):
                _same_rows(turn.raws[a], b)
        raws, places = [r for t in game.turns for r in t.raws], dict(game.drawn.read.tolist())
        own = np.concatenate([a + x for a, x in zip(np.cumsum([0, *(t.decisions for t in game.turns)]), game.lines)])
        own = own[np.cumsum([1] * game.decisions) - 1 + np.repeat(np.arange(len(game.turns)), [
            len(x) - (i < len(game.turns) - 1) for i, x in enumerate(game.lines)])]              # each decision's own reading
        move = 0
        for i, cs in replayed(rec, decisions):
            before, boards = cs.state_key(), list(boards_beside(cs, rec["scenario_id"], decisions[i], f"{name} {i}", s.how)
                                                  if decisions[i].beside else ())
            assert cs.state_key() == before
            behind = [k for k in range(own[i] + 1, own[i] + 1 + len(boards))]
            assert [places[k] - move for k in behind] == [m for m, _ in boards]
            for k, (_, board) in zip(behind, boards):
                _same_rows(raws[k], board)
            count = Counter(m for m, _ in boards)
            for m, b in enumerate(decisions[i].beside):
                here = b[:4] == decisions[i].action
                assert game.drawn.at[move + m] == i
                assert game.drawn.boards[move + m] == count[m] == (b[4] if b[1] == KIND_ATTACK else int(not here))
                kinds[b[1], here] += 1
                if b[1] == KIND_END_TURN and not here:
                    _same_rows(next(x for at, x in boards if at == m), open_view(cs, over=True, **s.how))
                if b[1] == KIND_ATTACK and b[4] > 1:
                    unlike += len({x.unit_feats.tobytes() for at, x in boards if at == m}) > 1
            move += len(decisions[i].beside)
        assert move == len(game.drawn.at) and not game.drawn.won.any()
    assert {(KIND_ATTACK, False), (KIND_MOVE, False), (KIND_MOVE, True), (KIND_RECRUIT, False), (KIND_END_TURN, False)} <= set(kinds)
    assert unlike > 0


def test_a_drawn_fight_that_ends_the_game_counts_as_its_result():
    from helpers.parity_games import FACTION_IDS, vocab_of
    from tools.critic import boards_beside
    from tools.preencode_sequences import ENCODING
    cs, _ = _duel(hp=(1, 1))
    how = {"types": vocab_of(["Spearman"]), "factions": FACTION_IDS, "unit_row_version": 3}
    seen = cs.encode_raw(type_to_id=how["types"], faction_to_id=FACTION_IDS, unit_row_version=3, **ENCODING)
    actor, target = ([(p.x, p.y) for p in at].index(xy) for at, xy in ((seen.unit_positions, (3, 3)), (seen.hex_positions, (3, 4))))
    fight = (actor, KIND_ATTACK, target, 0)
    boards = list(boards_beside(cs, "", SimpleNamespace(action=fight, beside=((*fight, 40),)), "g", how))
    said = Counter(b for _, b in boards if isinstance(b, float))
    assert [m for m, _ in boards] == [0] * 40 and set(said) == {1.0, -1.0} and said[1.0] > said[-1.0]


# ---- the pass ----------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def judged(tmp_path_factory):
    """What a critic says of the games, of the moves not played too, in the file it leaves."""
    from tools.critic import Critic, CriticConfig, go_over
    s, out = beside_games(), tmp_path_factory.mktemp("judged") / "games.npz"
    row = go_over(Critic(s.ck, CPU, CriticConfig(step_games=2)), [next(iter(s.records.values())).parent], out, teach=False)
    assert row["moves_beside"] > row["games"] and row["boards_beside"] > 0
    return out


def test_the_words_of_a_games_moves_are_completed_by_what_its_own_turns_added(judged):
    """The nine numbers from the file's plain words, by hand: a move's word above its decision's mean, the same over its unit, both
    by kind, and the kind itself; told from what the word on each move played still changed by before its turn was over."""
    from tools.critic import side_turns
    s, rows, change, after, beside = beside_games(), [], [], [], []
    with np.load(judged) as f:
        said = {k: f[k] for k in f.files}
    for g, name in enumerate(said["names"]):
        rec, own, more = _read(s.records[str(name)]), said["game"] == g, said["beside_game"] == g
        decisions, word = decisions_of(rec), said["after"][own].astype(float)
        others, at = said["beside"][more].astype(float), said["beside_at"][more]
        for t in side_turns(decisions):
            stopped = t[-1] == len(decisions) - 1 and rec["ended_by"] != "leader_killed"
            for i in t:
                sign = 1.0 if decisions[i].side == 1 else -1.0
                draws = [(*decisions[i].action[:2], sign * word[i])]
                draws += [(b[0], b[1], sign * q) for b, q in zip(decisions[i].beside, others[at == i]) for _ in range(b[4])]
                mean = sum(q for *_, q in draws) / len(draws)
                told = []
                for actor, kind, q in draws:
                    mine = [x for a, k, x in draws if (k == kind == KIND_RECRUIT) or (k == kind == KIND_END_TURN) or
                            (a == actor and {k, kind} <= {KIND_ATTACK, KIND_MOVE})]
                    unit = -sum(x - mean for x in mine) / len(draws)
                    told.append([(q - mean) * (kind == k) for k in (KIND_ATTACK, KIND_MOVE, KIND_RECRUIT)]
                                + [unit * (kind == k) for k in (KIND_ATTACK, KIND_MOVE, KIND_RECRUIT)]
                                + [float(kind == k) for k in (KIND_ATTACK, KIND_RECRUIT, KIND_END_TURN)])
                told = np.array(told) - np.mean(told, axis=0)
                if len(draws) > 1 and not stopped:
                    rows.append(told[0])
                    change.append(sign * (word[t[-1]] - word[i]))
                after.append((sign, draws[0][2], told[0]))
                places = np.cumsum([1, *(b[4] for b in decisions[i].beside)])
                beside += [(sign, draws[k][2], told[k]) for k in places[:-1]]
    numbers = np.linalg.lstsq(np.array(rows), np.array(change), rcond=None)[0]
    assert len(rows) > 30 and np.abs(numbers[:6]).max() > 0.1
    for what, moves in (("after_done", after), ("beside_done", beside)):
        want = [sign * np.clip(q + told @ numbers, -1, 1) for sign, q, told in moves]
        np.testing.assert_allclose(said[what], want, atol=1e-5)
    assert np.abs(said["after_done"] - said["after"]).max() > 1e-3


def _weights(judged, records, edges):
    """For the turn walk's own reference: each decision's moves with their weights, straight from the definition: every one of
    the 1 + M draws against the mean of them all, over M."""
    from tools.critic import beside_in
    from wesnoth_ai.pg_loss import own_turns, with_edge
    beside = beside_in(judged)

    def weigh(game, side, rows):
        sign, decisions = (1.0 if side == 1 else -1.0), decisions_of(_read(records[game]))
        at, others, played = beside[game]
        others, played = others.astype(float) * sign, played.astype(float) * sign
        if game in edges:
            mine = [i for i, d in enumerate(decisions) if d.side == side]
            turn = np.array(own_turns(mine))[np.maximum(np.searchsorted(mine, np.arange(len(decisions)), side="right") - 1, 0)]
            played, others = np.array(with_edge(played, turn, edges[game])), np.array(with_edge(others, turn[at], edges[game]))
        out = []
        for p in rows:
            i = p.index
            draws = [(p.action, played[i])] + [(b[:4], q) for b, q in zip(decisions[i].beside, others[at == i]) for _ in range(b[4])]
            mean = sum(q for _, q in draws) / len(draws)
            out.append([(a, (q - mean) / max(len(draws) - 1, 1)) for a, q in draws])
        return out
    return weigh


def test_the_pass_weighs_every_drawn_move_against_the_mean_of_them_all(judged):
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
