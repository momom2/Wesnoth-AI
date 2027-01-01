"""The critic (tools/critic.py): what it reads of a stored game, the returns it
learns from, and its teaching."""
from __future__ import annotations

import dataclasses
import functools
import json
import os
import random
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
from wesnoth_ai.board_turn import FIGHTS, BoardTurn  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.pg_loss import result_cross_entropy  # noqa: E402
from wesnoth_ai.pg_records import decisions_of  # noqa: E402
from wesnoth_ai.server_priors import KIND_ATTACK, KIND_MOVE, KIND_RECRUIT  # noqa: E402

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


def _critic(ck=None, **config):
    from tools.critic import Critic, CriticConfig
    return Critic(ck or _suite().ck, CPU, CriticConfig(**{"step_games": 2, **config}))


def test_a_critic_has_as_many_memory_rows_as_its_checkpoint():
    from tools.critic import open_game
    s = _suite()
    few = {**s.ck, "memory_slots": 8, "model_state": {n: x[:8] if n in ("slot_memory.initial", "slot_memory.slot_embed.weight") else x
                                                      for n, x in s.ck["model_state"].items()}}
    whole, cut = _critic(), _critic(few)
    turns = open_game(s.paths[0], s.ck, beside=False).turns[:3]
    with torch.no_grad():
        all_rows = whole.logits(turns)
        whole.model.memory_slots = 8
        torch.testing.assert_close(cut.logits(turns), whole.logits(turns))
    assert not torch.allclose(cut.logits(turns), all_rows)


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
        assert sum(t.decisions for t in game.turns) == len(decisions) + len(game.turns) - 1 and len(game.turns) > 2
        assert game.z == (1.0 if rec["winner"] == 1 else -1.0)
        assert game.logged.tolist() == pytest.approx([d.v if d.side == 1 else -d.v for d in decisions])


def test_a_game_comes_from_another_process_as_it_was():
    from test_columns import same
    from test_moves_beside import beside_games
    from tools.critic import games_in_order, open_game
    from tools.pg_positions import start_processes
    s, pool = _suite(), start_processes(1)
    try:
        got = list(games_in_order([*s.paths, min(beside_games().records.values())], s.ck, pool))
        ended, = games_in_order(s.paths[:1], s.ck, pool, both_ends=True)
        again, = games_in_order(s.paths[:1], s.ck, pool, beside=False, share=0.4, throws=3)
    finally:
        pool.shutdown()
    assert [g.name for g in got] == [g.name for g in (*s.games, s.beside)]
    assert all(same(a, b) for a, b in zip(got, (*s.games, s.beside)))
    assert isinstance(ended.board, BoardTurn) and same(dataclasses.replace(ended, board=None), s.games[0])
    assert sum(len(x.of) for x in again.luck) and same(again, open_game(s.paths[0], s.ck, beside=False, share=0.4, throws=3))


def test_what_a_turn_says_of_a_decision_is_said_before_and_right_after_it():
    """Two decisions, then one, then two of the turn that the game ends in; and
    of three moves drawn beside: at the first decision the one played and
    another, at the last another."""
    from tools.critic import Drawn, OpenGame
    game = OpenGame(name="g", turns=[], lines=[np.array([0, 2, 3]), np.arange(2), np.arange(2)], sides=[1, 2, 1], z=1.0,
                    drawn=Drawn(at=np.array([0, 0, 4]), read=np.array([-1, 1, 8])), logged=np.zeros(5),
                    places=[np.arange(3), np.arange(2), np.arange(2)], spans=[3, 2, 2])
    (before, after), beside = game.told([np.array([0.1, -0.4, 0.2, 0.3]), np.array([0.4, 0.5]), np.array([0.6, 0.7, 0.8])])
    assert before.tolist() == pytest.approx([0.1, 0.2, 0.4, 0.6, 0.7])
    assert after.tolist() == pytest.approx([0.2, 0.3, 0.5, 0.7, 1.0])
    assert beside.tolist() == pytest.approx([0.2, -0.4, 0.8])
    assert game.read.tolist() == [0, 1, 2, 3, 4] and [(a.tolist(), b) for a, b in map(game.moments, (range(0, 3), range(1, 2)))] == [
        ([0, 1, 2, 3, 4, 5, 6], 7), ([0, 1], 2)]
    part = dataclasses.replace(game, lines=[np.arange(2), np.arange(1), np.arange(1)], drawn=Drawn(*np.zeros((2, 0), np.int32)),
                               places=[np.array([0, 2]), np.array([1]), np.array([1])])
    said, _ = part.told([np.array([0.1, 0.3]), np.array([0.5]), np.array([0.7])])
    assert said[0].tolist() == pytest.approx([0.1, np.nan, np.nan, np.nan, 0.7], nan_ok=True)
    assert said[1].tolist() == pytest.approx([np.nan, 0.3, 0.5, 0.7, 1.0], nan_ok=True)
    assert part.read.tolist() == [0, 4] and part.side_of.tolist() == game.side_of.tolist() == [1, 1, 2, 1, 1]
    assert [(a.tolist(), b) for a, b in map(part.moments, (range(0, 2), range(2, 3)))] == [([0, 2, 4], 6), ([1], 2)]


def test_a_turn_is_left_out_by_the_last_word_before_it_and_the_words_on_it_stand():
    from tools.critic import Drawn, OpenGame, _left_out
    nan, turns, spans = np.nan, [range(0, 2), range(2, 3), range(3, 5), range(5, 7), range(7, 9)], [3, 2, 3, 3, 2]
    #    the turns' moments: 0.1 . 0.6 | . 0.7 | . 0.4 . | . -0.2 -0.8 | -0.9 .
    said = np.array([[0.1, nan, nan, nan, 0.4, nan, -0.2, -0.9, nan], [nan, 0.6, 0.7, 0.4, nan, -0.2, -0.8, nan, 1.0]])
    kept, stand = _left_out(said, turns, spans, 0.5)
    assert kept.tolist() == [0, 3] and [x.tolist() for x in stand] == [[[4, 6], [0.7, 0.4]], [[3], [-0.9]]]
    assert _left_out(np.full((2, 9), nan), turns, spans, 0.5)[0].tolist() == [0, 1, 2, 3, 4]          # nothing is known of them
    first, words = _left_out(np.full((2, 9), -0.9), turns, spans, 0.5)
    assert first.tolist() == [0] and words[0][0].tolist() == list(range(3, 13))

    game = OpenGame(name="g", turns=[], lines=[np.arange(2), np.arange(1)], drawn=None, sides=[1, 2, 1, 2, 1], z=1.0, logged=np.zeros(9),
                    places=[np.array([0, 2]), np.array([1])], spans=spans, kept=kept, stand=stand)
    assert [(a.tolist(), b) for a, b in map(game.moments, (range(0, 2), range(0, 1), range(1, 2)))] == [
        ([0, 2, 4, 6, 9, 11], 13), ([0, 2, 4, 6], 9), ([1, 3], 5)]
    assert game.standing(range(0, 2)).tolist() == pytest.approx([nan, nan, 0.7, 0.4, nan, -0.9], nan_ok=True)
    assert game.read.tolist() == [0, 6] and [game.closes(t) for t in (0, 1)] == [True, False]
    assert game.side_of.tolist() == [1, 1, 2, 1, 1, 2, 2, 1, 1]
    (before, after), _ = dataclasses.replace(game, drawn=Drawn(*np.zeros((2, 0), np.int32))).told([np.array([0.2, 0.3]), np.array([-0.5])])
    assert before.tolist() == pytest.approx([0.2, *[nan] * 5, -0.5, nan, nan], nan_ok=True)
    assert after.tolist() == pytest.approx([nan, 0.3, nan, nan, nan, -0.5, nan, nan, 1.0], nan_ok=True)


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
def test_another_critics_words_teach_the_returns_from_a_moments_own_word_on(lam):
    """A word stands until the next one is known, and the result at the end."""
    from tools.critic import OpenGame
    nan, spans = np.nan, [3, 2, 3]
    #    the moments: 0.1 . 0.6 | . 0.7 | . -0.4 .          . not known
    said = np.array([[0.1, nan, nan, nan, -0.4, nan], [nan, 0.6, 0.7, -0.4, nan, 1.0]])
    game = OpenGame(name="g", turns=[], lines=[np.arange(3), np.arange(2)], drawn=None, sides=[1, 2, 1], z=1.0, logged=np.zeros(6),
                    places=[np.array([0, 1, 2]), np.array([1, 2])], spans=spans, kept=np.array([0, 2]))
    game.taught_by(said, lam)
    stands = [0.1, 0.1, 0.6, 0.6, 0.7, 0.7, -0.4, -0.4]

    def told(i):
        return sum((1 - lam) * lam ** (j - i) * stands[j] for j in range(i, 8)) + lam ** (8 - i) * 1.0
    first, last = game.goals
    assert first.tolist() == pytest.approx([told(0), told(2), told(2)])             # one not read takes the next word's return
    assert last.tolist() == pytest.approx([told(6), 1.0])                           # and after the last one the result


def test_a_critic_with_its_sides_own_view_reads_what_the_side_sees_and_expects(monkeypatch):
    """Where the turn begins or a fight was fought, the board as the side sees it; after a walk or a recruit, played or drawn
    beside, the one that it expects: that which came, but where the move uncovered a unit."""
    from test_moves_beside import _same_rows, beside_games
    from tools.critic import expected, known, open_game, open_view
    from tools.pg_positions import read_record, replayed
    s, hidden, walked, uncovered = beside_games(), 0, 0, 0
    how = {**s.how, "own_view": True}
    monkeypatch.setattr("tools.critic.whole_turn", lambda raws, near: SimpleNamespace(raws=raws, decisions=len(raws)))
    monkeypatch.setattr("tools.critic.with_recruits_kept", lambda turn: turn)            # which boards it reads, each one whole

    def theirs(raw):
        return Counter(zip(raw.unit_xs[raw.unit_is_ours == 0].tolist(), raw.unit_ys[raw.unit_is_ours == 0].tolist()))
    for name, path in s.records.items():
        rec, game, every = read_record(path), open_game(path, {**s.ck, "own_view": True}), open_game(path, s.ck)
        decisions, raws = decisions_of(rec), [r for t in game.turns for r in t.raws]
        assert [x.tolist() for x in game.lines] == [x.tolist() for x in every.lines] and game.spans == every.spans
        np.testing.assert_array_equal(game.drawn.read, every.drawn.read)
        reads = {(t, j): turn.raws[at] for t, (turn, line) in enumerate(zip(game.turns, game.lines)) for j, at in enumerate(line)}
        where = [(t, j) for t, n in enumerate(game._decisions_of()) for j in range(n)]
        move = 0
        for i, cs in replayed(rec, decisions):
            before, (turn, moment), one = cs.state_key(), where[i], decisions[i]
            read, sees = reads[turn, moment], open_view(cs, **how)
            hidden += len(open_view(cs, **s.how).unit_xs) - len(sees.unit_xs)
            assert sorted((u["x"], u["y"]) for u in known(cs).core.units_export()) == sorted(zip(sees.unit_xs, sees.unit_ys))
            if moment and decisions[i - 1].kind in (KIND_MOVE, KIND_RECRUIT) and not decisions[i - 1].refused:
                walked += 1
                more = theirs(sees) - theirs(read)
                uncovered += sum(more.values())
                assert not theirs(read) - theirs(sees)
                if decisions[i - 1].kind == KIND_MOVE and not more:                 # a recruit's traits are drawn anew
                    _same_rows(read, sees)
            else:
                _same_rows(read, sees)
            for m, b in enumerate(one.beside or ()):
                if b[:4] != one.action:
                    _same_rows(raws[game.drawn.read[move + m]], expected(cs, rec["scenario_id"], b[:4], f"{name} {i} {m}", how))
            move += len(one.beside or ())
            assert cs.state_key() == before
    assert hidden > 0 and walked > uncovered > 0


def test_a_game_read_in_part_shows_some_of_its_boards_as_they_were(monkeypatch):
    """Some moments of every turn, and others where it is read from the other end; each shows what the game read whole shows then."""
    from test_moves_beside import _same_rows
    from tools.critic import open_game
    s = _suite()
    monkeypatch.setattr("tools.critic.whole_turn", lambda raws, near: SimpleNamespace(raws=raws, decisions=len(raws)))
    monkeypatch.setattr("tools.critic.with_recruits_kept", lambda turn: turn)
    for path in s.paths:
        whole, part, other = (open_game(path, s.ck, beside=False, both_ends=ends, share=share)
                              for ends, share in ((False, 1.0), (False, 0.4), (True, 0.4)))
        assert part.spans == whole.spans == [t.decisions for t in whole.turns] and part.side_of.tolist() == whole.side_of.tolist()
        for turn, at, every in zip(part.turns, part.places, whole.turns, strict=True):
            assert len(at) > 0
            for raw, moment in zip(turn.raws, at, strict=True):
                _same_rows(raw, every.raws[moment])
        assert 0.2 < sum(map(len, part.places)) / sum(part.spans) < 0.6
        assert [x.tolist() for x in part.places] == [x.tolist() for x in other.places]       # the sweep says which, not the end
    with pytest.raises(ValueError, match="read whole"):
        open_game(path, s.ck, share=0.4)


def test_each_sweep_over_a_game_reads_other_moments_until_all_are_read():
    """A moment that is read twice is one that a turn without any other lends."""
    from tools.critic import _read_at, open_game
    s, spans = _suite(), [1, 2, 9, 40]
    for sweeps, share in ((3, 1 / 3), (4, 0.25)):
        each = [_read_at(spans, share, random.Random("a game"), sweep) for sweep in range(sweeps + 1)]
        for n, *places in zip(spans, *each, strict=True):
            assert all(len(x) and (np.diff(x) > 0).all() for x in places) and set(np.concatenate(places[:-1]).tolist()) == set(range(n))
            assert places[-1].tolist() == places[0].tolist()                                 # and then from the start again
            if n == 40:
                assert sum(map(len, places[:-1])) == n
    first, second = ([x.tolist() for x in open_game(s.paths[0], s.ck, beside=False, share=0.4, sweep=k).places] for k in range(2))
    assert first != second


def _returns(v: np.ndarray, z: float, lam: float, at: np.ndarray, end: int) -> np.ndarray:
    """The lambda-returns of one game, straight from their definition, at the moments `at`; its result comes at the moment `end`."""
    out, onward, later, then = np.empty(len(v)), z, z, end
    for i in reversed(range(len(v))):
        still = lam ** int(then - at[i])
        onward = (1 - still) * later + still * onward
        out[i], later, then = onward, v[i], at[i]
    return out


def _chance(game, said, lam: float) -> np.ndarray:
    """What the fights' luck makes of those returns, straight from the definition: at a reading, each later fight's luck counts
    from the last reading that does not show yet what came of it."""
    at, _ = game.moments(range(len(game.turns)))
    lucks = np.concatenate([x.told(r) for x, r in zip(game.luck, said)])
    out = np.zeros(len(at))
    for fight, luck in zip(game.fights(range(len(game.turns))), lucks, strict=True):
        since = max((a for a in at if a <= fight), default=None)
        out += [luck * lam ** int(since - a) if since is not None and a <= since else 0.0 for a in at]
    return out


def _fights(path):
    """(the decisions of a record that are fights, the record)."""
    from tools.pg_positions import read_record
    rec = read_record(path)
    return [i for i, d in enumerate(decisions_of(rec)) if d.kind == KIND_ATTACK and not d.refused], rec


def test_other_throws_of_a_fight_change_its_two_units_alone_and_weigh_as_often_as_they_came(monkeypatch):
    """Of the board that came the weight is the share of the other throws that led elsewhere, of every other board less its
    share, all of them counted: so a reader to whom all boards are alike sees no luck."""
    from tools.critic import open_game
    s, different = _suite(), 0
    monkeypatch.setattr("tools.critic.whole_turn", lambda raws, near: SimpleNamespace(raws=raws, decisions=len(raws)))
    monkeypatch.setattr("tools.critic.with_recruits_kept", lambda turn: turn)
    for path in s.paths:
        fights, rec = _fights(path)
        game, plain = (open_game(path, s.ck, beside=False, throws=n) for n in (12, 0))
        part = open_game(path, s.ck, beside=False, share=0.3, throws=12)
        assert plain.luck is None and [len(x) for x in game.lines] == [t.decisions for t in plain.turns]
        first, turn_of = np.cumsum([0, *game._decisions_of()]), np.repeat(np.arange(len(game.turns)), game._decisions_of())
        assert [int(a + m) for a, luck in zip(first, game.luck) for m in luck.at] == fights
        assert game.fights(range(len(game.turns))).tolist() == [i + turn_of[i] for i in fights]    # a turn's end is a moment too
        for t, (turn, luck, some, whole) in enumerate(zip(game.turns, game.luck, part.luck, plain.turns)):
            assert np.array_equal(luck.at, some.at) and np.array_equal(luck.weight, some.weight) and not luck.plus.any()
            for f, moment in enumerate(luck.at):
                of = luck.of == f
                assert luck.weight[of].sum() == pytest.approx(0.0, abs=1e-6) and (luck.weight[of][:-1] < 0).all()
                came = luck.read[of][-1]
                assert came == game.lines[t][moment + 1]
                shown = part.turns[t].raws[some.read[some.of == f][-1]]
                assert np.array_equal(shown.unit_feats, whole.raws[moment + 1].unit_feats)         # read for the luck where the lesson skips it
                for read in luck.read[of][:-1]:
                    was, other = whole.raws[moment], turn.raws[read]
                    gone = set(was.unit_ids) - set(other.unit_ids)
                    a, b = (dict(zip(r.unit_ids, r.unit_feats[:, 1])) for r in (was, other))        # hitpoints
                    assert len(gone) + sum(a[u] != b[u] for u in b if u in a) <= 2 and len(gone) <= 1
                    assert not np.array_equal(other.unit_feats, whole.raws[moment + 1].unit_feats)
                    different += 1
    assert different > 5


def test_the_word_after_a_fight_is_the_mean_over_its_throws():
    """A turn of two fights: three of the first one's four other throws led to two boards and one to the board that came; the
    second one ended the game for side 1, as did two of its other throws, and one lost it."""
    from tools.critic import Drawn, OpenGame, _luck
    luck = _luck([(0, 0.0, (1, -2 / 5), (2, -1 / 5), (3, 3 / 5)), (1, (4 * 1.0 - 1) / 5, (4, -1 / 5))])
    game = OpenGame(name="g", turns=[], lines=[np.array([0, 3])], sides=[1], z=1.0, drawn=Drawn(*np.zeros((2, 0), np.int32)),
                    logged=np.zeros(2), places=[np.arange(2)], spans=[2], luck=[luck])
    (before, after), _ = game.told([np.array([0.1, -0.5, 0.2, 0.6, 0.3])])
    assert before.tolist() == pytest.approx([0.1, 0.6])
    assert after.tolist() == pytest.approx([(2 * -0.5 + 0.2 + 2 * 0.6) / 5, (1 + 1 + 1 - 1 + 0.3) / 5])
    assert game.fights(range(1)).tolist() == [0, 1]


def test_a_game_that_a_fight_ends_has_its_result_for_the_board_that_came(tmp_path, monkeypatch):
    import gzip
    import tools.critic as critic
    s = _suite()
    fights, rec = _fights(s.paths[1])
    last = fights[-1]
    rec = {**rec, "decisions": rec["decisions"][:last + 1], "commands": rec["commands"][:rec["decisions"][last]["cmd"] + 1]}
    path = tmp_path / s.paths[1].name
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(json.dumps({**rec, "winner": 2}))
    throws, won = critic.other_throws, iter([0] * (len(fights) - 1) + [3])
    monkeypatch.setattr(critic, "other_throws", lambda *a: (throws(*a)[0], next(won)))
    game = critic.open_game(path, s.ck, beside=False, throws=9)
    luck = game.luck[-1]
    assert game.z == -1.0 and luck.at[-1] == game.spans[-1] - 1
    assert luck.plus[-1] == pytest.approx((9 * -1.0 - 3) / 10) and luck.weight[luck.of == len(luck.at) - 1].sum() == pytest.approx(-0.9)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(json.dumps({**rec, "winner": 0}))
    won = iter([0] * len(fights))
    assert len(critic.open_game(path, s.ck, beside=False, throws=9).luck[-1].at) == len(luck.at) - 1     # no one has won: what came is not known


def test_a_forward_is_filled_with_turns_whatever_games_they_are_of():
    """Every turn is read once, a game's next one in the same forward or before it, and a forward ends only where the next turn
    has no room left."""
    critic, games = _critic(rows=6000), [*_suite().games, _suite().beside]
    size = {(i, t): x.rows + critic.model.memory_slots for i, g in enumerate(games) for t, x in enumerate(g.turns)}
    parts = [[(i, t) for i, ts in part.items() for t in ts] for part in critic._parts(games)]
    assert sorted(x for part in parts for x in part) == sorted(size)
    assert any(len(part) > len({i for i, _ in part}) > 1 for part in parts)
    when = {x: k for k, part in enumerate(parts) for x in part}
    assert all(when[i, t + 1] <= k for (i, t), k in when.items() if (i, t + 1) in when)
    for part, following in zip(parts, parts[1:]):
        rows = sum(size[x] for x in part)
        assert rows <= 6000 < rows + max(size[x] for x in following)
    alone = _critic(rows=1)._parts(games)
    assert len(alone) == len(size)


@pytest.mark.parametrize("lam, rows, share, throws, sure", [
    (0.0, 6000, 1.0, 0, 1.0), (0.7, 6000, 1.0, 0, 1.0), (1.0, 6000, 1.0, 0, 1.0), (0.95, 1, 1.0, 0, 1.0), (0.95, 10 ** 6, 1.0, 0, 1.0),
    (0.0, 6000, 0.4, 0, 1.0), (0.9, 1, 0.4, 0, 1.0), (0.9, 6000, 0.4, 0, 1.0), (0.9, 6000, 1.0, 3, 1.0), (0.8, 1, 0.3, 3, 1.0),
    (0.8, 6000, 0.3, 3, 1.0), (1.0, 10 ** 6, 0.2, 2, 1.0), (0.9, 1, 0.4, 0, 0.6), (0.9, 6000, 0.4, 3, 0.8), (1.0, 10 ** 6, 0.4, 0, 0.4)])
def test_a_walk_reads_each_turn_by_itself_and_learns_from_the_later_estimates(lam, rows, share, throws, sure):
    from tools.critic import open_game
    s, critic, rng = _suite(), _critic(lam=lam, rows=rows), np.random.default_rng(5)
    games = [*s.games, s.beside] if share == 1 and not throws else [
        open_game(p, s.ck, beside=False, share=share, throws=throws, sure=sure, said=None if sure == 1 else np.where(
            rng.random((2, g.decisions)) < 0.5, rng.uniform(-1, 1, (2, g.decisions)), np.nan)) for p, g in zip(s.paths, s.games)]
    assert any(len(g.turns) < len(g.spans) for g in games) == any(x.size for g in games for x in g.stand) == (sure < 1)
    #                                                                 the small network's words hardly change at a fight:
    for x in (x for g in games if throws for x in g.luck):
        x.plus, x.weight = (rng.normal(0.0, 0.2, len(y)).astype(np.float32) for y in (x.plus, x.weight))
    estimates, sums = critic.walk(games, teach=True)
    got = {n: p.grad.clone() for n, p in critic.model.named_parameters() if p.grad is not None}
    assert "value_head.0.weight" in got and any(n.startswith("turn_age_embed") for n in got)
    critic.opt.zero_grad(set_to_none=True)

    total, ce, se, readings, beside, lucks = 0.0, 0.0, 0.0, 0, 0, []
    for game, said in zip(games, estimates):
        logits = torch.cat([critic.logits([t])[0] for t in game.turns])
        sign = torch.tensor([1.0 if game.sides[k] == 1 else -1.0 for k, t in zip(game.kept, game.turns) for _ in range(t.decisions)])
        alone = (torch.softmax(logits, 1) * critic.atoms).sum(1) * sign
        starts = np.cumsum([0, *(t.decisions for t in game.turns)])
        np.testing.assert_allclose(np.concatenate(said), alone.detach().numpy(), atol=1e-5)
        on = torch.from_numpy(np.concatenate([a + x for a, x in zip(starts, game.lines)]))     # the moves drawn beside teach nothing
        v = game.standing(range(len(game.turns)))
        new = np.isnan(v)
        v[new] = alone[on].detach().numpy()                                                    # where turns are left out the older words stand
        target = _returns(v, game.z, lam, *game.moments(range(len(game.turns))))
        if throws:
            chance = _chance(game, said, lam)
            lucks.append(np.abs(chance).max())
            target = np.clip(target - chance, -1.0, 1.0)
        target = torch.from_numpy(target[new]).float()
        loss = result_cross_entropy(logits[on], target * sign[on])
        total = total + loss.sum()
        ce, se = ce + loss.sum().item(), se + np.nansum((game.told(said)[0][0] - game.z) ** 2)
        readings, beside = readings + len(on), beside + len(alone) - len(on)
    assert not throws or (min if sure == 1 else max)(lucks) > 0.01             # the turns left out may hold all fights of a game
    assert sums == {"decisions": sum(len(g.read) for g in games), "readings": readings, "beside": beside,
                    "ce": pytest.approx(ce, rel=1e-5), "se": pytest.approx(se, rel=1e-5)}
    assert (beside > 0) == (share == 1 or throws > 0) and (share == 1) == (sums["decisions"] == sum(len(g.logged) for g in games))
    total.backward()
    want = {name: p.grad for name, p in critic.model.named_parameters() if p.grad is not None}
    assert want.keys() == got.keys()
    largest = max(float(g.abs().max()) for g in want.values())
    for name, g in want.items():
        np.testing.assert_allclose(got[name].numpy(), g.numpy(), atol=2e-5 * largest, err_msg=name)


def _from_the_other_end(game, turn):
    """The game's turns with every row as it is on the board laid by `turn`, a turn by half a circle."""
    def one(raw):
        new = {}
        for of in ("hex", "unit", "recruit", "sight"):
            new[f"{of}_xs"], new[f"{of}_ys"] = (v % 128 for v in turn.places(getattr(raw, f"{of}_xs"), getattr(raw, f"{of}_ys")))
        for of in ("unit_feats", "recruit_feats"):
            new[of] = getattr(raw, of).copy()
            fights = new[of][:, FIGHTS]
            new[of][:, FIGHTS] = np.roll(fights, fights.shape[1] // 2, axis=1)               # three of the six directions on
        return dataclasses.replace(raw, **new)
    return dataclasses.replace(game, turns=[dataclasses.replace(t, raws=[one(r) for r in t.raws]) for t in game.turns])


@pytest.mark.parametrize("fewer", ({}, {"hexes_near": 1}))
def test_a_word_from_both_ends_is_the_mean_of_two_readings(fewer, tmp_path):
    """Two games in one walk, one of which is read from its board's other end too; and the program."""
    from tools.critic import main, open_game
    s = _suite()
    ck = {**s.ck, **fewer}
    critic, games = _critic(ck), [open_game(p, ck) for p in s.paths]
    one, two = open_game(s.paths[0], ck, both_ends=True), games[1]
    assert one.board.way == -1
    (both, as_it_lies), row = critic.walk([one, two])
    (a, b), _ = critic.walk(games)
    (c,), _ = critic.walk([_from_the_other_end(games[0], one.board)])
    assert max(np.abs(x - y).max() for x, y in zip(a, c)) > 1e-4
    for x, y, z in zip(both, a, c):
        np.testing.assert_allclose(x, (y + z) / 2, atol=1e-5)
    for x, y in zip(as_it_lies, b):
        np.testing.assert_allclose(x, y, atol=1e-5)
    told = [g.told(e)[0][0] for g, e in zip(games, (both, b))]
    assert row["se"] == pytest.approx(sum(float(((v - g.z) ** 2).sum()) for v, g in zip(told, games)), rel=1e-4)
    main(["--start", str(s.played.checkpoint), "--out", str(tmp_path), "--device", "cpu", "--workers", "0", "--both-ends",
          *(x for name, radius in fewer.items() for x in (f"--{name.replace('_', '-')}", str(radius))), f"read:two={s.paths[0].parent}"])
    with np.load(tmp_path / "two.npz") as f:
        np.testing.assert_allclose(f["critic"][f["game"] == 0], told[0], atol=1e-5)


def test_a_second_sweep_teaches_from_the_boards_other_ends(tmp_path, monkeypatch):
    """What a game teaches at its board's other end is what it would teach if its board lay so."""
    import tools.critic as program
    s = _suite()
    turned = program.open_game(s.paths[0], s.ck, both_ends=True)
    taught = []
    for game in (turned, _from_the_other_end(s.games[0], turned.board), s.games[0]):
        critic = _critic()
        (read,), _ = critic.walk([game], teach=True)
        taught.append((read, torch.cat([p.grad.flatten() for p in critic.params if p.grad is not None])))
    (a, da), (b, db), (_, dc) = taught
    for x, y in zip(a, b, strict=True):
        np.testing.assert_allclose(x, y, atol=1e-5)
    assert (da - db).norm() < 1e-4 * da.norm() < (da - dc).norm()
    source, asked = program.games_in_order, []
    monkeypatch.setattr(program, "games_in_order", lambda *a, **how: asked.append((how["beside"], how["both_ends"], how["sweep"]))
                        or source(*a, **how))
    program.main(["--start", str(s.played.checkpoint), "--out", str(tmp_path), "--device", "cpu", "--workers", "0", "--both-ends",
                  "--sweeps", "3", "--games", "1", f"read:one={s.paths[0].parent}", f"two={s.paths[0].parent}"])
    assert asked == [(True, True, 0), (False, False, 0), (False, True, 1), (False, False, 2)]
    asked.clear()
    program.main(["--start", str(s.played.checkpoint), "--out", str(tmp_path), "--device", "cpu", "--workers", "0", "--both-ends",
                  "--sweeps", "2", "--sweeps-before", "3", "--games", "1", f"again={s.paths[0].parent}"])
    assert asked == [(False, True, 3), (False, False, 4)]


@pytest.mark.parametrize("axes", (False, True))
def test_a_critic_taken_up_goes_on_as_if_it_had_not_stopped(axes, tmp_path, monkeypatch):
    """In its first steps, which are Adam's, and once its matrices learn along axes of their own."""
    from wesnoth_ai import soap_after_adam
    if axes:
        for name in ("FIRST", "WARM", "EVERY"):
            monkeypatch.setattr(soap_after_adam, name, 1)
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
    assert all(torch.equal(a, b) for a, b in zip([*again.params, *again.mean], [*whole.params, *whole.mean]))
    assert any("left_axes" in s for s in again.opt.state.values()) == axes


def test_a_critic_is_the_mean_of_the_weights_that_learn(tmp_path):
    """The plain mean of the first steps, then one that each step leaves `average` of. It is what is read and what is saved, and
    the network learns on from its own weights."""
    games = _suite().games
    critic = _critic(lr=1e-3, average=0.6)
    stood, last = [], {}
    for _ in range(4):
        critic.teach(games)
        stood.append([p.detach().clone() for p in critic.params])
        last = {id(p): p.detach().clone() for p in critic.params}
    for i, mean in enumerate(critic.mean):
        a, b, c, d = (w[i] for w in stood)
        torch.testing.assert_close(mean, 0.6 * (0.6 * (a + b) / 2 + 0.4 * c) + 0.4 * d, atol=1e-6, rtol=1e-5)
    critic.save(tmp_path)
    assert all(torch.equal(p, last[id(p)]) for p in critic.params)
    with critic.as_its_mean():
        within, _ = critic.walk(games)
    from tools.critic import Critic
    of_file, _ = Critic(torch.load(tmp_path / "critic.pt", weights_only=True), CPU, critic.config).walk(games)
    own, _ = critic.walk(games)
    assert all((a == b).all() for g, h in zip(within, of_file) for a, b in zip(g, h))
    assert max(float(np.abs(a - b).max()) for g, h in zip(within, own) for a, b in zip(g, h)) > 1e-4
    plain = _critic(lr=1e-3, average=0.0)
    plain.teach(games)
    assert plain.mean is None and all(torch.equal(a, b) for a, b in zip(plain.params, stood[0]))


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
    from tools.critic import Critic
    of_file, _ = Critic(torch.load(tmp_path / "critic.pt", weights_only=True), CPU, _critic().config).walk(s.games)
    with np.load(tmp_path / "two.npz") as f:                # what is read is read by the critic that stands in the folder
        for i, (g, v) in enumerate(zip(s.games, of_file)):
            np.testing.assert_allclose(np.stack([f["critic"], f["after"]])[:, f["game"] == i], g.told(v)[0], atol=1e-5)


def test_the_program_may_learn_from_a_share_of_the_readings_and_reads_all(tmp_path):
    from tools.critic import main
    s = _suite()
    folder = s.paths[0].parent
    main(["--start", str(s.played.checkpoint), "--out", str(tmp_path), "--device", "cpu", "--workers", "0", "--readings", "0.4",
          f"one={folder}", f"read:two={folder}"])
    taught, read = (json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines())
    with np.load(tmp_path / "one.npz") as one, np.load(tmp_path / "two.npz") as two:
        said = np.isfinite(one["critic"])
        assert 0 < said.sum() == taught["decisions"] < read["decisions"] == len(said) == len(two["critic"])
        assert np.isfinite(np.stack([two["critic"], two["after"]])).all()
    assert 0 < taught["own_se"] < 4 and taught["steps"] == read["steps"] == 1


def test_the_program_may_learn_nothing_from_turns_before_which_it_was_sure(tmp_path):
    """By what stands in its folder of the same games; it reads all of them still."""
    from tools.critic import main, words_on
    s = _suite()
    folder = s.paths[0].parent
    args = ["--start", str(s.played.checkpoint), "--out", str(tmp_path), "--device", "cpu", "--workers", "0"]
    with pytest.raises(ValueError, match="no words on these 2 games"):
        main([*args, "--sure", "0.5", f"one={folder}"])
    main([*args, "--readings", "0.5", f"one={folder}"])
    main([*args, f"read:two={folder}"])
    with np.load(tmp_path / "two.npz") as f:
        words, game = np.stack([f["critic"], f["after"]]), f["game"]
    known = words_on(tmp_path, [g.name for g in s.games])           # the file with the most of them
    assert all((known[g.name] == words[:, game == i]).all() for i, g in enumerate(s.games))
    sure = float(np.median(np.abs(words[0])))
    main([*args, "--sure", str(sure), f"three={folder}", f"read:four={folder}"])
    *_, three, four = (json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines())
    with np.load(tmp_path / "three.npz") as f, np.load(tmp_path / "four.npz") as every:
        said = np.isfinite(f["critic"])
        assert 0 < said.sum() == three["decisions"] < four["decisions"] == len(said) and np.isfinite(every["critic"]).all()
        for i, (path, g) in enumerate(zip(s.paths, s.games)):
            begins = np.flatnonzero(np.diff(np.concatenate([[0], g.side_of])))
            turns = np.split(np.arange(g.decisions), begins[1:])
            for turn in turns:                                      # whole turns, by the word at their first moment
                assert said[game == i][turn].tolist() == [abs(words[0][game == i][turn[0]]) <= sure] * len(turn)


def test_the_program_may_teach_a_critic_with_its_sides_own_view_by_one_that_sees_all(tmp_path, capsys):
    """At each moment the other one's word on the board that stood then, of which this one sees a part."""
    from tools.critic import main, open_game
    s = _suite()
    folder = s.paths[0].parent
    args = ["--start", str(s.played.checkpoint), "--device", "cpu", "--workers", "0"]
    main([*args, "--out", str(tmp_path / "all"), f"read:words={folder}"])
    own = [*args, "--out", str(tmp_path / "own"), "--own-view", "--taught-by", str(tmp_path / "all"), "--lam", "0", "--readings", "0.5"]
    with pytest.raises(SystemExit):
        main([*own, "--throws", "2", f"one={folder}"])
    assert "--taught-by has others" in capsys.readouterr().err
    main([*own, f"one={folder}", f"read:two={folder}"])
    taught, read = (json.loads(x) for x in (tmp_path / "own" / "log.jsonl").read_text().splitlines())
    ck = torch.load(tmp_path / "own" / "critic.pt", map_location="cpu", weights_only=True)
    assert ck["own_view"] is True and taught["steps"] == 1 and read["decisions"] == sum(g.decisions for g in s.games)
    critic, off, n = _critic({**s.ck, "own_view": True}), 0.0, 0
    with np.load(tmp_path / "all" / "words.npz") as f:
        for i, path in enumerate(s.paths):
            words, game = np.stack([f["critic"], f["after"]])[:, f["game"] == i], open_game(path, critic.ck, beside=False, share=0.5)
            begins = np.cumsum([0, *game._decisions_of()])
            for t, (turn, at, side) in enumerate(zip(game.turns, game.places, game.sides)):
                size = begins[t + 1] - begins[t]
                goal = [words[0, begins[t] + j] if j < size else words[1, begins[t + 1] - 1] for j in at]
                logits = critic.logits([turn])[0][torch.from_numpy(game.lines[t])]
                off += float(result_cross_entropy(logits, torch.tensor(goal, dtype=torch.float32) * (1 if side == 1 else -1)).detach().sum())
                n += len(goal)
    assert taught["ce"] == pytest.approx(off / n, rel=1e-4)


def test_the_program_may_throw_the_dice_again_where_it_learns_and_where_it_reads(tmp_path):
    """What it says before every decision is the same; right after a fight, and there alone, it says the mean over the throws."""
    from tools.critic import main, open_game
    s = _suite()
    folder = s.paths[0].parent
    args = ["--start", str(s.played.checkpoint), "--device", "cpu", "--workers", "0"]
    main([*args, "--out", str(tmp_path / "a"), f"read:two={folder}"])
    main([*args, "--out", str(tmp_path / "b"), "--throws", "4", f"read:two={folder}", f"one={folder}"])
    read, taught = (json.loads(x) for x in (tmp_path / "b" / "log.jsonl").read_text().splitlines())
    assert read["boards_beside"] == sum(t.decisions for p in s.paths for t in open_game(p, s.ck, throws=4).turns) - sum(
        t.decisions for g in s.games for t in g.turns) > 0 and read["boards_beside"] == taught["boards_beside"]
    with np.load(tmp_path / "a" / "two.npz") as a, np.load(tmp_path / "b" / "two.npz") as b:
        assert np.allclose(a["critic"], b["critic"], atol=1e-5)
        fights = np.concatenate([[d.kind == KIND_ATTACK and not d.refused for d in decisions_of(_record(p))] for p in s.paths])
        assert np.allclose(a["after"][~fights], b["after"][~fights], atol=1e-5)
        for i, path in enumerate(s.paths):
            game = open_game(path, s.ck, throws=4)
            words = [_critic().logits([t])[0] for t in game.turns]
            said = [(torch.softmax(x, 1) * _critic().atoms).sum(1).detach().numpy() * (1 if side == 1 else -1)
                    for x, side in zip(words, game.sides)]
            np.testing.assert_allclose(b["after"][b["game"] == i], game.told(said)[0][1], atol=1e-5)
    assert taught["steps"] == 1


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


def test_a_critic_may_read_of_the_map_what_lies_near_a_unit_alone(tmp_path):
    """At each decision the hex rows in force are those of the whole board's that hold a unit, touch one, or are a village, a keep or a
    castle."""
    from tools.critic import main, open_game
    s = _suite()
    main(["--start", str(s.played.checkpoint), "--out", str(tmp_path), "--device", "cpu", "--workers", "0", "--hexes-near", "1",
          "--games", "1", f"one={s.paths[0].parent}"])
    ck = torch.load(tmp_path / "critic.pt", weights_only=True)
    assert (s.ck.get("hexes_near"), ck["hexes_near"]) == (None, 1)
    near, whole = open_game(s.paths[0], ck), s.games[0]
    assert sum(t.rows for t in near.turns) < sum(t.rows for t in whole.turns)

    def in_force(turn, d):
        rows = [np.concatenate([getattr(r, f"hex_{f}") for r in turn.raws])[turn.hex_rows[d]]
                for f in ("xs", "ys", "terrain_ids", "modifier_flags", "dynamic_flags")]
        return {(int(x), int(y)): (int(t), *m, *v) for x, y, t, m, v in zip(*rows)}

    for a, b in zip(whole.turns, near.turns, strict=True):
        for d, raw in enumerate(a.raws):
            about = {(x + dx, y + dy) for x, y in zip(raw.unit_xs.tolist(), raw.unit_ys.tolist())
                     for dx, dy in ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0), (1, 1 if x % 2 else -1), (-1, 1 if x % 2 else -1))}
            assert in_force(b, d) == {at: row for at, row in in_force(a, d).items() if at in about or any(row[1:4])}


def test_a_critic_reads_the_recruits_until_one_of_them_changes_and_no_row_of_a_turns_end(monkeypatch):
    """At each reading the recruits' rows in force are the board's, and every other row but the end_turn rows stands before the
    trunk as it does in a turn that is read with all of them."""
    import tools.critic as program
    from test_moves_beside import beside_games
    from wesnoth_ai.model_output import TokenKind
    from wesnoth_ai.turn_attention import births, deaths
    from wesnoth_ai.turn_form import layout_of, turn_index, turn_tokens
    s, critic = _suite(), _critic()
    monkeypatch.setattr(program, "with_recruits_kept", lambda turn: turn)
    whole, kept = program.open_game(min(beside_games().records.values()), s.ck), s.beside

    def rows(turn, **how):
        layout = layout_of([turn], critic.model.memory_slots, closing=False, **how)
        streams = critic.encoder.embed_staged(critic.encoder.stage_raws(turn.raws, device=CPU))
        held = MemoryBatch(padded=critic.model.initial_memory(critic.model.memory_slots)[None], counts=[critic.model.memory_slots])
        x, _ = turn_tokens(critic.model, streams, turn_index(layout, CPU), held)
        return layout, x, torch.from_numpy(layout.life)

    fields, again, once = [f"recruit_{f}" for f in ("type_ids", "side_ids", "xs", "ys", "feats")], 0, 0
    for a, b in zip(whole.turns, kept.turns, strict=True):
        every, x, _ = rows(a)
        fewer, y, life = rows(b, ends=False)
        assert set(every.kind) - set(fewer.kind) == {TokenKind.END_TURN}
        same, those = (~np.isin(k, (TokenKind.END_TURN, TokenKind.RECRUIT)) for k in (every.kind, fewer.kind))
        assert torch.equal(x[same], y[those]) and np.array_equal(every.life[same], fewer.life[those])
        recruit = torch.from_numpy(fewer.kind == TokenKind.RECRUIT)
        born, dead = births(life)[recruit].numpy(), deaths(life)[recruit].numpy()
        for d, raw in enumerate(a.raws):
            for f in fields:
                read = np.concatenate([getattr(r, f) for r in b.raws])
                np.testing.assert_array_equal(read[(born <= d) & (d < dead)], getattr(raw, f), err_msg=f)
            new = len(b.raws[d].recruit_type_ids) > 0
            again, once = again + (d > 0 and new), once + (not new and len(raw.recruit_type_ids) > 0)
    assert again and once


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
    monkeypatch.setenv(EARLY, "0")
    early = pg_game_pass.GamePass(s.played.checkpoint, records, CPU, config)
    assert waited == [sorted({g.file for group in early.groups[:2] for g in group})]
    results = [run.run() for run in (early, pg_game_pass.GamePass(s.played.checkpoint, records, CPU, config))]
    assert len(waited) == 1 and results[0]["weight"]["critic"]
    assert all(torch.equal(results[0]["total"][n], results[1]["total"][n]) for n in results[0]["total"])


def _record(path):
    from tools.pg_positions import read_record
    return read_record(path)
