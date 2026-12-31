"""A turn taken again with one of its moves exchanged (tools/finished_turns.py)."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai import game_core as gc  # noqa: E402
from wesnoth_ai.server_priors import KIND_ATTACK, KIND_END_TURN, KIND_MOVE, KIND_RECRUIT  # noqa: E402

pytestmark = pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")

TYPES = ("Bowman", "Spearman")


def _how():
    from helpers.parity_games import FACTION_IDS, vocab_of
    return {"types": vocab_of(TYPES), "factions": FACTION_IDS, "unit_row_version": 3}


def _core(units, **kw):
    from helpers.parity_games import core_of, record
    return core_of(record(units, fog=False, **kw))


def _given(cs, *commands, side=1):
    """The commands as orders given one after the other on the board of `cs`, and the board they lead to."""
    from tools.finished_turns import order_of
    end, orders = cs.fork(), []
    for command in commands:
        orders.append(order_of(end.core, command, side))
        end.apply_command(command)
    return orders, end


def _move(*path, side=1):
    return ["move", [x for x, _ in path], [y for _, y in path], side]


def _row(cs, kind, who, to=None, weapon=-1, times=1):
    """A move drawn beside, as the play logs it: `who` a unit by its hex, or the type to recruit."""
    from tools.preencode_sequences import ENCODING
    how = _how()
    seen = cs.encode_raw(type_to_id=how["types"], faction_to_id=how["factions"], unit_row_version=3, **ENCODING)
    actor = len(seen.unit_positions) + list(seen.recruit_types).index(who) if kind == KIND_RECRUIT else \
        [(p.x, p.y) for p in seen.unit_positions].index(who)
    return (actor, kind, [(p.x, p.y) for p in seen.hex_positions].index(to), weapon, times)


def _ends(cs, orders, *beside, played=None):
    """What `exchanged` gives for each move drawn: its boards, as {hex: (type, side)}, with who has won."""
    from tools.finished_turns import exchanged
    decision, before = SimpleNamespace(action=played, beside=beside, side=1), cs.state_key()
    out = [(move, {(u["x"], u["y"]): (u["name"], u["side"]) for u in core.core.units_export()}, winner, core)
           for move, core, winner in exchanged(cs, orders, "", decision, "g", _how())]
    assert cs.state_key() == before
    return out


SPEARS = [("Spearman", 1, 3, 3, True), ("Spearman", 1, 6, 3, False), ("Spearman", 2, 15, 3, True)]


def test_a_unit_that_was_drawn_goes_there_and_the_others_do_as_they_did():
    cs = _core(SPEARS)
    orders, end = _given(cs, _move((3, 3), (3, 4)), _move((6, 3), (6, 4), (6, 5)))
    played = _row(cs, KIND_MOVE, (3, 3), (3, 4))
    got = _ends(cs, orders, _row(cs, KIND_MOVE, (6, 3), (6, 2)), _row(cs, KIND_MOVE, (3, 3), (3, 2)), played,
                (0, KIND_END_TURN, -1, -1, 1), played=played[:4])
    assert [move for move, *_ in got] == [0, 1, 3]          # the move played is given no board
    assert [set(board) for _, board, *_ in got] == [{(3, 4), (6, 2), (15, 3)}, {(3, 2), (6, 5), (15, 3)}, {(3, 3), (6, 3), (15, 3)}]
    assert all(winner is None for *_, winner, _ in got)


def test_an_order_that_is_no_longer_possible_is_given_as_far_as_it_is():
    cs = _core([*SPEARS, ("Bowman", 1, 6, 6, False)])
    orders, _ = _given(cs, _move((3, 3), (3, 4)), _move((6, 3), (6, 4), (6, 5)))
    (_, board, _, _), = _ends(cs, orders, _row(cs, KIND_MOVE, (6, 6), (6, 5)))
    assert board[(6, 5)] == ("Bowman", 1) and board[(3, 4)] == ("Spearman", 1) and len(board) == 4


def test_a_fight_has_the_dice_that_it_has_in_the_turn_and_else_its_own():
    cs = _core([*SPEARS, ("Bowman", 2, 6, 4, False)])
    orders, end = _given(cs, _move((3, 3), (3, 4)), ["attack", 6, 3, 6, 4, 0, 0, "0000beef"])
    got = _ends(cs, orders, _row(cs, KIND_ATTACK, (6, 3), (6, 4), 0, times=3), _row(cs, KIND_ATTACK, (6, 3), (6, 4), 1, times=8))
    assert Counter(move for move, *_ in got) == {0: 1, 1: 8}
    assert got[0][3].state_key() == end.state_key()         # the same fight, first in place of last
    assert len({core.state_key() for move, *_, core in got if move == 1}) > 1


def test_what_a_unit_became_is_chosen_again_and_a_fight_may_end_the_game():
    from helpers.parity_games import unit_id_at
    cs = _core([("Spearman", 1, 3, 3, True), ("Spearman", 1, 6, 3, False), ("Spearman", 2, 6, 4, True)])
    cs.core.set_globals({**cs.core.globals_export(), "ask_advance": True})
    near = unit_id_at(cs, 6, 3)
    cs.core.update_unit(near, {"current_exp": cs.core.unit_export(near)["max_exp"] - 1})
    orders, end = _given(cs, _move((3, 3), (3, 4)), ["attack", 6, 3, 6, 4, 0, 0, "0000beef"], ["advance", 1])
    (_, board, winner, _), = _ends(cs, orders, _row(cs, KIND_MOVE, (3, 3), (3, 2)))
    became = {(u["x"], u["y"]): u["name"] for u in end.core.units_export()}[(6, 3)]
    assert became != "Spearman" and board[(6, 3)] == (became, 1) and winner is None
    cs.core.update_unit(unit_id_at(cs, 6, 4), {"current_hp": 1})
    ends = Counter(winner for *_, winner, _ in _ends(cs, [], _row(cs, KIND_ATTACK, (6, 3), (6, 4), 0, times=20)))
    assert ends[1] > 0 and set(ends) <= {1, None}
    orders, _ = _given(cs, ["attack", 6, 3, 6, 4, 0, 0, "0000beef"])
    assert {winner for *_, winner, _ in _ends(cs, orders, _row(cs, KIND_MOVE, (3, 3), (3, 2)))} <= {1, None}


def test_a_recruit_that_was_drawn_takes_the_place_of_the_next_one():
    castle = {(3, 3): "Kh", (3, 2): "Ch", (3, 4): "Ch", (4, 3): "Ch", (2, 3): "Ch", (4, 2): "Ch", (2, 2): "Ch"}
    cs = _core(SPEARS, special=castle, recruits={1: list(TYPES), 2: list(TYPES)}, gold=(45, 100))
    orders, end = _given(cs, ["recruit", "Spearman", 3, 2, "0000beef"], ["recruit", "Bowman", 3, 4, "0000cafe"])
    played = _row(cs, KIND_RECRUIT, "Spearman", (3, 2))
    other, elsewhere = _ends(cs, orders, _row(cs, KIND_RECRUIT, "Bowman", (3, 2)), _row(cs, KIND_RECRUIT, "Spearman", (4, 3)), played=played[:4])
    assert other[1][(3, 2)] == other[1][(3, 4)] == ("Bowman", 1) and len(other[1]) == 5
    assert elsewhere[1][(4, 3)] == ("Spearman", 1) and elsewhere[1][(3, 4)] == ("Bowman", 1) and len(elsewhere[1]) == 5
    traits = [{(u["x"], u["y"]): (u["max_hp"], u["max_moves"], u["max_exp"]) for u in core.core.units_export()} for core in (end, elsewhere[3])]
    assert traits[0][(3, 2)] == traits[1][(4, 3)]           # the one played, on another hex


def test_the_orders_of_a_turn_lead_from_each_of_its_decisions_to_the_board_that_it_left():
    """And a board of an exchanged turn has nobody twice nor two on a hex."""
    from test_moves_beside import _read, beside_games
    from tools.critic import side_turns
    from tools.finished_turns import exchanged, finish, handed_on, order_of
    from tools.pg_positions import replayed
    from wesnoth_ai.pg_records import decisions_of
    s, kinds = beside_games(), Counter()
    for name, path in s.records.items():
        rec = _read(path)
        decisions = decisions_of(rec)
        last, orders, held, before, at = {t[-1] for t in side_turns(decisions)}, [], [], None, 0
        fights = [k for k, c in enumerate(rec["commands"]) if c[0] == "init_side" and c[1] == 3]        # the tiny map's third side's turns
        for i, cs in replayed(rec, decisions):
            d = decisions[i]
            if before is not None and not any(at < k < d.cmd for k in fights):
                assert before == cs.state_key()
                kinds["handed on"] += 1
            before = None
            held.append((d, len(orders), cs.fork()))
            if not d.refused:
                orders.append(order_of(cs.core, rec["commands"][d.cmd], d.side))
            if i not in last:
                continue
            for d, begun, board in held:
                for move, core, winner in exchanged(board, orders[begun:], rec["scenario_id"], d, name, s.how) if d.beside else ():
                    units = core.core.units_export()
                    assert len({(u["x"], u["y"]) for u in units}) == len({u["id"] for u in units}) == len(units)
                    assert winner is None or len([x for x in core.core.leader_sides() if x in (1, 2)]) < 2
                    kinds[d.beside[move][1]] += 1
                assert finish(board, orders[begun:], d.side, rec["scenario_id"]) is None
                if orders[-1].command[0] == "end_turn":
                    ended = cs.fork()
                    for x in (board, ended):                # a recruit that was refused in the turn is no order, but the core knows of it
                        x.core.set_recruit_rejected([])
                    assert board.state_key() == ended.state_key()
                    before, at = handed_on(ended, d.side).state_key(), decisions[i].cmd         # what the other side begins its turn on
                    kinds["whole"] += 1
            orders, held = [], []
    assert min(kinds[k] for k in (KIND_ATTACK, KIND_MOVE, KIND_RECRUIT, "whole", "handed on")) > 0
