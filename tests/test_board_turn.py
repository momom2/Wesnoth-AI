"""The board from its other end (wesnoth_ai/board_turn.py)."""
import numpy as np
import pytest
import torch

from helpers.parity_games import FACTION_IDS, core_of, record, vocab_of
from tools.preencode_sequences import ENCODING
from wesnoth_ai import encoder as enc
from wesnoth_ai.board_turn import FIGHTS, BoardTurn, board_turn, laid
from wesnoth_ai.rules.scenario_pool import LADDER_SCENARIO_IDS, ScenarioSetup, build_scenario_gamestate

UNTURNED = {"multiplayer_elensefar_courtyard", "multiplayer_Ruined_Passage", "multiplayer_Ruphus_Isle",
            "multiplayer_Silverhead_Crossing", "multiplayer_Sullas_Ruins"}
TURNS = [BoardTurn(-1, 46, 92), BoardTurn(-1, 39, 57), BoardTurn(1, 40, 0), BoardTurn(1, 39, 1)]


def _distance(ax, ay, bx, by):
    """Hexes between two places, by axial coordinates (0-indexed, the odd columns half a hex lower)."""
    q, r = bx - ax, (by - (bx - (bx & 1)) // 2) - (ay - (ax - (ax & 1)) // 2)
    return np.maximum(np.maximum(abs(q), abs(r)), abs(q + r))


def _around(x, y):
    """The six hexes that touch one, north first, then clockwise."""
    low = x & 1
    return [(x, y - 1), (x + 1, y - 1 + low), (x + 1, y + low), (x, y + 1), (x - 1, y + low), (x - 1, y - 1 + low)]


@pytest.mark.parametrize("turn", TURNS)
def test_a_turn_keeps_distances_and_undoes_itself(turn):
    rng = np.random.default_rng(1)
    ax, ay, bx, by = rng.integers(0, 30, (4, 500))
    (cx, cy), (dx, dy) = turn.places(ax, ay), turn.places(bx, by)
    assert (_distance(ax, ay, bx, by) == _distance(cx, cy, dx, dy)).all()
    if turn.way < 0:
        assert all((a == b).all() for a, b in zip(turn.places(cx, cy), (ax, ay)))


def test_the_pool_s_boards_lay_one_start_on_the_other():
    exact = 0
    for scenario in LADDER_SCENARIO_IDS:
        gs = build_scenario_gamestate(ScenarioSetup(scenario, "Loyalists", "Lieutenant", "Rebels", "Elvish Captain"))
        turn = board_turn(gs.map.hexes)
        assert (turn is None) == (scenario in UNTURNED), scenario
        if turn is None:
            continue
        starts = {u.side: (u.position.x, u.position.y) for u in gs.map.units if u.is_leader and u.side in (1, 2)}
        exact += turn.places(*starts[2]) == starts[1]
        xs, ys = turn.places(*(np.array([getattr(h.position, a) for h in gs.map.hexes]) for a in "xy"))
        assert len(set(zip((xs % enc.MAX_MAP_SIZE).tolist(), (ys % enc.MAX_MAP_SIZE).tolist()))) == len(xs)     # a place of its own for each hex
    assert exact == 14                                          # on Sablestone Delta and the Swamp of Dread it falls beside it


def test_each_sample_of_a_batch_is_laid_by_its_own_turn():
    """Units numbered by the six hexes around them, two samples laid by a turn and one by a mirror: each number goes with its hex.
    A sample without a turn stays as it is."""
    at = [(10, 10), (11, 10), (10, 7), (13, 4)]
    feats = torch.zeros(4, FIGHTS.stop + 2)
    wide = (FIGHTS.stop - FIGHTS.start) // 6
    feats[:, FIGHTS] = torch.arange(6.0).repeat_interleave(wide) + 10 * torch.arange(4.0)[:, None]
    feats[:, -1] = 7.0
    views = {"global_feats": torch.zeros(3, 1), "unit_xs": torch.tensor([x for x, _ in at]), "unit_ys": torch.tensor([y for _, y in at]),
             "unit_feats": feats, "sight_xs": torch.tensor([0, 2]), "sight_ys": torch.tensor([3, 2])}
    turns = [TURNS[1], TURNS[2], TURNS[0]]
    staged = enc.StagedBatch(views=views, totals={}, sizes=[(2, 0, 0), (1, 0, 0), (1, 0, 0)], sighting_counts=[1, 1, 0], their_field="")
    got = laid(staged, turns).views
    assert views["unit_feats"] is feats and torch.equal(feats[:, FIGHTS.start], 10 * torch.arange(4.0))                  # the batch itself stays
    for i, (place, turn) in enumerate(zip(at, [turns[0], turns[0], turns[1], turns[2]])):
        x, y = turn.places(*place)
        assert (int(got["unit_xs"][i]), int(got["unit_ys"][i])) == (x % enc.MAX_MAP_SIZE, y % enc.MAX_MAP_SIZE)
        there = {turn.places(*hex_): 10 * i + d for d, hex_ in enumerate(_around(*place))}
        told = got["unit_feats"][i, FIGHTS].reshape(6, wide)
        assert all((told[d] == there[hex_]).all() for d, hex_ in enumerate(_around(x, y)))
    some = laid(staged, [turns[0], None, None]).views
    for name in ("unit_xs", "unit_ys", "unit_feats"):
        assert torch.equal(some[name], torch.cat([got[name][:2], views[name][2:]]))
    assert torch.equal(some["sight_xs"], torch.stack([got["sight_xs"][0], views["sight_xs"][1]]))
    assert (got["unit_feats"][:, -1] == 7.0).all() and not got["unit_feats"][:, :FIGHTS.start].any()
    for i, turn in enumerate(turns[:2]):
        x, y = turn.places(int(views["sight_xs"][i]), int(views["sight_ys"][i]))
        assert (int(got["sight_xs"][i]), int(got["sight_ys"][i])) == (x % enc.MAX_MAP_SIZE, y % enc.MAX_MAP_SIZE)


def test_a_fight_is_told_toward_where_the_enemy_stands():
    """On an even field, which lies on itself when it is turned: the second side's Spearman and the Orcish Grunt north of it."""
    units = [("Lieutenant", 1, 1, 3, True), ("Orcish Grunt", 1, 5, 2, False), ("Lieutenant", 2, 18, 3, True), ("Spearman", 2, 5, 3, False)]
    cs = core_of(record(units, fog=False, special={}, tod_start_index=0))
    for command in (["init_side", 1], ["end_turn"], ["init_side", 2]):
        cs.apply_command(command)
    types = vocab_of(u[0] for u in units)
    raw = cs.encode_raw(type_to_id=types, faction_to_id=FACTION_IDS, unit_row_version=3, **ENCODING)
    turn = board_turn(cs.to_state().map.hexes)
    encoder = enc.GameStateEncoder(d_model=8, unit_type_to_id=types, faction_to_id=FACTION_IDS, observation_parity=True, unit_row_version=3,
                                   terrain_multi_hot=True, relevant_set_hexes=True, relevant_set_version=2)
    staged = encoder.stage_raws([raw], device=torch.device("cpu"))
    toward, counts = [], []
    for views in (staged.views, laid(staged, [turn]).views):
        xs, ys, sides = (views[f"unit_{a}"].tolist() for a in ("xs", "ys", "side_ids"))
        fights = [(i, d) for i, told in enumerate(views["unit_feats"][:, FIGHTS].reshape(len(xs), 6, -1)) for d in range(6) if told[d].any()]
        (i, d), = fights
        assert _around(xs[i], ys[i])[d] in {(x, y) for x, y, side in zip(xs, ys, sides) if side == 1}
        toward.append(d)
        counts.append({n: len(views[n]) for n in views})
    assert toward[0] == 0 and toward[1] == (3 if turn.way < 0 else 0) and counts[0] == counts[1]
