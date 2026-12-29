"""The board laid for the second side (wesnoth_ai/board_turn.py)."""
import numpy as np
import pytest

from tools.preencode_sequences import ENCODING
from tools.wesnoth_sim import WesnothSim
from wesnoth_ai.board_turn import BoardTurn, board_turn
from wesnoth_ai.rules.scenario_pool import LADDER_SCENARIO_IDS, ScenarioSetup, build_scenario_gamestate

UNTURNED = {"multiplayer_elensefar_courtyard", "multiplayer_Ruined_Passage", "multiplayer_Ruphus_Isle",
            "multiplayer_Silverhead_Crossing", "multiplayer_Sullas_Ruins"}


def _game(scenario: str):
    return build_scenario_gamestate(ScenarioSetup(scenario, "Loyalists", "Lieutenant", "Rebels", "Elvish Captain"))


def _distance(ax, ay, bx, by):
    """Hexes between two places, by axial coordinates (0-indexed, the odd columns half a hex lower)."""
    q, r = bx - ax, (by - (bx - (bx & 1)) // 2) - (ay - (ax - (ax & 1)) // 2)
    return np.maximum(np.maximum(abs(q), abs(r)), abs(q + r))


@pytest.mark.parametrize("turn", [BoardTurn(False, 46, 92), BoardTurn(False, 39, 57), BoardTurn(True, 40, 0), BoardTurn(True, 39, 1)])
def test_a_turn_keeps_distances_and_undoes_itself(turn):
    rng = np.random.default_rng(1)
    ax, ay, bx, by = rng.integers(0, 30, (4, 500))
    (cx, cy), (dx, dy) = turn.places(ax, ay), turn.places(bx, by)
    assert (_distance(ax, ay, bx, by) == _distance(cx, cy, dx, dy)).all()
    if not turn.mirror:
        assert all((a == b).all() for a, b in zip(turn.places(cx, cy), (ax, ay)))


def test_the_pool_s_boards_lay_one_start_on_the_other():
    exact = 0
    for scenario in LADDER_SCENARIO_IDS:
        gs = _game(scenario)
        turn = board_turn(gs.map.hexes)
        assert (turn is None) == (scenario in UNTURNED), scenario
        if turn is None:
            continue
        starts = {u.side: (u.position.x, u.position.y) for u in gs.map.units if u.is_leader and u.side in (1, 2)}
        x, y = turn(np.array([starts[2][0]]), np.array([starts[2][1]]))
        exact += (int(x[0]), int(y[0])) == starts[1]
        xs, ys = (np.array([getattr(h.position, a) for h in gs.map.hexes]) for a in "xy")
        assert len(set(zip(*(v.tolist() for v in turn(xs, ys))))) == len(xs)           # no two hexes on one place
    assert exact == 14                                          # on Sablestone Delta and the Swamp of Dread it falls beside it


def test_only_the_second_side_s_places_change():
    sim = WesnothSim(_game("multiplayer_Hellhole"), scenario_id="multiplayer_Hellhole", max_turns=5)
    types, factions = {}, {}
    seen = {}
    for side in (1, 2):
        cs = sim.core if hasattr(sim, "core") else sim.gs
        assert int(cs.core.current_side) == side
        a, b = (cs.encode_raw(type_to_id=types, faction_to_id=factions, masks=True, unit_row_version=v, **ENCODING) for v in (3, 4))
        for name in ("hex_terrain_ids", "hex_dynamic_flags", "unit_type_ids", "unit_side_ids", "unit_feats", "recruit_feats", "global_feats"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        assert a.hex_positions == b.hex_positions and a.unit_positions == b.unit_positions
        same = np.array_equal(a.hex_xs, b.hex_xs) and np.array_equal(a.unit_ys, b.unit_ys)
        assert same == (side == 1)
        seen[side] = (b, a)
        sim.step({"type": "end_turn"})
    one, two = seen[1][0], seen[2][0]
    lead = [{(int(x), int(y)) for x, y, s in zip(r.unit_xs, r.unit_ys, r.unit_side_ids) if s == 0} for r in (one, two)]
    assert lead[0] == lead[1]                                   # both sides' own leader stands at the first side's start
    ground = [{(int(x), int(y)): int(t) for x, y, t in zip(r.hex_xs, r.hex_ys, r.hex_terrain_ids)} for r in (one, two)]
    both = set(ground[0]) & set(ground[1])
    assert len(both) > 0.5 * len(ground[0]) and np.mean([ground[0][k] == ground[1][k] for k in both]) > 0.9
