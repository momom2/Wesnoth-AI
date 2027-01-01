"""The board laid for the second side (wesnoth_ai/board_turn.py)."""
import numpy as np
import pytest
import torch

from helpers.parity_games import FACTION_IDS, core_of, record, vocab_of
from tools.one_end import one_end
from tools.preencode_sequences import ENCODING
from tools.wesnoth_sim import WesnothSim
from wesnoth_ai import encoder as enc
from wesnoth_ai.attention_distance import pair_entries, place_codes
from wesnoth_ai.board_turn import BoardTurn, board_turn, on_the_grid
from wesnoth_ai.rules.scenario_pool import LADDER_SCENARIO_IDS, ScenarioSetup, build_scenario_gamestate
from wesnoth_ai.turn_rows import _keys, _near

UNTURNED = {"multiplayer_elensefar_courtyard", "multiplayer_Ruined_Passage", "multiplayer_Ruphus_Isle",
            "multiplayer_Silverhead_Crossing", "multiplayer_Sullas_Ruins"}


def _game(scenario: str):
    return build_scenario_gamestate(ScenarioSetup(scenario, "Loyalists", "Lieutenant", "Rebels", "Elvish Captain"))


def _distance(ax, ay, bx, by):
    """Hexes between two places, by axial coordinates (0-indexed, the odd columns half a hex lower)."""
    q, r = bx - ax, (by - (bx - (bx & 1)) // 2) - (ay - (ax - (ax & 1)) // 2)
    return np.maximum(np.maximum(abs(q), abs(r)), abs(q + r))


TURNS = [BoardTurn(False, 46, 92), BoardTurn(False, 39, 57), BoardTurn(True, 40, 0), BoardTurn(True, 39, 1)]


def _around(x, y):
    """The six hexes that touch one, north first, then clockwise."""
    low = x & 1
    return [(x, y - 1), (x + 1, y - 1 + low), (x + 1, y + low), (x, y + 1), (x - 1, y + low), (x - 1, y - 1 + low)]


@pytest.mark.parametrize("turn", TURNS)
def test_the_hexes_around_one_change_places_with_the_board(turn):
    for x, y in ((10, 10), (11, 10), (10, 7), (13, 4)):
        laid = [tuple(int(v) for v in turn.places(*map(np.array, at))) for at in _around(x, y)]
        there = _around(*(int(v) for v in turn.places(np.array(x), np.array(y))))
        assert [there[d] for d in turn.directions] == laid
    rows = np.arange(2 * 20, dtype=np.float32).reshape(2, 20)
    new = turn.around(rows, 1, 3)
    np.testing.assert_array_equal(new[:, [0, 19]], rows[:, [0, 19]])
    for d, to in enumerate(turn.directions):
        np.testing.assert_array_equal(new[:, 1 + 3 * to:4 + 3 * to], rows[:, 1 + 3 * d:4 + 3 * d])


@pytest.mark.parametrize("turn", TURNS)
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
        laid, border = turn(xs, ys), _keys(xs, ys)[(xs < 3) | (ys < 3)][::7]
        for v, want in zip(laid, turn.places(xs, ys)):
            np.testing.assert_array_equal(on_the_grid(v), want)                         # also where it falls off the low end
        there = _keys(*laid)[np.isin(_keys(xs, ys), border)]
        np.testing.assert_array_equal(_near(xs, ys, border, 2), _near(*laid, there, 2))
        codes = [torch.from_numpy(place_codes(x[::9], y[::9])) for x, y in ((xs, ys), laid)]
        assert torch.equal(pair_entries(codes[0]), pair_entries(codes[1]))
    assert exact == 14                                          # on Sablestone Delta and the Swamp of Dread it falls beside it


def test_only_the_second_side_s_places_change():
    sim = WesnothSim(_game("multiplayer_Hellhole"), scenario_id="multiplayer_Hellhole", max_turns=5)
    types, factions = {}, {}
    seen = {}
    for side in (1, 2):
        cs = sim.core if hasattr(sim, "core") else sim.gs
        assert int(cs.core.current_side) == side
        a, b = (cs.encode_raw(type_to_id=types, faction_to_id=factions, masks=True, unit_row_version=v, **ENCODING) for v in (3, 5))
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


def test_a_fight_is_told_toward_where_the_enemy_stands():
    """On an even field, which lies on itself when it is turned: the second side's Spearman and the Orcish Grunt north of it."""
    units = [("Lieutenant", 1, 1, 3, True), ("Orcish Grunt", 1, 5, 2, False), ("Lieutenant", 2, 18, 3, True), ("Spearman", 2, 5, 3, False)]
    cs = core_of(record(units, fog=False, special={}, tod_start_index=0))
    for command in (["init_side", 1], ["end_turn"], ["init_side", 2]):
        cs.apply_command(command)
    wide, toward = enc.PARITY_WEAPON_SLOTS * enc.FIGHT_COLS, []
    for version in (3, 5):
        raw = cs.encode_raw(type_to_id=vocab_of(u[0] for u in units), faction_to_id=FACTION_IDS, unit_row_version=version, **ENCODING)
        enemies = {(int(x), int(y)) for x, y, side in zip(raw.unit_xs, raw.unit_ys, raw.unit_side_ids) if side == 1}
        fights = [(i, d) for i in range(len(raw.unit_xs)) for d in range(6)
                  if raw.unit_feats[i, enc.ROWS2_FIGHT_AT + wide * d:enc.ROWS2_FIGHT_AT + wide * (d + 1)].any()]
        assert len(fights) == 1
        (i, d), = fights
        assert _around(int(raw.unit_xs[i]), int(raw.unit_ys[i]))[d] in enemies
        toward.append(d)
    assert toward[0] == 0 and toward[1] == cs.statics["board"].turn.directions[0] != 0


def test_a_checkpoint_is_given_the_view_once(tmp_path):
    torch.save({"unit_row_version": 3, "observation_parity": True, "model_state": {"w": torch.ones(2)}, "encoder_state": {}}, tmp_path / "pi.pt")
    one_end(tmp_path / "pi.pt", tmp_path / "new.pt")
    new = torch.load(tmp_path / "new.pt", weights_only=True)
    assert new["unit_row_version"] == 5 == enc.UNIT_ROW_VERSIONS[-1] and torch.equal(new["model_state"]["w"], torch.ones(2))
    with pytest.raises(SystemExit):
        one_end(tmp_path / "new.pt", tmp_path / "again.pt")
