"""The marks of reach, the rows of version 5 (encoder.py, "The marks of reach"; rust/wesnoth_core/src/core_reach.rs): how many
units of each side can move to a hex and strike there, how many can strike at a unit, how far a unit can go, as the side to move
sees the board.

Checked against a search of this file's own (the most moves a unit can have left on each hex), over random boards and over played
games; that units the side does not see change nothing; that version 3's columns are as they were; that a network given the marks
by tools/widen_unit_rows.py computes what it computed until their weights move; and that marks alone make no row of a turn new.
That play and pass read the same marks is test_turn_form.py's (a played game is what a pass over its turns computes)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai import encoder as enc  # noqa: E402
from wesnoth_ai.game_core import game_core_class  # noqa: E402

pytestmark = pytest.mark.skipif(game_core_class() is None, reason="wesnoth_core.GameCore not available")

from helpers.parity_games import FACTION_IDS, core_of, record, unit_types, vocab_of  # noqa: E402

RECIPE = dict(relevant_set=True, fog_hides_enemy_villages=True, terrain_multi_hot=True, observation_parity=True,
              relevant_set_version=2, faction_to_id=FACTION_IDS)
GROUND = ("Gg", "Gg", "Gg", "Hh", "Mm", "Ww", "Gs^Fp", "Ss", "Ql")
# A skirmisher, units of level 0 (no zone of control), a flier, a slow one.
TYPES = ("Spearman", "Fencer", "Peasant", "Elvish Fighter", "Drake Glider", "Dwarvish Fighter", "Vampire Bat", "Mage")
MOVE, ENEMY_MOVE, STRIKE, ENEMY_STRIKE = (enc.NUM_HEX_DYNAMIC_FLAGS_PARITY + 2 * k for k in range(4))
AT_IT, REACH = enc.UNIT_FEAT_DIM_ROWS3, enc.UNIT_FEAT_DIM_ROWS3 + 2


def _rows(cs, types, version=5):
    return cs.encode_raw(type_to_id=vocab_of(types), unit_row_version=version, **RECIPE)


def _come_to(start, budget, costs, nbrs, enemy, zoc, skirmisher):
    """The hexes a unit can come to, by the most moves it can have left on each."""
    left, look = {start: budget}, [start]
    while look:
        i = look.pop()
        for n in nbrs[i]:
            if n >= 0 and not enemy[n] and costs[n] <= left[i] and left[i] > 0:
                rest = 0 if zoc[n] and not skirmisher else left[i] - costs[n]
                if rest > left.get(n, -1):
                    left[n] = rest
                    look.append(n)
    return set(left)


def _marks(cs, raw):
    """(the hex rows' marks, the unit rows') of `raw`, from the units it shows alone."""
    levels = {name: t["level"] for name, t in unit_types().items()}
    hx, hy, nbrs, *_ = cs.core.geometry_export()
    nbrs, at, side = nbrs.reshape(-1, 6).tolist(), {p: i for i, p in enumerate(zip(hx.tolist(), hy.tolist()))}, int(cs.core.current_side)
    shown = {u["id"]: u for u in cs.core.units_export() if u["id"] in raw.unit_ids}
    stands = {at[u["x"], u["y"]] for u in shown.values()}
    n_move, n_strike, hexes = np.zeros((2, len(at))), np.zeros((2, len(at))), {}
    for uid, u in shown.items():
        if "petrified" in u["statuses"]:
            continue
        others = [v for v in shown.values() if v["side"] != u["side"]]
        enemy, zoc = np.zeros(len(at), bool), np.zeros(len(at), bool)
        for v in others:
            enemy[at[v["x"], v["y"]]] = True
            if levels[v["name"]] > 0 and "petrified" not in v["statuses"]:
                zoc[[n for n in nbrs[at[v["x"], v["y"]]] if n >= 0]] = True
        own, start = u["side"] == side, at[u["x"], u["y"]]
        costs = cs.core.class_arrays(u["class_slowed_id"] if "slowed" in u["statuses"] else u["class_id"])[0]
        there = _come_to(start, u["current_moves"] if own else u["max_moves"], costs, nbrs, enemy, zoc, "skirmisher" in u["abilities"])
        there = {i for i in there if i == start or i not in stands}
        n_move[int(not own), list(there)] += 1
        if not (own and u["has_attacked"]):
            n_strike[int(not own), list(there | {n for i in there for n in nbrs[i] if n >= 0})] += 1
        hexes[uid] = len(there)
    of = np.array([at[p.x, p.y] for p in raw.hex_positions])
    hex_marks = np.stack([f(n[s, of]) for n in (n_move, n_strike) for s in (0, 1) for f in (lambda c: c > 0, lambda c: c / 4)], axis=1)
    unit_marks = np.zeros((len(raw.unit_ids), 3))
    for k, uid in enumerate(raw.unit_ids):
        if uid in hexes:
            u = shown[uid]
            by = n_strike[int(u["side"] == side), at[u["x"], u["y"]]]
            unit_marks[k] = by > 0, by / 4, hexes[uid] / 40
    return hex_marks.astype(np.float32), unit_marks.astype(np.float32)


def _agree(cs, types):
    raw, old = _rows(cs, types), _rows(cs, types, 3)
    hexes, units = _marks(cs, raw)
    np.testing.assert_array_equal(raw.hex_dynamic_flags[:, enc.NUM_HEX_DYNAMIC_FLAGS_PARITY:], hexes)
    np.testing.assert_array_equal(raw.unit_feats[:, enc.UNIT_FEAT_DIM_ROWS3:], units)
    np.testing.assert_array_equal(raw.hex_dynamic_flags[:, :enc.NUM_HEX_DYNAMIC_FLAGS_PARITY], old.hex_dynamic_flags)
    np.testing.assert_array_equal(raw.unit_feats[:, :enc.UNIT_FEAT_DIM_ROWS3], old.unit_feats)
    np.testing.assert_array_equal(raw.recruit_feats[:, :enc.UNIT_FEAT_DIM_ROWS3], old.recruit_feats)
    assert raw.recruit_feats.shape[1] == enc.UNIT_FEAT_DIM_ROWS5 and not raw.recruit_feats[:, enc.UNIT_FEAT_DIM_ROWS3:].any()
    return raw


@pytest.mark.parametrize("fog", [True, False])
def test_the_marks_are_a_plain_search_s_on_random_boards(fog):
    gen, both = np.random.default_rng(3 + fog), 0
    for _ in range(25):
        W, H = 22, 14
        special = {(x, y): GROUND[gen.integers(len(GROUND))] for x in range(W) for y in range(H)}
        places = [(int(p % W), int(p // W)) for p in gen.choice(W * H, 16, replace=False)]
        units = [("Lieutenant", 1, *places[0], True), ("Lieutenant", 2, *places[1], True)]
        units += [(TYPES[gen.integers(len(TYPES))], 1 + k % 2, *p, False) for k, p in enumerate(places[2:])]
        cs = core_of(record(units, width=W, height=H, special=special, recruits={1: ["Mage"]}, fog=fog))
        cs.apply_command(["init_side", 1 + int(gen.integers(2))])
        for uid in cs.core.unit_ids():
            what = gen.integers(6)
            if what < 4:
                cs.core.update_unit(uid, [{"statuses": ["slowed"]}, {"statuses": ["petrified"]}, {"has_attacked": True, "current_moves": 0},
                                          {"current_moves": int(gen.integers(4))}][what])
        raw = _agree(cs, [*TYPES, "Lieutenant"])
        both += bool(raw.hex_dynamic_flags[:, STRIKE].any() and raw.hex_dynamic_flags[:, ENEMY_STRIKE].any())
    assert both >= 15, "premise: boards on which both sides reach something"


def test_the_marks_are_a_plain_search_s_over_played_games():
    from helpers.pg_games import played_games
    from tools.pg_positions import decisions_of, read_record, replayed
    games, n = played_games(), 0
    for path in games.records.values():
        rec = read_record(path)
        for i, cs in replayed(rec, decisions_of(rec)):
            if i % 5 == 0:
                _agree(cs, unit_types())
                n += 1
    assert n >= 15


def test_what_the_side_does_not_see_changes_nothing():
    """An enemy out of sight marks nothing, and the enemies in sight go through where it stands."""
    seen = [("Lieutenant", 1, 2, 3, True), ("Spearman", 1, 5, 3, False), ("Spearman", 2, 10, 3, False)]
    hidden = [("Lieutenant", 2, 20, 3, True), ("Elvish Fighter", 2, 13, 3, False)]
    kinds = ["Lieutenant", "Spearman", "Elvish Fighter"]
    rows = []
    for units in (seen, seen + hidden):
        cs = core_of(record(units, width=24, recruits={1: ["Spearman"]}))
        cs.apply_command(["init_side", 1])
        raw = _agree(cs, kinds)
        assert len(raw.unit_ids) == 3, "premise: the two are not seen"
        rows.append(raw)
    np.testing.assert_array_equal(rows[0].hex_dynamic_flags, rows[1].hex_dynamic_flags)
    np.testing.assert_array_equal(rows[0].unit_feats, rows[1].unit_feats)
    assert rows[0].hex_dynamic_flags[:, ENEMY_STRIKE].any()


def test_an_attack_made_strikes_no_more_and_a_unit_without_moves_strikes_beside_it():
    units = [("Lieutenant", 1, 2, 3, True), ("Lieutenant", 2, 17, 3, True), ("Spearman", 1, 8, 3, False), ("Spearman", 2, 9, 3, False)]
    counts = []
    for change in ({}, {"current_moves": 0}, {"current_moves": 0, "has_attacked": True}):
        cs = core_of(record(units, fog=False))
        cs.apply_command(["init_side", 1])
        cs.core.update_unit(cs.core.unit_id_at(8, 3), change)
        raw = _agree(cs, ["Lieutenant", "Spearman"])
        foe = [k for k, p in enumerate(raw.unit_positions) if (p.x, p.y) == (9, 3)][0]
        own = [k for k, p in enumerate(raw.unit_positions) if (p.x, p.y) == (8, 3)][0]
        counts.append((raw.unit_feats[foe, AT_IT + 1] * 4, round(float(raw.unit_feats[own, REACH] * 40))))
    assert [c[0] for c in counts] == [2, 2, 1] or [c[0] for c in counts] == [1, 1, 0]
    assert counts[0][1] > 1 and counts[1][1] == counts[2][1] == 1


def test_a_network_given_the_marks_computes_what_it_computed_until_their_weights_move(tmp_path):
    from helpers import pg_games
    from tools import widen_unit_rows
    from tools.pg_pass import load_network
    source = pg_games.save_network(tmp_path / "three.pt", *pg_games.tiny_network(5, unit_row_version=3))
    assert widen_unit_rows.main(["--checkpoint", str(source), "--out", str(tmp_path / "five.pt")]) == 0
    assert widen_unit_rows.main(["--checkpoint", str(tmp_path / "five.pt"), "--out", str(tmp_path / "six.pt")]) == 3
    assert widen_unit_rows.main(["--checkpoint", str(source), "--out", str(tmp_path / "s.pt"), "--state", str(source),
                                 "--state-out", str(tmp_path / "t.pt")]) == 3 and not (tmp_path / "s.pt").exists()
    cs = core_of(record([("Lieutenant", 1, 2, 3, True), ("Lieutenant", 2, 17, 3, True), ("Spearman", 1, 8, 3, False),
                         ("Spearman", 2, 9, 3, False)], recruits={1: ["Spearman", "Mage"]}))
    cs.apply_command(["init_side", 1])
    out = {}
    for name, version in (("three", 3), ("five", 5)):
        encoder, model = load_network(tmp_path / f"{name}.pt", torch.device("cpu"))
        assert encoder.unit_row_version == version
        raw = cs.encode_raw(type_to_id=encoder.unit_type_to_id, unit_row_version=version, **{**RECIPE, "faction_to_id": encoder.faction_to_id})
        with torch.no_grad():
            out[name] = pg_games.initial_forward(model, encoder, [raw]).actor_logits
            if version == 5:
                for part in (encoder.hex_mark_proj, encoder.unit_mark_proj):
                    before = pg_games.initial_forward(model, encoder, [raw]).actor_logits
                    part.weight.normal_()
                    assert not torch.allclose(before, pg_games.initial_forward(model, encoder, [raw]).actor_logits)
    assert torch.equal(out["three"], out["five"])


def test_marks_alone_make_no_row_new():
    import dataclasses
    from wesnoth_ai.turn_rows import _changed_places, _new_hexes
    cs = core_of(record([("Lieutenant", 1, 2, 3, True), ("Lieutenant", 2, 17, 3, True), ("Spearman", 1, 8, 3, False)], fog=False))
    cs.apply_command(["init_side", 1])
    before = _rows(cs, ["Lieutenant", "Spearman"])
    marked = dataclasses.replace(before, hex_dynamic_flags=before.hex_dynamic_flags.copy(), unit_feats=before.unit_feats.copy())
    marked.hex_dynamic_flags[:, MOVE:] += 1
    marked.unit_feats[:, AT_IT:] += 1
    assert not len(_changed_places(before, marked)) and not _new_hexes(before, marked, 5).any()
    marked.hex_dynamic_flags[3, MOVE - 1] += 1                  # the last column before them
    marked.unit_feats[0, AT_IT - 1] += 1
    assert len(_changed_places(before, marked)) == 1 and _new_hexes(before, marked, 0).sum() == 2
