"""The unit row of version 3 (docs/large_network_prereg_20261204.md), which the
Rust core builds under `unit_row_version` 3: version 2's columns and one that
marks an advancement option. While a unit waits for its side's choice, each
option is the row of that unit as it would become, as the game's dialog shows
it (`get_advanced_unit`, src/actions/advancement.cpp:71 and :312-329, 1.18.4).

Checked here: the layout; that nothing else changes (without a waiting unit
the rows are version 2's and the marker is 0); each option's row against the
unit's own row once that option is chosen; the trait a new type adds (a Dark
Sorcerer's Lich option is undead, its Necromancer option is not); and a tiny
network of version 3, whose added columns weigh, through the inference server
and the gradient pass.

The waiting positions are The Freelands with every unit replaced (the
surgery of tests/test_advancement_choice.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))

from wesnoth_ai import encoder as enc  # noqa: E402
from wesnoth_ai.classes import Position  # noqa: E402
from wesnoth_ai.game_core import game_core_class  # noqa: E402

pytestmark = pytest.mark.skipif(game_core_class() is None, reason="wesnoth_core.GameCore not available")

from helpers.parity_games import FACTION_IDS, core_of, record, vocab_of  # noqa: E402

RECIPE = dict(relevant_set=True, fog_hides_enemy_villages=True, terrain_multi_hot=True, observation_parity=True,
              relevant_set_version=2)
AT, FOE = Position(10, 10), Position(11, 10)
OLD, MARK = enc.UNIT_FEAT_DIM_ROWS2, enc.ROWS3_ADVANCE_AT
# The types a waiting unit of each test may become, in its type's order.
OPTIONS = {"Skeleton": ["Revenant", "Deathblade"], "Dark Sorcerer": ["Lich", "Necromancer"]}


def trait_bit(row, name: str) -> float:
    return float(row[enc.PARITY_TRAIT_AT + enc.PARITY_TRAITS.index(name)])


def _waiting(attacker: str):
    """A game where side 1's `attacker` on (10, 10) has fought the Spearman
    beside it and waits for its side's choice: one experience point short
    of its cap before the fight, so the fight passes the cap whether it
    kills or not. Returns (the simulator, the waiting unit's id)."""
    from sim_test_helpers import commit_view, fresh_scenario_sim
    from test_sim_advance import _make
    sim = fresh_scenario_sim(seed=7, max_turns=10, scenario_id="multiplayer_The_Freelands")
    xpmod = int(getattr(sim.gs.global_info, "_experience_modifier", 100) or 100)
    sim.gs.map.units.clear()
    unit = _make(attacker, 1, AT.x, AT.y, 1, exp_modifier=xpmod)
    unit.current_exp = unit.max_exp - 1
    for u in (unit, _make("Spearman", 2, FOE.x, FOE.y, 2, current_hp=1, exp_modifier=xpmod),
              _make("Skeleton", 1, 20, 20, 100, is_leader=True, exp_modifier=xpmod),
              _make("Skeleton", 2, 21, 20, 101, is_leader=True, exp_modifier=xpmod)):
        sim.gs.map.units.add(u)
    sim.gs.global_info.current_side = 1
    commit_view(sim)
    sim._begin_side_turn(1)
    sim.step({"type": "attack", "start_hex": AT, "target_hex": FOE, "attack_index": 0})
    waits = sim.core.core.advance_options(1)
    assert waits is not None and list(waits[3]) == OPTIONS[attacker], f"premise: the {attacker} waits ({waits})"
    return sim, waits[0]


def _rows(cs, version: int, types):
    return cs.encode_raw(type_to_id=vocab_of(sorted(types)), faction_to_id=FACTION_IDS, unit_row_version=version,
                         **RECIPE)


def _types(sim, attacker: str) -> set:
    return {u.name for u in sim.gs.map.units} | set(OPTIONS[attacker])


def test_the_layout_adds_one_column():
    assert enc.UNIT_FEAT_DIM_ROWS3 == 342 == enc.UNIT_FEAT_DIM_ROWS2 + 1 == enc.ROWS3_ADVANCE_AT + 1
    assert enc.observation_widths(True, 3).unit_feats == 342
    assert enc.observation_widths(True, 2) is enc.ROWS2_WIDTHS
    with pytest.raises(ValueError, match="observation_parity"):
        enc.observation_widths(False, 3)
    with pytest.raises(ValueError, match="unit_row_version"):
        enc.observation_widths(True, 4)
    from helpers.pg_games import TINY_ARCH
    from tools.preencode_sequences import fresh_vocab
    from tools.sequence_setup import build_modules
    encoder, _model = build_modules(*fresh_vocab(), torch.device("cpu"), TINY_ARCH, unit_row_version=3)
    # Version 1's columns keep their projection; the added ones share one.
    assert encoder.unit_feat_proj.in_features == enc.UNIT_FEAT_DIM_PARITY
    assert encoder.unit_feat_proj2.in_features == 342 - enc.UNIT_FEAT_DIM_PARITY


def test_without_a_waiting_unit_the_rows_are_version_2s_and_the_marker_is_0():
    """Units in contact, so the fight columns are not empty, and a recruit
    list: every unit row and every recruit row is version 2's with a 0."""
    names = ["Lieutenant", "Spearman", "Mage", "Horseman"]
    data = record([("Lieutenant", 1, 0, 3, True), ("Lieutenant", 2, 19, 3, True),
                   ("Spearman", 1, 3, 3, False), ("Spearman", 2, 4, 3, False)],
                  recruits={1: ["Spearman", "Mage", "Horseman"]}, fog=False)
    cs = core_of(data)
    cs.apply_command(["init_side", 1])
    new, old = _rows(cs, 3, names), _rows(cs, 2, names)
    assert old.unit_feats[:, enc.ROWS2_FIGHT_AT:].any(), "premise: a fight's line is shown"
    for got, want in ((new.unit_feats, old.unit_feats), (new.recruit_feats, old.recruit_feats)):
        assert got.shape == (want.shape[0], enc.UNIT_FEAT_DIM_ROWS3) and want.shape[0] > 0
        assert np.array_equal(got[:, :OLD], want)
        assert not got[:, MARK].any()
    assert list(new.recruit_types) == list(old.recruit_types)


@pytest.mark.parametrize("attacker", sorted(OPTIONS))
def test_an_option_is_the_row_the_unit_has_once_it_is_chosen(attacker):
    """For each option: its row at the waiting position is, column for
    column, the unit's own row after the side chooses it, and it stands on
    the unit's hex with the marker set. The unit rows carry no marker."""
    sim, uid = _waiting(attacker)
    types = _types(sim, attacker)
    waiting = _rows(sim.core, 3, types)
    assert list(waiting.recruit_types) == OPTIONS[attacker]
    assert waiting.recruit_feats.shape == (2, enc.UNIT_FEAT_DIM_ROWS3)
    assert not waiting.unit_feats[:, MARK].any()
    for k, option in enumerate(OPTIONS[attacker]):
        row = waiting.recruit_feats[k]
        assert (int(waiting.recruit_xs[k]), int(waiting.recruit_ys[k])) == (AT.x, AT.y)
        assert row[MARK] == 1.0
        assert row[1] == 1.0, "an advancement heals the unit"
        chosen = sim.core.fork()
        chosen.apply_command(["advance", k])
        assert chosen.core.unit_export(uid)["name"] == option
        after = _rows(chosen, 3, types)
        own = after.unit_feats[list(after.unit_ids).index(uid)]
        assert own[MARK] == 0.0
        differing = np.flatnonzero(row[:OLD] != own[:OLD])
        assert differing.size == 0, f"{option}: columns {differing.tolist()} differ from the advanced unit's row"
        assert int(waiting.recruit_type_ids[k]) == int(after.unit_type_ids[list(after.unit_ids).index(uid)])


def test_an_option_shows_the_units_traits_where_version_2_shows_a_fresh_unit():
    """The waiting Skeleton is undead and each option keeps the trait; under
    version 2 the same rows are fresh units of the two types, with no trait
    and nothing that marks them."""
    sim, _uid = _waiting("Skeleton")
    types = _types(sim, "Skeleton")
    new, old = _rows(sim.core, 3, types), _rows(sim.core, 2, types)
    assert old.recruit_feats.shape == (2, enc.UNIT_FEAT_DIM_ROWS2)
    for k in range(2):
        assert trait_bit(new.recruit_feats[k], "undead") == 1.0
        assert trait_bit(old.recruit_feats[k], "undead") == 0.0
    # The rest of the encoding is the same position's.
    assert np.array_equal(new.unit_feats[:, :OLD], old.unit_feats)
    assert np.array_equal(new.recruit_type_ids, old.recruit_type_ids)


def test_the_lich_option_is_undead_and_the_necromancer_option_is_not():
    """The user's example (2026-12-04): a trait added by levelling up shows
    on the option that adds it. Both options keep the Dark Sorcerer's own
    traits and are of level 3."""
    sim, uid = _waiting("Dark Sorcerer")
    own_traits = [t for t in sim.core.core.unit_export(uid)["traits"] if t in enc.PARITY_TRAITS]
    assert own_traits and "undead" not in own_traits, f"premise: a living unit with traits ({own_traits})"
    raw = _rows(sim.core, 3, _types(sim, "Dark Sorcerer"))
    lich, necromancer = raw.recruit_feats
    assert trait_bit(lich, "undead") == 1.0 and trait_bit(necromancer, "undead") == 0.0
    for row in (lich, necromancer):
        assert all(trait_bit(row, t) == 1.0 for t in own_traits)
        assert row[enc.ROWS2_LEVEL_AT] == np.float32(3 / enc.LEVEL_NORM)
        assert row[MARK] == 1.0


def test_a_version_3_network_plays_and_passes_games_with_choices(tmp_path):
    """At 10% experience units level up within a few fights. A tiny network
    of version 3 whose added columns weigh (their projection is drawn, not
    left at zero) plays such games through the inference server, and the
    gradient pass reproduces every probability the players logged: the
    server and the pass read the same rows, the options' included."""
    import json
    from unittest import mock
    import tools.elo_eval_game as eg
    import tools.pg_game_pass as gp
    import wesnoth_ai.rules.scenario_pool as pool
    from helpers.pg_games import TINY_ARCH, save_network, selfplay_games
    from tools.game_record import read_records
    from tools.preencode_sequences import fresh_vocab
    from tools.sequence_setup import build_modules

    real = pool.build_scenario_gamestate

    def quick(setup, **kw):
        return real(setup, **{"experience_modifier": 10, **kw})

    torch.manual_seed(4)
    vocab = fresh_vocab()
    encoder, model = build_modules(*vocab, torch.device("cpu"), TINY_ARCH, unit_row_version=3)
    torch.nn.init.normal_(encoder.unit_feat_proj2.weight, std=0.5)
    checkpoint = save_network(tmp_path / "pi.pt", vocab, encoder.eval(), model.eval())
    assert torch.load(checkpoint, weights_only=True)["unit_row_version"] == 3
    games = tmp_path / "games"
    with mock.patch.object(pool, "build_scenario_gamestate", quick), \
            mock.patch.object(eg, "build_scenario_gamestate", quick):
        records = selfplay_games(checkpoint, games, [(1, 13), (2, 7), (1, 47), (2, 52)], max_turns=14)
        choices = 0
        for path in records.values():
            [rec] = list(read_records(path))
            commands = rec["commands"]
            choices += sum(1 for d in rec["decisions"]
                           if not d.get("refused") and commands[d["cmd"]][0] == "advance")
        assert choices >= 3, f"only {choices} advancement choices in four games: the fixture tests nothing"
        grad = tmp_path / "grad.pt"
        assert gp.main(["--checkpoint", str(checkpoint), "--games", str(games), "--out", str(grad),
                        "--device", "cpu", "--workers", "0"]) == 0
    replay = json.loads(grad.with_suffix(".json").read_text(encoding="utf-8"))["replay"]
    assert replay["half_mean_square"] < 1e-9, replay
