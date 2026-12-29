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
        enc.observation_widths(True, enc.UNIT_ROW_VERSIONS[-1] + 1)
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


# ---------------------------------------------------------------------------
# A checkpoint of version 2 widened to version 3
# ---------------------------------------------------------------------------

HEADS = ("actor_logits", "type_logits", "target_logits", "weapon_logits", "value_logits")


def _loud_version_2(tmp_path):
    """A tiny checkpoint of version 2 whose added columns weigh: version 1
    widened, then the added projection drawn."""
    from helpers.pg_games import save_network, tiny_network
    from tools.widen_unit_rows import NEW_WEIGHT, widen
    vocab, encoder, model = tiny_network()
    quiet = tmp_path / "pi2_quiet.pt"
    widen(save_network(tmp_path / "pi1.pt", vocab, encoder, model), quiet)
    ck = torch.load(quiet, map_location="cpu", weights_only=True)
    torch.manual_seed(7)
    ck["encoder_state"][NEW_WEIGHT] = 0.3 * torch.randn_like(ck["encoder_state"][NEW_WEIGHT])
    loud = tmp_path / "pi2.pt"
    torch.save(ck, loud)
    return loud


def _largest_move(out_a, out_b) -> float:
    """The largest difference between two outputs over the heads' finite
    entries."""
    worst = 0.0
    for name in HEADS:
        a, b = getattr(out_a, name), getattr(out_b, name)
        both = torch.isfinite(a) & torch.isfinite(b)
        assert torch.equal(torch.isfinite(a), torch.isfinite(b)), name
        if both.any():
            worst = max(worst, float((a[both] - b[both]).abs().max()))
    return worst


def test_a_checkpoint_widened_to_version_3_is_its_source_where_no_unit_waits(tmp_path):
    """The widened checkpoint holds the source's weights and one more
    column of the added projection, at zero. Where no unit waits for its
    side's choice it gives the source's output: the rows are version 2's
    with a 0. Where one waits, the options' rows are the unit as it would
    become, and the output moves by what the old weights read in them.
    The widening names its source and the widening before it, and a
    checkpoint of the last version is refused."""
    from helpers.pg_games import SLOTS, initial_forward
    from tools.eval_provenance import file_sha256
    from tools.pg_pass import load_network
    from tools.widen_unit_rows import NEW_WEIGHT, WidenRefused, widen
    source = _loud_version_2(tmp_path)
    wide = tmp_path / "pi3.pt"
    rec = widen(source, wide)
    assert (rec["from_version"], rec["to_version"]) == (2, 3)
    assert (rec["from_columns"], rec["to_columns"]) == (enc.UNIT_FEAT_DIM_ROWS2, enc.UNIT_FEAT_DIM_ROWS3)
    old = torch.load(source, map_location="cpu", weights_only=True)
    new = torch.load(wide, map_location="cpu", weights_only=True)
    assert new["unit_row_version"] == 3 and new["unit_rows_widened"]["base_sha256"] == file_sha256(source)
    assert new["unit_rows_widened"]["earlier"] == old["unit_rows_widened"]
    added = new["encoder_state"][NEW_WEIGHT]
    assert added.shape == (old["encoder_state"][NEW_WEIGHT].shape[0],
                           enc.UNIT_FEAT_DIM_ROWS3 - enc.UNIT_FEAT_DIM_PARITY)
    assert torch.equal(added[:, :-1], old["encoder_state"][NEW_WEIGHT]) and not added[:, -1].any()
    for part in ("encoder_state", "model_state"):
        assert list(new[part]) == list(old[part])
        for name, weight in old[part].items():
            if name != NEW_WEIGHT:
                assert torch.equal(new[part][name], weight), name
    assert widen(wide, tmp_path / "again.pt")["to_version"] == 5
    with pytest.raises(WidenRefused, match="version 5"):
        widen(tmp_path / "again.pt", tmp_path / "last.pt")

    cpu = torch.device("cpu")
    enc2, model2 = load_network(source, cpu)
    enc3, model3 = load_network(wide, cpu)
    assert (enc2.unit_row_version, enc3.unit_row_version) == (2, 3)
    vocab = dict(type_to_id=enc2.unit_type_to_id, faction_to_id=enc2.faction_to_id)

    def outputs(cs):
        with torch.no_grad():
            return (initial_forward(model2, enc2, [cs.encode_raw(unit_row_version=2, **vocab, **RECIPE)], SLOTS),
                    initial_forward(model3, enc3, [cs.encode_raw(unit_row_version=3, **vocab, **RECIPE)], SLOTS))

    quiet = core_of(record([("Lieutenant", 1, 0, 3, True), ("Lieutenant", 2, 19, 3, True),
                            ("Spearman", 1, 3, 3, False), ("Spearman", 2, 4, 3, False)],
                           recruits={1: ["Spearman", "Mage", "Horseman"]}, fog=False))
    quiet.apply_command(["init_side", 1])
    # One more column of zeros in a matrix product may reorder its sums: equal to rounding.
    assert _largest_move(*outputs(quiet)) < 1e-5
    sim, _unit = _waiting("Dark Sorcerer")
    assert _largest_move(*outputs(sim.core)) > 1e-3, "the options' rows changed, and the network reads them"


def test_the_optimizer_state_follows_a_checkpoint_to_version_3(tmp_path):
    """A round of the loop's tools at version 2 (games, pass, one Adam
    step), the stepped checkpoint and its optimizer state widened, then a
    round at version 3 from the carried state. The projection's moments
    gain the new column at zero and its step count stays, so the step
    after the widening is every parameter's second; the pass of the
    version-3 games reproduces the players' logged probabilities."""
    import json
    from helpers.pg_games import selfplay_games
    import tools.pg_game_pass as gp
    from tools.eval_provenance import file_sha256
    from tools.pg_adam_step import adam_step
    from tools.widen_unit_rows import PARAMETER, WidenRefused, widen, widen_state
    lr = 1e-5

    def round_of(theta, name, state=None):
        games = tmp_path / f"games_{name}"
        selfplay_games(theta, games, [(1, 13), (2, 7)])
        grad = tmp_path / f"grad_{name}.pt"
        assert gp.main(["--checkpoint", str(theta), "--games", str(games), "--out", str(grad), "--device", "cpu",
                        "--workers", "0"]) == 0
        replay = json.loads(grad.with_suffix(".json").read_text(encoding="utf-8"))["replay"]
        assert replay["half_mean_square"] < 1e-9, replay
        out, state_out = tmp_path / f"pi_{name}.pt", tmp_path / f"adam_{name}.pt"
        return out, state_out, adam_step(theta, grad, state, lr, out, state_out)

    theta1, adam1, _step1 = round_of(_loud_version_2(tmp_path), "a")
    wide, wide_state = tmp_path / "pi_wide.pt", tmp_path / "adam_wide.pt"
    rec = widen(theta1, wide, adam1, wide_state)
    assert rec["state"]["step"] == 1
    before = torch.load(adam1, map_location="cpu", weights_only=True)
    state = torch.load(wide_state, map_location="cpu", weights_only=True)
    assert state["checkpoint_sha256"] == file_sha256(wide) == rec["checkpoint_sha256"]
    assert state["names"] == list(before["names"]) and state["step"] == before["step"]
    index = state["names"].index(PARAMETER)
    assert set(state["optimizer"]["state"]) == set(before["optimizer"]["state"])
    for key in ("exp_avg", "exp_avg_sq"):
        got, want = state["optimizer"]["state"][index][key], before["optimizer"]["state"][index][key]
        assert got.shape == (want.shape[0], want.shape[1] + 1)
        assert torch.equal(got[:, :-1], want) and not got[:, -1].any() and want.any()
    assert int(state["optimizer"]["state"][index]["step"]) == 1
    with pytest.raises(WidenRefused, match="does not continue"):
        widen_state(before, "0" * 64, "", version=2)

    theta2, adam2, step2 = round_of(wide, "b", wide_state)
    assert step2["step"] == 2
    stepped = torch.load(theta2, map_location="cpu", weights_only=True)
    assert stepped["unit_row_version"] == 3
    weight = stepped["encoder_state"]["unit_feat_proj2.weight"]
    source = torch.load(wide, map_location="cpu", weights_only=True)["encoder_state"]["unit_feat_proj2.weight"]
    assert weight.shape == source.shape and bool(torch.isfinite(weight).all())
    assert (weight[:, :-1] - source[:, :-1]).abs().max() > 0, "the projection trains on"
    after = torch.load(adam2, map_location="cpu", weights_only=True)["optimizer"]["state"]
    assert int(after[index]["step"]) == 2 and int(after[0]["step"]) == 2
