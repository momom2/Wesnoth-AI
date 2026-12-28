"""Self-play's pass for a network that reads a side's turn as one sequence
(tools/turn_walk.py): its gradient is that of each decision taken as the
player took it, however the game-sides are grouped and the turns split into
forwards, and the command makes the file the Adam step reads."""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai import game_core as gc  # noqa: E402

pytestmark = pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def games(tmp_path_factory):
    """The two games with a winner each, so that every side has a result."""
    from helpers.pg_games import played_turn_games
    from test_pg_game_pass import with_results
    played = played_turn_games()
    records, z = with_results(played.records, dict(zip(sorted(played.records), ("win", "loss"))),
                              tmp_path_factory.mktemp("turn_walk") / "games")
    return played, records, z


def _pass(played, records, rows=None, **config):
    from tools.pg_game_pass import GamePass, GamePassConfig
    made = GamePass(played.checkpoint, records, CPU, GamePassConfig(**config))
    if rows is not None:
        made.turns.rows = rows
    return made.run()


def _reference(played, records, z, lam):
    """The same gradient with every decision forwarded as the player did,
    alone at the end of its turn so far, by code of its own; divided by the
    game-sides."""
    from test_pg_game_pass import _blend
    from tools.pg_pass import head_shapes, load_network
    from tools.pg_positions import positions_of, read_record
    from wesnoth_ai.memory import MemoryBatch
    from wesnoth_ai.param_groups import group_of, named_model_parameters
    from wesnoth_ai.pg_loss import action_log_probs, stage_actions, value_cross_entropy
    from wesnoth_ai.turn_form import layout_of, turn_index, whole_turn
    encoder, model = load_network(played.checkpoint, CPU)
    policy, value, sides = torch.zeros(()), torch.zeros(()), 0

    def read(turn, memory, closing):
        rows = [whole_turn([p.raw for p in turn])]
        layout = layout_of(rows, 64, closing=closing, last_only=True)
        out, written = model.forward_turns(encoder.embed_staged(encoder.stage_raws(rows[0].raws, device=CPU)),
                                           turn_index(layout, CPU), MemoryBatch(padded=memory, counts=[64]))
        return out, written, layout

    for game, path in records.items():
        for side, rows in positions_of(read_record(path), *played.vocab, game=game).sides.items():
            sides += 1
            weights = iter(_blend([p.v for p in rows], z[(game, side)], lam))
            memory = model.initial_memory(64)[None]
            for _, group in itertools.groupby(rows, key=lambda p: p.turn):
                turn = list(group)
                for d, p in enumerate(turn):
                    out, _, layout = read(turn[:d + 1], memory, closing=False)
                    batch = stage_actions([0], [p.masks], [p.action], layout.A_max, layout.H_max, *head_shapes(model), CPU)
                    policy = policy + next(weights) * action_log_probs(out, batch)[0]
                    value = value - value_cross_entropy(out.value_logits.float(), torch.tensor([z[(game, side)]]))[0]
                memory = read(turn, memory, closing=True)[1]
    named = named_model_parameters(model, encoder)
    params = [p for _, p in named]
    of_policy = torch.autograd.grad(policy, params, allow_unused=True, retain_graph=True)
    of_value = torch.autograd.grad(value, params, allow_unused=True)
    out = {}
    for (n, p), a, b in zip(named, of_policy, of_value):
        g = torch.zeros_like(p) if a is None else a
        out[n] = (g + b if group_of(n) == "value_head" and b is not None else g) / sides
    return out


def test_the_pass_is_the_gradient_of_each_decision_as_it_was_played(games):
    from test_pg_game_pass import _flat
    played, records, z = games
    whole = _pass(played, records, lam=0.95, streams=8, group_decisions=10 ** 6)
    names = whole["names"]
    want = _flat(_reference(played, records, z, 0.95), names)
    got = _flat(whole["total"], names)
    near = dict(rtol=2e-4, atol=2e-6 * float(want.abs().max()))
    assert want.norm() > 0 and torch.allclose(got, want, **near)
    assert "turn_age_embed.weight" in " ".join(names) and len(whole["groups"]) == 1
    assert whole["game_sides"] == 4 and whole["shadow"] == 2 and whole["finite"]
    assert whole["replay"]["max_abs"] < 1e-3 and whole["replay"]["kl"] < 1e-5
    assert {"trunk", "actor_head", "value_head", "memory_write"} <= set(whole["norm_by_group"])
    # A side a group, each turn taken again in the backward pass; then every turn of the group in a forward of its own.
    for split in (dict(streams=1, group_decisions=1, recompute=True), dict(rows=1, streams=8, recompute=True)):
        other = _pass(played, records, lam=0.95, **split)
        assert torch.allclose(_flat(other["total"], names), got, **near)
        assert other["decisions"] == whole["decisions"] and other["replay"]["max_abs"] < 1e-3
    assert len(other["groups"]) == 1 and other["groups"][0]["steps"] > 2 * whole["groups"][0]["steps"]


def test_the_command_writes_what_the_adam_step_reads(games, tmp_path):
    from tools.pg_adam_step import main as adam_step
    from tools.pg_game_pass import main
    played, records, _ = games
    folder = next(iter(records.values())).parent
    grad, taught = tmp_path / "grad.pt", tmp_path / "pi.pt"
    common = ["--checkpoint", str(played.checkpoint), "--games", str(folder), "--out", str(grad), "--device", "cpu"]
    with pytest.raises(ValueError, match="keeps no memories"):
        main([*common, "--played-memories"])
    assert main([*common, "--lam", "0.95", "--both-estimates"]) == 0
    assert json.loads(grad.with_suffix(".json").read_text(encoding="utf-8"))["decisions"] > 0
    assert adam_step(["--checkpoint", str(played.checkpoint), "--grad", str(grad), "--out", str(taught),
                      "--state-out", str(tmp_path / "adam.pt"), "--lr", "1e-3"]) == 0
    old, new = (torch.load(p, map_location="cpu", weights_only=True) for p in (played.checkpoint, taught))
    assert new["turn_form"] is True
    assert not torch.equal(old["model_state"]["turn_age_embed.weight"], new["model_state"]["turn_age_embed.weight"])
