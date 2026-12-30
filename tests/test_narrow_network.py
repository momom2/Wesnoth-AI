"""A narrowed network (tools/narrow_network.py) plays as its source: what it leaves out was never on, or stands at its mean."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from tools.eval_players import _load_policy  # noqa: E402
from tools.narrow_network import most_used, narrow_checkpoint, narrowed  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.sequence_setup import shape_of  # noqa: E402
from wesnoth_ai import game_core as gc  # noqa: E402

CPU = torch.device("cpu")


def test_a_layer_keeps_what_every_kind_of_row_needs():
    """Each kind of row counts by its own spread, however few or small its rows are."""
    spread = torch.tensor([[90.0, 9.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.97, 0.03, 0.0]], dtype=torch.float64)
    assert most_used(spread, lost=0.02, step=1).tolist() == [0, 1, 3, 4]
    assert most_used(spread, lost=0.05, step=1).tolist() == [0, 1, 3]
    assert most_used(spread, lost=0.05, step=2).tolist() == [0, 1, 3, 4]            # filled up with the next most used
    assert most_used(spread, lost=0.0, step=1).tolist() == [0, 1, 2, 3, 4]
    assert most_used(spread, lost=0.0, step=4).tolist() == [0, 1, 2, 3, 4, 5]       # no wider than the layer was


def _checkpoint(hidden):
    """A tiny network of two layers, `hidden` its hidden widths, and its checkpoint."""
    from helpers import pg_games
    from tools.preencode_sequences import fresh_vocab
    from tools.sequence_setup import build_modules
    from wesnoth_ai.checkpoint_structure import checkpoint_structure
    torch.manual_seed(4)
    vocab, arch = fresh_vocab(), {**pg_games.TINY_ARCH, "num_layers": 2, "d_ff": hidden}
    encoder, model = build_modules(*vocab, CPU, arch, turn_form=1)
    return {"arch": arch, **checkpoint_structure(model, encoder), "model_state": model.state_dict(),
            "encoder_state": encoder.state_dict(), "unit_type_to_id": dict(vocab[0]), "faction_to_id": dict(vocab[1])}


def test_a_neuron_that_is_left_out_stands_at_its_mean():
    ck = _checkpoint([24, 40])
    layers = network_of(ck, CPU)[1].encoder.layers
    kept = [torch.tensor([0, 3, 4, 23]), torch.arange(0, 40, 2)]
    means = [torch.rand(24, dtype=torch.float64), torch.rand(40, dtype=torch.float64)]
    out = narrowed(ck, kept, means)
    assert shape_of(out)["d_ff"] == [4, 20] and shape_of(ck)["d_ff"] == [24, 40]
    rows = torch.randn(50, 32)
    for layer, narrow, on, mean in zip(layers, network_of(out, CPU)[1].encoder.layers, kept, means):
        f = layer.linear1(rows).relu()
        held = mean.float().expand_as(f).clone()
        held[:, on] = f[:, on]
        assert torch.allclose(narrow.linear2(narrow.linear1(rows).relu()), layer.linear2(held), atol=1e-5)


@pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")
def test_a_network_without_the_neurons_it_never_uses_plays_the_same(tmp_path):
    from helpers.pg_games import played_turn_games
    played = played_turn_games(1)
    ck = torch.load(played.checkpoint, map_location="cpu", weights_only=True)
    dead = torch.arange(0, 64, 3)
    ck["model_state"]["encoder.layers.0.linear1.bias"][dead] = -1e4
    out = narrow_checkpoint(ck, played.records, lost=0.0, sides=1, check_sides=1, step=1)
    told, width = out["narrowed"], out["arch"]["d_ff"][0]
    assert width == 64 - told["never_on"][0] <= 64 - len(dead) and told["from"] == [64]
    assert told["decisions"] and told["check_decisions"] and min(told["rows"]) > 0
    assert abs(told["kl"]) < 1e-9 and abs(told["value_kl"]) < 1e-9
    less = narrow_checkpoint(ck, played.records, lost=0.2, sides=1, check_sides=1, step=1)
    assert less["arch"]["d_ff"][0] < width and less["narrowed"]["kl"] > 1e-9
    # The players' loader builds the layers at their own widths.
    path = tmp_path / "narrow.pt"
    torch.save(out, path)
    policy = _load_policy(path, CPU, "narrow")
    assert [layer.linear1.out_features for layer in policy._inference_model.encoder.layers] == [width]
