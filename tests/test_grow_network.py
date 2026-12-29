"""A grown network plays as its source (tools/grow_network.py): the same scores and win estimates, and a memory that holds
the source's, turn after turn. And its copies part: no two units of a layer have the same gradient."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from test_turn_form import CPU, NEAR, _read, _suite, _turns, pytestmark  # noqa: E402, F401
from tools.grow_network import grow_checkpoint  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from wesnoth_ai.checkpoint_structure import checkpoint_structure  # noqa: E402
from wesnoth_ai.model_output import target_logits_for, weapon_logits_for  # noqa: E402

STRUCTURE = {"unit_row_version": 3, "weapon_target": 8, "turn_form": NEAR}


def _source():
    """A tiny network whose every weight is set, and its checkpoint."""
    from helpers import pg_games
    vocab, encoder, model = pg_games.tiny_network(4, **STRUCTURE)
    draw = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for m in (encoder, model):
            for p in m.parameters():
                if not p.any():
                    p.normal_(std=0.1, generator=draw)
    ck = {"arch": dict(pg_games.TINY_ARCH), **checkpoint_structure(model, encoder), "model_state": model.state_dict(),
          "encoder_state": encoder.state_dict(), "unit_type_to_id": dict(vocab[0]), "faction_to_id": dict(vocab[1])}
    return ck, encoder, model


def _scores(out):
    """Every score of every decision that a policy or a win estimate is made from."""
    for i, (U, R, H) in enumerate(out.sizes):
        A = U + R + 1
        yield out.actor_logits[i, :A], out.type_logits[i, :A], out.value_logits[i]
        yield (target_logits_for(out, torch.full((A,), i), torch.arange(A))[:, :H],)
        actor, target = (x.reshape(-1) for x in torch.meshgrid(torch.arange(A), torch.arange(0, H, 5), indexing="ij"))
        yield (weapon_logits_for(out, torch.full_like(actor, i), actor, target),)


@pytest.mark.parametrize("times,distance", [(2, False), (3, True)])
def test_a_grown_network_plays_as_its_source(times, distance):
    ck, encoder, model = _source()
    wide_ck = grow_checkpoint(ck, times, seed=7, attention_distance=distance)
    wide_encoder, wide = network_of(wide_ck, CPU)
    assert wide.d_model == times * model.d_model and wide.attention_distance == distance
    turns = sorted(_turns(_suite().games, unit_row_version=3), key=len)[-4:]
    memory = model.initial_memory(64).detach().expand(2, -1, -1)
    copies = wide.initial_memory(64).detach().expand(2, -1, -1)
    for pair in (turns[:2], turns[2:]):                 # the second turns read the memory that the first ones left
        a, memory, _ = _read(encoder, model, pair, memory)
        b, copies, _ = _read(wide_encoder, wide, pair, copies)
        assert torch.allclose(copies, memory.repeat(1, 1, times), atol=2e-5)
        assert a.sizes == b.sizes
        for x, y in zip(_scores(a), _scores(b)):
            for s, t in zip(x, y):
                assert torch.allclose(s, t, atol=5e-5, rtol=5e-5)
        copies = memory.repeat(1, 1, times)


def test_the_copies_of_a_unit_part():
    from wesnoth_ai.memory import MemoryBatch
    from wesnoth_ai.turn_form import layout_of, turn_index, whole_turn
    ck, _, _ = _source()
    encoder, model = network_of(grow_checkpoint(ck, 2, seed=7), CPU)
    turn = max(_turns(_suite().games, unit_row_version=3), key=len)
    rows = whole_turn([p.raw for p in turn], NEAR)
    out, _ = model.forward_turns(encoder.embed_staged(encoder.stage_raws(rows.raws, device=CPU)),
                                 turn_index(layout_of([rows], 64, closing=True), CPU),
                                 MemoryBatch(padded=model.initial_memory(64).detach()[None], counts=[64]))
    torch.stack([x.logsumexp(-1).sum() for some in _scores(out) for x in some]).sum().backward()
    for name, p in model.encoder.named_parameters():
        if name.endswith(("linear1.weight", "linear2.weight", "out_proj.weight")):
            one, other = p.grad.chunk(2)
            assert float((one - other).norm()) > 0.1 * float(one.norm()), name
            assert float(p.grad[p == 0].abs().max()) > 0, name                 # and the weights that were 0 learn


def test_it_refuses_what_it_does_not_know():
    ck, _, _ = _source()
    with pytest.raises(ValueError, match="2 times or more"):
        grow_checkpoint(ck, 1, seed=1)
    with pytest.raises(ValueError, match="no place for"):
        grow_checkpoint({**ck, "model_state": {**ck["model_state"], "another_head.weight": torch.zeros(1)}}, 2, seed=1)
    assert np.isclose(ck["model_state"]["actor_head.weight"].abs().sum(),
                      grow_checkpoint(ck, 2, seed=1)["model_state"]["actor_head.weight"].abs().sum())
