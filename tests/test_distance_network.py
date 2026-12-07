"""A network with the attention's distance term (wesnoth_ai/model.py,
`attention_distance`; wesnoth_ai/attention_distance.py;
docs/large_network_prereg_20261204.md).

These tests pin, on the CPU: a network given the term at zero is the
network without it; with the table away from zero each token carries the
place of its own hex, whichever way its state reaches the trunk, and the
batched, the padded and the single-state forwards give one output; the
loop's tools play such a network and their pass reproduces the players'
probabilities and trains the table; and the trunks that carry no such term
refuse the network, as a policy of another structure refuses its
checkpoint. The RX 6600's kernels are checked in tests/test_hip_distance.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wesnoth_ai import attention_distance as ad  # noqa: E402
from wesnoth_ai.game_core import game_core_class  # noqa: E402

pytestmark = pytest.mark.skipif(game_core_class() is None, reason="wesnoth_core.GameCore not available")

CPU = torch.device("cpu")
FIELDS = ("actor_logits", "type_logits", "target_logits", "weapon_logits", "value_logits", "belief_logits")


def _tiny(distance: bool, seed: int = 4):
    """(vocabularies, encoder, model) of the recipe's tiny network, with
    the distance term or without."""
    from helpers.pg_games import TINY_ARCH
    from tools.preencode_sequences import fresh_vocab
    from tools.sequence_setup import build_modules
    torch.manual_seed(seed)
    vocab = fresh_vocab()
    encoder, model = build_modules(*vocab, CPU, TINY_ARCH, attention_distance=distance)
    return vocab, encoder.eval(), model.eval()


def _loud(model) -> None:
    """The table away from zero, so the term moves the attention."""
    with torch.no_grad():
        model.distance_table.copy_(1.5 * torch.randn(model.distance_table.shape,
                                                     generator=torch.Generator().manual_seed(7)))


def _loud_checkpoint(tmp_path: Path) -> Path:
    from helpers.pg_games import save_network
    vocab, encoder, model = _tiny(True)
    _loud(model)
    return save_network(tmp_path / "pi_distance.pt", vocab, encoder, model)


def _positions(checkpoint: Path, games_dir: Path, limit: int = 10):
    """(encoder, model) of `checkpoint` and the raw encodings before the
    first commands of a game it plays."""
    from helpers.pg_games import command_positions, selfplay_games
    from tools.pg_pass import load_network
    encoder, model = load_network(checkpoint, CPU)
    records = selfplay_games(checkpoint, games_dir, [(1, 13)])
    vocab = (encoder.unit_type_to_id, encoder.faction_to_id)
    raws = [raw for raw, _masks in command_positions(next(iter(records.values())), vocab, limit=limit)]
    assert len(raws) >= 6
    return encoder, model, raws


def _embedded(model, encoder, raws, **kw):
    from helpers.pg_games import SLOTS
    staged = encoder.stage_raws(list(raws), device=CPU)
    memory = [model.initial_memory(SLOTS) for _ in raws]
    return model.forward_embedded(encoder.embed_staged(staged), memory=memory, **kw)


def _worst(a, b) -> float:
    return max(float((getattr(a, f).float() - getattr(b, f).float()).abs().max()) for f in FIELDS)


def test_a_network_given_the_term_at_zero_is_the_network_without_it(tmp_path):
    """The same seed builds the same weights, the table apart and zero; on
    played positions the packed trunk gives the same output with the zero
    term as without one, to the rounding of the attention's two routes (a
    score plus zero is the score, but torch's attention with a mask is not
    its attention without one, operation for operation)."""
    from helpers.pg_games import save_network
    vocab, enc0, model0 = _tiny(False)
    _, enc1, model1 = _tiny(True)
    s0, s1 = model0.state_dict(), model1.state_dict()
    assert sorted(set(s1) - set(s0)) == ["distance_table"] and not set(s0) - set(s1)
    assert tuple(s1["distance_table"].shape) == (2, ad.DISTANCE_ENTRIES) and not s1["distance_table"].any()
    assert all(torch.equal(s0[name], s1[name]) for name in s0)
    assert all(torch.equal(a, b) for a, b in zip(enc0.state_dict().values(), enc1.state_dict().values()))
    _enc, _model, raws = _positions(save_network(tmp_path / "pi0.pt", vocab, enc0, model0), tmp_path / "games")
    with torch.no_grad():
        without = _embedded(model0, enc0, raws, packed=True)
        with_zero = _embedded(model1, enc1, raws)
    assert _worst(without, with_zero) < 1e-5


def test_each_token_carries_the_place_of_its_own_hex(tmp_path, monkeypatch):
    """The codes that reach the trunk, token by token in the packed order,
    against the state's own positions, for the batched forward (stream rows)
    and the padded one (EncodedStates): a hex, a unit and a sighting on
    their hex, a recruit option on its side's leader's hex, the memory, the
    global token and the end-of-turn token nowhere; and the entry of a pair
    of placed tokens is the engine's distance between their hexes."""
    from helpers.pg_games import SLOTS
    from wesnoth_ai.model_output import TokenKind
    encoder, model, raws = _positions(_loud_checkpoint(tmp_path), tmp_path / "games")
    seen = []
    layers = model._distance_layers

    def spy(x, index, distance):
        seen.append((index, distance))
        return layers(x, index, distance)
    monkeypatch.setattr(model, "_distance_layers", spy)
    with torch.no_grad():
        _embedded(model, encoder, raws)
        model.forward_padded([encoder.encode_from_raw(raw) for raw in raws],
                             memory=[model.initial_memory(SLOTS) for _ in raws])
    assert len(seen) == 2

    def code(x: int, y: int) -> int:                 # the definition, in Python's integers
        return ((y - x // 2) << 16) | (x & 0xFFFF)

    placed_kinds = {int(TokenKind.HEX), int(TokenKind.UNIT), int(TokenKind.RECRUIT), int(TokenKind.SIGHTING)}
    recruit_rows = 0
    for index, distance in seen:
        assert distance.table is model.distance_table
        assert distance.places.shape[0] == index.cu_host[-1] == index.kind.shape[0]
        for b, (raw, lo, hi) in enumerate(zip(raws, index.cu_host[:-1], index.cu_host[1:])):
            where = ([(p.x, p.y) for p in raw.hex_positions] + [(p.x, p.y) for p in raw.unit_positions]
                     + list(zip(raw.recruit_xs.tolist(), raw.recruit_ys.tolist()))
                     + list(zip(raw.sight_xs.tolist(), raw.sight_ys.tolist())) + [None] * (SLOTS + 2))
            assert hi - lo == len(where), b
            # The recruit rows of a state stand together, on a unit of the side to move: its leader.
            spots = set(zip(raw.recruit_xs.tolist(), raw.recruit_ys.tolist()))
            assert len(spots) <= 1 and spots <= {(p.x, p.y) for p in raw.unit_positions}, b
            recruit_rows += len(raw.recruit_types)
            got = distance.places[lo:hi].tolist()
            assert got == [ad.NO_PLACE_CODE if p is None else code(*p) for p in where], b
            kinds = index.kind[lo:hi].tolist()
            assert [k in placed_kinds for k in kinds] == [p is not None for p in where], b
            entries = ad.pair_entries(distance.places[lo:hi])
            pairs = torch.randint(0, hi - lo, (400, 2), generator=torch.Generator().manual_seed(b)).tolist()
            for i, j in pairs:
                want = (ad.NO_PLACE if where[i] is None or where[j] is None
                        else min(ad.hex_distance(*where[i], *where[j]), ad.FAR))
                assert int(entries[i, j]) == want, (b, i, j)
    assert any(len(raw.unit_positions) >= 2 for raw in raws), "premise: states with units"
    assert recruit_rows > 0, "premise: states with recruit options"


def test_every_forward_gives_one_output_and_the_term_moves_it(tmp_path):
    """With the table away from zero: the batched forward on stream rows,
    the padded forward on EncodedStates and the single-state forward agree,
    and the output is not the one of the same network with its table at
    zero."""
    from helpers.pg_games import SLOTS
    encoder, model, raws = _positions(_loud_checkpoint(tmp_path), tmp_path / "games")
    memory = [model.initial_memory(SLOTS) for _ in raws]
    with torch.no_grad():
        batched = _embedded(model, encoder, raws)
        encs = [encoder.encode_from_raw(raw) for raw in raws]
        padded = model.forward_padded(encs, memory=memory)
        assert _worst(batched, padded) < 1e-5
        for b, enc in enumerate(encs):
            single = model(enc, memory=memory[b])
            ref = padded.sample(b)
            for name in ("actor_logits", "type_logits", "target_logits", "weapon_logits", "value_logits"):
                assert torch.allclose(getattr(single, name), getattr(ref, name), atol=1e-5), (b, name)
        quiet = torch.zeros_like(model.distance_table)
        loud = model.distance_table.detach().clone()
        model.distance_table.copy_(quiet)
        silent = _embedded(model, encoder, raws)
        model.distance_table.copy_(loud)
    assert _worst(batched, silent) > 1e-2, "the term barely moves the output"


def test_the_loops_tools_play_and_pass_a_network_with_the_term(tmp_path):
    """Games played through the inference server by a network with a loud
    table; the gradient pass reproduces the probabilities the players logged
    (its exact check) and gives the table a gradient; one Adam step moves
    the table, and the stepped checkpoint keeps its structure."""
    import json
    from helpers.pg_games import selfplay_games
    import tools.pg_game_pass as gp
    from tools.eval_players import peek_checkpoint_arch
    from tools.pg_adam_step import adam_step
    loud = _loud_checkpoint(tmp_path)
    assert peek_checkpoint_arch(loud)["attention_distance"] is True
    games = tmp_path / "games"
    selfplay_games(loud, games, [(1, 13), (2, 47)])
    grad = tmp_path / "grad.pt"
    assert gp.main(["--checkpoint", str(loud), "--games", str(games), "--out", str(grad), "--device", "cpu",
                    "--workers", "0"]) == 0
    replay = json.loads(grad.with_suffix(".json").read_text(encoding="utf-8"))["replay"]
    assert replay["half_mean_square"] < 1e-9, replay
    total = torch.load(grad, map_location="cpu", weights_only=True)["total"]
    assert float(total["model.distance_table"].abs().max()) > 0, "the table gets a gradient"
    stepped = tmp_path / "pi_stepped.pt"
    adam_step(loud, grad, None, 1e-5, stepped, tmp_path / "adam.pt")
    before = torch.load(loud, map_location="cpu", weights_only=True)
    after = torch.load(stepped, map_location="cpu", weights_only=True)
    assert after["attention_distance"] is True
    moved = (after["model_state"]["distance_table"] - before["model_state"]["distance_table"]).abs()
    # Adam's first step is the learning rate; fp32 holds an entry near 1.5 to about 1e-7.
    assert 0 < float(moved.max()) < 1.1e-5


def test_the_trunks_without_the_term_refuse_the_network_and_structures_do_not_mix(tmp_path):
    from helpers.pg_games import SLOTS, save_network
    from tools.eval_players import peek_checkpoint_arch
    from wesnoth_ai.graphed_serve import GraphedServe
    from wesnoth_ai.padded_streams import pad_encoded_streams, pad_sighting_streams
    from wesnoth_ai.transformer_policy import TransformerPolicy
    from wesnoth_ai.trunk_modes import TrunkMode
    loud = _loud_checkpoint(tmp_path)
    encoder, model, raws = _positions(loud, tmp_path / "games", limit=6)
    with torch.no_grad():
        with pytest.raises(NotImplementedError, match="packed trunk"):
            _embedded(model, encoder, raws, packed=False)
        encs = [encoder.encode_from_raw(raw) for raw in raws]
        sighting, counts = pad_sighting_streams(encs, model.d_model)
        memory = [model.initial_memory(SLOTS) for _ in raws]
        with pytest.raises(ValueError, match="places"):                    # padded streams without their places
            model.forward_streams(*pad_encoded_streams(encs, model.d_model), sighting_batch=sighting,
                                  sighting_counts=counts, memory=memory)
        encs[0].places = None                                              # a state built by hand
        with pytest.raises(ValueError, match="EncodedState.places"):
            model.forward_padded(encs, memory=memory)
        model.infer_fused_relu = True
        with pytest.raises(NotImplementedError, match="distance term"):
            _embedded(model, encoder, raws)
        model.infer_fused_relu = False
        with pytest.raises(ValueError, match="built none"):                # a caller with a layer loop of its own
            model._packed_trunk_heads(None, None, None, [], 0, 0, 0)
    with pytest.raises(NotImplementedError, match="distance term"):
        model.set_trunk_mode(TrunkMode(bf16_residual=True))
    with pytest.raises(ValueError, match="distance term"):
        GraphedServe(model, encoder, CPU)
    # A policy of another structure refuses the checkpoint, and this one's refuses a plain network.
    arch = peek_checkpoint_arch(loud)
    with pytest.raises(RuntimeError, match="attention_distance"):
        TransformerPolicy(**{**arch, "attention_distance": False}).load_checkpoint(loud)
    vocab, enc0, model0 = _tiny(False)
    plain = save_network(tmp_path / "pi_plain.pt", vocab, enc0, model0)
    assert "attention_distance" not in peek_checkpoint_arch(plain)
    with pytest.raises(RuntimeError, match="attention_distance"):
        TransformerPolicy(**arch).load_checkpoint(plain)
    TransformerPolicy(**arch).load_checkpoint(loud)


def test_a_policy_with_the_term_enumerates_one_law_by_every_route():
    """In-process play (a policy without the recipe's streams): the padded
    forward, the single-state forward and the server's compact priors give
    the same legal actions with the same probabilities."""
    from helpers.priors_parity import _same, _states
    from wesnoth_ai.action_sampler import _enumerate_legal_actions_reference, enumerate_legal_actions_with_priors
    from wesnoth_ai.server_priors import batched_priors, pack_masks, unpack_compact
    from wesnoth_ai.transformer_policy import TransformerPolicy
    torch.manual_seed(3)
    policy = TransformerPolicy(d_model=32, num_layers=1, num_heads=2, d_ff=64, device=CPU, attention_distance=True)
    encoder, model = policy._inference_encoder, policy._inference_model
    _loud(model)
    states = _states()
    encs = [encoder.encode(gs) for gs in states]
    assert all(e.places is not None and e.places.dtype.name == "int32" for e in encs)
    packs = [pack_masks(e, gs) for e, gs in zip(encs, states)]
    with torch.no_grad():
        compact = batched_priors(model.forward_padded(encs), packs)
        for e, gs, out, c in zip(encs, states, model.forward_batch(encs), compact):
            fast = enumerate_legal_actions_with_priors(e, out, gs)
            _same(fast, unpack_compact(c, e))
            _same(_enumerate_legal_actions_reference(e, model(e), gs), fast)
