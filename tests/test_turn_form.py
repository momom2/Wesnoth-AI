"""A side's turn read as one sequence (wesnoth_ai/turn_rows.py, turn_form.py):
the rows in force at a decision are its observation, the network at a turn's
first decision is the one that reads each decision alone, nothing after a
decision reaches it, a played game is what a pass over its turns computes, and
the whole laws' KL (law_loss.py) is that of the enumerated legal actions."""
from __future__ import annotations

import functools
import itertools
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from wesnoth_ai import game_core as gc  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.model_output import TokenKind, weapon_logits_for  # noqa: E402
from wesnoth_ai.turn_attention import births, deaths  # noqa: E402
from wesnoth_ai.turn_rows import NEAR  # noqa: E402

pytestmark = pytest.mark.skipif(gc.game_core_class() is None, reason="wesnoth_core.GameCore not available")
CPU = torch.device("cpu")
FAR = 200                                   # a radius no map reaches: every hex is read again at every decision


def _turns(games, unit_row_version: int = 1):
    """Every side's turn of the suite's games: the positions of its decisions."""
    from tools.pg_positions import positions_of, read_record
    for stem, path in games.records.items():
        for rows in positions_of(read_record(path), *games.vocab, game=stem,
                                 unit_row_version=unit_row_version).sides.values():
            for _, turn in itertools.groupby(rows, key=lambda p: p.turn):
                yield list(turn)


@functools.lru_cache(maxsize=None)
def _suite():
    from helpers.pg_games import played_games
    games = played_games()
    return SimpleNamespace(games=games, turns=list(_turns(games)))


def _pair(layers: int = 1, seed: int = 4, refresh: bool = False, **structure):
    """A tiny network and the turn-form one of the same weights (`refresh`:
    with the layer that brings its hexes up to date)."""
    from helpers import pg_games
    from unittest import mock
    with mock.patch.dict(pg_games.TINY_ARCH, num_layers=layers):
        _, encoder, alone = pg_games.tiny_network(seed, **structure)
        _, _, whole = pg_games.tiny_network(seed, turn_form=NEAR, hex_refresh=refresh, **structure)
    if structure.get("attention_distance"):
        torch.nn.init.normal_(alone.distance_table, generator=torch.Generator().manual_seed(seed))
    whole.load_state_dict({**whole.state_dict(), **alone.state_dict()})
    return encoder, alone, whole


def _read(encoder, model, turns, memory, near=NEAR, closing=True, last_only=False):
    """(outputs, written memories, layout) of whole turns, each reading `memory` [turns, slots, d]."""
    from wesnoth_ai.turn_form import layout_of, turn_index, whole_turn
    rows = [whole_turn([p.raw for p in t], near) for t in turns]
    layout = layout_of(rows, memory.shape[1], closing=closing, last_only=last_only)
    streams = encoder.embed_staged(encoder.stage_raws([r for t in rows for r in t.raws], device=CPU))
    with torch.no_grad():
        out, written = model.forward_turns(streams, turn_index(layout, CPU),
                                           MemoryBatch(padded=memory, counts=[memory.shape[1]] * len(turns)))
    return out, written, layout


def _alone(encoder, model, position, memory):
    with torch.no_grad():
        return model.forward_embedded(encoder.embed_staged(encoder.stage_raws([position.raw], device=CPU)),
                                      memory=[memory])


def _some_memory(model, n: int = 1, seed: int = 1):
    return model.initial_memory(64).detach() + torch.randn(n, 64, model.d_model,
                                                           generator=torch.Generator().manual_seed(seed))


def _same(whole, i, alone, tol=2e-5):
    """Decision `i` of `whole` against a batch of that decision alone, over the actors, hexes and values it has."""
    U, R, H = alone.sizes[0]
    A = U + R + 1
    assert whole.sizes[i] == (U, R, H)
    for field, cut in (("actor_logits", np.s_[:A]), ("type_logits", np.s_[:A]), ("target_logits", np.s_[:A, :H]),
                       ("value_logits", np.s_[:])):
        a, b = getattr(whole, field)[i][cut], getattr(alone, field)[0][cut]
        assert torch.allclose(a, b, atol=tol, rtol=tol), field
    actor, target = (x.reshape(-1) for x in torch.meshgrid(torch.arange(A), torch.arange(0, H, 7), indexing="ij"))
    a, b = (weapon_logits_for(out, torch.full_like(actor, k), actor, target) for out, k in ((whole, int(i)), (alone, 0)))
    assert torch.allclose(a, b, atol=tol, rtol=tol), "weapons"


def test_the_rows_in_force_at_a_decision_are_its_observation():
    from wesnoth_ai.turn_rows import TurnBuilder
    longest = added = whole = 0
    for turn in _suite().turns:
        builder = TurnBuilder(NEAR)
        for p in turn:
            builder.add(p.raw)
        rows = builder.rows()
        fields = {f: np.concatenate([getattr(r, f) for r in rows.raws])
                  for f in ("hex_xs", "hex_ys", "hex_terrain_ids", "hex_modifier_flags", "hex_dynamic_flags")}
        born = np.repeat(np.arange(len(turn)), [len(r.hex_xs) for r in rows.raws])
        for d, p in enumerate(turn):
            for f, held in fields.items():
                assert np.array_equal(held[rows.hex_rows[d]], getattr(p.raw, f)), f
            assert set(rows.hex_rows[d]) == set(np.flatnonzero((born <= d) & (d < rows.hex_death)))
        longest = max(longest, len(turn))
        added += len(born)
        whole += sum(len(p.raw.hex_xs) for p in turn)
    assert longest >= 5 and added < 0.6 * whole              # small maps: much of the board is near a fight


def test_a_turns_first_decision_is_the_network_that_reads_each_decision_alone():
    encoder, alone, whole = _pair(layers=2)
    turns = _suite().turns[:6]
    memory = _some_memory(alone, len(turns))
    out, _, layout = _read(encoder, whole, turns, memory)
    first = np.flatnonzero(np.diff(layout.turn_of, prepend=-1))
    for t, i in enumerate(first):
        _same(out, i, _alone(encoder, alone, turns[t][0], memory[t]))
    out, written, _ = _read(encoder, whole, [t[:1] for t in turns], memory)
    for t, turn in enumerate(turns):
        kept = _alone(encoder, alone, turn[0], memory[t]).memory_padded[0]
        assert torch.allclose(written[t], kept, atol=2e-5)


def test_with_every_hex_read_again_each_decision_is_the_network_that_reads_it_alone():
    """At one layer (a deeper one's memory rows were computed at the turn's
    start): no row that is out of date is seen, none in force is missed."""
    encoder, alone, whole = _pair(layers=1)
    turn = max(_suite().turns, key=len)
    memory = _some_memory(alone)
    out, written, _ = _read(encoder, whole, [turn], memory, near=FAR)
    for i, p in enumerate(turn):
        last = _alone(encoder, alone, p, memory[0])
        _same(out, i, last)
    assert torch.allclose(written[0], last.memory_padded[0], atol=2e-5)


def test_the_larger_networks_structure_reads_a_turn_alike():
    """With the distance term, the units' later inputs and the weapon that
    reads its target: the first decision through two layers, and every
    decision through one when every hex is read again."""
    structure = {"unit_row_version": 3, "weapon_target": 8, "attention_distance": True}
    turns = sorted(_turns(_suite().games, unit_row_version=3), key=len)[-3:]
    encoder, alone, whole = _pair(layers=2, **structure)
    memory = _some_memory(alone, len(turns))
    out, _, layout = _read(encoder, whole, turns, memory)
    for t, i in enumerate(np.flatnonzero(np.diff(layout.turn_of, prepend=-1))):
        _same(out, i, _alone(encoder, alone, turns[t][0], memory[t]))
    without = float(_alone(encoder, alone, turns[0][0], memory[0]).value_logits[0, 0])
    with torch.no_grad():
        alone.distance_table.zero_()
    assert float(_alone(encoder, alone, turns[0][0], memory[0]).value_logits[0, 0]) != without     # the term is read
    encoder, alone, whole = _pair(layers=1, **structure)
    out, written, _ = _read(encoder, whole, turns[-1:], memory[:1], near=FAR)
    for i, p in enumerate(turns[-1]):
        last = _alone(encoder, alone, p, memory[0])
        _same(out, i, last)
    assert torch.allclose(written[0], last.memory_padded[0], atol=2e-5)


def test_a_decision_reads_nothing_that_comes_after_it():
    encoder, _, whole = _pair(layers=2)
    with torch.no_grad():
        whole.turn_age_embed.weight.normal_(generator=torch.Generator().manual_seed(2))
    turns = sorted(_suite().turns, key=len)[-2:]
    memory = _some_memory(whole, 2)
    out, _, layout = _read(encoder, whole, turns, memory)
    for t, turn in enumerate(turns):
        decisions = np.flatnonzero(layout.turn_of == t)
        for d in (0, 1, len(turn) // 2, len(turn) - 1):
            cut, _, one = _read(encoder, whole, [turn[:d + 1]], memory[t:t + 1], last_only=True)
            assert one.decisions == 1
            _same(out, decisions[d], cut)


def test_the_closing_block_takes_the_memory_rows_place():
    encoder, _, whole = _pair()
    turns = _suite().turns[:3]
    _, _, layout = _read(encoder, whole, turns, _some_memory(whole, 3))
    life = torch.from_numpy(layout.life)
    for t, turn in enumerate(turns):
        rows = slice(layout.cu_seqlens[t], layout.cu_seqlens[t + 1])
        born, dies, kind = births(life[rows]), deaths(life[rows]), layout.kind[rows]
        memory = kind == TokenKind.MEMORY
        assert sorted(set(born[memory].tolist())) == [0, len(turn)]
        assert set(dies[memory & (born == 0).numpy()].tolist()) == {len(turn)}


# ---- the hexes brought up to date before the heads ---------------------------

@pytest.mark.parametrize("pointer", [0, 8])
def test_the_refresh_begins_as_nothing_and_reads_the_rows_that_entered_with_the_decision(pointer, monkeypatch):
    """The scores of whole turns against each decision's own: its hexes brought
    up to date by an attention over the rows that entered with it, then the
    heads' two maps. Outputs and gradients."""
    encoder, _, plain = _pair(layers=2, weapon_target=pointer)
    _, _, whole = _pair(layers=2, refresh=True, weapon_target=pointer)
    turns = sorted(_suite().turns, key=len)[-3:]
    memory = _some_memory(plain, len(turns))
    without, _, layout = _read(encoder, plain, turns, memory)
    out, _, _ = _read(encoder, whole, turns, memory)
    assert torch.equal(out.target_logits, without.target_logits)

    layer, seen = whole.hex_refresh, []
    maps = [layer.out.weight, layer.out.bias, *([whole.weapon_k_proj.weight] if pointer else [])]
    with torch.no_grad():
        for i, w in enumerate(maps):
            w.normal_(std=0.1, generator=torch.Generator().manual_seed(1 + i))
    heads = whole.turn_heads
    monkeypatch.setattr(whole, "turn_heads", lambda x, *rest: seen.append(x) or heads(x, *rest))
    grad = torch.enable_grad
    monkeypatch.setattr(torch, "no_grad", grad)
    out, _, _ = _read(encoder, whole, turns, memory)
    monkeypatch.undo()
    x, = seen
    born = births(torch.from_numpy(layout.life))
    before = np.concatenate([[0], np.cumsum(np.bincount(layout.turn_of))])
    actors, rows_of = (torch.from_numpy(a).view(layout.decisions, -1) for a in (layout.actor, layout.hex_row))
    weigh = torch.Generator().manual_seed(9)
    mine, theirs = [], []
    for i, (U, R, H) in enumerate(layout.sizes):
        A, t = U + R + 1, layout.turn_of[i]
        hexes = x[torch.from_numpy(layout.hex_at)[rows_of[i, :H]]]
        lo, hi = layout.cu_seqlens[t:t + 2]
        entered = lo + torch.nonzero(born[lo:hi] == i - before[t])[:, 0]
        entered = entered[torch.from_numpy(layout.age)[entered] == 1]               # not the closing block
        if i > before[t]:
            fresh = layer.norm(x[entered])
            q = layer.query(layer.norm(hexes)).view(H, layer.heads, -1).transpose(0, 1)
            k, v = (f(fresh).view(len(fresh), layer.heads, -1).transpose(0, 1) for f in (layer.key, layer.value))
            read = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(q.shape[-1]), -1) @ v
            hexes = hexes + layer.out(read.transpose(0, 1).reshape(H, -1))
        want = whole.target_q_proj(x[actors[i, :A]]) @ whole.target_k_proj(hexes).T / math.sqrt(whole.d_model)
        assert torch.allclose(out.target_logits[i, :A, :H], want, atol=1e-5)
        assert torch.allclose(want, without.target_logits[i, :A, :H], atol=1e-3) == (i == before[t])
        pairs = [(out.target_logits[i, :A, :H], want)]
        if pointer:
            pairs.append((out.weapon_k[i, :H], whole.weapon_k_proj(hexes)))
            assert torch.allclose(*pairs[-1], atol=1e-5)
        for a, b in pairs:
            w = torch.randn(a.shape, generator=weigh)
            mine.append((a * w).sum())
            theirs.append((b * w).sum())
    weights = [x, *layer.parameters(), whole.target_k_proj.weight, *([whole.weapon_k_proj.weight] if pointer else [])]
    grads = [torch.autograd.grad(sum(scores), weights, retain_graph=True) for scores in (mine, theirs)]
    most = max(float(g.abs().max()) for g in grads[1])
    assert all(float(g.abs().max()) > 1e-4 * most for w, g in zip(weights, grads[1]) if w is not layer.key.bias)
    assert all(torch.allclose(a, b, atol=1e-6 * most, rtol=1e-4) for a, b in zip(*grads))


# ---- a player's open turns ---------------------------------------------------

@pytest.mark.parametrize("structure", [{}, {"unit_row_version": 3, "weapon_target": 8, "attention_distance": True},
                                       {"refresh": True}])
def test_the_kept_rows_give_the_whole_turns_answers(structure):
    """Turns of several lengths asked decision by decision, a batch holding
    whichever are still open, in a table so small that it grows and that
    blocks move: every answer and every memory is the whole turn's."""
    from wesnoth_ai.turn_cache import KeptTurn, TurnCache
    from wesnoth_ai.turn_rows import TurnBuilder
    encoder, _, whole = _pair(layers=2, **structure)
    with torch.no_grad():
        whole.turn_age_embed.weight.normal_(generator=torch.Generator().manual_seed(2))
        if "attention_distance" in structure:
            whole.distance_table.normal_(generator=torch.Generator().manual_seed(3))
        if "refresh" in structure:
            whole.hex_refresh.out.weight.normal_(generator=torch.Generator().manual_seed(3))
    turns = sorted(_turns(_suite().games, unit_row_version=structure.get("unit_row_version", 1)), key=len)[-9:]
    memory = _some_memory(whole, len(turns))
    want = [_read(encoder, whole, [t], memory[i:i + 1]) for i, t in enumerate(turns)]
    cache = TurnCache(whole, CPU, rows=256)
    from wesnoth_ai import turn_cache
    kept, builders, asked, moved = {}, {}, 0, 0
    entering = list(range(len(turns)))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(turn_cache, "SPARE", 0)
        while entering or kept:
            for i in entering[:3]:                       # three more turns begin with each batch
                kept[i], builders[i] = KeptTurn(), TurnBuilder(NEAR)
            begin, entering = entering[:3], entering[3:]
            live = sorted(kept, key=lambda i: (i * 7) % 5)                  # not in the order they began
            steps = [builders[i].add(turns[i][len(builders[i])].raw) for i in live]
            read = [i for i in live if i in begin]
            starts = {i: kept[i].start for i in live if i not in begin}
            out = cache.decide(encoder.embed_staged(encoder.stage_raws([s.raw for s in steps], device=CPU)),
                               [kept[i] for i in live], steps,
                               MemoryBatch(padded=memory[read], counts=[64] * len(read)) if read else None)
            moved += sum(kept[i].start != at for i, at in starts.items())
            for b, i in enumerate(live):
                _same(want[i][0], len(builders[i]) - 1, _one(out, b))
                asked += 1
            over = [i for i in live if len(builders[i]) == len(turns[i])]
            if over:
                written = cache.close([kept.pop(i) for i in over], MemoryBatch(padded=memory[over], counts=[64] * len(over)))
                for w, i in zip(written, over):
                    assert torch.allclose(w, want[i][1][0], atol=2e-5)
    assert asked == sum(map(len, turns)) and moved > 5 and cache.rows > 256
    assert cache._blocks.free == [(0, cache.rows)] and not cache._life.any()                 # every row was given back


def test_a_turn_said_to_be_over_leaves_its_rows_and_the_same_memory():
    """A side ends its turn: the process's next request says so, whichever game
    it is of, and the server writes the memory and lets go of the rows then,
    not when the side's next turn begins; what that turn reads is the same.
    Said once more after that turn has begun, it closes nothing."""
    from types import SimpleNamespace

    from tools.serve_turns import TurnAsk, TurnStore, decode_turn_request, encode_turn_request, serve_turns
    from wesnoth_ai.turn_rows import TurnBuilder
    encoder, _, whole = _pair(layers=1)
    mine, other, after = [t for t in _turns(_suite().games) if len(t) > 1][:3]
    server = SimpleNamespace(_model=whole, _device=CPU, _encoder=encoder, _use_bf16=lambda: False)

    def play(told):
        store = TurnStore(whole, CPU)

        def ask(positions, key, number=1, over=(), cid=7):
            builder = TurnBuilder(NEAR)
            for at, p in enumerate(positions):
                sent = TurnAsk(step=builder.add(p.raw), key=key, number=number, at=at, over=over if at == 0 else (),
                               log=at < 2)
                (masks, got), = decode_turn_request(encode_turn_request([(None, p.masks, sent)]))
                assert (got.key, got.number, got.at, got.over, got.log) == (key, number, at, sent.over, sent.log)
                batch, kept = serve_turns(server, store, [cid], [got], [masks])
                assert [m.shape for m in kept.values()] == ([(store.slots, store.d)] if at == 0 else [])
                yield batch.extras["value"]

        side = 5 << 32
        out = list(ask(mine, side))
        for value in ask(other, 2, over=((side, 1), (99, 1)) if told else (), cid=8):
            out.append(value)
            assert (store._open[side].turn is None) == told
        next_turn = ask(after, side, number=2)
        out.append(next(next_turn))
        for _ in ask(other, 3, over=((side, 1),), cid=8):
            assert store._open[side].turn.decisions == 1
        out += next_turn
        store.release_connection(8)
        assert list(store._open) == [side]
        return np.concatenate(out)

    assert np.allclose(play(True), play(False), atol=1e-6)


def test_a_batch_that_fails_among_the_open_turns_is_no_refusal(monkeypatch):
    """A decision that does not follow on what the server holds is refused
    with nothing changed, so that the rest of its batch can be asked again. A
    failure further on has moved the turns: the server must not go on."""
    from types import SimpleNamespace

    from tools.serve_loop import StateLost
    from tools.serve_turns import TurnAsk, TurnStore, serve_turns
    from wesnoth_ai.turn_rows import TurnBuilder
    encoder, _, whole = _pair(layers=1)
    turn = next(t for t in _turns(_suite().games) if len(t) > 2)
    server = SimpleNamespace(_model=whole, _device=CPU, _encoder=encoder, _use_bf16=lambda: False)
    store, builder = TurnStore(whole, CPU), TurnBuilder(NEAR)
    asks = [TurnAsk(step=builder.add(p.raw), key=1, number=1, at=at) for at, p in enumerate(turn)]

    def ask(k):
        return serve_turns(server, store, [7], [asks[k]], [turn[k].masks])[0].extras["value"]
    ask(0)
    with pytest.raises(ValueError, match="this server holds 1 of turn 1"):
        ask(2)
    assert store._open[1].turn.decisions == 1
    ask(1)                                              # goes on where it was

    def out_of_memory(*_, **__):
        raise RuntimeError("out of memory")
    monkeypatch.setattr(store.cache, "decide", out_of_memory)
    with pytest.raises(StateLost):
        ask(2)


def test_the_turns_over_are_told_to_the_server_they_were_played_on(monkeypatch):
    from tools import turn_player
    monkeypatch.setattr(turn_player, "model_memory_slots", lambda base: 64)
    monkeypatch.setattr(turn_player, "_OVER", {})
    one, two, elsewhere = (turn_player.TurnPlayer(None, 1.0, near=1, server=s, memory_slots=64)
                           for s in ("here", "here", "there"))
    one._over.extend([(5, 1), (6, 3)])                   # as `select_action` does at an end_turn
    assert elsewhere._ended() == () and two._ended() == ((5, 1), (6, 3)) and one._ended() == ()


def _one(out, b):
    """Row `b` of a batch's outputs as a batch of its own."""
    import dataclasses
    n = len(out.sizes)
    cut = {f.name: getattr(out, f.name)[b:b + 1] for f in dataclasses.fields(out)
           if isinstance(getattr(out, f.name), torch.Tensor) and getattr(out, f.name).shape[:1] == (n,)}
    return dataclasses.replace(out, sizes=[out.sizes[b]], **cut)


# ---- the whole laws ---------------------------------------------------------

def _joint(out, masks):
    """Per decision the legal actions and their probabilities, as the server enumerates them."""
    from wesnoth_ai.server_priors import start_priors
    compact, _ = start_priors(out, masks).finish()
    return [({k: i for i, k in enumerate(zip(c.actor.tolist(), c.kind.tolist(), c.target.tolist(), c.weapon.tolist()))},
             np.asarray(c.prior, dtype=np.float64)) for c in compact]


def test_the_laws_kl_is_that_of_the_enumerated_actions():
    from wesnoth_ai.law_loss import choices_of, law_fits, law_kl, laws_of, stage_choices, value_kl
    encoder, _, p_net = _pair(seed=4)
    _, _, q_net = _pair(seed=5)
    turns = _suite().turns[:8]
    masks = [p.masks for t in turns for p in t]
    memory = _some_memory(p_net, len(turns))
    p_out, _, layout = _read(encoder, p_net, turns, memory)
    q_out, _, _ = _read(encoder, q_net, turns, memory)
    choices = [choices_of(m) for m in masks]
    A, H = layout.A_max, layout.H_max
    laws = laws_of(p_out, choices, stage_choices(choices, A, H, CPU))
    assert all(map(law_fits, laws, choices)) and not all(map(law_fits, laws, choices[1:]))
    batch = stage_choices(choices, A, H, CPU, laws)
    kl = law_kl(q_out, batch)
    kinds = set()
    for i, ((actions, p), (_, q)) in enumerate(zip(_joint(p_out, masks), _joint(q_out, masks))):
        want = float((p * (np.log(p) - np.log(q))).sum())
        assert float(kl[i]) == pytest.approx(want, abs=1e-3, rel=1e-3)
        kinds |= {k[1] for k in actions}
    assert kinds == {0, 1, 2, 3} and float(kl.median()) > 0.1
    assert float(law_kl(p_out, batch).abs().max()) < 1e-3
    p_law, q_law = (torch.log_softmax(o.value_logits, -1) for o in (p_out, q_out))
    assert torch.allclose(value_kl(q_out.value_logits, batch), (p_law.exp() * (p_law - q_law)).sum(-1), atol=1e-3)


# ---- play is what a pass over the turns computes ----------------------------

@pytest.mark.parametrize("near, refresh", [(1, False), (2, True)])
def test_a_played_game_is_what_a_pass_over_its_turns_computes(near, refresh):
    from helpers.pg_games import played_turn_games
    from tools.pg_positions import positions_of, read_record
    games = played_turn_games(near, refresh)
    refused = longest = 0
    for stem, path in games.records.items():
        for rows in positions_of(read_record(path), *games.vocab, game=stem).sides.values():
            memory = games.model.initial_memory(64).detach()[None]
            for _, group in itertools.groupby(rows, key=lambda p: p.turn):
                turn = list(group)
                out, memory, _ = _read(games.encoder, games.model, [turn], memory, near=near)
                for i, (p, (actions, law)) in enumerate(zip(turn, _joint(out, [p.masks for p in turn]))):
                    assert math.log(law[actions[tuple(p.action)]]) == pytest.approx(p.logp, abs=1e-4)
                    assert float(out.value[i]) == pytest.approx(p.v, abs=1e-4)
                refused += sum(p.shadow for p in turn)
                longest = max(longest, len(turn))
    assert refused == 2 and longest >= 5


# ---- the teaching -----------------------------------------------------------

@pytest.mark.parametrize("form", [[], ["--refresh", "--near", "2"]])
def test_the_teaching_brings_a_network_near_its_teacher_and_goes_on_where_it_stopped(tmp_path, form):
    from helpers import pg_games
    from tools import turn_laws, turn_teach
    games = _suite().games
    start = pg_games.save_network(tmp_path / "start.pt", *pg_games.tiny_network(5))
    laws = tmp_path / "laws"
    assert turn_laws.main(["--teacher", str(games.checkpoint), "--games", str(games.games), "--out", str(laws),
                           "--streams", "4", "--workers", "1", "--device", "cpu"]) == 0
    assert len(list(laws.glob("*.npz"))) == 6

    def teach(name, steps):
        assert turn_teach.main(["--start", str(start), "--games", str(games.games), "--laws", str(laws),
                                "--out", str(tmp_path / name), "--steps", "6", "--lr", "1e-3", "--warmup", "2",
                                "--group", "2", "--held-out", "2", "--probe-every", "3", "--workers", "0",
                                "--device", "cpu", *form, *steps]) == 0
        return tmp_path / name

    whole = teach("whole", [])
    (tmp_path / "cut").mkdir()
    (tmp_path / "cut" / "STOP").write_text("after the first step", encoding="utf-8")
    cut = teach("cut", [])
    assert len((cut / "log.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    (cut / "STOP").unlink()
    teach("cut", ["--until", "4"])
    assert len((cut / "log.jsonl").read_text(encoding="utf-8").splitlines()) == 4
    teach("cut", [])
    a, b = (torch.load(d / "pi.pt", map_location="cpu", weights_only=True) for d in (whole, cut))
    assert a["turn_form"] == (2 if form else 1) and a["hex_refresh"] == bool(form)
    assert a["turn_teaching"]["step"] == 6
    for part in ("model_state", "encoder_state"):
        for name, x in a[part].items():
            assert torch.equal(x, b[part][name]), name
    probes = [json.loads(line) for line in (whole / "probe.jsonl").read_text(encoding="utf-8").splitlines()]
    first, last = (next(r for r in probes if r["step"] == s and r["of"] == "weights") for s in (0, 6))
    assert 0 < last["kl"] < 0.9 * first["kl"] and last["value_kl"] < first["value_kl"]
