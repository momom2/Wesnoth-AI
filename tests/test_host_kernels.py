"""The HIP kernels built for the processor (tests/host_kernels.py): their
self-tests and the turns' entry points with no card, and that the harness sees
the faults it is there for. Each check has a process of its own, which a fault
ends."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import host_kernels
from wesnoth_ai import hip_attention_grad, hip_distance, hip_elementwise, hip_kernels, hip_trunk, hip_turns, turn_trunk
from wesnoth_ai.attention_distance import DISTANCE_ENTRIES, DistanceTerm

CPU = torch.device("cpu")


# ---------------------------------------------------------------------
# The checks, by name: `python test_host_kernels.py NAME`
# ---------------------------------------------------------------------

def the_kernels_in_use():
    with host_kernels.on_the_host():
        for bias in (False, True):
            hip_kernels._self_test(hip_kernels._kernels_for(CPU), CPU, bias=bias)
            hip_elementwise._self_test(hip_elementwise._kernels_for(CPU), CPU, with_bias=bias)
        hip_attention_grad._self_test(hip_attention_grad._BackwardKernels(CPU), CPU)
        assert hip_distance._backward_for(CPU) is not None


def the_turns_kernels():
    """Their self-tests, then both entry points on turns shaped like the
    games' against autograd's through the reference."""
    from tools.check_turn_kernels import game_turns
    from wesnoth_ai.turn_attention import reference_turn_attention, segment_masks
    with host_kernels.on_the_host():
        for d, distance in ((32, False), (64, True)):                       # the small network's heads, the larger one's
            t = game_turns(1, 2, d, CPU)
            got, want = ([x.detach().clone().to(dtype).requires_grad_() for x in (t.q, t.k, t.v, t.table)]
                         for dtype in (torch.float16, torch.float32))
            got[3] = got[3].detach().float().requires_grad_()
            out = hip_turns.hip_turn_attention_trainable(
                *got[:3], t.lives, DistanceTerm(got[3], t.places) if distance else None)
            term = DistanceTerm(want[3], t.places) if distance else None
            right = reference_turn_attention(*want[:3], t.cu_host,
                                             segment_masks(t.lives.codes, t.cu_host, torch.float32, term))
            out.backward(t.g)
            right.backward(t.g.float())
            for a, b in ((out, right), *((x.grad, y.grad) for x, y in list(zip(got, want))[:3 + distance])):
                assert (a.float() - b).abs().max() < hip_distance._SELF_TEST_REL * b.abs().max()
            kernels = hip_turns._forward_for(CPU, distance)
            assert hip_turns.forward_errors(kernels, t)["decision by decision"] == 0.0


def the_trunks_kernels():
    """Two layers over turns shaped like the games', at both networks' head
    sizes, against float32 autograd through the reference attention; the same
    bits when the backward computes the layers again, and without a
    gradient."""
    from torch.nn.functional import linear, relu
    from tools.check_turn_kernels import game_turns
    from wesnoth_ai.packed_trunk import packed_attention
    from wesnoth_ai.turn_attention import reference_turn_attention, segment_masks
    for width, d, hidden in ((128, 32, 256), (256, 64, 512)):
        heads, termed = width // d, d == 64
        t = game_turns(1, 2, d, CPU)
        torch.manual_seed(d)
        encoder = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(
            width, heads, hidden, dropout=0.0, batch_first=True), 2, enable_nested_tensor=False)
        rows, index = t.cu_host[-1], SimpleNamespace(life=t.lives, kept=None, cu_host=t.cu_host)
        table = torch.randn(heads, DISTANCE_ENTRIES).mul_(0.3).requires_grad_()
        term = DistanceTerm(table, t.places) if termed else None
        wanted = [*encoder.parameters(), *([table] if termed else [])]
        x, up = torch.randn(rows, width), torch.randn(rows, width) * 0.05
        weights = turn_trunk.TrunkWeights(encoder, CPU, 0, backward=True)

        def reference(y):
            for layer in encoder.layers:
                a = layer.self_attn
                q, k, v = linear(y, a.in_proj_weight, a.in_proj_bias).view(rows, 3, heads, d).unbind(1)
                masks = segment_masks(t.lives.codes, t.cu_host, torch.float32, term)
                y = layer.norm1(y + a.out_proj(reference_turn_attention(q, k, v, t.cu_host, masks).reshape(rows, width)))
                y = layer.norm2(y + layer.linear2(relu(layer.linear1(y))))
            return y

        def run(forward):
            leaf = x.clone().requires_grad_()
            out = forward(leaf)
            return [out.detach(), *torch.autograd.grad(out, [leaf, *wanted], up)]

        right = run(reference)
        with host_kernels.on_the_host():
            assert turn_trunk.trunk_serves(encoder, CPU, termed, backward=True)
            got, again = (run(lambda y: turn_trunk.turn_trunk(encoder, y, index, term, weights, packed_attention, layers))
                          for layers in (None, 0))
            with torch.no_grad():
                bare = turn_trunk.turn_trunk(encoder, x, index, term, weights, packed_attention)
        assert all(torch.equal(a, b) for a, b in zip(got, again)) and torch.equal(bare, got[0])
        apart = [float((a - b).norm() / b.norm()) for a, b in zip(got, right)]
        assert apart[0] < 2e-3 and max(apart) < 5e-2, apart         # a ReLU's sign that the rounding turns: 2 % of a gradient


def the_trunks_kernels_at_each_cut():
    """Their self-test with each number of inputs that a lane of the weight
    gradients takes, first asked for inside a step that its backward takes
    again, as a pass does: the step runs twice, and never from the self-test."""
    ran = []

    def step(x, width, hidden):
        ran.append((width, hidden))
        assert hip_trunk.trunk_kernels(CPU, width, hidden) is not None
        return (x * x).sum()
    with host_kernels.on_the_host():
        for width, hidden, inputs in ((384, 384, 4), (256, 512, 8)):
            assert hip_trunk.lane_inputs(width, hidden) == inputs
            checkpoint(step, torch.ones(2, requires_grad=True), width, hidden, use_reentrant=False).backward()
            assert ran == [(width, hidden)] * 2
            ran.clear()


def a_player_and_a_pass_compute_the_rows_alike():
    """By the kernels a player's rows, computed at each decision beside those
    kept and with other turns in the batch, are the whole turn's up to float16's
    rounding: the kept rows are added up in another order. A server that gave
    up its float32 weights answers the same bits."""
    import test_turn_form as form
    from helpers import pg_games
    from wesnoth_ai import model
    from wesnoth_ai.memory import MemoryBatch
    from wesnoth_ai.turn_cache import KeptTurn, TurnCache
    from wesnoth_ai.turn_rows import NEAR, TurnBuilder
    turns, trunk = sorted(form._suite().turns, key=len)[-4:], turn_trunk.turn_trunk
    seen = []
    with (host_kernels.mock.patch.dict(pg_games.TINY_ARCH, d_model=128, num_heads=4, d_ff=256),
          host_kernels.mock.patch.object(model, "turn_trunk",
                                         lambda *a: seen.append(trunk(*a)) or seen[-1]),
          host_kernels.on_the_host(), torch.autocast("cpu", dtype=torch.float16)):
        encoder, _, whole = form._pair(layers=2)
        memory = form._some_memory(whole, len(turns))
        for i, turn in enumerate(turns):
            form._read(encoder, whole, [turn], memory[i:i + 1], closing=False)
        want, seen[:] = list(seen), []
        assert len(want) == len(turns)
        cache, kept, builders = TurnCache(whole, CPU), [KeptTurn() for _ in turns], [TurnBuilder(NEAR) for _ in turns]
        got = [[] for _ in turns]
        for at in range(len(turns[-1])):
            live = [i for i, t in enumerate(turns) if at < len(t)]
            steps = [builders[i].add(turns[i][at].raw) for i in live]
            cache.decide(encoder.embed_staged(encoder.stage_raws([s.raw for s in steps], device=CPU)),
                         [kept[i] for i in live], steps, MemoryBatch(padded=memory, counts=[64] * 4) if at == 0 else None)
            sizes = [len(s.raw.hex_xs) + len(s.raw.unit_xs) + len(s.raw.recruit_type_ids) + (64 if at == 0 else 0) + 2
                     for s in steps]
            for i, x in zip(live, seen.pop().split(sizes)):
                got[i].append(x)
        whole.release_trunk_weights(CPU)
        whole.encoder.layers[0].linear1.weight.data.fill_(float("nan"))
        with torch.no_grad():
            form._read(encoder, whole, turns[:1], memory[:1], closing=False)
        assert torch.equal(seen.pop(), want[0]) and not whole._weight_copies
    assert all(torch.allclose(torch.cat(g), w, atol=6e-3, rtol=0) for g, w in zip(got, want))


def a_pass_tells_the_trunks_gradient_apart():
    """With the parts recorded (wesnoth_ai/gradient_parts.py) the pass's gradient is the same up to rounding, and the parts by
    faction, kind of row and stretch of the game add up to it, as do the hexes' by map and the types'; each row is of one kind, and the side's own units are its own.
    The recorder has room for every hex of the pool's maps."""
    import dataclasses
    import random
    import tempfile
    from helpers import pg_games
    from test_pg_game_pass import with_results
    from tools.pg_game_pass import GamePass, GamePassConfig
    from wesnoth_ai.gradient_parts import IDS, KINDS, PLACES, SPAN, GradientParts
    from wesnoth_ai.model_output import TokenKind
    from wesnoth_ai.rules.scenario_pool import LADDER_SCENARIO_IDS, build_scenario_gamestate, random_setup
    game = random_setup(random.Random(0))
    maps = [build_scenario_gamestate(dataclasses.replace(game, scenario_id=s)).map for s in LADDER_SCENARIO_IDS]
    assert PLACES == 2 * sum(m.size_x * m.size_y for m in maps) and all(max(m.size_x, m.size_y) <= SPAN for m in maps)
    seen = []

    class Watched(GradientParts):
        def read(self, layout, turns):
            super().read(layout, turns)
            raws, turn = [r for x in turns for r in x.rows.raws], turns[0].place
            hexes, own, others, rest = ([] if r is None else r.tolist() for r in self.rows)
            assert sorted(hexes + own + others + rest) == list(range(len(layout.kind)))
            assert all((layout.kind[r] == k).all() for r, k in ((hexes, TokenKind.HEX), (own + others, TokenKind.UNIT)))
            before = sum(r.hex_xs.shape[0] for r in raws)                         # the tokens: every hex, then the units
            ours = [side == 0 for r in raws for side in r.unit_side_ids]
            assert [ours[layout.src[r] - before] for r in own + others] == [True] * len(own) + [False] * len(others)
            seen.append((len(own), len(others), self.stretch, turn))

    with (host_kernels.mock.patch.dict(pg_games.TINY_ARCH, d_model=128, num_heads=4, d_ff=256), host_kernels.on_the_host(),
          tempfile.TemporaryDirectory() as folder):
        played = pg_games.played_turn_games(1)
        records, _ = with_results(played.records, dict(zip(sorted(played.records), ("win", "loss"))), Path(folder) / "games")
        results = []
        for parts in (None, Watched(CPU, 128, len(played.model.encoder.layers))):
            made = GamePass(played.checkpoint, records, CPU, GamePassConfig(lam=0.95, streams=8, played_memories=True))
            made.autocast = made.turns.autocast = torch.float16
            if parts is not None:
                made.tell_apart(parts)
            results.append(made.run())
        torch.save(parts.summary(results[1]["game_sides"]), Path(folder) / "parts.pt")
        summary = torch.load(Path(folder) / "parts.pt", weights_only=True)
    plain, told = (r["total"] for r in results)
    assert all((told[n] - g).norm() <= 1e-3 * g.norm() for n, g in plain.items())              # other groups: float16 rounds elsewhere
    assert {kind for *_, kind in summary["parts"]} == set(range(len(KINDS))) and all(a and b for a, b, *_ in seen)
    assert {faction for faction, *_ in summary["parts"]} == {"Loyalists", "Undead", "Drakes"} == set(made.factions)
    assert {turn >= 3 for *_, turn in seen} == {stretch > 0 for _, _, stretch, _ in seen}
    names = {n for part in summary["parts"].values() for n in part}
    assert len(names) == 4 * len(played.model.encoder.layers) and names <= set(plain)
    for n in names:
        added = sum(part[n].float() * summary["scales"][key][n] for key, part in summary["parts"].items() if n in part)
        assert (added / summary["game_sides"] - told[n]).norm() < 1e-3 * told[n].norm(), n
    # The network adds a vector for a hex's column, one for its row and one for a unit's type: their gradients are the hexes' and the
    # types' own, summed. The last norm's shift goes to every row, and so its gradient is that of all the types' vectors after it.
    codes, scales = summary["place_codes"], torch.tensor(summary["place_scales"])[:, None, None]
    vectors, a_hex = summary["places"].float() * scales / summary["game_sides"], codes >= SPAN ** 2
    assert len(codes.unique()) == len(codes) and set(summary["boards"][1:]) == {("enclave_micro_isar", 1), ("enclave_micro_isar", 2)}
    a_unit = (codes >= IDS) & (codes < 5 * IDS)
    for name, at, of in (("pos_x_embed", codes // SPAN % SPAN, a_hex), ("pos_y_embed", codes % SPAN, a_hex), ("unit_type_embed", codes % IDS, a_unit)):
        whole = told[f"encoder.{name}.weight"]
        assert (torch.zeros_like(whole).index_add_(0, at[of], vectors[0][of]) - whole).norm() < 1e-3 * whole.norm(), name
    whole = told[f"model.encoder.layers.{len(played.model.encoder.layers) - 1}.norm2.bias"]
    assert (vectors[1][~a_hex].sum(0) - whole).norm() < 1e-3 * whole.norm()
    on_a_hex = codes < 5 * IDS
    assert all((v[a_hex].sum(0) - v[on_a_hex].sum(0)).norm() < 1e-3 * v[a_hex].sum(0).norm() for v in vectors)


def _forward(change=lambda source: source, spoil=lambda blocks: None):
    t = hip_turns.fixed_turns(32, CPU, seed=1)
    assert hip_turns.tables_of(t.lives, 32).forward.table[-1, 3] % 2, "the last list ends with one row of a pair"
    with host_kernels.on_the_host(change), torch.no_grad():
        with host_kernels.mock.patch.object(hip_turns, "_self_test_forward", lambda *_: None):
            spoil(hip_turns.tables_of(t.lives, 32).forward)
            hip_turns.hip_turn_attention(t.q, t.k, t.v, t.lives, DistanceTerm(t.table, t.places))


def _tiled(change):
    """The attention over whole segments, whose tiles go through shared
    memory; one segment has fewer rows than a block has threads."""
    (q, k, v), _, places, table, cu_host, cu = hip_distance.fixed_problem([150, 20], 3, 32, CPU, 1)
    with host_kernels.on_the_host(change), torch.no_grad():
        with host_kernels.mock.patch.object(hip_distance, "_self_test_forward", lambda *_: None):
            hip_distance.hip_distance_attention(q, k, v, cu, 150, DistanceTerm(table, places))


def _replaced(old: str, new: str):
    def change(source: str) -> str:
        assert old in source
        return source.replace(old, new, 1)
    return change


def a_list_that_names_the_row_after_the_last():
    def spoil(blocks):
        blocks.rows[-1] = int(blocks.rows.max()) + 1
    _forward(spoil=spoil)


def a_list_that_names_the_row_before_the_first():
    def spoil(blocks):
        blocks.rows[0] = -1
    _forward(spoil=spoil)


def a_list_read_past_its_end():
    _forward(_replaced("b = list[two ? j + 1 : j];", "b = list[j + 1];"))


def a_tile_wider_than_its_shared_memory():
    _tiled(_replaced("__shared__ int Kn[DIST ? BK : 1];", "__shared__ int Kn[DIST ? BK - 1 : 1];"))


def a_missing_barrier():
    _tiled(_replaced("DIST_NOWHERE;\n        }\n        __syncthreads();", "DIST_NOWHERE;\n        }"))


def threads_that_part_at_a_barrier():
    _tiled(_replaced("if (q0 >= n) return;", "if (q0 >= n || tid >= n) return;"))


# ---------------------------------------------------------------------
# The tests
# ---------------------------------------------------------------------

def _run(check, folder: Path) -> subprocess.CompletedProcess:
    """`check` in a process of its own, whose temporary files go to `folder`:
    one that dies leaves them."""
    if host_kernels.clang_path() is None:
        pytest.skip("needs clang")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent),
           **{name: str(folder) for name in ("TMPDIR", "TEMP", "TMP")}}
    return subprocess.run([sys.executable, __file__, check.__name__], capture_output=True, text=True, timeout=300, env=env)


@pytest.mark.slow                                            # 10 to 12 s each on CI; a new kernel runs them by hand
@pytest.mark.parametrize("check", [the_kernels_in_use, the_turns_kernels, the_trunks_kernels, the_trunks_kernels_at_each_cut,
                                   a_player_and_a_pass_compute_the_rows_alike, a_pass_tells_the_trunks_gradient_apart],
                         ids=lambda f: f.__name__)
def test_the_kernels_are_right_on_the_processor(check, tmp_path):
    done = _run(check, tmp_path)
    assert done.returncode == 0, f"{done.returncode}: {done.stderr[-3000:]}"


@pytest.mark.parametrize("fault, said", [
    (a_list_that_names_the_row_after_the_last, None), (a_list_that_names_the_row_before_the_first, None),
    (a_list_read_past_its_end, None), (a_tile_wider_than_its_shared_memory, None),
    (a_missing_barrier, "depends on the order"), (threads_that_part_at_a_barrier, "do not come to the same barrier"),
], ids=lambda x: getattr(x, "__name__", ""))
def test_a_fault_ends_the_check(fault, said, tmp_path):
    """Outside memory, by the page nobody may touch or clang's trap: the
    process dies with no word of Python's. The rest: by an assertion."""
    done = _run(fault, tmp_path)
    assert done.returncode != 0
    if said is None:
        assert "Traceback" not in done.stderr, done.stderr[-3000:]
    else:
        assert said in done.stderr


if __name__ == "__main__":
    globals()[sys.argv[1]]()
