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


class _Times(torch.autograd.Function):
    """Tensors of the same rows as they are; on the way back each row's gradient is multiplied by `by`."""

    @staticmethod
    def forward(ctx, by, *tensors):
        ctx.by = by
        return tuple(t.view_as(t) for t in tensors)

    @staticmethod
    def backward(ctx, *gradients):
        return (None, *(g * ctx.by[:, None] for g in gradients))


def _trunk(width, d, hidden):
    """A trunk with a layer for each of `hidden`, over turns shaped like the games': (its layers by the kernels, called with the
    rows, `recompute_layers_from` and the draws; the same by float32 autograd through the reference attention, called with the
    rows and, for each draw, what each row's gradient is multiplied by; the rows and an output's gradient; a function that runs
    either on the rows and gives the output and every gradient; the encoder)."""
    from torch.nn.functional import linear, relu
    from tools.check_turn_kernels import game_turns
    from wesnoth_ai.packed_trunk import packed_attention
    from wesnoth_ai.turn_attention import reference_turn_attention, segment_masks
    heads, termed = width // d, d == 64
    t = game_turns(1, 2, d, CPU)
    torch.manual_seed(d)
    layers = [torch.nn.TransformerEncoderLayer(width, heads, n, dropout=0.0, batch_first=True) for n in hidden]
    encoder = torch.nn.TransformerEncoder(layers[0], len(hidden), enable_nested_tensor=False)
    for n, layer in enumerate(layers):
        encoder.layers[n] = layer
    rows, index = t.cu_host[-1], SimpleNamespace(life=t.lives, kept=None, cu_host=t.cu_host)
    table = torch.randn(heads, DISTANCE_ENTRIES).mul_(0.3).requires_grad_()
    term = DistanceTerm(table, t.places) if termed else None
    wanted = [*encoder.parameters(), *([table] if termed else [])]
    x, up = torch.randn(rows, width), torch.randn(rows, width) * 0.05
    weights = turn_trunk.TrunkWeights(encoder, CPU, 0, backward=True)

    def reference(y, times=()):
        for n, layer in enumerate(encoder.layers):
            a = layer.self_attn
            qkv, past = linear(y, a.in_proj_weight, a.in_proj_bias), y
            if times and n:
                qkv, past = _Times.apply(times[len(encoder.layers) - n], qkv, past)
            q, k, v = qkv.view(rows, 3, heads, d).unbind(1)
            masks = segment_masks(t.lives.codes, t.cu_host, torch.float32, term)
            y = layer.norm1(past + a.out_proj(reference_turn_attention(q, k, v, t.cu_host, masks).reshape(rows, width)))
            y = layer.norm2(y + layer.linear2(relu(layer.linear1(y))))
        return _Times.apply(times[0], y)[0] if times else y

    def kernels(y, recompute=None, drawn=None, read=None):
        return turn_trunk.turn_trunk(encoder, y, index, term, weights, packed_attention, recompute, drawn, read)

    def run(forward, up=up):
        leaf = x.clone().requires_grad_()
        out = forward(leaf)
        return [out.detach(), *torch.autograd.grad(out, [leaf, *wanted], up)]
    return kernels, reference, x, up, run, encoder


def _apart(got, right):
    return [float((a - b).norm() / b.norm()) for a, b in zip(got, right)]


def the_trunks_kernels():
    """Two layers, each with a hidden width of its own, at both networks' head
    sizes, against float32 autograd; the same bits when the backward computes
    the layers again, and without a gradient."""
    for width, d, hidden in ((128, 32, (256, 128)), (256, 64, (512, 384))):
        kernels, reference, x, _, run, encoder = _trunk(width, d, hidden)
        right = run(reference)
        with host_kernels.on_the_host():
            assert turn_trunk.trunk_serves(encoder, CPU, d == 64, backward=True)
            got, again = (run(lambda y: kernels(y, recompute)) for recompute in (None, 0))
            with torch.no_grad():
                bare = kernels(x)
        assert all(torch.equal(a, b) for a, b in zip(got, again)) and torch.equal(bare, got[0])
        apart = _apart(got, right)
        assert apart[0] < 2e-3 and max(apart) < 5e-2, apart         # a ReLU's sign that the rounding turns: 2 % of a gradient


def a_last_layer_of_the_rows_that_are_read():
    """Where a few rows of the last layer are read, it computes these alone: the same bits as among all, and the same
    gradients, whether the way back draws its rows, goes over all that have a gradient (whose sums are then added up in
    another order) or computes the layers again."""
    for width, d, hidden in ((128, 32, (256, 128, 128)), (256, 64, (512, 384))):
        kernels, _, x, up, run, _ = _trunk(width, d, hidden)
        read = torch.arange(3, len(x), 29)
        among = torch.zeros_like(up).index_copy_(0, read, up[read])
        under = 2.0 * float(up[read].norm(dim=1).mean())
        with host_kernels.on_the_host():
            for recompute, draws in ((None, False), (0, False), (None, True), (0, True)):
                of = [turn_trunk.DrawnRows(under, 7, len(hidden), CPU) if draws else None for _ in range(2)]
                want = run(lambda y: kernels(y, recompute, of[0]), among)
                got = run(lambda y: kernels(y, recompute, of[1], read), up[read])
                assert torch.equal(got[0], want[0][read])
                assert max(_apart(got[1:], want[1:])) < 5e-4
                assert not draws or all(torch.equal(a, b) for a, b in zip(got[1:], want[1:]))
                assert not draws or (torch.equal(of[0].went, of[1].went) and 0 < of[1].went[0] < len(read))
            with torch.no_grad():
                assert torch.equal(kernels(x, read=read), want[0][read])


def the_way_back_over_drawn_rows():
    """Three layers' gradients where the way back goes over drawn rows,
    against autograd's with each row's gradient multiplied at each draw by
    what the kernels multiplied it by; a longer row than `under` went on as it
    was, one without a gradient did not, and about as many went on as their
    lengths say."""
    from wesnoth_ai.hip_trunk import TrunkKernels
    draw = TrunkKernels.draw
    for width, d, hidden in ((128, 32, (256, 128, 128)), (256, 64, (512, 384, 256))):
        kernels, reference, x, up, run, _ = _trunk(width, d, hidden)
        gen = torch.Generator().manual_seed(1)
        up = up * torch.rand(len(up), 1, generator=gen) ** 4 * (torch.rand(len(up), 1, generator=gen) < 0.6)
        under, times, chances = float(up.norm(dim=1).mean()), [], []

        def noted(self, dkdv, dq, past, listed, under, offset, tally):
            rows, scale = draw(self, dkdv, dq, past, listed, under, offset, tally)
            on, n = torch.zeros(len(x)), int(rows.rows[0])
            went = rows.rows[1:1 + n].long()
            assert torch.equal(rows.before[1:] - rows.before[:-1] > 0, on.index_fill(0, went, 1.0) > 0)
            assert not rows.rows[1 + n:1 + n + 20].any()
            times.append(on.index_copy(0, went, scale[:n]))
            was = (listed.before[1:] > listed.before[:-1]).nonzero()[:, 0]
            squares = torch.zeros(len(x)) if dkdv is None else dkdv.flatten(1).float().square().sum(1)
            for part in (dq, past):
                if part is not None:
                    squares = squares.index_add(0, was, part[:len(was)].flatten(1).float().square().sum(1))
            chances.append((squares.sqrt() / under).clamp(max=1))
            return rows, scale
        with host_kernels.on_the_host():
            assert all(hip_trunk.trunk_kernels(CPU, width, n) for n in hidden)      # their self-tests draw rows too
            with host_kernels.mock.patch.object(TrunkKernels, "draw", noted):
                settings = [turn_trunk.DrawnRows(under, 7, len(hidden), CPU) for _ in range(2)]
                got = run(lambda y: kernels(y, None, settings[0]), up)
                of = list(times)
                again = run(lambda y: kernels(y, 0, settings[1]), up)
        assert all(torch.equal(a, b) for a, b in zip(got, again)) and len(of) == len(hidden)
        assert settings[0].went.tolist() == [int((by > 0).sum()) for by in of]
        for by, chance in zip(of, chances):
            went = by > 0
            assert (by[went] * chance[went] - 1).abs().max() < 2e-3 and not went[chance == 0].any() and went[chance == 1].all()
            assert abs(float(chance.sum()) - int(went.sum())) < 1.01 and 0.1 < float(went.float().mean()) < 0.9
        apart = _apart(got, run(lambda y: reference(y, of), up))
        assert apart[0] < 2e-3 and max(apart) < 5e-2, apart
        with host_kernels.on_the_host():                    # no row has a gradient: none is drawn
            none = turn_trunk.DrawnRows(under, 7, len(hidden), CPU)
            assert not any(g.any() for g in run(lambda y: kernels(y, None, none), 0.0 * up)[1:]) and not none.went.any()


def a_draw_gives_each_row_its_chance():
    """Over offsets spread evenly, a row is drawn as often as its chance
    says, to the last one, and what it is multiplied by comes to one."""
    from wesnoth_ai.hip_trunk import SURE, TrunkKernels, trunk_kernels
    with host_kernels.on_the_host():
        kernels: TrunkKernels = trunk_kernels(CPU, 128, 128)
        for rows in (1, 300, 1111):
            chance = torch.randint(0, 33, (rows,), generator=torch.Generator().manual_seed(rows)) * (SURE // 32)
            chance[0] = SURE
            went, by, tally = torch.zeros(rows), torch.zeros(rows), torch.zeros(1, dtype=torch.int32)
            for nth in range(32):
                listed, before = torch.empty(1 + rows + 32, dtype=torch.int32), torch.empty(rows + 1, dtype=torch.int32)
                scale = torch.empty(rows)
                kernels._launch("draw", (1, 1), 8, [chance.int(), listed, before, scale, tally, rows, nth * (SURE // 32) + 5])
                n = int(listed[0])
                at = listed[1:1 + n].long()
                assert torch.equal(at, at.unique()) and int(before[-1]) == n
                went[at] += 1
                by[at] += scale[:n]
            assert torch.equal(went * (SURE // 32), chance.float()) and int(tally) == int(went.sum())
            assert (by[chance > 0] / 32 - 1).abs().max() < 1e-6


def a_row_behind_the_relu_does_not_depend_on_its_neighbours():
    """A product that leaves out the neurons that are off in all the rows of
    a tile gives a row the same bits beside any others, and a whole tile of
    rows that are all off the bias alone."""
    from wesnoth_ai.hip_trunk import pairs_for_gradients, pairs_for_rows
    from wesnoth_ai.hip_turns import every_row
    gen, rows, hidden = torch.Generator().manual_seed(0), 61, 256
    with host_kernels.on_the_host():
        for width in (384, 256, 128):                            # three, two and one block of outputs a wave
            kernels = hip_trunk.trunk_kernels(CPU, width, hidden)
            f = torch.where(torch.rand(rows, hidden, generator=gen) < 0.1, torch.randn(rows, hidden, generator=gen), 0.0).half()
            f[8:32] = 0.0
            second, first = torch.randn(width, hidden, generator=gen).half(), torch.randn(hidden, width, generator=gen).half()
            bias, past = torch.randn(width, generator=gen), torch.randn(rows, width, generator=gen).half()
            order, every = torch.randperm(rows, generator=gen), every_row(rows, CPU)
            for of in (lambda at: kernels.linear(3, f[at], pairs_for_rows(second), bias),
                       lambda at: kernels.back(2, f[at], pairs_for_gradients(first), every, past[at])):
                assert torch.equal(of(torch.arange(rows))[order], of(order))
            assert torch.equal(kernels.linear(3, f, pairs_for_rows(second), bias)[8:32], bias.half().expand(24, width))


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


def a_pass_over_drawn_rows():
    """The pass's gradient (tools/pg_game_pass.py) where its way back goes
    over drawn rows: over all that have a gradient it is the exact one, the
    same groups give the same bits again, and its figures say how many went
    on."""
    import tempfile
    from helpers import pg_games
    from test_pg_game_pass import with_results
    from tools.pg_game_pass import GamePass, GamePassConfig
    with (host_kernels.mock.patch.dict(pg_games.TINY_ARCH, d_model=128, num_heads=4, d_ff=256, num_layers=2),
          host_kernels.on_the_host(), tempfile.TemporaryDirectory() as folder):
        played = pg_games.played_turn_games(1)
        records, _ = with_results(played.records, dict(zip(sorted(played.records), ("win", "loss"))), Path(folder) / "games")

        def run(under):
            made = GamePass(played.checkpoint, records, CPU, GamePassConfig(streams=8, played_memories=True, rows_under=under))
            made.autocast = made.turns.autocast = torch.float16
            done = made.run()
            return torch.cat([g.reshape(-1) for g in done["total"].values()]), done
        (exact, plain), (every, told), (some, fewer), (again, _) = (run(under) for under in (0.0, 1e-9, 0.02, 0.02))
    assert plain["drawn"] is None and "went" not in plain["groups"][0]
    assert (every - exact).norm() < 1e-3 * exact.norm() and told["drawn"]["by_draw"][1] > 0.9 > told["drawn"]["by_draw"][0]
    assert torch.equal(some, again) and 1e-3 < (some - exact).norm() / exact.norm() < 0.3
    assert 0.1 < fewer["drawn"]["share"] < 0.8 and len(fewer["drawn"]["by_draw"]) == 2


def a_product_over_drawn_rows():
    """The same for a product with the policy's curvature (tools/policy_curvature.py)."""
    import tempfile
    from helpers import pg_games
    from test_pg_game_pass import with_results
    from tools.pg_game_pass import GamePass, GamePassConfig
    with (host_kernels.mock.patch.dict(pg_games.TINY_ARCH, d_model=128, num_heads=4, d_ff=256, num_layers=2),
          host_kernels.on_the_host(), tempfile.TemporaryDirectory() as folder):
        played = pg_games.played_turn_games(1)
        records, _ = with_results(played.records, dict(zip(sorted(played.records), ("win", "loss"))), Path(folder) / "games")
        made = GamePass(played.checkpoint, records, CPU, GamePassConfig(streams=8))
        made.autocast = made.turns.autocast = torch.float16

        def product(under):
            curvature = made._curvature(sorted(made.lengths))
            curvature.rows_under = under
            d = curvature.start.std() * torch.randn(curvature.flat.size, generator=torch.Generator().manual_seed(1))
            return curvature.product(d), curvature.went / max(curvature.rows, 1)
        (exact, none), (every, most), (some, fewer) = (product(under) for under in (0.0, 1e-9, 0.003))
    assert none == 0 and (every - exact).norm() < 1e-3 * exact.norm() and 0 < fewer < 0.9 * most
    assert 1e-3 < (some - exact).norm() / exact.norm() < 0.3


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


def the_self_tests_see_a_fault_in_drawn_rows():
    """A gradient that is wrong only where the way back goes over drawn rows
    would end no pass: the self-tests refuse the kernels before one."""
    for old, new in (("chance[r] = c == 0 && x > 0.f ? 1 : c;", "chance[r] = 0;"),
                     ("scale[n] = (float)SURE / c;", "scale[n] = 1.f;"),
                     ("dkdv + (long long)r * (2 * D), by", "dkdv + (long long)n * (2 * D), by"),
                     ("of = (long long)list[r] * D", "of = (long long)r * D"),
                     ("(long long)as_scalars(listed)[1 + first + r] * OUT + m", "(long long)(first + r) * OUT + m"),
                     ("(long long)at[l] * (IN * 2)", "(long long)(n + l) * (IN * 2)")):
        with host_kernels.on_the_host(_replaced(old, new)), pytest.raises(RuntimeError, match="a draw that is none|self-test"):
            hip_trunk.trunk_kernels(CPU, 128, 128)
    with host_kernels.on_the_host(lambda source: source.replace("row = listed[1 + at]", "row = at")):
        with pytest.raises(RuntimeError, match="self-test"):
            hip_turns._backward_for(CPU, False)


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
                                   a_row_behind_the_relu_does_not_depend_on_its_neighbours,
                                   a_last_layer_of_the_rows_that_are_read,
                                   the_way_back_over_drawn_rows, a_draw_gives_each_row_its_chance, a_pass_over_drawn_rows,
                                   a_product_over_drawn_rows,
                                   the_self_tests_see_a_fault_in_drawn_rows, a_player_and_a_pass_compute_the_rows_alike],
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
