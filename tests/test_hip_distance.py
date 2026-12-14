"""The attention's distance term on the RX 6600 (wesnoth_ai/hip_distance.py):
its dispatch off ROCm and its references on the CPU, and on a ROCm GPU the
kernel with the term against SDPA with the term as its float mask (and
against the kernel without it when the table is zero), its
backward against fp32 autograd (the table's gradient included), the
dispatch of the packed attention, and a network with the term: its fused
fp16 loop and its fp16 gradients against the fp32 reference. The GPU
checks skip without a ROCm build and a GPU the kernels serve (CI has
neither); on the local RX 6600 they run under the ROCm venv.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

import wesnoth_ai.hip_distance as hd  # noqa: E402
from wesnoth_ai.attention_distance import DISTANCE_ENTRIES, NO_PLACE_CODE, DistanceTerm, place_codes  # noqa: E402
from wesnoth_ai.hip_distance import (  # noqa: E402
    closed_form_gradients, fixed_problem, hip_distance_applies, hip_distance_attention,
    hip_distance_attention_trainable, hip_distance_backward_applies, reference_with_term,
)
from wesnoth_ai.hip_kernels import HEAD_DIMS, hip_varlen_applies, hip_varlen_attention  # noqa: E402
from wesnoth_ai.packed_trunk import PackedIndex, packed_attention  # noqa: E402

CPU = torch.device("cpu")
FIELDS = ("actor_logits", "type_logits", "target_logits", "weapon_logits", "value_logits")
# Each tensor's largest error over its reference's largest magnitude, as
# tests/test_hip_kernels.py reads the backward without the term.
GRAD_REL = 5e-3


def test_dispatch_off_rocm():
    """No distance kernel on a CPU device or off a ROCm build, and asking
    builds nothing there."""
    assert not hip_distance_applies(CPU, torch.float16)
    assert not hip_distance_backward_applies(CPU, torch.float16)
    if torch.version.hip is None:
        assert not hip_distance_applies(torch.device("cuda"), torch.float16)
        assert not hip_distance_backward_applies(torch.device("cuda"), torch.float16)
        assert not hd._forward and not hd._backward


def _autograd(q, k, v, g, cu_host, table, places):
    """out, dq, dk, dv and the table's gradient of sum(out * g) by fp32
    autograd through SDPA with the term as its float mask."""
    leaves = [t.detach().float().requires_grad_(True) for t in (q, k, v)]
    tab = table.detach().float().clone().requires_grad_(True)
    out = reference_with_term(*leaves, cu_host, tab, places)
    (out * g.float()).sum().backward()
    return {"out": out.detach(), "dq": leaves[0].grad, "dk": leaves[1].grad, "dv": leaves[2].grad,
            "dtable": tab.grad}


def test_the_closed_form_with_the_term_matches_autograd():
    """The backward's self-test reference (no autograd) against SDPA's
    autograd with the term as its mask, in float32 on the CPU."""
    (q, k, v), g, places, table, cu_host, _cu = fixed_problem([1, 6, 23, 40], 3, 8, CPU, seed=12)
    want = _autograd(q, k, v, g, cu_host, table, places)
    got = closed_form_gradients(q, k, v, g, cu_host, table, places)
    assert set(got) == set(want)
    for name in want:
        assert torch.allclose(got[name], want[name], atol=2e-5), name
    assert tuple(got["dtable"].shape) == (3, DISTANCE_ENTRIES) and got["dtable"].abs().max() > 1e-2


def test_the_references_are_float32_inside_an_fp16_autocast():
    """The kernels' first use, and so their self-tests, can come inside the
    gradient pass's or the server's fp16 autocast: the references give the
    same float32 there."""
    with torch.autocast("cpu", dtype=torch.float16):
        casts = (torch.ones(2, 2) @ torch.ones(2, 2)).dtype == torch.float16
    if not casts:
        pytest.skip("this torch's CPU autocast does not cast to fp16")
    (q, k, v), g, places, table, cu_host, _cu = fixed_problem([5, 19], 2, 8, CPU, seed=3)
    out = reference_with_term(q, k, v, cu_host, table, places)
    grads = closed_form_gradients(q, k, v, g, cu_host, table, places)
    with torch.autocast("cpu", dtype=torch.float16):
        out_in = reference_with_term(q, k, v, cu_host, table, places)
        grads_in = closed_form_gradients(q, k, v, g, cu_host, table, places)
    assert out_in.dtype == torch.float32 and torch.equal(out_in, out)
    for name, t in grads.items():
        assert grads_in[name].dtype == torch.float32 and torch.equal(grads_in[name], t), name


def test_a_term_of_another_shape_never_reaches_a_kernel():
    (q, k, v), _g, places, table, _cu_host, _cu = fixed_problem([4, 9], 2, 32, CPU, seed=1)
    with pytest.raises(ValueError, match="2 heads"):
        hd._kernel_term(DistanceTerm(torch.zeros(3, DISTANCE_ENTRIES), places), q)
    with pytest.raises(ValueError, match="packed"):
        hd._kernel_term(DistanceTerm(table, places[:-1]), q)
    kept = DistanceTerm(table, places)
    got_places, tab = hd._kernel_term(kept, q)
    assert got_places.dtype == torch.int32 and tab.dtype == torch.float32
    assert torch.allclose(tab, table * 1.4426950408889634)        # the kernels' scores are in base 2
    assert hd._kernel_term(kept, q)[1] is tab                     # one copy serves every layer


def test_a_layer_recomputed_in_turn_reads_the_kernel_form_it_is_handed(monkeypatch):
    """The layers recomputed in turn are handed the table's kernel form,
    built once for the trunk: the form is what `_kernel_term` builds, and a
    layer's attention reads the handed tensors and builds none."""
    import torch.nn as nn

    import wesnoth_ai.packed_trunk as pt
    (q, _k, _v), _g, places, table, cu_host, cu = fixed_problem([5, 19], 2, 32, CPU, seed=2)
    built = hd._kernel_term(DistanceTerm(table, places), q)
    form = hd.kernel_form(table, places)
    assert all(torch.equal(a, b) and a.dtype == b.dtype for a, b in zip(form, built))

    builds, read = [], []
    monkeypatch.setattr(hd, "kernel_form", lambda *a: builds.append(1) or form)
    monkeypatch.setattr(pt, "_distance_attention",
                        lambda q, k, v, index, distance: read.append(hd._kernel_term(distance, q)) or q)
    layer = nn.TransformerEncoderLayer(64, 2, 128, dropout=0.0)
    x = torch.randn(cu_host[-1], 64)
    pt._layer_from_tensors(layer, x, cu, cu_host, max(b - a for a, b in zip(cu_host[:-1], cu_host[1:])),
                           table, form[0], form[1])
    assert not builds and len(read) == 1 and read[0][0] is form[0] and read[0][1] is form[1]


def test_a_handed_kernel_form_is_still_checked_against_the_tokens():
    """A term that was handed its kernel form is checked like one that
    builds it: places for another token count are refused before a kernel
    could index by them."""
    (q, _k, _v), _g, places, table, _cu_host, _cu = fixed_problem([5, 19], 2, 32, CPU, seed=3)
    short = places[:-1]
    term = hd.hand_kernel_form(DistanceTerm(table, short), hd.kernel_form(table, short))
    with pytest.raises(ValueError, match="places"):
        hd._kernel_term(term, q)


def test_a_trunk_recomputed_in_turn_builds_the_kernel_form_once(monkeypatch):
    """One packed_trunk call with its layers recomputed in turn, forward and
    backward, builds the table's kernel form once (the reference attention
    on the CPU reads the term's own bias; the form is built all the same)."""
    import torch.nn as nn

    import wesnoth_ai.packed_trunk as pt
    _qkv, _g, places, table, cu_host, cu = fixed_problem([5, 19], 2, 32, CPU, seed=4)
    builds = []
    form = hd.kernel_form
    monkeypatch.setattr(pt, "kernel_form", lambda *a: builds.append(1) or form(*a))
    monkeypatch.setattr(hd, "kernel_form", lambda *a: builds.append(1) or form(*a))
    torch.manual_seed(0)
    encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(64, 2, 128, dropout=0.0), 3,
                                    enable_nested_tensor=False)
    x = torch.randn(cu_host[-1], 64, requires_grad=True)
    tab = table.clone().requires_grad_(True)
    out = pt.packed_trunk(encoder, x, _index(cu_host, cu), DistanceTerm(tab, places), recompute_layers_from=0)
    out.pow(2).sum().backward()
    assert len(builds) == 1 and x.grad is not None and tab.grad is not None


def _rocm_kernel() -> bool:
    return (torch.version.hip is not None and torch.cuda.is_available()
            and hip_varlen_applies(torch.device("cuda"), torch.float16, 32))


rocm = pytest.mark.skipif(not _rocm_kernel(), reason="needs a ROCm GPU the HIP kernel serves")
DEV = torch.device("cuda")


def _index(cu, cu_dev):
    return PackedIndex(src=None, kind=None, actor=None, hex=None, unit=None, glob=None,
                       cu_seqlens=cu_dev, cu_host=cu, max_len=max(b - a for a, b in zip(cu[:-1], cu[1:])))


def _lens(seed):
    """Segments of 1 token, on and around the kernels' tiles and blocks, and
    up to the corpus's longest (692 tokens with the memory)."""
    rng = random.Random(seed)
    lens = [1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 97, 129, 692] + [rng.randint(141, 692) for _ in range(4)]
    rng.shuffle(lens)
    return lens


@rocm
def test_the_kernels_build_without_a_spill():
    """Both modules build and pass their self-tests on this device, and no
    kernel spills registers to scratch memory."""
    assert hip_distance_applies(DEV, torch.float16, 32) and hip_distance_backward_applies(DEV, torch.float16, 64)
    for kern in (hd._forward_for(DEV), hd._backward_for(DEV)):
        for name, res in kern.resources().items():
            assert res["scratch_bytes"] == 0, (name, res)


@rocm
@pytest.mark.parametrize("d", HEAD_DIMS)
def test_kernel_with_the_term_matches_sdpa(d):
    lens = _lens(d)
    (q, k, v), _g, places, table, cu_host, cu = fixed_problem(lens, 384 // d, d, DEV, seed=d)
    out = hip_distance_attention(q, k, v, cu, max(lens), DistanceTerm(table, places))
    assert out.shape == q.shape and out.is_contiguous()
    err = (out.float() - reference_with_term(q, k, v, cu_host, table, places)).abs().max().item()
    assert err < 1e-2, err
    # The term moves the output. At zero it adds nothing: the kernel without it, to the
    # rounding of a score (the compiler contracts the two kernels' arithmetic differently;
    # read 2026-12-04: one output in ten thousand lands an fp16 step away, 2.4e-4 at most).
    plain = hip_varlen_attention(q, k, v, cu, max(lens))
    assert (out.float() - plain.float()).abs().max().item() > 0.1
    zero = hip_distance_attention(q, k, v, cu, max(lens), DistanceTerm(torch.zeros_like(table), places))
    assert (zero.float() - plain.float()).abs().max().item() <= 1e-3
    assert (zero != plain).float().mean().item() < 1e-3


@rocm
@pytest.mark.parametrize("d", HEAD_DIMS)
def test_backward_with_the_term_matches_autograd(d):
    """The forward with its log-sum-exp, dq, dk, dv and the table's gradient
    against fp32 autograd through SDPA with the term as its mask."""
    lens = _lens(10 + d)
    (q, k, v), g, places, table, cu_host, cu = fixed_problem(lens, 384 // d, d, DEV, seed=20 + d)
    assert hip_distance_backward_applies(DEV, torch.float16, d)
    leaves = [t.detach().requires_grad_(True) for t in (q, k, v)]
    tab = table.clone().requires_grad_(True)
    out = hip_distance_attention_trainable(*leaves, cu, max(lens), DistanceTerm(tab, places), rows=cu_host[-1])
    assert "HipDistanceAttention" in type(out.grad_fn).__name__
    (out.float() * g.float()).sum().backward()
    want = _autograd(q, k, v, g, cu_host, table, places)
    got = {"out": out.detach().float(), "dq": leaves[0].grad.float(), "dk": leaves[1].grad.float(),
           "dv": leaves[2].grad.float(), "dtable": tab.grad}
    assert tab.grad.dtype == table.dtype and tuple(tab.grad.shape) == tuple(table.shape)
    errors = {name: ((got[name] - want[name]).abs().max() / want[name].abs().max()).item() for name in want}
    assert max(errors.values()) < GRAD_REL, errors
    # The forward of the kernel with a backward is the inference kernel's, bit for bit.
    assert torch.equal(out.detach(), hip_distance_attention(q, k, v, cu, max(lens), DistanceTerm(table, places)))


@rocm
def test_packed_attention_with_the_term_takes_the_distance_kernels():
    """Without a gradient wanted, the kernel; with one wanted by an input or
    by the table alone, the kernel with its backward; fp32 keeps the
    per-segment SDPA with the term as its mask."""
    (q, k, v), _g, places, table, cu_host, cu = fixed_problem([7, 40], 12, 32, DEV, seed=4)
    index = _index(cu_host, cu)
    term = DistanceTerm(table, places)
    with torch.no_grad():
        assert torch.equal(packed_attention(q, k, v, index, term), hip_distance_attention(q, k, v, cu, 40, term))
    tab = table.clone().requires_grad_(True)
    out = packed_attention(q, k, v, index, DistanceTerm(tab, places))
    assert "HipDistanceAttention" in type(out.grad_fn).__name__
    out.float().pow(2).sum().backward()
    assert torch.isfinite(tab.grad).all() and tab.grad.abs().max() > 0
    out_q = packed_attention(q.detach().requires_grad_(True), k, v, index, term)
    assert "HipDistanceAttention" in type(out_q.grad_fn).__name__
    out32 = packed_attention(q.float(), k.float(), v.float(), index, DistanceTerm(tab, places))
    assert "HipDistanceAttention" not in type(out32.grad_fn).__name__
    assert (out32 - reference_with_term(q, k, v, cu_host, table, places)).abs().max().item() < 1e-5


@rocm
def test_rows_past_the_offsets_get_no_gradient_and_give_the_table_none():
    """Rows past the offsets' last get zero gradients, and the table's
    gradient is the one of the rows within the offsets."""
    (q, k, v), g, places, table, cu_host, _cu = fixed_problem([5, 30, 9], 12, 32, DEV, seed=6)      # 44 rows
    used = cu_host[-2]
    cu_short = torch.tensor(cu_host[:-1], dtype=torch.int32, device=DEV)   # the last 9 rows are spare
    want = _autograd(q[:used], k[:used], v[:used], g[:used], cu_host[:-1], table, places[:used])
    for rows in (None, used):
        leaves = [t.detach().requires_grad_(True) for t in (q, k, v)]
        tab = table.clone().requires_grad_(True)
        out = hip_distance_attention_trainable(*leaves, cu_short, 30, DistanceTerm(tab, places), rows=rows)
        (out[:used].float() * g[:used].float()).sum().backward()
        for t in leaves:
            assert torch.isfinite(t.grad[:used]).all() and (t.grad[used:] == 0).all()
        rel = ((tab.grad - want["dtable"]).abs().max() / want["dtable"].abs().max()).item()
        assert rel < GRAD_REL, (rows, rel)


@rocm
def test_a_device_without_the_distance_kernels_keeps_the_reference(monkeypatch):
    """Where the build or its check failed, the packed attention runs SDPA
    per segment with the term as its mask."""
    (q, k, v), _g, places, table, cu_host, cu = fixed_problem([7, 40], 4, 32, DEV, seed=9)
    monkeypatch.setattr(hd, "_forward", {torch.cuda.current_device(): None})
    assert not hip_distance_applies(DEV, torch.float16, 32)
    assert not hip_distance_backward_applies(DEV, torch.float16, 32)
    with torch.no_grad():
        out = packed_attention(q, k, v, _index(cu_host, cu), DistanceTerm(table, places))
    assert out.dtype == torch.float16
    assert (out.float() - reference_with_term(q, k, v, cu_host, table, places)).abs().max().item() < 2e-2


def _network(heads: int, seed: int):
    """A small random network with a loud table, and streams of random
    sizes with their places: (model, streams, places)."""
    from wesnoth_ai.model import WesnothModel
    torch.manual_seed(seed)
    d = 128
    model = WesnothModel(d_model=d, num_layers=2, num_heads=heads, d_ff=256, attention_distance=True).to(DEV).eval()
    gen = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        model.distance_table.copy_(torch.randn(heads, DISTANCE_ENTRIES, generator=gen))
    rng = random.Random(seed + 2)
    sizes = [(rng.randint(1, 30), rng.randint(0, 7), rng.randint(100, 600)) for _ in range(8)]
    B = len(sizes)
    H_max, U_max, R_max = (max(s[i] for s in sizes) for i in (2, 0, 1))
    streams = tuple(torch.randn(B, n, d, generator=gen).to(DEV) for n in (H_max, U_max, R_max, 1, 1)) + (sizes,)
    xy = torch.randint(0, 80, (2, B * (H_max + U_max)), generator=gen).numpy()
    board = torch.from_numpy(place_codes(xy[0], xy[1])).view(B, H_max + U_max)
    places = torch.cat([board, board.new_full((B, R_max), NO_PLACE_CODE)], dim=1).to(DEV)
    return model, streams, places


def _worst(got, ref, field):
    diff = scale = 0.0
    for x, y in zip(got.samples(), ref.samples()):
        xf, yf = getattr(x, field), getattr(y, field)
        fin = torch.isfinite(yf)
        assert torch.equal(fin, torch.isfinite(xf)), field
        if fin.any():
            diff = max(diff, (xf - yf).abs()[fin].max().item())
            scale = max(scale, yf.abs()[fin].max().item())
    return diff, scale


@rocm
@pytest.mark.parametrize("heads", [4, 2])            # head sizes 32 and 64
def test_a_distance_networks_fused_fp16_loop_matches_fp32(heads):
    """The fused fp16 loop with the distance kernel against the packed
    trunk in fp32 (SDPA per segment with the term as its mask), over every
    sample's real slots; and the table moves the output."""
    model, streams, places = _network(heads, seed=5)
    calls = []
    fused = model._run_hip_fp16_trunk
    model._run_hip_fp16_trunk = lambda x, index, distance=None: calls.append(distance) or fused(x, index, distance)
    with torch.no_grad():
        ref = model.forward_streams(*streams, places=places)
        assert not calls
        with torch.autocast("cuda", dtype=torch.float16):
            got = model.forward_streams(*streams, places=places).float32()
        assert len(calls) == 1 and calls[0] is not None, "the fp16 forward did not take the fused loop with the term"
        loud = model.distance_table.detach().clone()
        model.distance_table.zero_()
        silent = model.forward_streams(*streams, places=places)
        model.distance_table.copy_(loud)
    for f in FIELDS:
        diff, scale = _worst(got, ref, f)
        assert diff <= 0.02 * max(scale, 1.0), (f, diff, scale)
    assert max(_worst(silent, ref, f)[0] for f in FIELDS) > 0.05, "the table barely moves the output"


@rocm
@pytest.mark.parametrize("heads", [4, 2])
def test_a_distance_networks_fp16_gradients_match_fp32(heads):
    """With a gradient wanted in eval mode (the gradient pass's case), the
    fp16 forward runs packed_trunk with the distance kernel's backward; the
    gradients of a loss over every head, the table's included, match the
    fp32 forward's."""
    model, streams, places = _network(heads, seed=8)
    fused_calls = []
    model._run_hip_fp16_trunk = lambda *a, **kw: fused_calls.append(1)

    def gradients(fp16):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            out = model.forward_streams(*streams, places=places)
        loss = 0.0
        for x in out.float32().samples():
            for f in FIELDS:
                t = getattr(x, f)
                loss = loss + t[torch.isfinite(t)].pow(2).mean()
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in model.encoder.named_parameters() if p.grad is not None}
        return {**grads, "distance_table": model.distance_table.grad.detach().clone()}
    ref = gradients(False)
    got = gradients(True)
    assert not fused_calls, "a forward that wants a gradient took the fused inference loop"
    assert set(got) == set(ref) and ref["distance_table"].abs().max() > 0
    rel = {n: ((got[n] - ref[n]).abs().max() / ref[n].abs().max()).item() for n in ref}
    assert max(rel.values()) < 0.05, sorted(rel.items(), key=lambda kv: -kv[1])[:3]
    # A gradient wanted by the table alone (every other weight frozen, so the trunk's input
    # wants none) keeps off the fused loop too.
    for p in model.parameters():
        p.requires_grad_(False)
    model.distance_table.requires_grad_(True)
    alone = gradients(True)
    assert not fused_calls and set(alone) == {"distance_table"}
    table_rel = ((alone["distance_table"] - ref["distance_table"]).abs().max() / ref["distance_table"].abs().max())
    assert table_rel.item() < 0.05, table_rel


@rocm
def test_a_trunk_recomputed_in_turn_on_the_card_builds_the_form_once_and_keeps_the_gradient(monkeypatch):
    """One packed_trunk call in fp16 with a gradient, its layers recomputed
    in turn, builds the table's kernel form once, and its gradient is the
    one of the layers kept together, bit for bit for the trunk's input and
    every weight. The table's gradient is the same sum taken in another
    order (the kernel returns it a layer at a time, and the layers'
    checkpoints accumulate it in their own order), so it is held to the
    allowance of tests/test_pg_teach.py's test of the same change: 1e-5 of
    its largest entry."""
    import torch.nn as nn

    import wesnoth_ai.packed_trunk as pt
    lens = _lens(11)
    cu_host = [0]
    for n in lens:
        cu_host.append(cu_host[-1] + n)
    cu = torch.tensor(cu_host, dtype=torch.int32, device=DEV)
    gen = torch.Generator().manual_seed(12)
    heads, d = 4, 128                                          # head size 32
    xy = torch.randint(0, 80, (2, cu_host[-1]), generator=gen).numpy()
    places = torch.from_numpy(place_codes(xy[0], xy[1]))
    places[::7] = NO_PLACE_CODE                                # tokens that stand nowhere
    places = places.to(DEV)
    torch.manual_seed(13)
    encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0), 3,
                                    enable_nested_tensor=False).to(DEV).eval()
    table = nn.Parameter(torch.randn(heads, DISTANCE_ENTRIES, generator=gen).to(DEV))
    x0 = torch.randn(cu_host[-1], d, generator=gen).to(DEV)
    g = torch.randn(cu_host[-1], d, generator=gen).to(DEV)
    builds = []
    form = hd.kernel_form
    monkeypatch.setattr(pt, "kernel_form", lambda *a: builds.append(1) or form(*a))
    monkeypatch.setattr(hd, "kernel_form", lambda *a: builds.append(1) or form(*a))

    def gradients(layers_from):
        encoder.zero_grad(set_to_none=True)
        table.grad = None
        x = x0.clone().requires_grad_(True)
        del builds[:]
        with torch.autocast("cuda", dtype=torch.float16):
            out = pt.packed_trunk(encoder, x, _index(cu_host, cu), DistanceTerm(table, places),
                                  recompute_layers_from=layers_from)
        (out.float() * g).sum().backward()
        grads = {n: p.grad.detach().clone() for n, p in encoder.named_parameters()}
        return {**grads, "x": x.grad.detach().clone(), "distance_table": table.grad.detach().clone()}, len(builds)

    ref, _ = gradients(None)
    got, built = gradients(0)
    assert built == 1
    assert set(got) == set(ref) and ref["distance_table"].abs().max() > 0
    for name, want in ref.items():
        if name == "distance_table":
            assert float((got[name] - want).abs().max()) <= 1e-5 * float(want.abs().max())
        else:
            assert torch.equal(got[name], want), name
