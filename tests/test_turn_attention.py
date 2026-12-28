"""The attention of a turn read as one sequence: its definition in plain
torch (wesnoth_ai/turn_attention.py) and its kernels on the RX 6600
(wesnoth_ai/hip_turns.py).

On the CPU: the rows' codes and which row sees which on hand-made cases; the
reference attention against a softmax written out over the rows in force; that
no row's output depends on what comes after it; the closed-form gradients that
the kernels are checked against, against autograd's through the reference; and
what the entry points refuse before a kernel is asked for.

On a ROCm GPU the kernels serve (the RX 6600 under the ROCm venv; CI has none):
the entry points against the reference and its autograd, and a turn computed
decision by decision over kept keys and values against the whole turn.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

import wesnoth_ai.hip_turns as ht
from wesnoth_ai.attention_distance import DISTANCE_ENTRIES, NO_PLACE_CODE, DistanceTerm, pair_entries
from wesnoth_ai.hip_distance import _SELF_TEST_TOL
from wesnoth_ai.hip_kernels import HEAD_DIMS, hip_varlen_applies
from wesnoth_ai.hip_turns import (
    closed_form_gradients, fixed_turns, hip_turn_applies, hip_turn_attention, hip_turn_attention_cached,
    hip_turn_attention_trainable, hip_turn_backward_applies, turn_problem,
)
from wesnoth_ai.host_copy import to_device
from wesnoth_ai.turn_attention import (
    NEVER, births, deaths, life_codes, reference_turn_attention, segment_masks, visible,
)

CPU = torch.device("cpu")
DEVICE = torch.device("cuda")
# Each gradient's largest error over its largest magnitude: in float32 on the
# CPU, and of the fp16 kernels, as tests/test_hip_kernels.py reads the others.
FLOAT32_REL = 2e-5
GRAD_REL = 5e-3
WITH_AND_WITHOUT = pytest.mark.parametrize("distance", [False, True], ids=["without the term", "with the term"])

# A small batch of turns, as (births, deaths) of each one's rows: rows that
# leave while others stay, a row that dies at the turn's end, a decision that
# brought none, and a turn of one row.
SMALL = (([0, 0, 0, 1, 1, 2, 2], [1, NEVER, 2, 2, NEVER, 3, NEVER]), ([0], [NEVER]),
         ([0, 0, 3, 3, 4], [3, NEVER, 4, NEVER, NEVER]))


def _small_turns(d: int = 8):
    b, dead = ([np.array(t[i]) for t in SMALL] for i in (0, 1))
    return turn_problem(b, dead, 2, d, CPU, seed=0)


def _reference(t, q, k, v, table):
    """The reference attention of the turns `t` in q's dtype."""
    term = None if table is None else DistanceTerm(table, t.places)
    return reference_turn_attention(q, k, v, t.cu_host, segment_masks(t.life, t.cu_host, q.dtype, term))


# ---------------------------------------------------------------------
# The definition
# ---------------------------------------------------------------------

def test_a_code_holds_a_birth_and_a_death():
    """Both halves are unsigned, so a death of 2^15 or more, NEVER first of
    all, comes back through the int32's sign."""
    birth, death = [0, 0, 3, 0x7FFF, 0xFFFE], [1, NEVER, 4, 0x8000, NEVER]
    codes = life_codes(birth, death)
    assert codes.dtype == np.int32
    assert codes.tolist() == [0x10000, -0x10000, 0x40003, 0x80007FFF - 2 ** 32, -2]
    life = torch.from_numpy(codes)
    assert births(life).tolist() == birth and deaths(life).tolist() == death
    assert life_codes([], []).shape == (0,)


@pytest.mark.parametrize("birth, death", [(-1, 3), (2, 2), (4, 3), (5, NEVER + 1)])
def test_a_life_that_is_none_is_refused(birth, death):
    with pytest.raises(ValueError, match="dies after its birth"):
        life_codes([0, birth], [NEVER, death])


def test_which_rows_a_row_sees():
    """The rows born by then and not dead yet: a row that dies at a decision
    is not seen by the rows born there."""
    life = torch.from_numpy(life_codes([0, 0, 1, 2, 2], [2, NEVER, 2, NEVER, 3]))
    want = [[1, 1, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0],
            [0, 1, 0, 1, 1],
            [0, 1, 0, 1, 1]]
    assert visible(life, life).int().tolist() == want
    assert visible(life[3:], life[:3]).int().tolist() == [row[:3] for row in want[3:]]
    late = torch.from_numpy(life_codes([0x7FFF, 0x8000, 0x8001], [0x8000, 0x8001, NEVER]))
    assert visible(late, late).int().tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


@WITH_AND_WITHOUT
def test_the_reference_is_a_softmax_over_the_rows_in_force(distance):
    """Pair by pair in float64: the rows that do not count are left out of the
    sum, not given a small weight."""
    t = _small_turns()
    q, k, v = (x.double() for x in (t.q, t.k, t.v))
    table = t.table.double() if distance else None
    got = _reference(t, q, k, v, table)
    want = torch.zeros_like(got)
    for lo, hi in zip(t.cu_host[:-1], t.cu_host[1:]):
        entries = pair_entries(t.places[lo:hi])
        for i in range(lo, hi):
            keys = [j for j in range(lo, hi) if t.birth[j] <= t.birth[i] < t.death[j]]
            for h in range(q.shape[1]):
                scores = torch.stack([(q[i, h] * k[j, h]).sum() / math.sqrt(q.shape[2]) for j in keys])
                if distance:
                    scores = scores + table[h, entries[i - lo, [j - lo for j in keys]]]
                weights = scores.exp() / scores.exp().sum()
                want[i, h] = sum(w * v[j, h] for w, j in zip(weights, keys))
    assert torch.allclose(got, want, rtol=1e-12, atol=1e-12)


@WITH_AND_WITHOUT
def test_a_row_depends_on_nothing_that_comes_later(distance):
    """Other rows in the place of those born from decision 2 on leave the
    earlier rows' outputs as they are, to the bit. So does cutting them, and
    not knowing yet which rows will die there."""
    t = _small_turns()
    table = t.table.double() if distance else None
    q, k, v = (x.double() for x in (t.q, t.k, t.v))
    late = torch.from_numpy(t.birth >= 2)
    out = _reference(t, q, k, v, table)
    changed = _reference(t, *(torch.where(late[:, None, None], 3 * x + 1, x) for x in (q, k, v)), table)
    assert torch.equal(changed[~late], out[~late]) and not torch.equal(changed[late], out[late])
    kept = [np.flatnonzero(t.birth[lo:hi] < 2) + lo for lo, hi in zip(t.cu_host[:-1], t.cu_host[1:])]
    rows = torch.from_numpy(np.concatenate(kept))
    cu_host = np.cumsum([0] + [len(r) for r in kept]).tolist()
    known = torch.from_numpy(life_codes(t.birth[rows], np.where(t.death[rows] < 2, t.death[rows], NEVER)))
    term = DistanceTerm(table, t.places[rows]) if distance else None
    cut = reference_turn_attention(q[rows], k[rows], v[rows], cu_host,
                                   segment_masks(known, cu_host, torch.float64, term))
    assert torch.allclose(cut, out[rows], rtol=1e-12, atol=1e-12)


def _autograd(t, g, distance):
    """out, dq, dk, dv and the table's gradient of sum(out * g) by float32
    autograd through the reference attention."""
    leaves = [x.detach().float().requires_grad_(True) for x in (t.q, t.k, t.v)]
    table = t.table.detach().float().requires_grad_(True) if distance else None
    out = _reference(t, *leaves, table)
    (out * g.float()).sum().backward()
    grads = {"out": out.detach(), **{name: x.grad for name, x in zip(("dq", "dk", "dv"), leaves)}}
    return {**grads, "dtable": table.grad} if distance else grads


def _worst(got, want):
    assert got.keys() == want.keys()
    return max(((got[name].float() - w).abs().max() / w.abs().max()).item() for name, w in want.items())


@WITH_AND_WITHOUT
def test_the_closed_form_gradients_are_autograds(distance):
    """What the kernels' backward is checked against, and that a caller's
    autocast does not reach it."""
    t = fixed_turns(32, CPU, heads=2)
    args = (t.q, t.k, t.v, t.g, t.cu_host, t.life, *((t.table, t.places) if distance else ()))
    got = closed_form_gradients(*args)
    assert _worst(got, _autograd(t, t.g, distance)) < FLOAT32_REL
    with torch.autocast("cpu", dtype=torch.bfloat16):
        inside = closed_form_gradients(*args)
    assert all(torch.equal(inside[name], x) for name, x in got.items())


# ---------------------------------------------------------------------
# The kernels' entry points off the card
# ---------------------------------------------------------------------

@WITH_AND_WITHOUT
def test_dispatch_off_rocm(distance):
    """No kernel on a CPU device or off a ROCm build, and asking builds none."""
    devices = [CPU] + [torch.device("cuda")] * (torch.version.hip is None)
    for device in devices:
        assert not hip_turn_applies(device, torch.float16, distance=distance)
        assert not hip_turn_backward_applies(device, torch.float16, distance=distance)
    if torch.version.hip is None:
        assert not ht._forward[distance] and not ht._backward[distance]


def test_what_a_kernel_would_misread_never_reaches_one(monkeypatch):
    """The kernels read raw pointers, so the entry points refuse numbers of
    another count or type, half a distance term, and a gradient that would be
    lost, before they ask for a kernel."""
    asked = []
    monkeypatch.setattr(ht, "_forward_for", lambda device, distance: asked.append(device))
    t = fixed_turns(32, CPU)
    n, segments = len(t.birth), len(t.cu_host) - 1
    kstart, kcount = t.cu[:-1], t.cu.diff()

    def cached(life=t.life, start=kstart, k=t.k, v=t.v, **term):
        return hip_turn_attention_cached(t.q, t.cu, t.max_len, life, k, v, start, kcount, t.life, **term)

    whole = (t.q, t.k, t.v, t.cu, t.max_len)
    for life in (t.life[1:], t.life.long()):
        for refused in (lambda: hip_turn_attention(*whole, life), lambda: hip_turn_attention_trainable(*whole, life),
                        lambda: cached(life=life)):
            with pytest.raises(ValueError, match="one a row"):
                refused()
    with pytest.raises(ValueError, match=f"{segments} segments"):
        cached(start=kstart[1:])
    with pytest.raises(ValueError, match="kept rows"):
        cached(k=t.k[:, :2], v=t.v[:, :2])
    for term in ({"table": t.table}, {"qpos": t.places, "kpos": t.places}, {"table": t.table, "qpos": t.places}):
        with pytest.raises(ValueError, match="both rows' places"):
            cached(**term)
    with pytest.raises(ValueError, match="packed tokens"):
        cached(table=t.table, qpos=t.places, kpos=t.places.long())
    for table in (t.table[:2], t.table[:, 1:]):
        with pytest.raises(ValueError, match=f"for 3 heads of {DISTANCE_ENTRIES} entries"):
            hip_turn_attention(*whole, t.life, DistanceTerm(table, t.places))
    with pytest.raises(ValueError, match=f"{n - 1} places"):
        hip_turn_attention_trainable(*whole, t.life, DistanceTerm(t.table, t.places[1:]))
    with pytest.raises(RuntimeError, match="no backward"):
        hip_turn_attention(*whole, t.life, DistanceTerm(t.table.clone().requires_grad_(True), t.places))
    with pytest.raises(RuntimeError, match="no backward"):
        cached(k=t.k.clone().requires_grad_(True))
    assert not asked


# ---------------------------------------------------------------------
# The kernels on the card
# ---------------------------------------------------------------------

def _rocm_kernel() -> bool:
    return (torch.version.hip is not None and torch.cuda.is_available()
            and hip_varlen_applies(torch.device("cuda"), torch.float16, 32))


rocm = pytest.mark.skipif(not _rocm_kernel(), reason="needs a ROCm GPU the HIP kernel serves")


@rocm
@WITH_AND_WITHOUT
def test_the_kernels_build_without_a_spill(distance):
    assert hip_turn_backward_applies(DEVICE, torch.float16, distance=distance)
    for kernels in (ht._forward_for(DEVICE, distance), ht._backward_for(DEVICE, distance)):
        assert all(r["scratch_bytes"] == 0 for r in kernels.resources().values()), kernels.resources()


@rocm
@WITH_AND_WITHOUT
@pytest.mark.parametrize("d", HEAD_DIMS)
def test_whole_turns_match_the_reference_and_its_autograd(d, distance):
    """The trainable entry point's output and gradients, the table's included,
    on turns other than the self-test's; the inference entry point's output is
    the same to the bit. A row past the offsets gets no gradient."""
    assert hip_turn_backward_applies(DEVICE, torch.float16, d, distance)
    t = fixed_turns(d, DEVICE, heads=4, seed=11)
    rows, past = t.cu_host[-1], 5

    def padded(x):
        return torch.cat([x, x[:past]])

    leaves = [padded(x).requires_grad_(True) for x in (t.q, t.k, t.v)]
    term = DistanceTerm(t.table.clone().requires_grad_(True), padded(t.places)) if distance else None
    call = (t.cu, t.max_len, padded(t.life), term)
    out = hip_turn_attention_trainable(*leaves, *call)
    (out[:rows].float() * t.g.float()).sum().backward()
    got = {"out": out[:rows].detach(), **{name: x.grad[:rows] for name, x in zip(("dq", "dk", "dv"), leaves)}}
    if distance:
        got["dtable"] = term.table.grad
    assert _worst(got, _autograd(t, t.g, distance)) < GRAD_REL
    assert all(x.grad[rows:].abs().max() == 0 for x in leaves)
    with torch.no_grad():
        assert torch.equal(hip_turn_attention(*leaves, *call)[:rows], out[:rows])


@rocm
@WITH_AND_WITHOUT
@pytest.mark.parametrize("d", HEAD_DIMS)
def test_a_turn_computed_decision_by_decision_is_the_whole_turn(d, distance):
    """As a player keeps its rows: the keys and values of every game in one
    tensor, one beside the other, each game's stretch with room to grow, in
    another order than the queries' segments."""
    assert hip_turn_applies(DEVICE, torch.float16, d, distance)
    t = fixed_turns(d, DEVICE, seed=12)
    heads, room = t.q.shape[1], t.max_len + 7
    spans = list(zip(t.cu_host[:-1], t.cu_host[1:]))
    starts = [room * (len(spans) - 1 - s) for s in range(len(spans))]
    kept = torch.full((room * len(spans), 2, heads, d), float("nan"), dtype=torch.float16, device=DEVICE)
    lives, places = (torch.full((len(kept),), code, dtype=torch.int32, device=DEVICE)
                     for code in (int(life_codes([0], [NEVER])[0]), NO_PLACE_CODE))
    for start, (lo, hi) in zip(starts, spans):              # the rows still to come lie past the counts
        kept[start:start + hi - lo] = torch.stack([t.k[lo:hi], t.v[lo:hi]], dim=1)
        lives[start:start + hi - lo], places[start:start + hi - lo] = t.life[lo:hi], t.places[lo:hi]
    term = DistanceTerm(t.table, t.places) if distance else None

    def ints(x):            # a copy that waits: the launches before it may still be reading what was freed
        return to_device(torch.tensor(x, dtype=torch.int32), DEVICE)

    with torch.no_grad():
        whole = hip_turn_attention(t.q, t.k, t.v, t.cu, t.max_len, t.life, term)
        out = torch.full_like(whole, float("nan"))
        for now in np.unique(t.birth):
            fresh = [lo + np.flatnonzero(t.birth[lo:hi] == now) for lo, hi in spans]
            rows = to_device(torch.from_numpy(np.concatenate(fresh)), DEVICE)
            table = {"table": t.table, "qpos": t.places[rows], "kpos": places} if distance else {}
            out[rows] = hip_turn_attention_cached(
                t.q[rows], ints(np.cumsum([0] + [len(f) for f in fresh]).tolist()), max(map(len, fresh)), t.life[rows],
                kept[:, 0], kept[:, 1], ints(starts),
                ints([int((t.birth[lo:hi] <= now).sum()) for lo, hi in spans]), lives, **table)
        nothing = hip_turn_attention_cached(t.q[:0], ints([0, 0]), 0, t.life[:0], kept[:, 0], kept[:, 1], ints([0]),
                                            ints([0]), lives)
    assert (out.float() - whole.float()).abs().max().item() <= _SELF_TEST_TOL
    assert nothing.shape == (0, heads, d)
