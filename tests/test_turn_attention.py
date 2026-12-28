"""The attention of a turn read as one sequence: its definition in plain
torch (wesnoth_ai/turn_attention.py) and its kernels on the RX 6600
(wesnoth_ai/hip_turns.py).

On the CPU: the rows' codes and which row sees which on hand-made cases; the
reference attention against a softmax written out over the rows in force; that
no row's output depends on what comes after it; the closed-form gradients that
the kernels are checked against, against autograd's through the reference; that
the kernels' blocks name the rows in force, and that following them gives the
reference's attention and gradients; and what the entry points refuse before a
kernel is asked for.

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
    hip_turn_attention_trainable, hip_turn_backward_applies, kept_blocks, told, turn_problem,
)
from wesnoth_ai.host_copy import to_device
from wesnoth_ai.turn_attention import (
    NEVER, TurnLives, births, deaths, life_codes, read_blocks, reading_blocks, reference_cached_attention,
    reference_turn_attention, segment_masks, turn_blocks, visible,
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
    return reference_turn_attention(q, k, v, t.cu_host, segment_masks(t.lives.codes, t.cu_host, q.dtype, term))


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
    args = (t.q, t.k, t.v, t.g, t.cu_host, t.lives.codes, *((t.table, t.places) if distance else ()))
    got = closed_form_gradients(*args)
    assert _worst(got, _autograd(t, t.g, distance)) < FLOAT32_REL
    with torch.autocast("cpu", dtype=torch.bfloat16):
        inside = closed_form_gradients(*args)
    assert all(torch.equal(inside[name], x) for name, x in got.items())


# ---------------------------------------------------------------------
# The blocks the kernels are told
# ---------------------------------------------------------------------

def _seen(t):
    """bool [rows, rows]: the pairs of `t` that count, each turn's own."""
    turn = np.repeat(np.arange(len(t.cu_host) - 1), np.diff(t.cu_host))
    return visible(t.lives.codes, t.lives.codes).numpy() & (turn[:, None] == turn[None])


@pytest.mark.parametrize("size", [1, 32, 96])
def test_a_block_of_queries_names_the_rows_in_force(size):
    """Every row asks in one block, the blocks hold at most `size` rows born
    together, and a block's list is what each of them sees, in order."""
    t = fixed_turns(32, CPU)
    seen = _seen(t)
    blocks = turn_blocks(t.lives.host, t.cu_host, size)
    asked = []
    for first, n, at, keys in blocks.table.tolist():
        assert 1 <= n <= size and len(set(t.birth[first:first + n])) == 1
        for row in range(first, first + n):
            assert blocks.rows[at:at + keys].tolist() == np.flatnonzero(seen[row]).tolist()
        asked += range(first, first + n)
    assert asked == list(range(len(t.birth)))
    with pytest.raises(ValueError, match="in the order of their births"):
        turn_blocks(t.lives.host[::-1], t.cu_host, size)


@pytest.mark.parametrize("size", [1, 32, 64])
def test_a_block_of_keys_names_every_query_that_reads_one(size):
    """Every row is a key of one block, and the block's stretch runs from the
    first query that reads one of its keys to the last."""
    t = fixed_turns(32, CPU)
    seen = _seen(t)
    blocks = read_blocks(t.lives.host, t.cu_host, size)
    keys = []
    for at, n, first, end in blocks.table.tolist():
        rows = blocks.rows[at:at + n]
        readers = np.flatnonzero(seen[:, rows].any(axis=1))
        assert 1 <= n <= size and (first, end) == (readers[0], readers[-1] + 1)
        keys += rows.tolist()
    assert sorted(keys) == list(range(len(t.birth)))


@WITH_AND_WITHOUT
def test_following_the_blocks_gives_the_attention_and_its_gradients(distance):
    """The kernels' arithmetic in plain torch: a block's queries over its list,
    and a block's keys over its stretch with the pairs that count."""
    t = fixed_turns(32, CPU, heads=2)
    want = closed_form_gradients(t.q, t.k, t.v, t.g, t.cu_host, t.lives.codes, *((t.table, t.places) if distance else ()))
    q, k, v, g = (x.float().transpose(0, 1) for x in (t.q, t.k, t.v, t.g))                      # [heads, rows, d]
    s = 1 / math.sqrt(q.shape[2])
    entries = pair_entries(t.places)
    got = {name: torch.full_like(q, float("nan")) for name in ("out", "dq", "dk", "dv")}
    lse, delta = (torch.empty(q.shape[:2]) for _ in range(2))
    dtable = torch.zeros(t.table.shape)
    blocks = turn_blocks(t.lives.host, t.cu_host, 32)

    def scores(rows, keys):
        x = s * q[:, rows] @ k[:, keys].transpose(1, 2)
        return x + t.table[:, entries[rows][:, keys]] if distance else x
    for first, n, at, count in blocks.table.tolist():
        rows, keys = torch.arange(first, first + n), torch.from_numpy(blocks.rows[at:at + count]).long()
        x = scores(rows, keys)
        lse[:, rows] = torch.logsumexp(x, dim=2)
        got["out"][:, rows] = torch.softmax(x, dim=2) @ v[:, keys]
        delta[:, rows] = (g[:, rows] * got["out"][:, rows]).sum(2)
        ds = torch.softmax(x, dim=2) * (g[:, rows] @ v[:, keys].transpose(1, 2) - delta[:, rows, None])
        got["dq"][:, rows] = s * ds @ k[:, keys]
        dtable.index_add_(1, entries[rows][:, keys].reshape(-1), ds.reshape(2, -1))
    blocks = read_blocks(t.lives.host, t.cu_host, 32)
    for at, n, first, end in blocks.table.tolist():
        rows, keys = torch.arange(first, end), torch.from_numpy(blocks.rows[at:at + n]).long()
        ok = visible(t.lives.codes[rows], t.lives.codes[keys])
        p = torch.where(ok, (scores(rows, keys) - lse[:, rows, None]).exp(), torch.zeros(()))
        got["dv"][:, keys] = p.transpose(1, 2) @ g[:, rows]
        ds = p * (g[:, rows] @ v[:, keys].transpose(1, 2) - delta[:, rows, None])
        got["dk"][:, keys] = s * ds.transpose(1, 2) @ q[:, rows]
    got = {name: x.transpose(0, 1) for name, x in got.items()}
    assert _worst({**got, "dtable": dtable} if distance else got, want) < FLOAT32_REL


@WITH_AND_WITHOUT
def test_kept_rows_are_read_by_their_lists(distance):
    """A turn's last decision over its kept rows, wherever they lie: the
    reference over kept rows, and the blocks a player's kernel is told."""
    t = fixed_turns(32, CPU, heads=2)
    spans = list(zip(t.cu_host[:-1], t.cu_host[1:]))
    moved = np.random.default_rng(5).permutation(len(t.birth))                   # row i is kept at moved[i]
    back = np.argsort(moved)
    last = [lo + np.flatnonzero(t.birth[lo:hi] == t.birth[hi - 1]) for lo, hi in spans]
    lists = [moved[lo + np.flatnonzero(t.death[lo:hi] > t.birth[hi - 1])] for lo, hi in spans]
    cu = np.cumsum([0] + [len(x) for x in last]).tolist()
    rows = np.concatenate(last)
    q, k, v = (x.float() for x in (t.q[rows], t.k[back], t.v[back]))
    term = (t.table, t.places[rows], t.places[back]) if distance else ()
    want = _reference(t, *(x.float() for x in (t.q, t.k, t.v)), t.table if distance else None)[rows]
    assert torch.allclose(reference_cached_attention(q, k, v, cu, lists, *term), want, atol=1e-5)
    blocks = kept_blocks(cu, lists, 64)                                          # 32 queries a block for heads of 64
    for (first, n, at, keys), turn in zip(blocks.table.tolist(), np.repeat(np.arange(len(lists)), -(-np.diff(cu) // 32))):
        assert cu[turn] <= first and first + n <= cu[turn + 1] and n <= 32
        assert blocks.rows[at:at + keys].tolist() == lists[turn].tolist()
    assert blocks.table[:, 1].sum() == len(rows)
    nothing = reading_blocks(np.zeros(1), np.zeros(1), [np.zeros(0)], 32)
    assert nothing.table.shape == (0, 4) and nothing.rows.shape == (0,)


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
    n = len(t.birth)
    codes, host = t.lives.codes, t.lives.host
    told_blocks, = told([turn_blocks(host, t.cu_host, 96)], CPU)

    def cached(blocks=told_blocks, k=t.k, v=t.v, **term):
        return hip_turn_attention_cached(t.q, k, v, blocks, **term)

    whole = (t.q, t.k, t.v)
    for lives in (TurnLives(codes[1:], host, t.cu_host), TurnLives(codes, host[1:], t.cu_host),
                  TurnLives(codes.long(), host, t.cu_host), TurnLives(codes, host, [*t.cu_host, n + 1])):
        for refused in (hip_turn_attention, hip_turn_attention_trainable):
            with pytest.raises(ValueError, match="one a row"):
                refused(*whole, lives)
    with pytest.raises(ValueError, match="the same rows"):
        hip_turn_attention(t.q, t.k[1:], t.v[1:], t.lives)
    with pytest.raises(ValueError, match="int32 on the rows' device"):
        cached(blocks=told_blocks._replace(rows=told_blocks.rows.long()))
    with pytest.raises(ValueError, match="of the same heads"):
        cached(k=t.k[:, :2], v=t.v[:, :2])
    with pytest.raises(TypeError, match="takes fp16"):
        cached(k=t.k.float())
    for term in ({"table": t.table}, {"qpos": t.places, "kpos": t.places}, {"table": t.table, "qpos": t.places}):
        with pytest.raises(ValueError, match="both rows' places"):
            cached(**term)
    with pytest.raises(ValueError, match="packed tokens"):
        cached(table=t.table, qpos=t.places, kpos=t.places.long())
    for table in (t.table[:2], t.table[:, 1:]):
        with pytest.raises(ValueError, match=f"for 3 heads of {DISTANCE_ENTRIES} entries"):
            hip_turn_attention(*whole, t.lives, DistanceTerm(table, t.places))
    with pytest.raises(ValueError, match=f"{n - 1} places"):
        hip_turn_attention_trainable(*whole, t.lives, DistanceTerm(t.table, t.places[1:]))
    with pytest.raises(RuntimeError, match="no backward"):
        hip_turn_attention(*whole, t.lives, DistanceTerm(t.table.clone().requires_grad_(True), t.places))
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
    out = hip_turn_attention_trainable(*leaves, t.lives, term)
    (out[:rows].float() * t.g.float()).sum().backward()
    got = {"out": out[:rows].detach(), **{name: x.grad[:rows] for name, x in zip(("dq", "dk", "dv"), leaves)}}
    if distance:
        got["dtable"] = term.table.grad
    assert _worst(got, _autograd(t, t.g, distance)) < GRAD_REL
    assert all(x.grad[rows:].abs().max() == 0 for x in leaves)
    with torch.no_grad():
        assert torch.equal(hip_turn_attention(*leaves, t.lives, term)[:rows], out[:rows])


@rocm
@WITH_AND_WITHOUT
@pytest.mark.parametrize("d", HEAD_DIMS)
def test_a_turn_computed_decision_by_decision_is_the_whole_turn(d, distance):
    """As a player keeps its rows: the keys and values of every game in one
    tensor, one beside the other, each game's stretch with room to grow, in
    another order than the queries' segments."""
    assert hip_turn_applies(DEVICE, torch.float16, d, distance)
    t = fixed_turns(d, DEVICE, seed=12)
    heads, room = t.q.shape[1], int(np.diff(t.cu_host).max()) + 7
    spans = list(zip(t.cu_host[:-1], t.cu_host[1:]))
    starts = [room * (len(spans) - 1 - s) for s in range(len(spans))]
    kept = torch.full((room * len(spans), 2, heads, d), float("nan"), dtype=torch.float16, device=DEVICE)
    places = torch.full((len(kept),), NO_PLACE_CODE, dtype=torch.int32, device=DEVICE)
    for start, (lo, hi) in zip(starts, spans):              # the rows still to come lie there too, in no list
        kept[start:start + hi - lo] = torch.stack([t.k[lo:hi], t.v[lo:hi]], dim=1)
        places[start:start + hi - lo] = t.places[lo:hi]
    term = DistanceTerm(t.table, t.places) if distance else None

    with torch.no_grad():
        whole = hip_turn_attention(t.q, t.k, t.v, t.lives, term)
        out = torch.full_like(whole, float("nan"))
        for now in np.unique(t.birth):
            fresh = [lo + np.flatnonzero(t.birth[lo:hi] == now) for lo, hi in spans]
            lists = [start + np.flatnonzero((t.birth[lo:hi] <= now) & (now < t.death[lo:hi]))
                     for start, (lo, hi) in zip(starts, spans)]
            rows = to_device(torch.from_numpy(np.concatenate(fresh)), DEVICE)
            table = {"table": t.table, "qpos": t.places[rows], "kpos": places} if distance else {}
            blocks, = told([kept_blocks(np.cumsum([0] + [len(f) for f in fresh]), lists, d)], DEVICE)
            out[rows] = hip_turn_attention_cached(t.q[rows], kept[:, 0], kept[:, 1], blocks, **table)
        blocks, = told([kept_blocks([0, 0], [np.zeros(0)], d)], DEVICE)
        nothing = hip_turn_attention_cached(t.q[:0], kept[:, 0], kept[:, 1], blocks)
    assert (out.float() - whole.float()).abs().max().item() <= _SELF_TEST_TOL
    assert nothing.shape == (0, heads, d)
