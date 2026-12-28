"""The dq kernel's bounds check of pause C
(training/metrics/dq_bins_20261218/dq_bounds.py and dq_mirror.py): its
mirror is tied to the kernel's source, it passes on the real group and on
the backward's self-test, and it refuses a shrunk declaration, a corrupted
layout and a changed kernel. CPU only: nothing here compiles or launches."""
import ctypes
import hashlib
import inspect
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

FOLDER = Path(__file__).resolve().parents[1] / "training" / "metrics" / "dq_bins_20261218"
GROUP = FOLDER / "step3880"
sys.path.insert(0, str(FOLDER))

import dq_bins  # noqa: E402 -- from FOLDER, by the names the program imports them
import dq_bounds  # noqa: E402
import dq_mirror  # noqa: E402

import wesnoth_ai.hip_attention_grad as hga  # noqa: E402
import wesnoth_ai.hip_distance as hd  # noqa: E402
from wesnoth_ai.attention_distance import (  # noqa: E402
    DISTANCE_ENTRIES, FAR, NO_PLACE, NO_PLACE_CODE, pair_entries)
from wesnoth_ai.hip_kernels import HEAD_DIMS  # noqa: E402


def layouts(**extra):
    """The backward module's source at each layout dq_bins.py compiles,
    built from the checked-out one (CI's checkout has no 1b4a86c5)."""
    new = hd._backward_source()
    out = {"old": new.replace(dq_bins.NEW_DECLARATION, dq_bins.OLD_DECLARATION), "new": new,
           "pad3": new.replace(dq_bins.NEW_DECLARATION, dq_bins.PAD3_DECLARATION)}
    out.update(extra)
    return out


def by_d(source, label="test"):
    return {k.d: k for k in dq_mirror.kernels(source, label)}


def first_steps(n=3):
    return dq_bounds.group_steps(GROUP)[:n]


def sites(bounds):
    return {v["site"] for v in bounds.violations}


# ---------------------------------------------------------------------------
# The mirror and the source
# ---------------------------------------------------------------------------

def test_the_mirror_reads_the_checked_out_kernels():
    for source in (hd._backward_source(), hga._source()):
        assert dq_mirror.read_source(source).digest == dq_mirror.MIRRORED_SHA256
    with_term, plain = by_d(hd._backward_source()), by_d(hga._source())
    assert sorted(with_term) == sorted(plain) == sorted(HEAD_DIMS)
    for d in HEAD_DIMS:
        for k, dist in ((with_term[d], True), (plain[d], False)):
            assert (k.nt, k.bk, k.qpt, k.dist) == (hd._NT, hd._DQ_BK, hd._DQ_QPT[d], dist)
            assert (k.entries, k.far, k.none, k.nowhere) == (DISTANCE_ENTRIES, FAR, NO_PLACE, NO_PLACE_CODE)
            assert k.params == tuple(p for p, _ in dq_mirror.PARAMS[:21 if dist else 18])
        assert with_term[d].shared["Bn"][2] == (hd._NT, DISTANCE_ENTRIES + 1)
        assert plain[d].shared["Bn"][2] == (1, 1)


def test_every_mirrored_line_is_in_the_source():
    """SITES: each index the check computes is on a line the kernel has, once;
    REPLICA_LINES: the self-test and the launch the host check rebuilds."""
    template = hd._backward_source().split(dq_mirror.DKDV)[0]
    lines = [ln.strip() for ln in dq_mirror.code_lines(template)]
    missing = {site: line for site, line in dq_mirror.SITES.items() if lines.count(line) != 1}
    assert not missing
    for name, obj in (("_self_test_backward", hd._self_test_backward), ("_Backward.launch", hd._Backward.launch)):
        have = [ln.strip() for ln in inspect.getsource(obj).splitlines()]
        assert [ln for ln in dq_bounds.REPLICA_LINES[name] if ln not in have] == [], name


@pytest.mark.parametrize("old, new", [
    ("if (DIST) Bn[tid][e] += (valid && active[r])", "if (DIST) Bn[tid][e + 1] += (valid && active[r])"),
    ("for (int i = tid; i < BK * CH; i += NT) {", "for (int i = tid; i <= BK * CH; i += NT) {"),
    ("const int q0 = TURN ? 0 : blockIdx.x * BQ;", "const int q0 = TURN ? 0 : blockIdx.x * BQ + 1;"),
])
def test_a_changed_kernel_is_refused(old, new):
    source = hd._backward_source()
    assert source.count(old) == 1
    with pytest.raises(dq_mirror.NotMirrored, match="digest"):
        dq_mirror.kernels(source.replace(old, new), "changed")


def test_the_shared_bytes_are_the_readme_table():
    """README, "Shared memory": the static LDS of each layout."""
    table = {"old": {64: 14656, 32: 11584}, "new": {64: 14784, 32: 11712}, "pad3": {64: 15040, 32: 11968}}
    for name, source in layouts().items():
        assert {d: k.shared_bytes for d, k in by_d(source, name).items()} == table[name]


def test_dist_entry_is_the_libraries():
    """The mirror's dist_entry is attention_distance.pair_entries (which the
    kernels' tests hold to the kernel), on a real segment and on codes at
    the ends of int32."""
    k = by_d(hd._backward_source())[64]
    places, lengths = dq_bounds.group_steps(GROUP)[0]
    codes = places[:int(lengths[0])]
    want = pair_entries(torch.from_numpy(codes)).numpy()
    assert np.array_equal(dq_mirror.dist_entry(codes[:, None], codes[None, :], k), want)
    extremes = np.array([NO_PLACE_CODE, 2 ** 31 - 1, 0x7FFF, 0x8000, -1, 0, 0x18000, -0x8000], dtype=np.int32)
    e = dq_mirror.dist_entry(extremes[:, None], extremes[None, :], k)
    assert e.min() >= 0 and e.max() < DISTANCE_ENTRIES
    assert (e[0] == NO_PLACE).all() and (e[:, 0] == NO_PLACE).all()


# ---------------------------------------------------------------------------
# The check on real launches
# ---------------------------------------------------------------------------

def test_the_group_and_the_self_test_are_in_bounds():
    """Every layout's kernel and the kernel without the term, on every time
    step of step 3,880's group at both shapes and on the backward's
    self-test: no index out of bounds, and the committed bounds.json is
    this reading."""
    report = dq_bounds.host_check(dq_bounds.group_steps(GROUP), dq_bins.SHAPES, layouts(), hga._source())
    assert report["violations"] == 0, report["first_violations"]
    steps = len(dq_bounds.group_steps(GROUP))
    assert report["launches"] == steps * len(dq_bins.SHAPES) + len(HEAD_DIMS)
    assert report["checks"] == report["launches"] * 4
    # The bins reach the last entry: the check reads the edge the padding moved.
    assert report["reach"]["Bn[tid][e] += (Bn dimension 1)"]["largest"] == DISTANCE_ENTRIES - 1
    committed = json.loads((GROUP / "bounds.json").read_text(encoding="utf-8"))
    assert committed["group_npz_sha256"] == hashlib.sha256((GROUP / "group.npz").read_bytes()).hexdigest()
    assert {key: committed[key] for key in report} == report


@pytest.mark.parametrize("old, new, site, index, bound", [
    ("Bn[DIST ? NT : 1][DIST ? DIST_ENTRIES + 1 : 1]", "Bn[DIST ? NT : 1][DIST ? DIST_ENTRIES - 1 : 1]",
     "Bn[tid][e] += (Bn dimension 1)", DISTANCE_ENTRIES - 1, DISTANCE_ENTRIES - 1),
    ("Bn[DIST ? NT : 1][DIST ? DIST_ENTRIES + 1 : 1]", "Bn[DIST ? NT - 1 : 1][DIST ? DIST_ENTRIES + 1 : 1]",
     "Bn[tid][e] = 0.f (Bn dimension 0)", hd._NT - 1, hd._NT - 1),
    ("h2 Ks[BK][C];", "h2 Ks[BK - 1][C];", "Ks[j][c * 4] = (Ks dimension 0)", hd._DQ_BK - 1, hd._DQ_BK - 1),
    ("h2 Kp[BK / 2][D];", "h2 Kp[BK / 2][D - 4];", "Kp[jj][c * 4] (Kp dimension 1)", 63, 60),
    ("float Tb[DIST ? DIST_ENTRIES : 1];", "float Tb[DIST ? DIST_ENTRIES - 2 : 1];",
     "Tb[i] = (Tb dimension 0)", DISTANCE_ENTRIES - 1, DISTANCE_ENTRIES - 2),
])
def test_a_shrunk_declaration_is_refused(old, new, site, index, bound):
    dq, rest = hd._backward_source().split(dq_mirror.DKDV)             # the dq kernel's declarations only
    assert dq.count(old) == 1
    shrunk = dq.replace(old, new) + dq_mirror.DKDV + rest
    report = dq_bounds.host_check(first_steps(), ("64x16",), {"new": shrunk}, hga._source())
    found = [v for v in report["first_violations"] if v["site"] == site and v["kernel"] == "new d64"]
    assert found and (found[0]["index"], found[0]["bound"]) == (index, bound), report["first_violations"]


def small_launch(d=64, heads=4):
    places, lengths = first_steps(1)[0]
    k = by_d(hd._backward_source())[d]
    return k, dq_bounds.group_launch("time step 0", places, lengths, d, heads, k.nt, k.qpt)


def corrupt(L, **args):
    return replace(L, args={**L.args, **args})


@pytest.mark.parametrize("how, site", [
    ("places short of the tokens", "pos[start + qi]"),
    ("a segment past the tokens", "pos[start + qi]"),
    ("more heads in the grid than the tensors have", "q: layout"),
    ("a table's gradient short of a block", "dtab"),
    ("a block of 64 threads", "threads"),
    ("a row stride unlike the tensor's", "q: layout"),
    ("an int past C's int", "the launch's ls (int32)"),
    ("a tensor in fp32", "dq: element type"),
    ("an argument short", "parameters"),
])
def test_a_corrupted_layout_is_refused(how, site):
    k, L = small_launch()
    total, heads, d = L.args["q"].shape
    blocks, _, segments = L.grid
    if how == "places short of the tokens":
        L = replace(corrupt(L, pos=dq_bounds.contiguous("int32", total - 1)), pos=L.pos[:-1])
    elif how == "a segment past the tokens":
        cu = L.cu.copy()
        cu[-1] += 1
        L = replace(L, cu=cu)
    elif how == "more heads in the grid than the tensors have":
        L = replace(L, grid=(blocks, heads + 1, segments))
    elif how == "a table's gradient short of a block":
        L = corrupt(L, dtab=dq_bounds.contiguous("float32", segments, heads, blocks - 1, DISTANCE_ENTRIES))
    elif how == "a block of 64 threads":
        L = replace(L, threads=64)
    elif how == "a row stride unlike the tensor's":
        L = corrupt(L, sq=heads * d + 8)
    elif how == "an int past C's int":
        L = corrupt(L, ls=2 ** 31)
    elif how == "a tensor in fp32":
        L = corrupt(L, dq=replace(L.args["dq"], dtype="float32"))
    elif how == "an argument short":
        L = replace(L, args={p: x for p, x in L.args.items() if p != "dtab"})
    out = dq_bounds.Bounds()
    dq_bounds.check(k, L, out)
    assert site in sites(out), out.violations


# ---------------------------------------------------------------------------
# The guard on the card's own arguments
# ---------------------------------------------------------------------------

def tensors(lengths=(5, 40), heads=2, d=32, blocks=None):
    """A dq launch's arguments as torch makes them (on the CPU here), in the
    entry point's order, and its grid."""
    total, segments = sum(lengths), len(lengths)
    bq = hd._NT * hd._DQ_QPT[d]
    blocks = blocks or -(-max(lengths) // bq)
    q, k, v, o, g, dq = (torch.zeros((total, heads, d), dtype=torch.float16) for _ in range(6))
    lse, delta = torch.zeros((heads, total)), torch.zeros((heads, total))
    cu = torch.tensor(np.concatenate([[0], np.cumsum(lengths)]), dtype=torch.int32)
    pos = torch.zeros(total, dtype=torch.int32)
    tab, dtab = torch.zeros((heads, DISTANCE_ENTRIES)), torch.zeros((segments, heads, blocks, DISTANCE_ENTRIES))
    args = [q, k, v, o, g, lse, delta, dq, cu, *(t.stride(0) for t in (q, k, v, o, g, dq)), lse.stride(0),
            0.25, 0.17, pos, tab, dtab]
    return args, (-(-max(lengths) // bq), heads, segments)


def test_the_guard_checks_a_registered_launch_before_it_is_made(tmp_path):
    guard = dq_bounds.Guard(tmp_path, "a test")
    fn, other = ctypes.c_void_p(4242), ctypes.c_void_p(4343)
    guard.register(fn, by_d(hd._backward_source())[32])
    made = []
    launch = guard.wrap(lambda hip, f, grid, threads, args, device: made.append(f.value))
    args, grid = tensors()
    launch(None, fn, grid, hd._NT, args, None)
    assert made == [4242] and not (tmp_path / "refused.json").exists()
    launch(None, other, (9, 9, 9), 1, [], None)                 # not registered: not the guard's
    assert made == [4242, 4343]
    with pytest.raises(dq_bounds.Refused, match="q: layout"):
        launch(None, fn, (grid[0], grid[1] + 1, grid[2]), hd._NT, args, None)
    assert made == [4242, 4343]
    refused = json.loads((tmp_path / "refused.json").read_text(encoding="utf-8"))
    assert refused["part"] == "a test" and refused["violations"][0]["site"] == "q: layout"


def test_the_guard_refuses_a_launch_unlike_the_one_checked(tmp_path):
    """measure's launches are compared with the ones host_check read."""
    guard = dq_bounds.Guard(tmp_path, "the timing")
    k = by_d(hd._backward_source())[32]
    args, grid = tensors()
    places = np.zeros(sum((5, 40)), dtype=np.int32)
    expected = dq_bounds.group_launch("time step 0", places, np.array([5, 40]), 32, 2, k.nt, k.qpt)
    host = {"cu": args[8].numpy(), "pos": places}
    guard.before(k, grid, hd._NT, args, "time step 0", expected=expected, host=host)
    wider, grid = tensors(blocks=grid[0] + 1)
    with pytest.raises(dq_bounds.Refused, match="not the launch checked"):
        guard.before(k, grid, hd._NT, wider, "time step 0", expected=expected, host=host)


def test_install_routes_the_library_and_is_undone(tmp_path):
    kept = (hd.launch, hga.launch, hd._Backward.__init__, hga._BackwardKernels.__init__)
    undo = dq_bounds.install(dq_bounds.Guard(tmp_path, "a test"))
    try:
        assert hd.launch.__wrapped__ is kept[0] and hga.launch.__wrapped__ is kept[1]
        assert hd._Backward.__init__ is not kept[2] and hga._BackwardKernels.__init__ is not kept[3]
    finally:
        undo()
    assert (hd.launch, hga.launch, hd._Backward.__init__, hga._BackwardKernels.__init__) == kept
