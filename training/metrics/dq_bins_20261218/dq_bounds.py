"""dq_bounds.py: the indices of the dq kernel, checked on the host before it
is launched (pause C's condition (2); README, "The bounds check").

`attn_bwd_dq` (wesnoth_ai/hip_attention_grad.py) indexes six arrays of
shared memory (Ks, Vs, Kp, Kn, Tb, Bn) and the tensors it is passed (q, k,
v, o, g, lse, delta, dq, cu, and with the distance term pos, tab, dtab).
`check` computes each of those indices in Python as the kernel's source
computes it, over every block of the launch's grid, every thread, row,
tile and key, and every pair's distance entry (the bins' column), and
records any that falls outside what it indexes:

- shared memory: each dimension of the array's declaration, as declared
  in the kernel's source (so a shrunk declaration reads as one);
- a tensor: the elements its view spans from its first, 1 + the sum of
  (size - 1) * stride, in the element type the kernel reads;
- what the indices take for granted: the element types; heads D apart and
  a unit stride within a head; the row strides passed equal to the
  tensors'; each 16-byte access on a 16-byte boundary; the kernel's int
  arithmetic inside int32 and the launch's ints inside C's int; the
  launch's threads equal to the instance's NT; each bin added to one that
  the zeroing and the final sum cover.

Where a sum's terms run over loop variables that no condition ties
together (the head, a row's 8-wide chunk, a lane of a chunk), its least
and greatest values are the sums of the terms' own; every variable a
condition does tie (the block, the thread, the row, the tile, the key
against the segment's length) is enumerated.

The kernels' dimensions and constants are read from the source, and the
rest of the code mirrored here is tied to it by a hash (dq_mirror.py).

Where it runs (dq_bins.py):
- `host_check`, on the CPU: over every time step of a group at each shape,
  and the backward's self-test, for every dq kernel pause C launches (rows
  of 64, 65 and 67 with the term, and the kernel without it). `build` and
  `bounds` write it to bounds.json; `card` runs it before its first part
  and refuses (exit 2) on any index out of bounds, before anything is
  compiled or launched.
- `Guard`, on the card: each launch of a dq kernel checked again on its own
  arguments (shapes, strides, addresses, offsets and places) just before
  it is made, in the kernels' tests (dq_guard_plugin.py) and in the
  timing. A refusal writes refused.json, and the launch is not made.

What it cannot cover: the compiler's lowering of the source (the access
widths it emits, spills to scratch, how it lays out the shared memory),
which same_code.py's comparison of the machine code covers for the kernels
without the term, the timing's reading of each compiled kernel's static
shared bytes (dq_bins.lds_short) in size, and the card's bit-for-bit
comparison of the outputs in behaviour; the forward and the dk/dv kernel, which it does not
mirror and which this change does not touch; and a read inside a tensor's
span that is not the row meant (no fault: the bit comparison reads that).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from dq_mirror import ELEMENT_BYTES, INT_MAX, INT_MIN, MIRRORED_SHA256, PARAMS, Kernel, dist_entry, kernels

ROW_STRIDE = {"q": "sq", "k": "sk", "v": "sv", "o": "so", "g": "sg", "dq": "sdq"}


class Refused(BaseException):
    """A launch refused before the card (Guard). A BaseException, so that the
    library's `except Exception` around its builds and self-tests does not
    take it for a kernel that failed to build."""


# ---------------------------------------------------------------------------
# A launch, as the kernel receives it
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Arg:
    """A tensor argument: its element type, shape, strides (elements) and,
    on the card, its address."""
    dtype: str
    shape: Tuple[int, ...]
    strides: Tuple[int, ...]
    ptr: Optional[int] = None

    @property
    def span(self) -> int:
        """The elements reachable from its first through its view."""
        if any(s == 0 for s in self.shape):
            return 0
        return 1 + sum((s - 1) * st for s, st in zip(self.shape, self.strides))

    def same(self, other: "Arg") -> bool:
        return (self.dtype, self.shape, self.strides) == (other.dtype, other.shape, other.strides)


def contiguous(dtype: str, *shape: int) -> Arg:
    strides, step = [], 1
    for s in reversed(shape):
        strides.insert(0, step)
        step *= s
    return Arg(dtype, tuple(shape), tuple(strides))


@dataclass
class Launch:
    """One launch: its grid, threads and arguments by parameter name (Arg,
    int or float), with the offsets' and the places' values on the host."""
    what: str
    grid: Tuple[int, int, int]
    threads: int
    args: Dict[str, object]
    cu: np.ndarray
    pos: Optional[np.ndarray]

    def without_term(self) -> "Launch":
        args = {p: self.args[p] for p, _ in PARAMS[:18]}
        return Launch(self.what, self.grid, self.threads, args, self.cu, None)

    def same(self, other: "Launch") -> bool:
        """The same launch but for the tensors' addresses and the floats."""
        if (self.grid, self.threads, list(self.args)) != (other.grid, other.threads, list(other.args)):
            return False
        for p, x in self.args.items():
            y = other.args[p]
            if isinstance(x, Arg) != isinstance(y, Arg) or (isinstance(x, Arg) and not x.same(y)) \
                    or (isinstance(x, int) and x != y):
                return False
        return np.array_equal(self.cu, other.cu) and ((self.pos is None and other.pos is None) or (
            self.pos is not None and other.pos is not None and np.array_equal(self.pos, other.pos)))


def launch_of(what: str, grid, threads: int, args: Sequence, params: Sequence[str], card: bool = True,
              host: Optional[Dict[str, np.ndarray]] = None) -> Launch:
    """The Launch of a launch's own arguments (torch tensors, ints, floats
    in the entry point's order). `card`: record the tensors' addresses (on
    the card they are the kernel's). The offsets' and places' values are
    `host`'s (the arrays the caller copied to the card), else read back
    from the tensors. Arguments that are not the entry point's in number
    are named by position, and `check` refuses them."""
    names = list(params) if len(args) == len(params) else [f"argument {i}" for i in range(len(args))]
    named = {}
    for p, x in zip(names, args):
        named[p] = Arg(str(x.dtype).replace("torch.", ""), tuple(x.shape), tuple(x.stride()),
                       x.data_ptr() if card else None) if hasattr(x, "data_ptr") else x
    values = dict(host or {})
    for p in ("cu", "pos"):
        if p not in values and p in names and hasattr(args[names.index(p)], "data_ptr"):
            values[p] = args[names.index(p)].detach().cpu().numpy()
    return Launch(what, tuple(int(g) for g in grid), int(threads), named,
                  np.asarray(values.get("cu", np.zeros(0, dtype=np.int32))), values.get("pos"))


def group_launch(what: str, places: np.ndarray, lengths: np.ndarray, d: int, heads: int, nt: int, qpt: int) -> Launch:
    """The dq launch dq_bins.measure makes on one time step of the group:
    q, k, v, dO, O and dq fp16 [total, heads, d] (total: the lengths' sum);
    lse and delta float32 [heads, total]; pos int32, the places as given
    (measure copies them to the card as they are); dtab float32 [segments,
    heads, blocks, entries]; tab float32 [heads, entries]; the grid
    (blocks, heads, segments)."""
    from wesnoth_ai.attention_distance import DISTANCE_ENTRIES

    cu = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    total, segments = int(cu[-1]), len(lengths)
    blocks = -(-int(lengths.max()) // (nt * qpt))
    rows, per_head = contiguous("float16", total, heads, d), contiguous("float32", heads, total)
    scale = 1.0 / float(np.sqrt(d))
    args = {"q": rows, "k": rows, "v": rows, "o": rows, "g": rows, "lse": per_head, "delta": per_head,
            "dq": rows, "cu": contiguous("int32", segments + 1), **{s: heads * d for s in ROW_STRIDE.values()},
            "ls": total, "scale_log2": scale / float(np.log(2.0)), "scale": scale,
            "pos": contiguous("int32", len(places)), "tab": contiguous("float32", heads, DISTANCE_ENTRIES),
            "dtab": contiguous("float32", segments, heads, blocks, DISTANCE_ENTRIES)}
    return Launch(what, (blocks, heads, segments), nt, {p: args[p] for p, _ in PARAMS}, cu,
                  np.ascontiguousarray(places, dtype=np.int32))


def self_test_launches() -> Iterator[Launch]:
    """The dq launches of hip_distance._self_test_backward (the checked-out
    backward's self-test, which the card's timing runs), rebuilt on the
    host from the same seeded problem as _Backward.launch makes them
    (REPLICA_LINES: the lines this follows)."""
    import torch

    import wesnoth_ai.hip_distance as hd
    from wesnoth_ai.attention_distance import DISTANCE_ENTRIES
    from wesnoth_ai.hip_kernels import HEAD_DIMS, _kernel_view

    cpu = torch.device("cpu")
    lens = [1, 2, hd._DQ_BK - 1, hd._DQ_BK, hd._NT + 1, 2 * hd._NT * max(hd._DQ_QPT.values()) + 5]
    for d in HEAD_DIMS:
        (q, k, v), g, places, table, cu_host, cu = hd.fixed_problem(lens, 2, d, cpu, seed=3)
        q, k, v = (_kernel_view(t) for t in (q, k, v))
        tab = (table * hd._LOG2E).contiguous()
        out = torch.empty(q.shape, dtype=q.dtype)
        lse = torch.empty((q.shape[1], q.shape[0]), dtype=torch.float32)
        dq = torch.empty(q.shape, dtype=torch.float16)
        heads, segments, scale = q.shape[1], cu.numel() - 1, 1.0 / float(np.sqrt(d))
        blocks = (max(lens) + hd._NT * hd._DQ_QPT[d] - 1) // (hd._NT * hd._DQ_QPT[d])
        dtab = torch.zeros((segments, heads, blocks, DISTANCE_ENTRIES), dtype=torch.float32)
        args = [q, k, v, out, g, lse, torch.empty_like(lse), dq, cu, q.stride(0), k.stride(0), v.stride(0),
                out.stride(0), g.stride(0), dq.stride(0), lse.stride(0), hd._LOG2E * scale, scale, places, tab, dtab]
        yield launch_of(f"the backward's self-test at d{d}", (blocks, heads, segments), hd._NT, args,
                        [p for p, _ in PARAMS], card=False)


# The lines of wesnoth_ai/hip_distance.py that self_test_launches follows
# (tests/test_dq_bounds.py checks they are there).
REPLICA_LINES = {
    "_self_test_backward": (
        "lens = [1, 2, _DQ_BK - 1, _DQ_BK, _NT + 1, 2 * _NT * max(_DQ_QPT.values()) + 5]",
        "(q, k, v), g, places, table, cu_host, cu = fixed_problem(lens, 2, d, device, seed=3)",
        "q, k, v = (_kernel_view(t) for t in (q, k, v))",
        "tab = (table * _LOG2E).contiguous()",
        "out = torch.empty(q.shape, dtype=q.dtype, device=device)",
        "lse = torch.empty((q.shape[1], q.shape[0]), dtype=torch.float32, device=device)",
        "dq, dk, dv = (torch.empty(q.shape, dtype=torch.float16, device=device) for _ in range(3))",
        "dtable = kern.launch(q, k, v, out, g, lse, torch.empty_like(lse), dq, dk, dv, cu, max(lens),"),
    "_Backward.launch": (
        "blocks = (max_len + bq - 1) // bq",
        "dtab = torch.zeros((segments, heads, blocks, DISTANCE_ENTRIES), dtype=torch.float32, device=q.device)",
        'launch(self.hip, self.functions["dq"][d], (blocks, heads, segments), _NT,',
        "[q, k, v, o, g, lse, delta, dq, cu, q.stride(0), k.stride(0), v.stride(0), o.stride(0),",
        "g.stride(0), dq.stride(0), ls, _LOG2E * scale, scale, pos, tab, dtab], q.device)"),
}


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------

def strided(limit: int, nt: int, threads: int) -> np.ndarray:
    """The values of `for (int i = tid; i < limit; i += NT)` over the threads."""
    return np.concatenate([np.arange(t, limit, nt) for t in range(threads)] + [np.zeros(0, dtype=np.int64)])


class Bounds:
    """check's readings over the launches it is given: every index outside
    its bound (`violations`), and for each site the index nearest its bound
    (`reach`)."""

    def __init__(self) -> None:
        self.violations: List[Dict] = []
        self.reach: Dict[str, Dict] = {}
        self.checks = 0
        self._entries: Dict[bytes, Tuple[int, int]] = {}
        self._at: Tuple[str, str] = ("", "")

    def within(self, site: str, lo: int, hi: int, bound: int) -> bool:
        """Every value of an index, from lo to hi, inside [0, bound)."""
        lo, hi, bound = int(lo), int(hi), int(bound)
        kept = self.reach.get(site)
        if kept is None or hi - bound > kept["largest"] - kept["bound"]:
            self.reach[site] = {"largest": hi, "bound": bound, "kernel": self._at[0], "launch": self._at[1]}
        if 0 <= lo and hi < bound:
            return True
        self.violations.append({"site": site, "index": lo if lo < 0 else hi, "bound": bound,
                                "kernel": self._at[0], "launch": self._at[1]})
        return False

    def fits(self, site: str, lo: int, hi: int) -> bool:
        """A value of C's int: inside int32."""
        if INT_MIN <= int(lo) and int(hi) <= INT_MAX:
            return True
        self.violations.append({"site": f"{site} (int32)", "index": int(lo) if lo < INT_MIN else int(hi),
                                "bound": INT_MAX, "kernel": self._at[0], "launch": self._at[1]})
        return False

    def holds(self, site: str, ok: bool, detail: str) -> bool:
        if not ok:
            self.violations.append({"site": site, "detail": detail, "kernel": self._at[0], "launch": self._at[1]})
        return ok

    def shared(self, k: Kernel, site: str, name: str, *index: Tuple[np.ndarray, int]) -> None:
        """An access to shared array `name` at index[0][...]: each dimension's
        values (the last spanning `width` elements from each) against the
        declaration's; and a 16-byte access (width 4 of h2) on a 16-byte
        boundary of the array's declared alignment."""
        _, align, dims = k.shared[name]
        if len(index) != len(dims):
            self.holds(site, False, f"{name} indexed in {len(index)} dimensions, declared in {len(dims)}")
            return
        for dim, ((values, width), bound) in enumerate(zip(index, dims)):
            if len(values):
                self.within(f"{site} ({name} dimension {dim})", values.min(), values.max() + width - 1, bound)
        width = index[-1][1]
        if width > 1 and all(len(v) for v, _ in index):
            flat = np.zeros(1, dtype=np.int64)
            for (values, _), bound in zip(index, dims):
                flat = (flat[:, None] * bound + values[None, :]).ravel()
            size = ELEMENT_BYTES[k.shared[name][0]]
            self.holds(f"{site} (16-byte boundary)", align % 16 == 0 and not (flat * size % 16).any(),
                       f"{name}: a 16-byte access off a 16-byte boundary")

    def entries(self, k: Kernel, a: np.ndarray, b: np.ndarray) -> Tuple[int, int]:
        """The least and greatest dist_entry over every pair of a row's place
        in `a` and a key's in `b`."""
        ua, ub = np.unique(a), np.unique(b)
        key = hashlib.sha1(ua.tobytes() + b"|" + ub.tobytes() + repr((k.far, k.none, k.nowhere)).encode()).digest()
        if key not in self._entries:
            e = dist_entry(ua[:, None], ub[None, :], k)
            self._entries[key] = (int(e.min()), int(e.max()))
        return self._entries[key]

    def summary(self) -> Dict:
        return {"checks": self.checks, "violations": len(self.violations), "first_violations": self.violations[:16],
                "reach": self.reach}


def check(k: Kernel, L: Launch, out: Bounds) -> None:
    """Every index attn_bwd_dq instantiated as `k` computes on launch `L`
    (module docstring), into `out`."""
    out.checks += 1
    out._at = (k.name, L.what)
    before = len(out.violations)
    nt, qpt, bk, D, dist = k.nt, k.qpt, k.bk, k.d, k.dist
    CH, BQ = D // 8, nt * qpt                 # the kernel's 8-wide chunks of a row, rows of a block
    gx, gy, gz = L.grid
    a = L.args
    # The launch: its threads, its parameters, their types, layouts and ints.
    if not out.holds("parameters", list(a) == list(k.params), f"{list(a)} for {list(k.params)}"):
        return
    out.holds("threads", L.threads == nt, f"{L.threads} threads, the instance's NT is {nt}")
    threads = min(L.threads, nt)
    types = dict(PARAMS)
    for p in k.params:                      # hip_kernels.launch: a float as c_float, any other number as c_int
        if types[p] == "int":
            if out.holds(f"{p}: an int", isinstance(a[p], (int, np.integer)) and not isinstance(a[p], bool),
                         f"{p} is {type(a[p]).__name__}, passed as C's int"):
                out.fits(f"the launch's {p}", a[p], a[p])
        elif types[p] == "float":
            out.holds(f"{p}: a float", isinstance(a[p], float), f"{p} is {type(a[p]).__name__}, read as a float")
        else:
            out.holds(f"{p}: element type", isinstance(a[p], Arg) and a[p].dtype == types[p],
                      f"{p} is {getattr(a[p], 'dtype', type(a[p]).__name__)}, read as {types[p]}")
    if len(out.violations) > before:
        return
    for p, s in ROW_STRIDE.items():
        t = a[p]
        out.holds(f"{p}: layout", len(t.shape) == 3 and t.shape[1] >= gy and t.shape[2] == D
                  and t.strides[1:] == (D, 1) and t.strides[0] == a[s] and a[s] % 8 == 0
                  and (t.ptr is None or t.ptr % 16 == 0),
                  f"{p} {t.shape} strides {t.strides} at {t.ptr}, row stride passed {a[s]}: the kernel reads "
                  f"[rows, {gy} heads or more, {D}], heads {D} apart, 16-byte rows on a 16-byte boundary")
    for p in ("lse", "delta"):
        out.holds(f"{p}: layout", len(a[p].shape) == 2 and a[p].shape[0] >= gy and a[p].strides == (a["ls"], 1),
                  f"{p} {a[p].shape} strides {a[p].strides}: the kernel reads [{gy} heads or more, rows] "
                  f"at ls = {a['ls']}")
    for p, values in (("cu", L.cu), ("pos", L.pos)) if dist else (("cu", L.cu),):
        out.holds(f"{p}: layout", len(a[p].shape) == 1 and a[p].strides == (1,), f"{p} {a[p].shape} {a[p].strides}")
        out.holds(f"{p}: values", values is not None and len(values) >= a[p].span,
                  f"{p}: {0 if values is None else len(values)} values read on the host, {a[p].span} on the card")
    if dist:
        out.holds("tab: layout", len(a["tab"].shape) == 2 and a["tab"].shape[0] >= gy
                  and a["tab"].strides == (k.entries, 1), f"tab {a['tab'].shape} strides {a['tab'].strides}: the "
                  f"kernel reads [{gy} heads or more, {k.entries}]")
        out.holds("dtab: layout", a["dtab"].shape[-1] == k.entries and a["dtab"].strides
                  == contiguous("float32", *a["dtab"].shape).strides, f"dtab {a['dtab'].shape} strides "
                  f"{a['dtab'].strides}: the kernel writes rows of {k.entries}, one a block")
    if len(out.violations) > before:
        return                                  # the indices below take for granted what failed above
    # Shared memory: the loops' indices, whatever the data.
    tids = np.arange(threads)
    i = strided(bk * CH, nt, threads)
    out.shared(k, "Ks[j][c * 4] =", "Ks", (i // CH, 1), (i % CH * 4, 4))
    out.shared(k, "Vs[j][c * 4] =", "Vs", (i // CH, 1), (i % CH * 4, 4))
    i2 = strided((bk // 2) * CH, nt, threads)
    out.shared(k, "Kp[jj][c * 8] = (store_pairs: dst)", "Kp", (i2 // CH, 1), (i2 % CH * 8, 4))
    out.shared(k, "Kp[jj][c * 8] = (store_pairs: dst + 4)", "Kp", (i2 // CH, 1), (i2 % CH * 8 + 4, 4))
    j_read = (2 * np.arange(bk // 2)[:, None] + np.arange(2)[None, :]).ravel()
    out.shared(k, "Ks[j][c * 4]", "Ks", (j_read, 1), (np.arange(CH) * 4, 4))
    out.shared(k, "Vs[j][c * 4]", "Vs", (j_read, 1), (np.arange(CH) * 4, 4))
    out.shared(k, "Kp[jj][c * 4]", "Kp", (np.arange(bk // 2), 1), (np.arange(D // 4) * 4, 4))
    if dist:
        out.shared(k, "Tb[i] =", "Tb", (strided(k.entries, nt, threads), 1))
        out.shared(k, "Bn[tid][e] = 0.f", "Bn", (tids, 1), (np.arange(k.entries), 1))
        out.shared(k, "Kn[j] =", "Kn", (strided(bk, nt, threads), 1))
        out.shared(k, "Kn[j]", "Kn", (j_read, 1))
        out.shared(k, "Bn[u][e]", "Bn", (np.arange(nt), 1), (strided(k.entries, nt, threads), 1))
    # Global memory, segment by segment.
    if not out.within("cu[seg], cu[seg + 1]", 0, gz, a["cu"].span):
        return
    cu = L.cu.astype(np.int64)
    head = (gy - 1) * D                                       # hd * D, hd < gridDim.y
    out.fits("hd * D", 0, head)
    chunk = (CH - 1) * 8 + 7                                  # an 8-wide chunk c < D / 8, its last element
    xs = np.arange(gx, dtype=np.int64)
    out.fits("q0", 0, (gx - 1) * BQ)
    any_block = False
    for seg in range(gz):
        start, n = int(cu[seg]), int(cu[seg + 1] - cu[seg])
        if not out.fits("n = cu[seg + 1] - start", n, n):
            continue
        blocks = xs[xs * BQ < n]
        if not len(blocks):
            continue
        any_block = True
        qi = (blocks[:, None, None] * BQ + np.arange(qpt)[None, :, None] * nt + tids[None, None, :]).ravel()
        out.fits("qi", qi.min(), qi.max())
        act = qi[qi < n]
        rows = start + act
        out.fits("start + qi", rows.min(), rows.max())
        if dist and not out.within("pos[start + qi]", rows.min(), rows.max(), a["pos"].span):
            continue
        ok = True
        for p in ("q", "g", "o", "dq"):
            r = rows * a[ROW_STRIDE[p]]
            ok &= out.within(p, r.min() + min(0, head), r.max() + max(0, head) + chunk, a[p].span)
        for p in ("delta", "lse"):
            r = rows + 0
            ok &= out.within(p, r.min() + min(0, (gy - 1) * a["ls"]), r.max() + max(0, (gy - 1) * a["ls"]),
                             a[p].span)
        # The key loop: k, v and pos read only where the key is inside the segment.
        last = start + n - 1
        for p in ("k", "v"):
            ok &= out.within(f"{p} (the segment's last key)", start * a[ROW_STRIDE[p]] + min(0, head),
                             last * a[ROW_STRIDE[p]] + max(0, head) + chunk, a[p].span)
        if not ok or (dist and not out.within("pos[start + kb + j] (the segment's last key)", start, last,
                                              a["pos"].span)):
            continue
        kbs = np.arange(0, n, bk, dtype=np.int64)
        kj = (kbs[:, None] + (i // CH)[None, :]).ravel()
        kj = kj[kj < n]
        out.fits("start + kb + j", start + kj.min(), start + kj.max())
        for p in ("k", "v"):
            r = (start + kj) * a[ROW_STRIDE[p]]
            out.within(p, r.min() + min(0, head), r.max() + max(0, head) + chunk, a[p].span)
        j0 = (kbs[:, None] + 2 * (i2 // CH)[None, :]).ravel()
        for site, keys in (("k[start + j0]", j0[j0 < n]), ("k[start + j0 + 1]", j0[j0 + 1 < n] + 1)):
            if len(keys):
                out.fits(site[2:-1], start + keys.min(), start + keys.max())
                r = (start + keys) * a["sk"]
                out.within(site, r.min() + min(0, head), r.max() + max(0, head) + chunk, a["k"].span)
        if not dist:
            continue
        jk = (kbs[:, None] + strided(bk, nt, threads)[None, :]).ravel()
        inside = jk[jk < n]
        out.within("Kn[j], pos[start + kb + j]", start + inside.min(), start + inside.max(), a["pos"].span)
        # The bins: every row of the active blocks meets every key of every tile; a row or a key past the
        # segment stands nowhere.
        nowhere = np.array([k.nowhere], dtype=np.int32)
        a_codes, b_codes = L.pos[rows], L.pos[start + inside]
        lo, hi = out.entries(k, a_codes, b_codes)
        rows_nowhere, keys_nowhere = bool((qi >= n).any()), bool((jk >= n).any())
        extra = []
        if rows_nowhere:
            extra.append(dist_entry(nowhere, np.append(b_codes, nowhere) if keys_nowhere else b_codes, k))
        if keys_nowhere:
            extra.append(dist_entry(a_codes, nowhere, k))
        for e in extra:
            lo, hi = min(lo, int(e.min())), max(hi, int(e.max()))
        out.shared(k, "Tb[e]", "Tb", (np.array([lo, hi]), 1))
        out.shared(k, "Bn[tid][e] +=", "Bn", (tids, 1), (np.array([lo, hi]), 1))
        out.within("Bn[tid][e] += (a bin the zeroing and the final sum cover)", lo, hi, k.entries)
        # The block's sums: dtab[block * DIST_ENTRIES + e], e < DIST_ENTRIES.
        first, final = (seg * gy) * gx + blocks.min(), (seg * gy + gy - 1) * gx + blocks.max()
        out.within("dtab", first * k.entries, final * k.entries + k.entries - 1, a["dtab"].span)
    if dist and any_block:
        out.fits("hd * DIST_ENTRIES + i", 0, (gy - 1) * k.entries + k.entries - 1)
        out.within("Tb[i], tab[hd * DIST_ENTRIES + i]", 0, (gy - 1) * k.entries + k.entries - 1, a["tab"].span)


# ---------------------------------------------------------------------------
# Where it runs: over the group on the host, and before each launch
# ---------------------------------------------------------------------------

def group_steps(group_dir: Path) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Each time step's (places, segment lengths), from build's group.npz."""
    z = np.load(group_dir / "group.npz")
    places, lengths, segments = z["places"], z["lengths"], z["segments"]
    steps, p, s = [], 0, 0
    for b in segments:
        n = lengths[s:s + b]
        steps.append((places[p:p + int(n.sum())], n))
        p, s = p + int(n.sum()), s + int(b)
    return steps


def host_check(steps: Sequence[Tuple[np.ndarray, np.ndarray]], shapes: Sequence[str], sources: Dict[str, str],
               plain_source: str) -> Dict:
    """check over every dq kernel pause C launches (`sources`: the term's
    backward at each layout; `plain_source`: the backward without the term,
    which the kernels' tests launch) and the launches it makes: each time
    step of the group at each shape, and the backward's self-test. The
    kernel without the term is read on the same layouts."""
    with_term = {name: {k.d: k for k in kernels(src, name)} for name, src in sources.items()}
    plain = {k.d: k for k in kernels(plain_source, "without the term")}
    out = Bounds()
    launches: List[Launch] = []
    for shape in shapes:
        d, heads = (int(x) for x in shape.split("x"))
        ref = with_term["new"][d]
        launches += [group_launch(f"time step {i} at {shape}", places, lengths, d, heads, ref.nt, ref.qpt)
                     for i, (places, lengths) in enumerate(steps)]
    launches += list(self_test_launches())
    for L in launches:
        d = L.args["q"].shape[2]
        for by_d in with_term.values():
            check(by_d[d], L, out)
        check(plain[d], L.without_term(), out)
    kernels_read = sorted(k.name for by_d in [*with_term.values(), plain] for k in by_d.values())
    return {"mirrored_sha256": MIRRORED_SHA256, "kernels": kernels_read, "launches": len(launches),
            "shared_bytes": {k.name: k.shared_bytes for by_d in [*with_term.values(), plain] for k in by_d.values()},
            **out.summary()}


def describe(v: Dict) -> str:
    """One violation in a line."""
    if "detail" in v:
        return f"{v['site']}: {v['detail']} ({v['kernel']}, {v['launch']})"
    return f"{v['site']} reaches {v['index']}, bound {v['bound']} ({v['kernel']}, {v['launch']})"


class Guard:
    """Each launch of a registered dq function checked on its own arguments
    before it is made (`before`). A refusal writes <out>/refused.json and
    raises Refused; the launch is not made."""

    def __init__(self, out: Path, part: str):
        self.out, self.part = out, part
        self.kernels: Dict[int, Kernel] = {}
        self.bounds = Bounds()
        self._seen: set = set()

    def register(self, fn, kernel: Kernel) -> None:
        self.kernels[fn.value] = kernel

    def record(self, why: str, violations: Sequence[Dict] = ()) -> None:
        """<out>/refused.json: the part, why, and the first violations."""
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "refused.json").write_text(json.dumps({"part": self.part, "why": why,
                                                           "violations": list(violations)[:16]}, indent=1) + "\n",
                                               encoding="utf-8")

    def refuse(self, why: str, violations: Sequence[Dict] = ()) -> None:
        self.record(why, violations)
        raise Refused(why)

    def before(self, kernel: Kernel, grid, threads: int, args: Sequence, what: str,
               expected: Optional[Launch] = None, host: Optional[Dict[str, np.ndarray]] = None) -> None:
        """Refused unless every index of `kernel` on these arguments is in
        bounds (and, given `expected`, they are its launch but for the
        addresses and the floats)."""
        L = launch_of(what, grid, threads, args, kernel.params, host=host)
        if expected is not None and not L.same(expected):
            self.refuse(f"not run: {what} is not the launch checked on the host before the card")
        key = (kernel.name, L.grid, L.threads,
               tuple((p, x.dtype, x.shape, x.strides, x.ptr % 16) if isinstance(x, Arg) else (p, x)
                     for p, x in L.args.items() if not isinstance(x, float)),
               L.cu.tobytes(), b"" if L.pos is None else L.pos.tobytes())
        if key in self._seen:
            return
        before = len(self.bounds.violations)
        check(kernel, L, self.bounds)
        found = self.bounds.violations[before:]
        if found:
            self.refuse(f"not run: bounds: {describe(found[0])}", found)
        self._seen.add(key)

    def wrap(self, launch: Callable) -> Callable:
        """`launch` (hip_kernels.launch's form) with `before` for the
        registered functions."""
        def guarded(hip, fn, grid, threads, args, device):
            kernel = self.kernels.get(getattr(fn, "value", None))
            if kernel is not None:
                self.before(kernel, grid, threads, args, f"a launch of {kernel.name} ({self.part})")
            return launch(hip, fn, grid, threads, args, device)
        guarded.__wrapped__ = launch
        return guarded


def install(guard: Guard) -> Callable[[], None]:
    """Route the library's dq launches through `guard`: hip_distance's
    backward (with the term) and hip_attention_grad's (without), each
    registering its dq functions when it is built. Returns what undoes it."""
    import wesnoth_ai.hip_attention_grad as hga
    import wesnoth_ai.hip_distance as hd

    kept = [(hd._Backward, "__init__", hd._Backward.__init__), (hga._BackwardKernels, "__init__",
            hga._BackwardKernels.__init__), (hd, "launch", hd.launch), (hga, "launch", hga.launch)]
    # Both sources read (NotMirrored) before anything is patched.
    routes = [(module, cls, functions, {k.d: k for k in kernels(source, label)}) for module, cls, functions, source, label
              in ((hd, hd._Backward, lambda self: self.functions["dq"], hd._backward_source(), "checked-out (the term)"),
                  (hga, hga._BackwardKernels, lambda self: self.dq, hga._source(), "checked-out (without the term)"))]
    for module, cls, functions, by_d in routes:
        def registering(self, *args, _init=cls.__init__, _functions=functions, _by_d=by_d, **kwargs):
            _init(self, *args, **kwargs)
            for d, fn in _functions(self).items():
                guard.register(fn, _by_d[d])
        cls.__init__ = registering
        module.launch = guard.wrap(module.launch)

    def undo() -> None:
        for owner, name, value in kept:
            setattr(owner, name, value)
    return undo
