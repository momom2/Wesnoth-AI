"""dq_bounds.check against a literal transcription of attn_bwd_dq
(wesnoth_ai/hip_attention_grad.py, pause C's bounds check): one Python
statement for each index the kernel's source computes, run over every
block, thread, row, tile and key of small launches, written apart from the
check's vectorised form. The largest index each statement takes there must
be the check's reach at that statement's site: dimension by dimension for
shared memory, in elements from a tensor's first for a tensor. That holds
the check's own arithmetic to the kernel's (the head and chunk terms, the
row strides, lse's and D's head offset, the table gradient's block, the
pair loads' second key), which the source-text tests
(tests/test_dq_bounds.py) do not reach. A tensor one element short of what
the kernel reads is refused at its site. CPU only: nothing here compiles
or launches."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

FOLDER = Path(__file__).resolve().parents[1] / "training" / "metrics" / "dq_bins_20261218"
sys.path.insert(0, str(FOLDER))

import dq_bounds  # noqa: E402 -- from FOLDER, by the names the program imports them
import dq_mirror  # noqa: E402

import wesnoth_ai.hip_attention_grad as hga  # noqa: E402
import wesnoth_ai.hip_distance as hd  # noqa: E402
from wesnoth_ai.attention_distance import NO_PLACE_CODE, pair_entries, place_codes  # noqa: E402

# The check's sites that bound several of the kernel's statements at once
# (dq_bounds.check reads them before the key loop): each is the largest of
# the statements' own.
UNIONS = {
    "k (the segment's last key)": ("k", "k[start + j0]", "k[start + j0 + 1]"),
    "v (the segment's last key)": ("v",),
    "pos[start + kb + j] (the segment's last key)": ("Kn[j], pos[start + kb + j]",),
    # Each bin added is one the zeroing and the final sum cover: the column of Bn[tid][e] +=.
    "Bn[tid][e] += (a bin the zeroing and the final sum cover)": ("Bn[tid][e] += (Bn dimension 1)",),
}


def literal(k: dq_mirror.Kernel, L: dq_bounds.Launch) -> dict:
    """The largest index each statement of attn_bwd_dq instantiated as `k`
    computes on launch `L`, by the check's name for its site: a shared
    array's "<site> (<array> dimension <i>)", a tensor's "<site>" (elements
    from its first). The comments quote the source's lines, as they read
    without the TURN flag."""
    nt, qpt, bk, D, dist, E = k.nt, k.qpt, k.bk, k.d, k.dist, k.entries
    CH, BQ = D // 8, nt * qpt                         # constexpr int C = D / 2, CH = D / 8, BQ = NT * QPT;
    a, (gx, gy, gz) = L.args, L.grid
    cu = [int(x) for x in L.cu]
    pos = None if L.pos is None else [int(x) for x in L.pos]
    top: dict = {}

    def keep(site, x):
        top[site] = max(top.get(site, -1), x)

    def at(site, array, *index):
        """An access to shared `array`, its index in each dimension."""
        for dim, x in enumerate(index):
            keep(f"{site} ({array} dimension {dim})", x)

    def h8(site, first):
        """An 8-wide fp16 access of a tensor (`((const h8*)p)[c]` is elements 8c to 8c + 7 from p)."""
        keep(site, first + 7)

    for seg in range(gz):                             # const int seg = blockIdx.z, hd = blockIdx.y, tid = threadIdx.x;
        for hdx in range(gy):
            for bx in range(gx):
                keep("cu[seg], cu[seg + 1]", seg)     # const int start = cu[seg], n = cu[seg + 1] - start;
                keep("cu[seg], cu[seg + 1]", seg + 1)
                start, n = cu[seg], cu[seg + 1] - cu[seg]
                q0 = bx * BQ                          # const int q0 = blockIdx.x * BQ;
                if q0 >= n:                           # if (q0 >= n) return;
                    continue
                qn, active = {}, {}
                for tid in range(nt):
                    if dist:
                        for i in range(tid, E, nt):   # for (int i = tid; i < DIST_ENTRIES; i += NT) Tb[i] = tab[...];
                            at("Tb[i] =", "Tb", i)
                            keep("Tb[i], tab[hd * DIST_ENTRIES + i]", hdx * E + i)
                        for e in range(E):            # for (int e = 0; e < DIST_ENTRIES; ++e) Bn[tid][e] = 0.f;
                            at("Bn[tid][e] = 0.f", "Bn", tid, e)
                    for r in range(qpt):
                        qi = q0 + r * nt + tid        # const int qi = q0 + r * NT + tid;
                        active[tid, r] = qi < n       # active[r] = qi < n;
                        qn[tid, r] = NO_PLACE_CODE    # qn[r] = (DIST && active[r]) ? pos[start + qi] : DIST_NOWHERE;
                        if dist and active[tid, r]:
                            keep("pos[start + qi]", start + qi)
                            qn[tid, r] = pos[start + qi]
                        if active[tid, r]:
                            row = start + qi          # const long long row = start + qi;
                            for c in range(CH):       # load_row<D>(qr[r], q + row * sq + hd * D); and g's; os[c]
                                h8("q", row * a["sq"] + hdx * D + c * 8)
                                h8("g", row * a["sg"] + hdx * D + c * 8)
                                h8("o", row * a["so"] + hdx * D + c * 8)
                            keep("delta", hdx * a["ls"] + row)    # delta[(long long)hd * ls + row] = dsum;
                            keep("lse", hdx * a["ls"] + row)      # lr[r] = lse[(long long)hd * ls + row] * LOG2E;
                for kb in range(0, n, bk):            # for (int kb = 0; kb < n; kb += BK) {
                    kn = [None] * bk
                    for tid in range(nt):
                        for i in range(tid, bk * CH, nt):
                            j, c = i // CH, i % CH    # const int j = i / CH, c = i % CH;
                            if kb + j < n:
                                h8("k", (start + kb + j) * a["sk"] + hdx * D + c * 8)
                                h8("v", (start + kb + j) * a["sv"] + hdx * D + c * 8)
                            at("Ks[j][c * 4] =", "Ks", j, c * 4 + 3)   # *(h8*)&Ks[j][c * 4] = tk; (four h2)
                            at("Vs[j][c * 4] =", "Vs", j, c * 4 + 3)
                        for i in range(tid, (bk // 2) * CH, nt):
                            jj, c = i // CH, i % CH   # const int jj = i / CH, c = i % CH;
                            j0 = kb + 2 * jj          # const int j0 = kb + 2 * jj;
                            if j0 < n:
                                h8("k[start + j0]", (start + j0) * a["sk"] + hdx * D + c * 8)
                            if j0 + 1 < n:
                                h8("k[start + j0 + 1]", (start + j0 + 1) * a["sk"] + hdx * D + c * 8)
                            # store_pairs(&Kp[jj][c * 8], a, b): *(h8*)dst and *(h8*)(dst + 4)
                            at("Kp[jj][c * 8] = (store_pairs: dst)", "Kp", jj, c * 8 + 3)
                            at("Kp[jj][c * 8] = (store_pairs: dst + 4)", "Kp", jj, c * 8 + 4 + 3)
                        if dist:
                            for j in range(tid, bk, nt):   # Kn[j] = kb + j < n ? pos[start + kb + j] : DIST_NOWHERE;
                                at("Kn[j] =", "Kn", j)
                                kn[j] = NO_PLACE_CODE
                                if kb + j < n:
                                    keep("Kn[j], pos[start + kb + j]", start + kb + j)
                                    kn[j] = pos[start + kb + j]
                    if dist:                          # every row's entry with every key of the tile (the library's)
                        codes = [qn[tid, r] for tid in range(nt) for r in range(qpt)] + kn
                        entries = pair_entries(torch.tensor(codes, dtype=torch.int32)).tolist()
                    for tid in range(nt):
                        for jj in range(bk // 2):
                            for h in range(2):
                                j = 2 * jj + h        # const int j = 2 * jj + h;
                                for c in range(CH):   # *(const h8*)&Ks[j][c * 4]; and Vs's
                                    at("Ks[j][c * 4]", "Ks", j, c * 4 + 3)
                                    at("Vs[j][c * 4]", "Vs", j, c * 4 + 3)
                                if dist:
                                    at("Kn[j]", "Kn", j)   # const int kn = DIST ? Kn[j] : 0;
                                for r in range(qpt):
                                    if dist:          # e = dist_entry(qn[r], kn); x += Tb[e]; ... Bn[tid][e] += ...
                                        e = entries[tid * qpt + r][nt * qpt + j]
                                        at("Tb[e]", "Tb", e)
                                        at("Bn[tid][e] +=", "Bn", tid, e)
                        for jj in range(bk // 2):
                            for c in range(D // 4):   # *(const h8*)&Kp[jj][c * 4]
                                at("Kp[jj][c * 4]", "Kp", jj, c * 4 + 3)
                for tid in range(nt):
                    for r in range(qpt):              # if (active[r]) store_row<D>(dq + (...) * sdq + hd * D, ...);
                        if active[tid, r]:
                            for c in range(CH):
                                h8("dq", (start + q0 + r * nt + tid) * a["sdq"] + hdx * D + c * 8)
                if dist:
                    block = (seg * gy + hdx) * gx + bx     # ((long long)seg * gridDim.y + hd) * gridDim.x + blockIdx.x
                    for tid in range(nt):
                        for e in range(tid, E, nt):   # for (int e = tid; e < DIST_ENTRIES; e += NT) {
                            for u in range(nt):       # for (int u = 0; u < NT; ++u) sum += Bn[u][e];
                                at("Bn[u][e]", "Bn", u, e)
                            keep("dtab", block * E + e)    # dtab[block * DIST_ENTRIES + e] = sum;
    for union, parts in UNIONS.items():
        if any(p in top for p in parts):
            top[union] = max(top[p] for p in parts if p in top)
    return top


def reach(k: dq_mirror.Kernel, L: dq_bounds.Launch):
    """dq_bounds.check's largest index at each site on L, and its violations."""
    out = dq_bounds.Bounds()
    dq_bounds.check(k, L, out)
    return {site: r["largest"] for site, r in out.reach.items()}, out.violations


def make_launch(term: bool, d: int, lengths, heads: int, tensor_heads: int = 0, row_pad: int = 0,
                ls_pad: int = 0, seed: int = 7):
    """A dq launch on segments of `lengths` tokens (every fifth standing
    nowhere, the rest at seeded random hexes): the grid's `heads`, the
    tensors' `tensor_heads` (default as many), the i-th of q, k, v, O, dO
    and dq with rows (i + 1) * `row_pad` elements apart beyond a row's
    heads (so that no two tensors' rows are alike), and lse's and D's rows
    `ls_pad` beyond the tokens."""
    source = hd._backward_source() if term else hga._source()
    k = {x.d: x for x in dq_mirror.kernels(source, "literal")}[d]
    tensor_heads = tensor_heads or heads
    cu = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    total, segments = int(cu[-1]), len(lengths)
    blocks = -(-max(lengths) // (k.nt * k.qpt))
    ls = total + ls_pad
    per_head = dq_bounds.Arg("float32", (tensor_heads, total), (ls, 1))
    args = dict(lse=per_head, delta=per_head, ls=ls, cu=dq_bounds.contiguous("int32", segments + 1),
                scale_log2=0.18, scale=0.125)
    for i, (p, s) in enumerate((("q", "sq"), ("k", "sk"), ("v", "sv"), ("o", "so"), ("g", "sg"), ("dq", "sdq"))):
        args[s] = tensor_heads * d + (i + 1) * row_pad
        args[p] = dq_bounds.Arg("float16", (total, tensor_heads, d), (args[s], d, 1))
    codes = None
    if term:
        xy = np.random.default_rng(seed).integers(0, 40, size=(2, total))
        codes = np.ascontiguousarray(place_codes(xy[0], xy[1]), dtype=np.int32)
        codes[::5] = NO_PLACE_CODE
        args.update(pos=dq_bounds.contiguous("int32", total), tab=dq_bounds.contiguous("float32", tensor_heads, k.entries),
                    dtab=dq_bounds.contiguous("float32", segments, heads, blocks, k.entries))
    return k, dq_bounds.Launch("literal", (blocks, heads, segments), k.nt, {p: args[p] for p in k.params}, cu, codes)


# Segments of one token, ending inside a key tile, on one, on a query block and past one (blocks of 32 rows at
# head size 64, 64 at 32; tiles of 16 keys); the longest last, so that the last block of the grid has rows.
CASES = {
    "with the term at d64": dict(term=True, d=64, lengths=[1, 16, 33, 70], heads=2),
    "with the term at d32, padded": dict(term=True, d=32, lengths=[2, 31, 64, 65, 97], heads=2, tensor_heads=3,
                                         row_pad=8, ls_pad=3),
    "without the term at d64, padded": dict(term=False, d=64, lengths=[5, 17, 40], heads=2, row_pad=16, ls_pad=1),
    "without the term at d32": dict(term=False, d=32, lengths=[1, 64, 65], heads=2),
}


@pytest.mark.parametrize("case", list(CASES))
def test_the_checks_reach_is_the_kernels(case):
    """Every site the check reads is a statement the kernel runs on the
    launch, and the other way round, each with the same largest index."""
    k, L = make_launch(**CASES[case])
    want = literal(k, L)
    got, violations = reach(k, L)
    assert not violations
    assert got == want
    arrays = {site.rsplit("(", 1)[1].split()[0] for site in want if " dimension " in site}
    assert arrays == ({"Ks", "Vs", "Kp", "Kn", "Tb", "Bn"} if k.dist else {"Ks", "Vs", "Kp"})
    if k.dist:
        assert want["Bn[tid][e] += (Bn dimension 1)"] == k.entries - 1    # the nowhere entry: the last column


class Short(dq_bounds.Arg):
    """A tensor whose memory ends one element before its view's last."""

    @property
    def span(self) -> int:
        return super().span - 1


@pytest.mark.parametrize("name", ["q", "dtab"])
def test_a_tensor_one_element_short_is_refused(name):
    k, L = make_launch(**CASES["with the term at d64"])
    last = literal(k, L)[name]
    assert last == L.args[name].span - 1                # the kernel reads the tensor's last element
    _, violations = reach(k, L)
    assert not violations
    t = L.args[name]
    _, violations = reach(k, replace(L, args={**L.args, name: Short(t.dtype, t.shape, t.strides, t.ptr)}))
    assert [(v["site"], v["index"], v["bound"]) for v in violations] == [(name, last, last)]
