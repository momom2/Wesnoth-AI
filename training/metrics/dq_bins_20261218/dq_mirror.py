"""dq_mirror.py: what dq_bounds.py reads from the dq kernel's source, and
the tie between its mirror and that source (README, "The bounds check").

From a module's source (hip_distance's backward with the distance term, or
hip_attention_grad's without), `kernels` reads each instantiation of
`attn_bwd_dq`: its template's NT, QPT, BK, D and DIST, its entry point's
parameters, its shared arrays' dimensions and alignment as declared, and
the term's constants (DIST_ENTRIES, DIST_NOWHERE, dist_entry's FAR and
NONE). The rest of the code dq_bounds mirrors (the template up to
attn_bwd_dkdv: the helpers, dist_entry and attn_bwd_dq) is hashed with
those values blanked, and `kernels` refuses (NotMirrored) a source whose
hash is not MIRRORED_SHA256: a kernel changed anywhere but in the values
read here is read again against the mirror first, and the hash updated
with it. SITES pairs each index dq_bounds.check computes with the line of
the source it mirrors (tests/test_dq_bounds.py checks every one is there).

The template's LIFE flag (2026-12-28, wesnoth_ai/hip_turns.py) is false in
every kernel read here: the key loop then ends at the segment's length, the
rows' lives are never read, and the flag's own shared array (LIFE_ARRAYS) is
not used. hip_turns' kernels, which set it, are not mirrored.
"""
from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

INT_MIN, INT_MAX = -2 ** 31, 2 ** 31 - 1
MIRRORED_SHA256 = "573159b09a912ec38b872d4b688edcac2bf694683fcb63ae9797146ed4f61f0c"
DKDV = "template <int NT, int KPT, int BQ, int D, bool DIST, bool LIFE = false>"   # where the mirrored code ends
ARRAYS = ("Bn", "Kn", "Kp", "Ks", "Tb", "Vs")       # attn_bwd_dq's shared arrays
LIFE_ARRAYS = ("Kl",)                               # those the LIFE flag adds: unused without it, so the compiler drops them
# The dq entry points' parameters in order and the element type the kernel
# reads each through ("int" and "float": passed by value). The entry
# without the term takes the first 18.
PARAMS = (("q", "float16"), ("k", "float16"), ("v", "float16"), ("o", "float16"), ("g", "float16"),
          ("lse", "float32"), ("delta", "float32"), ("dq", "float16"), ("cu", "int32"),
          ("sq", "int"), ("sk", "int"), ("sv", "int"), ("so", "int"), ("sg", "int"), ("sdq", "int"),
          ("ls", "int"), ("scale_log2", "float"), ("scale", "float"),
          ("pos", "int32"), ("tab", "float32"), ("dtab", "float32"))
ELEMENT_BYTES = {"h2": 4, "int": 4, "float": 4}
# Each index the mirror computes, and the line of the template (comments
# dropped, stripped) it mirrors.
SITES = {
    "load_row: src[c]": "const h8 t = ((const h8*)src)[c];",
    "store_row: dst[c]": "((h8*)dst)[c] = t;",
    "store_pairs: dst": "*(h8*)dst = __builtin_shufflevector(a, b, 0, 8, 1, 9, 2, 10, 3, 11);",
    "store_pairs: dst + 4": "*(h8*)(dst + 4) = __builtin_shufflevector(a, b, 4, 12, 5, 13, 6, 14, 7, 15);",
    "cu[seg], cu[seg + 1]": "const int start = cu[seg], n = cu[seg + 1] - start;",
    "q0": "const int q0 = blockIdx.x * BQ;",
    "Tb[i], tab[hd * DIST_ENTRIES + i]":
        "for (int i = tid; i < DIST_ENTRIES; i += NT) Tb[i] = tab[hd * DIST_ENTRIES + i] * (LIFE ? LOG2E : 1.f);",
    "Bn[tid][e] = 0.f": "for (int e = 0; e < DIST_ENTRIES; ++e) Bn[tid][e] = 0.f;",
    "qi": "const int qi = q0 + r * NT + tid;",
    "pos[start + qi]": "qn[r] = (DIST && active[r]) ? pos[start + qi] : DIST_NOWHERE;",
    "row": "const long long row = start + qi;",
    "q": "load_row<D>(qr[r], q + row * sq + hd * D);",
    "g": "load_row<D>(gr[r], g + row * sg + hd * D);",
    "o": "const h8* os = (const h8*)(o + row * so + hd * D);",
    "delta": "delta[(long long)hd * ls + row] = dsum;",
    "lse": "lr[r] = lse[(long long)hd * ls + row] * LOG2E;",
    "Ks, Vs: j, c": "const int j = i / CH, c = i % CH;",
    "k": "tk = ((const h8*)(k + (long long)(start + kb + j) * sk + hd * D))[c];",
    "v": "tv = ((const h8*)(v + (long long)(start + kb + j) * sv + hd * D))[c];",
    "Ks[j][c * 4] =": "*(h8*)&Ks[j][c * 4] = tk;",
    "Vs[j][c * 4] =": "*(h8*)&Vs[j][c * 4] = tv;",
    "Kp: jj, c": "const int jj = i / CH, c = i % CH;",
    "j0": "const int j0 = kb + 2 * jj;",
    "k[start + j0]": "if (j0 < n) a = ((const h8*)(k + (long long)(start + j0) * sk + hd * D))[c];",
    "k[start + j0 + 1]": "if (j0 + 1 < n) b = ((const h8*)(k + (long long)(start + j0 + 1) * sk + hd * D))[c];",
    "Kp[jj][c * 8] =": "store_pairs(&Kp[jj][c * 8], a, b);",
    "Kn: j": "for (int j = tid; (DIST || LIFE) && j < BK; j += NT) {",
    "Kn[j], pos[start + kb + j]": "if (DIST) Kn[j] = kb + j < n ? pos[start + kb + j] : DIST_NOWHERE;",
    "Ks[j][c * 4]": "const h8 kk = *(const h8*)&Ks[j][c * 4];",
    "Vs[j][c * 4]": "const h8 vv = *(const h8*)&Vs[j][c * 4];",
    "Kn[j]": "const int kn = DIST ? Kn[j] : 0;",
    "Tb[e]": "if (DIST) { e = dist_entry(qn[r], kn); x += Tb[e]; }",
    "Bn[tid][e] +=": "if (DIST) Bn[tid][e] += (valid && active[r]) ? ds[h][r] : 0.f;",
    "Kp[jj][c * 4]": "const h8 kk = *(const h8*)&Kp[jj][c * 4];",
    "dq": "if (active[r]) store_row<D>(dq + (long long)(start + q0 + r * NT + tid) * sdq + hd * D, acc[r], scale);",
    "block": "const long long block = ((long long)seg * gridDim.y + hd) * gridDim.x + blockIdx.x;",
    "Bn[u][e]": "for (int u = 0; u < NT; ++u) sum += Bn[u][e];",
    "dtab": "dtab[block * DIST_ENTRIES + e] = sum;",
}


class NotMirrored(Exception):
    """A source this mirror was not written against: read it again first."""


# ---------------------------------------------------------------------------
# The source: what is read from it, and the digest of the rest
# ---------------------------------------------------------------------------

def code_lines(src: str) -> List[str]:
    """A kernel source's lines without their // comments and trailing blanks,
    the lines left empty dropped (the templates hold no string literals)."""
    lines = (ln.split("//")[0].rstrip() for ln in src.splitlines())
    return [ln for ln in lines if ln.strip()]


_SHARED = re.compile(r"(__shared__ (?:__attribute__\(\(aligned\((\d+)\)\)\) )?(\w+) (\w+))((?:\[[^\]]+\])+);")
_BLANKED = (
    (re.compile(r"(#define DIST_NOWHERE) (.+)$"), r"\1 #", "nowhere"),
    (re.compile(r"(#define DIST_ENTRIES) (.+)$"), r"\1 #", "entries"),
    (re.compile(r"(d = d < )(\d+)( \? d : )(\d+)(;)$"), r"\1#\3#\5", "far"),
    (re.compile(r"(\? )(\d+)( : d;)$"), r"\1#\3", "none"),
)


def c_value(expr: str, names: Dict[str, int]) -> int:
    """An integer expression of the source (names, + - * /, unary minus,
    one `a ? b : c`), as C computes it on ints."""
    m = re.fullmatch(r"\s*([^?:]+?)\s*\?\s*([^?:]+?)\s*:\s*([^?:]+?)\s*", expr)
    if m:
        return c_value(m[2] if c_value(m[1], names) else m[3], names)

    def ev(n) -> int:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and type(n.value) is int:
            return n.value
        if isinstance(n, ast.Name) and n.id in names:
            return int(names[n.id])
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv)):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.FloorDiv):          # C's / on ints: toward zero
                return (abs(a) // abs(b)) * (1 if (a < 0) == (b < 0) else -1)
            return a + b if isinstance(n.op, ast.Add) else a - b if isinstance(n.op, ast.Sub) else a * b
        raise NotMirrored(f"not an expression this mirror reads: {expr!r}")
    return ev(ast.parse(expr.replace("/", "//"), mode="eval"))


@dataclass(frozen=True)
class Source:
    """What the mirror reads from a module's source text."""
    shared: Tuple[Tuple[str, str, int, Tuple[str, ...]], ...]   # (name, element type, alignment, dims' expressions)
    nowhere: int
    entries: int
    far: int
    none: int
    digest: str


def read_source(module_source: str) -> Source:
    """The shared declarations, the term's constants and the digest of the
    mirrored code (the template up to attn_bwd_dkdv, comments dropped, the
    values read here blanked)."""
    if module_source.count(DKDV) != 1:
        raise NotMirrored("the template's dk/dv kernel is not where the mirrored code ends")
    lines = code_lines(module_source.split(DKDV)[0])
    values: Dict[str, List[str]] = {key: [] for _, _, key in _BLANKED}
    shared = []
    out = []
    for ln in lines:
        m = _SHARED.search(ln)
        if m:
            dims = tuple(x.strip() for x in m[5][1:-1].split("]["))
            shared.append((m[4], m[3], int(m[2] or ELEMENT_BYTES.get(m[3], 4)), dims))
            ln = ln.replace(m[0], m[1] + "[#]" * len(dims) + ";")
        for pattern, blank, key in _BLANKED:
            found = pattern.search(ln.strip())
            if found:
                values[key].extend(g for g in found.groups() if g and re.fullmatch(r"-?\d+|\(.*\)", g.strip()))
                ln = ln[:len(ln) - len(ln.lstrip())] + pattern.sub(blank, ln.strip())
        out.append(ln)
    if sorted(s[0] for s in shared) != sorted(ARRAYS + LIFE_ARRAYS):
        raise NotMirrored(f"attn_bwd_dq's shared arrays are {[s[0] for s in shared]}")
    shared = [s for s in shared if s[0] not in LIFE_ARRAYS]
    if {key: len(v) for key, v in values.items()} != {"nowhere": 1, "entries": 1, "far": 2, "none": 1} \
            or len(set(values["far"])) != 1:
        raise NotMirrored(f"the term's constants are not where the mirror reads them: {values}")
    unknown = [s for s in shared if s[1] not in ELEMENT_BYTES]
    if unknown:
        raise NotMirrored(f"shared arrays of a type the mirror does not size: {unknown}")
    digest = hashlib.sha256("\n".join(out).encode()).hexdigest()
    return Source(tuple(shared), c_value(values["nowhere"][0], {}), c_value(values["entries"][0], {}),
                  int(values["far"][0]), int(values["none"][0]), digest)


@dataclass(frozen=True, eq=False)
class Kernel:
    """One instantiation of attn_bwd_dq: its template's parameters, its
    entry point's parameters and its shared arrays' dimensions."""
    name: str
    d: int
    nt: int
    qpt: int
    bk: int
    dist: bool
    params: Tuple[str, ...]
    shared: Dict[str, Tuple[str, int, Tuple[int, ...]]]     # name -> (element type, alignment, dims)
    nowhere: int
    entries: int
    far: int
    none: int

    @property
    def shared_bytes(self) -> int:
        return sum(ELEMENT_BYTES[t] * int(np.prod(dims)) for t, _, dims in self.shared.values())


def kernels(module_source: str, label: str, digest: Optional[str] = None) -> List[Kernel]:
    """The dq kernel's instantiations in a module's source (hip_distance's
    backward, or hip_attention_grad's), one a head size. Refused
    (NotMirrored) when the mirrored code's digest is not `digest`
    (MIRRORED_SHA256 unless given)."""
    src = read_source(module_source)
    if src.digest != (digest or MIRRORED_SHA256):
        raise NotMirrored(f"{label}: the mirrored code's digest is {src.digest}, not {digest or MIRRORED_SHA256}: "
                          f"read dq_bounds.py again against attn_bwd_dq first")
    call = re.findall(r"attn_bwd_dq<(\d+), QPT, (\d+), D, (true|false)>\(([^)]*)\)", module_source)
    macro = re.findall(r"#define (\w+_INSTANCE)\(D, QPT, KPT, BQ\)", module_source)
    entry = re.findall(r"(\w+_bwd_dq_f16)_d##D\(([^)]*)\)", module_source)
    if len(call) != 1 or len(macro) != 1 or len(entry) != 1:
        raise NotMirrored(f"{label}: the dq entry point is not one this mirror reads")
    nt, bk, dist, passed = int(call[0][0]), int(call[0][1]), call[0][2] == "true", call[0][3]
    if set(int(x) for x in re.findall(r"__launch_bounds__\((\d+)\)", module_source)) != {nt}:
        raise NotMirrored(f"{label}: the launch bounds are not the template's NT ({nt})")
    params = tuple(p.replace("\\", " ").split()[-1].lstrip("*") for p in entry[0][1].split(","))
    names = tuple(p for p, _ in PARAMS)
    passed = tuple(x.replace("\\", " ").strip() for x in passed.split(","))
    if params != names[:len(params)] or len(params) != (21 if dist else 18) \
            or passed != params + ("nullptr",) * (21 - len(params)):
        raise NotMirrored(f"{label}: the dq entry point's parameters are {params}, passed as {passed}")
    out = []
    for d, qpt, _kpt, _bq in re.findall(rf"^{macro[0]}\((\d+), (\d+), (\d+), (\d+)\)$", module_source, re.M):
        d, qpt = int(d), int(qpt)
        env = {"NT": nt, "QPT": qpt, "BK": bk, "D": d, "C": d // 2, "CH": d // 8, "BQ": nt * qpt,
               "DIST": int(dist), "DIST_ENTRIES": src.entries}
        shared = {name: (t, align, tuple(c_value(x, env) for x in dims)) for name, t, align, dims in src.shared}
        out.append(Kernel(f"{label} d{d}", d, nt, qpt, bk, dist, params, shared, src.nowhere, src.entries,
                          src.far, src.none))
    if not out:
        raise NotMirrored(f"{label}: no instance of the dq kernel")
    return out


def dist_entry(a, b, k: Kernel) -> np.ndarray:
    """dist_entry(a, b) of the source, elementwise (broadcast), in its int
    arithmetic: (int)(short)a is a's low 16 bits as signed, a >> 16 keeps
    the sign. No sum leaves int32: each term is within 2^16 of zero, their
    sum within 2^17."""
    a, b = np.asarray(a, dtype=np.int32), np.asarray(b, dtype=np.int32)
    dq = a.astype(np.int16).astype(np.int64) - b.astype(np.int16).astype(np.int64)
    dr = (a >> 16).astype(np.int64) - (b >> 16).astype(np.int64)
    d = np.minimum(np.maximum(np.maximum(np.abs(dq), np.abs(dr)), np.abs(dq + dr)), k.far)
    return np.where((a == k.nowhere) | (b == k.nowhere), k.none, d)
