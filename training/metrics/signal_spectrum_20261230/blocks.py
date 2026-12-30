"""Do some layers, or some kinds of weight, hold more of the signal for their noise? And would a step that leans to them gain more?

    blocks.py BANK_A FIRST LAST BANK_B FIRST LAST       (two lines' kept rounds: grad_NNNN.pt)

A round's step is cut into blocks. What the other rounds' gradients read of a block is its signal, how that scatters is what the block costs in KL. A
block's weight is its share of the one over its share of the other, learned on one line and judged on the other: the squared gain for the KL over even weights.
"""
import re
import sys
from pathlib import Path

import numpy as np
import psutil
import torch

ELO = 347.0                                                             # an advantage of 1 in the mean result, near an even score


def kind(name):
    m = re.search(r"layers\.(\d+)\.(.*)", name)
    if not m:
        return ("memory" if "memory" in name else "encoder" if name.startswith("encoder") or "embed" in name else "heads"), None
    of = {"in_proj": "attention in", "out_proj": "attention out", "linear1": "feed-forward 1", "linear2": "feed-forward 2"}
    return next((v for k, v in of.items() if k in m[2]), "norms"), int(m[1])


BLOCKS = {"kind": lambda k, n: k, "layer": lambda k, n: k if n is None else f"layer {n}",
          "kind and half": lambda k, n: k if n is None else f"{k}, layers {'0-3' if n < 4 else '4-7'}"}


def line(bank, first, last):
    """(names, [reader, step, tensor] in Elo a root nat of the whole step, each reader's weight)."""
    files = [torch.load(Path(bank) / f"grad_{k:04d}.pt", map_location="cpu", weights_only=True) for k in range(int(first), int(last) + 1)]
    names = [n for n in files[0]["names"] if n in files[0]["step"]]
    T = np.stack([(torch.stack([f["total"][n].flatten().float() for f in files]) @ torch.stack([f["step"][n].flatten().float() for f in files]).T).numpy()
                  for n in names], axis=2).astype(float)
    kl, slope = (np.array([f["natural"][k] for f in files]) for k in ("read", "slope"))
    return names, ELO * T / np.sqrt(kl)[None, :, None], 1 / slope ** 2


def blocks_of(names, how):
    keys = [BLOCKS[how](*kind(n)) for n in names]
    u = list(dict.fromkeys(keys))
    return u, np.eye(len(u))[[u.index(k) for k in keys]]


def moments(P, w, c):
    """The blocks' mean and covariance over pairs of different rounds, round k counted c[k] times."""
    q = np.outer(w * c, c) * ~np.eye(len(c), dtype=bool)
    q /= q.sum()
    m = np.einsum("jk,jkb->b", q, P)
    return m, np.einsum("jk,jkb,jkd->bd", q, P - m, P - m)


def factor(v, m, C):
    return (v @ m) ** 2 / (v @ C @ v) / (m.sum() ** 2 / C.sum())


if __name__ == "__main__":
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(3)
    lines, rng = [line(*sys.argv[i:i + 3]) for i in (1, 4)], np.random.default_rng(0)
    for how in BLOCKS:
        print(f"\nby {how}: signal's share over noise's share")
        got = []
        for names, T, w in lines:
            u, B = blocks_of(names, how)
            P = T @ B
            m, C = moments(P, w, np.ones(len(w)))
            got.append((P, w, m / m.sum() / (np.diag(C) / np.trace(C)), np.diag(C) / np.trace(C)))
        for i, name in enumerate(u):
            print(f"  {name:32s}" + "".join(f"{g[2][i]:8.2f} (noise {g[3][i]:.3f})" for g in got))
        for (_, _, learned, _), (P, w, _, _), to in ((got[0], got[1], "B"), (got[1], got[0], "A")):
            v = np.clip(learned, 0, 4)
            drawn = [factor(v, *moments(P, w, np.bincount(rng.integers(0, len(w), len(w)), minlength=len(w)).astype(float))) for _ in range(300)]
            print(f"  weights learned on the other line, judged on {to}: {factor(v, *moments(P, w, np.ones(len(w)))):.2f} ± {np.std(drawn):.2f}")
