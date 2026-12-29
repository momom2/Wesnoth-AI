"""What the rounds' steps of a line with the marks of reach gain at first order, by the gradients of its other rounds: the marks'
part and the rest's (docs/new_parts_prereg_20261229.md).

    python slopes.py BANK STATE FIRST LAST

BANK: the folder of the line's kept gradients (grad_NNNN.pt). STATE: a step tool's state whose metric says how loud a gradient is
in the marks (start.py's adam.pt). Prints a step's gain in Elo for each part and the slope of the whole a root nat, over the other
rounds, and the square of the marks' own slope by the products of two rounds, to be held against the reading before the line.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(TREE), str(TREE / "tools")]

from tools.pg_adam_step import noise_of  # noqa: E402
from tools.widen_unit_rows import MARK_WEIGHTS  # noqa: E402
from wesnoth_ai.natural_step import Metric, Preconditioner  # noqa: E402

ELO = 347.0
MARKS = ["encoder." + n for n in MARK_WEIGHTS]


def flat(tensors, names) -> torch.Tensor:
    return torch.cat([tensors[n].flatten().float() for n in names])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("bank", type=Path)
    ap.add_argument("state", type=Path)
    ap.add_argument("first", type=int)
    ap.add_argument("last", type=int)
    args = ap.parse_args()
    rounds = list(range(args.first, args.last + 1))
    g, x, kl, noise = {"marks": [], "rest": []}, {"marks": [], "rest": []}, [], []
    for k in rounds:
        path = args.bank / f"grad_{k:04d}.pt"
        d = torch.load(path, map_location="cpu", weights_only=True)
        for part, names in (("marks", MARKS), ("rest", [n for n in d["step"] if n not in MARKS])):
            g[part].append(flat(d["total"], names))
            x[part].append(flat(d["step"], names))
        kl.append(d["natural"]["read"])
        noise.append(noise_of(path))
    n, kl, noise = len(rounds), np.array(kl), np.array(noise)
    off, w = ~np.eye(n, dtype=bool), 1 / noise[:, None]
    gain = {part: ELO * np.array([[float(torch.dot(a, b)) for b in x[part]] for a in g[part]]) for part in g}    # [reader, step]
    gain["both"] = gain["marks"] + gain["rest"]
    gen = np.random.default_rng(0)
    for part, T in gain.items():
        for what, A in (("Elo a step", T), ("Elo a root nat", T / np.sqrt(kl)[None])):
            if what != "Elo a step" and part != "both":
                continue
            told = []
            for i in range(2001):                       # the rounds as they are, then drawn again, as readers and as steps
                c = np.ones(n) if i == 0 else np.bincount(gen.integers(0, n, n), minlength=n).astype(float)
                W = np.where(off, c[:, None] * c[None] * w, 0)
                told.append(float((W * A).sum() / W.sum()))
            print(f"{part:6s} {told[0]:+6.2f} ± {np.std(told[1:]):.2f} {what}, over {n} rounds of KL {kl.mean():.4f}")

    kept = torch.load(args.state, map_location="cpu", weights_only=True)["metric"]
    tables = Metric({m: tuple(g_.shape) for m, g_ in ((m, d["total"][m]) for m in MARKS)}, kept["decay"])
    tables.rounds, tables.weight, tables.sums = kept["rounds"], kept["weight"], {m: kept["sums"][m] for m in MARKS}
    solve = Preconditioner(tables)
    y = [solve(a) for a in g["marks"]]
    W = np.triu(1 / np.outer(noise, noise), 1)
    C = np.array([[float(torch.dot(a, b)) for b in y] for a in g["marks"]])
    unit = 2 * ELO ** 2 / W.sum()
    print(f"the square of the marks' slope: {unit * (W * C).sum():,.0f} ± {unit * np.sqrt((W ** 2 * C ** 2).sum()):,.0f} Elo^2 a nat")


if __name__ == "__main__":
    main()
