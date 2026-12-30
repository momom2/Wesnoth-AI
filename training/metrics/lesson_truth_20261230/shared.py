"""How much of a round's lesson other rounds share, and how much is noise (README.md, "Noise, agreement and truth").

    python shared.py BANK ROUND ROUND ...

BANK holds each round's gradient and natural step, grad_NNNN.pt. A gradient's slope along a step is in Elo a root nat of the step's KL. Along its
own step a gradient reads its length |g|; along another round's step it reads s·g / |g| if both are the same s plus noises of their own.
"""
from __future__ import annotations

import itertools
import math
import sys

import torch

ELO = 347.0                                                 # of a point of the result, near an even match


def main() -> None:
    bank, rounds = sys.argv[1], [int(x) for x in sys.argv[2:]]
    steps, slopes, sizes = {}, {}, {}
    for k in rounds:
        g = torch.load(f"{bank}/grad_{k:04d}.pt", map_location="cpu", weights_only=True, mmap=True)
        names = sorted(g["step"])
        steps[k], slopes[k] = (torch.cat([g[of][n].float().reshape(-1) for n in names]).double() for of in ("step", "total"))
        sizes[k] = math.sqrt(float(g["natural"]["read"]))

    def along(gradient: int, step: int) -> float:
        return float(slopes[gradient] @ steps[step]) * ELO / sizes[step]

    own = {k: along(k, k) for k in rounds}
    for k in rounds:
        print(f"round {k}: KL {sizes[k] ** 2:.4f}; its own gradient {own[k]:.0f} Elo a root nat along its step; the others' "
              + ", ".join(f"{j}: {along(j, k):+.0f}" for j in rounds if j != k))
    pairs = list(itertools.permutations(rounds, 2))
    length, shared = sum(own.values()) / len(own), sum(along(a, b) for a, b in pairs) / len(pairs)
    print(f"on average {length:.0f} along its own step and {shared:.0f} along another's: a shared part of {math.sqrt(max(shared * length, 0)):.0f}, "
          f"the noise's square {length / shared - 1:.1f} times the shared part's")
    print("cosines of the steps:", ", ".join(f"{a}-{b} {float(steps[a] @ steps[b] / steps[a].norm() / steps[b].norm()):+.3f}"
                                             for a, b in itertools.combinations(rounds, 2)))


if __name__ == "__main__":
    main()
