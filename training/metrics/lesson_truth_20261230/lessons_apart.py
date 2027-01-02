"""What two lessons of the same rounds say of each other's steps, and whether those steps were solved well enough to be compared.

    python lessons_apart.py BANK RETURNS SHARE MIXED[,MIXED...] ALONE[,ALONE...]

BANK holds a line's kept gradients (grad_KKKK.pt). Rounds MIXED learned from the judge's word on the drawn moves and SHARE
times the returns; RETURNS holds the returns' own gradients of those rounds (returns_rounds.py, a folder or several joined
by a comma). Rounds ALONE learned from the returns alone, so the bank's gradients are the returns'.

Gradients are linear: the drawn moves' is the mixed one less SHARE times the returns'. Steps are not. A step divided by its
length is the solution x = F^-1 g only as far as the solver came, so the difference of two steps is no step of anything
unless the first table holds: in an exact solution the returns' gradient along the mixed step equals the mixed gradient
along the returns' step of the same round. (On January 2 a claim was made from such a difference, and withdrawn.)
"""
import sys
from pathlib import Path

import numpy as np
import torch

ELO = 347.4355855          # Elo a unit of winning chance, from -1 to 1, at even strength


def flat(tensors, names):
    return torch.cat([tensors[n].float().reshape(-1) for n in names])


def solution(path, names):
    """(the gradient, the solution that its step came from)."""
    g = torch.load(path, map_location="cpu", weights_only=True)
    n = g["natural"]
    return flat(g["total"], names), flat(g["step"], names) * (n["slope"] / (2 * n["read"]))


def main():
    torch.set_num_threads(2)
    bank, folders, share = Path(sys.argv[1]), [Path(d) for d in sys.argv[2].split(",")], float(sys.argv[3])
    mixed, alone = ([int(k) for k in x.split(",")] for x in sys.argv[4:6])
    names = sorted(torch.load(bank / f"grad_{mixed[0]:04d}.pt", map_location="cpu", weights_only=True)["step"])
    of = {("returns", k): solution(bank / f"grad_{k:04d}.pt", names) for k in alone}
    for path in sorted(p for d in folders for p in d.glob("ret_*.pt")):
        of["returns", int(path.stem[-4:])] = solution(path, names)
    of.update({("mixed", k): solution(bank / f"grad_{k:04d}.pt", names) for k in mixed})
    gradients = {key: g for key, (g, _) in of.items()}
    gradients.update({("drawn", k): of["mixed", k][0] - share * of["returns", k][0] for k in mixed})
    energy = {key: float(torch.dot(g, x)) for key, (g, x) in of.items()}

    print("the same round, thousands of Elo^2 a nat: the returns' gradient along the mixed step, the mixed gradient along the returns' step")
    for k in mixed:
        one, other = (2e-3 * ELO**2 * float(torch.dot(of[a, k][0], of[b, k][1])) for a, b in (("returns", "mixed"), ("mixed", "returns")))
        print(f"  round {k}: {one:.0f} against {other:.0f}, a share of {one / other:.2f}")
    print("what other rounds' gradients say along a step, Elo a root nat:")
    for along in ("returns", "mixed"):
        steps = [k for name, k in of if name == along]
        for who in ("returns", "drawn"):
            said = {(j, k): ELO * float(torch.dot(gradients[who, j], of[along, k][1])) / (energy[along, k] / 2) ** 0.5
                    for name, j in gradients if name == who for k in steps if j != k}
            parts = (("before", [v for (j, k), v in said.items() if j < k]), ("after", [v for (j, k), v in said.items() if j > k]))
            print(f"  {who} along the {along} steps: " + ", ".join(f"rounds {name} it {np.mean(v):.1f} +- {np.std(v, ddof=1) / len(v) ** 0.5:.1f} ({len(v)} pairs)"
                                                                  for name, v in parts), flush=True)


if __name__ == "__main__":
    main()
