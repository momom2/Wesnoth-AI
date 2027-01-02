"""Which of two lessons still holds: what other rounds' games say along the steps that each lesson alone would make.

    python lessons_apart.py BANK RETURNS SHARE MIXED[,MIXED...] ALONE[,ALONE...]

BANK holds a line's kept gradients (grad_KKKK.pt). Rounds MIXED learned from the judge's word on the drawn moves and SHARE
times the returns; RETURNS holds the returns' own gradients of those rounds (returns_rounds.py, a folder or several joined
by a comma). Rounds ALONE learned from the returns alone, so the bank's gradients are the returns'. A step divided by its
length is the solution x = F^-1 g that it came from, so the drawn moves' part is the mixed less SHARE times the returns'.
Every number is in Elo a root nat, read on a round that did not make the step.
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
    lessons = {("returns", k): solution(bank / f"grad_{k:04d}.pt", names) for k in alone}
    for path in sorted(p for d in folders for p in d.glob("ret_*.pt")):
        lessons["returns", int(path.stem[-4:])] = solution(path, names)
    for k in mixed:
        whole, own = solution(bank / f"grad_{k:04d}.pt", names), lessons["returns", k]
        lessons["drawn", k] = tuple(w - share * r for w, r in zip(whole, own))
    energy = {key: float(torch.dot(g, x)) for key, (g, x) in lessons.items()}
    for along in ("drawn", "returns"):
        steps = [k for name, k in lessons if name == along]
        print(f"along the steps of {along}, rounds {steps}:")
        print("  its own games:", [round(ELO * (2 * energy[along, k]) ** 0.5) for k in steps])
        for who in ("returns", "drawn"):
            said = {(j, k): ELO * float(torch.dot(lessons[who, j][0], lessons[along, k][1])) / (energy[along, k] / 2) ** 0.5
                    for name, j in lessons if name == who for k in steps if j != k}
            for name, of in (("all others", list(said.values())), ("before it", [v for (j, k), v in said.items() if j < k]),
                             ("after it", [v for (j, k), v in said.items() if j > k])):
                print(f"  {who} of rounds {name}: {np.mean(of):.0f} +- {np.std(of, ddof=1) / len(of) ** 0.5:.0f} ({len(of)} pairs)", flush=True)


if __name__ == "__main__":
    main()
