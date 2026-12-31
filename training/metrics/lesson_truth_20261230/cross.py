"""What each lesson promises along each other's step, in Elo a root nat, and the steps' cosines.

    python cross.py NAME=grad.pt NAME=grad.pt ...

Each file is a pass's (tools/pg_game_pass.py): its gradient `total` and the natural step `step` that it asked for, of the KL
`natural.read` a decision. A row is a step, its entries what each gradient promises along it. Along its own step a gradient
promises its noise too; what another pass over other games promises there is the part that the two have in common.
"""
import sys

import torch


def main() -> None:
    specs = dict(a.split("=", 1) for a in sys.argv[1:])
    total, step, kl = {}, {}, {}
    for name, path in specs.items():
        g = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        keys = sorted(g["step"])
        total[name] = torch.cat([g["total"][k].double().reshape(-1) for k in keys])
        step[name] = torch.cat([g["step"][k].double().reshape(-1) for k in keys])
        kl[name] = float(g["natural"]["read"])
    for a, d in step.items():
        along = "; ".join(f"{b} {float(t @ d) * 347 / kl[a] ** 0.5:+.0f}" for b, t in total.items())
        near = "; ".join(f"{b} {float(d @ e / d.norm() / e.norm()):+.2f}" for b, e in step.items() if b != a)
        print(f"{a:12s} (KL {kl[a]:.4f}) promised along it by {along} | cosine of the steps with {near}", flush=True)


if __name__ == "__main__":
    main()
