"""What two halves of the games promise along each other's natural steps: python read_halves.py WHOLE.pt [HALVES.pt | --half0 HALF0.pt]
The lesson's own signal squared is each half's promise along the other's step times that half's own promise."""

import sys
import torch


def flat(d, names):
    return torch.cat([d[n].double().reshape(-1) for n in names])


def named(names, tensors):
    return tensors if isinstance(tensors, dict) else dict(zip(names, tensors))


whole = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
print(
    {
        k: (type(v).__name__, len(v) if hasattr(v, "__len__") else v)
        for k, v in whole.items()
        if k not in ("total", "step")
    }
)
names = list(whole["names"])
total, step = named(names, whole["total"]), named(names, whole["step"])
keys = [n for n in names if n in step and step[n] is not None]
print(
    "whole: own promise",
    347 * float(flat(total, keys) @ flat(step, keys)) / whole["natural"]["read"] ** 0.5,
    whole["natural"],
)
if sys.argv[2] == "--half0":
    zero = torch.load(sys.argv[3], map_location="cpu", weights_only=True)
    t0, s0 = named(names, zero["total"]), named(names, zero["step"])
    n, n0 = float(sys.argv[4]), float(sys.argv[5])
    g, g0 = flat(total, keys), flat(t0, keys)
    g1 = (n * g - n0 * g0) / (n - n0)
    d = flat(s0, keys)
    root = zero["natural"]["read"] ** 0.5
    own, cross = 347 * float(g0 @ d) / root, 347 * float(g1 @ d) / root
    print(
        f"half 0's step: own promise {own:.1f}, the other half's along it {cross:.1f} Elo a root nat; signal squared {own * cross:.0f}"
    )
else:
    halves = torch.load(sys.argv[2], map_location="cpu", weights_only=True)
    for h in (0, 1):
        mine, other = halves[h], halves[1 - h]
        d = flat(named(names, mine["step"]), keys)
        root = mine["natural"]["read"] ** 0.5
        own, cross = (347 * float(flat(named(names, x["total"]), keys) @ d) / root for x in (mine, other))
        print(
            f"half {h} ({mine['sides']} sides): own promise {own:.1f}, the other half's along it {cross:.1f} Elo a root nat; signal squared {own * cross:.0f};",
            {k: v for k, v in mine["natural"].items() if k in ("kl", "read", "slope", "seconds")},
        )
