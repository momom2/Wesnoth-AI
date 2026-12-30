"""What the rounds of a line read of each other's steps, in Elo a root nat: 0 when the steps have the best length (README.md).

    pairs.py BANK FIRST LAST [CACHE.npz] [--without ROUND ...] [--blocks A-B ...]        BANK: the line's grad_NNNN.pt, each with the step it took

A reader counts by one over the square of its gradient's size in the policy's metric. --blocks reads the steps of each stretch of rounds by the
gradients of each: the steps of later rounds by earlier ones tell the slope that is left with the readers' own price only.
"""
import argparse
from pathlib import Path

import numpy as np
import psutil
import torch

ELO = 347.0                                     # Elo a unit of a game's result, near an even game


def products(bank: Path, rounds):
    """([reader, step] products in Elo, the steps' KL, the gradients' sizes)"""
    slopes, steps, kl, size = [], [], [], []
    for k in rounds:
        d = torch.load(bank / f"grad_{k:04d}.pt", map_location="cpu", weights_only=True)
        names = [n for n in d["names"] if n in d["step"]]                          # the policy's parameters
        slopes.append(torch.cat([d["total"][n].flatten().float() for n in names]))
        steps.append(torch.cat([d["step"][n].flatten().float() for n in names]))
        kl.append(d["natural"]["read"])
        size.append(d["natural"]["slope"])
    return ELO * np.array([[float(torch.dot(g, x)) for x in steps] for g in slopes]), np.array(kl), np.array(size)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bank", type=Path)
    ap.add_argument("first", type=int)
    ap.add_argument("last", type=int)
    ap.add_argument("cache", type=Path, nargs="?")
    ap.add_argument("--without", type=int, nargs="*", default=[])
    ap.add_argument("--blocks", nargs="*", default=[], metavar="FIRST-LAST")
    args = ap.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(3)
    rounds = np.arange(args.first, args.last + 1)
    if args.cache is not None and args.cache.is_file():
        z = np.load(args.cache)
        T, kl, size = z["T"], z["kl"], z["size"]
        assert list(z["ks"]) == list(rounds), "the cache holds other rounds"
    else:
        T, kl, size = products(args.bank, rounds)
        if args.cache is not None:
            np.savez(args.cache, ks=rounds, T=T, kl=kl, size=size)
    keep = ~np.isin(rounds, args.without)
    rounds, T, kl, size = rounds[keep], T[np.ix_(keep, keep)], kl[keep], size[keep]
    A, n = T / np.sqrt(kl), len(rounds)
    off = ~np.eye(n, dtype=bool)
    W = np.where(off, kl[:, None] / size[:, None] ** 2, 0.0)                         # the size at one length for all
    print("each step by the other rounds:", " ".join(f"{k}:{x:.0f}" for k, x in zip(rounds, (W * A).sum(0) / W.sum(0))))
    print("the scatter of a step's readers:", " ".join(f"{A[off[:, k], k].std():.0f}" for k in range(n)))
    rng, again, turned = np.random.default_rng(0), [], []
    for _ in range(4000):
        c = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)          # rounds drawn again, as readers and as steps
        w = W * c[:, None] * c
        again.append((w * A).sum() / w.sum())
        s = rng.choice([-1.0, 1.0], n)                                             # their signs turned at random: no signal
        turned.append((W * A * s[:, None] * s).sum() / W.sum())
    lag = np.subtract.outer(np.arange(n), np.arange(n))
    later, earlier = (float((W * A)[m].sum() / W[m].sum()) for m in (lag > 0, lag < 0))
    print(f"{args.bank.name}, {n} rounds of {rounds[0]} to {rounds[-1]}, KL {kl.mean():.4f}: the pairs read {(W * A).sum() / W.sum():.1f} ± {np.std(again):.1f} "
          f"(rounds drawn again; {np.std(turned):.1f} with their signs turned at random); by later rounds {later:.1f}, by earlier {earlier:.1f}; "
          f"a round's own step {np.diag(A).mean():.0f}")
    stretches = {b: (rounds >= int(b.split("-")[0])) & (rounds <= int(b.split("-")[1])) for b in args.blocks}
    for of, steps in stretches.items():
        for by, readers in stretches.items():
            one, got = W * readers[:, None] * steps, []
            for _ in range(4000):
                c = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
                w = one * c[:, None] * c
                got.append((w * A).sum() / max(w.sum(), 1e-30))
            print(f"  the steps of {of} read by {by}: {(one * A).sum() / one.sum():.1f} ± {np.std(got):.1f}")


if __name__ == "__main__":
    main()
