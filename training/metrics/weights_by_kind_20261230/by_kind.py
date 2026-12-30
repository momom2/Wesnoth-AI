"""What the trunk would learn from weights of its own for each kind of row, by what a line's rounds agree on (docs/weights_by_kind_prereg_20261230.md).

    by_kind.py FOLDER FIRST LAST            FOLDER: parts_round_NNNN.pt, a pass's trunk gradient told apart (exp/weights-by-kind)
    by_kind.py --simulate                   the same reading on made-up lines whose answer is known (simulated.txt)

Every weight matrix's gradient, whole or a part, is scaled to its own noise by its two sides over the rounds (the step's metric, damped by 0.1).
Then the products of two different rounds are signal, a round's with itself signal and noise, and a round's step gains as signal squared
over noise.
"""
import sys
from pathlib import Path

import numpy as np
import psutil
import torch

DAMPING = 0.1


def scaled(X: torch.Tensor) -> torch.Tensor:
    """[rounds, out, in] in units of its noise."""
    out, in_ = torch.einsum("kij,klj->il", X, X) / len(X), torch.einsum("kij,kil->jl", X, X) / len(X)
    size = float((X ** 2).sum() / len(X))
    for i, c in enumerate((out, in_)):
        e, V = torch.linalg.eigh(c.double())
        root = ((V * (e.clamp_min(0) + DAMPING * e.mean()).pow(-0.5)) @ V.T).float()
        X = root @ X if i == 0 else X @ root
    return size ** 0.5 * X


def products(X: torch.Tensor) -> np.ndarray:
    W = scaled(X).reshape(len(X), -1)
    return (W @ W.T).double().numpy()


def signal_noise(P: np.ndarray, c: np.ndarray):
    """The mean product of two different rounds and of a round with itself, round k counted c[k] times."""
    w = np.outer(c, c)
    np.fill_diagonal(w, 0)
    return (w * P).sum() / w.sum(), (c * np.diag(P)).sum() / c.sum()


def reading(named, draws: int = 2000):
    """`named`: {name: [the products of each part]}, "whole" among them. Prints each one's signal and noise beside the whole's."""
    rng, rounds = np.random.default_rng(0), len(next(iter(named.values()))[0])

    def worth(parts, c):
        s, t = np.sum([signal_noise(P, c) for P in parts], axis=0)
        s0, t0 = signal_noise(named["whole"][0], c)
        return s / s0, t / t0, (s / s0) ** 2 * t0 / t

    once, again = np.ones(rounds), [np.bincount(rng.integers(0, rounds, rounds), minlength=rounds).astype(float) for _ in range(draws)]
    for name, parts in named.items():
        drawn = np.array([worth(parts, c) for c in again])
        s, t, w = worth(parts, once)
        turned = []
        for _ in range(400):                                             # the rounds' signs turned at random: no signal at all
            x = rng.choice([-1.0, 1.0], rounds)
            turned.append(sum(signal_noise(P * np.outer(x, x), once)[0] for P in parts))
        each = " ".join("{:.0f}/{:.0f}".format(*signal_noise(P, once)) for P in parts)
        print(f"{name:34s} signal {sum(signal_noise(P, once)[0] for P in parts):9.0f} ± {np.std(turned):6.0f} | to the whole's: signal {s:5.2f}, noise {t:5.2f}, "
              f"gain a game {w:5.2f} (rounds drawn again: 16 to 84% {np.percentile(drawn[:, 2], 16):.2f} to {np.percentile(drawn[:, 2], 84):.2f}) | parts {each}")


def groupings(kinds, stretches):
    every = [(s, k) for s in range(stretches) for k in range(kinds)]
    pick = {"whole": [every], "by kind of row": [[x for x in every if x[1] == k] for k in range(kinds)],
            "hexes, units, the rest": [[x for x in every if x[1] in g] for g in ((0,), (1, 2), (3,))],
            "hexes, all others": [[x for x in every if x[1] in g] for g in ((0,), (1, 2, 3))],
            "own units, all others": [[x for x in every if x[1] in g] for g in ((1,), (0, 2, 3))],
            "by stretch of the game": [[x for x in every if x[0] == s] for s in range(stretches)]}
    return {name: g for name, g in pick.items() if len(g) <= max(kinds, stretches)}


def read(folder: Path, first: int, last: int) -> None:
    kept = [folder / f"parts_round_{k:04d}.pt" for k in range(first, last + 1)]
    print("not there:", ", ".join(p.name for p in kept if not p.exists()) or "none")          # a pass that took up a save writes none
    files = [torch.load(p, map_location="cpu", weights_only=True) for p in kept if p.exists()]
    kinds, stretches = len(files[0]["kinds"]), len(files[0]["stretches"]) + 1
    print(f"{len(files)} rounds, {first} to {last}; kinds {files[0]['kinds']}, stretches from turn {[s + 1 for s in files[0]['stretches']]}")
    names, groups = list(next(iter(files[0]["parts"].values()))), groupings(kinds, stretches)
    sums = {name: [0.0] * len(g) for name, g in groups.items()}
    by_weight = {}
    for n in names:
        def part(cells):
            return torch.stack([sum(f["parts"][c][n].float() * f["scales"][c][n] for c in cells if c in f["parts"]) for f in files])
        for name, g in groups.items():
            for i, cells in enumerate(g):
                P = products(part(cells))
                sums[name][i] = sums[name][i] + P
                if name in ("whole", "by kind of row"):
                    key = (name, n.split(".", 4)[-1])
                    by_weight.setdefault(key, [0.0] * len(g))
                    by_weight[key][i] = by_weight[key][i] + P
    reading(sums)
    for w in dict.fromkeys(k[1] for k in by_weight):
        print(w)
        reading({"whole": by_weight[("whole", w)], "by kind of row": by_weight[("by kind of row", w)]}, draws=400)


def simulate(sets: int = 24) -> None:
    """The same reading on `sets` made-up lines each: the kinds' signals are one and the same, or have nothing in common; their rows
    fill the same directions, or parts that do not meet. The whole's signal is 8 errors above 0 after 32 rounds, as the line's is."""
    rng, size = torch.Generator().manual_seed(1), 96
    for kinds in (2, 4):
        strength = 0.05 * (2 / kinds) ** 0.5
        for rounds in (16, 32, 64):
            for name, alike, apart in (("alike, in the same directions", True, False), ("of their own, in the same directions", False, False),
                                       ("of their own, in parts that do not meet", False, True)):
                got = []
                for _ in range(sets):
                    common, parts = torch.randn(size, size, generator=rng), []
                    for k in range(kinds):
                        signal = common if alike else torch.randn(size, size, generator=rng)
                        X = strength * signal + torch.randn(rounds, size, size, generator=rng)
                        if apart:
                            X[:, :, :k * size // kinds] = 0
                            X[:, :, (k + 1) * size // kinds:] = 0
                        parts.append(X)
                    once = np.ones(rounds)
                    whole, split = signal_noise(products(sum(parts)), once), np.sum([signal_noise(products(p), once) for p in parts], axis=0)
                    got.append((split[0] / whole[0], split[1] / whole[1], (split[0] / whole[0]) ** 2 * whole[1] / split[1]))
                s, n, w = np.array(got).T
                print(f"{kinds} kinds, {rounds} rounds, signals {name:40s} to the whole's: signal {np.median(s):5.2f}, noise {np.median(n):5.2f}, gain a game "
                      f"{np.median(w):5.2f} (16 to 84% of the lines {np.percentile(w, 16):.2f} to {np.percentile(w, 84):.2f})", flush=True)


if __name__ == "__main__":
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(3)
    simulate() if sys.argv[1] == "--simulate" else read(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
