"""What the trunk would learn from weights of its own for each kind of row, by what a line's rounds agree on (docs/weights_by_kind_prereg_20261230.md).

    by_kind.py FOLDER FIRST LAST            FOLDER: parts_round_NNNN.pt, a pass's trunk gradient told apart (exp/weights-by-kind); some 20 minutes
    by_kind.py --simulate                   the same reading on made-up lines whose answer is known (simulated.txt)

Every weight matrix's gradient, whole or a part (by kind of row, by faction, by stretch of the game), is scaled to its own noise by its two sides over the rounds (the step's metric, damped by 0.1).
Then the products of two different rounds are signal, a round's with itself signal and noise, and a round's step gains as signal squared
over noise. A vector for each hex of each map, or for each type of row, added before the layers or after them, is read in the same units: it adds its
signal and its noise to theirs.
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
        each = " ".join("{:.0f}/{:.0f}".format(*signal_noise(P, once)) for P in parts) if len(parts) < 8 else f"{len(parts)} of them"
        print(f"{name:62s} signal {sum(signal_noise(P, once)[0] for P in parts):9.0f} ± {np.std(turned):6.0f} | to the whole's: signal {s:5.2f}, noise {t:5.2f}, "
              f"gain a game {w:5.2f} (rounds drawn again: 5, 16, 84% {' '.join(f'{np.percentile(drawn[:, 2], q):.2f}' for q in (5, 16, 84))}) | parts {each}", flush=True)


FORMS = {"whole": lambda f, s, k: 0,                                      # the cells (faction, stretch, kind) that share weights
         "by kind of row": lambda f, s, k: k, "by faction": lambda f, s, k: f, "by kind and faction": lambda f, s, k: (f, k),
         "hexes, units, the rest": lambda f, s, k: {1: 1, 2: 1}.get(k, k), "by stretch of the game": lambda f, s, k: s,
         "by faction and stretch": lambda f, s, k: (f, s)}
OF_ONE_WEIGHT = ("whole", "by kind of row", "by faction")                # printed for each of the four weights of a layer too


def vectors(files):
    """{form: the products of each table of vectors [hexes or types, width]}."""
    span, done = 64, {}
    boards = sorted({tuple(b) for f in files for b in f["boards"][1:]})                      # the first is the types of rows
    tables = {"hexes' vectors by map": sorted({b[:1] for b in boards}), "hexes' vectors by map and side": boards,
              "types' vectors": [tuple(files[0]["boards"][0])]}
    for end, where in enumerate(("before the layers", "after them")):
        kept = [f["places"][end].float() * (f["place_scales"][end] / f["game_sides"]) for f in files]
        for form, keys in tables.items():
            for key in keys:                                             # (map,) or (map, side)
                X = torch.zeros(len(files), span ** 2, kept[0].shape[1])
                for x, f, v in zip(X, files, kept):
                    board, hex_ = f["place_codes"] // span ** 2, f["place_codes"] % span ** 2
                    for b, of in enumerate(f["boards"]):
                        if tuple(of)[:len(key)] == key:
                            x.index_add_(0, hex_[board == b], v[board == b])
                done.setdefault(f"{form} {where}", []).append(products(X[:, X.abs().amax((0, 2)) > 0]))
    return done


def read(folder: Path, first: int, last: int) -> None:
    kept = [folder / f"parts_round_{k:04d}.pt" for k in range(first, last + 1)]
    print("not there:", ", ".join(p.name for p in kept if not p.exists()) or "none")          # a pass that took up a save writes none
    files = [torch.load(p, map_location="cpu", weights_only=True, mmap=True) for p in kept if p.exists()]
    cells = sorted({c for f in files for c in f["parts"]})
    print(f"{len(files)} rounds, {first} to {last}; kinds {files[0]['kinds']}, stretches from turn {[s + 1 for s in files[0]['stretches']]}, "
          f"factions {sorted({c[0] for c in cells})}", flush=True)
    names, sums = list(files[0]["parts"][cells[0]]), {}
    for n in names:
        of = {c: torch.stack([f["parts"][c][n].float() * (f["scales"][c][n] / f["game_sides"]) if n in f["parts"].get(c, ()) else
                              torch.zeros(files[0]["parts"][cells[0]][n].shape) for f in files]) for c in cells}
        for form, share in FORMS.items():
            by = {}
            for c in cells:
                by.setdefault(share(*c), []).append(c)
            for i, group in enumerate(by.values()):
                P = products(sum(of[c] for c in group))
                for weight in ("", n.split(".", 4)[-1]) if form in OF_ONE_WEIGHT else ("",):
                    parts = sums.setdefault(weight, {}).setdefault(form, [0.0] * len(by))
                    parts[i] = parts[i] + P
    whole = sums[""]["whole"]
    added = vectors(files)
    for of, parts in added.items():
        sums[""][f"{of}, alone"] = parts
        sums[""][f"shared, and {of}"] = whole + parts
    sums[""]["shared, and hexes' (by map) and types' vectors after the layers"] = whole + added["hexes' vectors by map after them"] + added["types' vectors after them"]
    for weight, forms in sums.items():
        print(weight or "all of the layers' weight matrices")
        reading(forms, draws=400 if weight else 2000)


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
