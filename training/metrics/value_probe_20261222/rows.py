"""What a network's rows hold of who is winning, from the rows value_probe.py kept. The target is the estimate the
players logged; every figure is read on game-sides its fit has not seen, 8 parts of the game-sides in turn, and is
the mean over DRAWS ways of parting them, each read by itself.

- A line (a ridge) from each row to the players' estimate, alone and fitted to what the network's own estimate
  misses of it.
- The same line by the number of game-sides it learns from: the same ones read each time, each size holding the
  one before.
- The network's own estimates averaged over its past ones: six weights, fitted on the other game-sides.

    python rows.py OUT [OUT ...]        folders of value_probe.py
    python rows.py --pair OUT OUT       the line from each row in two networks, on the game-sides both have read,
                                        parted the same way, and their difference with its error
"""

import ctypes
import glob
import sys

import numpy as np

D = "C:/Users/momom2/wesnoth_runs/value_probe_20261222/"
KEYS = ("global", "unit", "hex", "end_turn", "memory")
DRAWS, PARTS = 4, 8
PENALTY = 0.01                                   # in units of the mean eigenvalue; 0.003 to 0.03 read alike
SIZES = (12, 24, 36, 48, 64, 80, 96)              # game-sides to learn from; those a network has too few for are left out
DECAYS = (0.5, 0.8, 0.9, 0.95, 0.98)


def load(name, only=None):
    """The rows, the estimates and the result by decision, and each decision's game-side: those of the folder, or the
    ones named in `only`, in that order."""
    held = {}
    for f in sorted(glob.glob(D + name + "/group_*.npz")):
        d = np.load(f)
        rows = {k: np.nan_to_num(d[k].astype(np.float32)) for k in KEYS}
        for i, side in enumerate(d["names"]):
            at = d["side"] == i
            held[str(side)] = {k: r[at] for k, r in rows.items()}, d["meta"][at][:, :3].astype(np.float64)
    sides = [held[g] for g in (held if only is None else only)]
    S = np.repeat(np.arange(len(sides)), [len(m) for _, m in sides])
    return {k: np.concatenate([x[k] for x, _ in sides]) for k in KEYS}, np.concatenate([m for _, m in sides]), S, len(sides)


def names_of(name):
    return [str(side) for f in sorted(glob.glob(D + name + "/group_*.npz")) for side in np.load(f)["names"]]


class Lines:
    """Ridge lines from one row to several targets [N, q], any set of game-sides fitted from its sums."""

    def __init__(self, A, Y, S, n):
        self.A = ((A - A.mean(0)) / (A.std(0) + 1e-6)).astype(np.float32)
        self.at = [np.where(S == i)[0] for i in range(n)]
        self.sums = [(self.A[q].T @ self.A[q], self.A[q].T @ Y[q], self.A[q].sum(0), Y[q].sum(0), len(q))
                     for q in self.at]

    def read(self, fitted, sides, out):
        """The lines fitted on the game-sides `fitted`, written into `out` at the decisions of `sides`."""
        G, b, a, y, c = (sum(self.sums[i][j] for i in fitted) for j in range(5))
        a, y = a.astype(np.float64) / c, y / c
        w, V = np.linalg.eigh(G / c - np.outer(a, a))
        w = np.clip(w, 0, None)
        line = V @ ((V.T @ (b / c - np.outer(a, y))) / (w + PENALTY * w.mean())[:, None])
        for i in sides:
            out[self.at[i]] += (self.A[self.at[i]] - a) @ line + y


def explained(p, y):
    return 1 - ((p - y) ** 2).mean() / y.var()


def over_sides(f, S, n, draws=600):
    """The standard error of f(decisions) over the game-sides drawn again."""
    rng, at = np.random.default_rng(0), [np.where(S == i)[0] for i in range(n)]
    return np.std([f(np.concatenate([at[i] for i in rng.integers(0, n, n)])) for _ in range(draws)])


def averaged(v, y, at):
    """The estimate averaged over its past: at each decision a weighted sum of the present one and of running
    averages at DECAYS, the weights fitted on the other game-sides."""
    F = np.ones((len(v), len(DECAYS) + 2))
    F[:, 0] = v
    for j, d in enumerate(DECAYS):
        for q in at:
            s = c = 0.0
            for t in q:
                s, c = d * s + v[t], d * c + 1
                F[t, j + 1] = s / c
    G, b = np.stack([F[q].T @ F[q] for q in at]), np.stack([F[q].T @ y[q] for q in at])
    small = 1e-3 * len(v) * np.diag([1.0] * (len(DECAYS) + 1) + [0.0])
    out = np.zeros(len(v))
    for i, q in enumerate(at):
        out[q] = F[q] @ np.linalg.solve(G.sum(0) - G[i] + small, b.sum(0) - b[i])
    return out


def pair(first, second):
    shared = [g for g in names_of(first) if g in set(names_of(second))]
    read = {first: {}, second: {}}
    for name in read:
        X, M, S, n = load(name, shared)
        v, y, _ = M.T
        read[name]["its own estimate"] = [v]
        for k in KEYS:
            lines, rng = Lines(X[k], np.stack([y, y - v], 1), S, n), np.random.default_rng(3)
            got = np.zeros((DRAWS, len(y), 2))
            for one in got:
                order = rng.permutation(n)
                for part in np.array_split(order, PARTS):
                    lines.read(np.setdiff1d(order, part), part, one)
            read[name][f"{k}, the line alone"], read[name][f"{k}, with its own"] = got[:, :, 0], v + got[:, :, 1]
    print(f"{n} game-sides, {len(y)} decisions both have read; share of the players' estimate explained")
    for what in read[first]:
        a, b = (lambda q, e=read[k][what]: np.mean([explained(one[q], y[q]) for one in e]) for k in (first, second))
        every = np.arange(len(y))
        apart = over_sides(lambda q: a(q) - b(q), S, n, 300)
        print(f"  {what:24s} {first} {a(every):.3f}, {second} {b(every):.3f}: {a(every) - b(every):+.3f} +- {apart:.3f}",
              flush=True)


def main():
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    if sys.argv[1] == "--pair":
        return pair(*sys.argv[2:])
    for name in sys.argv[1:]:
        X, M, S, n = load(name)
        v, y, z = M.T
        at = [np.where(S == i)[0] for i in range(n)]
        jumps = {k: np.concatenate([np.abs(np.diff(e[q])) > 0.3 for q in at]).mean() for k, e in (("own", v), ("players'", y))}
        print(f"{name}: {n} game-sides, {len(y)} decisions; error of its own estimate {((v - z) ** 2).mean():.3f}, of the"
              f" players' {((y - z) ** 2).mean():.3f}; its own explains {explained(v, y):.3f} of the players'"
              f"\n  moves by more than 0.3 from one decision to the next: its own at {jumps['own']:.1%}, the players' at"
              f" {jumps['players' + chr(39)]:.1%}")
        past = averaged(v, y, at)
        d = over_sides(lambda q: ((past[q] - z[q]) ** 2).mean() - ((v[q] - z[q]) ** 2).mean(), S, n)
        print(f"  averaged over its past ones: explains {explained(past, y):.3f}, error {((past - z) ** 2).mean():.3f}"
              f" ({((past - z) ** 2).mean() - ((v - z) ** 2).mean():+.3f} +- {d:.3f})", flush=True)
        targets = np.stack([y, y - v], 1)
        sizes = [size for size in SIZES if size <= n - -(-n // PARTS)]
        for k in KEYS:
            lines, rng = Lines(X[k], targets, S, n), np.random.default_rng(3)
            got, curve = np.zeros((DRAWS, len(y), 2)), {size: np.zeros((DRAWS, len(y), 2)) for size in sizes}
            for draw in range(DRAWS):
                order = rng.permutation(n)
                for part in np.array_split(order, PARTS):
                    rest = rng.permutation(np.setdiff1d(order, part))
                    lines.read(rest, part, got[draw])
                    if k in ("global", "unit"):
                        for size in sizes:
                            lines.read(rest[:size], part, curve[size][draw])
            alone, both = got[:, :, 0], v + got[:, :, 1]

            def mean(f, e, q=slice(None)):
                return np.mean([f(one[q], y[q]) for one in e])

            more = over_sides(lambda q: mean(explained, both, q) - explained(v[q], y[q]), S, n)
            print(f"  {k:9s} the line alone explains {mean(explained, alone):.3f}, error"
                  f" {np.mean((alone - z) ** 2):.3f}; of the miss it recovers"
                  f" {np.mean([explained(one, y - v) for one in got[:, :, 1]]):+.3f}; added to its own estimate"
                  f" {mean(explained, both):.3f} ({mean(explained, both) - explained(v, y):+.3f} +- {more:.3f})")
            if k in ("global", "unit"):
                print("            by the game-sides it learns from, alone: " + ", ".join(
                    f"{size}: {mean(explained, c[:, :, 0]):.3f}" for size, c in curve.items()) + "; added to its own: "
                    + ", ".join(f"{size}: {mean(explained, v + c[:, :, 1]):.3f}" for size, c in curve.items()))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
