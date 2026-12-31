"""The natural step's solver on a made-up curvature that has the real one's noise.

    python solver_noise.py [SEED] [TRIALS]

In the preconditioner's own axes the metric is the identity, the curvature F = diag(1 / i^alpha), the
gradient b = F^(1/2) z, and a product F d is read on n samples phi ~ N(0, F): the mean of phi phi'd. For
each way of solving, over TRIALS worlds: the solution's true promise b'x / sqrt(x'Fx) over that of the
first direction b, and the true x'Fx over the one that the way's own readings claim.
"""

import sys

import numpy as np

FLOOR = 1e-3  # as wesnoth_ai/fisher_solve.py


def solved(table, told):
    """x of table x = told, over the scaled table's directions above FLOOR"""
    s = np.sqrt(np.maximum(np.diag(table), 1e-300))
    v, u = np.linalg.eigh((table + table.T) / 2 / s[:, None] / s)
    kept = v > FLOOR
    return (u[:, kept] @ ((u[:, kept].T @ (np.asarray(told) / s)) / v[kept])) / s


class World:
    def __init__(self, rng, alpha, size=8000):
        self.rng = rng
        self.curve = np.arange(1, size + 1.0) ** -alpha
        self.b = np.sqrt(self.curve) * rng.standard_normal(size)

    def product(self, d, n):
        if not n:
            return self.curve * d
        phi = self.rng.standard_normal((n, len(d)), dtype=np.float32) * np.sqrt(self.curve).astype(np.float32)
        return (phi.T @ (phi @ d.astype(np.float32))).astype(float) / n

    def promise(self, x):
        return float(self.b @ x) / np.sqrt(float(x @ (self.curve * x)))


def by_products(world, count, n, unbiased=False):
    """the solver in use: each direction is what the solution so far leaves of the gradient, put square to the earlier ones. `unbiased`: the table holds only readings of an earlier direction by a later product"""
    ds, ws, told, coef, table = [], [], [], [], None
    for _ in range(count):
        d = world.b - sum((c * w for c, w in zip(coef, ws)), np.zeros_like(world.b))
        if ds:
            d = d - sum(c * e for c, e in zip(solved(table, [w @ d for w in ws]), ds))
        ds.append(d)
        ws.append(world.product(d, n))
        told.append(d @ world.b)
        full = np.array([[e @ w for w in ws] for e in ds])
        table = np.triu(full) + np.triu(full, 1).T if unbiased else (full + full.T) / 2
        coef = solved(table, told)
    x = sum(c * d for c, d in zip(coef, ds))
    return x, float(x @ (world.curve * x)) / float(np.dot(coef, told))


def by_steps(world, count, n, rate):
    """steps along what is left of the gradient, a fresh reading each; the mean of the last half"""
    first = float(world.b @ world.product(world.b, n)) / float(world.b @ world.b)
    x, kept = world.b * rate / first, []
    for i in range(1, count):
        x = x + (world.b - world.product(x, n)) * rate / first
        if i >= count // 2:
            kept.append(x)
    return np.mean(kept, 0), float("nan")


def main():
    seed, trials = (int(sys.argv[i]) if len(sys.argv) > i else x for i, x in ((1, 0), (2, 24)))
    rng = np.random.default_rng(seed)
    for alpha in (1.0, 1.2):
        for n in (12, 48, 192):
            ways = {
                "ten products": lambda w: by_products(w, 10, n),
                "ten, unbiased readings alone": lambda w: by_products(w, 10, n, True),
                "ten steps of 0.2": lambda w: by_steps(w, 10, n, 0.2),
                "ten exact products": lambda w: by_products(w, 10, 0),
            }
            got = {name: [] for name in ways}
            for _ in range(trials):
                world = World(rng, alpha)
                one = world.promise(world.b)
                for name, way in ways.items():
                    x, claim = way(world)
                    got[name].append((world.promise(x) / one, claim))
            print(f"alpha {alpha}, {n} samples a product")
            for name, g in got.items():
                g = np.array(g)
                print(
                    f"   {name:30s} promise {g[:, 0].mean():.2f} ± {g[:, 0].std() / trials**0.5:.2f}, true x'Fx over the claim {np.median(g[:, 1]):.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
