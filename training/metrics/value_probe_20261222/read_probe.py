"""Reads value_probe.py's groups: how well the result, and the players' estimate of it, can be read from each of
the network's own rows by a ridge refit on other game-sides, beside the network's own head and a plain count."""

import sys
import glob
import numpy as np

D = "C:/Users/momom2/wesnoth_runs/value_probe_20261222/"
KEYS = ("global", "unit", "hex", "end_turn", "memory")


def load(names):
    X = {k: [] for k in KEYS}
    M = []
    S = []
    n = 0
    for name in names:
        for f in sorted(glob.glob(D + name + "/group_*.npz")):
            z = np.load(f)
            for k in KEYS:
                X[k].append(z[k].astype(np.float32))
            M.append(z["meta"])
            S.append(z["side"].astype(int) + n)
            n += int(z["side"].max()) + 1
    return {k: np.concatenate(v) for k, v in X.items()}, np.concatenate(M), np.concatenate(S), n


def ridge(A, y, w, lams):
    m = (w[:, None] * A).sum(0) / w.sum()
    s = np.sqrt((w[:, None] * (A - m) ** 2).sum(0) / w.sum()) + 1e-6
    B = ((A - m) / s).astype(np.float64)
    ym = (w * y).sum() / w.sum()
    G = (B * w[:, None]).T @ B
    b = (B * w[:, None]).T @ (y - ym)
    e, V = np.linalg.eigh(G)
    c = V.T @ b
    return [(m, s, V @ (c / (e + lam * w.sum())), ym) for lam in lams]


use = lambda h, A: ((A - h[0]) / h[1]) @ h[2] + h[3]
LAMS = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]


def refit(A, y, S, folds, w):
    """Out-of-fold predictions; the ridge's weight chosen inside each training part."""
    out = np.zeros(len(y))
    for f in range(folds.max() + 1):
        te = folds[S] == f
        inner = folds[S] == (f + 1) % (folds.max() + 1)
        tr = ~te & ~inner
        errs = [((use(h, A[inner]) - y[inner]) ** 2).mean() for h in ridge(A[tr], y[tr], w[tr], LAMS)]
        out[te] = use(ridge(A[~te], y[~te], w[~te], [LAMS[int(np.argmin(errs))]])[0], A[te])
    return out


def main():
    names = sys.argv[1].split(",")
    X, M, S, n = load(names)
    v, tv, z, lp, tlp, mat, U, R, H, t, L, sh = M.T
    rng = np.random.default_rng(1)
    perm = rng.permutation(n)
    folds = np.empty(n, int)
    folds[perm] = np.arange(n) % 8
    w = np.ones(len(z))
    print(f"{names}: {n} game-sides, {len(z)} decisions; KL {np.mean(tlp - lp):.3f}; mean result {z.mean():+.3f}")
    cnt = np.bincount(S, minlength=n).astype(float)
    boots = [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(400)]

    def mean_se(x):
        s = np.bincount(S, weights=x, minlength=n)
        return x.mean(), np.std([(b * s).sum() / (b * cnt).sum() for b in boots])

    base = (tv - z) ** 2

    def line(label, p):
        e, se = mean_se((p - z) ** 2)
        d, dse = mean_se((p - z) ** 2 - base)
        r2 = 1 - ((p - tv) ** 2).mean() / tv.var()
        c = np.corrcoef(p, tv)[0, 1]
        print(
            f"{label:58s} error {e:.3f} ({se:.3f})  over the players' {d:+.3f} ({dse:.3f})  explains {100 * r2:5.1f}% of their estimate, corr {c:.3f}"
        )

    line("the players' own estimate", tv)
    line("nothing (0)", np.zeros(len(z)))
    line("the network's own win estimate", v)
    line("  the same, rescaled on other games to the result", refit(v[:, None], z, S, folds, w))
    line("  the same, rescaled to the players' estimate", refit(v[:, None], tv, S, folds, w))
    if np.isfinite(mat).all():
        C = np.stack([mat, mat * t / 100, np.tanh(mat / 50), np.tanh(mat / 150), t, U, mat * np.abs(mat) / 100], 1)
        line("a count of material in sight, fitted to the result", refit(C, z, S, folds, w))
        line("a count of material in sight, fitted to their estimate", refit(C, tv, S, folds, w))
    P = {}
    for k in KEYS:
        P[k] = refit(X[k], tv, S, folds, w)
        line(f"refit on the {k} row(s), to the players' estimate", P[k])
    line("refit on the global row, to the result", refit(X["global"], z, S, folds, w))
    A = np.concatenate([X[k] for k in ("global", "unit", "hex")], 1)
    line("refit on global + unit + hex, to the players' estimate", refit(A, tv, S, folds, w))
    for a, b in ((0, 0.33), (0.33, 0.67), (0.67, 1.01)):
        q = (t / L >= a) & (t / L < b)
        g = lambda p: ((p - z) ** 2)[q].mean()
        print(
            f"  part of the game {a:.2f}-{b:.2f}: players {g(tv):.3f}, own head {g(v):.3f}, refit global {g(P['global']):.3f}, unit {g(P['unit']):.3f}, hex {g(P['hex']):.3f}, memory {g(P['memory']):.3f}"
        )


main()
