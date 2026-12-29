"""decide.py OUT.npz (of spectrum.py): weights by band fitted on one group of rounds and read on the other, both ways."""
import sys

import numpy as np

z = np.load(sys.argv[1])
names = sorted(set(z["label"]))
G = {n: z[f"{n}_gram"].sum(0) for n in names}                     # band, i, j


def stats(g, keep):
    """Signal by band and the KL matrix of the bands' steps, over the rounds kept."""
    g = g[:, keep][:, :, keep]
    n = g.shape[-1]
    off = ~np.eye(n, dtype=bool)
    v = g[:, off]                                                 # band, pairs
    return v.mean(1), v @ v.T / v.shape[1]


def quality(w, s, m):
    return (w @ s) ** 2 / (w @ m @ w)


def fit(s, m, own, how):
    if how == "s / t":
        return np.maximum(s, 0) / own
    if how == "M^-1 s":
        return np.linalg.solve(m + 1e-3 * np.diag(np.diag(m)), s)
    raise ValueError(how)


one = np.ones(len(z["edges"]) + 1)
for how in ("s / t", "M^-1 s"):
    for a, b in ((names[0], names[1]), (names[1], names[0])):
        n = G[a].shape[-1]
        s, m = stats(G[a], np.arange(n))
        w = fit(s, m, np.stack([np.diagonal(g) for g in G[a]]).mean(-1), how)
        k = G[b].shape[-1]

        def ratio(keep):
            s, m = stats(G[b], keep)
            return quality(w, s, m) / quality(one, s, m)
        full = ratio(np.arange(k))
        left = np.array([ratio(np.delete(np.arange(k), i)) for i in range(k)])
        print(f"{how}: fitted on {a}, read on {b}: {full:.3f} +- {((k - 1) / k * ((left - left.mean()) ** 2).sum()) ** 0.5:.3f}; weights", np.round(w / w.max(), 2))
# a power of the curvature: w = f^p
mid = np.r_[z["edges"][0] / 2, z["edges"] * 2]
for p in (0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
    row = []
    for b in names:
        k = G[b].shape[-1]
        w = mid ** p

        def ratio(keep):
            s, m = stats(G[b], keep)
            return quality(w, s, m) / quality(one, s, m)
        left = np.array([ratio(np.delete(np.arange(k), i)) for i in range(k)])
        row.append(f"{b} {ratio(np.arange(k)):.3f} +- {((k - 1) / k * ((left - left.mean()) ** 2).sum()) ** 0.5:.3f}")
    print(f"power {p}: ", "  ".join(row))
# how much more a band's step costs in KL than the metric says: by the noise of the other rounds' gradients
for b in names:
    s, m = stats(G[b], np.arange(G[b].shape[-1]))
    own = np.stack([np.diagonal(g) for g in G[b]]).mean(-1)
    print(b, "KL of a band's step over what the metric says, by band:", np.round(np.diag(m) / own, 2), " all together:", round(float(one @ m @ one / own.sum()), 2))
