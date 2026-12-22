"""What each way of teaching the win estimate would ask of the shared layers, from grad_probe.py's file: how large
each loss's gradient is, how much of it different games share, and what part of a step on 4 game-sides it would own."""

import sys

import numpy as np

LOSSES = ("moves", "result", "odds")


def cross(A, B):
    """The mean dot product between two game-sides' gradients, each pair of different ones: the size of what they
    share. With its standard error over the game-sides left out one at a time."""
    n = len(A)
    P = A @ B.T
    np.fill_diagonal(P, 0.0)
    full = P.sum() / (n * (n - 1))
    left = [(P.sum() - P[i].sum() - P[:, i].sum()) / ((n - 1) * (n - 2)) for i in range(n)]
    return full, np.sqrt((n - 1) / n * ((np.array(left) - np.mean(left)) ** 2).sum())


def main():
    d = np.load(sys.argv[1])
    G = {k: d[k].astype(np.float64) for k in LOSSES}
    n = len(G["moves"])
    scale = np.mean([(d[f"norm_{k}"] ** 2).mean() / (G[k] ** 2).sum(1).mean() for k in LOSSES])
    print(f"{n} game-sides, {int(d['meta'][:, 0].sum())} decisions; the sample stands for {scale:.1f} times as many")
    own, shared = {}, {}
    for k in LOSSES:
        own[k] = (G[k] ** 2).sum(1).mean() * scale
        s, e = cross(G[k], G[k])
        shared[k] = s * scale
        print(
            f"{k:7s} size a game-side (root mean square) {own[k] ** 0.5:6.2f}; shared between games, squared"
            f" {s * scale:7.2f} +- {e * scale:.2f} of {own[k]:7.2f}: {100 * s * scale / own[k]:.1f}%"
        )
    for k in ("result", "odds"):
        s, e = cross(G["moves"], G[k])
        same = (G["moves"] * G[k]).sum(1).mean() * scale
        print(
            f"moves against {k}: shared part's dot product {s * scale:+.2f} +- {e * scale:.2f}, cosine of the shared"
            f" parts {s * scale / max(1e-9, shared['moves'] * shared[k]) ** 0.5:+.2f}; within one game-side"
            f" {same:+.2f}, cosine {same / (own['moves'] * own[k]) ** 0.5:+.3f}"
        )
    step = {k: shared[k] + (own[k] - shared[k]) / 4 for k in LOSSES}
    for k in ("result", "odds"):
        print(
            f"a step on 4 game-sides, squared: moves {step['moves']:.2f}, {k} {step[k]:.2f}: {k} owns"
            f" {100 * step[k] / (step[k] + step['moves']):.0f}% at weight 1,"
            f" {100 * step[k] / 4 / (step[k] / 4 + step['moves']):.0f}% at weight 1/2"
        )


main()
