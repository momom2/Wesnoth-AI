"""How much progress a step makes for the noise it carries, by the preconditioner.

    python compare.py FIRST LAST OUT.npz

With P made from other windows than i and k, D[i, k] = g_i' P g_k is the first-order gain in window k's games of a step along
window i's gradient. Its mean over far pairs is what the step gains; its scatter is the noise's size in P's own metric, and
that is the policy's KL if the gradients' covariance goes like the Fisher matrix (effect.py measures the KL itself).
"""
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from windows import LR, Sides, Windows, pairs, small, steps  # noqa: E402

KINDS = [("diag", a) for a in (0.0, 0.5, 0.75, 1.0, 1.25)] + [
    ("kron", a, d, f) for a, d, f in ((0.5, 0.1, 0.01), (0.75, 0.1, 0.01), (1.0, 0.01, 0.0), (1.0, 0.1, 0.0), (1.0, 0.3, 0.0),
                                      (1.0, 1.0, 0.0), (1.0, 0.1, 0.01), (1.0, 0.1, 0.1), (1.25, 0.1, 0.01))] + [("muon",)]
FOLDS, ADAM, ELO = 5, ("diag", 0.5), 347.0        # 347 Elo a unit of the result (from -1 to 1) between equals


def products(w: Windows, t0: float) -> np.ndarray:
    """[kinds, blocks, step's window, gradient's window]"""
    D, fold = np.zeros((len(KINDS), len(w.blocks), w.count, w.count)), np.arange(w.count) % FOLDS
    for b, block in enumerate(w.blocks):
        G = w.gradients(block)
        flat = G.flatten(1).double()
        alone = [j for j, kind in enumerate(KINDS) if kind[0] != "kron" or small(G)]
        for j in alone:
            D[j, b] = (steps(KINDS[j], G, w, block, None).flatten(1).double() @ flat.T).numpy()
        for x, y in ((x, y) for x in range(FOLDS) for y in range(x + 1) if len(alone) < len(KINDS)):
            told, xs, ys = (np.flatnonzero(m) for m in ((fold != x) & (fold != y), fold == x, fold == y))
            sides = Sides(G[told])
            of_x = sides.inside(G[xs])
            of_y = of_x if x == y else sides.inside(G[ys])
            for j in set(range(len(KINDS))) - set(alone):
                a, damping, floor = KINDS[j][1:]
                d = torch.einsum("iab,ab,kab->ik", of_x, sides.scale(a, damping, floor * w.mean), of_y).double().numpy()
                D[j, b][np.ix_(xs, ys)] = d
                D[j, b][np.ix_(ys, xs)] = d.T
        if b % 8 == 0:
            print(f"{b}/{len(w.blocks)} {block[0]}, {time.time() - t0:.0f} s", flush=True)
    return D


def table(D: np.ndarray) -> None:
    total, n = D.sum(1), D.shape[-1]
    i, k = pairs(n)
    x = (total[:, i, k] + total[:, k, i]) / 2
    adam = KINDS.index(ADAM)

    def reading(ok):
        return x[:, ok].mean(1) / x[:, ok].std(1)
    z = reading(np.ones(len(i), bool))
    left = np.stack([reading((i != r) & (k != r)) for r in range(n)])                 # a window left out at a time

    def error(v):
        return np.sqrt((n - 2) / n * ((v - v.mean(0)) ** 2).sum(0))                  # each pair is left out twice
    dz, dr = error(left), error(left / left[:, adam:adam + 1])
    gain = LR * ELO * x[adam].mean()
    print(f"{n} windows, {len(i)} pairs; Adam's own steps gain {gain:.3f} Elo a round to first order")
    for j, kind in enumerate(KINDS):
        print(f"{str(kind):22s} gain over noise {z[j]:6.3f} ± {dz[j]:.3f}, over Adam's {z[j] / z[adam]:5.2f} ± {dr[j]:.2f}; "
              f"the own square over the pairs' scatter {np.diagonal(total[j]).mean() / x[j].std():6.1f}")


if __name__ == "__main__":
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(3)
    begun = time.time()
    windows = Windows(int(sys.argv[1]), int(sys.argv[2]))
    D = products(windows, begun)
    np.savez(sys.argv[3], D=D, kinds=np.array([repr(k) for k in KINDS]), blocks=np.array([b[0] for b in windows.blocks]), marks=windows.marks)
    table(D)
    print(f"{time.time() - begun:.0f} s")
