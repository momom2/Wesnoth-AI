"""Does what a line's rounds agree on lie in a few directions of each weight matrix, or in a few single numbers? (README.md, the last section)

    concentration.py BANK FIRST LAST [SPLITS]        BANK: grad_NNNN.pt, each with the step it took

Each matrix is scaled to the noise's own unit by its two sides (the step's metric, damped by 0.1). Half of the rounds find directions, the
other half judge them: by the rank of the singular directions of the first half's mean, and by how far a number stands above its noise.
"""
import sys
from pathlib import Path

import numpy as np
import psutil
import torch

DAMPING = 0.1
RANKS = [0, 1, 2, 4, 8, 16, 32, 64, 10 ** 6]
ERRORS = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 1e9]


def main() -> None:
    bank, first, last, splits = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 4
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(3)
    rounds, of = last - first + 1, {}
    for k in range(first, last + 1):
        d = torch.load(bank / f"grad_{k:04d}.pt", map_location="cpu", weights_only=True)
        for n in d["names"]:
            if n in d["step"] and d["total"][n].dim() == 2 and min(d["total"][n].shape) >= 3:
                of.setdefault(n, []).append(d["total"][n].float())
    rng = np.random.default_rng(0)
    halves = [rng.permutation(rounds) for _ in range(splits)]
    by_rank, by_error = np.zeros((splits, 2, len(RANKS) - 1)), np.zeros((splits, 2, len(ERRORS) - 1))     # (found again, the mean's square)
    pairs, inner = np.zeros((rounds, rounds)), torch.tensor(ERRORS[1:-1])
    for grads in of.values():
        X = torch.stack(grads)
        sides = torch.einsum("kij,klj->il", X, X) / rounds, torch.einsum("kij,kil->jl", X, X) / rounds
        (el, Vl), (er, Vr) = (torch.linalg.eigh(c.double()) for c in sides)
        sl, sr = ((e.clamp_min(0) + DAMPING * e.mean()).pow(-0.5).float() for e in (el, er))
        W = float((X ** 2).sum() / rounds) ** 0.5 * (sl[None, :, None] * (Vl.T.float() @ X @ Vr.float()) * sr)       # in the noise's own axes
        flat = W.reshape(rounds, -1)
        pairs += (flat @ flat.T).double().numpy()
        noise = (flat ** 2).mean(0).sqrt() / (rounds // 2) ** 0.5
        for s, order in enumerate(halves):
            A, B = (flat[order[i]].mean(0) for i in (slice(None, rounds // 2), slice(rounds // 2, None)))
            for one, other in ((A, B), (B, A)):
                U, sv, Vh = torch.linalg.svd(one.reshape(W.shape[1:]), full_matrices=False)
                again = torch.einsum("ir,ij,rj->r", U, other.reshape(W.shape[1:]), Vh)
                for i, (lo, hi) in enumerate(zip(RANKS[:-1], RANKS[1:])):
                    by_rank[s, :, i] += float((sv[lo:hi] * again[lo:hi]).sum()), float((sv[lo:hi] ** 2).sum())
                at = torch.bucketize(one.abs() / noise.clamp_min(1e-30), inner)
                for j, v in enumerate((one * other, one * one)):
                    by_error[s, j] += torch.zeros(len(ERRORS) - 1, dtype=torch.float64).index_add_(0, at, v.double()).numpy()
    off = ~np.eye(rounds, dtype=bool)
    print(f"{len(of)} matrices, {rounds} rounds: two rounds' gradients share {pairs[off].mean():.0f} ± {pairs[off].std() / (rounds * (rounds - 1) / 2) ** 0.5:.0f} "
          f"units, one with itself {np.trace(pairs) / rounds:.0f}")
    for name, got, edges in (("singular directions, by rank", by_rank, RANKS), ("single numbers, by |mean| over its noise", by_error, ERRORS)):
        print(name)
        found, square = got.mean(0)
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            print(f"  over {lo:g} to {hi:g}: {square[i] / square.sum():6.1%} of the mean's square, found again {found[i] / square[i]:+.4f} "
                  f"(± {(got[:, 0, i] / got[:, 1, i]).std():.4f} between splits)")
        best = [(g[0] ** 2 / g[1]).sum() / (g[0].sum() ** 2 / g[1].sum()) for g in got]
        print(f"  all {found.sum() / square.sum():+.4f}; the best weights by these classes over even ones, in the squared gain for the KL: {np.mean(best):.2f}")


if __name__ == "__main__":
    main()
