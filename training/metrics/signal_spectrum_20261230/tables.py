"""How much of a line's lesson each small part of the network holds (tables, projections, norms, heads), for its noise, beside the layers' matrices.

    tables.py BANK FIRST LAST            BANK: a folder of wesnoth_runs with grad_NNNN.pt, a pass's gradient each

Every part's gradient is scaled to its own noise over the rounds, in two ways: by the sizes of its rows and columns, or its rows by their size and its
columns by their covariance (left out where the rounds are too few for that). The products of two different rounds are then signal, a round's with
itself signal and noise. Density: the part's share of the signal over its share of the noise, where the layers' 32 matrices together have 1.
"""
import sys
from pathlib import Path

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "weights_by_kind_20261230"))
from by_kind import DAMPING, signal_noise  # noqa: E402

LAYER = "model.encoder.layers."
MATRICES = ("in_proj_weight", "out_proj.weight", "linear1.weight", "linear2.weight")


def by_sizes(X: torch.Tensor) -> torch.Tensor:
    """[rounds, rows, columns] over the noise's size, a product of the row's and the column's."""
    v = (X ** 2).mean(0)
    size = v.mean(1, keepdim=True) * v.mean(0, keepdim=True) / v.mean().clamp_min(1e-30)
    return X / (size + DAMPING * size.mean()).sqrt()


def by_covariance(X: torch.Tensor) -> torch.Tensor:
    row = (X ** 2).mean((0, 2), keepdim=True)
    Y = X / (row + DAMPING * row.mean()).sqrt()
    e, V = torch.linalg.eigh(torch.einsum("kij,kil->jl", Y, Y).double() / (Y.shape[0] * Y.shape[1]))
    return Y @ ((V * (e.clamp_min(0) + DAMPING * e.mean()).pow(-0.5)) @ V.T).float()


def main(bank: Path, first: int, last: int) -> None:
    rounds = [torch.load(bank / f"grad_{k:04d}.pt", map_location="cpu", weights_only=True, mmap=True)["total"] for k in range(first, last + 1)]
    n, rng, read = len(rounds), np.random.default_rng(0), {by_sizes: {}, by_covariance: {}}
    for name in rounds[0]:
        X = torch.stack([g[name].float() for g in rounds])
        X = X.reshape(n, -1, X.shape[-1])
        X = X[:, X.abs().amax((0, 2)) > 0]                                # a table's rows that were never read are left out
        for scaled, of in read.items():
            if not X.shape[1] or scaled is by_covariance and X.shape[1] * n < 2 * X.shape[2]:
                continue
            W = scaled(X).reshape(n, -1)
            P = (W @ W.T).double().numpy()
            turned = [signal_noise(P * np.outer(x, x), np.ones(n))[0] for x in (rng.choice([-1.0, 1.0], n) for _ in range(300))]
            of[name] = (*signal_noise(P, np.ones(n)), np.std(turned), tuple(X.shape[1:]))
    for scaled, of in read.items():
        big = {m for m in of if m.startswith(LAYER) and m.endswith(MATRICES)}
        S, N = (sum(of[m][j] for m in big) for j in (0, 1))
        print(f"{bank.name}, rounds {first} to {last}, scaled {scaled.__name__.replace('_', ' ')}: the layers' matrices have signal {S:.0f}, noise {N:.0f}")
        groups = {}
        for m in of:
            if m not in big:
                groups.setdefault("layers: " + m.split(".", 4)[-1] if m.startswith(LAYER) else m, []).append(of[m])
        for key, parts in sorted(groups.items(), key=lambda kv: -sum(p[0] for p in kv[1])):
            s, t, e = sum(p[0] for p in parts) / S, sum(p[1] for p in parts) / N, sum(p[2] ** 2 for p in parts) ** 0.5 / S
            print(f"  {key:44s} {str(parts[0][3]):12s} signal {100 * s:6.2f}% ± {100 * e:5.2f} of theirs, noise {100 * t:6.3f}%: density {s / t:6.2f} ± {e / t:.2f}")


if __name__ == "__main__":
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(3)
    main(Path("C:/Users/momom2/wesnoth_runs") / sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
