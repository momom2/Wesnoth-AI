"""When the false part of a judge's words is taken back, and which returns see it best.

    python taken_back_by.py NAME=SHARE,SHARE,... [NAME=...]

SHARE: how much of a judge's words stands by the changes that come after, discounted by each lambda of LAMBDAS, as
`results_told.py RUNS WORDS JUDGE SETS 0 0.3 0.5 ... 1` prints it in brackets ("both"). What is taken back by each
horizon is laid out by least squares. Against white noise (the changes of a word are that: 0.0016 in squares at each
decision, whatever the lambda) the best filter weighs each later change by how much is taken back there; every other
return sees less, and the table says how much."""
from __future__ import annotations

import sys

import numpy as np
from scipy.optimize import nnls

LAMBDAS = np.array([0, 0.3, 0.5, 0.7, 0.8, 0.87, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 1.0])
ERRORS = np.array([0.001, 0.002, 0.003, 0.005, 0.006, 0.008, 0.010, 0.013, 0.016, 0.022, 0.027, 0.040, 0.100])
HORIZONS = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
GAME = 440                                                               # decisions
MIXTURES = ((0.9, 0.99, 0.1), (0.9, 0.99, 0.2), (0.8, 0.98, 0.3), (0.87, 0.98, 0.3), (0.5, 0.95, 0.5), (0.87, 1.0, 0.05))


def laid_out(shares: np.ndarray) -> np.ndarray:
    """What is taken back over each of HORIZONS, as a share of the words."""
    fades = np.exp(-1 / HORIZONS)
    seen = (1 - fades) / (1 - LAMBDAS[:, None] * fades) - (1 - fades)    # the first change stands in the share at 0 already
    smooth = 0.3 * np.eye(len(HORIZONS))
    return nnls(np.vstack([seen / ERRORS[:, None], smooth]), np.r_[(shares[0] - shares) / ERRORS, np.zeros(len(HORIZONS))])[0]


def main() -> None:
    for arg in sys.argv[1:]:
        name, shares = arg.split("=")
        back = laid_out(np.array([float(x) for x in shares.split(",")]))
        print(name, "| taken back by horizon:", {int(h): round(float(b), 3) for h, b in zip(HORIZONS, back) if b > 0.0005})
        later, fades = np.arange(GAME), np.exp(-1 / HORIZONS)
        there = (back * (1 - fades)) @ fades[:, None] ** later
        there[0] = 0.0

        def sees(weights: np.ndarray) -> float:
            return (weights @ there) ** 2 / ((weights @ weights) * (there @ there))

        print("  of what the best filter sees:", ", ".join(f"{x:g}: {sees(x ** later):.2f}" for x in (*LAMBDAS[2:-1], 0.995)))
        print("  mixtures:", ", ".join(f"{1 - m:g} of {a:g} + {m:g} of {b:g}: {sees((1 - m) * a ** later + m * b ** later):.2f}"
                                       for a, b, m in MIXTURES))


if __name__ == "__main__":
    main()
