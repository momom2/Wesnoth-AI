"""How far the luck of one round's step may move a network's strength, up or down: the small loop's matches, read as a
random walk of s Elo a round around a slowly changing slope (a Kalman filter's likelihood, the slope's change free).

    python step_luck.py <the loop's folder>
"""
import json
import sys
from pathlib import Path

import numpy as np

WALKS, BENDS = (0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5), (0.0, 0.003, 0.01, 0.03)      # Elo a round; the slope's own walk


def log_likelihood(matches, s: float, bend: float) -> float:
    rounds, elo, error = (np.array([m[k] for m in matches], float) for k in ("step", "elo", "se"))
    at, spread, total = np.array([elo[0], 0.0]), np.diag([1e4, 1.0]), 0.0
    for i in range(1, len(rounds)):
        d = rounds[i] - rounds[i - 1]
        go = np.array([[1, d], [0, 1]])
        luck = np.array([[s * s * d + bend ** 2 * d ** 3 / 3, bend ** 2 * d ** 2 / 2],
                         [bend ** 2 * d ** 2 / 2, bend ** 2 * d]])
        at, spread = go @ at, go @ spread @ go.T + luck
        total_var, off = spread[0, 0] + error[i] ** 2, elo[i] - at[0]
        if i > 1:
            total -= 0.5 * (np.log(2 * np.pi * total_var) + off ** 2 / total_var)
        gain = spread[:, 0] / total_var
        at, spread = at + gain * off, spread - np.outer(gain, spread[0])
    return total


def main() -> None:
    matches = sorted(json.loads((Path(sys.argv[1]) / "matches.json").read_text(encoding="utf-8")), key=lambda m: m["step"])
    for name, part in (("all", matches), ("to round 464", [m for m in matches if m["step"] <= 464]),
                       ("from round 480", [m for m in matches if m["step"] >= 480])):
        of = {s: max(log_likelihood(part, s, b) for b in BENDS) for s in WALKS}
        best = max(of.values())
        print(f"{name}, {len(part)} matches: log likelihood under the best, for s =",
              ", ".join(f"{s}: {v - best:.1f}" for s, v in of.items()))


if __name__ == "__main__":
    main()
