"""What a KL a round gains over the next rounds of a line, for what its rounds' agreement and the price of noise say (README.md).

    course.py PAIRS KL_TAKEN [ROUNDS]        PAIRS: what the line's rounds read of each other's steps, in Elo a root nat, at steps of KL_TAKEN
"""
import sys

import numpy as np

OWN = 7033.0                                    # what a round's gradient reads of its own step, Elo a root nat: nearly all of it is noise
KLS = (0.003, 0.006, 0.010, 0.015)


def course(cost: float, left: float, kl, rounds: int) -> float:
    """Elo gained in `rounds` steps of `kl` (None: the best at each) by a network with `left` Elo to gain and `cost` Elo a nat, its loss
    quadratic and each step along a gradient of the same noise."""
    far, noise = 2 * left / cost, OWN ** 2 / 2 - 2 * left * cost        # the squared way to go; the noise's square, both in the KL's metric
    for _ in range(rounds):
        size = np.sqrt(cost ** 2 * far + noise)
        step = cost * far / size if kl is None else np.sqrt(2 * kl)
        far += step * step - 2 * step * cost * far / size
    return left - cost * far / 2


if __name__ == "__main__":
    pairs, taken, rounds = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 96
    print(f"rounds agree at {pairs} Elo a root nat with steps of KL {taken}; Elo gained in {rounds} rounds")
    for cost in (30, 50, 70, 89, 100, 120, 134, 150, 182, 220, 260):
        a = pairs + 2 * cost * taken ** 0.5
        left = a * OWN / (4 * cost)
        gains = [course(cost, left, kl, rounds) for kl in KLS]
        print(f"  a nat costs {cost:3d}: a step begins with {a:4.1f}, {left:3.0f} Elo to gain, best KL {(a / 2 / cost) ** 2:.4f} | "
              + "  ".join(f"{kl:.3f}: {g:4.0f}" for kl, g in zip(KLS, gains)) + f"  best: {course(cost, left, None, rounds):4.0f}")
