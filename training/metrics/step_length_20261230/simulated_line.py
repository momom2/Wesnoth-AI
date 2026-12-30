"""What the rounds of a line read of each other's steps, on a loss that is known (README.md): the check of `slope less 2 c sqrt(KL)`.

In coordinates where a step y has the KL |y|^2 / 2 the loss is c |y - best|^2 / 2; a round's gradient is its slope and the noise of
as many directions as the small network's rounds fill, and its step goes along it to the KL that is asked.
"""
import numpy as np

DIRECTIONS, ROUNDS, OWN = 47_600, 32, 7033.0            # OWN: a round's gradient on its own step, Elo a root nat


def line(rng, cost: float, left: float, kl: float):
    """(pairs read by later rounds, by earlier ones, the slope a step begins with, Elo gained a round)"""
    far = np.sqrt(2 * left / cost)
    noise = np.sqrt((OWN ** 2 / 2 - (cost * far) ** 2) / DIRECTIONS)
    best = rng.standard_normal(DIRECTIONS)
    best *= far / np.linalg.norm(best)
    at, slopes, steps, begins = np.zeros(DIRECTIONS), [], [], []
    for _ in range(ROUNDS):
        true = cost * (best - at)
        slope = true + noise * rng.standard_normal(DIRECTIONS)
        step = np.sqrt(2 * kl) * slope / np.linalg.norm(slope)
        slopes.append(slope), steps.append(step), begins.append(true @ step / np.sqrt(kl))
        at = at + step
    read = np.array(slopes) @ np.array(steps).T / np.sqrt(kl)               # [reader, step]
    later = np.tril(np.ones_like(read, dtype=bool), -1)
    return read[later].mean(), read[later.T].mean(), np.mean(begins), (left - cost * ((best - at) ** 2).sum() / 2) / ROUNDS


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    print("a nat costs, Elo to gain, KL | read by later rounds, by earlier | a step begins with, less 2 c sqrt(KL) | Elo a round")
    for cost, left in ((182, 200), (182, 400), (89, 200), (50, 200)):
        for kl in (0.001, 0.003, 0.010, 0.020):
            later, earlier, begins, gain = np.mean([line(rng, cost, left, kl) for _ in range(12)], axis=0)
            print(f"{cost:4d} {left} {kl:.3f} | {later:6.1f} {earlier:6.1f} | {begins:5.1f} {begins - 2 * cost * kl ** 0.5:6.1f} | {gain:5.2f}")
