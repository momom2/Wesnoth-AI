"""What a nat of random change costs in each part of a move's choice, from stored games (README, "Where the price of a step lies").

    python part_price.py RUNS WORDS SET[,SET ...]

RUNS, WORDS and the sets as in ../lesson_truth_20261230/results_told.py, of games with free moves drawn beside those played. A part is a factor of the
law: a unit, a recruit or the end; which unit; and so on. Its chances p, moved at random in their logarithms, lose 2 Cov(p, A) a nat of the
KL's 1 - sum p^2, where A is what a choice is worth. The move played and those drawn beside it are draws of one law: with n of the m draws
that came the same way this far like the move played, the mean of t (n / m - S) is that covariance, t what came after the move played
and S the chance that two of the m are alike. In thousandths of a result a decision, by each of LAMBDAS; then how often a side decides it
where at least two draws came that way. Errors over games."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lesson_truth_20261230"))
import completed  # noqa: E402
from results_told import SETS, ahead  # noqa: E402

LAMBDAS = (0.9, 0.95, 0.98, 0.99)
ATTACK, WALK, RECRUIT, END = range(4)


def part(before, this, cell, often, count):
    """By decision (n / m - S, 1 - S, m): `before` and `this` are (the played moves' keys, the drawn ones')."""
    same = before[1] == before[0][cell]
    m = np.bincount(cell[same], often[same], count)
    _, key = np.unique(np.c_[cell, this[1]], axis=0, return_inverse=True)
    key = key.ravel()
    times = np.bincount(key[same], often[same], key.max() + 1)
    owner = np.zeros(key.max() + 1, int)
    owner[key] = cell
    alike = np.bincount(owner, times * (times - 1), count) / np.maximum(m * (m - 1), 1)
    hit = same & (this[1] == this[0][cell])
    return np.bincount(cell[hit], often[hit], count) / np.maximum(m, 1) - alike, 1 - alike, m


def parts_of(runs, words, name):
    """({part: (by lambda and game the sums of t x, by game those of 1 - S, the decisions)}, games)"""
    f, played, drawn, stop, _ = completed.read(",".join(str(runs / g) for g in SETS[name]) + f"={words / name}.npz")
    count, games = len(played), int(f["game"].max()) + 1
    t = ahead(f, stop, LAMBDAS) * np.where(f["side"] == 1, 1.0, -1.0)
    cell, often = drawn[:, 0], drawn[:, 5].astype(float)
    moves = played.astype(np.int64), drawn[:, 1:5].astype(np.int64)
    actor, kind, target = ([x[:, i] for x in moves] for i in range(3))
    way = [np.select([k == END, k == RECRUIT], [0, 1], 2) for k in kind]                # the end, a recruit or a unit
    doing = [a * 8 + k for a, k in zip(actor, kind)]
    on = np.append(np.diff(f["game"]) == 0, False)
    unit = on & (way[0] == 2)
    these = {"end, recruit or a unit": ([0 * w for w in way], way, on), "which unit": (way, actor, unit),
             "which type to recruit": (way, actor, on & (way[0] == 1)), "attack or walk": (actor, kind, unit),
             "a walk's hex": (doing, target, on & (kind[0] == WALK)), "an attack's target": (doing, target, on & (kind[0] == ATTACK)),
             "a recruit's hex": (doing, target, on & (kind[0] == RECRUIT))}
    out = {}
    for what, (before, this, which) in these.items():
        x, free, m = part(before, this, cell, often, count)
        use = which & (m >= 2)

        def by_game(y):
            return np.bincount(f["game"][use], y[use], games)

        out[what] = np.stack([by_game(y * x) for y in t]), by_game(free), use.sum()
    return out, games


def main():
    runs, words = Path(sys.argv[1]), Path(sys.argv[2])
    sets = [parts_of(runs, words, name) for name in sys.argv[3].split(",")]
    sides = 2 * sum(n for _, n in sets)
    print(f"{sides // 2} games; lambda", *LAMBDAS, "| a side")
    for what in sets[0][0]:
        lost, free = (np.concatenate([s[what][i] for s, _ in sets], -1) for i in range(2))
        price = lost.sum(1) / free.sum()
        errors = np.sqrt(((lost - price[:, None] * free) ** 2).sum(1)) / free.sum()
        print(f"{what:24s}", *(f"{2000 * p:6.2f} ± {2000 * e:.2f}" for p, e in zip(price, errors)), f"| {sum(s[what][2] for s, _ in sets) / sides:.1f}")


if __name__ == "__main__":
    main()
