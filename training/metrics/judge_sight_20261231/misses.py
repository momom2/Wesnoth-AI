"""Do a judge's misses on a unit's walks go with plain facts of the boards? (README)

    python misses.py RUNS WORDS_FOLDER FACTS_FOLDER [--sets r6,r7,...] [--lams 0.95,0.87,0.97]

WORDS_FOLDER holds a judge's words on the stored games (`set_apart.py`'s SETS), FACTS_FOLDER what `facts.py` made of the same
games. For each walk played: how far the judge's word on it lies above the mean over the unit's drawn walks (c), the same of each
fact (x), and what it missed there, the return after the move less the word right after it. All for the side that moves.

First each fact alone: the slope of the miss on it for one of its standard deviations, in thousandths of a result, and how many
errors that is, over games. Then the word and the facts together, fitted by least squares on four fifths of the games and read on
the last fifth, five times over: what they tell, against what the word alone tells ("told", in thousandths: the mean of the
target times what was said, over the root of the mean square of what was said)."""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lesson_truth_20261230")]
import completed  # noqa: E402
from facts import FACTS, WALK  # noqa: E402
from known_ways import returns  # noqa: E402
from set_apart import SETS  # noqa: E402

FOLDS = 5


def read_set(runs, name, words, facts, lams):
    """(game, c, x, the misses at each of `lams`) of the set's walks that have others of their unit beside them"""
    spec = ",".join(str(runs / g) for g in SETS[name])
    f, played, drawn, stop, _ = completed.read(f"{spec}={words / name}.npz")
    with np.load(facts / f"{name}.npz") as z:
        z = {k: z[k] for k in z.files}
    place = {str(n): i for i, n in enumerate(f["names"])}
    first = np.searchsorted(f["game"], np.arange(len(f["names"])))
    at = first[np.array([place[str(n)] for n in z["names"]])[z["game"]]] + z["index"]
    sign = np.where(f["side"] == 1, 1.0, -1.0)
    count = len(played)
    cell = np.r_[np.arange(count), drawn[:, 0]]
    act = np.r_[played, drawn[:, 1:5]]
    n = np.r_[np.ones(count), drawn[:, 5]].astype(float)
    word = np.r_[f["after"], f["beside"]].astype(float) * sign[cell]
    like = (act[:, 1] == WALK) & (act[:, 0] == played[cell, 0]) & (played[cell, 1] == WALK)
    total = np.bincount(cell[like], n[like], count)
    mean = np.bincount(cell[like], (n * word)[like], count) / np.maximum(total, 1)
    these = at[z["played"]]                                                     # a decision each
    times = np.bincount(at, z["times"], count)
    if not np.array_equal(times[these], total[these]):
        raise ValueError(f"{name}: the facts were not made from the draws that the words were read on")
    x = np.stack([np.bincount(at, z["times"] * v, count) for v in z["facts"].T.astype(float)], 1)[these] / times[these][:, None]
    x = z["facts"][z["played"]] - x
    c = word[these] - mean[these]
    y = np.stack([((returns(f, stop, lam) - f["after"]) * sign)[these] for lam in lams], 1)
    use = np.append(np.diff(f["game"]) == 0, False)[these]
    return f["game"][these][use], c[use], x[use], y[use]


def by_game(of, v):
    return np.stack([np.bincount(of, w) for w in v.T], 1)


def alone(of, x, y):
    """(slope for one deviation of x, its error over games)"""
    x = x / np.maximum(x.std(0), 1e-9)
    slope = (x * y[:, None]).mean(0) / np.maximum((x * x).mean(0), 1e-9)
    left = by_game(of, x * (y[:, None] - slope * x))
    return slope, np.sqrt((left ** 2).sum(0)) / np.maximum((x * x).sum(0), 1e-9)


def fitted(of, x, t):
    """what the fit on the other four fifths of the games says of each walk"""
    games, x, out = of.max() + 1, x / np.maximum(x.std(0), 1e-9), np.empty(len(t))
    fold = np.random.default_rng(0).permutation(games)[of] % FOLDS
    for k in range(FOLDS):
        a = x[fold != k]
        square = a.T @ a
        out[fold == k] = x[fold == k] @ np.linalg.solve(square + 1e-4 * len(a) * np.eye(x.shape[1]), a.T @ t[fold != k])
    return out


def told(of, t, says):
    """(what each column of `says` tells, its share that came true, the first without each game in turn)"""
    both, size, many = by_game(of, t[:, None] * says), by_game(of, says ** 2), np.bincount(of)[:, None]
    whole = 1000 * both.sum(0) / np.sqrt(size.sum(0) * len(t))
    without = 1000 * (both.sum(0) - both) / np.sqrt((size.sum(0) - size) * (len(t) - many))
    return whole, both.sum(0) / size.sum(0), without


def error(without):
    return np.sqrt((len(without) - 1) * ((without - without.mean(0)) ** 2).mean(0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path)
    ap.add_argument("words", type=Path)
    ap.add_argument("facts", type=Path)
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--lams", default="0.95,0.87,0.97")
    a = ap.parse_args()
    lams, got, begin = [float(v) for v in a.lams.split(",")], [], 0
    for name in a.sets.split(","):
        of, c, x, y = read_set(a.runs, name, a.words, a.facts, lams)
        got.append((of + begin, c, x, y))
        begin += of.max() + 1
    _, of = np.unique(np.concatenate([g[0] for g in got]), return_inverse=True)
    c, x, y = (np.concatenate([g[k] for g in got]) for k in (1, 2, 3))
    print(f"{len(c):,} walks in {of.max() + 1:,} games; the word sets a unit's walks {1000 * c.std():.1f} thousandths apart; "
          f"a miss is {y[:, 0].std():.3f}")
    slopes = [alone(of, x, y[:, k]) for k in range(len(lams))]
    said = alone(of, x, c)[0]
    print("each fact alone: slope of the word on it, then of the miss at each lambda (errors from 0)")
    for j in np.argsort(-np.abs(slopes[0][0] / np.maximum(slopes[0][1], 1e-12))):
        print(f"  {FACTS[j]:50s} sd {x[:, j].std():6.2f} | word {1000 * said[j]:+6.2f} | "
              + " | ".join(f"{1000 * s[j]:+6.2f} ({s[j] / max(e[j], 1e-12):+5.1f})" for s, e in slopes))
    for k, lam in enumerate(lams):
        t = y[:, k] + c
        both = np.column_stack([c[:, None], x])
        says = np.column_stack([c, fitted(of, x, t), fitted(of, both, t)])
        whole, true, without = told(of, t, says)
        more, off = whole[2] - whole[0], error((without[:, 2] - without[:, 0])[:, None])[0]
        print(f"lambda {lam}: told by the word {whole[0]:.2f} ({true[0]:.2f} true), by the facts alone {whole[1]:.2f}, by both "
              f"{whole[2]:.2f}: {more:+.2f} +- {off:.2f}")


if __name__ == "__main__":
    main()
