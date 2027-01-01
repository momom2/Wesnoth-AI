"""Which returns show a judge best what it does not know yet.

    python missing_by.py RUNS WORDS OLD NEW SET[,SET ...] [LAMBDA ...]

NEW is a judge that learned on from OLD; both are folders with their words on the same stored games, WORDS a folder with OLD's
(read with other throws of the fights' dice or without). What NEW says of a walk or recruit beyond OLD is d: its word on the
choice less the part of it that OLD's word tells, by least squares. OLD could have learned d from its own returns, the sum of the
changes of its word from the choice on, each later one counting for LAMBDA times the one before it. For each lambda:

- *shown*: the mean of (return x d) over the root of the mean of d^2, in thousandths of a result, with its error over the games
  (each left out in turn), and the share of d that the returns show;
- *information*: the square of the one over the other. Twice the games, twice that: so two ways of making the returns are held
  against each other without teaching anyone.

d is what was learned from returns at lambda 0.95, which favours returns like those a little."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import completed  # noqa: E402
from results_told import SETS, ahead, error  # noqa: E402

LAMBDAS = (0, 0.5, 0.8, 0.87, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 1.0)


def sums_of(runs, name, words, old, new, lams):
    """(by lambda and game, for each of the two judges, the sums of return x word; by game those of word x word; the choices)"""
    f, played, drawn, stop, _ = completed.read(",".join(str(runs / g) for g in SETS[name]) + f"={words / name}.npz")
    sign, count = np.where(f["side"] == 1, 1.0, -1.0), len(played)
    cell = np.r_[np.arange(count), drawn[:, 0]]
    move, often = np.r_[played, drawn[:, 1:5]], np.r_[np.ones(count), drawn[:, 5]].astype(float)
    walks = (move[:, 1] == 1) & (move[:, 0] == played[cell, 0]) & (played[cell, 1] == 1)
    alike = walks | ((move[:, 1] == 2) & (played[cell, 1] == 2))
    many = np.bincount(cell[alike], often[alike], count)
    c = []
    for folder in (old, new):
        with np.load(folder / f"{name}.npz") as g:
            word = np.r_[g["after"], g["beside"]].astype(float) * sign[cell]
        c.append(word[:count] - np.bincount(cell[alike], (often * word)[alike], count) / np.maximum(many, 1))
    t, games = ahead(f, stop, lams) * sign, int(f["game"].max()) + 1
    on = (many > 1) & np.append(np.diff(f["game"]) == 0, False) & np.isin(played[:, 1], (1, 2))
    of = f["game"][on]
    return (np.stack([[np.bincount(of, x[on] * y[on], games) for y in t] for x in c]),
            np.stack([[np.bincount(of, x[on] * y[on], games) for y in c] for x in c]), np.bincount(of, minlength=games))


def shown(along, size, many):
    """(shown by each lambda, the share of d that is, how much of OLD's word NEW's holds, d's share of NEW's word's square)"""
    of_old = size[0, 1] / size[0, 0]
    own = size[1, 1] - of_old * size[0, 1]
    both = along[1] - of_old * along[0]
    return 1000 * both / np.sqrt(own * many), both / own, of_old, own / size[1, 1]


def main():
    runs, words, old, new = (Path(x) for x in sys.argv[1:5])
    lams = [float(x) for x in sys.argv[6:]] or LAMBDAS
    parts = [sums_of(runs, name, words, old, new, lams) for name in sys.argv[5].split(",")]
    along, size, many = (np.concatenate([p[i] for p in parts], -1) for i in range(3))
    told, share, of_old, own = shown(along.sum(-1), size.sum(-1), many.sum())
    left = [shown(along.sum(-1) - along[..., g], size.sum(-1) - size[..., g], many.sum() - many[g])[0] for g in range(len(many))]
    err = error(np.stack(left, -1))
    print(f"{many.sum()} choices of {len(many)} games; NEW's word holds {of_old:.2f} of OLD's, {own:.2f} of its square is d")
    for lam, x, e, s in zip(lams, told, err, share):
        print(f"lambda {lam:5.3f}: shown {x:5.2f} ± {e:.2f} ({s:.2f} of d), information {(x / e) ** 2:4.0f}")


if __name__ == "__main__":
    main()
