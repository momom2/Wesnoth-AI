"""How right each kind of change of a judge's word is (README, "What the judge changes its mind by").

    python reacts.py RUNS WORDS SET[,SET ...]

WORDS holds a judge's words on stored games, read with other throws of the fights' dice (`tools/critic.py --throws`). After each
change of its word, how much more comes later in the same direction, as a share of the change: 0 where the change was right, above
0 where the judge reacts too weakly, -1 where nothing of it holds. What comes later is the sum of the later changes without the
luck of the fights, each counting for lambda times the one before it; at lambda 1 that is the game's result. Errors over games."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import completed  # noqa: E402
from results_told import SETS  # noqa: E402

LAMBDAS = (0.95, 0.98, 0.99, 1.0)


def changes_of(f, kind, stop):
    """{what: (the decisions that it happens at, the changes, by lambda what comes after each)}, for side 1. At a fight `after` is
    the mean over its throws, and the next reading is of the board that came: the two differ by the dice."""
    before, after, game = f["critic"].astype(float), f["after"].astype(float), f["game"]
    places = np.arange(len(before))
    last = np.append(np.diff(game) != 0, True)
    ends = (stop == places) & ~last
    inside, onward = ~last & ~ends, np.minimum(places + 1, len(places) - 1)
    passing, dice = np.where(ends, before[onward] - after, 0.0), np.where(inside, before[onward] - after, 0.0)
    own, rest = after - before, []
    for lam in LAMBDAS:
        total, later = 0.0, np.empty(len(own))
        for i in places[::-1]:
            total = own[i] + (0.0 if last[i] else lam * (passing[i] + lam * total if ends[i] else total))
            later[i] = total
        rest.append(later)
    then = [x[onward] for x in rest]
    fights = inside & (kind == 0)
    return {"a fight, before its dice": (fights, own, then), "the dice of a fight": (fights, dice, then),
            "a walk": (inside & (kind == 1), own, then), "a recruit": (inside & (kind == 2), own, then),
            "the end of a turn": (ends & (kind == 3), own, [passing + lam * x for lam, x in zip(LAMBDAS, then)]),
            "the next side's first word": (ends, passing, then)}


def main():
    runs, words, sums = Path(sys.argv[1]), Path(sys.argv[2]), {}
    for name in sys.argv[3].split(","):
        f, played, _, stop, _ = completed.read(",".join(str(runs / g) for g in SETS[name]) + f"={words / name}.npz")
        games = int(f["game"].max()) + 1
        for what, (on, change, later) in changes_of(f, played[:, 1], stop).items():
            of, d = f["game"][on], change[on]
            row = [np.bincount(of, minlength=games), np.bincount(of, d * d, games), *(np.bincount(of, d * x[on], games) for x in later)]
            sums.setdefault(what, []).append(np.stack(row))
    print("the change".ljust(28), "a game  rms    ", *(f"later, lambda {lam:g}".ljust(18) for lam in LAMBDAS))
    for what, rows in sums.items():
        many, square, *both = np.concatenate(rows, 1)
        cells = []
        for x in both:
            share = x.sum() / square.sum()
            cells.append(f"{share:+.3f} ± {np.sqrt(((x - share * square) ** 2).sum()) / square.sum():.3f}".ljust(18))
        print(what.ljust(28), f"{many.mean():5.0f}  {np.sqrt(square.sum() / many.sum()):.4f} ", *cells)


if __name__ == "__main__":
    main()
