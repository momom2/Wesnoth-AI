"""How many games a way of building the judge's lesson is worth, told from stored words alone.

    python training/metrics/lesson_truth_20261230/lesson_worth.py RUNS OLD_WORDS BETTER_WORDS SET[,SET...] [--thrown WORDS]

A better judge corrects an older one's words by c (in the value's logit). Teaching the older one by lambda-returns moves a weight
that makes this correction by

    g = sum over a game's readings of  w (G - v) c,        G - v = sum over the changes d of its word from there on, lambda^k d.

What the lesson holds of that correction goes as (mean of g)^2 / variance of g over the games: twice the games, twice that. So two
ways of building the lesson are held against each other without teaching anyone. Of the correction only the part is used that the
exam asks for (results_told.py): what the better judge corrects in the changes that walks and recruits make within a side's turn.

Two rows stand for trials whose outcome is known. Then the readings' weights: (1 - v^2) over the variance of their returns, told
from tables of the word, of its unrest before (a running mean of its changes) and of the time, held within bounds of the usual
reading's; and the same for the single changes. A weight may know of the state it stands at, never of the move that is made there:
moves that pay would weigh other than those that do not, and the word would learn the better of them.

Where it fails: it takes the correction for one single thing, which every state teaches. By it weights that trust quiet readings more
were worth 1.9 times the games; their trial gained nothing (README, "A lesson that trusts quiet readings more"), for what is learned in
quiet positions does not help in wild ones. So it may compare ways that treat all states alike, and no others."""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parent))

import completed  # noqa: E402
from results_told import SETS  # noqa: E402

FIGHT, WALK, RECRUIT, PASSING, LAM = 0, 1, 2, 4, 0.95


def logit(v):
    return 2.0 * np.arctanh(np.clip(v, -0.9995, 0.9995))


class Readings:
    """Every game's readings in their order, the closing one of each side's turn among them."""

    def __init__(self, runs, old, better, sets, thrown):
        rows = []                                                                       # a game: (word, its change, the same with the luck out, kind, correction)
        for name in sets:
            f, played, *_ = completed.read(",".join(str(runs / g) for g in SETS[name]) + f"={old / name}.npz")
            with np.load(better / f"{name}.npz") as h:
                said = [(f["critic"], f["after"]), (h["critic"], h["after"])]
            mean = f["after"]
            if thrown:
                with np.load(thrown / f"{name}.npz") as t:
                    mean = t["after"]
            cut = np.r_[0, np.flatnonzero(np.diff(f["game"])) + 1, len(played)]
            for a, b in zip(cut[:-1], cut[1:]):
                ends = np.flatnonzero(np.r_[np.diff(f["side"][a:b]) != 0, False])
                at = np.sort(np.r_[np.arange(b - a), ends + 0.5])                       # a closing reading stands after its turn's last decision
                closing, i = at % 1 > 0, at.astype(int)
                v, better_v = (np.where(closing, after[a:b][i], before[a:b][i]).astype(float) for before, after in said)
                kind, d = np.where(closing, PASSING, played[a:b, 1][i]), np.r_[v[1:], f["after"][b - 1]] - v
                rows.append((v, d, np.where(kind == FIGHT, mean[a:b][i] - v, d), kind, logit(better_v) - logit(v)))
        self.games = len(rows)
        self.cuts = np.cumsum([0, *(len(r[0]) for r in rows)])
        self.v, self.d, self.even, self.kind, c = (np.concatenate(x) for x in zip(*rows))
        self.of = np.repeat(np.arange(self.games), np.diff(self.cuts))
        self.unrest = self.along(np.abs(np.r_[0, self.d[:-1]]) * 0.05, LAM)
        self.time = np.arange(len(self.v)) - self.cuts[self.of]
        first = np.r_[True, (self.kind[:-1] == PASSING) | (self.of[1:] != self.of[:-1])]
        turn, starts = np.cumsum(first) - 1, np.flatnonzero(first)
        step = np.r_[np.diff(c), 0.0]                                                   # what the better judge corrects in each change
        step[~np.isin(self.kind, (WALK, RECRUIT)) | np.r_[first[1:], True]] = 0.0
        so_far = np.r_[0.0, np.cumsum(step)[:-1]]
        so_far -= so_far[starts][turn]
        self.c = so_far - (np.bincount(turn, so_far) / np.bincount(turn))[turn]
        self.share = float((self.c ** 2).sum() / (c ** 2).sum())

    def along(self, x, lam):
        """The running sums of x along each game, the earlier ones times lambda a reading."""
        return np.concatenate([lfilter([1.0], [1.0, -lam], x[a:b]) for a, b in zip(self.cuts[:-1], self.cuts[1:])])

    def told(self, lam=LAM, readings=1.0, changes=1.0, d=None):
        """By game, what its lesson holds of the correction."""
        return np.bincount(self.of, changes * (self.d if d is None else d) * self.along(readings * self.c, lam), self.games)

    def variance(self, y, *by, cells=8):
        """The mean square of y in cells of equal numbers by each of `by`, at every reading."""
        cell = np.zeros(len(y), int)
        for x in by:
            cell = cell * cells + np.searchsorted(np.quantile(x, np.linspace(0, 1, cells + 1)[1:-1]), x)
        return (np.bincount(cell, y ** 2) / np.maximum(np.bincount(cell), 1))[cell]


def held(w, bound):
    return np.clip(w / w.mean(), 1.0 / bound, bound)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path)
    ap.add_argument("old", type=Path)
    ap.add_argument("better", type=Path)
    ap.add_argument("sets")
    ap.add_argument("--thrown", type=Path, default=None, help="the older judge's words on the same games read with --throws")
    a = ap.parse_args()
    r = Readings(a.runs, a.old, a.better, a.sets.split(","), a.thrown)
    draw, rng = [], np.random.default_rng(1)
    for _ in range(200):
        draw.append(np.bincount(rng.integers(0, r.games, r.games), minlength=r.games))

    def sure(g, k):
        mean = (k * g).sum() / k.sum()
        return mean ** 2 / ((k * g * g).sum() / k.sum() - mean ** 2)

    every, plain = np.ones(r.games), r.told()

    def say(name, g):
        print(f"{name:64s} {sure(g, every) / sure(plain, every):5.2f} +- {np.std([sure(g, k) / sure(plain, k) for k in draw]):.2f}", flush=True)

    print(f"{r.games} games, {len(r.v)} readings; the part used holds {r.share:.3f} of the correction's squares; as it is taught it lies "
          f"{np.sqrt(sure(plain, every) * r.games):.1f} errors from 0. Times the games:")
    say("a third of the readings (0.53 by its trial)", r.told(readings=rng.random(len(r.v)) < 1 / 3))
    if a.thrown:
        say("the fights' luck left out (1.24 by its trial)", r.told(d=r.even))
    for lam in (0.8, 0.9, 0.98, 1.0):
        say(f"lambda {lam}", r.told(lam))
    back = np.concatenate([lfilter([1.0], [1.0, -LAM], r.d[p:q][::-1])[::-1] for p, q in zip(r.cuts[:-1], r.cuts[1:])])
    unsure = 1.0 - r.v ** 2
    far = unsure / r.variance(back, np.abs(r.v), r.unrest, r.time)
    near = unsure / r.variance(r.d, np.abs(r.v), r.unrest)
    for bound in (3, 5, 30):
        say(f"readings by their return's variance, within 1/{bound} and {bound}", r.told(readings=held(far, bound)))
    say("... its root, within 1/30 and 30", r.told(readings=held(np.sqrt(far), 30)))
    say("... without 1 - v^2, within 1/30 and 30", r.told(readings=held(far / unsure, 30)))
    say("1 - v^2 alone", r.told(readings=unsure))
    say("changes by their own variance, within 1/10 and 10", r.told(changes=held(near, 10)))
    say("both, each by its root", r.told(readings=held(np.sqrt(far), 10), changes=held(np.sqrt(near), 10)))


if __name__ == "__main__":
    main()
