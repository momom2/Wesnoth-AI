"""How much judges tell of the walks and recruits drawn at a decision, held against what really came after the choice (README,
"The number that decides is held against what really came").

    python results_told.py RUNS WORDS JUDGE[,JUDGE ...] SET[,SET ...] [LAMBDA ...]

WORDS and each JUDGE are folders with a judge's words on the same stored games, a file for each of the sets; JUDGE may be several
folders joined by +, whose words' mean then counts as one judge's. A choice's target is the sum of the changes of the word in
WORDS from the choice on, each later one counting for LAMBDA times the one before it, in the view of the side that chose. At
lambda 1 that is the game's result less the word before the choice. Where WORDS was read with other throws of the fights' dice
(`tools/critic.py --throws`) their luck is out of it. With c a judge's word on the board that the move led to, less the mean over
the draws (the move played among them), and t the target:

- *told*: the mean of t c over the root of the mean of c^2, in thousandths of a result. The size of a judge's words does not
  touch it, and what c makes of chance averages out: the move played and the others came from the same law.
- in brackets the share of c that came true, and the difference from the first judge. Errors over games (each left out in turn).

Below the walks and the recruits the same by the unrest of the word in WORDS before the choice, the running mean of its changes'
sizes (0.95 a decision): the borders split the ten sets of January 1, as `more_turned` read them, into fifths."""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import completed  # noqa: E402
import set_apart  # noqa: E402

LAMBDAS = (0.95, 0.98, 0.99, 1.0)
UNREST = (0.0092, 0.0185, 0.0256, 0.0355)
SETS = {**set_apart.SETS, "like06": ("like_06/games/round_0007/games_self",),
        **{f"j{k:02d}": tuple(f"small_judged/round_{k:04d}/games_{w}" for w in ("self", "past")) for k in range(1, 100)},
        **{f"l{k:02d}": tuple(f"small_like/round_{k:04d}/games_{w}" for w in ("self", "past")) for k in range(1, 9)}}


def ahead(f, stop, lams):
    """[lambdas, decisions]: for side 1, the change of the word at each decision and, discounted, those after it. What a choice
    led to counts whole, and so does the first change after it. Between a turn's last word and the next turn's first lies one
    more change, which no one's choice made."""
    before, after, game = f["critic"].astype(float), f["after"].astype(float), f["game"]
    places = np.arange(len(before))
    last = np.append(np.diff(game) != 0, True)
    ends = (stop == places) & ~last
    at = places + np.r_[0, np.cumsum(ends)[:-1]]
    changes = np.zeros(len(places) + ends.sum())
    changes[at] = after - before
    changes[at[ends] + 1] = before[places[ends] + 1] - after[ends]
    cuts, out = np.r_[0, at[last] + 1], np.empty((len(lams), len(places)))
    for row, lam in zip(out, lams):
        sums = np.empty(len(changes))
        for a, b in zip(cuts[:-1], cuts[1:]):
            sums[a:b] = lfilter([1.0], [1.0, -lam], changes[a:b][::-1])[::-1]
        row[:] = after - before
        row[~last] += sums[at[~last] + 1]
    return out


def sums_of(runs, name, words, judges, lams):
    """{kind: (by judge, lambda and game the sums of t c; by judge and game those of c^2; by game the choices)}"""
    f, played, drawn, stop, _ = completed.read(",".join(str(runs / g) for g in SETS[name]) + f"={words / name}.npz")
    sign, count = np.where(f["side"] == 1, 1.0, -1.0), len(played)
    cell = np.r_[np.arange(count), drawn[:, 0]]
    move, often = np.r_[played, drawn[:, 1:5]], np.r_[np.ones(count), drawn[:, 5]].astype(float)
    walks = (move[:, 1] == 1) & (move[:, 0] == played[cell, 0]) & (played[cell, 1] == 1)
    alike = walks | ((move[:, 1] == 2) & (played[cell, 1] == 2))
    many = np.bincount(cell[alike], often[alike], count)
    told = {}
    for folder in {d for judge in judges for d in judge}:
        with np.load(folder / f"{name}.npz") as g:
            if list(g["names"]) != list(f["names"]) or len(g["beside"]) != len(f["beside"]):
                raise ValueError(f"{folder / name}.npz was not made from the games of {words / name}.npz")
            word = np.r_[g["after"], g["beside"]].astype(float) * sign[cell]
        told[folder] = word[:count] - np.bincount(cell[alike], (often * word)[alike], count) / np.maximum(many, 1)
    c = np.stack([np.mean([told[d] for d in judge], 0) for judge in judges])
    t, games = ahead(f, stop, lams) * sign, int(f["game"].max()) + 1
    use = (many > 1) & np.append(np.diff(f["game"]) == 0, False)                # after a game's last move stands its result, no word
    cuts = np.r_[0, np.flatnonzero(np.diff(f["game"])) + 1, count]
    unrest = np.concatenate([lfilter([0.05], [1.0, -0.95], np.abs(np.r_[0.0, np.diff(f["critic"][a:b].astype(float))]))
                             for a, b in zip(cuts[:-1], cuts[1:])])
    groups = {"walks": played[:, 1] == 1, "recruits": played[:, 1] == 2}
    groups |= {f"unrest, fifth {i + 1}": np.searchsorted(UNREST, unrest) == i for i in range(5)}
    out = {}
    for what, which in groups.items():
        on = use & which & np.isin(played[:, 1], (1, 2))
        of = f["game"][on]
        out[what] = (np.stack([[np.bincount(of, x[on] * y[on], games) for y in t] for x in c]),
                     np.stack([np.bincount(of, x[on] ** 2, games) for x in c]), np.bincount(of, minlength=games))
    return out


def error(left_out):
    return np.sqrt((left_out.shape[-1] - 1) * ((left_out - left_out.mean(-1, keepdims=True)) ** 2).mean(-1))


def main():
    runs, words = Path(sys.argv[1]), Path(sys.argv[2])
    judges = [[Path(d) for d in judge.split("+")] for judge in sys.argv[3].split(",")]
    lams = [float(x) for x in sys.argv[5:]] or LAMBDAS
    sets = [sums_of(runs, name, words, judges, lams) for name in sys.argv[4].split(",")]
    of = {what: [np.concatenate([s[what][i] for s in sets], -1) for i in range(3)] for what in sets[0]}
    of = {"both": [a + b for a, b in zip(of["walks"], of["recruits"])], **of}
    print("lambda".ljust(44), *(f"{lam:<30g}" for lam in lams))
    for what, (both, size, many) in of.items():
        print(f"{what}: {many.sum()} choices of {len(many)} games")
        whole = 1000 * both.sum(-1) / np.sqrt(size.sum(-1) * many.sum())[:, None]
        less = 1000 * (both.sum(-1, keepdims=True) - both) / np.sqrt(
            (size.sum(-1, keepdims=True) - size) * (many.sum() - many))[:, None]
        for j, judge in enumerate(judges):
            cells = [f"{whole[j, i]:5.2f} ± {error(less[j, i]):.2f} ({both[j, i].sum() / size[j].sum():.2f}"
                     + (f", {whole[j, i] - whole[0, i]:+.2f} ± {error(less[j, i] - less[0, i]):.2f})" if j else ")")
                     for i in range(len(lams))]
            print("  " + "+".join(d.name for d in judge).ljust(42), *(x.ljust(30) for x in cells))


if __name__ == "__main__":
    main()
