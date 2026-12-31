"""Which of several judges' words on single moves are truer, on the same games, that none of them has learned from.

    python truer.py GAMES[,GAMES]=A.npz=B.npz[=C.npz] [...]

A.npz, B.npz, ... hold the judges' readings of the games (tools/critic.py), in the same order in every argument. As in by_truth.py
a word on the move that was played, less the mean word of the draws, is held against what came later less the word before the move.
What came is the same for all: the mean of the judges' words. Told = the mean product over the word's own rms, in thousandths of
the result: how much of what moves are worth lies along the word. Each judge's word is read as it is and completed
(completed.py), with nine numbers of its own from the first argument's games. Then each judge's squared error against the results.
Differences are to the first judge's word of the same form; errors are over games."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import completed  # noqa: E402
from by_truth import FIGHT, PARTS, parts_of, what_came  # noqa: E402

FORMS = ("as it is", "completed")


def fitted(f, cell, times, x, unit, kind, sign, total, word, stop, cut):
    """The nine numbers of completed.py, from these games."""
    count = len(stop)
    on = (total > 1) & ~cut
    a = completed.facts(cell, times, x, unit, kind, total)[:count][on]
    y = (f["after"].astype(float)[stop] * sign - word[:count])[on]
    return np.linalg.solve(a.T @ a, a.T @ y)


def gather(spec, nine):
    """Of one set of games: each calm move's game, [moves, judges, forms, 1 + parts] words, {when: what came}, the number of
    games, and [games, judges] sums of squared errors with the number of decisions."""
    folders, *judges = spec.split("=")
    f, played, drawn, stop, cut = completed.read(f"{folders}={judges[0]}")
    count, action = len(played), np.concatenate([played, drawn[:, 1:5]])
    words, came, squares, fit = [], [], [], not nine
    games = len(f["names"])
    last = np.append(np.flatnonzero(np.diff(f["game"])), count - 1)
    for i, judge in enumerate(judges):
        g = dict(np.load(judge))
        if not (g["names"] == f["names"]).all() or len(g["beside"]) != len(f["beside"]):
            raise SystemExit(f"{judge} was not made from the games of {judges[0]}")
        cell, times, word, x, unit, kind, sign, total = completed.numbers(g, played, drawn)
        calm = (np.bincount(cell, times * (action[:, 1] == FIGHT), count) == 0) & (total > 1)
        if fit:
            nine.append(fitted(g, cell, times, x, unit, kind, sign, total, word, stop, cut))
            print(f"judge {i}'s nine numbers:", np.round(nine[i], 4).tolist(), flush=True)
        forms = []
        for w in (word, word + completed.facts(cell, times, x, unit, kind, total) @ nine[i]):
            parts = parts_of(cell, times, w, action, count)[:count][calm]
            forms.append(np.column_stack([parts.sum(1), parts]))
        words.append(np.stack(forms, 1))
        came.append({when: v[calm] for when, v in what_came(g, stop, sign).items()})
        z = g["after"].astype(float)[last][g["game"]]
        squares.append(np.bincount(g["game"], (g["critic"] - z) ** 2, games))
    later = {when: np.mean([c[when] for c in came], axis=0) for when in came[0]}
    return f["game"][calm], np.stack(words, 1), later, games, np.column_stack([*squares, np.bincount(f["game"], minlength=games)])


def told(v, y, game, games):
    """(what the word v tells, what each game adds to its error), thousandths"""
    n, squares, product = len(v), (v ** 2).sum(), (v * y).sum()
    value = product / np.sqrt(squares * n)
    by_game = np.bincount(game, v * y, games) / np.sqrt(squares * n)
    by_game -= 0.5 * value * (np.bincount(game, v ** 2, games) / squares + np.bincount(game, minlength=games) / n)
    return 1000 * value, 1000 * by_game


def error(by_game):
    return np.sqrt((by_game ** 2).sum())


def main():
    nine = []
    got = [gather(spec, nine) for spec in sys.argv[1:]]
    first = np.cumsum([0, *(g[3] for g in got)])
    games, game = first[-1], np.concatenate([g[0] + a for g, a in zip(got, first)])
    words = np.concatenate([g[1] for g in got])
    later = {when: np.concatenate([g[2][when] for g in got]) for when in got[0][2]}
    squares = np.concatenate([g[4] for g in got])
    judges = words.shape[1]
    print(f"{games} games, {len(game)} moves with others drawn beside them and no fight among the draws")
    size = squares[:, -1].sum()
    for i in range(judges):
        d = (squares[:, i] - squares[:, 0]) / size
        d -= d.sum() * squares[:, -1] / size
        print(f"judge {i}: squared error {squares[:, i].sum() / size:.4f}, more than judge 0's by "
              f"{(squares[:, i] - squares[:, 0]).sum() / size:+.4f} ± {error(d):.4f}")
    print("| word | " + " | ".join(later) + " |")
    base = {}
    rows = [(f"judge {i}, {form}", words[:, i, k, 0], form) for k, form in enumerate(FORMS) for i in range(judges)]
    rows += [(f"the judges' mean, {form}", words[:, :, k, 0].mean(1), form) for k, form in enumerate(FORMS) if judges > 1]
    rows += [("judge 0 completed against the others as they are", None, None)]
    for name, v, form in rows[:-1]:
        cells = []
        for when, y in later.items():
            value, by_game = told(v, y, game, games)
            b = base.setdefault((form, when), (value, by_game))
            cells.append(f"{value:.2f} ± {error(by_game):.2f}" + ("" if b[1] is by_game else
                                                                  f" ({value - b[0]:+.2f} ± {error(by_game - b[1]):.2f})"))
        print(f"| {name} | " + " | ".join(cells) + " |")
    for i in range(1, judges):
        cells = []
        for when, y in later.items():
            value, by_game = told(words[:, i, 0, 0], y, game, games)
            b = base["completed", when]
            cells.append(f"{value - b[0]:+.2f} ± {error(by_game - b[1]):.2f}")
        print(f"| judge {i} as it is less judge 0 completed | " + " | ".join(cells) + " |")
    y = later["2 to 6"]
    print("| part, by 2 to 6 turns | " + " | ".join(f"judge {i}, {form}: rms, true share, told" for form in FORMS
                                                    for i in range(judges)) + " |")
    for p, part in enumerate(("the word", *PARTS)):
        cells = []
        for k in range(len(FORMS)):
            for i in range(judges):
                v = words[:, i, k, p]
                value, by_game = told(v, y, game, games)
                rms = 1000 * np.sqrt((v ** 2).mean())
                share = np.bincount(game, v * (y - value / rms * v), games) / (v ** 2).sum()
                cells.append(f"{rms:.1f}, {value / rms:.2f} ± {error(share):.2f}, {value:.1f} ± {error(by_game):.1f}")
        print(f"| {part} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
