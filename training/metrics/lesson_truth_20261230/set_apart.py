"""How much better one judge than another sets the moves drawn at a decision apart (README, "The judge's own lesson knows its
errors"), told on games that neither has learned from.

    python set_apart.py RUNS OLD NEW [NEW ...] [--sets r6,r7,...]

OLD and NEW are folders with judges' words on the same stored games, a file for each of SETS. What the old judge would be taught
on the board after the move that was played (the return of its own words, lambda 0.95) is held against each judge's words on that
board and on those after the other moves drawn. With c a judge's word on the move played, less the mean over the draws, and t the
return less the same mean of the old judge's words:

- *told*: the mean of t c over the root of the mean of c^2, in thousandths of a result. The size of a judge's words does not
  touch it. *true*: the share of c that came true, the mean of t c over that of c^2.
- *gain*: how much nearer c came to t, half the fall of the mean square between them, in millionths a decision. Words that are
  only smaller gain too, where the old ones promised too much.

By the parts of a word as well (`by_truth.py`; "fights" is what is left where fights were among the draws). Errors over games; a
judge's words also stand in its own returns, so that the old judge's favour it."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import by_truth  # noqa: E402
import completed  # noqa: E402
from known_ways import TAUGHT, returns  # noqa: E402

SETS = {"r6": ("small_quick/round_0006/games_self", "small_quick/round_0006/games_past"),
        "r7": ("small_quick/round_0007/games_self", "small_quick/round_0007/games_past"),
        "harm": ("beside_tests/harm/games/round_0001/games_self",), "step2": ("beside_tests/step2/games/round_0001/games_self",),
        "way2": ("fresh_06/games/round_0007/games_self",)}
NAMES = ("in all", *by_truth.PARTS, "fights")


def words_of(f, played, drawn):
    """each decision's word on the move played less the mean over its draws: in all, then by parts"""
    cell, times, word, x, _, _, _, total = completed.numbers(f, played, drawn)
    count = len(played)
    parts = by_truth.parts_of(cell, times, word, np.concatenate([played, drawn[:, 1:5]]), count)[:count]
    return np.column_stack([x[:count], parts, x[:count] - parts.sum(1)]), total


def read_set(runs, name, folders):
    """(the game of each decision that counts, t less c of the first folder, each folder's c, each folder's word before it)"""
    spec = ",".join(str(runs / g) for g in SETS[name])
    f, played, drawn, stop, _ = completed.read(f"{spec}={folders[0] / name}.npz")
    sign = np.where(f["side"] == 1, 1.0, -1.0)
    miss = (returns(f, stop, TAUGHT) - f["after"]) * sign
    words, before = [], []
    for folder in folders:
        with np.load(folder / f"{name}.npz") as g:
            g = {k: g[k] for k in g.files}
        if list(g["names"]) != list(f["names"]) or len(g["beside"]) != len(f["beside"]):
            raise ValueError(f"{folder / name}.npz was not made from the games of {folders[0] / name}.npz")
        c, total = words_of(g, played, drawn)
        words.append(c)
        before.append(g["critic"].astype(float))
    use = (total > 1) & np.append(np.diff(f["game"]) == 0, False)               # what follows a game's last move is its result
    return f["game"][use], miss[use], [c[use] for c in words], [b[use] for b in before]


def by_game(of, v):
    return np.stack([np.bincount(of, x) for x in np.atleast_2d(v.T)], 1)


def told_by(of, target, c):
    """(told, its share that came true, told without each game in turn), a column for each of NAMES"""
    both, size, many = by_game(of, target[:, None] * c), by_game(of, c ** 2), np.bincount(of)[:, None]

    def told(b, s, n):
        return 1000 * b / np.sqrt(np.maximum(s, 1e-12) * n)

    whole = told(both.sum(0), size.sum(0), len(of))
    return whole, both.sum(0) / size.sum(0), told(both.sum(0) - both, size.sum(0) - size, len(of) - many)


def gain(of, miss, change):
    g = by_game(of, miss * change - change ** 2 / 2)[:, 0]
    return f"{1e6 * g.sum() / len(of):+.1f} ± {1e6 * np.sqrt((g ** 2).sum()) / len(of):.1f}"


def main():
    args = sys.argv[1:]
    sets = list(SETS)
    if "--sets" in args:
        at = args.index("--sets")
        sets = args[at + 1].split(",")
        del args[at:at + 2]
    runs, folders = Path(args[0]), [Path(a) for a in args[1:]]
    games, misses, words, before, first = [], [], [[] for _ in folders], [[] for _ in folders], 0
    for name in sets:
        game, miss, c, b = read_set(runs, name, folders)
        games.append(game + first)
        first += int(game.max()) + 1
        misses.append(miss)
        for i in range(len(folders)):
            words[i].append(c[i])
            before[i].append(b[i])
    _, of = np.unique(np.concatenate(games), return_inverse=True)
    miss, words, before = np.concatenate(misses), [np.concatenate(w) for w in words], [np.concatenate(b) for b in before]
    target = miss + words[0][:, 0]
    old = told_by(of, target, words[0])
    many = int(of.max()) + 1
    print(f"{len(of)} decisions of {many} games")
    for folder, c, b in zip(folders, words, before):
        whole, true, without = told_by(of, target, c)
        apart = without - old[2]
        error = np.sqrt((many - 1) / many * ((apart - apart.mean(0)) ** 2).sum(0))
        change = c - words[0]
        print(f"\n{folder}: moves set apart by {1000 * np.sqrt((c[:, 0] ** 2).mean()):.1f} thousandths")
        if folder is not folders[0]:
            print(f"  this changed by {1000 * np.sqrt((change[:, 0] ** 2).mean()):.1f}, the words themselves by "
                  f"{1000 * np.sqrt(((b - before[0]) ** 2).mean()):.0f}")
        for i, name in enumerate(NAMES):
            more = "" if folder is folders[0] else f", {whole[i] - old[0][i]:+.2f} ± {error[i]:.2f}; gain {gain(of, miss, change[:, i])}"
            print(f"  {name}: told {whole[i]:.2f}, true {true[i]:.2f}{more}")


if __name__ == "__main__":
    main()
