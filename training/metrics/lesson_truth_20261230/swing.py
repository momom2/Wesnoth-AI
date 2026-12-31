"""Does a judge's word on a move come true in the words of both sides?

    python swing.py GAMES[,GAMES]=WORDS.npz [...]

As in by_truth.py: the word on the move that was played less the mean word of its decision's draws, held against what the judge
says later less what it said before the move; 1 if all of it comes true. Here what it says later is read turn by turn: `ends` is
its word on the board on which the k-th turn from the move's own on (k = 1) ends, by the side whose turn it was, and `begins` its
first word in the turn after that one, by the other side, on the same board but for healing and income. What a move was worth
cannot swing with the side that reads the board. In all, and by the turn of its own side that the move was made in."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import completed  # noqa: E402
from by_truth import FIGHT, PARTS, parts_of  # noqa: E402

TURNS, STAGES = range(1, 7), ((1, 99), (1, 2), (3, 4), (5, 8), (9, 99))


def own_turn(f):
    """At each decision, the how manyeth turn of its side it is made in."""
    game, side = f["game"], f["side"]
    first = np.append(True, game[1:] != game[:-1])
    turn = np.cumsum(first | np.append(True, side[1:] != side[:-1]))
    return (turn - np.maximum.accumulate(np.where(first, turn, 0))) // 2 + 1


def gather(spec):
    f, played, drawn, stop, _ = completed.read(spec)
    cell, times, word, _, _, _, sign, total = completed.numbers(f, played, drawn)
    count, action = len(played), np.concatenate([played, drawn[:, 1:5]])
    calm = (np.bincount(cell, times * (action[:, 1] == FIGHT), count) == 0) & (total > 1)
    parts = parts_of(cell, times, word, action, count)[:count]
    last = np.append(np.flatnonzero(np.diff(f["game"])), count - 1)[f["game"]]
    after, before = f["after"].astype(float), f["critic"].astype(float)
    ends = np.unique(stop)
    turn, later = np.searchsorted(ends, stop), []
    for k in TURNS:
        end = ends[np.minimum(turn + k - 1, len(ends) - 1)]
        over = (turn + k - 1 >= len(ends)) | (end >= last)                    # the game's end stands for every word after it
        begins = np.where(over, after[last], before[np.minimum(end + 1, count - 1)])
        later += [(np.where(over, after[last], after[end]) - before) * sign, (begins - before) * sign]
    return f["game"][calm], parts[calm], np.stack(later, 1)[calm], own_turn(f)[calm], len(f["names"])


def share(v, y, game):
    """(how much of v comes true in y, its error over games)"""
    true = (v * y).sum() / (v ** 2).sum()
    return true, np.sqrt((np.bincount(game, v * (y - true * v)) ** 2).sum()) / (v ** 2).sum()


def main():
    got = [gather(spec) for spec in sys.argv[1:]]
    starts = np.cumsum([0, *(g[4] for g in got)])
    game = np.concatenate([g[0] + a for g, a in zip(got, starts)])
    parts, later, stage = (np.concatenate([g[k] for g in got]) for k in (1, 2, 3))
    print("| part | turns | " + " | ".join(f"{k} {what}" for k in TURNS for what in ("ends", "begins")) + " | all but the first and the last |")
    for p in (0, 1, 2, 4):
        for a, b in STAGES:
            on = (stage >= a) & (stage <= b) & (parts[:, p] != 0)
            both = later[on, 1:-1].mean(1)                                    # as many words of the one side as of the other
            cells = [share(parts[on, p], y, game[on]) for y in (*later[on].T, both)]
            print(f"| {PARTS[p]} | {a} to {b} | " + " | ".join(f"{s:.2f} ± {e:.2f}" for s, e in cells) + " |", flush=True)


if __name__ == "__main__":
    main()
