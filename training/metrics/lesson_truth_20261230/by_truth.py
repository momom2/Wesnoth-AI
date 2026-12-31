"""How true a judge's words on single moves are, by what came of them in the games.

    python by_truth.py GAMES[,GAMES]=WORDS.npz [...]

The move that was played is one of the nine drawn from the player's own law, at random. So its word less the mean word of
the draws, x, times what came later less the word before the move, y, is on average x times what the move was worth: the
judge's error about the position does not enter. True share = sum(x y) / sum(x x): 1 if the word is wholly true, 0 if it
says nothing. What came later: the judge's words when this turn is over, 1 turn later, 2 to 6 turns later (the mean of three
words, all when a turn of the side that decided is over), 1 to 6 (of six, as many when the other side's is over), 6 to 12, and
the game's end; a game ended as decided counts as the estimate it was ended with. The judge likes a move more in the words of
the side that made it, for as long as it stands on the board: only "1 to 6" and the game's end are fair to both.

A word is taken apart, at the decisions where no fight was drawn (a fight's word carries the dice it was read with):
which walk of its unit, which recruit, which unit walks, recruit or not, end the turn or not. Each part sums to nothing
over the draws of a decision, and the parts add up to the word. Errors are over games."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import completed  # noqa: E402

FIGHT, WALK, RECRUIT, END = 0, 1, 2, 3
PARTS = ("which walk of its unit", "which recruit", "which unit walks", "recruit or not", "end the turn or not")
AHEAD = {"this turn's end": (0,), "1 turn": (1,), "2 to 6": (2, 4, 6), "1 to 6": (1, 2, 3, 4, 5, 6), "6 to 12": (6, 8, 12)}


def parts_of(cell, times, word, action, count):
    """[draws, parts] of each draw's word; the first `count` draws are the moves that were played."""
    actor, kind = action[:, 0].astype(np.int64), action[:, 1].astype(np.int64)
    what = np.where(kind == RECRUIT, 1, np.where(kind == END, 2, 0))

    def mean(*key):
        code = cell.astype(np.int64)
        for k in key:
            code = code * 8192 + k
        _, group = np.unique(code, return_inverse=True)
        return (np.bincount(group, times * word) / np.bincount(group, times))[group]

    unit, sort, every = mean(np.where(what == 0, actor, 5000 + what)), mean(what), mean()
    with_end = np.bincount(cell, times * (kind == END), count)[cell] > 0
    top, out = sort - every, np.zeros((len(word), len(PARTS)))
    out[:, 0] = np.where(kind == WALK, word - unit, 0.0)
    out[:, 1] = np.where(kind == RECRUIT, word - unit, 0.0)
    out[:, 2] = np.where(kind == WALK, unit - sort, 0.0)
    out[:, 3], out[:, 4] = np.where(with_end, 0.0, top), np.where(with_end, top, 0.0)
    return out


def what_came(f, stop, sign):
    """{when: the later word less the one before each decision, for the side that decided}"""
    count = len(stop)
    last = np.append(np.flatnonzero(np.diff(f["game"])), count - 1)[f["game"]]            # each game's last decision
    after, before = f["after"].astype(float), f["critic"].astype(float)
    ends = np.unique(stop)
    turn = np.searchsorted(ends, stop)

    def word(ahead):
        there = ends[np.minimum(turn + ahead, len(ends) - 1)]
        return after[np.where((turn + ahead >= len(ends)) | (there > last), last, there)]

    later = {when: np.mean([word(k) for k in ahead], axis=0) for when, ahead in AHEAD.items()}
    return {when: (v - before) * sign for when, v in {**later, "the game's end": after[last]}.items()}


def gather(spec):
    f, played, drawn, stop, _ = completed.read(spec)
    cell, times, word, x, _, kind, sign, total = completed.numbers(f, played, drawn)
    count, action = len(played), np.concatenate([played, drawn[:, 1:5]])
    calm = (np.bincount(cell, times * (action[:, 1] == FIGHT), count) == 0) & (total > 1)
    parts = parts_of(cell, times, word, action, count)[:count]
    whole = parts.sum(1)
    if not np.allclose(whole[calm], x[:count][calm], atol=1e-9):
        raise SystemExit("the parts do not add up to the word")
    later = what_came(f, stop, sign)
    return f["game"][calm], np.column_stack([x[:count][calm], parts[calm]]), {k: v[calm] for k, v in later.items()}, len(f["names"])


def main():
    got = [gather(spec) for spec in sys.argv[1:]]
    first = np.cumsum([0, *(g[3] for g in got)])
    game = np.concatenate([g[0] + a for g, a in zip(got, first)])
    x = np.concatenate([g[1] for g in got])
    later = {when: np.concatenate([g[2][when] for g in got]) for when in got[0][2]}
    print(f"{first[-1]} games, {len(game)} moves with others drawn beside them and no fight among the draws")
    print("| part of the word | rms, thousandths | of its squares | " + " | ".join(later) + " | told by 2 to 6 turns |")
    for i, name in enumerate(("the word", *PARTS)):
        v = x[:, i]
        squares, row = (v ** 2).sum(), []
        for when, y in later.items():
            share = (v * y).sum() / squares
            error = np.sqrt((np.bincount(game, v * (y - share * v)) ** 2).sum()) / squares
            row.append(f"{share:.2f} ± {error:.2f}")
            if when == "2 to 6":
                size = 1000 * np.sqrt(squares / len(v))
                told = f"{share * size:.1f} ± {error * size:.1f}"
        print(f"| {name} | {size:.1f} | {squares / (x[:, 0] ** 2).sum():.2f} | " + " | ".join(row) + f" | {told} |")


if __name__ == "__main__":
    main()
