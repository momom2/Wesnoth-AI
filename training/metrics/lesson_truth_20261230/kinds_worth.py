"""What a fight, a recruit and an end of the turn were worth more than a walk drawn at the same decision.

    python kinds_worth.py GAMES[,GAMES]=JUDGE.npz ...

In thousandths of the result, from what came after: the judge's later words and the results. The move played is one of the
decision's draws at random, so least squares on its kind, less the kinds' shares of the draws, tells what the kind does and
nothing of the position. Beside it stand what the judge's first word and the completed one (completed.py) say of the same.
"""
import sys

import numpy as np
from completed import END, FIGHT, RECRUIT, facts, numbers, read

TOLD = ("the first word says", "the completed word says", "its word on the turn's end", "the next side's first word",
        "its word a turn later", "two turns later", "four turns later", "eight turns later", "the result")


def rows(spec):
    """(each decision's kind played less the draws' shares, the nine words above on it, its game)"""
    f, played, drawn, stop, cut = read(spec)
    cell, n, word, x, unit, kind, sign, total = numbers(f, played, drawn)
    count, g, after = len(played), f["game"], f["after"].astype(float)

    def mean(v):
        return np.bincount(cell, n * v, count) / total

    kinds = np.stack([(kind == k).astype(float) for k in (FIGHT, RECRUIT, END)], 1)
    kinds -= np.stack([mean(c) for c in kinds.T], 1)[cell]
    on = (total > 1) & ~cut
    every = facts(cell, n, x, unit, kind, total)
    b = np.linalg.lstsq(every[:count][on], (after[stop] * sign - word[:count])[on], rcond=None)[0]
    done = word + every @ b
    ends = np.unique(stop)
    turn = np.searchsorted(ends, stop)
    last = np.r_[np.flatnonzero(np.diff(g)), count - 1]
    last_turn = np.searchsorted(ends, last)[g]
    before_next = np.r_[f["critic"][1:], 0.0].astype(float)
    later = [after[stop], np.where(stop == last[g], after[stop], before_next[stop]),
             *(after[ends[np.minimum(turn + k, last_turn)]] for k in (1, 2, 4, 8)), after[last][g]]
    said = [word[:count] - mean(word), done[:count] - mean(done), *(v * sign - mean(word) for v in later)]
    return kinds[:count][on], np.stack(said, 1)[on], g[on], len(f["names"])


def main() -> None:
    parts, games = [], 0
    for spec in sys.argv[1:]:
        k, said, g, many = rows(spec)
        parts.append((k, said, g + games))
        games += many
    k, said, g = (np.concatenate(z) for z in zip(*parts))
    a = np.linalg.inv(k.T @ k)
    print(len(k), "decisions; worth more than a walk, thousandths of the result: a fight | a recruit | an end")
    for name, y in zip(TOLD, said.T):
        b = a @ (k.T @ y)
        r = k * (y - k @ b)[:, None]
        error = np.sqrt(((a @ np.stack([np.bincount(g, q) for q in r.T])) ** 2).sum(1))
        print(f"  {name:28s}" + " | ".join(f"{1000 * v:+7.1f} ± {1000 * e:4.1f}" for v, e in zip(b, error)))


if __name__ == "__main__":
    main()
