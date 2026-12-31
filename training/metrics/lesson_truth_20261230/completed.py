"""A word completed by what the rest of the turn adds (README, "A word completed by what the rest of the turn adds"; rejected).

    python completed.py OUT.npz [--told-from GAMES[,GAMES]=JUDGE.npz] GAMES[,GAMES]=JUDGE.npz

JUDGE.npz holds a judge's words right after each move that was played and each that was drawn beside it. The move played is one of
the 1 + M draws at random. So how the word changes from there to the turn's end, on the moves played, tells by least squares what
the rest of the turn adds after a choice, more or less than after the decision's other draws. Nine numbers tell it: for each kind
of move (a fight, a walk, a recruit) one times how far its word is above the draws' mean and one times the same summed over its
unit's draws (the recruits together), its sign turned; and how much more follows on a fight, a recruit and an end of the turn
than on a walk. All are taken less their mean over the draws, so they tell nothing of the position. OUT.npz is the same file with
the completed words in it.
"""
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SUFFIX, FIGHT, WALK, RECRUIT, END = ".game.jsonl.gz", 0, 1, 2, 3
NAMES = ("fight's word", "walk's word", "recruit's word", "fight's unit", "walk's unit", "recruits", "a fight", "a recruit",
         "an end")


def choices(path):
    """(the moves played, those drawn beside them, the sides, whether a turn ends there, how the game ended)"""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        r = json.load(f)
    d = r["decisions"]
    beside = [(i, *x) for i, q in enumerate(d) for x in q.get("beside") or ()]
    side = np.array([q["side"] for q in d], np.int8)
    over = np.array([q["action"][1] == END and not q["refused"] for q in d])
    last = np.r_[(side[1:] != side[:-1]) | over[:-1], True]
    return np.array([q["action"] for q in d], np.int32), np.array(beside, np.int32).reshape(-1, 6), side, last, r["ended_by"]


def read(spec):
    """(the judge's file, the moves played, the moves drawn, each decision's last of its turn, whether the turn was cut short)"""
    folders, _, judge = spec.partition("=")
    f = dict(np.load(judge))
    where = {p.name.removesuffix(SUFFIX): p for d in folders.split(",") for p in Path(d).glob("*" + SUFFIX)}
    with ProcessPoolExecutor(3) as pool:
        got = list(pool.map(choices, [where[str(n)] for n in f["names"]], chunksize=20))
    first = np.cumsum([0, *(len(g[0]) for g in got[:-1])])
    played = np.concatenate([g[0] for g in got])
    drawn = np.concatenate([np.c_[g[1][:, :1] + a, g[1][:, 1:]] for a, g in zip(first, got)])
    if len(played) != len(f["after"]) or len(drawn) != len(f["beside"]):
        raise ValueError(f"{judge} was not made from these games")
    ends = np.flatnonzero(np.concatenate([g[3] for g in got]))
    stop = ends[np.searchsorted(ends, np.arange(len(played)))]
    final = stop == (first + [len(g[0]) for g in got] - 1)[f["game"]]
    killed = np.array([g[4] == "leader_killed" for g in got])[f["game"]]
    return f, played, drawn, stop, final & ~killed


def numbers(f, played, drawn):
    """For the moves played, then for the drawn ones: the decision, how often it was drawn, the word for the side to move, how far
    that is above the draws' mean, its unit's sum (sign turned), its kind; then each decision's sign and its number of draws."""
    count = len(played)
    sign = np.where(f["side"] == 1, 1.0, -1.0)
    cell = np.r_[np.arange(count), drawn[:, 0]]
    n = np.r_[np.ones(count), drawn[:, 5]].astype(float)
    word = np.r_[f["after"], f["beside"]].astype(float) * sign[cell]
    act = np.r_[played, drawn[:, 1:5]]
    total = np.bincount(cell, n, count)
    x = word - (np.bincount(cell, n * word, count) / total)[cell]
    unit = np.where(act[:, 1] < RECRUIT, act[:, 0], 4000 + act[:, 1])
    _, group = np.unique(cell.astype(np.int64) * 4096 + unit, return_inverse=True)
    return cell, n, word, x, -np.bincount(group, n * x)[group] / total[cell], act[:, 1], sign, total


def facts(cell, n, x, unit, kind, total):
    """The nine numbers of each draw, less their mean over the decision's draws."""
    f = np.stack([*(x * (kind == k) for k in (FIGHT, WALK, RECRUIT)), *(unit * (kind == k) for k in (FIGHT, WALK, RECRUIT)),
                  *(1.0 * (kind == k) for k in (FIGHT, RECRUIT, END))], 1)
    return f - np.stack([np.bincount(cell, n * c, len(total)) / total for c in f.T], 1)[cell]


def told(spec, say=True):
    """(what each of the nine is worth, and what `spec` holds)"""
    f, played, drawn, stop, cut = read(spec)
    cell, n, word, x, unit, kind, sign, total = numbers(f, played, drawn)
    count = len(played)
    on = (total > 1) & ~cut
    later = f["after"].astype(float)[stop] * sign - word[:count]
    every = facts(cell, n, x, unit, kind, total)
    a, y, g = every[:count][on], later[on], f["game"][on]
    square = a.T @ a
    b = np.linalg.solve(square, a.T @ y)
    r = a * (y - a @ b)[:, None]
    by_game = np.stack([np.bincount(g, q) for q in r.T], 1)
    error = np.sqrt((np.linalg.solve(square, by_game.T) ** 2).sum(1))
    if say:
        print(f"{on.sum()} moves played:", "; ".join(f"{w} {v:+.3f} ± {e:.3f}" for w, v, e in zip(NAMES, b, error)), flush=True)
    return b, (f, cell, word, every, sign)


def main() -> None:
    args = sys.argv[1:]
    out, source = args.pop(0), None
    if args[0] == "--told-from":
        source, args = args[1], args[2:]
    b, had = told(source or args[0])
    if source:
        _, had = told(args[0])
    f, cell, word, every, sign = had
    done, count = (word + every @ b).clip(-1, 1) * sign[cell], len(f["after"])
    f["after"], f["beside"] = done[:count].astype(np.float32), done[count:].astype(np.float32)
    np.savez(out, **f)
    print("written:", out, len(f["names"]), "games")


if __name__ == "__main__":
    main()
