"""What a decision's credit is made of (lambda 0.95, both sides' estimates averaged), by what the later changes of the estimate happened
over, and how large the credits would be without the changes over fights.

    later_changes.py ROUNDS_DIR FIRST LAST [LAMBDA]        (a line's rounds: round_NNNN/games_self)
"""
import functools
import glob
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import psutil

CLASSES = ("the decision's own change", "own fights later", "own moves later", "own recruits later", "the own estimate over the enemy's turn",
           "the enemy's estimate over its fights", "the enemy's estimate over its other decisions", "the enemy's estimate over my turn", "the last estimate to the result")
OWN, FIGHT, MOVE, RECRUIT, WAIT, THEIR_FIGHT, THEIR_OTHER, SEEN, RESULT = range(len(CLASSES))
AFTER = {0: FIGHT, 1: MOVE, 2: RECRUIT}                                  # an action's kind, as the logs number it


def side_changes(record, side):
    """[decision, class]: the change of the averaged estimate from each of the side's decisions to its next, by what it happened over."""
    d = record["decisions"]
    own, other = ([i for i, x in enumerate(d) if (x["side"] == side) == mine and x.get("v") is not None] for mine in (True, False))
    if len(own) < 3:
        return None
    if record.get("decided") and not record.get("play_out"):
        z = record["decided"]["estimate"] * (1 if side == 1 else -1)
    else:
        z = 0.0 if record["winner"] not in (1, 2) else 1.0 if record["winner"] == side else -1.0
    before = np.searchsorted(other, own) - 1                              # the enemy's last decision before each own one
    v = [d[i]["v"] if b < 0 else 0.5 * (d[i]["v"] - d[other[b]]["v"]) for i, b in zip(own, before)]
    P = np.zeros((len(own), len(CLASSES)))
    P[-1, RESULT] = z - v[-1]
    for t, (i, j) in enumerate(zip(own, own[1:])):
        a, b = before[t], before[t + 1]
        if a == b:
            P[t, AFTER.get(d[i]["action"][1] if d[i].get("action") else 3, WAIT)] = v[t + 1] - v[t]
        elif a < 0:
            P[t, WAIT] = v[t + 1] - v[t]
        else:
            P[t, WAIT] = 0.5 * (d[j]["v"] - d[i]["v"])
            for q in range(a, b):
                act = d[other[q]].get("action")
                P[t, SEEN if q == a else THEIR_FIGHT if act and act[1] == 0 else THEIR_OTHER] -= 0.5 * (d[other[q + 1]]["v"] - d[other[q]]["v"])
    return P


def credit_parts(path, lam):
    """The sum over a game's decisions of the products of the credit's parts, and the decisions."""
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        record = json.loads(f.read())
    C, n = np.zeros((len(CLASSES),) * 2), 0
    for P in (side_changes(record, side) for side in (1, 2)):
        if P is None:
            continue
        W, later = np.zeros_like(P), np.zeros(len(CLASSES))
        for t in range(len(P) - 1, -1, -1):
            W[t] = later
            W[t, OWN] = P[t].sum()
            later = lam * (later + P[t])
        C, n = C + W.T @ W, n + len(P)
    return C, n


if __name__ == "__main__":
    root, a, b, lam = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 0.95
    files = [f for k in range(a, b + 1) for f in sorted(glob.glob(f"{root}/round_{k:04d}/games_self/**/*.game.jsonl.gz", recursive=True))]
    with ProcessPoolExecutor(3) as pool:
        got = list(pool.map(functools.partial(credit_parts, lam=lam), files, chunksize=32))
    n = sum(g[1] for g in got)
    C = sum(g[0] for g in got) / n
    print(f"rounds {a} to {b}, {len(files)} games, {n} decisions: a credit's mean square {C.sum():.4f} at lambda {lam}")
    for i, name in enumerate(CLASSES):
        print(f"  {name:48s} its own square {C[i, i] / C.sum():6.3f} of that; the credits' square without it {1 - (2 * C[i].sum() - C[i, i]) / C.sum():6.3f}")
    for name, drop in (("the own fights later", [FIGHT]), ("both sides' fights", [FIGHT, THEIR_FIGHT]), ("both sides' fights and my turn as the enemy sees it", [FIGHT, THEIR_FIGHT, SEEN])):
        keep = [i for i in range(len(CLASSES)) if i not in drop]
        print(f"  without {name}: {C[np.ix_(keep, keep)].sum() / C.sum():.3f} times")
