"""subsample.py's question for whole turns: what leaving turns out of the backward pass costs in noise, when a turn is
the unit (the turn form computes a turn at once). A turn's squared size is the sum of its decisions' (|w| (1 - p))^2;
its cost is its rows: the board once, then about 80 rows a decision. A turn is kept with a chance in proportion to its
size over the root of its cost, and its gradient divided by that chance.

    python subsample_turns.py RUN FROM TO BY
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import psutil

psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
RUN = Path(sys.argv[1])
FROM, TO, BY = map(int, sys.argv[2:5])
BOARD, STEP = 450.0, 80.0            # rows of a turn's first decision and of each later one
LAMS = (1.0, 0.99, 0.97, 0.95)


def weights(v, z, lam):
    d = np.diff(np.append(v, z))
    out, later = np.zeros(len(v)), 0.0
    for t in range(len(v) - 1, -1, -1):
        later = d[t] + lam * later
        out[t] = later
    return out


size = {lam: [] for lam in LAMS}
one = {lam: [] for lam in LAMS}
cost = []
for k in range(FROM, TO, BY):
    for f in sorted((RUN / f"round_{k:04d}/games_self").glob("game_*.game.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as h:
            rec = json.loads(h.readline())
        d, w = rec["decisions"], rec["winner"]
        side_of = np.array([x["side"] for x in d])
        for side in (1, 2):
            i = np.flatnonzero(side_of == side)
            if len(i) < 2:
                continue
            z = 1.0 if w == side else -1.0 if w else 0.0
            v = np.array([d[j]["v"] for j in i])
            s = 1 - np.exp([d[j]["logp"] for j in i])
            turn = np.cumsum(np.append(0, np.diff(i) > 1))        # a side's decisions of one turn follow each other
            cost.append(BOARD + STEP * (np.bincount(turn) - 1))
            for lam in LAMS:
                g2 = (weights(v, z, lam) * s) ** 2
                size[lam].append(np.bincount(turn, weights=g2))
                one[lam].append(g2)
cost = np.concatenate(cost)
print(len(cost), "turns,", sum(len(x) for x in one[1.0]), "decisions")


def noise(g2, c, share):
    """The kept share's noise over the full pass's: q = min(1, a sqrt(g2 / c)) at the share of the cost."""
    r = np.sqrt(g2 / c)
    lo, hi = 1e-9, 1e12
    for _ in range(100):
        a = (lo * hi) ** 0.5
        if (np.minimum(1, a * r) * c).sum() > share * c.sum():
            hi = a
        else:
            lo = a
    q = np.maximum(np.minimum(1, hi * r), 1e-12)
    return float((g2 / q).sum() / g2.sum())


for lam in LAMS:
    t2, d2 = np.concatenate(size[lam]), np.concatenate(one[lam])
    print(f"lambda {lam}: noise over the full pass's, by the share of the cost kept: " + "; ".join(
        f"{share:.2f}: turns {noise(t2, cost, share):.3f}, decisions {noise(d2, np.ones(len(d2)), share):.3f}"
        for share in (0.7, 0.5, 0.35, 0.25, 0.15)))
