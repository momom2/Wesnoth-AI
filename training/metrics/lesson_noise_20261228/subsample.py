"""How much of the pass goes to decisions that carry almost no gradient: the squared size of a decision's term by a
proxy, |w| * |e_a - p| in the logits' space (between (1-p_a) and sqrt(2)(1-p_a)), and what unbiased sampling of
decisions would cost in noise at a given share of them."""
import gzip
import json
import sys
from pathlib import Path
import numpy as np
import psutil
psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
RUN = Path(sys.argv[1])
FROM, TO, BY = map(int, sys.argv[2:5])


def lam_w(v, z, lam):
    x = np.append(v, z)
    d = np.diff(x)
    out = np.zeros(len(v))
    a = 0.0
    for t in range(len(v) - 1, -1, -1):
        a = d[t] + lam * a
        out[t] = a
    return out


P, W, V, Z, N, H = [], {1.0: [], 0.99: [], 0.97: [], 0.95: [], 0.9: []}, [], [], [], []
games = sides = 0
for k in range(FROM, TO, BY):
    for f in sorted((RUN / f"round_{k:04d}/games_self").glob("game_*.game.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as h:
            rec = json.loads(h.readline())
        d, w = rec["decisions"], rec["winner"]
        games += 1
        for side in (1, 2):
            mine = [x for x in d if x["side"] == side]
            if len(mine) < 2:
                continue
            sides += 1
            z = 1.0 if w == side else -1.0 if w else 0.0
            v = np.array([x["v"] for x in mine])
            for lam in W:
                W[lam].append(lam_w(v, z, lam))
            P.append(np.exp([x["logp"] for x in mine]))
            H.append([x["H"] for x in mine])
P, H = np.concatenate(P), np.concatenate(H)
print(games, "games", sides, "game-sides", len(P), "decisions;", "p of the action taken over 0.99:", round(float((P > .99).mean()), 3),
      "over 0.9:", round(float((P > .9).mean()), 3), "median p", round(float(np.median(P)), 3), "mean entropy", round(float(H.mean()), 3))
s = 1 - P                                                           # the score's size in the logits, up to a factor in [1, sqrt 2]
for lam in W:
    w = np.abs(np.concatenate(W[lam]))
    g = w * s
    line = []
    for share in (0.5, 0.35, 0.25, 0.2, 0.15, 0.1, 0.05):
        lo, hi = 0.0, 1e9                                          # q = min(1, c g), c so that the mean of q is the share
        for _ in range(80):
            c = (lo * hi) ** .5 if lo > 0 else hi / 2
            c = (lo + hi) / 2 if lo == 0 else c
            if np.minimum(1, c * g).mean() > share:
                hi = c
            else:
                lo = c if c > 0 else 1e-9
        q = np.maximum(np.minimum(1, hi * g), 1e-12)
        line.append(f"{share:.2f}: {float((g * g / q).sum() / (g * g).sum()):.3f}")
    print(f"lambda {lam}: E g2 / (E|g|)2 = {float((g*g).mean() / g.mean()**2):.2f};  noise at a share of the decisions, over the full pass's:", "; ".join(line))
    # by the score alone (no use of the weight), for comparison
g = s
print("by the score alone:", round(float((g * g).mean() / g.mean() ** 2), 2))
