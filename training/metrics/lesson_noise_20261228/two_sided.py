"""How much of the noise in the self-play weights goes when the baseline also uses the other side's last logged estimate?
Stored games of the small network against itself (rounds 800-1027), CPU only, logged numbers only."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import psutil

psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
RUN = Path("C:/Users/momom2/wesnoth_runs/simple_loop")
rounds = range(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
sides = []          # per game-side: v_own [T], v_opp_last [T], v_own at the turn's start [T], H [T], first-of-turn [T], z, game
g = 0
for k in rounds:
    for f in sorted((RUN / f"round_{k:04d}/games_self").glob("game_*.game.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as h:
            rec = json.loads(h.readline())
        if "decisions" not in rec:
            continue
        d = rec["decisions"]
        w = rec.get("winner")
        g += 1
        s = np.array([x["side"] for x in d])
        v = np.array([x["v"] for x in d], float)
        H = np.array([x["H"] for x in d], float)
        for side in (1, 2):
            i = np.flatnonzero(s == side)
            if len(i) == 0:
                continue
            z = 0.0 if w in (0, None) else (1.0 if w == side else -1.0)
            opp, start, first = np.zeros(len(i)), np.zeros(len(i)), np.zeros(len(i), bool)
            last_opp, turn_v = np.nan, v[i[0]]
            for n, j in enumerate(i):
                if j == 0 or s[j - 1] != side:              # the first decision of a turn
                    first[n] = True
                    last_opp = -v[j - 1] if j else np.nan
                    turn_v = v[j]
                opp[n], start[n] = last_opp, turn_v
            sides.append((v[i], opp, start, H[i], first, z, g))
print(len(sides), "game-sides", g, "games")


def logit(x):
    p = np.clip((x + 1) / 2, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


decided = [q for q in sides if q[5] != 0]
print("decided sides", len(decided))
half = {q[6] for q in decided if q[6] % 2}


def design(q, cols):
    v, opp, start, H, first, z, _ = q
    o = np.where(np.isnan(opp), v, opp)
    own, op, st = logit(v), logit(o), logit(start)
    have = (~np.isnan(opp)).astype(float)
    full = {"own": own, "opp": op * have + own * (1 - have), "start": st, "one": np.ones(len(v)),
            "game": np.minimum(np.arange(len(v)) / 200.0, 2.0) * own}
    return np.stack([full[c] for c in cols], 1)


def fit(cols, train):
    X = np.concatenate([design(q, cols) for q in train])
    y = np.concatenate([np.full(len(q[0]), (q[5] + 1) / 2) for q in train])
    b = np.zeros(X.shape[1])
    for _ in range(25):                                      # Newton
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        b += np.linalg.solve(X.T @ (X * W[:, None]) + 1e-6 * np.eye(len(b)), X.T @ (y - p))
    return b


def weights(b, z, lam):
    out, after, later = np.zeros(len(b)), z, 0.0
    for t in range(len(b) - 1, -1, -1):
        later = (after - b[t]) + lam * later
        out[t] = later
        after = b[t]
    return out


SETS = {"own estimate as logged": None, "own, rescaled": ["own", "one"], "own + turn's start": ["own", "start", "one"],
        "own + the other side's": ["own", "opp", "one"], "own + other's + turn's start": ["own", "opp", "start", "one"]}
base = {}
for name, cols in SETS.items():
    tot = {}
    for train_odd in (True, False):                          # fitted on one half of the games, read on the other
        train = [q for q in decided if (q[6] in half) == train_odd]
        test = [q for q in sides if (q[6] in half) != train_odd]
        b = None if cols is None else fit(cols, train)
        for q in test:
            est = q[0] if cols is None else 2 / (1 + np.exp(-design(q, cols) @ b)) - 1
            for lam in (1.0, 0.99, 0.97, 0.95, 0.9):
                w = weights(est, q[5], lam)
                a = tot.setdefault(lam, [])
                a.append((np.sum(q[3] * w * w), np.sum(q[3]), np.sum(w * w), len(w), q[6]))
    line = []
    for lam, a in tot.items():
        a = np.array(a)
        m = a[:, 0].sum() / a[:, 1].sum()
        base.setdefault(lam, m)
        line.append(f"lam {lam}: {m:.4f} ({m / base[lam]:.3f})")
    print(f"{name:32s} mean squared weight, by entropy (share of the first): " + "  ".join(line),
          "" if b is None else f" coefficients {np.round(b, 3)}")
