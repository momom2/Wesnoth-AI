"""Which baseline makes sampled decisions cheapest? The weight w = A (GAE at lambda, from the logged estimates) keeps the
gradient's mean for any baseline that is a function of the history alone. Drawn with probability in proportion to |w|(1-p),
the noise at a budget goes with E|s||w - c|, least at c = the conditional median of A. Fitted on some rounds, read on others."""
import gzip
import json
from pathlib import Path
import numpy as np
import psutil
psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
RUN = Path("C:/Users/momom2/wesnoth_runs/simple_loop")
LAMS = (1.0, 0.99, 0.97, 0.95)


def lam_w(v, z, lam):
    x = np.append(v, z)
    d = np.diff(x)
    out = np.zeros(len(v))
    a = 0.0
    for t in range(len(v) - 1, -1, -1):
        a = d[t] + lam * a
        out[t] = a
    return out


def read(rounds):
    P, V, T, W = [], [], [], {row: [] for row in LAMS}
    for k in rounds:
        for f in sorted((RUN / f"round_{k:04d}/games_self").glob("game_*.game.jsonl.gz")):
            with gzip.open(f, "rt", encoding="utf-8") as h:
                rec = json.loads(h.readline())
            for side in (1, 2):
                mine = [x for x in rec["decisions"] if x["side"] == side]
                if len(mine) < 2:
                    continue
                z = 1.0 if rec["winner"] == side else -1.0 if rec["winner"] else 0.0
                v = np.array([x["v"] for x in mine])
                for row in LAMS:
                    W[row].append(lam_w(v, z, row))
                V.append(v)
                T.append(np.arange(len(v)))
                P.append(np.exp([x["logp"] for x in mine]))
    return np.concatenate(P), np.concatenate(V), np.concatenate(T), {row: np.concatenate(w) for row, w in W.items()}


def noise(g, share, floor=0.0):
    lo, hi = 1e-9, 1e9
    for _ in range(100):
        c = (lo * hi) ** .5
        if np.clip(c * g, floor, 1).mean() > share:
            hi = c
        else:
            lo = c
    q = np.maximum(np.clip(hi * g, floor, 1), 1e-12)
    return float((g * g / q).sum())


fit, test = read(range(800, 1024, 28)), read(range(814, 1024, 28))
print("decisions fitted on", len(fit[0]), "read on", len(test[0]))
s = 1 - test[0]
edges = np.quantile(fit[1], np.linspace(0, 1, 41)[1:-1])
bf, bt = np.digitize(fit[1], edges), np.digitize(test[1], edges)
for row in LAMS:
    A, At = fit[3][row], test[3][row]
    sf = 1 - fit[0]
    med = np.zeros(40)
    for b in range(40):
        a, w = A[bf == b], sf[bf == b]
        o = np.argsort(a)
        cw = np.cumsum(w[o])
        med[b] = a[o][np.searchsorted(cw, cw[-1] / 2)]
    print(f"lambda {row}: median of A by the estimate's fortieths (every fifth):", np.round(med[::5], 3), "last", round(float(med[-1]), 3))
    full = float((s * s * At * At).sum())
    for alpha in (0.0, 0.5, 1.0):
        g = s * np.abs(At - alpha * med[bt])
        print(f"   {alpha:.1f} of the median: all decisions {float((g * g).sum()) / full:.3f};", "; ".join(
            f"{share:.2f}: {noise(g, share) / full:.3f}" for share in (0.5, 0.35, 0.25, 0.2, 0.15, 0.1, 0.05)))
