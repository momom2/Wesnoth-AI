"""What a lesson promises for a sharper law alone, from a run's stored games: the slope of the expected result along the law's
inverse temperature b, whose score at a move played is log pi + H, and what a unit of b costs (the variance of log pi).

    python sharper.py RUN FIRST LAST OUT.npz"""
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import psutil
REPO = str(Path(__file__).resolve().parents[3])
LAMS = (0.9, 0.95, 0.97, 0.99, 1.0)


def of_game(path):
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    sys.path.insert(0, REPO)
    from wesnoth_ai.pg_loss import both_sides_estimates, lambda_weights
    r = json.loads(gzip.open(path, "rt", encoding="utf-8").read())
    d = [x for x in r["decisions"] if x.get("v") is not None]
    out = []
    for side in (1, 2):
        own = [(i, x["v"]) for i, x in enumerate(d) if x["side"] == side]
        other = [(i, x["v"]) for i, x in enumerate(d) if x["side"] != side]
        if not own:
            continue
        z = 0.0 if r["winner"] not in (1, 2) else (1.0 if r["winner"] == side else -1.0)
        s = np.array([d[i]["logp"] + d[i]["H"] for i, _ in own])
        v = both_sides_estimates(own, other)
        out.append([float(np.dot(lambda_weights(v, z, lam), s)) for lam in LAMS] + [float((s ** 2).sum()), len(own), sum(d[i]["H"] for i, _ in own)])
    return out


if __name__ == "__main__":
    run, first, last = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    rows = []
    with ProcessPoolExecutor(3) as pool:
        for k in range(first, last + 1):
            files = sorted((run / f"round_{k:04d}/games_self").glob("*.game.jsonl.gz"))
            a = np.array([x for g in pool.map(of_game, files, chunksize=8) for x in g])
            rows.append([k, *(347 * a[:, :5].mean(0)), *(347 * a[:, :5].std(0) / len(a) ** 0.5), a[:, 5].sum() / a[:, 6].sum(), a[:, 7].sum() / a[:, 6].sum(), a[:, 6].mean()])
    x = np.array(rows)
    np.savez(sys.argv[4], rows=x)
    for lo in range(0, len(x), max(1, len(x) // 4)):
        y = x[lo:lo + max(1, len(x) // 4)]
        w = 1 / y[:, 6:11] ** 2
        m, e = (y[:, 1:6] * w).sum(0) / w.sum(0), w.sum(0) ** -0.5
        print(f"rounds {int(y[0, 0])}-{int(y[-1, 0])}: Elo a unit of b, lambda " + ", ".join(f"{lam}: {a:+.0f} ± {b:.0f}" for lam, a, b in zip(LAMS, m, e))
              + f"; Var {y[:, 11].mean():.3f}, H {y[:, 12].mean():.3f}, {y[:, 13].mean():.0f} decisions")
    w = 1 / x[:, 6:11] ** 2
    m, e = (x[:, 1:6] * w).sum(0) / w.sum(0), w.sum(0) ** -0.5
    print("all: " + ", ".join(f"{lam}: {a:+.0f} ± {b:.0f}" for lam, a, b in zip(LAMS, m, e)))
