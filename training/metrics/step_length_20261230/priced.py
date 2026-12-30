"""What the flattening of flatten.py costs by the lesson: the slope of the expected result along the mean law's change, from the line's stored games.

    python priced.py FLATTEN.npz GAMES_ROOT FIRST LAST OUT.npz

For each decision of a round's self-play games f = the mean law's relative change in the cell of its entropy and its move's probability (0 on the
average over the law, by construction). Elo = 347 x the mean over game-sides of the sum of w f, w the lesson's weights at lambda. Beside it the slope
along a sharper law (log p + H)."""

import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import psutil

REPO = str(Path(__file__).resolve().parents[3])
LAMS = (0.9, 0.95, 0.97, 0.99, 1.0)


def of_game(args):
    path, flat = args
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    sys.path.insert(0, REPO)
    from wesnoth_ai.pg_loss import both_sides_estimates, lambda_weights

    z = np.load(flat)
    H_EDGES, P_EDGES = z["H_EDGES"], z["P_EDGES"]
    f = np.where(z["table"][1] > 0, z["table"][0] / np.maximum(z["table"][1], 1e-12), 0.0)  # [scale, H bin, p bin]
    r = json.loads(gzip.open(path, "rt", encoding="utf-8").read())
    d = [x for x in r["decisions"] if x.get("v") is not None]
    out = []
    for side in (1, 2):
        own = [(i, x["v"]) for i, x in enumerate(d) if x["side"] == side]
        other = [(i, x["v"]) for i, x in enumerate(d) if x["side"] != side]
        if not own:
            continue
        won = 0.0 if r["winner"] not in (1, 2) else (1.0 if r["winner"] == side else -1.0)
        lp, H = np.array([d[i]["logp"] for i, _ in own]), np.array([d[i]["H"] for i, _ in own])
        g = f[:, np.searchsorted(H_EDGES, H), np.searchsorted(P_EDGES, lp)]  # [scale, decisions]
        v = both_sides_estimates(own, other)
        w = np.stack([np.asarray(lambda_weights(v, won, lam)) for lam in LAMS])  # [lam, decisions]
        out.append(np.concatenate([(w @ g.T).ravel(), w @ (lp + H), [len(own)], (g**2).sum(1), g.sum(1)]))
    return out


if __name__ == "__main__":
    flat, root, first, last, to = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    S = len(np.load(flat)["scales"])
    L = len(LAMS)
    rows = []
    with ProcessPoolExecutor(3) as pool:
        for k in range(first, last + 1):
            files = sorted((root / f"round_{k:04d}/games_self").glob("*.game.jsonl.gz"))
            a = np.array([x for g in pool.map(of_game, [(str(p), flat) for p in files], chunksize=8) for x in g])
            rows.append([len(a), *(347 * a.mean(0)), *(347 * a.std(0) / len(a) ** 0.5)])
            print(k, len(files), "games", flush=True)
    x = np.array(rows)
    np.savez(to, rows=x)
    n = (x.shape[1] - 1) // 2
    w = 1 / x[:, 1 + n :] ** 2
    m, e = (x[:, 1 : 1 + n] * w).sum(0) / w.sum(0), w.sum(0) ** -0.5
    for s, scale in enumerate(np.load(flat)["scales"]):
        print(f"scale {scale}: " + ", ".join(f"lambda {lam} {m[i * S + s]:+.1f} ± {e[i * S + s]:.1f}" for i, lam in enumerate(LAMS)) + " Elo")
    print("a sharper law, a unit of inverse temperature: " + ", ".join(f"{lam} {m[L * S + i]:+.0f} ± {e[L * S + i]:.0f}" for i, lam in enumerate(LAMS)))
    print(
        f"decisions a side {m[L * S + L] / 347:.0f}, f squared a side "
        + ", ".join(f"{v / 347:.3f}" for v in m[L * S + L + 1 : L * S + L + 1 + S])
        + ", f a side "
        + ", ".join(f"{v / 347:.3f}" for v in m[L * S + L + 1 + S :])
    )
