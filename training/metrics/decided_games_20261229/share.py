"""How much of a round's games lies after both players' estimates have agreed on the winner, and how often they are wrong.

    python share.py RUN FIRST LAST        the games of a self-play run's rounds, RUN/round_NNNN/games_self and games_past

The verdict falls with the first decision at which the mean of both sides' latest logged estimates passes the threshold.
"""
import glob
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

THRESHOLDS = (0.8, 0.85, 0.9, 0.95, 0.98)


def read(path):
    """The mean estimate at each decision in side 1's view, and side 1's result."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rec = json.loads(f.readline())
    side = np.array([1 if d["side"] == 1 else -1 for d in rec["decisions"]])
    v, latest, both = np.array([d["v"] for d in rec["decisions"]]) * side, {}, np.empty(len(side))
    for i, s in enumerate(side):
        both[i] = (v[i] + latest.get(-s, v[i])) / 2
        latest[s] = v[i]
    return both, {1: 1, 2: -1}.get(rec["winner"], 0)


def main(run, first, last):
    for kind in ("games_self", "games_past"):
        paths = [p for r in range(first, last + 1) for p in sorted(glob.glob(f"{run}/round_{r:04d}/{kind}/*.game.jsonl.gz"))]
        if not paths:
            continue
        with ProcessPoolExecutor(2) as pool:
            games = list(pool.map(read, paths, chunksize=16))
        long = np.array([len(both) for both, _ in games])
        print(f"{kind}: {len(games)} games, {long.mean():.0f} decisions a game, 99th percentile {np.percentile(long, 99):.0f}")
        for t in THRESHOLDS:
            hits = [(np.flatnonzero(np.abs(both) > t), both, z) for both, z in games]
            left = np.array([h[0] + 1 if len(h) else len(both) for h, both, _ in hits])
            ended = sum(len(h) > 0 for h, _, _ in hits)
            wrong = sum(np.sign(both[h[0]]) != z for h, both, z in hits if len(h))
            print(f"  past {t}: {ended / len(games):.3f} of the games; {1 - left.sum() / long.sum():.3f} of the decisions come after; "
                  f"wrong {wrong / ended:.4f} ± {np.sqrt(wrong) / ended:.4f}; 99th percentile of what is left "
                  f"{np.percentile(left, 99):.0f}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
