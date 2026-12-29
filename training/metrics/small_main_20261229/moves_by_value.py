"""Moves, attacks and recruits per own turn, from turn 7 on, by the mover's win estimate at the turn's first decision, over a
loop's self-play games (docs/small_main_prereg_20261229.md, "The quick win").

    python moves_by_value.py RUN_DIR FIRST-LAST ...      (processor; the first 400 games of each round)
"""
import gzip
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

EDGES = np.array([-1.01, -0.9, -0.6, -0.2, 0.2, 0.6, 0.9, 1.01])
KINDS = ("attacks", "moves", "recruits")                    # a decision's kind is its action's second number; 3 ends the turn
FROM_TURN = 7


def tally(path):
    """[bin of the estimate, (turns, attacks, moves, recruits)] of a game."""
    import psutil
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if sys.platform == "win32" else 19)
    game = json.loads(gzip.open(path, "rt", encoding="utf-8").read())
    out, turns, at, last, ended = np.zeros((len(EDGES) - 1, 4)), Counter(), 0, None, True
    for d in game["decisions"]:
        if ended or d["side"] != last:                      # a new turn
            last, ended = d["side"], False
            turns[last] += 1
            at = int(np.searchsorted(EDGES, d["v"], side="right") - 1)
            if turns[last] >= FROM_TURN:
                out[at, 0] += 1
        kind = d["action"][1]
        ended = kind == 3 and not d.get("refused")
        if kind < 3 and not d.get("refused") and turns[last] >= FROM_TURN:
            out[at, 1 + kind] += 1
    return out


if __name__ == "__main__":
    run = Path(sys.argv[1])
    print("estimate at the turn's start:", " | ".join(f"{a:.1f} to {b:.1f}" for a, b in zip(EDGES[:-1], EDGES[1:])))
    with ProcessPoolExecutor(3) as pool:
        for span in sys.argv[2:]:
            first, last = (int(x) for x in span.split("-"))
            files = [p for k in range(first, last + 1)
                     for p in sorted((run / f"round_{k:04d}/games_self").glob("*.game.jsonl.gz"))[:400]]
            games = np.array(list(pool.map(tally, files, chunksize=20)))
            turns = np.maximum(games[:, :, 0].sum(0), 1)
            for j, kind in enumerate(KINDS, 1):
                mean = games[:, :, j].sum(0) / turns
                error = np.sqrt(((games[:, :, j] - mean * games[:, :, 0]) ** 2).sum(0)) / turns
                print(f"rounds {span:6s} {kind:8s}", " | ".join(f"{m:5.2f} +- {e:.2f}" for m, e in zip(mean, error)), flush=True)
