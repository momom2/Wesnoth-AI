"""How much of a game's result its setup alone tells, by the small loop's games against itself (rounds 609 to 1040): a ridge on
indicator columns, read on games it was not fitted on. First for both factions and leaders, then for what one side knows at its first
decision: the map, its side, its own faction and leader (the other's faction is hidden).

    python setups.py [ROWS.json]       the games' setups and results are kept there
"""
import json
import sys
from pathlib import Path

import numpy as np
import psutil
from scipy import sparse
from scipy.sparse.linalg import spsolve

LOOP = Path("C:/Users/momom2/wesnoth_runs/simple_loop")


def games() -> list:
    """(map, side 1's faction and leader, side 2's, the result from side 1's view) of each game."""
    out = []
    for k in range(609, 1041):
        for p in sorted((LOOP / f"round_{k:04d}" / "games_self").glob("game_*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            if d["outcome_a"] in ("win", "loss"):
                a, b = ("a", "b") if d["side_a"] == 1 else ("b", "a")
                won = (d["outcome_a"] == "win") == (a == "a")
                out.append([d["scenario_id"], d[f"faction_{a}"], d[f"leader_{a}"], d[f"faction_{b}"], d[f"leader_{b}"], 1 if won else -1])
    return out


def explained(columns: list, z: np.ndarray, fold: np.ndarray) -> tuple:
    """The best share of z's square explained on held-out folds over a few ridges, with the number of columns."""
    n = len(z)
    blocks = [sparse.csr_matrix(np.ones((n, 1)))]
    for keys in columns:
        u, i = np.unique(np.array(keys), return_inverse=True)
        blocks.append(sparse.csr_matrix((np.ones(n), (np.arange(n), i)), (n, len(u))))
    X, best = sparse.hstack(blocks).tocsr(), -9.0
    for ridge in (10.0, 30.0, 100.0, 300.0):
        guess = np.zeros(n)
        for f in range(5):
            A = X[fold != f]
            guess[fold == f] = X[fold == f] @ spsolve((A.T @ A + sparse.identity(X.shape[1]) * ridge).tocsc(), A.T @ z[fold != f])
        best = max(best, 1 - ((z - guess) ** 2).mean() / (z ** 2).mean())
    return best, X.shape[1]


def main() -> None:
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    kept = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    rows = json.loads(kept.read_text(encoding="utf-8")) if kept and kept.exists() else games()
    if kept and not kept.exists():
        kept.write_text(json.dumps(rows), encoding="utf-8")
    z = np.array([r[5] for r in rows], float)
    fold = np.random.default_rng(0).integers(0, 5, len(rows))
    print(f"{len(rows)} games, side 1 wins {(z.mean() + 1) / 2:.1%}")
    maps, both = [r[0] for r in rows], [r[1] + "|" + r[3] for r in rows]
    for name, columns in {"the map": [maps], "both factions": [both], "the map and both factions": [maps, both],
                          "and which factions on which map": [maps, both, [m + "|" + f for m, f in zip(maps, both)]]}.items():
        share, width = explained(columns, z, fold)
        print(f"{name:34s} {width:5d} columns: explains {share:.1%}")
    own = [(r[0] + "|1", r[1] + "|1", r[2]) for r in rows] + [(r[0] + "|2", r[3] + "|2", r[4]) for r in rows]
    place, faction = [m for m, _, _ in own], [f for _, f, _ in own]
    pair = [m + f for m, f, _ in own]
    for name, columns in {"one side: map and side": [place], "own faction and side": [faction], "map, side, own faction": [place, faction, pair],
                          "and its leader": [place, faction, pair, [m + w for m, _, w in own]]}.items():
        share, width = explained(columns, np.concatenate([z, -z]), np.tile(fold, 2))
        print(f"{name:34s} {width:5d} columns: explains {share:.1%}")
    for f in sorted({r[1] for r in rows}):
        first, second = np.mean([r[5] for r in rows if r[1] == f]), np.mean([-r[5] for r in rows if r[3] == f])
        print(f"{f:18s} wins {(first + 1) / 2:.1%} as side 1, {(second + 1) / 2:.1%} as side 2")


if __name__ == "__main__":
    main()
