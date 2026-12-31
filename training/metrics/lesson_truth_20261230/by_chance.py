"""Is a judge's word after an action right, whatever the action was? (README.md, "What a turn ended early is worth")

    python by_chance.py ROUND_FOLDER [ROUND_FOLDER ...] [--judge FILE.npz ...]

For each kind of action, by the chance that the player gave it: the judge's credit (its word after the action less the one before),
what changes until the next decision's word (only where the turn passes: the other side's view of the same board), and the game's
result less the word after the action. The last is 0 on average for a true judge, whatever was played, so where it is not the
credit is wrong by as much. All from the view of the side that acts, in thousandths of the result (a win is +1000, a loss
-1000), with the error of the mean over games. A round's judge is its critic/games.npz; --judge names other files, one a round.
"""
from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np

SUFFIX = ".game.jsonl.gz"
KINDS = (("end of turn", 3), ("move", 1), ("attack", 0), ("recruit", 2))
CHANCES = (0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95, 1.01)


def played(path: Path) -> Tuple[List[int], List[float], float]:
    """A game's actions by kind, their log probabilities, and side 1's result (a decided game's: what it was ended with)."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rec = json.loads(f.read())
    decided = rec.get("decided")
    size = 1.0 if not decided or decided["played_out"] else abs(decided["estimate"])
    return ([d["action"][1] for d in rec["decisions"]], [d["logp"] for d in rec["decisions"]],
            {1: size, 2: -size}.get(rec["winner"], 0.0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rounds", type=Path, nargs="+")
    ap.add_argument("--judge", type=Path, nargs="+")
    a = ap.parse_args()
    held, games = [], 0
    for folder, judge in zip(a.rounds, a.judge or [r / "critic/games.npz" for r in a.rounds], strict=True):
        with np.load(judge) as f:
            said = {k: f[k] for k in ("names", "game", "side", "critic", "after")}
        paths = [folder / "games_self" / (str(n).removesuffix(SUFFIX) + SUFFIX) for n in said["names"]]
        use = [i for i, p in enumerate(paths) if p.exists()]
        starts = np.searchsorted(said["game"], np.arange(len(paths) + 1))
        with ThreadPoolExecutor(3) as pool:
            for i, (kinds, logp, z) in zip(use, pool.map(played, [paths[i] for i in use])):
                at = slice(starts[i], starts[i + 1])
                sign = np.where(said["side"][at] == 1, 1.0, -1.0)
                before, after = said["critic"][at], said["after"][at]
                following = np.append(before[1:], z)
                held.append(np.stack([kinds, np.exp(logp), (after - before) * sign, (following - after) * sign, (z - after) * sign,
                                      np.full(len(kinds), games + i)]))
        games += len(paths)
    kind, chance, credit, passing, missing, game = np.concatenate(held, axis=1)
    game = game.astype(int)
    print(f"{len(np.unique(game))} games, {len(kind)} decisions")

    def mean(x: np.ndarray, on: np.ndarray) -> str:
        total, count = np.bincount(game[on], x[on], games), np.bincount(game[on], minlength=games)
        m = total.sum() / count.sum()
        return f"{1000 * m:+7.1f} ± {1000 * np.sqrt(((total - m * count) ** 2).sum()) / count.sum():4.1f}"

    for name, k in KINDS:
        print(name)
        for lo, hi in (*zip(CHANCES, CHANCES[1:]), (0.0, 0.95), (0.0, 1.01)):
            on = (kind == k) & (chance >= lo) & (chance < hi)
            if on.sum() >= 200:
                print(f"  chance {lo:4.2f} to {min(hi, 1.0):4.2f}: {on.sum():7d}; credit {mean(credit, on)}; until the next word "
                      f"{mean(passing, on)}; the result less the word after it {mean(missing, on)}")


if __name__ == "__main__":
    main()
