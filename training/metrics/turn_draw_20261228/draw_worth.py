"""What a weighted draw of the turns, or of whole game-sides, would be worth on a line's present rounds: the noise by the logs' weights and
moves, the time by the board rows that are left.

    draw_worth.py ROUNDS_DIR FIRST LAST FIXED_SECONDS LEARNING_SECONDS       (a round's time outside its learning, and its learning)
"""
import glob
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
FIRST_ROWS, MORE_ROWS, FLOOR = 700.0, 83.0, 0.1                            # board rows of a turn, of each further decision; the least chance


def turns_of(path):
    """Per game-side its turns' [the square of the weights times (1 - p) of the moves played, rows]."""
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    from wesnoth_ai.pg_loss import both_sides_estimates, lambda_weights
    with gzip.open(path, "rt", encoding="utf-8") as f:
        r = json.loads(f.read())
    d, sides = r["decisions"], []
    for side in (1, 2):
        own, other = ([(i, x["v"]) for i, x in enumerate(d) if (x["side"] == side) == mine and x.get("v") is not None] for mine in (True, False))
        if len(own) < 2:
            continue
        if r.get("decided") and not r.get("play_out"):
            z = r["decided"]["estimate"] * (1 if side == 1 else -1)
        else:
            z = 0.0 if r["winner"] not in (1, 2) else 1.0 if r["winner"] == side else -1.0
        w, p = np.array(lambda_weights(both_sides_estimates(own, other), z, 0.95)), np.exp([d[i]["logp"] for i, _ in own])
        turn = np.searchsorted([i for i, _ in other], [i for i, _ in own])
        noise = w ** 2 * (1 - p) ** 2
        sides.append([(noise[turn == t].sum(), FIRST_ROWS + MORE_ROWS * ((turn == t).sum() - 1)) for t in np.unique(turn)])
    return sides


def draw(noise, rows, share):
    """The noise's growth and the share of the rows, each unit drawn with the chance that is best for its noise and rows."""
    low, high, best = 0.0, 1e9, np.sqrt(noise / rows)
    for _ in range(80):
        chance = np.clip((low + high) / 2 * best, FLOOR, 1)
        low, high = ((low + high) / 2, high) if (chance * rows).sum() < share * rows.sum() else (low, (low + high) / 2)
    return (noise / chance).sum() / noise.sum(), (chance * rows).sum() / rows.sum()


if __name__ == "__main__":
    root, a, b, fixed, learning = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    files = [f for k in range(a, b + 1) for f in sorted(glob.glob(f"{root}/round_{k:04d}/games_self/**/*.game.jsonl.gz", recursive=True))]
    with ProcessPoolExecutor(3) as pool:
        sides = [s for of in pool.map(turns_of, files, chunksize=32) for s in of]
    turns, whole = np.array([t for s in sides for t in s]), np.array([np.sum(s, axis=0) for s in sides])
    print(f"rounds {a} to {b}: {len(files)} games, {len(sides)} game-sides, {len(turns)} turns; a round {fixed:.0f} s and {learning:.0f} s of learning")
    for name, units in (("turns", turns), ("whole game-sides", whole)):
        for share in (0.8, 0.7, 0.6, 0.5, 0.4):
            noise, left = draw(units[:, 0], units[:, 1], share)
            time = (fixed + left * learning) / (fixed + learning)
            print(f"  {name:16s} {share}: noise {noise:.3f}, time {time:.3f}, worth {1 / (noise * time):.3f}")
