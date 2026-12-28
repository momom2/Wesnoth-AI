"""What the small loop's win estimate knows of the result at a side's first decision of each turn (rounds 609 to 1040, from the logs the
survey extracted: v by decision, the turn, each side's result)."""
from pathlib import Path

import numpy as np
import psutil

LOGS = Path("C:/Users/momom2/wesnoth_runs/surveys_20261228/logs")

psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
sums = {}
for p in sorted(LOGS.glob("r_*.npz")):
    if int(p.stem[2:6]) < 609:
        continue
    with np.load(p) as log:
        length, turn, v, past, result = (log[k] for k in ("s_T", "turn", "v", "s_past", "s_z"))
    side = np.repeat(np.arange(len(length)), length)
    new = np.ones(len(v), bool)
    new[1:] = (turn[1:] != turn[:-1]) | (side[1:] != side[:-1])
    for t in [*range(12), 15, 20, 30]:
        at = new & ~past[side] & (turn == t)
        z = result[side[at]]
        sums.setdefault(t, []).append((at.sum(), (v[at] ** 2).sum(), (v[at] * z).sum(), ((v[at] - z) ** 2).sum()))
print("turn  decisions  explained  slope of the result on the estimate")
for t, x in sums.items():
    n, square, product, error = np.array(x, float).sum(0)
    print(f"{t + 1:4d} {int(n):10d} {1 - error / n:10.1%} {product / square:8.3f}")
