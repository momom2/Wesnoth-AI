"""Where the changes of the logged estimate happen: by the kind of decision, and how much of them comes back (noise of the estimate)."""
import gzip
import json
import sys
from pathlib import Path
import numpy as np
import psutil
psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
RUN = Path("C:/Users/momom2/wesnoth_runs/simple_loop")
KIND = {0: "attack", 1: "move", 2: "recruit", 3: "end of turn"}
sq, n, sd, rows, H2 = {}, {}, {}, [], {}
games = 0
for k in range(800, 1028, int(sys.argv[1])):
    for f in sorted((RUN / f"round_{k:04d}/games_self").glob("game_*.game.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as h:
            rec = json.loads(h.readline())
        d, w = rec["decisions"], rec["winner"]
        games += 1
        for side in (1, 2):
            mine = [x for x in d if x["side"] == side]
            if len(mine) < 2:
                continue
            v = np.array([x["v"] for x in mine] + [1.0 if w == side else -1.0 if w else 0.0])
            kind = np.array([x["action"][1] if not x["refused"] else 9 for x in mine])
            H = np.array([x["H"] for x in mine])
            dv = np.diff(v)
            for c in set(kind):
                i = kind == c
                sq[c] = sq.get(c, 0) + float((dv[i] ** 2).sum())
                n[c] = n.get(c, 0) + int(i.sum())
                sd[c] = sd.get(c, 0) + float(dv[i].sum())
                H2[c] = H2.get(c, 0) + float(H[i].sum())
            rows.append((dv, kind))
tot = sum(sq.values())
print(games, "games;", "total of squared changes a game-side", round(tot / (2 * games), 3))
for c in sorted(sq):
    print(f"{KIND.get(c, 'refused'):12s} {n[c]/(2*games):6.1f} a game-side; share of the squared changes {sq[c]/tot:.3f}; rms change {np.sqrt(sq[c]/n[c]):.3f}; mean {sd[c]/n[c]:+.4f}; mean entropy {H2[c]/n[c]:.2f}")
# how much of a change comes back in the next ones
num = {j: 0.0 for j in range(1, 13)}
for dv, kind in rows:
    for j in num:
        if len(dv) > j:
            num[j] += float((dv[:-j] * dv[j:]).sum())
print("covariance of a change with the j-th after it, as a share of the variance:", {j: round(x / tot, 3) for j, x in num.items()})
# the sum of all changes against the sum of squares: a martingale has the two equal
s2 = np.mean([dv.sum() ** 2 for dv, _ in rows])
q2 = np.mean([(dv ** 2).sum() for dv, _ in rows])
print(f"mean (z - v0)^2 {s2:.3f} against mean sum of squared changes {q2:.3f}: the estimate's own noise makes the second larger")
within = np.mean([(dv[kind != 3] ** 2).sum() for dv, kind in rows])
print("inside turns", round(within, 3), "over the other side's turn", round(q2 - within, 3))
