"""How much of each kind of change of the logged estimate is real: E[change * (z - v before)] against E[change^2].
For a true conditional expectation the two are equal. By kind of decision, and for the turn as a whole."""
import gzip
import json
import sys
from pathlib import Path
import numpy as np
import psutil
psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
RUN = Path("C:/Users/momom2/wesnoth_runs/simple_loop")
KIND = {0: "attack", 1: "move", 2: "recruit", 3: "end of turn"}
acc, turn = {}, []
games = 0
for k in range(736, 1028, int(sys.argv[1])):
    for f in sorted((RUN / f"round_{k:04d}/games_self").glob("game_*.game.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as h:
            rec = json.loads(h.readline())
        d, w = rec["decisions"], rec["winner"]
        games += 1
        for side in (1, 2):
            mine = [x for x in d if x["side"] == side]
            if len(mine) < 2:
                continue
            z = 1.0 if w == side else -1.0 if w else 0.0
            v = np.array([x["v"] for x in mine] + [z])
            kind = np.array([x["action"][1] if not x["refused"] else 9 for x in mine])
            dv, rest = np.diff(v), z - v[:-1]
            first = np.r_[True, kind[:-1] == 3]              # a turn's first decision
            for c in set(kind):
                for tag, i in (("", kind == c), (" (a turn's first)", (kind == c) & first), (" (later)", (kind == c) & ~first)):
                    if i.any():
                        a = acc.setdefault((c, tag), [])
                        a.append((i.sum(), dv[i].sum(), (dv[i] ** 2).sum(), (dv[i] * rest[i]).sum(), rest[i].sum()))
print(games, "games")
for (c, tag), a in sorted(acc.items()):
    a = np.array(a)
    n, s, q, p, r = a.sum(0)
    # the mean change taken out: slope of (z - v) on the change, by least squares with a constant
    cov = p / n - (s / n) * (r / n)
    var = q / n - (s / n) ** 2
    e = (a[:, 3] - (cov / var) * a[:, 2])
    se = np.sqrt((e ** 2).sum()) / (var * n)
    print(f"{KIND.get(c, 'refused') + tag:28s} n {int(n):7d}  mean change {s/n:+.4f}  sd {np.sqrt(var):.4f}  share of it that is real (slope) {cov/var:.3f} +- {se:.3f}  real variance {cov*cov/var*1e4:.2f}e-4")
