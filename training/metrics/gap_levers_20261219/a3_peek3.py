"""Compare the pair rows' indices with the probe rows' lengths (no torch)."""
import gzip
import json
import os
from collections import defaultdict
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "a3_k1")
probe = json.load(open(os.path.join(d, "probe_leg4000.json"), encoding="utf-8"))
with gzip.open(os.path.join(d, "pair_s1040_leg4000.json.gz"), "rt", encoding="utf-8") as f:
    pair = json.load(f)
idx = defaultdict(list)
for r in pair:
    idx[f"{r['game']}:{r['side']}"].append(r["index"])
for k in probe:
    v = idx.get(k, [])
    print(k, "probe len", len(probe[k]["logp"]), "pair n", len(v), "min/max index", (min(v), max(v)) if v else None)
print([k for k in idx if k not in probe])
r = pair[0]
k = f"{r['game']}:{r['side']}"
print("first rows d_b vs probe d:", [round(x["d_b"], 4) for x in pair[:5]], [round(x, 4) for x in probe[k]["d"][:5]])
