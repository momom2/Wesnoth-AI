"""Peek at the copied per-decision pair and probe rows (no torch)."""
import gzip
import json
import os
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "a3_k1")
with gzip.open(os.path.join(d, "pair_s1040_leg4000.json.gz"), "rt", encoding="utf-8") as f:
    o = json.load(f)
print(type(o).__name__, (sorted(o)[:20] if isinstance(o, dict) else len(o)))
def show(x, depth=0):
    if isinstance(x, dict):
        for k in list(x)[:12]:
            v = x[k]
            if isinstance(v, (dict, list)):
                print("  " * depth + f"{k}: {type(v).__name__} len {len(v)}")
                if depth < 2:
                    show(v, depth + 1)
            else:
                print("  " * depth + f"{k}: {v!r}")
    elif isinstance(x, list):
        print("  " * depth + f"first: {str(x[0])[:300]}")
show(o)
p = json.load(open(os.path.join(d, "probe_leg4000.json"), encoding="utf-8"))
k = list(p)[0]
print("probe keys:", list(p[k]))
