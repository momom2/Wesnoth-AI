"""Peek at one copied game record's layout (no torch, no repo imports)."""
import gzip
import json
import os
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "a3_rec")
s = json.load(open(os.path.join(d, "game_s0800_s0800b_s1_100801000.json"), encoding="utf-8"))
print("summary keys:", sorted(s)[:40])
with gzip.open(os.path.join(d, "game_s0800_s0800b_s1_100801000.game.jsonl.gz"), "rt", encoding="utf-8") as f:
    lines = f.read().splitlines()
print("lines:", len(lines), "bytes:", sum(len(x) for x in lines))
for i, line in enumerate(lines[:3]):
    o = json.loads(line)
    print(i, type(o).__name__, (sorted(o)[:30] if isinstance(o, dict) else len(o)))
o = json.loads(lines[0])
if "decisions" in o:
    print("decisions:", len(o["decisions"]), o["decisions"][0])
for line in lines:
    o = json.loads(line)
    if isinstance(o, dict) and "decisions" in o:
        print("decisions found:", len(o["decisions"]), o["decisions"][:2])
        break
