"""How decided the advancement choices of a round's stored games are (reads only):
the law's entropy against a uniform pick among the options.

Usage: advancement_choices.py <games dir> [<games dir> ...]
"""
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from tools.game_record import read_records  # noqa: E402

by_n = defaultdict(list)
picked = defaultdict(lambda: defaultdict(int))
games = 0
for folder in sys.argv[1:]:
    for path in sorted(Path(folder).glob("*.game.jsonl.gz")):
        for rec in read_records(path):
            commands = rec["commands"]
            for d in rec.get("decisions") or []:
                k = d.get("cmd")
                if d.get("refused") or k is None or int(k) >= len(commands):
                    continue
                cmd = commands[int(k)]
                if cmd[0] != "advance":
                    continue
                by_n[int(d["n"])].append((float(d["H"]), math.exp(float(d["logp"]))))
                picked[int(d["n"])][int(cmd[1])] += 1
            games += 1
total = sum(len(v) for v in by_n.values())
print(f"{games} games, {total} advancement choices ({total / max(1, games):.2f} a game)")
for n in sorted(by_n):
    rows = by_n[n]
    h = sum(r[0] for r in rows) / len(rows)
    p = sum(r[1] for r in rows) / len(rows)
    sure = sum(r[0] < 0.35 for r in rows)
    print(f"  {n} options: {len(rows)} choices, entropy {h:.2f} (a uniform pick: {math.log(n):.2f}), "
          f"probability of the type taken {p:.2f}, {sure} with entropy under 0.35, "
          f"taken by index {dict(sorted(picked[n].items()))}")
