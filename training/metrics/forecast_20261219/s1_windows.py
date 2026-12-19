"""Stage 1: read log.jsonl (read-only) and compute decision-weighted means of teacher_kl.

Copies the rows it needs to forecast_scratch/kl_rows.csv so later stages read a frozen copy.
"""
from pathlib import Path
import json
import sys

LOG = r"C:\Users\momom2\wesnoth_runs\large_network\teaching\log.jsonl"
OUT = str(Path(__file__).resolve().parent / "kl_rows.csv")

rows = []
with open(LOG, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        rows.append((r["step"], r["decisions"], r["teacher_kl"], r.get("time", "")))

steps = [r[0] for r in rows]
print("rows", len(rows), "first step", steps[0], "last step", steps[-1], "last time", rows[-1][3])
dups = len(steps) - len(set(steps))
print("duplicate steps", dups)
gaps = [s for a, s in zip(steps, steps[1:]) if s != a + 1]
print("non-consecutive steps", gaps[:20])

with open(OUT, "w", encoding="utf-8") as f:
    f.write("step,decisions,teacher_kl,time\n")
    for s, d, k, t in rows:
        f.write(f"{s},{d},{k!r},{t}\n")

by_step = {s: (d, k) for s, d, k, _ in rows}


def wmean(lo, hi):
    """Decision-weighted mean of teacher_kl over steps lo..hi inclusive."""
    num = den = 0.0
    n = 0
    for s in range(lo, hi + 1):
        if s in by_step:
            d, k = by_step[s]
            num += d * k
            den += d
            n += 1
    return num / den, n, den


print()
print("Windows around each match step, two readings of '900 to 1,100':")
for c in (1000, 2000, 3000, 4000):
    a = wmean(c - 99, c + 100)
    b = wmean(c - 100, c + 99)
    print(f"  {c}: steps {c-99}-{c+100}: {a[0]:.4f} (n={a[1]}, dec={a[2]:.0f});"
          f" steps {c-100}-{c+99}: {b[0]:.4f} (n={b[1]})")

last = steps[-1]
lw = wmean(last - 199, last)
print(f"latest 200: steps {last-199}-{last}: {lw[0]:.4f} (n={lw[1]}, dec={lw[2]:.0f})")

print()
print("200-step means, steps 2801-3000 on (the 18:26 entry's 0.912, 0.849, 0.820, 0.814, 0.800, 0.796):")
for lo in range(2801, last + 1, 200):
    hi = min(lo + 199, last)
    m = wmean(lo, hi)
    print(f"  {lo}-{hi}: {m[0]:.4f} (n={m[1]})")

print()
print("100-step means from 3001 (the 18:26 entry's 0.854, 0.845, 0.827, 0.813, 0.786, 0.843, 0.820, 0.780, 0.794, 0.797):")
for lo in range(3001, last + 1, 100):
    hi = min(lo + 99, last)
    m = wmean(lo, hi)
    print(f"  {lo}-{hi}: {m[0]:.4f} (n={m[1]})")

print()
print("16:00 entry check, 'The KL's means to step 3,949 read 0.786 to 0.794':")
for lo, hi in ((3750, 3949), (3800, 3949), (3850, 3949), (3700, 3899), (3750, 3899)):
    m = wmean(lo, hi)
    print(f"  {lo}-{hi}: {m[0]:.4f} (n={m[1]})")

print()
print("Departure-13 entry check: 4,415-4,514 read 0.744; 4,315-4,414 read 0.758:")
for lo, hi in ((4415, 4514), (4315, 4414)):
    m = wmean(lo, hi)
    print(f"  {lo}-{hi}: {m[0]:.4f} (n={m[1]})")

try:
    import numpy
    import scipy
    print("numpy", numpy.__version__, "scipy", scipy.__version__)
except Exception as e:  # noqa: BLE001 - report what is missing
    print("import:", e)
sys.exit(0)
