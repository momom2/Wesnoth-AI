"""Verifier's small checks (v4): the probe's value readings' trend, the legs'
Elo per nat on probes and on step windows, and the recent probe-step offset.
Plain python + numpy, no torch, no repo import; this folder's copies only."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
prs = [json.loads(x) for x in (HERE / "probe.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
rows = [json.loads(x) for x in (HERE / "log.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
legs = json.loads((HERE / "legs.json").read_text(encoding="utf-8"))
ps = np.array([p["step"] for p in prs], float)
pk = {int(p["step"]): p for p in prs}
st = np.array([r["step"] for r in rows], float)
kl = np.array([r["teacher_kl"] for r in rows])
dec = np.array([r["decisions"] for r in rows], float)


def win(a, b):
    m = (st >= a) & (st <= b)
    return float(np.sum(kl[m] * dec[m]) / np.sum(dec[m]))


for key in ("value_ce", "value_se"):
    for a in (3000, 4000):
        m = (ps >= a) & (ps % 100 == 0)
        x, y = ps[m], np.array([p[key] for p in prs])[m]
        X = np.column_stack([np.ones_like(x), (x - x.mean()) / 1000])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ b
        se = np.sqrt(np.sum(res ** 2) / (len(y) - 2) / np.sum(((x - x.mean()) / 1000) ** 2))
        print(f"probe {key} from {a}: slope {b[1]:+.3f} ± {se:.3f} a 1,000 steps (n {m.sum()}), values {np.round(y, 3).tolist()}")

print("\nlegs: step, Elo ± SE, probe KL, step window (centred 200) KL")
pts = []
for L in legs:
    s = L["step"]
    pkl = pk[s]["teacher_kl"] if s in pk else float("nan")
    wkl = win(s - 99, s + 100)
    pts.append((s, L["elo"], L["se"], pkl, wkl))
    print(f"  {s}: {L['elo']:+.1f} ± {L['se']:.1f}  probe {pkl:.4f}  window {wkl:.4f}")
for (s0, e0, se0, p0, w0), (s1, e1, se1, p1, w1) in zip(pts, pts[1:]):
    de = e1 - e0
    print(f"  {s0}->{s1}: dElo {de:+.1f} ± {np.hypot(se0, se1):.1f}; Elo/nat on probes {de / (p0 - p1):.0f}, on windows {de / (w0 - w1):.0f}")
print("\nprobe minus centred 100-step window, recent probes:")
for s in (4500, 4600, 4700, 4800):
    print(f"  {s}: probe {pk[s]['teacher_kl']:.4f}  window {win(s - 49, s + 50):.4f}  offset {pk[s]['teacher_kl'] - win(s - 49, s + 50):+.4f}")
print("probe steps not at multiples of 100 from 3000:", [int(s) for s in ps if s >= 3000 and s % 100])
