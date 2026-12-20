"""Audit A2: the step gradient's squared norm by game-sides and by
decisions, the weighting's gap by window, and the probe's value series.
Plain Python and numpy over the copies of log.jsonl and probe.jsonl."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rows(name):
    out = []
    for line in (HERE / name).read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


log = rows("log.jsonl")
step = np.array([r["step"] for r in log])
dec = np.array([r["decisions"] for r in log], dtype=float)
sides = np.array([r["game_sides"] for r in log])
gn2 = np.array([r["grad_norm"] for r in log]) ** 2
kl = np.array([r["teacher_kl"] for r in log])
vh = np.array([r["update_norms"].get("value_head", np.nan) for r in log])

for a, b in ((2001, 3500), (3501, 4926)):
    m = (step >= a) & (step <= b)
    print(f"steps {a}-{b}: |g|^2 by game-sides a step")
    for s in (1, 2, 3, 4):
        mm = m & (sides == s)
        if mm.sum():
            print(f"   {s} game-sides: {mm.sum():4d} steps, decisions mean {dec[mm].mean():6.0f}, |g|^2 mean {gn2[mm].mean():7.2f}, "
                  f"median {np.median(gn2[mm]):7.2f}")
    mm = m & (sides == 4)
    print("   4 game-sides, by decisions:")
    for lo, hi in ((0, 400), (400, 700), (700, 1000), (1000, 1500), (1500, 2600)):
        k = mm & (dec >= lo) & (dec < hi)
        if k.sum():
            print(f"      {lo:>4}-{hi:>4}: {k.sum():4d} steps, |g|^2 mean {gn2[k].mean():7.2f}, median {np.median(gn2[k]):7.2f}; "
                  f"x decisions: {np.median(gn2[k] * dec[k]):8.0f}")
    # heavy tail of the norms
    q = np.percentile(gn2[m], [50, 90, 99])
    print(f"   |g|^2 quantiles 50/90/99%: {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f}; max {gn2[m].max():.1f}")

print("\nKL per decision less KL with every step equal, by 500-step window:")
for a in range(1, 4927, 500):
    b = min(a + 499, 4926)
    m = (step >= a) & (step <= b)
    pd = (kl[m] * dec[m]).sum() / dec[m].sum()
    ps = kl[m].mean()
    print(f"   steps {a:>4}-{b:>4}: per decision {pd:.4f}, per step {ps:.4f}, gap {pd - ps:+.4f}")

probe = rows("probe.jsonl")
seen = {}
for p in probe:
    seen[int(p["step"])] = p
print("\nthe probe's value readings (value_ce, value_se; the players' logged se):")
print("   " + "  ".join(f"{s}:{seen[s]['value_ce']:.3f}/{seen[s]['value_se']:.3f}" for s in sorted(seen) if s >= 2000))
print(f"   players' logged se on the probe: {sorted(set(round(p['teacher_value_se'], 4) for p in probe))}")
print(f"   policy_ce on the probe at 0: {seen[0]['policy_ce']:.3f}; KL at 0 {seen[0]['teacher_kl']:.3f}; entropy-like term "
      f"policy_ce - KL = {seen[0]['policy_ce'] - seen[0]['teacher_kl']:.4f} (the players' mean -logp on the probe)")
m = step > 3000
print(f"\nvalue head update norm, steps 3,001 on: median {np.nanmedian(vh[m]):.4f}")
