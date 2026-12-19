"""a3: the update's size against the gradient's, from this folder's copy of
log.jsonl (plain python and numpy; no torch, no repository import). Adam's
update grows when a group's gradient is large against the second moment
the optimizer remembers (beta2 0.999: about 1,000 steps)."""
import json
import os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
with open(os.path.join(HERE, "log.jsonl"), encoding="utf-8") as f:
    for line in f:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
step = np.array([r["step"] for r in rows])
gn = np.array([r["grad_norm"] for r in rows])
un = np.array([r["update_norm"] for r in rows])
dec = np.array([r["decisions"] for r in rows], dtype=float)
sides = np.array([r["game_sides"] for r in rows])
g2, u2 = gn ** 2, un ** 2
# the optimizer's memory of the gradient's square: an EMA at beta2 over the logged |g|^2
v = np.zeros_like(g2)
acc = 0.0
for i, x in enumerate(g2):
    acc = 0.999 * acc + 0.001 * x
    v[i] = acc / (1 - 0.999 ** (i + 1))
m = step > 2000
rel = g2 / v
print(f"steps 2,001-{step.max()}: update_norm p50 {np.median(un[m]):.3f} p90 {np.percentile(un[m], 90):.3f} "
      f"p99 {np.percentile(un[m], 99):.3f} max {un[m].max():.3f}")
print(f"corr(u^2, |g|^2) {np.corrcoef(u2[m], g2[m])[0, 1]:.3f}; corr(u^2, |g|^2 / remembered) {np.corrcoef(u2[m], rel[m])[0, 1]:.3f}; "
      f"corr(log u^2, log rel) {np.corrcoef(np.log(u2[m]), np.log(rel[m]))[0, 1]:.3f}")
top = m & (rel > np.percentile(rel[m], 90))
print(f"the 10% of steps with the largest |g|^2 / remembered: mean u^2 {u2[top].mean():.4f} against {u2[m & ~top].mean():.4f} for the rest; "
      f"share of all u^2 {u2[top].sum() / u2[m].sum():.3f}")
for k in (1, 2, 3, 4):
    s = m & (sides == k)
    print(f"{k} side(s): n {s.sum()}, mean u^2 {u2[s].mean():.4f}, mean |g|^2/remembered {rel[s].mean():.2f}")
# a clip of the gradient's norm at the q-th percentile of |g| (over steps 2,001 on): what share of steps it touches,
# and how the update's square would shrink to first order (the update's part from that step's gradient scales by the clip)
for qq in (90, 95, 99):
    c = np.percentile(gn[m], qq)
    hit = m & (gn > c)
    print(f"clip at the {qq}th percentile of |g| ({c:.2f}): {hit.sum()} steps; their mean u^2 {u2[hit].mean():.4f} against all {u2[m].mean():.4f}")
