"""Audit A2's readings of the teaching's logs (copies in this folder).

Plain Python and numpy over log.jsonl and probe.jsonl; no torch, no
repository import. Prints:
  1. decisions a step, and the weight a decision gets when every step
     counts the same;
  2. the gradient noise: the step gradient's squared norm against
     1 / decisions, by window;
  3. each parameter group's update over lr * sqrt(parameters), against
     Adam's value for a gradient of pure noise;
  4. the probe's step-to-step moves on its fixed games;
  5. the step KL against the group's size, and the loss scale's changes;
  6. the value head's readings over time.
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rows(name):
    out = []
    for line in (HERE / name).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


log = rows("log.jsonl")
probe = rows("probe.jsonl")
step = np.array([r["step"] for r in log])
dec = np.array([r["decisions"] for r in log], dtype=float)
sides = np.array([r["game_sides"] for r in log], dtype=float)
tsteps = np.array([r["time_steps"] for r in log], dtype=float)
kl = np.array([r["teacher_kl"] for r in log])
vce = np.array([r["value_ce"] for r in log])
vse = np.array([r["value_se"] for r in log])
tvse = np.array([r["teacher_value_se"] for r in log])
gn = np.array([r["grad_norm"] for r in log])
un = np.array([r["update_norm"] for r in log])
lr = np.array([r["lr"] for r in log])
scale = np.array([r["loss_scale"] if r["loss_scale"] is not None else np.nan for r in log], dtype=float)
shadow = np.array([r["shadow"] for r in log])
print(f"rows {len(log)}, steps {step.min()}..{step.max()}, decisions {int(dec.sum()):,}, shadow rows {int(shadow.sum())}")

# 1. decisions a step and the per-decision weight
late = step > 3000
d = dec[late]
print("\n1. decisions a step, steps 3,001 on:")
print(f"   mean {d.mean():.0f}, median {np.median(d):.0f}, 10% {np.percentile(d, 10):.0f}, 90% {np.percentile(d, 90):.0f}, "
      f"min {d.min():.0f}, max {d.max():.0f}")
w = 1.0 / d                       # every step counts the same: a decision weighs 1/decisions of its step
share_dec = d / d.sum()           # the share of decisions
share_w = (w * d) / (w * d).sum()  # the share of the objective each step holds (equal)
for lo, hi in ((0, 500), (500, 1000), (1000, 2000), (2000, 3000)):
    m = (d >= lo) & (d < hi)
    print(f"   steps of {lo:>4}-{hi:>4} decisions: {m.mean()*100:5.1f}% of steps, {share_dec[m].sum()*100:5.1f}% of decisions, "
          f"{share_w[m].sum()*100:5.1f}% of the objective")
ess = d.sum() ** 2 / (d ** 2).sum()
print(f"   a decision's weight, largest over smallest: {d.max()/d.min():.1f}; decisions a step at equal weight "
      f"(the mean): {d.mean():.0f}; the objective's effective decisions a step if each step were weighted by its "
      f"decisions: same; Kish ESS of the per-decision weights over these steps: {(w*d).sum()**2/((w**2)*d).sum()/len(d):.0f} a step")

# 2. gradient noise: E|g_B|^2 = |G|^2 + S/B
print("\n2. the step gradient's squared norm against 1/decisions (least squares, by window):")
for a, b in ((1001, 2000), (2001, 3000), (3001, 4000), (4001, 5000)):
    m = (step >= a) & (step <= b)
    if m.sum() < 50:
        continue
    for name, x in (("decisions", dec[m]), ("time steps", tsteps[m]), ("game-sides", sides[m])):
        X = np.vstack([np.ones(m.sum()), 1.0 / x]).T
        y = gn[m] ** 2
        coef, res, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
        cov = np.linalg.inv(X.T @ X) * (resid @ resid) / (len(y) - 2)
        se = np.sqrt(np.diag(cov))
        G2, S = coef
        Bnoise = S / G2 if G2 > 0 else float("inf")
        print(f"   steps {a}-{b} vs 1/{name:<10}: |G|^2 {G2:7.3f} ± {se[0]:.3f}, S {S:10.1f} ± {se[1]:.1f}, "
              f"B_noise = S/|G|^2 = {Bnoise:9.0f} {name} (mean a step {x.mean():.0f}); mean |g|^2 {y.mean():.3f}")

# 3. update over lr*sqrt(N), from the shapes (d 1024, 12 layers, d_ff 4096, slots 64)
D, L, F, K = 1024, 12, 4096, 64
counts = {
    "trunk": L * ((3 * D * D + 3 * D) + (D * D + D) + (D * F + F) + (F * D + D) + 4 * D),
    "actor_head": D + 1,
    "target_proj": 2 * D * D,
    "memory_initial": K * D,
    "memory_slots": K * D,
    "memory_write": (2 * D * D + D) + (D * D + D),
}
print("\n3. update norm over lr * sqrt(parameters) (Adam with a gradient of pure noise reads about "
      f"sqrt((1-b1)/(1+b1)) = {math.sqrt(0.1/1.9):.3f}; a steady gradient reads 1):")
for g, n in counts.items():
    u = np.array([r["update_norms"].get(g, np.nan) for r in log])
    m = late & (lr > 0)
    ratio = u[m] / (lr[m] * math.sqrt(n))
    print(f"   {g:<15} {n:>12,} parameters: median {np.median(ratio):.3f} (10% {np.percentile(ratio, 10):.3f}, "
          f"90% {np.percentile(ratio, 90):.3f})")
allp = 159_959_355
r_all = un[late] / (lr[late] * math.sqrt(allp))
print(f"   all {allp:,}: median {np.median(r_all):.3f}")

# 4. the probe on its fixed games
print("\n4. the probe (same games every time):")
ps = np.array([p["step"] for p in probe])
pk = np.array([p["teacher_kl"] for p in probe])
pv = np.array([p["value_ce"] for p in probe])
pse = np.array([p["value_se"] for p in probe])
ptse = np.array([p["teacher_value_se"] for p in probe])
o = np.argsort(ps)
ps, pk, pv, pse, ptse = ps[o], pk[o], pv[o], pse[o], ptse[o]
_, uniq = np.unique(ps, return_index=True)
ps, pk, pv, pse, ptse = ps[uniq], pk[uniq], pv[uniq], pse[uniq], ptse[uniq]
m = ps >= 3000
print("   steps:", " ".join(f"{s}:{k:.3f}" for s, k in zip(ps[m], pk[m])))
dk = np.diff(pk[m])
# a straight line through them, and the scatter about it
X = np.vstack([np.ones(m.sum()), ps[m]]).T
coef, *_ = np.linalg.lstsq(X, pk[m], rcond=None)
res = pk[m] - X @ coef
print(f"   from step 3,000: {m.sum()} probes, a line falls {-coef[1]*1000:.3f} a 1,000 steps; scatter about it "
      f"{res.std(ddof=2):.3f}; successive differences: rms {np.sqrt((dk**2).mean()):.3f}, largest |d| {np.abs(dk).max():.3f}")
print("   value: probe value_ce at 0 / 1000 / 2000 / 3000 / 4000 / last: "
      + " / ".join(f"{pv[ps == s][0]:.3f}" if (ps == s).any() else "-" for s in (0, 1000, 2000, 3000, 4000))
      + f" / {pv[-1]:.3f} (step {ps[-1]})")
print(f"   value squared error on the probe, last: {pse[-1]:.3f} against the players' logged {ptse[-1]:.3f}")

# 5. the step KL against the group's size; the loss scale's changes
print("\n5. step KL against decisions a step, steps 3,001 on:")
for lo, hi in ((0, 500), (500, 1000), (1000, 2000), (2000, 3000)):
    mm = late & (dec >= lo) & (dec < hi)
    if mm.sum():
        print(f"   {lo:>4}-{hi:>4}: {mm.sum():4d} steps, KL mean {kl[mm].mean():.3f} (decision-weighted "
              f"{(kl[mm]*dec[mm]).sum()/dec[mm].sum():.3f}), value_ce {vce[mm].mean():.3f}")
for a, b in ((4001, 4926),):
    mm = (step >= a) & (step <= b)
    print(f"   steps {a}-{b}: KL per step (each step equal) {kl[mm].mean():.4f}; per decision {(kl[mm]*dec[mm]).sum()/dec[mm].sum():.4f}")
ch = np.flatnonzero(np.diff(scale[~np.isnan(scale)]) != 0)
sc = scale[~np.isnan(scale)]
down = int((np.diff(sc) < 0).sum())
up = int((np.diff(sc) > 0).sum())
print(f"   loss scale: values {sorted(set(sc.tolist()))}; {down} falls and {up} rises over {len(sc)} steps")

# 6. value head readings by window
print("\n6. the steps' value readings by window (decision-weighted):")
for a, b in ((1, 500), (501, 1000), (1001, 2000), (2001, 3000), (3001, 4000), (4001, 4926)):
    mm = (step >= a) & (step <= b)
    wt = dec[mm]
    print(f"   steps {a}-{b}: value_ce {(vce[mm]*wt).sum()/wt.sum():.3f}, value_se {(vse[mm]*wt).sum()/wt.sum():.3f}, "
          f"players' logged se {(tvse[mm]*wt).sum()/wt.sum():.3f}, KL {(kl[mm]*wt).sum()/wt.sum():.3f}, "
          f"grad norm {gn[mm].mean():.3f}, update norm {un[mm].mean():.3f}")
