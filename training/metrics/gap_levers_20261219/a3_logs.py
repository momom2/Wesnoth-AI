"""a3: the teaching's own logs, read from this folder's copies of log.jsonl
and probe.jsonl (copied 2026-12-19 22:08). Plain python and numpy: no torch,
no repository import.

Prints: the groups' sizes, the step's time, the update's size against
Adam's noise-only level, the gradient's norm against the group's decisions
(the gradient noise scale's cheap reading), the players' mean surprisal on
the taught games, and the latest probes.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N_PARAMS = 159_959_355          # docs/large_network_prereg_20261204.md:200 (the fresh network)
LR = 1e-4                       # config.json
BETA1 = 0.9                     # tools/pg_adam_step.py:49


def rows(name):
    out = []
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def q(x, ps):
    return [float(np.percentile(x, p)) for p in ps]


log = rows("log.jsonl")
probe = rows("probe.jsonl")
step = np.array([r["step"] for r in log])
dec = np.array([r["decisions"] for r in log], dtype=float)
sides = np.array([r["game_sides"] for r in log])
ts = np.array([r["time_steps"] for r in log], dtype=float)
sec = np.array([r["seconds"] for r in log], dtype=float)
app = np.array([r.get("apply_seconds", math.nan) for r in log], dtype=float)
gn = np.array([r["grad_norm"] for r in log], dtype=float)
un = np.array([r["update_norm"] for r in log], dtype=float)
kl = np.array([r["teacher_kl"] for r in log], dtype=float)
ce = np.array([r["policy_ce"] for r in log], dtype=float)
ls = np.array([r.get("loss_scale", math.nan) for r in log], dtype=float)
print(f"log rows {len(log)}, steps {step.min()}..{step.max()}; probe rows {len(probe)}, last at {probe[-1]['step']}")

late = step > 2000
print("\n## Groups (steps 2,001 on)")
print(f"decisions a step: mean {dec[late].mean():.0f}, median {np.median(dec[late]):.0f}, "
      f"p10/p90 {q(dec[late], [10, 90])}, sum {dec.sum():.0f} over all steps")
vals, counts = np.unique(sides[late], return_counts=True)
print("game-sides a step:", dict(zip(vals.tolist(), counts.tolist())))
print(f"time steps a group: median {np.median(ts[late]):.0f}; decisions / time step {dec[late].sum() / ts[late].sum():.2f}")

print("\n## Time (last 500 steps)")
w = step > step.max() - 500
print(f"seconds a step mean {sec[w].mean():.1f}, ms a decision {1000 * sec[w].sum() / dec[w].sum():.1f}, "
      f"apply_seconds mean {np.nanmean(app[w]):.3f} ({100 * np.nanmean(app[w]) / sec[w].mean():.2f}% of seconds)")

print("\n## The update against Adam's noise-only level")
scale = LR * math.sqrt(N_PARAMS)
noise_rms = math.sqrt((1 - BETA1) / (1 + BETA1))
for lo, hi in [(101, 1000), (1001, 2000), (2001, 3000), (3001, 4000), (4001, int(step.max()))]:
    m = (step >= lo) & (step <= hi)
    print(f"steps {lo}-{hi}: update_norm mean {un[m].mean():.4f}; RMS of the per-weight step / lr "
          f"{un[m].mean() / scale:.3f} (pure noise, steady state: {noise_rms:.3f}; pure signal: 1)")
tr = np.array([r["update_norms"]["trunk"] for r in log], dtype=float)
m = step > 4000
print(f"trunk share of the update's square, steps 4,001 on: {np.mean(tr[m] ** 2 / un[m] ** 2):.3f}")

print("\n## The gradient's norm against the group's decisions (E|g_B|^2 = |G|^2 + tr(S)/B)")
print("loss_scale values (steps 2,001 on):", dict(zip(*[a.tolist() for a in np.unique(ls[late], return_counts=True)])))
for lo in (2001, 3001, 4001):
    m = (step >= lo) & (sides == 4)
    x = 1.0 / dec[m]
    t = (step[m] - step[m].mean()) / 1000.0
    y = gn[m] ** 2
    A = np.column_stack([np.ones_like(x), x, t])
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    s2 = resid @ resid / (len(y) - 3)
    cov = s2 * np.linalg.inv(A.T @ A)
    se = np.sqrt(np.diag(cov))
    G2, trS = coef[0], coef[1]
    print(f"steps {lo}-{step.max()} (4 game-sides, n {m.sum()}): |G|^2 {G2:.3f} +- {se[0]:.3f}, "
          f"tr(S) {trS:.0f} +- {se[1]:.0f} (per decision), trend {coef[2]:+.3f}/1000 steps; "
          f"B_noise = tr(S)/|G|^2 = {trS / G2 if G2 > 0 else float('nan'):.0f} decisions; mean |g|^2 {y.mean():.3f}")
    # by decision-count tertiles, a model-free view
    edges = np.percentile(dec[m], [0, 33.3, 66.7, 100])
    parts = []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (dec[m] >= a) & (dec[m] <= b)
        parts.append(f"{dec[m][k].mean():.0f} dec: {y[k].mean():.3f}")
    print("   mean |g|^2 by decisions tertile:", "; ".join(parts))

print("\n## The players' mean surprisal on the taught games (policy_ce - teacher_kl = -mean logged logp)")
for lo, hi in [(1, 1000), (1001, 2000), (2001, 3000), (3001, 4000), (4001, int(step.max()))]:
    m = (step >= lo) & (step <= hi)
    s = ce[m] - kl[m]
    print(f"steps {lo}-{hi}: {np.sum(s * dec[m]) / dec[m].sum():.4f} nats a decision (weighted); "
          f"teacher_kl {np.sum(kl[m] * dec[m]) / dec[m].sum():.4f}")

print("\n## Probes (held-out games, the same 4,956 decisions each time)")
for r in probe[-6:]:
    print(f"step {r['step']}: teacher_kl {r['teacher_kl']:.4f}, policy_ce {r['policy_ce']:.4f}, "
          f"ce-kl {r['policy_ce'] - r['teacher_kl']:.5f}, value_ce {r['value_ce']:.4f}, time {r['time']}")

print("\n## The gradient's norm by game-sides in the group (steps 2,001 on)")
for k in (1, 2, 3, 4):
    m = late & (sides == k)
    if m.any():
        print(f"{k} game-side(s): n {m.sum()}, mean |g|^2 {np.mean(gn[m] ** 2):.2f} (median {np.median(gn[m] ** 2):.2f}), "
              f"mean decisions {dec[m].mean():.0f}, mean time steps {ts[m].mean():.0f}")
m = late
A = np.column_stack([np.ones(m.sum()), 1.0 / sides[m], 1.0 / dec[m], (step[m] - step[m].mean()) / 1000.0])
y = gn[m] ** 2
coef, *_ = np.linalg.lstsq(A, y, rcond=None)
resid = y - A @ coef
cov = (resid @ resid / (len(y) - A.shape[1])) * np.linalg.inv(A.T @ A)
se = np.sqrt(np.diag(cov))
print("fit |g|^2 = a + b/sides + c/decisions + trend: " + ", ".join(
    f"{n} {c:.2f} +- {s:.2f}" for n, c, s in zip(["a", "b", "c", "trend"], coef, se)))
print(f"  so a game-side's noise tr(S_side) ~ b = {coef[1]:.1f}; at 4 sides it is {coef[1] / 4:.1f} of the mean |g|^2 {y.mean():.1f}")

print("\n## Robust view: 4-side groups, |g|^2 medians and log-scale fit against 1/decisions")
for lo in (2001, 4001):
    m = (step >= lo) & (sides == 4)
    edges = np.percentile(dec[m], [0, 20, 40, 60, 80, 100])
    parts = []
    for a, b in zip(edges[:-1], edges[1:]):
        k = m & (dec >= a) & (dec <= b)
        parts.append(f"{dec[k].mean():.0f}: med {np.median(gn[k] ** 2):.1f} mean {np.mean(gn[k] ** 2):.1f}")
    print(f"steps {lo}+ by decisions quintile (mean decisions: |g|^2):", "; ".join(parts))
    x = 1.0 / dec[m]
    A = np.column_stack([np.ones(m.sum()), x, (step[m] - step[m].mean()) / 1000.0])
    y = np.log(gn[m] ** 2)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    cov = (resid @ resid / (len(y) - 3)) * np.linalg.inv(A.T @ A)
    se = np.sqrt(np.diag(cov))
    # d log|g|^2 / d(1/D) = c / (a + c/D) ~ c / |g|^2 at the mean
    g2 = np.exp(coef[0] + coef[1] * x.mean())
    print(f"   log|g|^2 slope on 1/D {coef[1]:.0f} +- {se[1]:.0f}: c ~ slope x |g|^2 = {coef[1] * g2:.0f} +- {se[1] * g2:.0f}; "
          f"so at D = 1,000 the per-decision part is {coef[1] * g2 / 1000:.2f} +- {se[1] * g2 / 1000:.2f} of |g|^2 ~ {g2:.1f}")
