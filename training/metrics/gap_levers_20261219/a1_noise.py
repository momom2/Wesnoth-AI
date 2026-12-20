"""Item 2: the gradient noise scale from each step's grad_norm.

grad_norm is the norm of the group's summed ascent direction divided by the
group's decisions, over every trained parameter (tools/pg_teach.py:526-531,
:546): g_B = (1/B) sum_i g_i, B = the group's decisions. Under independent
per-decision gradients with mean G and covariance Sigma,
E|g_B|^2 = |G|^2 + tr(Sigma)/B. Regressed in windows of steps."""
import numpy as np

from a1_common import log_table

t = log_table()
s, B, k, ts, g = t["step"], t["decisions"], t["game_sides"], t["time_steps"], t["grad_norm"]
y = g ** 2
rng = np.random.default_rng(20261219)
REPS = 1000


def ols(X, yy):
    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    return beta


def fit_1_over(m, x):
    X = np.column_stack([np.ones(m.sum()), 1.0 / x[m]])
    return ols(X, y[m])


def boot(m, x, reps=REPS):
    idx = np.flatnonzero(m)
    out = []
    for _ in range(reps):
        take = rng.choice(idx, len(idx), replace=True)
        X = np.column_stack([np.ones(len(take)), 1.0 / x[take]])
        out.append(ols(X, y[take]))
    return np.array(out)


print("== A. grad_norm^2 = a + b/B in windows of 300 steps (B = the group's decisions) ==")
print("window       steps  mean B   a=|G|^2 (16-84%)          b=tr(Sigma) (16-84%)      b/a = B_simple (16-84%)"
      "   noise/signal at mean B")
rows_out = []
for a0 in list(range(101, 4925, 300)):
    b0 = min(a0 + 299, 4925)
    m = (s >= a0) & (s <= b0)
    a_, b_ = fit_1_over(m, B)
    bt = boot(m, B)
    ratio = bt[:, 1] / bt[:, 0]
    ratio = np.where(bt[:, 0] > 0, ratio, np.inf)
    q = lambda v: (np.percentile(v, 16), np.percentile(v, 84))   # noqa: E731
    qa, qb, qr = q(bt[:, 0]), q(bt[:, 1]), q(ratio)
    mb = B[m].mean()
    rows_out.append((a0, b0, a_, b_, b_ / a_ if a_ > 0 else np.inf))
    print(f"{a0:5d}-{b0:5d} {m.sum():5d} {mb:7.0f}  {a_:8.3f} ({qa[0]:6.3f},{qa[1]:6.3f})  {b_:9.0f} ({qb[0]:7.0f},{qb[1]:7.0f})"
          f"  {b_/a_ if a_ > 0 else np.inf:8.0f} ({qr[0]:6.0f},{qr[1]:7.0f})   {(b_/mb)/a_ if a_ > 0 else np.inf:6.2f}")

print("\n== B. The same in 1,000-step windows, with a length term and with the game-sides ==")
for a0, b0 in ((1001, 2000), (2001, 3000), (3001, 4000), (3926, 4925)):
    m = (s >= a0) & (s <= b0)
    a_, b_ = fit_1_over(m, B)
    # (i) only groups of 4 game-sides
    m4 = m & (k == 4)
    a4, b4 = fit_1_over(m4, B)
    # (ii) a + b/B + c log(decisions per side)
    X = np.column_stack([np.ones(m.sum()), 1.0 / B[m], np.log(B[m] / k[m])])
    bl = ols(X, y[m])
    # (iii) a + c/k + b/B: a between-game-side term
    X2 = np.column_stack([np.ones(m.sum()), 1.0 / k[m], 1.0 / B[m]])
    bk = ols(X2, y[m])
    bt = []
    idx = np.flatnonzero(m)
    for _ in range(REPS):
        take = rng.choice(idx, len(idx), replace=True)
        bt.append(ols(np.column_stack([np.ones(len(take)), 1.0 / k[take], 1.0 / B[take]]), y[take]))
    bt = np.array(bt)
    print(f"steps {a0}-{b0}: a {a_:.3f} b {b_:.0f} b/a {b_/a_:.0f} | 4 sides only: a {a4:.3f} b {b4:.0f} b/a {b4/a4:.0f}"
          f" | with log length: a {bl[0]:.3f} b {bl[1]:.0f} c {bl[2]:+.3f}")
    print(f"     a + c/k + b/B: a {bk[0]:.3f} ({np.percentile(bt[:,0],16):.3f},{np.percentile(bt[:,0],84):.3f})"
          f" c {bk[1]:.3f} ({np.percentile(bt[:,1],16):.3f},{np.percentile(bt[:,1],84):.3f})"
          f" b {bk[2]:.0f} ({np.percentile(bt[:,2],16):.0f},{np.percentile(bt[:,2],84):.0f});"
          f" groups of fewer than 4 sides: {int(np.sum(m & (k < 4)))}")

print("\n== C. Binned: mean grad_norm^2 by group size, steps 3,926-4,925, against the window's a + b/B ==")
m = (s >= 3926) & (s <= 4925)
a_, b_ = fit_1_over(m, B)
edges = [0, 300, 500, 700, 900, 1100, 1300, 1600, 2000, 2700]
for lo, hi in zip(edges[:-1], edges[1:]):
    mm = m & (B >= lo) & (B < hi)
    if mm.sum():
        mb = B[mm].mean()
        se = y[mm].std(ddof=1) / np.sqrt(mm.sum()) if mm.sum() > 1 else np.nan
        print(f"  B {lo:4d}-{hi:4d}: {mm.sum():4d} steps, mean B {mb:6.0f}, mean |g|^2 {y[mm].mean():7.3f} ± {se:.3f},"
              f" fit {a_ + b_ / mb:7.3f}; sides {np.round(np.mean(k[mm]), 2)}")
print(f"  fit: a {a_:.3f}, b {b_:.0f}")
print("  3-side groups against 4-side groups of the same decisions (B 1,800-2,600), steps 1,001-4,925:")
for kk in (3, 4):
    mm = (s > 1000) & (k == kk) & (B >= 1800) & (B <= 2600)
    print(f"    {kk} sides: {mm.sum()} steps, mean B {B[mm].mean():.0f}, decisions per side {np.mean(B[mm]/kk):.0f},"
          f" mean |g|^2 {y[mm].mean():.3f} ± {y[mm].std(ddof=1)/np.sqrt(mm.sum()):.3f}")
print("  1- and 2-side groups (short leftovers) against 4-side groups of B under 400, steps 1,001-4,925:")
for kk in (1, 2, 4):
    mm = (s > 1000) & (k == kk) & (B < 400)
    if mm.sum():
        print(f"    {kk} sides: {mm.sum()} steps, mean B {B[mm].mean():.0f}, mean |g|^2 {y[mm].mean():.2f},"
              f" a+b/B of steps 3,926-4,925 at their B {np.mean(a_ + b_ / B[mm]):.2f}")

print("\n== D. The same quantity per game-side: |g|^2 against 1/k at fixed decisions per side ==")
# for 4-side groups the between-game-side share cannot be separated from |G|^2 (k does not vary)
print("  groups of 4 sides hold", int(np.sum((s > 1000) & (k == 4))), "of", int(np.sum(s > 1000)), "steps after 1,000")

print("\n== E. The trend of the intercept and slope (300-step windows) ==")
arr = np.array(rows_out)
for r in arr:
    pass
late = arr[arr[:, 0] >= 1001]
print("  windows from 1,001: a from", np.round(late[:, 2].min(), 3), "to", np.round(late[:, 2].max(), 3),
      "; b from", int(late[:, 3].min()), "to", int(late[:, 3].max()))
x = (late[:, 0] + late[:, 1]) / 2
for col, lab in ((2, "a"), (3, "b")):
    p = np.polyfit(np.log(x), np.log(np.clip(late[:, col], 1e-6, None)), 1)
    print(f"  log {lab} against log step from 1,001: exponent {p[0]:+.2f}")
