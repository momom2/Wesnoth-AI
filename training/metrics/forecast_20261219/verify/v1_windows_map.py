"""V1: data integrity, the windows, the map from KL to match, the fourth point, timing."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vdata import load, Win  # noqa: E402

steps, dec, kl, sec, times = load()
print(f"rows {len(steps)}, unique {len(set(steps.tolist()))}, first {steps.min()}, last {steps.max()}, last time {times[-1]}")
W = Win(steps, dec, kl)

# matches
legs = json.load(open(r"C:\Users\momom2\wesnoth_runs\large_network\teaching\legs.json"))
y = np.array([g["elo"] for g in legs])
sy = np.array([g["se"] for g in legs])
print("matches", np.round(y, 3), "se", np.round(sy, 3), "decisive", [g["decisive"] for g in legs])

print("\n== windows ==")
x200 = np.array([W.mean(c - 99, c + 100) for c in (1000, 2000, 3000, 4000)])
x201 = np.array([W.mean(c - 100, c + 100) for c in (1000, 2000, 3000, 4000)])
x200b = np.array([W.mean(c - 100, c + 99) for c in (1000, 2000, 3000, 4000)])
print("c-99..c+100 ", np.round(x200, 4))
print("c-100..c+100", np.round(x201, 4))
print("c-100..c+99 ", np.round(x200b, 4))
print("unweighted c-99..c+100", np.round([W.umean(c - 99, c + 100) for c in (1000, 2000, 3000, 4000)], 4))
print(f"latest 200 4331-4530 {W.mean(4331, 4530):.4f}; 4001-4100 {W.mean(4001, 4100):.4f};"
      f" 3801-4000 {W.mean(3801, 4000):.4f}; 4001-4500 {W.mean(4001, 4500):.4f}")
print("200-step means from 2801:", [f"{lo}-{lo+199}:{W.mean(lo, lo+199):.4f}" for lo in range(2801, 4332, 200) if lo + 199 <= 4530])
print("100-step means from 3001:", [f"{W.mean(lo, lo+99):.4f}" for lo in range(3001, 4402, 100)])
print(f"dep13: 4415-4514 {W.mean(4415, 4514):.4f}; 4315-4414 {W.mean(4315, 4414):.4f}")
print(f"16:00 'to 3,949': 3750-3949 {W.mean(3750, 3949):.4f}")

# two-point slopes
for xs, lab in ((x200, "200"), (x201, "201")):
    b23 = (y[2] - y[1]) / (xs[1] - xs[2])
    b12 = (y[1] - y[0]) / (xs[0] - xs[1])
    b34 = (y[3] - y[2]) / (xs[2] - xs[3])
    print(f"[{lab}] Elo/nat legs1-2 {b12:.1f}, 2-3 {b23:.1f}, 3-4 {b34:.1f}")
print(f"rounded 16:00: (258.6-97.9)/(1.096-0.881) = {(258.6-97.9)/(1.096-0.881):.1f}; (750.7-258.6)/(1.703-1.096) = {(750.7-258.6)/(1.703-1.096):.1f}")


def wls(x, yy, s):
    X = np.vstack([np.ones_like(x), x]).T
    Wt = 1.0 / s**2
    A = X.T @ (X * Wt[:, None])
    cov = np.linalg.inv(A)
    beta = cov @ (X.T @ (Wt * yy))
    res = yy - X @ beta
    c2 = float(np.sum(res**2 * Wt))
    return beta, cov, res, c2


def effvar_iter(x, yy, s, sx, n=200):
    beta, cov, res, c2 = wls(x, yy, s)
    for _ in range(n):
        se = np.sqrt(s**2 + (beta[1] * sx) ** 2)
        beta, cov, res, c2 = wls(x, yy, se)
    return beta, cov, res, c2, se


def effvar_ml(x, yy, s, sx):
    """Minimise sum (y-a-bx)^2/(s^2+b^2 sx^2) over a,b directly (a profiled out)."""
    def obj(b):
        w = 1 / (s**2 + b**2 * sx**2)
        a = np.sum(w * (yy - b * x)) / np.sum(w)
        return np.sum(w * (yy - a - b * x) ** 2)
    r = minimize_scalar(obj, bounds=(-3000, 0), method="bounded")
    b = r.x
    w = 1 / (s**2 + b**2 * sx**2)
    a = np.sum(w * (yy - b * x)) / np.sum(w)
    return a, b, r.fun


print("\n== map fits ==")
for idx, lab in (([0, 1, 2, 3], "legs1-4"), ([1, 2, 3], "legs2-4"), ([2, 3], "legs3-4"), ([1, 2], "legs2-3")):
    xi, yi, si = x200[idx], y[idx], sy[idx]
    beta, cov, res, c2 = wls(xi, yi, si)
    dof = len(idx) - 2
    p = chi2.sf(c2, dof) if dof > 0 else float("nan")
    print(f"{lab} plain: a {beta[0]:.1f} b {beta[1]:.1f} +- {np.sqrt(cov[1,1]):.1f}; chi2 {c2:.2f}/{dof} p {p:.3f}; res {np.round(res,1)}")
    be, ce, re_, c2e, see = effvar_iter(xi, yi, si, 0.019)
    pe = chi2.sf(c2e, dof) if dof > 0 else float("nan")
    print(f"{lab} effvar(0.019) iter: a {be[0]:.1f} b {be[1]:.1f} +- {np.sqrt(ce[1,1]):.1f}; chi2 {c2e:.2f} p {pe:.3f}; res {np.round(re_,1)}")
    if dof > 0:
        a_ml, b_ml, f_ml = effvar_ml(xi, yi, si, 0.019)
        print(f"{lab} effvar(0.019) ML : a {a_ml:.1f} b {b_ml:.1f}; chi2 {f_ml:.2f}")
    be2, ce2, re2, c2e2, _ = effvar_iter(xi, yi, si, 0.024)
    print(f"{lab} effvar(0.024) iter: a {be2[0]:.1f} b {be2[1]:.1f} +- {np.sqrt(ce2[1,1]):.1f}; chi2 {c2e2:.2f}")

print("\n== the map used: legs 1-4, effvar 0.019 ==")
be, ce, re_, c2e, see = effvar_iter(x200, y, sy, 0.019)
a, b = be
print(f"match = {a:.2f} + ({b:.2f}) x; cov {ce.tolist()}")
for xx in (0.6544, 0.6905, 0.700, 0.712, 0.7120, 0.7235, 0.730, 0.7334, 0.7562):
    v = np.array([1, xx])
    lse = float(np.sqrt(v @ ce @ v))
    print(f"  x {xx:.4f}: {a + b*xx:+.1f}, line se {lse:.1f}; cond sd (line,0.019 scatter,12.5) {np.sqrt(lse**2 + (b*0.019)**2 + 12.5**2):.1f}")
print(f"  x for +195.6: {(195.6 - a)/b:.4f}")
# the same with 201-step windows
be1, ce1, *_ = effvar_iter(x201, y, sy, 0.019)
print(f"201-step windows map: {be1[0]:.2f} + ({be1[1]:.2f}) x; at 0.712 {be1[0]+be1[1]*0.712:+.2f} vs {a+b*0.712:+.2f}")

print("\n== fourth point against legs 2-3 ==")
for x2, x3, lab in ((1.096, 0.881, "entry's"), (x200[1], x200[2], "recomputed")):
    bb = (y[2] - y[1]) / (x2 - x3)
    pred = y[2] + bb * (x3 - x200[3])
    r = (x3 - x200[3]) / (x2 - x3)
    lse = np.sqrt(((1 + r) * sy[2]) ** 2 + (r * sy[1]) ** 2)
    z = (y[3] - pred) / np.sqrt(lse**2 + sy[3] ** 2)
    print(f"  {lab}: slope {bb:.1f}; pred {pred:.1f}; resid {y[3]-pred:+.1f}; line se {lse:.1f}; z {z:+.2f}")
bb747 = 747
print(f"  747 rounded: -97.9 + 747*(0.881-0.772) = {-97.9 + 747*(0.881-0.772):.1f}; with 0.7716: {-97.9 + 747*(0.881-x200[3]):.1f}")

print("\n== timing ==")
idx = {int(s): i for i, s in enumerate(steps)}
t0 = times[idx[4415]]
t1 = times[idx[4519]]
print(f"  4415->4519 clock: {(t1-t0).total_seconds():.0f} s over 104 steps = {(t1-t0).total_seconds()/104:.1f} s a step")
s_sec = np.array([sec[idx[s]] for s in range(4416, 4520)])
print(f"  'seconds' field 4416-4519: mean {s_sec.mean():.1f}, median {np.median(s_sec):.1f}, max {s_sec.max():.1f}")
gaps = np.array([(times[idx[s]] - times[idx[s-1]]).total_seconds() for s in range(4416, 4520)])
print(f"  row gaps 4416-4519: mean {gaps.mean():.1f}, median {np.median(gaps):.1f}; 10 largest {np.sort(gaps)[-10:]}")
s_sec2 = np.array([sec[idx[s]] for s in range(4521, 4531)])
gaps2 = np.array([(times[idx[s]] - times[idx[s-1]]).total_seconds() for s in range(4521, 4531)])
print(f"  4521-4530: seconds mean {s_sec2.mean():.1f}, gaps mean {gaps2.mean():.1f} median {np.median(gaps2):.1f}")
for lo, hi in ((4001, 4400), (4201, 4414), (4100, 4519)):
    tt = (times[idx[hi]] - times[idx[lo - 1]]).total_seconds() / (hi - lo + 1)
    print(f"  clock {lo}-{hi}: {tt:.1f} s a step")
