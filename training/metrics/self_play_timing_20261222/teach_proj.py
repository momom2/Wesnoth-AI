# The teaching's curve: three forms fitted to log.jsonl, projected to the stored games' end,
# with the marginal gain a leg and a day.
import json
import math
import numpy as np
from scipy.optimize import least_squares

rows = {}
for text in open("C:/Users/momom2/wesnoth_runs/large_network/teaching/log.jsonl", encoding="utf-8"):
    if text.strip():
        r = json.loads(text)
        rows[r["step"]] = (r["decisions"], r["teacher_kl"], r["policy_ce"])
S = np.array(sorted(rows))
D = np.array([rows[s][0] for s in S], float)
K = np.array([rows[s][1] for s in S])
last = int(S[-1])
print("last step", last)


def win(a, b):
    k = (S >= a) & (S <= b)
    n = D[k].sum()
    m = (D[k] * K[k]).sum() / n
    return m, math.sqrt(((D[k] * (K[k] - m)) ** 2).sum()) / n


print("windows of 200 about each leg's end:")
legx = {}
for L in range(1000, 7000, 1000):
    m, s = win(L - 99, L + 100)
    legx[L] = m
    print(f"  {L}: {m:.4f} +- {s:.4f}")
print(
    "last 500 steps:",
    "%.4f +- %.4f" % win(last - 499, last),
    " the 500 before:",
    "%.4f +- %.4f" % win(last - 999, last - 500),
)
B = 100


def bins(lo, hi):
    x, y, e = [], [], []
    for a in range(lo, hi - B + 2, B):
        m, s = win(a, a + B - 1)
        x.append(a + (B - 1) / 2)
        y.append(m)
        e.append(s)
    return np.array(x), np.array(y), np.array(e)


forms = {
    "exponential to a floor": (lambda p, t: p[0] + p[1] * np.exp(-t / p[2]), [0.6, 1.5, 1500.0]),
    "power law to a floor": (lambda p, t: p[0] + p[1] * (t / 1000.0) ** (-p[2]), [0.3, 1.4, 0.8]),
    "power law to zero": (lambda p, t: p[0] * (t / 1000.0) ** (-p[1]), [1.6, 0.5]),
    "power law to the teachers 0.09": (lambda p, t: 0.09 + p[0] * (t / 1000.0) ** (-p[1]), [1.5, 0.6]),
}


def fit(f, p0, x, y, e):
    return least_squares(lambda p: (f(p, x) - y) / e, p0, max_nfev=20000)


LEG_DAYS = (1000 / 36.3 + 1.2) / 24
print(f"a leg takes {LEG_DAYS:.2f} days at 36.3 steps an hour and a 1.2-hour match")
for lo in (1001, 2001, 3001):
    x, y, e = bins(lo, last)
    print(f"\n== fitted from step {lo} ({len(x)} means) ==")
    for name, (f, p0) in forms.items():
        r = fit(f, p0, x, y, e)
        p = r.x

        def slope(t):
            return (f(p, np.array([t - 500.0])) - f(p, np.array([t + 500.0])))[0]

        out = [
            f"{t // 1000}k {f(p, np.array([float(t)]))[0]:.3f} (-{slope(t):.3f}/leg)"
            for t in (7000, 8000, 10000, 12000, 15000, 20000, 24600)
        ]
        print(f"  {name:32s} chi2/n {2 * r.cost / len(x):.2f}  p {np.round(p, 3)}")
        print("      " + "  ".join(out))
        for perleg in (0.030, 0.020, 0.010):
            t = np.arange(last, 24601, 50)
            g = np.array([slope(float(q)) for q in t])
            k = np.where(g < perleg)[0]
            print(
                f"      the fall drops under {perleg:.3f} nats a leg at step",
                int(t[k[0]]) if len(k) else "beyond 24,600",
            )
# hindcasts: fitted to T, predicting the 500 steps that start 1,000 later
print("\nhindcasts 1,000 steps ahead (T from 3,000 by 250), mean error (observed - forecast) and rms")
for name, (f, p0) in forms.items():
    err = []
    for T in range(3000, last - 1500 + 1, 250):
        x, y, e = bins(1001, T)
        p = fit(f, p0, x, y, e).x
        o, _ = win(T + 1001, T + 1500)
        err.append(o - f(p, np.array([T + 1250.0]))[0])
    err = np.array(err)
    print(
        f"  {name:32s} n={len(err)}  {err.mean():+.4f}  rms {math.sqrt((err**2).mean()):.4f}  last three {np.round(err[-3:], 3)}"
    )
# the matches' own slope
E = {
    1000: (-750.7, 54.0),
    2000: (-258.6, 15.8),
    3000: (-97.9, 12.8),
    4000: (-31.3, 12.3),
    5000: (-4.3, 12.3),
    6000: (32.2, 12.3),
}


def wls(xs, ys, ss):
    xs, ys, w = map(np.array, (xs, ys, [1 / s**2 for s in ss]))
    xm = (w * xs).sum() / w.sum()
    ym = (w * ys).sum() / w.sum()
    sxx = (w * (xs - xm) ** 2).sum()
    b = (w * (xs - xm) * (ys - ym)).sum() / sxx
    return ym - b * xm, b, 1 / math.sqrt(sxx)


for legs in ((3000, 4000, 5000, 6000), (4000, 5000, 6000)):
    a, b, s = wls([L / 1000 for L in legs], [E[L][0] for L in legs], [E[L][1] for L in legs])
    print(f"Elo a leg through {legs}: {b:+.1f} +- {s:.1f}  ->  {b / LEG_DAYS:+.1f} +- {s / LEG_DAYS:.1f} a day")
xs = [legx[L] for L in (4000, 5000, 6000)] + [0.0899]
ys = [E[L][0] for L in (4000, 5000, 6000)] + [190.3]
ss = [12.3, 12.3, 12.3, 5.4]
a, b, s = wls(xs, ys, ss)
print(f"Elo against KL through legs 4-6 and the teachers: {a:.1f} {b:+.1f} x (slope se {s:.1f})")
for k in (0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30):
    print(f"   KL {k:.2f} -> {a + b * k:+.0f}", end="")
print()
