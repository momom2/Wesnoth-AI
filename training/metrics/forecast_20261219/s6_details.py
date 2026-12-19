"""Stage 6: details for the entry (frozen copy kl_rows.csv, steps 1..4,530).

(a) the map on the 16:00 entry's own window form (201 steps, c-100..c+100);
(b) the step each curve (fitted to 4,500) reaches 0.483, the four-point map's KL for +195.6;
(c) the 4,801-5,000 window against the centred 4,901-5,100 on each curve.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit

ROWS = str(Path(__file__).resolve().parent / "kl_rows.csv")
data = np.genfromtxt(ROWS, delimiter=",", skip_header=1, usecols=(0, 1, 2))
step = data[:, 0].astype(int)
dec = data[:, 1]
kl = data[:, 2]
SC = 0.019
MATCH = {1000: (-750.6850300793159, 53.965347007419574), 2000: (-258.58142864095254, 15.835863679995244),
         3000: (-97.93984387863182, 12.767022362794439), 4000: (-31.31468615503807, 12.325929242676455)}


def wmean(lo, hi):
    m = (step >= lo) & (step <= hi)
    return float(np.sum(dec[m] * kl[m]) / np.sum(dec[m]))


def mapfit(xs):
    ys = np.array([MATCH[c][0] for c in (1000, 2000, 3000, 4000)])
    ss = np.array([MATCH[c][1] for c in (1000, 2000, 3000, 4000)])
    b = -750.0
    for _ in range(100):
        w = 1 / (ss ** 2 + (b * SC) ** 2)
        A = np.vstack([np.ones(4), xs]).T
        C = np.linalg.inv(A.T @ np.diag(w) @ A)
        a, bn = C @ A.T @ np.diag(w) @ ys
        if abs(bn - b) < 1e-10:
            break
        b = bn
    return a, b, C


x200 = np.array([wmean(c - 99, c + 100) for c in (1000, 2000, 3000, 4000)])
x201 = np.array([wmean(c - 100, c + 100) for c in (1000, 2000, 3000, 4000)])
for name, xs in (("200-step c-99..c+100", x200), ("201-step c-100..c+100", x201)):
    a, b, C = mapfit(xs)
    print(f"(a) {name}: x {np.round(xs,4)}; match = {a:.1f} {b:+.1f} x (slope se {np.sqrt(C[1,1]):.1f});"
          f" at 0.712: {a+b*0.712:+.1f}; at 0.733: {a+b*0.733:+.1f}; at 0.6905: {a+b*0.6905:+.1f}")


def means100(first, last_step):
    out, lo = [], first
    while lo + 99 <= last_step:
        out.append((lo + 99, wmean(lo, lo + 99)))
        lo += 100
    return np.array(out)


pl = lambda t, c, a, b: c + a * np.power(t / 1000.0, -b)
pl0 = lambda t, a, b: a * np.power(t / 1000.0, -b)
ex = lambda t, c, a, tau: c + a * np.exp(-t / tau)
m = means100(1001, 4500)
t, y = m[:, 0], m[:, 1]
pf, _ = curve_fit(pl, t, y, p0=(0.3, 1.5, 0.8), maxfev=50000)
p0f, _ = curve_fit(pl0, t, y, p0=(1.7, 0.6), maxfev=50000)
pe, _ = curve_fit(ex, t, y, p0=(0.7, 2.5, 1100.0), maxfev=50000)


def cross(f, target):
    lo, hi = 1000.0, 1e7
    if f(hi) > target:
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > target else (lo, mid)
    return round(0.5 * (lo + hi))


a, b, C = mapfit(x200)
xt = (195.6 - a) / b
print(f"(b) KL for +195.6 on the four-point map: {xt:.4f}")
for name, f in (("power, free floor", lambda tt: pl(tt, *pf)), ("power, floor 0", lambda tt: pl0(tt, *p0f)),
                ("exponential", lambda tt: ex(tt, *pe))):
    # a t=end curve: the 200-step window ending at T is the mean of f(T-100) and f(T)
    w = lambda T: 0.5 * (f(T - 100) + f(T))
    print(f"  {name}: 0.483 at step {cross(w, xt)}; 0.49 at {cross(w, 0.49)}; 0.48 at {cross(w, 0.48)};"
          f" (c) 4,801-5,000 {0.5*(f(4900)+f(5000)):.4f} vs 4,901-5,100 {0.5*(f(5000)+f(5100)):.4f}")
