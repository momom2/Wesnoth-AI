"""Stage 4: checks on the KL curves (frozen copy kl_rows.csv, steps 1..4,530).

(i)   hindcast: each form fitted on 100-step means 1,001-4,000 forecasts the mean of 4,001-4,500
      (the horizon now is 4,530 -> 5,000, 470 steps);
(ii)  the slope-decay form with the windows' own noise: each 200-step window drawn +- 0.019;
(iii) the exponential form c + a exp(-t/tau), the slope shrinking by a fixed factor a step;
(iv)  the power laws with t = the window's middle step;
(v)   the slope-decay form on the entry's data with straight-line slopes inside each leg;
(vi)  residuals of the latest 200-step windows about each curve fitted to 4,500.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit

ROWS = str(Path(__file__).resolve().parent / "kl_rows.csv")
data = np.genfromtxt(ROWS, delimiter=",", skip_header=1, usecols=(0, 1, 2))
step = data[:, 0].astype(int)
dec = data[:, 1]
kl = data[:, 2]
LAST = int(step[-1])
SC = 0.019


def wmean(lo, hi):
    m = (step >= lo) & (step <= hi)
    return float(np.sum(dec[m] * kl[m]) / np.sum(dec[m]))


def means100(first, last_step, tconv="end"):
    out = []
    lo = first
    while lo + 99 <= last_step:
        t = lo + 99 if tconv == "end" else lo + 49.5
        out.append((t, wmean(lo, lo + 99)))
        lo += 100
    return np.array(out)


def pl(t, c, a, b):
    return c + a * np.power(t / 1000.0, -b)


def pl0(t, a, b):
    return a * np.power(t / 1000.0, -b)


def ex(t, c, a, tau):
    return c + a * np.exp(-t / tau)


def avg_curve(f, lo, hi, tconv="end"):
    """Mean of a 100-step-window curve over the 100-step windows tiling lo..hi."""
    ts = [(s + 99) if tconv == "end" else (s + 49.5) for s in range(lo, hi + 1, 100)]
    return float(np.mean([f(t) for t in ts]))


def slope_decay_x(xw, t_last_end, target_lo, target_hi, pts):
    """pts: (t_mid, slope per step); level at the last window's middle; returns the mean level
    over target_lo..target_hi (per step), floor, q."""
    tm = np.array([q[0] for q in pts])
    s = np.array([-q[1] for q in pts])
    if np.any(s <= 0):
        return None
    L = np.vstack([np.log(tm), np.ones_like(tm)]).T
    (qn, lnA), *_ = np.linalg.lstsq(L, np.log(s), rcond=None)
    q = -qn
    A = np.exp(lnA)
    if q <= 1:
        return None
    drop = lambda t0, t1: A / (q - 1) * (t0 ** (1 - q) - t1 ** (1 - q))
    ts = np.arange(target_lo, target_hi + 1) + 0.0
    lev = xw - drop(t_last_end, ts)
    floor = xw - A / (q - 1) * t_last_end ** (1 - q)
    return float(lev.mean()), float(floor), float(q)


obs_45 = wmean(4001, 4500)
print(f"observed mean 4,001-4,500: {obs_45:.4f} (one 500-step mean scatters about {SC*np.sqrt(200/500):.4f})")

print("\n(i) hindcast from data to 4,000")
m = means100(1001, 4000)
t, y = m[:, 0], m[:, 1]
pf, cf = curve_fit(pl, t, y, p0=(0.3, 1.5, 0.8), maxfev=50000)
p0f, c0f = curve_fit(pl0, t, y, p0=(1.7, 0.6), maxfev=50000)
pe, ce = curve_fit(ex, t, y, p0=(0.7, 2.5, 1100.0), maxfev=50000)
for name, f in (("power, free floor", lambda tt: pl(tt, *pf)), ("power, floor 0", lambda tt: pl0(tt, *p0f)),
                ("exponential", lambda tt: ex(tt, *pe))):
    pred = avg_curve(f, 4001, 4500)
    print(f"  {name}: forecast {pred:.4f}; observed - forecast {obs_45 - pred:+.4f}"
          f" ({(obs_45 - pred)/(SC*np.sqrt(200/500)):+.2f} scatters of a 500-step mean)")
print(f"  params: free floor {np.round(pf,4)}, floor 0 {np.round(p0f,4)}, exponential {np.round(pe,4)}")
X = {c: wmean(c - 99, c + 100) for c in (1000, 2000, 3000)}
x3801 = wmean(3801, 4000)
pts = [(1500.5, (X[2000] - X[1000]) / 1000), (2500.5, (X[3000] - X[2000]) / 1000),
       (0.5 * (3000.5 + 3900.5), (x3801 - X[3000]) / (3900.5 - 3000.5))]
r = slope_decay_x(x3801, 3900.5, 4001, 4500, pts)
print(f"  slope decay (legs 2, 3, 4 to the 3,801-4,000 window): forecast {r[0]:.4f}; floor {r[1]:.4f}; q {r[2]:.3f};"
      f" observed - forecast {obs_45 - r[0]:+.4f} ({(obs_45 - r[0])/(SC*np.sqrt(200/500)):+.2f})")
print(f"  flat at 3,801-4,000 ({x3801:.4f}): observed - forecast {obs_45 - x3801:+.4f}"
      f" ({(obs_45 - x3801)/(SC*np.sqrt(200/500)):+.2f})")

print("\n(ii) the slope-decay form with each 200-step window drawn +- 0.019 (now: legs 2 to 5 so far)")
X4 = wmean(3901, 4100)
lat = wmean(LAST - 199, LAST)
base = [X[1000], X[2000], X[3000], X4, lat]
tmid = [1000.5, 2000.5, 3000.5, 4000.5, LAST - 99.5]
rng = np.random.default_rng(20261219)
vals, floors, bad = [], [], 0
for _ in range(20000):
    v = np.array(base) + rng.normal(0, SC, size=5)
    pts = [(0.5 * (tmid[i] + tmid[i + 1]), (v[i + 1] - v[i]) / (tmid[i + 1] - tmid[i])) for i in range(4)]
    rr = slope_decay_x(v[-1], tmid[-1], 4901, 5100, pts)
    if rr is None:
        bad += 1
        continue
    vals.append(rr[0])
    floors.append(rr[1])
vals = np.array(vals)
floors = np.array(floors)
print(f"  centred 5,000: median {np.median(vals):.4f}, mean {vals.mean():.4f}, sd {vals.std():.4f},"
      f" 16-84% {np.percentile(vals,16):.4f} to {np.percentile(vals,84):.4f};"
      f" floor median {np.median(floors):.3f} (16-84% {np.percentile(floors,16):.3f} to {np.percentile(floors,84):.3f});"
      f" {bad} of 20000 draws had a slope >= 0 or q <= 1 (no floor)")
# with the leg-5 slope left out (legs 2-4, level at the 4,000 window), noise on the windows
vals2, bad2 = [], 0
for _ in range(20000):
    v = np.array(base[:4]) + rng.normal(0, SC, size=4)
    pts = [(0.5 * (tmid[i] + tmid[i + 1]), (v[i + 1] - v[i]) / (tmid[i + 1] - tmid[i])) for i in range(3)]
    rr = slope_decay_x(v[-1], tmid[3], 4901, 5100, pts)
    if rr is None:
        bad2 += 1
        continue
    vals2.append(rr[0])
vals2 = np.array(vals2)
print(f"  legs 2-4 only: centred 5,000 median {np.median(vals2):.4f}, sd {vals2.std():.4f}; {bad2} draws without a floor")

print("\n(iii) the exponential form on 100-step means 1,001-4,500")
m = means100(1001, 4500)
t, y = m[:, 0], m[:, 1]
pe, ce = curve_fit(ex, t, y, p0=(0.7, 2.5, 1100.0), maxfev=50000)
x5 = avg_curve(lambda tt: ex(tt, *pe), 4901, 5100)
draws = rng.multivariate_normal(pe, ce, size=20000)
x5d = np.array([avg_curve(lambda tt: ex(tt, *d), 4901, 5100) for d in draws[:5000]])
r200 = []
lo = 1001
while lo + 199 <= LAST:
    r200.append(wmean(lo, lo + 199) - avg_curve(lambda tt: ex(tt, *pe), lo, lo + 199))
    lo += 200
print(f"  c {pe[0]:.4f} +- {np.sqrt(ce[0,0]):.4f}, a {pe[1]:.3f}, tau {pe[2]:.0f} +- {np.sqrt(ce[2,2]):.0f};"
      f" centred 5,000 {x5:.4f} (parameter sd {x5d.std():.4f}); 200-step scatter"
      f" {np.sqrt(np.sum(np.square(r200))/(len(r200)-3)):.4f}; last three 200-step residuals {np.round(r200[-3:],4)}")

print("\n(iv) the power laws with t = the window's middle step, data to 4,500")
m = means100(1001, 4500, "mid")
t, y = m[:, 0], m[:, 1]
pf, cf = curve_fit(pl, t, y, p0=(0.3, 1.5, 0.8), maxfev=50000)
p0f, c0f = curve_fit(pl0, t, y, p0=(1.7, 0.6), maxfev=50000)
print(f"  free floor {np.round(pf,4)}: centred 5,000 {avg_curve(lambda tt: pl(tt,*pf), 4901, 5100, 'mid'):.4f};"
      f" floor 0 {np.round(p0f,4)}: {avg_curve(lambda tt: pl0(tt,*p0f), 4901, 5100, 'mid'):.4f}")

print("\n(v) the slope-decay form on the entry's data (to 3,949) with straight-line slopes inside legs")
m = means100(1001, 3949, "mid")
legs = ((1001, 2000), (2001, 3000), (3001, 3900))
pts = []
for lo_, hi_ in legs:
    sel = (m[:, 0] >= lo_) & (m[:, 0] <= hi_)
    sl = np.polyfit(m[sel, 0], m[sel, 1], 1)[0]
    pts.append((0.5 * (lo_ + hi_), sl))
x3750 = wmean(3750, 3949)
r = slope_decay_x(x3750, 3849.5, 4901, 5100, pts)
print(f"  slopes per 1,000 {[round(1000*s, 4) for _, s in pts]}: q {r[2]:.3f}; floor {r[1]:.4f};"
      f" centred 5,000 {r[0]:.4f} -> 747 map from (0.881, -97.9): {-97.9 + 747*(0.881 - r[0]):+.1f}")
# the slope of legs 2-3 boundary windows for q, the in-leg slope of leg 4 as the slope now
q23 = np.log((X[2000] - X[1000]) / (X[3000] - X[2000])) / np.log(2500.5 / 1500.5)
s4 = -pts[2][1]
rem = s4 * 3849.5 / (q23 - 1)
print(f"  q from legs 2-3 windows {q23:.3f} with the leg-4 in-leg slope {1000*s4:.4f} a 1,000 as the slope at 3,849.5:"
      f" floor {x3750 - rem:.4f}")

print("\n(vi) residuals (observed - curve) of the latest windows, curves fitted to 4,500 (t = end)")
m = means100(1001, 4500)
t, y = m[:, 0], m[:, 1]
pf, cf = curve_fit(pl, t, y, p0=(0.3, 1.5, 0.8), maxfev=50000)
p0f, c0f = curve_fit(pl0, t, y, p0=(1.7, 0.6), maxfev=50000)
pe, ce = curve_fit(ex, t, y, p0=(0.7, 2.5, 1100.0), maxfev=50000)
for lo_, hi_ in ((3601, 3800), (3801, 4000), (4001, 4200), (4201, 4400), (4301, 4500), (4001, 4500)):
    o = wmean(lo_, hi_)
    print(f"  {lo_}-{hi_}: observed {o:.4f}; free floor {o - avg_curve(lambda tt: pl(tt,*pf), lo_, hi_):+.4f},"
          f" floor 0 {o - avg_curve(lambda tt: pl0(tt,*p0f), lo_, hi_):+.4f},"
          f" exponential {o - avg_curve(lambda tt: ex(tt,*pe), lo_, hi_):+.4f}")
