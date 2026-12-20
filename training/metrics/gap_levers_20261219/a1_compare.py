"""Item 1, the forms against the steps the forecast did not see. Each form is
fitted to the 100-step means of steps 1,001-4,500 (the forecast's data,
training/metrics/forecast_20261219/, read to step 4,530) and to 1,001-4,900;
its own prediction of the line through steps 3,926-4,925 and of the
200-step windows is set against the logged steps, with block-bootstrap
errors. Also a shifted power law fitted from step 101 (the warmup out)."""
import warnings

import numpy as np
from scipy.optimize import curve_fit

from a1_common import block_means, log_table, wmean

warnings.filterwarnings("ignore")
t = log_table()
s, d, kl = t["step"], t["decisions"], t["teacher_kl"]
rng = np.random.default_rng(20261219)
blk = block_means(s, kl, d, 100, first=1, last=4900)
bx = np.array([b[0] for b in blk], float)
by = np.array([b[1] for b in blk])


def expf(x, c, a, tau):
    return c + a * np.exp(-x / tau)


def powf(x, c, a, p):
    return c + a * x ** (-p)


def pow0(x, a, p):
    return a * x ** (-p)


def powshift(x, c, a, p, x0):
    return c + a * (x + x0) ** (-p)


FORMS = (("exponential", expf, (0.7, 2.0, 1000.0)), ("power, free floor", powf, (0.4, 50.0, 0.8)),
         ("power, floor 0", pow0, (30.0, 0.5)))


def wline(y, a, b):
    m = (s >= a) & (s <= b)
    x, w, yy = s[m].astype(float), d[m], y[m]
    xm, ym = wmean(x, w), wmean(yy, w)
    return float(np.sum(w * (x - xm) * (yy - ym)) / np.sum(w * (x - xm) ** 2))


def wwin(y, a, b):
    m = (s >= a) & (s <= b)
    return wmean(y[m], d[m])


_m = (bx >= 1100) & (bx <= 4900)
_pt, _ = curve_fit(expf, bx[_m], by[_m], p0=(0.7, 2.0, 1000.0), maxfev=200000)
TREND = expf(s.astype(float), *_pt)          # for detrending only
RES = kl - TREND


def boot(stat, reps=2000, block=50):
    """Residual moving-block bootstrap: the steps 3,526-4,925 get the trend
    plus blocks of 50 (residual, decisions) pairs drawn from steps
    2,501-4,925, so the slow wander of the residuals (autocorrelation about
    +0.1 out to 20 steps, a1_events) is carried; the rest of the series is
    kept as logged."""
    idx = np.flatnonzero((s >= 3526) & (s <= 4925))
    pool = np.flatnonzero((s >= 2501) & (s <= 4925))
    n, npool = len(idx), len(pool)
    out = []
    for _ in range(reps):
        st = rng.integers(0, npool - block + 1, n // block + 1)
        take = pool[np.concatenate([np.arange(q, q + block) for q in st])[:n]]
        y = kl.copy()
        y[idx] = TREND[idx] + RES[take]
        dd = d.copy()
        dd[idx] = d[take]
        out.append(stat(y, dd))
    return float(np.std(out))


obs_slope = wline(kl, 3926, 4925) * 1000
obs_w = {w: wwin(kl, *w) for w in ((3726, 3925), (4326, 4525), (4526, 4725), (4726, 4925))}
obs_diff = obs_w[(4726, 4925)] - obs_w[(3726, 3925)]


def _slope_dd(y, dd):
    m = (s >= 3926) & (s <= 4925)
    x, w, yy = s[m].astype(float), dd[m], y[m]
    xm, ym = np.sum(x * w) / w.sum(), np.sum(yy * w) / w.sum()
    return np.sum(w * (x - xm) * (yy - ym)) / np.sum(w * (x - xm) ** 2) * 1000


def _win_dd(a, b):
    def f(y, dd):
        m = (s >= a) & (s <= b)
        return np.sum(y[m] * dd[m]) / dd[m].sum()
    return f


se_slope = boot(_slope_dd)
se_w = boot(_win_dd(4726, 4925))
se_diff = boot(lambda y, dd: _win_dd(4726, 4925)(y, dd) - _win_dd(3726, 3925)(y, dd))
print(f"logged: line through steps 3,926-4,925 {obs_slope:+.4f} ± {se_slope:.4f} nats a 1,000 steps;"
      f" window 4,726-4,925 {obs_w[(4726, 4925)]:.4f} ± {se_w:.4f}; 4,726-4,925 minus 3,726-3,925"
      f" {obs_diff:+.4f} ± {se_diff:.4f}")
print("  (errors: the trend plus residuals drawn in blocks of 50 steps from steps 2,501-4,925)")
for lab, last in (("fitted to 1,001-4,500 (the forecast's data)", 4500), ("fitted to 1,001-4,900", 4900)):
    m = (bx >= 1100) & (bx <= last)
    print(f"\n-- {lab}, {m.sum()} blocks --")
    print("  form                floor     slope of its line 3,926-4,925   its window 4,726-4,925 (logged - form)"
          "   its difference of windows   at 5,000 (window 4,901-5,100)")
    for name, f, p0 in FORMS:
        p, cov = curve_fit(f, bx[m], by[m], p0=p0, maxfev=200000)
        fy = f(s.astype(float), *p)
        fs = wline(fy, 3926, 4925) * 1000
        fw = wwin(fy, 4726, 4925)
        fd = fw - wwin(fy, 3726, 3925)
        f50 = float(np.mean(f(np.arange(4901, 5101, dtype=float), *p)))
        floor = f"{p[0]:.3f}" if f is not pow0 else "0"
        print(f"  {name:18s}  {floor:6s}    {fs:+.4f} ({(obs_slope - fs) / se_slope:+.1f} SE)"
              f"              {fw:.4f} ({obs_w[(4726, 4925)] - fw:+.4f}, {(obs_w[(4726, 4925)] - fw) / se_w:+.1f} SE)"
              f"          {fd:+.4f} ({(obs_diff - fd) / se_diff:+.1f} SE)        {f50:.4f}")

print("\n-- the warmup out: a shifted power law c + a (t + t0)^-p over the 100-step means of steps 101-4,900 --")
m = (bx >= 200) & (bx <= 4900)
try:
    p, cov = curve_fit(powshift, bx[m], by[m], p0=(0.5, 50.0, 0.8, 100.0), maxfev=400000,
                       bounds=([-5, 0, 0.05, -99], [5, 1e6, 5, 5000]))
    se = np.sqrt(np.diag(cov))
    r = by[m] - powshift(bx[m], *p)
    print(f"  floor {p[0]:.3f} ± {se[0]:.3f}, exponent {p[2]:.2f}, shift {p[3]:.0f}; rms {np.sqrt(np.mean(r**2)):.4f};"
          f" rms from 1,001 {np.sqrt(np.mean(r[bx[m] >= 1100]**2)):.4f}; slope at 4,800"
          f" {(powshift(4801.0, *p) - powshift(4799.0, *p)) / 2 * 1000:+.4f} a 1,000 steps;"
          f" at 5,000 {np.mean(powshift(np.arange(4901, 5101, dtype=float), *p)):.4f}")
except Exception as e:      # noqa: BLE001 - reported
    print("  no fit:", type(e).__name__, e)
m2 = (bx >= 200) & (bx <= 4900)
p, cov = curve_fit(lambda x, c, a1, t1, a2, t2: c + a1 * np.exp(-x / t1) + a2 * np.exp(-x / t2),
                   bx[m2], by[m2], p0=(0.7, 2.0, 300.0, 1.0, 1500.0), maxfev=400000)
se = np.sqrt(np.diag(cov))
f2 = lambda x: p[0] + p[1] * np.exp(-x / p[2]) + p[3] * np.exp(-x / p[4])   # noqa: E731
r = by[m2] - f2(bx[m2])
print(f"  two exponentials from 101: floor {p[0]:.3f} ± {se[0]:.3f}, time constants {p[2]:.0f} and {p[4]:.0f};"
      f" rms {np.sqrt(np.mean(r**2)):.4f}; slope at 4,800 {(f2(4801.0) - f2(4799.0)) / 2 * 1000:+.4f};"
      f" at 5,000 {np.mean(f2(np.arange(4901, 5101, dtype=float))):.4f}")

print("\n-- the value head's held-out cross-entropy (decision-weighted, 500-step windows) --")
v = t["value_ce"]
for a in range(1, 4926, 500):
    b = min(a + 499, 4925)
    print(f"  {a:5d}-{b:5d}: {wwin(v, a, b):.4f}", end="")
print()
print(f"  line through 3,926-4,925: {wline(v, 3926, 4925) * 1000:+.4f} a 1,000 steps")
