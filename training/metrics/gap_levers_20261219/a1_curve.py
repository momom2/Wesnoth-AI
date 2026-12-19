"""Item 1: the held-out curve. Each log.jsonl row's teacher_kl, policy_ce and
value_ce are read on its group before the step, on games never taught.
Windows, fits over steps and over decisions taught, the slope now, and the
forms' floors against the forecast's (training/metrics/forecast_20261219/)."""
import warnings

import numpy as np
from scipy.optimize import curve_fit

from a1_common import block_means, log_table, wmean

warnings.filterwarnings("ignore")
t = log_table()
s, d, kl, ce, vce = t["step"], t["decisions"], t["teacher_kl"], t["policy_ce"], t["value_ce"]
k, ts = t["game_sides"], t["time_steps"]
cum = np.cumsum(d)
rng = np.random.default_rng(20261219)


def win(a, b, x=kl):
    sel = (s >= a) & (s <= b)
    return wmean(x[sel], d[sel])


print("== A. Windows (decision-weighted means of each step's own reading) ==")
print("centred 200-step windows, steps c-99..c+100 (the forecast's form):")
for c in (1000, 2000, 3000, 4000):
    print(f"  c={c}: KL {win(c-99, c+100):.4f}  policy_ce {win(c-99, c+100, ce):.4f}  value_ce {win(c-99, c+100, vce):.4f}"
          f"  decisions taught at c {int(cum[s == c][0]):,}")
print("100-step blocks from 4,001 (KL, policy_ce, value_ce, decisions in block):")
for a in range(4001, 4926, 100):
    b = min(a + 99, 4925)
    sel = (s >= a) & (s <= b)
    print(f"  {a}-{b}: {win(a, b):.4f} {win(a, b, ce):.4f} {win(a, b, vce):.4f} {int(d[sel].sum()):,}")
print(f"  latest 200 (4,726-4,925): KL {win(4726, 4925):.4f}; 200 before (4,526-4,725): {win(4526, 4725):.4f};"
      f" 4,326-4,525: {win(4326, 4525):.4f}")

# ---- composition: how the group's length moves its reading ----
print("\n== B. Composition: the reading against the group's length (steps 1,001-4,925) ==")
blk = block_means(s, kl, d, 100, first=1, last=4900)
bx = np.array([b[0] for b in blk], float)
by = np.array([b[1] for b in blk])


def expf(x, c, a, tau):
    return c + a * np.exp(-x / tau)


def powf(x, c, a, p):
    return c + a * x ** (-p)


def pow0(x, a, p):
    return a * x ** (-p)


sel_t = bx >= 1000
pe, _ = curve_fit(expf, bx[sel_t], by[sel_t], p0=(0.7, 2.0, 1000), maxfev=20000)
post = s > 1000
trend = expf(s, *pe)
res = kl - trend
side_len = d / k
X = np.column_stack([np.ones(post.sum()), np.log(side_len[post]), (k[post] < 4).astype(float)])
beta, *_ = np.linalg.lstsq(X * np.sqrt(d[post])[:, None], res[post] * np.sqrt(d[post]), rcond=None)
fit = X @ beta
r2 = 1 - np.sum(d[post] * (res[post] - fit) ** 2) / np.sum(d[post] * (res[post] - wmean(res[post], d[post])) ** 2)
print(f"residual from the exponential trend ~ log(decisions per side) + (sides<4): coefficients {np.round(beta, 4)},"
      f" weighted R^2 {r2:.3f}")
print(f"per-step residual sd (decision-weighted) {np.sqrt(wmean(res[post]**2, d[post])):.4f};"
      f" after the length terms {np.sqrt(wmean((res[post]-fit)**2, d[post])):.4f}")
for lo, hi in ((0, 120), (120, 200), (200, 300), (300, 450), (450, 2000)):
    m = post & (side_len >= lo) & (side_len < hi)
    print(f"  decisions per side {lo}-{hi}: {m.sum()} steps, mean residual {wmean(res[m], d[m]):+.4f}")
adj = kl.copy()
adj[post] = kl[post] - (fit - beta[0])          # the length terms removed, level kept

# ---- C. fits over 100-step means ----
print("\n== C. Fits to 100-step means (each at its block's last step; x = step or decisions taught) ==")
blkd = [(int(cum[s == b[0]][0]), b[1]) for b in blk]
dx = np.array([b[0] for b in blkd], float)


def slope_at(f, p, x0, dxdt=1.0):
    h = 1.0
    return (f(x0 + h, *p) - f(x0 - h, *p)) / (2 * h) * dxdt


rate_now = float(np.mean(d[(s > 3925)]))         # decisions a step over the last 1,000 steps
print(f"decisions a step over steps 3,926-4,925: {rate_now:.1f}")
for lab, first, last in (("from step 1 (warmup in)", 1, 4900), ("from step 101 (warmup out)", 101, 4900),
                         ("from step 1,001 (the forecast's start)", 1001, 4900),
                         ("from 1,001 to 4,500 (the forecast's data)", 1001, 4500)):
    m = (bx >= first + 99) & (bx <= last)
    print(f"-- {lab}: {m.sum()} blocks")
    for xlab, xx in (("steps", bx), ("decisions", dx)):
        for name, f, p0 in (("exponential", expf, (0.7, 3.0, 1000.0 if xlab == "steps" else 1e6)),
                            ("power, free floor", powf, (0.4, 50.0, 0.8)),
                            ("power, floor 0", pow0, (30.0, 0.5))):
            try:
                p, cov = curve_fit(f, xx[m], by[m], p0=p0, maxfev=200000)
                resid = by[m] - f(xx[m], *p)
                rms = float(np.sqrt(np.mean(resid ** 2)))
                se = np.sqrt(np.diag(cov))
                x48 = 4800.0 if xlab == "steps" else float(cum[s == 4800][0])
                x50 = 5000.0 if xlab == "steps" else float(cum[-1] + 75 * rate_now)
                dxdt = 1.0 if xlab == "steps" else rate_now
                sl = slope_at(f, p, x48, 1.0) * dxdt * 1000
                floor = f"floor {p[0]:.3f} ± {se[0]:.3f}" if f is not pow0 else "floor 0"
                extra = (f"tau {p[2]:.0f}" if f is expf else f"exponent {p[-1]:.2f}")
                print(f"   {xlab:9s} {name:18s} {floor:22s} {extra:16s} at 5,000 {f(x50, *p):.3f}"
                      f"  slope at 4,800 {sl:+.4f} a 1,000 steps  rms {rms:.4f}")
            except Exception as e:      # noqa: BLE001 - a form that does not fit is reported, not hidden
                print(f"   {xlab:9s} {name:18s} no fit ({type(e).__name__})")

# ---- D. the slope now, from the steps themselves ----
print("\n== D. The slope now: weighted line through each step's reading, block bootstrap (blocks of 50 steps) ==")


def line_slope(a, b, y):
    m = (s >= a) & (s <= b)
    x = s[m] - s[m].mean()
    w = d[m]
    yy = y[m]
    xm = wmean(x, w)
    ym = wmean(yy, w)
    return float(np.sum(w * (x - xm) * (yy - ym)) / np.sum(w * (x - xm) ** 2))


def boot_slope(a, b, y, reps=2000, block=50):
    idx = np.flatnonzero((s >= a) & (s <= b))
    n = len(idx)
    nb = n // block
    out = []
    for _ in range(reps):
        starts = rng.integers(0, n - block + 1, nb)
        take = np.concatenate([idx[st:st + block] for st in starts])
        x = s[take].astype(float)
        w = d[take]
        yy = y[take]
        xm, ym = wmean(x, w), wmean(yy, w)
        out.append(np.sum(w * (x - xm) * (yy - ym)) / np.sum(w * (x - xm) ** 2))
    return float(np.std(out))


for a, b in ((2926, 3925), (3426, 4425), (3926, 4925), (4426, 4925), (4526, 4925)):
    for lab, y in (("raw", kl), ("length-adjusted", adj)):
        sl = line_slope(a, b, y) * 1000
        se = boot_slope(a, b, y) * 1000
        print(f"  steps {a}-{b} ({lab:15s}): {sl:+.4f} ± {se:.4f} nats a 1,000 steps")
for a, b in ((2926, 3925), (3926, 4925)):
    m = (s >= a) & (s <= b)
    dd = d[m].sum()
    sl = line_slope(a, b, adj) * 1000
    print(f"  steps {a}-{b}: {dd:,.0f} decisions taught; slope a million decisions {sl / (dd / 1000) * 1e6 / 1000:+.4f}")

# ---- E. what each floor implies for the slope now ----
print("\n== E. The slope each registered floor implies at the latest level ==")
lvl = win(4726, 4925)
lvl_prev = win(3726, 3925)
print(f"level 4,726-4,925 {lvl:.4f} (centre 4,825.5); 3,726-3,925 {lvl_prev:.4f};"
      f" difference over 1,000 steps {lvl - lvl_prev:+.4f}")
for c in (0.700, 0.683, 0.717):
    # exponential: y - c = A exp(-t/tau); the two windows give tau, then the slope at the latest window
    r = (lvl - c) / (lvl_prev - c)
    if 0 < r < 1:
        tau = 1000 / np.log(1 / r)
        print(f"  exponential floor {c:.3f}: tau from the two windows {tau:.0f} steps, slope now"
              f" {-(lvl - c) / tau * 1000:+.4f} a 1,000 steps")
    else:
        print(f"  exponential floor {c:.3f}: the windows do not fit (ratio {r:.3f})")
for c in (0.36, 0.50, 0.63):
    # power law: y - c = A t^-p; p from the two windows
    p = np.log((lvl_prev - c) / (lvl - c)) / np.log(4825.5 / 3825.5)
    print(f"  power-law floor {c:.2f}: exponent from the two windows {p:.2f}, slope now"
          f" {-p * (lvl - c) / 4825.5 * 1000:+.4f} a 1,000 steps")
