"""Stage 3: the step-5,000 forecast from the frozen copy kl_rows.csv (log.jsonl to step 4,530).

1. Centred 200-step windows (decision-weighted) at each match step, and the latest 200 steps.
2. The map KL -> match: weighted line on four points; legs 3-4; legs 2-4; the 747 map's residual.
3. The KL to step 5,000: power law (free floor, floor 0) on 100-step means from step 1,001,
   t = the window's last step (the convention that reproduces the 16:00 entry's 0.27 and 11,300);
   the slope-decay form (per-leg slopes between centred windows, a power of the step,
   integrated: the reconstruction that reproduces the entry's 0.55, +20 and ~+128).
4. The prediction for the step-5,000 match, and the curves' separation.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import chi2

ROWS = str(Path(__file__).resolve().parent / "kl_rows.csv")
data = np.genfromtxt(ROWS, delimiter=",", skip_header=1, usecols=(0, 1, 2))
step = data[:, 0].astype(int)
dec = data[:, 1]
kl = data[:, 2]
LAST = int(step[-1])

# legs.json (Elo, se) of the four leg matches
MATCH = {1000: (-750.6850300793159, 53.965347007419574),
         2000: (-258.58142864095254, 15.835863679995244),
         3000: (-97.93984387863182, 12.767022362794439),
         4000: (-31.31468615503807, 12.325929242676455)}
SE_NEW = 12.5      # the fifth match's own standard error (the last two read 12.8 and 12.3)
SCATTER = 0.019    # the 16:00 entry's scatter of 200-step means about a smooth curve; re-read below
TARGET = 195.6     # the series of rounds 609-1027 (16:00 entry)


def wmean(lo, hi):
    m = (step >= lo) & (step <= hi)
    return float(np.sum(dec[m] * kl[m]) / np.sum(dec[m])), int(m.sum())


def p(s):
    print(s)


p(f"data: steps 1..{LAST}")
p("\n== 1. centred windows ==")
X = {}
for c in (1000, 2000, 3000, 4000):
    X[c] = wmean(c - 99, c + 100)[0]
    p(f"  {c-99}-{c+100}: {X[c]:.4f}")
lat, n = wmean(LAST - 199, LAST)
p(f"  latest 200 ({LAST-199}-{LAST}): {lat:.4f}")
for lo, hi in ((3801, 4000), (4001, 4200), (4201, 4400), (4301, 4500), (4401, LAST)):
    p(f"  {lo}-{hi}: {wmean(lo, hi)[0]:.4f} (n={wmean(lo, hi)[1]})")

# ---------------------------------------------------------------- 2. the map
p("\n== 2. the map from the KL to the match ==")
xs = np.array([X[c] for c in (1000, 2000, 3000, 4000)])
ys = np.array([MATCH[c][0] for c in (1000, 2000, 3000, 4000)])
ss = np.array([MATCH[c][1] for c in (1000, 2000, 3000, 4000)])


def wls(x, y, s):
    """Weighted straight line y = a + b x; returns a, b, cov, chi2, dof."""
    w = 1.0 / s ** 2
    A = np.vstack([np.ones_like(x), x]).T
    W = np.diag(w)
    cov = np.linalg.inv(A.T @ W @ A)
    a, b = cov @ A.T @ W @ y
    r = y - (a + b * x)
    c2 = float(np.sum(w * r ** 2))
    return a, b, cov, c2, len(x) - 2, r


def line_report(name, idx, xnoise=0.0):
    x, y, s = xs[idx], ys[idx], ss[idx].copy()
    b_prev = 750.0
    for _ in range(50):  # effective variance: the match's se and the window's scatter through the slope
        se = np.sqrt(s ** 2 + (b_prev * xnoise) ** 2)
        a, b, cov, c2, dof, r = wls(x, y, se)
        if abs(b - b_prev) < 1e-9:
            break
        b_prev = b
    pv = chi2.sf(c2, dof) if dof > 0 else float("nan")
    p(f"  {name} (x scatter {xnoise}): slope {-b:.1f} +- {np.sqrt(cov[1,1]):.1f} Elo a nat;"
      f" chi2 {c2:.2f} on {dof} dof (p {pv:.3f}); residuals {np.round(r, 1)}")
    return a, b, cov, c2, dof


fits = {}
for xn in (0.0, SCATTER):
    fits[("all4", xn)] = line_report("legs 1-4", [0, 1, 2, 3], xn)
    fits[("2to4", xn)] = line_report("legs 2-4", [1, 2, 3], xn)
    fits[("3to4", xn)] = line_report("legs 3-4", [2, 3], xn)
    fits[("2to3", xn)] = line_report("legs 2-3", [1, 2], xn)

# two-point slopes with their se (from the matches' se, and with the windows' scatter)
for (i, j) in ((1, 2), (2, 3), (1, 3), (0, 1)):
    dx = xs[i] - xs[j]
    b = (ys[j] - ys[i]) / dx
    se_m = np.sqrt(ss[i] ** 2 + ss[j] ** 2) / dx
    se_x = abs(b) * np.sqrt(2) * SCATTER / dx
    p(f"  two-point legs {i+1}-{j+1}: dKL {dx:.4f}, dElo {ys[j]-ys[i]:.1f}: {b:.1f} Elo a nat,"
      f" se {se_m:.1f} (matches) / {np.hypot(se_m, se_x):.1f} (with the windows' scatter)")

# Does the fourth point fit the 747 map (legs 2-3)?
p("  -- the fourth point against the map of legs 2 to 3 --")
for label, x2, x3, x4 in (("entry's x (1.096, 0.881) and 3,901-4,100", 1.096, 0.881, X[4000]),
                          ("recomputed windows", X[2000], X[3000], X[4000]),
                          ("entry's x and 3,801-4,000 (0.7956)", 1.096, 0.881, wmean(3801, 4000)[0])):
    b23 = (ys[2] - ys[1]) / (x2 - x3)
    r = (x3 - x4) / (x2 - x3)
    pred = ys[2] + b23 * (x3 - x4)
    var_line = ss[2] ** 2 * (1 + r) ** 2 + ss[1] ** 2 * r ** 2
    var_x = (b23 * SCATTER) ** 2 * ((1 + r) ** 2 + r ** 2 + 1)  # x2, x3, x4 each scatter 0.019
    z0 = (ys[3] - pred) / np.sqrt(var_line + ss[3] ** 2)
    z1 = (ys[3] - pred) / np.sqrt(var_line + var_x + ss[3] ** 2)
    p(f"  {label}: slope {b23:.1f}; map gives {pred:+.1f} at x4={x4:.4f}; match {ys[3]:+.1f};"
      f" residual {ys[3]-pred:+.1f}; z {z0:+.2f} (matches' se) / {z1:+.2f} (with windows' scatter);"
      f" se line {np.sqrt(var_line):.1f}")

# ---------------------------------------------------------------- 3. the KL curves
p("\n== 3. the KL to step 5,000 ==")


def means100(first, last_step):
    out = []
    lo = first
    while lo + 99 <= last_step:
        out.append((lo + 99, wmean(lo, lo + 99)[0]))
        lo += 100
    return np.array(out)


def pl(t, c, a, b):
    return c + a * np.power(t / 1000.0, -b)


def pl0(t, a, b):
    return a * np.power(t / 1000.0, -b)


def centred(f, c):
    """A centred 200-step window at step c on a t=end curve: the mean of the two 100-step windows."""
    return 0.5 * (f(c) + f(c + 100))


def solve_t(f, target, lo=1000.0, hi=1e7):
    if f(hi) > target:
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > target else (lo, mid)
    return 0.5 * (lo + hi)


def mc_band(fun, popt, pcov, evals, n=20000, seed=20261219):
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(popt, pcov, size=n)
    vals = np.array([[fun(*d, e) for e in evals] for d in draws])
    return vals.mean(0), vals.std(0)


# 200-step non-overlapping windows from 1,001, for the scatter about each curve
w200 = []
lo = 1001
while lo + 199 <= LAST:
    w200.append((lo, lo + 199, wmean(lo, lo + 199)[0]))
    lo += 200

curves = {}
for upto in (4500,):
    m = means100(1001, upto)
    t, y = m[:, 0], m[:, 1]
    p(f"  100-step means from 1,001 to {upto}: {len(t)} points")
    # power law, free floor
    pf, cf = curve_fit(pl, t, y, p0=(0.3, 1.5, 0.8), maxfev=50000)
    resid = y - pl(t, *pf)
    # power law, floor 0 (least squares on the means, as the free-floor fit)
    p0f, c0f = curve_fit(pl0, t, y, p0=(1.7, 0.6), maxfev=50000)
    # power law, floor 0, as a straight line on log-log axes (an alternative fit)
    bl, al = np.polyfit(np.log(t / 1000.0), np.log(y), 1)
    for name, f, popt, pcov in (("power, free floor", lambda tt, *q: pl(tt, *q), pf, cf),
                                ("power, floor 0", lambda tt, *q: pl0(tt, *q), p0f, c0f)):
        g = (lambda q: (lambda tt: f(tt, *q)))(popt)
        r200 = np.array([wm - 0.5 * (g(lo + 99) + g(lo + 199)) for lo, hi, wm in w200])
        sc = float(np.sqrt(np.sum(r200 ** 2) / (len(r200) - len(popt))))
        k5, k5se = mc_band(lambda *a: f(a[-1], *a[:-1]), popt, pcov, [5000.0])
        x5 = centred(g, 5000)
        x5m, x5s = mc_band(lambda *a: centred(lambda tt: f(tt, *a[:-1]), a[-1]), popt, pcov, [5000.0])
        x6 = centred(g, 6000)
        x6m, x6s = mc_band(lambda *a: centred(lambda tt: f(tt, *a[:-1]), a[-1]), popt, pcov, [6000.0])
        x4c = centred(g, 4000)
        p(f"  {name}: params {np.round(popt, 4)} se {np.round(np.sqrt(np.diag(pcov)), 4)};"
          f" 100-step rms resid {np.sqrt(np.mean((y - f(t, *popt))**2)):.4f};"
          f" 200-step scatter {sc:.4f} on {len(r200)} windows")
        p(f"     curve at the 4,000 centred window {x4c:.4f} (observed {X[4000]:.4f});"
          f" latest 200 on the curve {0.5*(g(LAST-100)+g(LAST)):.4f} (observed {lat:.4f})")
        p(f"     centred window at 5,000: {x5:.4f} (parameter se {x5s[0]:.4f});"
          f" at 6,000: {x6:.4f} (se {x6s[0]:.4f}); 0.49 reached at {solve_t(g, 0.49)}")
        curves[name] = dict(x5=x5, x5se=float(x5s[0]), x6=x6, x6se=float(x6s[0]), sc=sc)
    p(f"  log-log line (floor 0): b {-bl:.4f} a {np.exp(al):.4f};"
      f" centred 5,000 {0.5*(np.exp(al)*5.0**bl+np.exp(al)*5.1**bl):.4f};"
      f" 0.48 at {1000*np.exp((np.log(0.48)-al)/bl):.0f}")

# The slope-decay form: per-leg slopes between centred windows, |s| = A t^-q, integrated.
p("  -- the slope-decay form --")


def slope_decay(points, x_last, t_last, label):
    """points: list of (t_mid, slope per step); x_last at t_last is the curve's level there."""
    tm = np.array([q[0] for q in points])
    s = np.array([-q[1] for q in points])
    L = np.vstack([np.log(tm), np.ones_like(tm)]).T
    coef, *_ = np.linalg.lstsq(L, np.log(s), rcond=None)
    qneg, lnA = coef
    covq = None
    if len(tm) > 2:  # residual variance on n-2 dof times (L'L)^-1
        rss = float(np.sum((np.log(s) - L @ coef) ** 2))
        covq = rss / (len(tm) - 2) * np.linalg.inv(L.T @ L)
    q = -qneg
    A = np.exp(lnA)

    def drop(t0, t1):  # integral of A t^-q from t0 to t1 (q > 1)
        return A / (q - 1) * (t0 ** (1 - q) - (t1 ** (1 - q) if np.isfinite(t1) else 0.0))

    floor = x_last - drop(t_last, np.inf)

    def level(tt):
        return x_last - drop(t_last, tt)

    out = dict(q=q, floor=floor, level=level)
    msg = (f"  {label}: q {q:.3f}" + (f" +- {np.sqrt(covq[0,0]):.3f}" if covq is not None else "")
           + f"; floor {floor:.4f}; centred 5,000 {0.5*(level(5000.5)+level(5100.5)):.4f};"
           f" 6,000 {0.5*(level(6000.5)+level(6100.5)):.4f}; at 24,600 {level(24600):.4f}")
    if covq is not None:
        rng = np.random.default_rng(7)
        fl, l5 = [], []
        for d in rng.multivariate_normal([qneg, lnA], covq, size=20000):
            qq, AA = -d[0], np.exp(d[1])
            if qq <= 1.0:
                continue
            dr = lambda a_, b_: AA / (qq - 1) * (a_ ** (1 - qq) - (b_ ** (1 - qq) if np.isfinite(b_) else 0.0))
            fl.append(x_last - dr(t_last, np.inf))
            l5.append(x_last - 0.5 * (dr(t_last, 5000.5) + dr(t_last, 5100.5)))
        fl, l5 = np.array(fl), np.array(l5)
        msg += (f"; MC: floor median {np.median(fl):.3f} (16-84%: {np.percentile(fl,16):.3f}"
                f" to {np.percentile(fl,84):.3f}), centred 5,000 {np.mean(l5):.4f} +- {np.std(l5):.4f}"
                f" ({len(fl)} draws with q>1)")
        out["x5se"] = float(np.std(l5))
    p(msg)
    out["x5"] = 0.5 * (level(5000.5) + level(5100.5))
    out["x6"] = 0.5 * (level(6000.5) + level(6100.5))
    return out


# (a) as the 16:00 entry had it at step 3,949: legs 2, 3 and 4-so-far, last window 3,750-3,949
x3750 = wmean(3750, 3949)[0]
pts_entry = [(1500.5, (X[2000] - X[1000]) / 1000.0), (2500.5, (X[3000] - X[2000]) / 1000.0),
             (0.5 * (3000.5 + 3849.5), (x3750 - X[3000]) / (3849.5 - 3000.5))]
p(f"  entry's data: leg slopes per 1,000 steps {[round(1000*v, 4) for _, v in pts_entry]}")
e = slope_decay(pts_entry, x3750, 3849.5, "as at step 3,949 (reconstruction of the entry)")
p(f"     entry check: match at 5,000 on the 747 map from (0.881, -97.9):"
  f" {MATCH[3000][0] + 747*(0.881 - e['x5']):+.1f}; at 24,600: {MATCH[3000][0] + 747*(0.881 - e['level'](24600)):+.1f};"
  f" floor {MATCH[3000][0] + 747*(0.881 - e['floor']):+.1f}")

# (b) now: legs 2, 3, 4 complete, leg 5 so far (3,901-4,100 to the latest 200)
pts_now = [(1500.5, (X[2000] - X[1000]) / 1000.0), (2500.5, (X[3000] - X[2000]) / 1000.0),
           (3500.5, (X[4000] - X[3000]) / 1000.0),
           (0.5 * (4000.5 + LAST - 99.5), (lat - X[4000]) / (LAST - 99.5 - 4000.5))]
p(f"  now: leg slopes per 1,000 steps {[round(1000*v, 4) for _, v in pts_now]} at {[q[0] for q in pts_now]}")
sd_now = slope_decay(pts_now, lat, LAST - 99.5, "now, legs 2 to 5 so far")
sd_234 = slope_decay(pts_now[:3], X[4000], 4000.5, "now, legs 2 to 4 only (from the 4,000 window)")
sd_345 = slope_decay(pts_now[1:], lat, LAST - 99.5, "now, legs 3 to 5 so far")

# ---------------------------------------------------------------- 4. the prediction
p("\n== 4. the prediction for the step-5,000 match ==")


def predict(fitkey, x5, x5se, label):
    a, b, cov, c2, dof = fits[fitkey]
    y = a + b * x5
    var_fit = cov[0, 0] + 2 * x5 * cov[0, 1] + x5 ** 2 * cov[1, 1]
    var_x = (b * x5se) ** 2
    var_sc = (b * SCATTER) ** 2
    sd = np.sqrt(var_fit + var_x + var_sc + SE_NEW ** 2)
    p(f"  {label} [{fitkey}]: x5 {x5:.4f}: {y:+.1f}; sd {sd:.1f}"
      f" (map {np.sqrt(var_fit):.1f}, curve {np.sqrt(var_x):.1f}, scatter {np.sqrt(var_sc):.1f}, match {SE_NEW})")
    return y, sd


res = {}
for fk in (("all4", SCATTER), ("2to4", SCATTER), ("3to4", SCATTER), ("all4", 0.0)):
    for cname, cv in (("power, free floor", curves["power, free floor"]),
                      ("power, floor 0", curves["power, floor 0"]),
                      ("slope decay (legs 2-5)", sd_now)):
        res[(fk, cname)] = predict(fk, cv["x5"], cv.get("x5se", 0.0), cname)
    # the KL read at the time: the latest 200 as a flat continuation
    res[(fk, "flat at latest")] = predict(fk, lat, 0.0, "flat at the latest 200-step mean")

p("\n  -- conditional form: match = a + b * x, x the 4,901-5,100 window when read --")
for fk in (("all4", SCATTER), ("2to4", SCATTER), ("3to4", SCATTER)):
    a, b, cov, c2, dof = fits[fk]
    p(f"  [{fk}]: match = {a:+.1f} {b:+.1f} * x; at x=0.70 {a+b*0.70:+.1f}, 0.72 {a+b*0.72:+.1f},"
      f" 0.74 {a+b*0.74:+.1f}, 0.76 {a+b*0.76:+.1f}; x for the target {TARGET}: {(TARGET-a)/b:.3f}")

p("\n  -- separation of the curves at 5,000 and 6,000 --")
for c1, c2_ in (("power, free floor", "slope decay (legs 2-5)"), ("power, floor 0", "slope decay (legs 2-5)"),
                ("power, floor 0", "power, free floor")):
    for when, k in ((5000, "x5"), (6000, "x6")):
        v1 = curves[c1][k] if c1 in curves else sd_now[k]
        v2 = curves[c2_][k] if c2_ in curves else sd_now[k]
        dx = v1 - v2
        for fk in (("all4", SCATTER), ("3to4", SCATTER)):
            b = -fits[fk][1]
            dy = b * dx
            p(f"  {c1} vs {c2_} at {when}: dKL {dx:+.4f} ({dx/SCATTER:+.2f} window scatters);"
              f" [{fk}] dElo {dy:+.1f} = {dy/SE_NEW:+.2f} match se;"
              f" with both readings' noise {dy/np.sqrt(SE_NEW**2 + (b*SCATTER)**2):+.2f}")
