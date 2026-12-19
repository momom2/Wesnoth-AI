"""Stage 2: reproduce the 2026-12-18 16:00 entry's figures from the frozen copy kl_rows.csv.

(a) which window/weighting gives its 1.703, 1.096, 0.881 and its 747 and 813 Elo a nat;
(b) its power law on 100-step means from step 1,001 to the data it had (step 3,949):
    free floor 0.27, 0.48 at ~11,300; floor 0: 0.48 at ~8,300; match at 5,000 +50 to +70;
(c) its slope-decay form: floor ~0.55 +- 0.07, match at 5,000 ~ +20, at most ~ +128 at ~24,600.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit

ROWS = str(Path(__file__).resolve().parent / "kl_rows.csv")
data = np.genfromtxt(ROWS, delimiter=",", skip_header=1, usecols=(0, 1, 2))
step = data[:, 0].astype(int)
dec = data[:, 1]
kl = data[:, 2]
ts = None

M = {1000: -750.6850300793159, 2000: -258.58142864095254, 3000: -97.93984387863182,
     4000: -31.31468615503807}


def wmean(lo, hi, w=None, last=None):
    m = (step >= lo) & (step <= hi)
    if last is not None:
        m &= step <= last
    ww = dec[m] if w is None else w[m]
    return float(np.sum(ww * kl[m]) / np.sum(ww))


print("(a) windows")
variants = {
    "901-1100 dec": lambda c: wmean(c - 99, c + 100),
    "900-1099 dec": lambda c: wmean(c - 100, c + 99),
    "900-1100 dec (201)": lambda c: wmean(c - 100, c + 100),
    "901-1100 unweighted": lambda c: wmean(c - 99, c + 100, w=np.ones_like(dec)),
    "900-1100 unweighted": lambda c: wmean(c - 100, c + 100, w=np.ones_like(dec)),
}
for name, fn in variants.items():
    v = [fn(c) for c in (1000, 2000, 3000)]
    s23 = (M[3000] - M[2000]) / (v[1] - v[2])
    s12 = (M[2000] - M[1000]) / (v[0] - v[1])
    print(f"  {name}: {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}; Elo/nat 2-3 {s23:.1f}, 1-2 {s12:.1f}")
print("  entry's rounded: 2-3", (M[3000] - M[2000]) / (1.096 - 0.881),
      "1-2", (M[2000] - M[1000]) / (1.703 - 1.096))


def means100(first, last_step):
    out = []
    lo = first
    while lo + 99 <= last_step:
        out.append((lo, lo + 99, wmean(lo, lo + 99)))
        lo += 100
    return out


def pl(t, c, a, b):
    return c + a * np.power(t / 1000.0, -b)


def pl0(t, a, b):
    return a * np.power(t / 1000.0, -b)


def ex(t, c, a, tau):
    return c + a * np.exp(-t / tau)


def solve_t(f, target, lo=1000, hi=200000):
    """Step where the decreasing curve f reaches target (bisection), or None."""
    if f(hi) > target:
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


SLOPE = 747.0
for upto in (3900, 3949):
    print(f"\n(b,c) 100-step means from 1,001 to {upto} (the entry was written at step 3,949)")
    w = means100(1001, upto)
    for tname, tf in (("mid", lambda lo, hi: 0.5 * (lo + hi)), ("end", lambda lo, hi: hi)):
        t = np.array([tf(lo, hi) for lo, hi, _ in w])
        y = np.array([m for _, _, m in w])
        p, cov = curve_fit(pl, t, y, p0=(0.3, 1.4, 0.8), maxfev=20000)
        p0_, cov0 = curve_fit(pl0, t, y, p0=(1.7, 0.5), maxfev=20000)
        pe, cove = curve_fit(ex, t, y, p0=(0.6, 2.0, 1000.0), maxfev=20000)
        k3 = 0.8800  # step-3,000 window as recomputed
        def match(v):
            return M[3000] + SLOPE * (0.881 - v)
        print(f"  t={tname}: power free floor c={p[0]:.3f}+-{np.sqrt(cov[0,0]):.3f} a={p[1]:.3f} b={p[2]:.3f};"
              f" KL(5000)={pl(5000,*p):.4f} -> match {match(pl(5000,*p)):+.1f};"
              f" 0.48 at {solve_t(lambda x: pl(x,*p), 0.48)}")
        print(f"         power floor 0: a={p0_[0]:.3f} b={p0_[1]:.3f}; KL(5000)={pl0(5000,*p0_):.4f}"
              f" -> match {match(pl0(5000,*p0_)):+.1f}; 0.48 at {solve_t(lambda x: pl0(x,*p0_), 0.48)}")
        print(f"         exponential: c={pe[0]:.3f}+-{np.sqrt(cove[0,0]):.3f} a={pe[1]:.3f} tau={pe[2]:.0f};"
              f" KL(5000)={ex(5000,*pe):.4f} -> match {match(ex(5000,*pe)):+.1f};"
              f" KL(24600)={ex(24600,*pe):.4f} -> {match(ex(24600,*pe)):+.1f}")

    # The slope's own decay over legs 2 to 4, read leg by leg: a straight line in each leg.
    print("  leg-by-leg slopes (per 1,000 steps), line on the 100-step means inside each leg:")
    legs = ((1001, 2000), (2001, 3000), (3001, upto))
    slopes = []
    for lo, hi in legs:
        ww = [(0.5 * (a + b), m) for a, b, m in w if a >= lo and b <= hi]
        tt = np.array([x for x, _ in ww])
        yy = np.array([m for _, m in ww])
        sl = np.polyfit(tt, yy, 1)[0] * 1000
        slopes.append(sl)
        print(f"    {lo}-{hi}: slope {sl:.4f} a 1,000 steps, mean {yy.mean():.4f}")
    r1 = slopes[1] / slopes[0]
    r2 = slopes[2] / slopes[1]
    print(f"    ratios {r1:.3f} {r2:.3f}")
