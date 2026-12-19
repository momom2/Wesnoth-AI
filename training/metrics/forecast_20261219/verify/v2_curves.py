"""V2: the KL curves to step 5,000, their spreads, the scatter, the hindcast, the slope-decay form."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vdata import load, Win  # noqa: E402

steps, dec, kl, sec, times = load()
W = Win(steps, dec, kl)
SC = 0.019
rng = np.random.default_rng(7)


def means(first, last, width=100, place="end"):
    t, v = [], []
    lo = first
    while lo + width - 1 <= last:
        t.append(lo + width - 1 if place == "end" else lo + (width - 1) / 2)
        v.append(W.mean(lo, lo + width - 1))
        lo += width
    return np.array(t, float), np.array(v)


def f_pl(t, c, a, b):
    return c + a * (t / 1000.0) ** (-b)


def f_pl0(t, a, b):
    return a * (t / 1000.0) ** (-b)


def f_ex(t, c, a, tau):
    return c + a * np.exp(-(t - 1000.0) / tau)


FORMS = {"pl": (f_pl, (0.3, 1.4, 0.9)), "pl0": (f_pl0, (1.7, 0.6)), "ex": (f_ex, (0.7, 1.0, 1100.0))}


def window_pred(f, p, lo, hi, place="end"):
    """Mean of the curve over the 100-step blocks tiling lo..hi (curve = 100-step mean at 'place')."""
    ts = [(s + 99) if place == "end" else (s + 49.5) for s in range(lo, hi + 1, 100)]
    return float(np.mean([f(t, *p) for t in ts]))


def fit(form, t, v):
    f, p0 = FORMS[form]
    p, c = curve_fit(f, t, v, p0=p0, maxfev=100000)
    return f, p, c


def spread(f, p, c, lo, hi, place="end", n=4000):
    d = rng.multivariate_normal(p, c, size=n)
    vals = np.array([window_pred(f, q, lo, hi, place) for q in d])
    vals = vals[np.isfinite(vals)]
    # delta method too
    eps = 1e-6
    g = np.zeros(len(p))
    base = window_pred(f, p, lo, hi, place)
    for i in range(len(p)):
        pp = p.copy()
        pp[i] += eps * max(1.0, abs(p[i]))
        g[i] = (window_pred(f, pp, lo, hi, place) - base) / (eps * max(1.0, abs(p[i])))
    return float(vals.std()), float(np.sqrt(g @ c @ g))


print("== fits on 100-step means 1,001-4,500 placed at their last step ==")
t, v = means(1001, 4500)
print(f"points {len(t)}")
fits = {}
for form in ("pl", "pl0", "ex"):
    f, p, c = fit(form, t, v)
    fits[form] = (f, p, c)
    x5 = window_pred(f, p, 4901, 5100)
    x5b = window_pred(f, p, 4801, 5000)
    sd_mc, sd_dm = spread(f, p, c, 4901, 5100)
    res100 = v - f(t, *p)
    ac1 = np.corrcoef(res100[:-1], res100[1:])[0, 1]
    # 200-step scatter on 17 windows from 1001
    r200 = []
    for lo in range(1001, 4402, 200):
        if lo + 199 > 4500:
            break
        r200.append(W.mean(lo, lo + 199) - window_pred(f, p, lo, lo + 199))
    r200 = np.array(r200)
    sc200 = np.sqrt(np.sum(r200**2) / (len(r200) - len(p)))
    print(f"{form}: p {np.round(p,4)} se {np.round(np.sqrt(np.diag(c)),4)}; x(4901-5100) {x5:.4f} sd mc {sd_mc:.4f} dm {sd_dm:.4f};"
          f" x(4801-5000) {x5b:.4f} (+{x5b-x5:.4f}); 100-step rms {np.sqrt(np.mean(res100**2)):.4f}, lag-1 autocorr {ac1:+.2f};"
          f" 200-step scatter {sc200:.4f} on {len(r200)} windows (dof-corrected), rms {np.sqrt(np.mean(r200**2)):.4f}")
    # target crossing
    for tgt in (0.4834, 0.48, 0.49):
        tt = None
        for s in range(4500, 60001, 1):
            if f(s, *p) <= tgt:
                tt = s
                break
        print(f"    {tgt} reached (curve = 100-step mean ending at t) at {tt}")

print("\n== same, placed at the block's middle ==")
tm, vm = means(1001, 4500, place="mid")
for form in ("pl", "pl0", "ex"):
    f, p, c = fit(form, tm, vm)
    print(f"{form}: x(4901-5100) {window_pred(f, p, 4901, 5100, 'mid'):.4f}")

print("\n== fits on 200-step means 901-4500 (alternative data) ==")
t2, v2 = means(901, 4500, 200)
for form in ("pl", "pl0", "ex"):
    f, p, c = fit(form, t2 - 50, v2)  # 200-step mean placed so that window_pred tiling (end of 100 blocks) stays consistent-ish
    print(f"{form}: p {np.round(p,4)}")

print("\n== hindcast: fit 1,001-4,000, forecast 4,001-4,500 ==")
obs = W.mean(4001, 4500)
t4, v4 = means(1001, 4000)
for form in ("pl", "pl0", "ex"):
    f, p, c = fit(form, t4, v4)
    pr = window_pred(f, p, 4001, 4500)
    sd_mc, _ = spread(f, p, c, 4001, 4500, n=2000)
    print(f"{form}: forecast {pr:.4f} (param sd {sd_mc:.4f}); obs {obs:.4f}; obs-fc {obs-pr:+.4f} = {(obs-pr)/(SC*np.sqrt(200/500)):+.2f} x 0.012;"
          f" with param sd {(obs-pr)/np.sqrt((SC*np.sqrt(200/500))**2 + sd_mc**2):+.2f}")

print("\n== hindcast at the true horizon: fit 1,001-3,500, forecast the window 3,901-4,100 (500+ steps out) ==")
obs4 = W.mean(3901, 4100)
t35, v35 = means(1001, 3500)
for form in ("pl", "pl0", "ex"):
    f, p, c = fit(form, t35, v35)
    pr = window_pred(f, p, 3901, 4100)
    print(f"{form}: forecast {pr:.4f}; obs {obs4:.4f}; obs-fc {obs4-pr:+.4f} = {(obs4-pr)/SC:+.2f} x 0.019")

# ---------- the slope-decay form ----------
print("\n== slope decay ==")


def slope_decay(levels, centres, lo, hi, allow_q_le_1=True):
    levels = np.asarray(levels, float)
    centres = np.asarray(centres, float)
    sl = np.diff(levels) / np.diff(centres)
    tm = 0.5 * (centres[1:] + centres[:-1])
    if np.any(sl >= 0):
        return ("pos", None, None, None)
    A_ = np.vstack([np.ones_like(tm), np.log(tm)]).T
    coef, *_ = np.linalg.lstsq(A_, np.log(-sl), rcond=None)
    lnA, mq = coef
    q = -mq
    A = np.exp(lnA)
    t0 = centres[-1]
    L0 = levels[-1]
    ts = np.arange(lo, hi + 1, dtype=float)
    if abs(q - 1) < 1e-9:
        drop = A * np.log(ts / t0)
    else:
        drop = A / (1 - q) * (ts ** (1 - q) - t0 ** (1 - q))
    x = float(np.mean(L0 - drop))
    floor = L0 - A / (q - 1) * t0 ** (1 - q) if q > 1 else -np.inf
    if q <= 1 and not allow_q_le_1:
        return ("qle1", x, floor, q)
    return ("ok" if q > 1 else "qle1", x, floor, q)


cent = [1000.5, 2000.5, 3000.5, 4000.5, 4430.5]
lev = [W.mean(901, 1100), W.mean(1901, 2100), W.mean(2901, 3100), W.mean(3901, 4100), W.mean(4331, 4530)]
st, x5, fl, q = slope_decay(lev, cent, 4901, 5100)
sl = np.diff(lev) / np.diff(cent) * 1000
print(f"legs 2-5: slopes/1000 {np.round(sl,4)}; q {q:.3f}; floor {fl:.4f}; x(4901-5100) {x5:.4f}")
st4, x54, fl4, q4 = slope_decay(lev[:4], cent[:4], 4901, 5100)
print(f"legs 2-4 (level at the 4,000 window): q {q4:.3f}; floor {fl4:.4f}; x(4901-5100) {x54:.4f}")
st3, x53, fl3, q3 = slope_decay(lev[1:], cent[1:], 4901, 5100)
print(f"legs 3-5: q {q3:.3f}; floor {fl3:.4f}; x {x53:.4f}")
# KL at 24,600 and target crossing on legs 2-5
ts = np.arange(4431, 60001, dtype=float)
A_ = np.vstack([np.ones(4), np.log(0.5 * (np.array(cent[1:]) + np.array(cent[:-1])))]).T
coef, *_ = np.linalg.lstsq(A_, np.log(-np.diff(lev) / np.diff(cent)), rcond=None)

# MC with window noise
N = 20000
cnt = {"ok": 0, "qle1": 0, "pos": 0}
xs_ok, xs_all, fls = [], [], []
for _ in range(N):
    lv = np.array(lev) + rng.normal(0, SC, 5)
    s_, x_, f_, q_ = slope_decay(lv, cent, 4901, 5100)
    cnt[s_] += 1
    if s_ == "ok":
        xs_ok.append(x_)
        fls.append(f_)
    if s_ in ("ok", "qle1"):
        xs_all.append(x_)
xs_ok = np.array(xs_ok)
xs_all = np.array(xs_all)
fls = np.array(fls)
print(f"MC window noise 0.019, {N} draws: {cnt}")
print(f"  q>1 only: median {np.median(xs_ok):.4f} mean {xs_ok.mean():.4f} sd {xs_ok.std():.4f} 16-84 {np.percentile(xs_ok,16):.4f}-{np.percentile(xs_ok,84):.4f};"
      f" point estimate's percentile {np.mean(xs_ok <= x5)*100:.0f}%")
print(f"  floors (q>1): median {np.median(fls):.3f}, 16-84 {np.percentile(fls,16):.3f}-{np.percentile(fls,84):.3f};"
      f" share of all draws with a floor above 0.4834: {np.sum(fls > 0.4834)/N:.2f}; below: {np.sum(fls <= 0.4834)/N:.2f}; no floor {(N-len(fls))/N:.2f}")
print(f"  q>1 and q<=1 kept: median {np.median(xs_all):.4f} mean {xs_all.mean():.4f} sd {xs_all.std():.4f} 16-84 {np.percentile(xs_all,16):.4f}-{np.percentile(xs_all,84):.4f}")

# ---------- the 0.019: how much of it is the games' sampling noise? ----------
print("\n== the scatter of a 200-step window from per-step noise ==")
for lo, hi in ((2001, 3000), (3001, 4000), (3501, 4500)):
    i0, i1 = lo - 1, hi
    k = kl[i0:i1]
    d = dec[i0:i1]
    dk = np.diff(k)
    sig_step = np.std(dk) / np.sqrt(2)          # per-step sd if steps were independent around a slow curve
    w = d / d.sum()
    # sd of a 200-step decision-weighted mean if per-step sd is sig_step (roughly equal)
    n = 200
    se200 = sig_step * np.sqrt(np.sum((d[:n] / d[:n].sum()) ** 2))
    ac = np.corrcoef(k[:-1] - np.convolve(k, np.ones(51) / 51, "same")[:-1], k[1:] - np.convolve(k, np.ones(51) / 51, "same")[1:])[0, 1]
    print(f"  {lo}-{hi}: per-step sd (first differences) {sig_step:.4f}; implied 200-step mean sd {se200:.4f}; lag-1 autocorr about a 51-step running mean {ac:+.2f}")
