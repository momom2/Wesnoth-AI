"""V3: rolling hindcasts at the forecast's own horizon, the slope-decay MC with all draws,
the central value and its deviation, the separations, the 16:00 slope-decay reconstruction."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vdata import load, Win  # noqa: E402

steps, dec, kl, sec, times = load()
W = Win(steps, dec, kl)
SC = 0.019
rng = np.random.default_rng(11)
A_MAP, B_MAP = 560.54, -754.89
COV = np.array([[2779.640, -2841.845], [-2841.845, 3041.902]])


def means100(first, last):
    t, v = [], []
    lo = first
    while lo + 99 <= last:
        t.append(lo + 99.0)
        v.append(W.mean(lo, lo + 99))
        lo += 100
    return np.array(t), np.array(v)


def f_pl(t, c, a, b):
    return c + a * (t / 1000.0) ** (-b)


def f_pl0(t, a, b):
    return a * (t / 1000.0) ** (-b)


def f_ex(t, c, a, tau):
    return c + a * np.exp(-(t - 1000.0) / tau)


def wpred(f, p, lo, hi):
    return float(np.mean([f(s + 99.0, *p) for s in range(lo, hi + 1, 100)]))


def slope_decay(levels, centres, lo, hi):
    levels = np.asarray(levels, float)
    centres = np.asarray(centres, float)
    sl = np.diff(levels) / np.diff(centres)
    tm = 0.5 * (centres[1:] + centres[:-1])
    if np.any(sl >= 0):
        return None
    coef, *_ = np.linalg.lstsq(np.vstack([np.ones_like(tm), np.log(tm)]).T, np.log(-sl), rcond=None)
    A = np.exp(coef[0])
    q = -coef[1]
    t0, L0 = centres[-1], levels[-1]
    ts = np.arange(lo, hi + 1, dtype=float)
    drop = A * np.log(ts / t0) if abs(q - 1) < 1e-9 else A / (1 - q) * (ts ** (1 - q) - t0 ** (1 - q))
    return float(np.mean(L0 - drop)), (L0 - A / (q - 1) * t0 ** (1 - q)) if q > 1 else -np.inf, q


print("== rolling hindcast: data 1,001..T (100-step means), forecast the 200-step window centred T+500 ==")
print("   (today: data to 4,500/4,530, window 4,901-5,100 centred 5,000.5)")
rows = []
for T in (2500, 2700, 2900, 3100, 3300, 3500, 3700, 3900):
    lo, hi = T + 401, T + 600
    if hi > 4530:
        continue
    obs = W.mean(lo, hi)
    t, v = means100(1001, T)
    out = {"T": T, "obs": obs}
    for name, f, p0 in (("pl", f_pl, (0.3, 1.4, 0.9)), ("pl0", f_pl0, (1.7, 0.6)), ("ex", f_ex, (0.7, 1.0, 1100.0))):
        try:
            p, c = curve_fit(f, t, v, p0=p0, maxfev=200000)
            out[name] = wpred(f, p, lo, hi)
        except Exception:  # noqa: BLE001
            out[name] = float("nan")
    # slope decay from windows centred on 1000, 2000, ... up to the last complete one and the latest 200 to T
    cs = [c for c in (1000, 2000, 3000, 4000) if c + 100 <= T]
    levs = [W.mean(c - 99, c + 100) for c in cs]
    cents = [c + 0.5 for c in cs]
    if T - 199 > cs[-1] + 100:  # a latest window after the last centred one, not overlapping
        levs.append(W.mean(T - 199, T))
        cents.append(T - 99.5)
    r = slope_decay(levs, cents, lo, hi)
    out["sd"] = r[0] if r else float("nan")
    out["flat"] = W.mean(T - 199, T)
    rows.append(out)
    print(f"  T {T}: obs {obs:.4f} | " + ", ".join(f"{k} {out[k]:.4f} ({(obs-out[k])/SC:+.1f})" for k in ("pl", "pl0", "ex", "sd", "flat")))
for k in ("pl", "pl0", "ex", "sd", "flat"):
    e = np.array([(r_["obs"] - r_[k]) for r_ in rows if np.isfinite(r_[k])])
    print(f"  {k}: mean error {e.mean():+.4f}, rms {np.sqrt(np.mean(e**2)):.4f} over {len(e)} origins (obs - forecast)")

print("\n== slope decay MC (legs 2-5), every draw kept ==")
cent = [1000.5, 2000.5, 3000.5, 4000.5, 4430.5]
lev = [W.mean(901, 1100), W.mean(1901, 2100), W.mean(2901, 3100), W.mean(3901, 4100), W.mean(4331, 4530)]
pt = slope_decay(lev, cent, 4901, 5100)
print(f"point: x {pt[0]:.4f}, floor {pt[1]:.4f}, q {pt[2]:.3f}")
xs_ok, xs_flat, nb = [], [], 0
for _ in range(40000):
    lv = np.array(lev) + rng.normal(0, SC, 5)
    r = slope_decay(lv, cent, 4901, 5100)
    if r is None:
        nb += 1
        xs_flat.append(lv[-1])   # a rising or flat last leg: carry the latest level flat
    else:
        xs_ok.append(r[0])
xs_ok = np.array(xs_ok)
xs_flat = np.array(xs_flat)
allx = np.concatenate([xs_ok, xs_flat])
print(f"  rising last leg in {nb/40000:.3f} of draws (no slope to fit; not q<=1)")
print(f"  falling draws only: median {np.median(xs_ok):.4f}, sd {xs_ok.std():.4f}")
print(f"  rising draws carried flat: median {np.median(xs_flat):.4f}")
print(f"  all draws: median {np.median(allx):.4f}, mean {allx.mean():.4f}, sd {allx.std():.4f}, 16-84 {np.percentile(allx,16):.4f}-{np.percentile(allx,84):.4f}")

print("\n== central value and its deviation ==")


def line_se(x):
    v = np.array([1.0, x])
    return float(np.sqrt(v @ COV @ v))


def combine(m1, s1, m2, s2, label, scatter=True):
    xc = 0.5 * (m1 + m2)
    sc_ = np.sqrt(((m1 - m2) / 2) ** 2 + (s1**2 + s2**2) / 2)
    y = A_MAP + B_MAP * xc
    parts = [line_se(xc), abs(B_MAP) * sc_, abs(B_MAP) * SC if scatter else 0.0, 12.5]
    sd = np.sqrt(np.sum(np.square(parts)))
    print(f"  {label}: x {xc:.4f} +- {sc_:.4f}; match {y:+.1f} +- {sd:.1f} (parts {np.round(parts,1)}); 2-sd {y-2*sd:+.1f} to {y+2*sd:+.1f}")
    return y, sd


combine(0.6905, 0.0162, 0.7334, 0.0258, "draft's (pl 0.6905, sd 0.7334)")
combine(0.6905, 0.0162, pt[0], 0.0258, "sd evaluated as the per-step mean over 4,901-5,100")
combine(0.6905, 0.0162, float(np.median(xs_ok)), float(xs_ok.std()), "sd at its MC median (falling draws)")
combine(0.6905, 0.0162, float(np.median(allx)), float(allx.std()), "sd at its MC median (all draws)")
combine(0.6905, 0.0162, 0.7334, 0.0258, "draft's, without the window-scatter term", scatter=False)
# a 3-way and 4-way equal mixture as a sensitivity
for lab, comps in (("pl, sd, ex", [(0.6905, 0.0162), (0.7334, 0.0258), (0.7290, 0.0116)]),
                   ("pl, pl0, sd, ex", [(0.6905, 0.0162), (0.6544, 0.0084), (0.7334, 0.0258), (0.7290, 0.0116)])):
    ms = np.array([c[0] for c in comps])
    ss = np.array([c[1] for c in comps])
    xc = ms.mean()
    sc_ = np.sqrt(np.mean(ss**2) + np.var(ms))
    y = A_MAP + B_MAP * xc
    sd = np.sqrt(line_se(xc) ** 2 + (B_MAP * sc_) ** 2 + (B_MAP * SC) ** 2 + 12.5**2)
    print(f"  mixture {lab}: x {xc:.4f} +- {sc_:.4f}: {y:+.1f} +- {sd:.1f}")

print("\n== by curve ==")
for lab, x, s in (("pl", 0.6905, 0.0162), ("pl0", 0.6544, 0.0084), ("sd", 0.7334, 0.0258), ("ex", 0.7290, 0.0114)):
    sd = np.sqrt(line_se(x) ** 2 + (B_MAP * s) ** 2 + (B_MAP * SC) ** 2 + 12.5**2)
    print(f"  {lab}: {A_MAP + B_MAP*x:+.1f} +- {sd:.1f}")

print("\n== separations ==")
for lab, (m1, s1), (m2, s2) in (("pl0 vs sd", (0.6544, 0.0084), (0.7334, 0.0258)),
                                ("pl vs sd", (0.6905, 0.0162), (0.7334, 0.0258))):
    d = abs(m1 - m2)
    de = abs(B_MAP) * d
    a1 = de / 12.5
    a2 = de / np.sqrt(12.5**2 + (B_MAP * SC) ** 2)
    a3 = de / np.sqrt(12.5**2 + (B_MAP * SC) ** 2 + B_MAP**2 * (s1**2 + s2**2))
    print(f"  {lab}: dKL {d:.4f} ({d/SC:.2f} window scatters); dElo {de:.1f}: {a1:.2f}, {a2:.2f}, {a3:.2f}")

print("\n== the 16:00 entry's slope-decay form on its own figures ==")
lv16 = [1.703, 1.096, 0.881, 0.785]
s16 = -np.diff(lv16) / 1000.0
tm16 = np.array([1500.0, 2500.0, 3500.0])
coef, res, *_ = np.linalg.lstsq(np.vstack([np.ones(3), np.log(tm16)]).T, np.log(s16), rcond=None)
A = np.exp(coef[0])
q = -coef[1]
fl = 0.785 - A / (q - 1) * 4000.0 ** (1 - q)
lvl = lambda t: 0.785 - A / (q - 1) * (4000.0 ** (1 - q) - t ** (1 - q))  # noqa: E731
print(f"  slopes {np.round(s16*1000,3)}; q {q:.3f}; floor {fl:.4f}; KL(5000) {lvl(5000):.4f} -> {-97.9 + 747*(0.881-lvl(5000)):+.1f};"
      f" KL(24600) {lvl(24600):.4f} -> {-97.9 + 747*(0.881-lvl(24600)):+.1f}; floor -> {-97.9 + 747*(0.881-fl):+.1f}")
print(f"  the 16:00 entry's +128 at its floor 0.55 bound: -97.9 + 747*(0.881-0.55) = {-97.9 + 747*(0.881-0.55):+.1f}")

print("\n== check: power law reproductions on data to 3,900 (16:00) ==")
t, v = means100(1001, 3900)
p, c = curve_fit(f_pl, t, v, p0=(0.3, 1.4, 0.9), maxfev=200000)
p0_, c0_ = curve_fit(f_pl0, t, v, p0=(1.7, 0.6), maxfev=200000)
x5 = wpred(f_pl, p, 4901, 5100)
x50 = wpred(f_pl0, p0_, 4901, 5100)
print(f"  free floor c {p[0]:.3f}: x5 {x5:.4f} -> 747 map from (0.881,-97.9) {-97.9+747*(0.881-x5):+.1f}; floor 0: x5 {x50:.4f} -> {-97.9+747*(0.881-x50):+.1f}")
