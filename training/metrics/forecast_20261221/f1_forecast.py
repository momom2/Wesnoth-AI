"""A forecast of the sixth leg's match (step 6,000), written before it plays.

The method of training/metrics/forecast_20261219/ (s7_fixes.py), carried to the
next leg, with two changes the fifth leg's result asked for:

1. The KL's level at the match, x, is the decision-weighted mean of the step
   rows' `teacher_kl` over the 200 steps centred on it (5,901-6,100). It is
   forecast as before, as the midpoint of the exponential with a floor and the
   slope's decay, each fitted on what the run has logged. Its error is now the
   midpoint's own hindcast rms at this horizon (which holds the window's
   scatter), widened by however much more the two curves disagree today than
   they did in the hindcasts; the fifth leg's own forecast is scored.
2. The map from x to the match's Elo is no longer one straight line over every
   leg. The fifth leg read about 45 Elo under that line. The map is the line
   through legs 4 and 5 and the teachers' own point (their KL and their
   matches' level). That point assumes a student that copied them as closely
   would play at their level; it anchors a line between two ends, not a local
   relation. A parabola through legs 3-5 (more bend) and a line through them
   (none) give the form's part of the deviation.

A review of the first version (read only, 2026-12-21) found the curve error
counted twice (its parameter spread and its hindcast rms) and the window's
scatter counted twice (in the hindcast rms and as a term of its own); both are
counted once here, the teachers' point is their own networks' matches, and the
fifth leg is scored on its forecast's own map.

Writes kl_rows.csv (a frozen copy of log.jsonl's step, decisions, teacher_kl
and time) on its first run, and reads only that copy after, so it reproduces.
numpy and scipy only; seconds at Idle priority on one thread.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

HERE = Path(__file__).resolve().parent
LOG = Path(r"C:\Users\momom2\wesnoth_runs\large_network\teaching\log.jsonl")
ROWS = HERE / "kl_rows.csv"

# The legs' matches (the run's legs.json): Elo against own2, its standard error.
LEGS = (1000, 2000, 3000, 4000, 5000)
MATCH = np.array([-750.6850300793159, -258.58142864095254, -97.93984387863182, -31.31468615503807,
                  -4.337748285391797])
MSE = np.array([53.965347007419574, 15.835863679995244, 12.767022362794439, 12.325929242676455,
                12.276989586823849])
SC = 0.019        # the scatter of a 200-step window about its curve (forecast_20261219, G)
SE_NEW = 12.3     # the sixth match's own standard error, as the last three read
TARGET = (5901, 6100)
FIFTH = {"x": 0.7320, "x_sd": 0.0245, "elo": 8.0, "sd": 30.9}   # the 2026-12-19 forecast of step 5,000
rng = np.random.default_rng(20261221)


def freeze() -> None:
    if ROWS.exists():
        return
    with open(LOG, encoding="utf-8") as f, open(ROWS, "w", encoding="utf-8") as out:
        out.write("step,decisions,teacher_kl,time\n")
        for line in f:
            if line.strip():
                r = json.loads(line)
                out.write(f"{r['step']},{r['decisions']},{r['teacher_kl']!r},{r.get('time', '')}\n")


freeze()
data = np.genfromtxt(ROWS, delimiter=",", skip_header=1, usecols=(0, 1, 2))
step, dec, kl = data[:, 0].astype(int), data[:, 1], data[:, 2]
LAST = int(step[-1])
assert step[0] == 1 and np.all(np.diff(step) == 1), "steps are not 1, 2, 3, ..."
cd = np.concatenate([[0.0], np.cumsum(dec)])
cdk = np.concatenate([[0.0], np.cumsum(dec * kl)])


def wmean(lo: int, hi: int) -> float:
    return float((cdk[hi] - cdk[lo - 1]) / (cd[hi] - cd[lo - 1]))


def p(s: str = "") -> None:
    print(s)


p(f"rows to step {LAST} (frozen in kl_rows.csv); the target window {TARGET[0]:,}-{TARGET[1]:,}")
XS = np.array([wmean(c - 99, c + 100) for c in LEGS])
p("the legs' windows: " + ", ".join(f"{c}: {x:.4f}" for c, x in zip(LEGS, XS)))
p("200-step means since step 4,401: " + ", ".join(
    f"{lo}-{lo + 199}: {wmean(lo, lo + 199):.4f}" for lo in range(4401, LAST - 198, 200)))
p("100-step means since step 5,001: " + ", ".join(
    f"{lo}-{lo + 99}: {wmean(lo, lo + 99):.4f}" for lo in range(5001, LAST - 98, 100)))


# ---------------------------------------------------------------- the curves (s7_fixes.py's forms)
def f_pl(t, c, a, b):
    return c + a * np.power(t / 1000.0, -b)


def f_ex(t, c, a, tau):
    return c + a * np.exp(-(t - 1000.0) / tau)


P0 = {"pl": (f_pl, (0.3, 1.4, 0.9)), "ex": (f_ex, (0.7, 1.0, 1100.0))}


def means100(first: int, last: int):
    t, v = [], []
    lo = first
    while lo + 99 <= last:
        t.append(lo + 99.0)
        v.append(wmean(lo, lo + 99))
        lo += 100
    return np.array(t), np.array(v)


def win(f, prm, lo: int, hi: int) -> float:
    return float(0.5 * (f(lo + 99.0, *prm) + f(hi, *prm)))


def fit(name: str, last: int):
    f, p0 = P0[name]
    t, v = means100(1001, last)
    prm, cov = curve_fit(f, t, v, p0=p0, maxfev=200000)
    return f, prm, cov


def slope_decay(levels, pos, lo: int, hi: int):
    """s7_fixes.py's: |slope| = A t^-q between window levels, integrated past the last."""
    levels, pos = np.asarray(levels, float), np.asarray(pos, float)
    sl = np.diff(levels) / np.diff(pos)
    if np.any(sl >= 0):
        return None
    tm = 0.5 * (pos[1:] + pos[:-1])
    coef, *_ = np.linalg.lstsq(np.vstack([np.ones_like(tm), np.log(tm)]).T, np.log(-sl), rcond=None)
    a_, q = np.exp(coef[0]), -coef[1]
    t0, l0 = pos[-1], levels[-1]

    def level(t):
        t = np.asarray(t, float)
        if abs(q - 1) < 1e-12:
            return l0 - a_ * np.log(t / t0)
        return l0 - a_ / (1 - q) * (t ** (1 - q) - t0 ** (1 - q))

    return float(np.mean(level(np.arange(lo, hi + 1)))), q


def sd_inputs(last: int):
    """The slope decay's levels: each leg's window that the data cover, and the last 200 steps."""
    cs = [c for c in LEGS if c + 100 <= last]
    lev, pos = [wmean(c - 99, c + 100) for c in cs], [c + 0.5 for c in cs]
    if last - 199 > cs[-1] + 100:
        lev.append(wmean(last - 199, last))
        pos.append(last - 99.5)
    return lev, pos


# The horizon: data end at the last full hundred, the window's centre 6,000.5.
END = (LAST // 100) * 100
H = TARGET[0] - END                        # steps from the data's end to the window's first step
p(f"\n== the curves: data 1,001..{END:,}; the window starts {H} steps later ==")

p("\n-- hindcasts at this horizon: data 1,001..T, the window T+H..T+H+199 --")
errs = {k: [] for k in ("pl", "ex", "sd", "mid", "flat")}
gaps = []
for T in range(2500, END - H - 199 + 1, 100):
    lo, hi = T + H, T + H + 199
    if hi > LAST:
        break
    obs = wmean(lo, hi)
    fc = {}
    for k in ("pl", "ex"):
        f, prm, _ = fit(k, T)
        fc[k] = win(f, prm, lo, hi)
    r = slope_decay(*sd_inputs(T), lo, hi)
    fc["sd"] = r[0] if r else np.nan
    fc["mid"] = 0.5 * (fc["ex"] + fc["sd"])
    fc["flat"] = wmean(T - 199, T)
    gaps.append(fc["ex"] - fc["sd"])
    for k in errs:
        errs[k].append(obs - fc[k])
for k, e in errs.items():
    e = np.array(e)
    e = e[~np.isnan(e)]
    p(f"  {k}: {len(e)} hindcasts (T from 2,500 by 100), mean error {e.mean():+.4f}, rms {np.sqrt(np.mean(e ** 2)):.4f},"
      f" observed above the forecast in {int(np.sum(e > 0))}")
MID_BIAS = float(np.nanmean(errs["mid"]))
MID_RMS = float(np.sqrt(np.nanmean(np.square(errs["mid"]))))
GAP_RMS = float(np.sqrt(np.nanmean(np.square(gaps))))
p(f"  the exponential less the slope decay in the hindcasts: rms {GAP_RMS:.4f}")
p("  (the hindcasts overlap: 23 windows every 100 steps are worth about 5 to 8 independent ones, so the"
  f" midpoint's mean error {MID_BIAS:+.4f} has an error of about 0.01 and is not applied)")

p("\n-- the fifth leg's forecast scored (2026-12-19: x 0.7320 +- 0.0245 -> +8.0 +- 30.9) --")
x5 = XS[4]
a4, b4 = 560.54, -754.89          # that forecast's map (forecast_20261219/s7_fixes.txt, its first line)
p(f"  observed x over 4,901-5,100: {x5:.4f}: {(x5 - FIFTH['x']) / FIFTH['x_sd']:+.2f} of the curve's deviation,"
  f" {(x5 - FIFTH['x']) / np.hypot(FIFTH['x_sd'], SC):+.2f} with the window's scatter;"
  f" the match {MATCH[4]:+.1f} ({(MATCH[4] - FIFTH['elo']) / FIFTH['sd']:+.2f} of its deviation)")
p(f"  that map at the observed x: {a4 + b4 * x5:+.1f}, so the map missed by {MATCH[4] - (a4 + b4 * x5):+.1f};"
  f" the curves missed x by {x5 - FIFTH['x']:+.4f}, worth {b4 * (x5 - FIFTH['x']):+.1f} on that map")

p("\n-- the curves now --")
fe, prm_ex, cov_ex = fit("ex", END)
EX_X = win(fe, prm_ex, *TARGET)
EX_S = float(np.std([win(f_ex, d, *TARGET) for d in rng.multivariate_normal(prm_ex, cov_ex, size=20000)]))
fp, prm_pl, cov_pl = fit("pl", END)
PL_X = win(fp, prm_pl, *TARGET)
lev, pos = sd_inputs(END)
SD_X, q_sd = slope_decay(lev, pos, *TARGET)
draws = []
for _ in range(20000):
    lv = np.array(lev) + rng.normal(0, SC, len(lev))
    r = slope_decay(lv, pos, *TARGET)
    draws.append(r[0] if r else lv[-1])
SD_S = float(np.std(draws))
p(f"  exponential: floor {prm_ex[0]:.4f}, x {EX_X:.4f} +- {EX_S:.4f}")
p(f"  slope decay (levels {np.round(lev, 4)} at {pos}): q {q_sd:.3f}, x {SD_X:.4f} +- {SD_S:.4f}")
p(f"  free-floor power law (aside, biased in the hindcasts): floor {prm_pl[0]:.4f}, x {PL_X:.4f}")
MID = 0.5 * (EX_X + SD_X)
MID_S = float(np.sqrt(((SD_X - EX_X) / 2) ** 2 + (EX_S ** 2 + SD_S ** 2) / 2))
GAP_NOW = EX_X - SD_X
X6 = MID
X6_S = float(np.sqrt(MID_RMS ** 2 + max(0.0, GAP_NOW ** 2 - GAP_RMS ** 2) / 4))
p(f"  midpoint {MID:.4f} (its parameter spread {MID_S:.4f}, s7's curve term, beside only)")
p(f"  x(6,000) {X6:.4f} +- {X6_S:.4f}: the midpoint's hindcast rms {MID_RMS:.4f}, and the curves' gap today"
  f" ({GAP_NOW:.4f}) beyond the hindcasts' ({GAP_RMS:.4f}), halved")
rms_ex = float(np.sqrt(np.nanmean(np.square(errs["ex"]))))
rms_sd = float(np.sqrt(np.nanmean(np.square(errs["sd"]))))
RMSW_X = (EX_X / rms_ex ** 2 + SD_X / rms_sd ** 2) / (1 / rms_ex ** 2 + 1 / rms_sd ** 2)
p(f"  asides: the midpoint with its mean hindcast error applied {MID + MID_BIAS:.4f}; the two curves weighted by"
  f" their hindcast rms {RMSW_X:.4f}")
p(f"  the latest 200 steps ({LAST - 199}-{LAST}) read {wmean(LAST - 199, LAST):.4f}")


# ---------------------------------------------------------------- the map, bent
def fit_map(xs, ys, ses, deg):
    a = np.vstack([xs ** k for k in range(deg + 1)]).T
    w = 1 / ses ** 2
    cov = np.linalg.inv(a.T @ (w[:, None] * a))
    return cov @ a.T @ (w * ys), cov


def at(coef, x):
    return float(sum(c * x ** k for k, c in enumerate(coef)))


p("\n== the map from x to the match's Elo ==")
idx = np.array([2, 3, 4])
q_coef, _ = fit_map(XS[idx], MATCH[idx], MSE[idx], 2)
l_coef, _ = fit_map(XS[idx], MATCH[idx], MSE[idx], 1)
p(f"  legs 3-5, parabola: {q_coef[0]:.1f} {q_coef[1]:+.1f} x {q_coef[2]:+.1f} x^2 (through the three points);"
  f" slope at x5 {q_coef[1] + 2 * q_coef[2] * x5:+.1f} a nat")
p(f"  legs 3-5, line: {l_coef[0]:.1f} {l_coef[1]:+.1f} x")
idx4 = np.array([1, 2, 3, 4])
q4, _ = fit_map(XS[idx4], MATCH[idx4], MSE[idx4], 2)
p(f"  legs 2-5, parabola (aside): {q4[0]:.1f} {q4[1]:+.1f} x {q4[2]:+.1f} x^2")
for name, c in (("parabola 3-5", q_coef), ("line 3-5", l_coef), ("parabola 2-5", q4)):
    p(f"    {name} at x5 {x5:.4f}: {at(c, x5):+.1f}; at x(6,000) {X6:.4f}: {at(c, X6):+.1f}")


# The teachers' point: rounds 736-1040's networks read a KL of 0.0899 on the probe (its error 0.0214,
# training/metrics/players_kl_20261219/README.md, K_teacher), and the seven of them with a match of the same form
# (--sampled-candidate) read +171.4 to +209.6, mean +190.3, its error 14.2/sqrt(7) = 5.4 (that README's table).
# The windows read below the probe at the student (0.057 at step 4,000, 0.044 at 5,000, about 0.07 at 5,400), so
# the teachers' window level is uncertain by about half that again: 0.025 added in quadrature.
X_T, XS_T = 0.0899, float(np.hypot(0.0214, 0.025))
Y_T = float(np.mean([209.6, 203.5, 197.6, 181.4, 190.6, 178.1, 171.4]))
YS_T = 14.2 / np.sqrt(7)


def anchored(xs, ys, sx, sy):
    """The line through legs 4-5 and the teachers' point, by effective variance (s7_fixes.py's iteration)."""
    b = -330.0
    for _ in range(100):
        w = 1 / (sy ** 2 + (b * sx) ** 2)
        a_m = np.vstack([np.ones_like(xs), xs]).T
        cov = np.linalg.inv(a_m.T @ (w[:, None] * a_m))
        a, b_new = cov @ a_m.T @ (w * ys)
        if abs(b_new - b) < 1e-10:
            break
        b = b_new
    return np.array([a, b_new]), cov


AX = np.array([XS[3], XS[4], X_T])
AY = np.array([MATCH[3], MATCH[4], Y_T])
ASX = np.array([SC, SC, XS_T])
ASY = np.array([MSE[3], MSE[4], YS_T])
a_coef, a_cov = anchored(AX, AY, ASX, ASY)
p(f"  anchored: legs 4-5 and the teachers' point ({X_T} +- {XS_T:.3f}, {Y_T:+.1f} +- {YS_T:.1f}):"
  f" {a_coef[0]:.1f} {a_coef[1]:+.1f} x (slope se {np.sqrt(a_cov[1, 1]):.1f});"
  f" at x5 {at(a_coef, x5):+.1f}; at x(6,000) {at(a_coef, X6):+.1f}")
p(f"    secants: legs 3-4 {(MATCH[3] - MATCH[2]) / (XS[3] - XS[2]):+.1f}, legs 4-5 {(MATCH[4] - MATCH[3]) / (XS[4] - XS[3]):+.1f},"
  f" leg 5 to the teachers {(Y_T - MATCH[4]) / (X_T - XS[4]):+.1f} Elo a nat")
p(f"    the parabola's vertex: x {-q_coef[1] / (2 * q_coef[2]):.4f}, Elo {at(q_coef, -q_coef[1] / (2 * q_coef[2])):+.1f};"
  f" past it the parabola says a lower KL plays worse, so it bounds the bend, not a map")

n = 40000
draws = np.empty(n)
for i in range(n):
    xs = AX + rng.normal(0, ASX)
    ys = AY + rng.normal(0, ASY)
    c, _ = anchored(xs, ys, ASX, ASY)
    draws[i] = at(c, X6 + rng.normal(0, X6_S))
central = at(a_coef, X6)
cq, cl = at(q_coef, X6), at(l_coef, X6)
slope_here = abs(a_coef[1])
# x(6,000)'s error is the observed windows' own hindcast rms, so it holds the window's scatter about the snapshot
# the match plays: no term of its own here (the review's finding 9).
parts = {"map and x (redrawn)": float(np.std(draws)), "the form (half the parabola-to-line distance)": abs(cq - cl) / 2,
         "the sixth match": SE_NEW}
sd = float(np.sqrt(sum(v ** 2 for v in parts.values())))
p("\n== the forecast of the sixth leg's match ==")
p(f"  anchored line {central:+.1f}; the forms beside it: parabola 3-5 {cq:+.1f}, line 3-5 {cl:+.1f}")
p(f"  central {central:+.1f}, one standard deviation {sd:.1f} ({', '.join(f'{k} {v:.1f}' for k, v in parts.items())})")
p(f"  two deviations: {central - 2 * sd:+.1f} to {central + 2 * sd:+.1f}")
p(f"  the redrawn anchored line: median {np.median(draws):+.1f}, 16-84% {np.percentile(draws, 16):+.1f} to"
  f" {np.percentile(draws, 84):+.1f}")
p("  conditional on the observed window x(6,000): the anchored line +- its parameter error; then the match's band,"
  " one deviation (parameter, form, the window about the snapshot, the match)")
for x in (0.60, 0.62, 0.64, 0.66, 0.68, 0.70):
    v = np.array([1.0, x])
    pe = float(np.sqrt(v @ a_cov @ v))
    band = float(np.sqrt(pe ** 2 + ((at(q_coef, x) - at(l_coef, x)) / 2) ** 2 + (slope_here * SC) ** 2 + SE_NEW ** 2))
    p(f"    x {x:.2f}: {at(a_coef, x):+.1f} +- {pe:.1f}; the match {at(a_coef, x):+.1f} +- {band:.1f}"
      f" (parabola {at(q_coef, x):+.1f}, line 3-5 {at(l_coef, x):+.1f})")
p(f"  the gain over the fifth leg's match: {central - MATCH[4]:+.1f}")
