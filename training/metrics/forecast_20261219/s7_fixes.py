"""Stage 7: checks of the verifier's findings against the frozen copy kl_rows.csv (log.jsonl to step 4,530).

A. Hindcasts at the forecast's own horizon: data 1,001..T, the 200-step window T+401..T+600.
B. The slope-decay form now: the point estimate as a per-step mean over 4,901-5,100; the redraws,
   classified (a rising leg, q <= 1), with every draw kept.
C. The exponential: its spread at 5,000, its floor by the data's last step.
D. The new central value and its deviation; the old pair's for comparison.
E. The conditional bands, with and without the window-scatter term.
F. The separations with the all-draw spread.
G. How much of the 0.019 window scatter is per-step sampling noise.
H. The printed arithmetic, unrounded.
I. The 16:00 slope-decay reconstruction at step 24,600, unshifted.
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
assert np.all(np.diff(step) == 1) and step[0] == 1
cd = np.concatenate([[0.0], np.cumsum(dec)])
cdk = np.concatenate([[0.0], np.cumsum(dec * kl)])

MATCH = np.array([-750.6850300793159, -258.58142864095254, -97.93984387863182, -31.31468615503807])
MSE = np.array([53.965347007419574, 15.835863679995244, 12.767022362794439, 12.325929242676455])
SC = 0.019
SE_NEW = 12.5
TARGET = 195.6
rng = np.random.default_rng(20261219)


def wmean(lo, hi):
    return (cdk[hi] - cdk[lo - 1]) / (cd[hi] - cd[lo - 1])


def p(s=""):
    print(s)


# ---------------------------------------------------------------- the map (recomputed)
xs = np.array([wmean(c - 99, c + 100) for c in (1000, 2000, 3000, 4000)])
b_prev = -750.0
for _ in range(100):
    se = np.sqrt(MSE ** 2 + (b_prev * SC) ** 2)
    w = 1 / se ** 2
    A = np.vstack([np.ones(4), xs]).T
    COV = np.linalg.inv(A.T @ (w[:, None] * A))
    a_map, b_map = COV @ A.T @ (w * MATCH)
    if abs(b_map - b_prev) < 1e-10:
        break
    b_prev = b_map
p(f"map: match = {a_map:.2f} {b_map:+.2f} x; slope se {np.sqrt(COV[1,1]):.1f}; windows {np.round(xs, 4)}")


def line_se(x):
    v = np.array([1.0, x])
    return float(np.sqrt(v @ COV @ v))


def elo(x):
    return a_map + b_map * x


# ---------------------------------------------------------------- the curve forms
def f_pl(t, c, a, b):
    return c + a * np.power(t / 1000.0, -b)


def f_pl0(t, a, b):
    return a * np.power(t / 1000.0, -b)


def f_ex(t, c, a, tau):
    return c + a * np.exp(-(t - 1000.0) / tau)


def means100(first, last):
    t, v = [], []
    lo = first
    while lo + 99 <= last:
        t.append(lo + 99.0)
        v.append(wmean(lo, lo + 99))
        lo += 100
    return np.array(t), np.array(v)


def win(f, prm, lo, hi):
    """A 200-step window lo..hi on a curve of 100-step means placed at their last step."""
    assert hi - lo == 199
    return 0.5 * (f(lo + 99.0, *prm) + f(hi, *prm))


P0 = {"pl": (f_pl, (0.3, 1.4, 0.9)), "pl0": (f_pl0, (1.7, 0.6)), "ex": (f_ex, (0.7, 1.0, 1100.0))}


def fit(name, last):
    f, p0 = P0[name]
    t, v = means100(1001, last)
    prm, cov = curve_fit(f, t, v, p0=p0, maxfev=200000)
    return f, prm, cov


def slope_decay(levels, pos, lo, hi):
    """Levels of 200-step windows at their centres; |slope| = A t^-q between them; the per-step
    mean of the integrated level over lo..hi. None if a slope is >= 0; floor -inf if q <= 1."""
    levels = np.asarray(levels, float)
    pos = np.asarray(pos, float)
    sl = np.diff(levels) / np.diff(pos)
    if np.any(sl >= 0):
        return None
    tm = 0.5 * (pos[1:] + pos[:-1])
    L = np.vstack([np.ones_like(tm), np.log(tm)]).T
    coef, *_ = np.linalg.lstsq(L, np.log(-sl), rcond=None)
    A_, q = np.exp(coef[0]), -coef[1]
    t0, l0 = pos[-1], levels[-1]

    def level(t):
        t = np.asarray(t, float)
        if abs(q - 1) < 1e-12:
            return l0 - A_ * np.log(t / t0)
        return l0 - A_ / (1 - q) * (t ** (1 - q) - t0 ** (1 - q))

    floor = l0 - A_ / (q - 1) * t0 ** (1 - q) if q > 1 else -np.inf
    xw = float(np.mean(level(np.arange(lo, hi + 1))))
    return xw, floor, q, level


# ---------------------------------------------------------------- A. hindcasts at the horizon
p("\n== A. hindcast at the forecast's horizon: data 1,001..T, the window T+401..T+600 ==")
errs = {k: [] for k in ("pl", "pl0", "ex", "sd", "flat")}
for T in range(2500, 4000, 200):
    lo, hi = T + 401, T + 600
    obs = wmean(lo, hi)
    fc = {}
    for k in ("pl", "pl0", "ex"):
        f, prm, _ = fit(k, T)
        fc[k] = win(f, prm, lo, hi)
    cs = [c for c in (1000, 2000, 3000, 4000) if c + 100 <= T]
    lev = [wmean(c - 99, c + 100) for c in cs]
    pos = [c + 0.5 for c in cs]
    if T - 199 > cs[-1] + 100:
        lev.append(wmean(T - 199, T))
        pos.append(T - 99.5)
    r = slope_decay(lev, pos, lo, hi)
    fc["sd"] = r[0] if r else np.nan
    fc["flat"] = wmean(T - 199, T)
    for k in errs:
        errs[k].append(obs - fc[k])
    p(f"  T {T}: obs {obs:.4f}; " + "; ".join(f"{k} {fc[k]:.4f} ({(obs-fc[k])/SC:+.1f})" for k in errs))
for k, e in errs.items():
    e = np.array(e)
    p(f"  {k}: mean error {e.mean():+.4f}, rms {np.sqrt(np.mean(e**2)):.4f}, positive in {int(np.sum(e>0))} of {len(e)}")
p("  (the draft's: data to 4,000, the mean of 4,001-4,500, centred 250 steps out; today's window"
  " 4,901-5,100 is centred 500 steps after the curves' data end at 4,500)")

# ---------------------------------------------------------------- B. slope decay now
p("\n== B. the slope-decay form now (legs 2 to 5 so far) ==")
POS = [1000.5, 2000.5, 3000.5, 4000.5, LAST - 99.5]
LEV = [wmean(c - 99, c + 100) for c in (1000, 2000, 3000, 4000)] + [wmean(LAST - 199, LAST)]
x_sd, fl_sd, q_sd, lvl = slope_decay(LEV, POS, 4901, 5100)
x_sd_b = float(np.mean(lvl(np.arange(4801, 5001))))
p(f"  slopes a 1,000: {np.round(1000*np.diff(LEV)/np.diff(POS), 4)}; q {q_sd:.3f}; floor {fl_sd:.4f}")
p(f"  4,901-5,100 per-step mean {x_sd:.4f}; the draft's (level(5000.5)+level(5100.5))/2 {0.5*(lvl(5000.5)+lvl(5100.5)):.4f};"
  f" 4,801-5,000 {x_sd_b:.4f} ({x_sd_b-x_sd:+.4f})")
N = 20000
ok, flat, rising, qle1, floors = [], [], 0, 0, []
for _ in range(N):
    lv = np.array(LEV) + rng.normal(0, SC, 5)
    r = slope_decay(lv, POS, 4901, 5100)
    if r is None:
        rising += 1
        flat.append(lv[-1])
        continue
    if r[2] <= 1:
        qle1 += 1
    ok.append(r[0])
    floors.append(r[1])
ok, flat, floors = np.array(ok), np.array(flat), np.array(floors)
alld = np.concatenate([ok, flat])
p(f"  {N} redraws: a slope >= 0 in {rising} ({rising/N:.3f}); q <= 1 in {qle1}")
p(f"  falling draws: median {np.median(ok):.4f}, sd {ok.std():.4f}, 16-84% {np.percentile(ok,16):.4f} to {np.percentile(ok,84):.4f};"
  f" the point estimate's percentile {100*np.mean(ok < x_sd):.0f}%")
p(f"  all draws (rising ones flat at their latest level): median {np.median(alld):.4f}, sd {alld.std():.4f},"
  f" 16-84% {np.percentile(alld,16):.4f} to {np.percentile(alld,84):.4f}")
p(f"  floors of the falling draws: median {np.median(floors):.3f}, 16-84% {np.percentile(floors,16):.3f} to"
  f" {np.percentile(floors,84):.3f}; of all draws, floor above {0.4834}: {np.sum(floors>0.4834)/N:.3f},"
  f" below: {np.sum(floors<=0.4834)/N:.3f}, no fit: {rising/N:.3f}")
SD_X, SD_S = x_sd, float(alld.std())

# ---------------------------------------------------------------- C. the exponential
p("\n== C. the exponential ==")
for last in (4000, 4200, 4300, 4400, 4500):
    f, prm, cov = fit("ex", last)
    fp, prmp, covp = fit("pl", last)
    p(f"  data to {last}: floor {prm[0]:.4f} +- {np.sqrt(cov[0,0]):.4f}; 4,901-5,100 {win(f, prm, 4901, 5100):.4f};"
      f" free-floor power law: floor {prmp[0]:.4f}, 4,901-5,100 {win(fp, prmp, 4901, 5100):.4f}")
f, prm_ex, cov_ex = fit("ex", 4500)
dr = rng.multivariate_normal(prm_ex, cov_ex, size=20000)
vals = np.array([win(f_ex, d, 4901, 5100) for d in dr])
EX_X, EX_S = win(f_ex, prm_ex, 4901, 5100), float(vals.std())
p(f"  to 4,500: 4,901-5,100 {EX_X:.4f}, parameter sd {EX_S:.4f}; 4,801-5,000 {win(f_ex, prm_ex, 4801, 5000):.4f}")
for k in ("pl", "pl0"):
    f, prm, cov = fit(k, 4500)
    p(f"  {k} to 4,500: params {np.round(prm, 4)}; 4,901-5,100 {win(f, prm, 4901, 5100):.4f}")
f, prm_pl, cov_pl = fit("pl", 4500)
PL_X = win(f_pl, prm_pl, 4901, 5100)
PL_S = float(np.std([win(f_pl, d, 4901, 5100) for d in rng.multivariate_normal(prm_pl, cov_pl, size=20000)]))
f, prm_pl0, cov_pl0 = fit("pl0", 4500)
PL0_X = win(f_pl0, prm_pl0, 4901, 5100)
PL0_S = float(np.std([win(f_pl0, d, 4901, 5100) for d in rng.multivariate_normal(prm_pl0, cov_pl0, size=20000)]))
p(f"  pl {PL_X:.4f} +- {PL_S:.4f}; pl0 {PL0_X:.4f} +- {PL0_S:.4f}")


# ---------------------------------------------------------------- D. the central value
def predict(x, s, label, scatter=True):
    parts = np.array([line_se(x), abs(b_map) * s, abs(b_map) * SC if scatter else 0.0, SE_NEW])
    sd = float(np.sqrt(np.sum(parts ** 2)))
    y = elo(x)
    p(f"  {label}: x {x:.4f} +- {s:.4f} -> {y:+.1f} +- {sd:.1f} (map {parts[0]:.1f}, curve {parts[1]:.1f},"
      f" scatter {parts[2]:.1f}, match {parts[3]:.1f}); two deviations {y-2*sd:+.1f} to {y+2*sd:+.1f}")
    return y, sd


p("\n== D. the central value ==")
mid = 0.5 * (EX_X + SD_X)
mid_s = float(np.sqrt(((SD_X - EX_X) / 2) ** 2 + (EX_S ** 2 + SD_S ** 2) / 2))
p(f"  midpoint of the exponential ({EX_X:.4f} +- {EX_S:.4f}) and the slope's decay ({SD_X:.4f} +- {SD_S:.4f}):"
  f" sqrt(({SD_X:.4f}-{EX_X:.4f})^2/4 + ({EX_S:.4f}^2 + {SD_S:.4f}^2)/2) = {mid_s:.4f}")
yc, sdc = predict(mid, mid_s, "central (exponential and slope decay)")
predict(mid, mid_s, "central, without the window-scatter term", scatter=False)
mpl = float(np.mean(errs["pl"]))
rpl = float(np.sqrt(np.mean(np.square(errs["pl"]))))
predict(PL_X + mpl, rpl, f"free-floor law corrected by its mean hindcast error {mpl:+.4f} (rms {rpl:.4f})")
old = 0.5 * (PL_X + SD_X)
old_s = float(np.sqrt(((SD_X - PL_X) / 2) ** 2 + (PL_S ** 2 + SD_S ** 2) / 2))
predict(old, old_s, "the 16:00 pair's midpoint, parameter spreads")
old_s2 = float(np.sqrt(((SD_X - PL_X) / 2) ** 2 + (rpl ** 2 + SD_S ** 2) / 2))
predict(old, old_s2, "the 16:00 pair's midpoint, the power law's hindcast rms")
for lab, idx in (("legs 2-4", [1, 2, 3]), ("legs 3-4", [2, 3])):
    bp = -750.0
    for _ in range(100):
        se_ = np.sqrt(MSE[idx] ** 2 + (bp * SC) ** 2)
        w_ = 1 / se_ ** 2
        A_ = np.vstack([np.ones(len(idx)), xs[idx]]).T
        C_ = np.linalg.inv(A_.T @ (w_[:, None] * A_))
        a_, b_ = C_ @ A_.T @ (w_ * MATCH[idx])
        if abs(b_ - bp) < 1e-10:
            break
        bp = b_
    p(f"  map of {lab}: {a_:.1f} {b_:+.1f} x; central {a_ + b_*mid:+.1f} at {mid:.4f}")
p("  by curve:")
for lab, x, s in (("pl", PL_X, PL_S), ("pl0", PL0_X, PL0_S), ("sd", SD_X, SD_S), ("ex", EX_X, EX_S)):
    predict(x, s, f"    {lab}")

# ---------------------------------------------------------------- E. conditional bands
p("\n== E. conditional on the 4,901-5,100 window x ==")
for x in (0.69, 0.70, 0.71, 0.72, round(mid, 4), 0.73, 0.74, 0.75, 0.76):
    c1 = np.sqrt(line_se(x) ** 2 + (b_map * SC) ** 2 + SE_NEW ** 2)
    c0 = np.sqrt(line_se(x) ** 2 + SE_NEW ** 2)
    p(f"  x {x:.4f}: {elo(x):+.1f}; sd {c1:.1f} with the scatter term (2 sd {elo(x)-2*c1:+.1f} to {elo(x)+2*c1:+.1f}),"
      f" {c0:.1f} without (2 sd +- {2*c0:.1f}); +-50: {elo(x)-50:+.1f} to {elo(x)+50:+.1f}")
p(f"  KL for +{TARGET}: {(TARGET - a_map)/b_map:.4f}")

# ---------------------------------------------------------------- F. separations
p("\n== F. separations at 5,000 (4-point map) ==")
for lab, (m1, s1), (m2, s2) in (("pl0 vs sd", (PL0_X, PL0_S), (SD_X, SD_S)),
                                ("pl vs sd", (PL_X, PL_S), (SD_X, SD_S)),
                                ("ex vs sd", (EX_X, EX_S), (SD_X, SD_S)),
                                ("pl vs ex", (PL_X, PL_S), (EX_X, EX_S))):
    d = abs(m1 - m2)
    de = abs(b_map) * d
    a1 = de / SE_NEW
    a2 = de / np.hypot(SE_NEW, b_map * SC)
    a3 = de / np.sqrt(SE_NEW ** 2 + (b_map * SC) ** 2 + b_map ** 2 * (s1 ** 2 + s2 ** 2))
    p(f"  {lab}: dKL {d:.4f} ({d/SC:.2f} window scatters); dElo {de:.1f}: {a1:.2f}, {a2:.2f}, {a3:.2f}")

# ---------------------------------------------------------------- G. per-step noise
p("\n== G. the window scatter and per-step noise ==")
for lo, hi in ((2001, 3000), (3001, 4000), (3501, 4500)):
    k = kl[lo - 1:hi]
    d = dec[lo - 1:hi]
    sig = np.std(np.diff(k)) / np.sqrt(2)
    wn = d[:200] / d[:200].sum()
    se200 = sig * np.sqrt(np.sum(wn ** 2))
    rm = np.convolve(k, np.ones(51) / 51, "same")
    res = (k - rm)[25:-25]
    ac = np.corrcoef(res[:-1], res[1:])[0, 1]
    p(f"  {lo}-{hi}: per-step sd {sig:.4f}; a 200-step weighted mean from it {se200:.4f}"
      f" ({(se200/SC)**2:.0%} of 0.019's variance); lag-1 autocorrelation about a 51-step mean {ac:+.2f}")

# ---------------------------------------------------------------- H. arithmetic
p("\n== H. arithmetic ==")
b747 = (MATCH[2] - MATCH[1]) / (1.096 - 0.881)
p(f"  ({-MATCH[1]:.2f} - {-MATCH[2]:.2f}) / (1.096 - 0.881) = {MATCH[2]-MATCH[1]:.2f} / 0.215 = {b747:.1f}")
p(f"  unrounded windows: {MATCH[2]-MATCH[1]:.2f} / ({xs[1]:.4f} - {xs[2]:.4f}) [200-step] = {(MATCH[2]-MATCH[1])/(xs[1]-xs[2]):.1f};"
  f" 201-step {(MATCH[2]-MATCH[1])/(wmean(1900,2100)-wmean(2900,3100)):.1f}")
p(f"  {MATCH[2]:.2f} + {b747:.1f} x (0.881 - {xs[3]:.4f}) = {MATCH[2] + b747*(0.881-xs[3]):.1f};"
  f" with 747 and 0.772: {-97.9 + 747*(0.881-0.772):.1f}")

# ---------------------------------------------------------------- I. the 16:00 reconstruction
p("\n== I. the 16:00 slope-decay form on its own figures (1.703, 1.096, 0.881, 0.785 at 4,000) ==")
r16 = slope_decay([1.703, 1.096, 0.881, 0.785], [1000.0, 2000.0, 3000.0, 4000.0], 4901, 5100)
x16, fl16, q16, l16 = r16
p(f"  q {q16:.3f}; floor {fl16:.4f}; KL(5,000) {float(l16(5000.0)):.4f} -> {-97.9 + 747*(0.881-float(l16(5000.0))):+.1f};"
  f" KL(24,600) {float(l16(24600.0)):.4f} -> {-97.9 + 747*(0.881-float(l16(24600.0))):+.1f};"
  f" at the floor {-97.9 + 747*(0.881-fl16):+.1f}; at 0.55 {-97.9 + 747*(0.881-0.55):+.1f}")
