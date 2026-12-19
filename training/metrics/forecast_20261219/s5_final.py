"""Stage 5: the entry's numbers (frozen copy kl_rows.csv, steps 1..4,530).

(a) the 16:00 entry's slope-decay form on its own figures (1.703, 1.096, 0.881 and 0.785 at 4,000);
    its floor-0 power law as a log-log line on data to 3,900 (its ~8,300);
(b) the prediction: the four-point map (matches' se and the windows' scatter), the curves, the
    central value, its sd, the map-failure band, the curves' separation; the time of step 5,000.
"""
from datetime import datetime
from pathlib import Path
import numpy as np

ROWS = str(Path(__file__).resolve().parent / "kl_rows.csv")
data = np.genfromtxt(ROWS, delimiter=",", skip_header=1, usecols=(0, 1, 2))
step = data[:, 0].astype(int)
dec = data[:, 1]
kl = data[:, 2]
LAST = int(step[-1])
SC = 0.019
SE_NEW = 12.5
MATCH = {1000: (-750.6850300793159, 53.965347007419574), 2000: (-258.58142864095254, 15.835863679995244),
         3000: (-97.93984387863182, 12.767022362794439), 4000: (-31.31468615503807, 12.325929242676455)}


def wmean(lo, hi):
    m = (step >= lo) & (step <= hi)
    return float(np.sum(dec[m] * kl[m]) / np.sum(dec[m]))


def means100(first, last_step):
    out, lo = [], first
    while lo + 99 <= last_step:
        out.append((lo + 99, wmean(lo, lo + 99)))
        lo += 100
    return np.array(out)


print("(a) the 16:00 entry's slope-decay form on its own figures")
lv = {1000: 1.703, 2000: 1.096, 3000: 0.881, 4000: 0.785}
tm = np.array([1500.0, 2500.0, 3500.0])
s = np.array([(lv[1000] - lv[2000]), (lv[2000] - lv[3000]), (lv[3000] - lv[4000])]) / 1000.0
L = np.vstack([np.log(tm), np.ones(3)]).T
coef, *_ = np.linalg.lstsq(L, np.log(s), rcond=None)
rss = float(np.sum((np.log(s) - L @ coef) ** 2))
cov = rss / 1 * np.linalg.inv(L.T @ L)
q = -coef[0]
A = np.exp(coef[1])
rem = lambda t0, t1, q_, A_: A_ / (q_ - 1) * (t0 ** (1 - q_) - (0.0 if t1 is None else t1 ** (1 - q_)))
floor = lv[4000] - rem(4000.0, None, q, A)
k5 = lv[4000] - rem(4000.0, 5000.0, q, A)
k246 = lv[4000] - rem(4000.0, 24600.0, q, A)
emap = lambda x: -97.9 + 747 * (0.881 - x)
print(f"  slopes a 1,000 steps {np.round(1000*s,4)}; q {q:.3f} +- {np.sqrt(cov[0,0]):.3f}; floor {floor:.4f};"
      f" KL(5,000) {k5:.4f} -> {emap(k5):+.1f}; KL(24,600) {k246:.4f} -> {emap(k246):+.1f}; floor -> {emap(floor):+.1f}")
rng = np.random.default_rng(1)
fl = []
for d in rng.multivariate_normal(coef, cov, size=20000):
    qq, AA = -d[0], np.exp(d[1])
    if qq > 1:
        fl.append(lv[4000] - rem(4000.0, None, qq, AA))
fl = np.array(fl)
print(f"  floor over q's se: median {np.median(fl):.3f}, 16-84% {np.percentile(fl,16):.3f} to {np.percentile(fl,84):.3f}")
print(f"  with the floor at 0.55 and the curve 0.0306 above it at 24,600 (as here): {emap(0.55 + (k246 - floor)):+.1f}")
m = means100(1001, 3900)
bl, al = np.polyfit(np.log(m[:, 0] / 1000.0), np.log(m[:, 1]), 1)
print(f"  floor-0 power law as a log-log line on 100-step means 1,001-3,900 (t = end): 0.48 at"
      f" {1000*np.exp((np.log(0.48)-al)/bl):.0f}; KL(5,000) {np.exp(al)*5.0**bl:.4f} -> {emap(np.exp(al)*5.0**bl):+.1f}")

print("\n(b) the prediction")
xs = np.array([wmean(c - 99, c + 100) for c in (1000, 2000, 3000, 4000)])
ys = np.array([MATCH[c][0] for c in (1000, 2000, 3000, 4000)])
ss = np.array([MATCH[c][1] for c in (1000, 2000, 3000, 4000)])
b = -750.0
for _ in range(100):
    se = np.sqrt(ss ** 2 + (b * SC) ** 2)
    w = 1 / se ** 2
    Am = np.vstack([np.ones(4), xs]).T
    C = np.linalg.inv(Am.T @ np.diag(w) @ Am)
    a_, b_new = C @ Am.T @ np.diag(w) @ ys
    if abs(b_new - b) < 1e-10:
        break
    b = b_new
a = a_
print(f"  map: match = {a:.2f} {b:+.2f} x; slope se {np.sqrt(C[1,1]):.2f}; cov {C.tolist()}")
mapse = lambda x: float(np.sqrt(C[0, 0] + 2 * x * C[0, 1] + x * x * C[1, 1]))

curves = {  # centred 4,901-5,100 window and its se, from s3/s4 outputs
    "power, free floor": (0.6905, 0.0162),
    "power, floor 0": (0.6544, 0.0084),
    "slope decay, legs 2-5": (0.7334, 0.0258),
    "exponential (aside)": (0.7290, 0.0114),
}
for k, (x, sx) in curves.items():
    y = a + b * x
    sd = np.sqrt(mapse(x) ** 2 + (b * sx) ** 2 + (b * SC) ** 2 + SE_NEW ** 2)
    print(f"  {k}: x {x:.4f} +- {sx:.4f} -> {y:+.1f}, sd {sd:.1f} (map {mapse(x):.1f}, curve {abs(b)*sx:.1f},"
          f" scatter {abs(b)*SC:.1f}, match {SE_NEW})")

xp, sp = curves["power, free floor"]
xd, sd_ = curves["slope decay, legs 2-5"]
xc = 0.5 * (xp + xd)
sc_curve = np.sqrt((0.5 * (xd - xp)) ** 2 + 0.5 * (sp ** 2 + sd_ ** 2))
yc = a + b * xc
parts = (mapse(xc), abs(b) * sc_curve, abs(b) * SC, SE_NEW)
sdc = float(np.sqrt(sum(p_ ** 2 for p_ in parts)))
print(f"  central: x {xc:.4f} (midpoint of {xp} and {xd}), curve sd {sc_curve:.4f}"
      f" = sqrt(({0.5*(xd-xp):.4f})^2 + ({sp}^2 + {sd_}^2)/2)")
print(f"  central prediction {yc:+.1f}, sd {sdc:.1f}; parts map {parts[0]:.1f}, curve {parts[1]:.1f},"
      f" scatter {parts[2]:.1f}, match {parts[3]}; 2 sd band {yc-2*sdc:+.1f} to {yc+2*sdc:+.1f}")
for x in (0.69, 0.70, 0.71, 0.712, 0.72, 0.73, 0.74, 0.75, 0.76):
    sdx = np.sqrt(mapse(x) ** 2 + (b * SC) ** 2 + SE_NEW ** 2)
    print(f"  conditional on x = {x:.3f}: {a+b*x:+.1f}, sd {sdx:.1f}; map fails outside {a+b*x-2*sdx:+.1f} to {a+b*x+2*sdx:+.1f}")
print(f"  x for +195.6 on this map: {(195.6 - a)/b:.3f}")

print("\n  separation (4-point map slope)")
for n1, n2 in (("power, free floor", "slope decay, legs 2-5"), ("power, floor 0", "slope decay, legs 2-5"),
               ("power, floor 0", "power, free floor")):
    (x1, s1), (x2, s2) = curves[n1], curves[n2]
    dy = abs(b) * (x2 - x1)
    d1 = dy / SE_NEW
    d2 = dy / np.sqrt(SE_NEW ** 2 + (b * SC) ** 2)
    d3 = dy / np.sqrt(SE_NEW ** 2 + (b * SC) ** 2 + (b * s1) ** 2 + (b * s2) ** 2)
    print(f"  {n1} vs {n2}: dKL {x2-x1:.4f} = {(x2-x1)/SC:.2f} window scatters; dElo {dy:.1f}:"
          f" {d1:.2f} match se; {d2:.2f} with the window's scatter; {d3:.2f} with the curves' own sd too")

print("\n  time of step 5,000")
times = np.genfromtxt(ROWS, delimiter=",", skip_header=1, usecols=(3,), dtype=str)
t = [datetime.strptime(x, "%Y-%m-%d %H:%M:%S") for x in times]
sel = (step >= 4415) & (step <= LAST)
secs = np.array([(t[i] - t[i - 1]).total_seconds() for i in range(1, len(t))])
# seconds between successive rows from 4,521 (inside the process started 10:19:46) and 4,416-4,519
for lo, hi in ((4416, 4519), (4521, LAST)):
    idx = [i for i in range(1, len(step)) if lo <= step[i] <= hi]
    print(f"  steps {lo}-{hi}: median {np.median(secs[[i-1 for i in idx]]):.1f} s, mean {np.mean(secs[[i-1 for i in idx]]):.1f} s a step")
