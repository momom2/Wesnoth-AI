"""V4: sensitivity of the free-floor power law to its data's end; the latest window against each curve;
alternative centrals from the forms that forecast right at this horizon."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vdata import load, Win  # noqa: E402

steps, dec, kl, sec, times = load()
W = Win(steps, dec, kl)
SC = 0.019
A_MAP, B_MAP = 560.54, -754.89
COV = np.array([[2779.640, -2841.845], [-2841.845, 3041.902]])


def line_se(x):
    v = np.array([1.0, x])
    return float(np.sqrt(v @ COV @ v))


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


def f_ex(t, c, a, tau):
    return c + a * np.exp(-(t - 1000.0) / tau)


def wpred(f, p, lo, hi):
    return float(np.mean([f(s + 99.0, *p) for s in range(lo, hi + 1, 100)]))


print("== free-floor power law and exponential by the data's last step ==")
for last in (4200, 4300, 4400, 4500):
    t, v = means100(1001, last)
    p, c = curve_fit(f_pl, t, v, p0=(0.3, 1.4, 0.9), maxfev=200000)
    pe, ce = curve_fit(f_ex, t, v, p0=(0.7, 1.0, 1100.0), maxfev=200000)
    print(f"  to {last}: pl c {p[0]:.3f} -> x(4901-5100) {wpred(f_pl, p, 4901, 5100):.4f}; ex -> {wpred(f_ex, pe, 4901, 5100):.4f};"
          f" latest 200 (4331-4530) obs {W.mean(4331, 4530):.4f} vs pl {wpred(f_pl, p, 4331, 4530) if False else np.mean([f_pl(s, *p) for s in range(4331, 4531)]):.4f}")

print("\n== alternative centrals on the four-point map ==")
for lab, x, s in (("ex and slope decay (per-step mean), midpoint", 0.5 * (0.7290 + 0.7349), np.sqrt(((0.7349 - 0.7290) / 2) ** 2 + (0.0116**2 + 0.0327**2) / 2)),
                  ("pl corrected by its mean hindcast error +0.0414", 0.6905 + 0.0414, 0.0456),
                  ("ex with its hindcast rms 0.0216 as the curve sd", 0.7290, 0.0216),
                  ("draft's central with pl's hindcast rms 0.0456 for pl", 0.712, np.sqrt(0.02145**2 + (0.0456**2 + 0.0258**2) / 2))):
    y = A_MAP + B_MAP * x
    sd = np.sqrt(line_se(x) ** 2 + (B_MAP * s) ** 2 + (B_MAP * SC) ** 2 + 12.5**2)
    print(f"  {lab}: x {x:.4f} +- {s:.4f}: {y:+.1f} +- {sd:.1f}")
