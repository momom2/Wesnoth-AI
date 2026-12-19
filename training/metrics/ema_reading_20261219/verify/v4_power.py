"""v4: power of the registered rule, and whether the control variate
removes signal when the average's benefit is itself tied to u.

The benefit B_P (how much lower the average reads at row P) is added to
the null's d_P in four shapes, each with mean delta over the rows:
- A1 constant: B_P = delta;
- A2 the curvature reading: the average removes the iterates' u-tied cost,
  so B_P follows the average's own mean of u: delta * ema_u_P / mean u;
- A3 proportional to the row's own u_P: delta * u_P / mean u;
- A4 an extreme: delta + 3.0 (u_P - mean u), the benefit swinging with u_P
  as much as the raw probe does.
Then the bias of each form's estimate against the rows' mean benefit, and
its power. Also a data check: do the 20-step windows ending at probe
steps hold the same update sizes as the steps between them?"""
import time

import numpy as np

from vcommon import COEF, norm_cdf, ols, probe_series, profiled_scale, trend_cols, u_at, update_squares
from vsim import DECAYS, END, MU, S, T15, forms, run_batches

began = time.perf_counter()
SQ = update_squares(4624)

# ---------------------------------------------------------------- the windows at probe steps against all steps
print("== update_norm squared in the 20-step windows ending at multiples of 200 (and 100) against every step")
for lo, hi in ((2001, 4600), (1001, 4600)):
    allm = SQ[lo - 1:hi].mean()
    for every in (200, 100):
        ends = [p for p in range(lo + 19, hi + 1) if p % every == 0]
        w = np.array([u_at(SQ, p) for p in ends])
        # the windows' spread gives the standard error (windows 100+ steps apart are near independent)
        print(f"  steps {lo}-{hi}, windows ending at multiples of {every} (n {len(w)}): mean {w.mean():.5f} against "
              f"{allm:.5f}, difference {w.mean() - allm:+.5f} +- {w.std(ddof=1) / np.sqrt(len(w)):.5f}; x 3.0 = "
              f"{COEF * (w.mean() - allm):+.4f} nats")

# ---------------------------------------------------------------- the simulation
s, k = probe_series(2000, 4600)
y = k - COEF * np.array([u_at(SQ, p) for p in s])
c = profiled_scale(s, y, [], np.geomspace(300, 20000, 240))
b, _, _, _ = ols(trend_cols(s, c), y)
TREND = b[0] + b[1] * np.exp(-(np.arange(S, END + 1) - 4000.0) / c)

SHAPES = {
    "A1 constant": lambda z, dl: np.full_like(z["d"], dl),
    "A2 the average's own u": lambda z, dl: dl * z["ema_u"] / MU,
    "A3 the row's u_P": lambda z, dl: dl * z["uP"] / MU,
    "A4 delta + 3.0 (u_P - mean)": lambda z, dl: dl + COEF * (z["uP"] - MU),
}


def table(label, sims):
    print(f"\n-- {label} ({len(sims[0.99]['d'])} runs): power (0.99 / 0.998 / either) and bias of the estimate")
    for shape, fn in SHAPES.items():
        for dl in (0.01, 0.02, 0.03):
            line = []
            per = {}
            for decay in DECAYS:
                z = sims[decay]
                B = fn(z, dl)
                res, _ = forms(z["d"] + B, z["uP"], z["ubar"], z["ema_u"])
                per[decay] = (res, B.mean(1))
            for name in per[0.99][0]:
                if name.startswith("F2"):
                    continue
                (e1, _, f1), m1 = per[0.99][0][name], per[0.99][1]
                (e2, _, f2), m2 = per[0.998][0][name], per[0.998][1]
                line.append(f"{name.split()[0]} {f1.mean():.2f}/{f2.mean():.2f}/{(f1 | f2).mean():.2f} "
                            f"(bias {np.mean(e1 - m1):+.4f}/{np.mean(e2 - m2):+.4f})")
            print(f"   {shape:30s} delta {dl}: " + "; ".join(line))


table("base: flat trend, e AR(1) T 5 sd 0.0226, tie 3.0", run_batches(21, 8000))
table(f"base + the exponential trend's lag (net of 3.0 u, c {c:.0f})", run_batches(22, 4000, trend=TREND))

print("\n== The draft's normal approximation at N 16 (line 169-170) against the simulated SE")
for label, se in (("draft d_adj sd 0.025", 0.025 / 4), ("draft d_adj sd 0.030", 0.030 / 4),
                  ("draft plain sd 0.040", 0.040 / 4), ("draft plain sd 0.046", 0.046 / 4),
                  ("simulated F1 sd of est 0.0057", 0.0057), ("simulated F0 sd of est 0.0085", 0.0085)):
    print(f"  {label}: line {T15 * se:.4f}; power at 0.01/0.02/0.03 "
          + "/".join(f"{norm_cdf((dl - T15 * se) / se):.2f}" for dl in (0.01, 0.02, 0.03)))
print(f"\n{time.perf_counter() - began:.1f} s")
