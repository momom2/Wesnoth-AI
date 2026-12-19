"""v3: the registered rule under the null (the average reads the average
of the iterates' readings): false firing per decay and over both, the
rows' dependence 200 steps apart, the true and the reported standard
errors, for the noise variants, a trend's lag and a drifting u."""
import time

import numpy as np

from vcommon import COEF, ols, probe_series, profiled_scale, trend_cols, u_at, update_squares
from vsim import DECAYS, END, MU, ROWS, S, T15, forms, run_batches

began = time.perf_counter()
print(f"S {S}; rows 0.99 {ROWS[0.99][0]}-{ROWS[0.99][-1]}, 0.998 {ROWS[0.998][0]}-{ROWS[0.998][-1]}; "
      f"line t15 {T15:.4f}; source mean of update_norm squared {MU:.5f}")

# the exponential trend net of 3.0 u, probes 2,000-4,600 (as v2)
SQ = update_squares(4624)
s, k = probe_series(2000, 4600)
y = k - COEF * np.array([u_at(SQ, p) for p in s])
c = profiled_scale(s, y, [], np.geomspace(300, 20000, 240))
b, _, _, _ = ols(trend_cols(s, c), y)
TREND = b[0] + b[1] * np.exp(-(np.arange(S, END + 1) - 4000.0) / c)


def lag1(a):
    """Correlation of rows 200 steps apart, pooled over runs."""
    return float(np.corrcoef(a[:, :-1].ravel(), a[:, 1:].ravel())[0, 1])


def report(label, sims, diag=False):
    print(f"\n-- {label} ({len(sims[0.99]['d'])} runs)")
    fires = {}
    for decay in DECAYS:
        z = sims[decay]
        res, rho = forms(z["d"], z["uP"], z["ubar"], z["ema_u"])
        if diag:
            adj = z["d"] - COEF * (z["uP"] - z["ubar"][:, None])
            print(f"   {decay}: per-row sd(d) {z['d'].std():.4f}, sd(d_adj) {adj.std():.4f}; rows 200 apart: corr of d "
                  f"{lag1(z['d']):+.3f}, of d_adj {lag1(adj):+.3f}; mean rho-hat {rho.mean():+.3f}, "
                  f"share above 0.5 {np.mean(rho > 0.5):.3f}")
        for name, (est, se, f) in res.items():
            fires.setdefault(name, {})[decay] = (f, est, se)
    for name, per in fires.items():
        f1, e1, s1 = per[0.99]
        f2, e2, s2 = per[0.998]
        print(f"   {name:40s} fires {f1.mean() * 100:4.1f}% / {f2.mean() * 100:4.1f}% / either "
              f"{(f1 | f2).mean() * 100:4.1f}%; mean est {e1.mean():+.4f} / {e2.mean():+.4f}; sd of est "
              f"{e1.std():.4f} / {e2.std():.4f}; mean SE {s1.mean():.4f} / {s2.mean():.4f}; "
              f"corr of the two estimates {np.corrcoef(e1, e2)[0, 1]:.2f}")


report("base: flat trend, e AR(1) T 5 sd 0.0226 (v1's fit after u), tie 3.0", run_batches(11, 10000), diag=True)
report("e a pure AR(1) T 25 sd 0.0226 (the average keeps more)", run_batches(12, 5000, e_T=25.0), diag=True)
report("base + a slow AR(1) T 400 sd 0.020 (v1's 2-unit bound)", run_batches(13, 5000, slow=(400.0, 0.020)), diag=True)
report(f"base + the exponential trend net of 3.0 u (c {c:.0f}): the lag", run_batches(14, 5000, trend=TREND))
report("u drifts +2.3e-6 a step (the slope over 2,001-4,600)", run_batches(15, 5000, drift=2.3e-6))
report("u drifts -2.0e-6 a step", run_batches(16, 5000, drift=-2.0e-6))
report("true tie 2.2, coefficient 3.0", run_batches(17, 5000, tie=2.2))
report("true tie 3.8, coefficient 3.0", run_batches(18, 5000, tie=3.8))
print(f"\n{time.perf_counter() - began:.1f} s")
