"""v1: the probe's tie to the update sizes (the coefficient 3.0), the
drift of the update sizes, and the probe's noise model (one AR(1) and a
nugget, and a fast plus a slow AR(1)), fitted here by maximum restricted
likelihood with scipy's optimiser rather than a grid."""
import math

import numpy as np
from scipy import optimize, stats

from vcommon import COEF, ols, probe_series, profiled_scale, trend_cols, u_at, update_squares

SQ = update_squares(4624)
GRID = np.geomspace(300, 20000, 240)


def tie(first, last, win=20, drop=()):
    s, k = probe_series(first, last)
    keep = ~np.isin(s, drop)
    s, k = s[keep], k[keep]
    u = np.array([u_at(SQ, p, win) for p in s])
    c = profiled_scale(s, k, [u], GRID)
    X = np.column_stack([trend_cols(s, c), u])
    beta, se, r, s2 = ols(X, k)
    # partial r of u: correlation of k and u after the trend's columns
    T = trend_cols(s, c)
    rk = k - T @ np.linalg.lstsq(T, k, rcond=None)[0]
    ru = u - T @ np.linalg.lstsq(T, u, rcond=None)[0]
    pr = float(np.corrcoef(rk, ru)[0, 1])
    return len(s), c, beta[2], se[2], pr, math.sqrt(s2), float(rk.std(ddof=3))


print("== The tie: teacher_kl = a + b exp(-(s - 4000)/c) + B u_P, c profiled, OLS")
for first, last, win, drop in ((2000, 4519, 20, ()), (2000, 4600, 20, ()), (3000, 4519, 20, ()),
                               (3000, 4600, 20, ()), (2000, 4600, 20, (4519,)), (2000, 4600, 10, ()),
                               (2000, 4622, 20, ()), (1000, 4600, 20, ())):
    n, c, b, se, pr, sd, sd0 = tie(first, last, win, drop)
    print(f"  probes {first}-{last}{' without ' + str(drop) if drop else ''}, u over {win}: n {n}, c {c:.0f}, "
          f"B {b:.2f} +- {se:.2f} (t {b / se:.1f}), partial r {pr:+.2f}, residual sd {sd:.4f} (trend only {sd0:.4f})")

# ---------------------------------------------------------------- the drift of u
print("\n== update_norm squared: level and drift")
for lo, hi in ((1, 500), (501, 1000), (1001, 1500), (1501, 2000), (2001, 2500), (2501, 3000), (3001, 3500),
               (3501, 4000), (4001, 4500), (4501, 4600), (4601, 4624)):
    print(f"  steps {lo}-{hi}: mean {SQ[lo - 1:hi].mean():.4f}")
for lo, hi in ((2001, 4600), (2001, 4500), (1001, 4600), (3001, 4600)):
    blocks = SQ[lo - 1:hi].reshape(-1, 100).mean(axis=1)
    centres = np.arange(len(blocks)) * 100 + lo + 49.5
    res = stats.linregress(centres, blocks)
    # the 100-step block means' own lag-1 autocorrelation, to inflate the standard error
    rr = blocks - (res.intercept + res.slope * centres)
    rho = float(np.corrcoef(rr[:-1], rr[1:])[0, 1])
    infl = math.sqrt(max(1.0, (1 + rho) / (1 - rho)))
    print(f"  slope over {lo}-{hi} (100-step means, n {len(blocks)}): {res.slope * 1e6:+.2f}e-6 +- "
          f"{res.stderr * 1e6:.2f}e-6 a step (block lag-1 r {rho:+.2f}; with it +- {res.stderr * infl * 1e6:.2f}e-6)")
x = SQ[2000:4592]
x = x - x.mean()
print("  autocorrelation of update_norm squared, steps 2,001-4,592, at lags 1, 2, 5, 10, 20, 50: " + ", ".join(
    f"{float(x[:-h] @ x[h:]) / float(x @ x):+.3f}" for h in (1, 2, 5, 10, 20, 50)))
print(f"  per-step sd {SQ[2000:4600].std():.4f}; sd of a 20-step mean {np.convolve(SQ[2000:4600], np.ones(20) / 20, 'valid').std():.4f}")


# ---------------------------------------------------------------- the noise model
def reml(params, s, y, X, slow_T=None):
    """-log restricted likelihood of y = X beta + AR(1) (sd e^p0, T e^p2) + nugget (sd e^p1)
    [+ a slow AR(1) of sd e^p3 and time constant slow_T]."""
    sa, sn, T = math.exp(params[0]), math.exp(params[1]), math.exp(params[2])
    D = np.abs(s[:, None] - s[None, :])
    C = sa * sa * np.exp(-D / T) + (sn * sn + 1e-10) * np.eye(len(s))
    if slow_T is not None:
        ss = math.exp(params[3])
        C = C + ss * ss * np.exp(-D / slow_T)
    L = np.linalg.cholesky(C)
    Li = np.linalg.inv(L)
    Xw, yw = Li @ X, Li @ y
    A = Xw.T @ Xw
    beta = np.linalg.solve(A, Xw.T @ yw)
    r = yw - Xw @ beta
    return 0.5 * (2 * np.log(np.diag(L)).sum() + np.linalg.slogdet(A)[1] + float(r @ r)), beta


def fit(s, y, X, fixed_T=None, slow_T=None, start=(-3.2, -5.0, 2.5, -4.0)):
    def f(p):
        q = list(p)
        if fixed_T is not None:
            q = [q[0], q[1], math.log(fixed_T)] + q[2:]
        try:
            return reml(q, s, y, X, slow_T)[0]
        except np.linalg.LinAlgError:
            return 1e9
    p0 = [start[0], start[1]] + ([] if fixed_T is not None else [start[2]]) + ([start[3]] if slow_T else [])
    best = None
    for jitter in (0.0, 0.7, -0.7):
        res = optimize.minimize(f, np.array(p0) + jitter, method="Nelder-Mead",
                                options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 4000})
        if best is None or res.fun < best.fun:
            best = res
    return best


s, k = probe_series(2000, 4600)
u = np.array([u_at(SQ, p) for p in s])
print(f"\n== The noise model, probes 2,000-4,600 (n {len(s)}), maximum restricted likelihood")
for label, y, cols in (("about the trend alone", k, []), ("about the trend and u (B free)", k, [u]),
                       ("about the trend, B fixed at 3.0", k - COEF * u, [])):
    c = profiled_scale(s, y, cols, GRID)
    X = np.column_stack([trend_cols(s, c), *cols]) if cols else trend_cols(s, c)
    best = fit(s, y, X)
    sa, sn, T = (math.exp(v) for v in best.x[:3])
    _, beta = reml(best.x, s, y, X)
    extra = f", B (GLS) {beta[2]:.2f}" if cols else ""
    print(f"  {label}: c {c:.0f}; AR sd {sa:.4f}, nugget sd {sn:.4f}, T {T:.1f}{extra}")
    prof = []
    for Tf in (1, 2, 3, 5, 8, 12, 16, 25, 35, 50, 70, 100, 200):
        bf = fit(s, y, X, fixed_T=Tf)
        prof.append(f"{Tf}: {best.fun - bf.fun:+.2f} (AR sd {math.exp(bf.x[0]):.4f})")
    print("    profile over T (log-likelihood minus the best): " + "; ".join(prof))
    if label.endswith("3.0"):
        for Ts in (100, 200, 400, 800):
            bs = fit(s, y, X, slow_T=Ts, start=(math.log(sa), math.log(sn + 1e-3), math.log(T), -4.0))
            ss = math.exp(bs.x[3])
            # the largest slow sd within 2 log-likelihood units: scan the slow sd with the rest refitted
            bound = 0.0
            for ssd in np.linspace(0.002, 0.040, 39):
                def g(p, ssd=ssd, Ts=Ts):
                    try:
                        return reml([p[0], p[1], p[2], math.log(ssd)], s, y, X, Ts)[0]
                    except np.linalg.LinAlgError:
                        return 1e9
                r2 = optimize.minimize(g, bs.x[:3], method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-5})
                if r2.fun - bs.fun <= 2.0:
                    bound = ssd
            print(f"    plus a slow AR(1) of T {Ts}: its sd {ss:.4f}, gain {best.fun - bs.fun:+.2f} log-likelihood; "
                  f"fast AR sd {math.exp(bs.x[0]):.4f}, T {math.exp(bs.x[2]):.1f}; largest slow sd within 2 units "
                  f"{bound:.3f}")

# ---------------------------------------------------------------- residuals 100 steps apart
s100, k100 = probe_series(2000, 4600)
on = (s100 % 100) == 0
s100, k100 = s100[on], k100[on]
u100 = np.array([u_at(SQ, p) for p in s100])
for label, y in (("trend alone", k100), ("trend and 3.0 u", k100 - COEF * u100)):
    c = profiled_scale(s100, y, [], GRID)
    _, _, r, _ = ols(trend_cols(s100, c), y)
    d = np.diff(r)
    print(f"\n  probes at multiples of 100 (n {len(r)}), residual about the {label}: sd {r.std(ddof=2):.4f}, "
          f"lag-100 r {np.corrcoef(r[:-1], r[1:])[0, 1]:+.2f}, sd of 100-step differences {d.std(ddof=1):.4f} "
          f"({d.std(ddof=1) / math.sqrt(2):.4f} a probe)")
