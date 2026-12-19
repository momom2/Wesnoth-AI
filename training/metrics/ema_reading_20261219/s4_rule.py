"""The rule (the draft's "The statistic", "Independence", "One d's standard
deviation", "N", "The decision rule", and the Facts' "noise model" and
"line" arithmetic): the model's figures for d, and by simulation the
registered rule's false-proposal rate under the null and its power, for
each form of the control variate's centre, in each scenario; the line that
holds a false proposal over both decays to 2.5%; and whether the control
variate removes the benefit when the benefit itself follows u.

The registered rule (R): d_adj,P = d_P - 3.0 (u_P - u-bar_P), u-bar_P the
average's own weighted mean of u over its iterates (ema_common.u_bar_own),
the mean of d_adj over 16 counted rows above LINE = 2.35 standard errors
(sd/sqrt(16), times sqrt((1 + rho)/(1 - rho)) when the rows' lag-1
autocorrelation rho exceeds 0.5).

The simulation: the per-step update_norm^2 is drawn from steps 2,001-4,600
by a circular block bootstrap (blocks of 200 steps); the iterate's KL on
the probe's games moves as x_t = B (u_t - mean) + e_t, u_t the mean
update_norm^2 of steps t-19..t, B = 3.0, and e a nugget plus an AR(1)
fitted to the probes' residual about the trend and u (REML-like, as the
reviews' grid). Under the null the KL is linear in the weights, so an
average's reading is the average of the iterates' readings, through
weight_ema.py's schedule at warm-up 2 (ema_common.ema_weights), started at
S = 5,000: d_P = x_P - sum_s w_s x_s at the counted rows (16 per decay).
A benefit is added to every d_P (a constant delta unless a shape is named).
Reads probe_rows.csv and step_rows.csv."""
import math

import numpy as np
from scipy import stats
from scipy.signal import lfilter

from ema_common import (CV_COEF, LINE, PROBE_END, PROBE_END_DRAFT, T15, U_WINDOW, counted_rows, ema_weights,
                        fit_noise_grid, kl_trends, probes, schedule_facts, steps, window_mean)

t15 = float(stats.t.ppf(0.975, 15))
t14 = float(stats.t.ppf(0.975, 14))
print(f"== The lines: t with 15 degrees of freedom, one-sided 2.5%: {t15:.4f} (ema_common's constant {T15:.4f}); "
      f"14 degrees: {t14:.4f}; the registered line {LINE} is t15's one-sided {100 * (1 - stats.t.cdf(LINE, 15)):.2f}% point")
print(f"   lag-1 autocorrelation's standard error at 16 rows under independence: 1/sqrt(16) = {1 / 4:.2f}, two of them {2 / 4:.2f}")

# ---------------------------------------------------------------- the model's exact figures (as ema_model.py)
S_ALL = steps()
U2 = S_ALL["update_norm"] ** 2
sel = [r for r in probes(PROBE_END_DRAFT) if r["step"] >= 2000]
ps = np.array([r["step"] for r in sel], float)
pk = np.array([r["teacher_kl"] for r in sel])
T_PROFILE = [5, 12, 16, 30, 50]
best, prof = fit_noise_grid(ps, pk, (1000, 1300, 1436, 1700, 2200), T_PROFILE)


def kernel_apply(v, T):
    rho = math.exp(-1.0 / T)
    f = lfilter([1.0], [1.0, -rho], v)
    b = lfilter([1.0], [1.0, -rho], v[::-1])[::-1]
    return f + b - v


def coef(decay, S0, P, end):
    """d_P's coefficients on the step grid S0..end (raw minus the average)."""
    c = np.zeros(end - S0 + 1)
    c[: P - S0 + 1] = -ema_weights(decay, P - S0)
    c[P - S0] += 1.0
    return c


def avg_coef(decay, S0, P, end):
    c = np.zeros(end - S0 + 1)
    c[: P - S0 + 1] = ema_weights(decay, P - S0)
    return c


def cov(a, b, vn, vm, T):
    return vm * float(a @ kernel_apply(b, T)) + vn * float(a @ b)


print("\n== The trend-only noise model's figures for d (exact covariances, 16 counted rows a decay)")
for S0 in (4750, 5000):
    for T in T_PROFILE:
        _, vn, vm, c, _ = prof[T]
        line = [f"S {S0}, T {T} (nugget sd {math.sqrt(vn):.4f}, AR sd {math.sqrt(vm):.4f}):"]
        for decay in (0.99, 0.998):
            rows = counted_rows(decay, S0)
            cs = [coef(decay, S0, P, 9000) for P in rows]
            C = np.array([[cov(a, b, vn, vm, T) for b in cs] for a in cs])
            n = len(rows)
            true_se = math.sqrt(C.sum()) / n
            naive = math.sqrt((np.trace(C) - C.sum() / n) / (n - 1) / n)
            r1 = np.mean([C[i, i + 1] / math.sqrt(C[i, i] * C[i + 1, i + 1]) for i in range(n - 1)])
            kept = [cov(w, w, vn, vm, T) / (vn + vm) for w in (avg_coef(decay, S0, P, 9000) for P in rows)]
            line.append(f"{decay}: sd(d) {math.sqrt(np.mean(np.diag(C))):.4f}, corr 200 apart {r1:+.3f}, true se "
                        f"{true_se:.4f} vs E naive {naive:.4f}, kept {np.mean(kept) * 100:.1f}% (first row {kept[0] * 100:.1f}%)")
        common = [P for P in counted_rows(0.99, S0) if P in counted_rows(0.998, S0)]
        rr = []
        for P in common:
            a, b = coef(0.99, S0, P, 9000), coef(0.998, S0, P, 9000)
            rr.append(cov(a, b, vn, vm, T) / math.sqrt(cov(a, a, vn, vm, T) * cov(b, b, vn, vm, T)))
        dd = avg_coef(0.998, S0, 7000, 9000) - avg_coef(0.99, S0, 7000, 9000)
        line.append(f"corr(d_0.99, d_0.998) {np.mean(rr):.2f}; sd(average 0.998 - average 0.99) at 7,000 "
                    f"{math.sqrt(cov(dd, dd, vn, vm, T)):.4f}")
        print("  " + "\n    ".join(line))
for sd_raw in (0.0482, 0.0496):
    a = coef(0.99, 5000, 6000, 9000)
    print(f"  the best model's T (12) scaled to a raw sd {sd_raw} (the trend-only scatter since 3,000): sd(d) at 0.99 "
          f"{math.sqrt(cov(a, a, 0.0, sd_raw ** 2, 12)):.4f}")

# ---------------------------------------------------------------- the joint model of u and the noise
sel39 = [r for r in probes(PROBE_END) if r["step"] >= 2000]
s39 = np.array([r["step"] for r in sel39], float)
k39 = np.array([r["teacher_kl"] for r in sel39])
u39 = np.array([window_mean(U2, int(p)) for p in s39])
bu, profu = fit_noise_grid(s39, k39, (1000, 1300, 1436, 1700, 2200), [1, 2, 3, 5, 8, 12, 16, 25, 50], (u39,),
                           tot_grid=np.linspace(0.0002, 0.0020, 37))
ll_u, VN, VM, TE, CE, beta_u = bu
print(f"\n== The noise left after u (probes 2,000-4,600, n {len(s39)}; trend + u, nugget + AR(1), total variance "
      f"0.0002-0.0020 in 37): best T {TE}, nugget sd {math.sqrt(VN):.4f}, AR sd {math.sqrt(VM):.4f}, c {CE}, "
      f"u's coefficient (GLS) {beta_u[2]:.2f}")
print("   profile (T: loglik - best, nugget sd, AR sd): " + "; ".join(
    f"{t}: {profu[t][0] - ll_u:+.2f}, {math.sqrt(profu[t][1]):.4f}, {math.sqrt(profu[t][2]):.4f}" for t in sorted(profu)))

SRC = U2[2000:4600]           # steps 2,001-4,600
MU = float(SRC.mean())
S0 = 5000
END = 9000
ROWS = {d: counted_rows(d, S0) for d in (0.99, 0.998)}
FIRST = S0 - U_WINDOW + 1     # u's steps simulated from S0 - 19 (u_t needs steps t-19..t from t = S0)
NSTEP = END - FIRST + 1
W = {d: np.array([coef(d, S0, P, END) for P in ROWS[d]]) for d in ROWS}   # (16, END - S0 + 1)
WAVG = {d: np.array([avg_coef(d, S0, P, END) for P in ROWS[d]]) for d in ROWS}
AGE = {d: float(np.mean([schedule_facts(d, P - S0)[0] for P in ROWS[d]])) for d in ROWS}
print(f"   the bootstrap's source: steps 2,001-4,600, mean update_norm^2 {MU:.5f}; rows at S {S0}: "
      f"0.99 {ROWS[0.99][0]}-{ROWS[0.99][-1]}, 0.998 {ROWS[0.998][0]}-{ROWS[0.998][-1]}; the rows' mean age "
      f"{AGE[0.99]:.1f} and {AGE[0.998]:.1f}")


def ar1(rng, n, length, vm_, te_):
    rho = math.exp(-1.0 / te_)
    burn = int(10 * te_) + 10
    z = rng.standard_normal((n, length + burn))
    return lfilter([math.sqrt(vm_ * (1 - rho * rho))], [1.0, -rho], z, axis=1)[:, burn:]


def simulate(n, rng, B=CV_COEF, drift=0.0, shift=0.0, lag_trend=None, block=200, noise=None, slow=None):
    """(d, u_P, u-bar over the span, u-bar_P the average's own mean of u) per decay, for n simulated runs;
    noise = (nugget variance, AR variance, T) overrides the fit; slow = (T, sd) adds a slow AR(1)."""
    vn_, vm_, te_ = (VN, VM, TE) if noise is None else noise
    nb = math.ceil(NSTEP / block)
    starts = rng.integers(0, len(SRC), (n, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % len(SRC)
    u = SRC[idx.reshape(n, nb * block)[:, :NSTEP]]
    t = np.arange(FIRST, END + 1)
    u = u + drift * (t - 3300.5) + shift
    cs = np.cumsum(np.concatenate([np.zeros((n, 1)), u], axis=1), axis=1)
    u20 = (cs[:, U_WINDOW:] - cs[:, :-U_WINDOW]) / U_WINDOW          # u_t for t = S0..END
    length = END - S0 + 1
    e = ar1(rng, n, length, vm_, te_) + math.sqrt(vn_) * rng.standard_normal((n, length))
    if slow is not None:
        e += ar1(rng, n, length, slow[1] ** 2, slow[0])
    x = B * (u20 - MU) + e
    if lag_trend is not None:
        x = x + lag_trend
    out = {}
    for d in ROWS:
        dd = x @ W[d].T
        cols = [P - S0 for P in ROWS[d]]
        uP = u20[:, cols]
        lo, hi = ROWS[d][0] - U_WINDOW + 1, ROWS[d][-1]
        ubar = u[:, lo - FIRST: hi - FIRST + 1].mean(axis=1)
        out[d] = (dd, uP, ubar, u20 @ WAVG[d].T)
    return out, x


def centred(d, uP, centre):
    """d_adj = d - 3.0 (u_P - centre), its mean and sd/sqrt(n)."""
    adj = d - CV_COEF * (uP - centre)
    return adj, adj.mean(1), adj.std(1, ddof=1) / math.sqrt(adj.shape[1])


def rho_rule(adj):
    """The rows' lag-1 autocorrelation and the registered inflation of the standard error."""
    a = adj - adj.mean(1, keepdims=True)
    rho = (a[:, 1:] * a[:, :-1]).sum(1) / (a * a).sum(1)
    return rho, np.where(rho > 0.5, np.sqrt((1 + rho) / np.maximum(1 - rho, 1e-9)), 1.0)


REG = "R registered: F6 + rho-hat, line 2.35"


def forms(dd, uP, ubar, ema_u, benefit, u_now):
    """{form: (fires, estimate, reported standard error)} with the benefit (n x 16) added to d."""
    n = dd.shape[1]
    d = dd + benefit
    res = {}
    res["F0 plain mean"] = (d.mean(1), d.std(1, ddof=1) / math.sqrt(n), t15)
    adj1, est1, se1 = centred(d, uP, ubar[:, None])
    res["F1 u-bar over the span's steps"] = (est1, se1, t15)
    res["F1 + the rho-hat rule"] = (est1, se1 * rho_rule(adj1)[1], t15)
    adj2, est2, se2 = centred(d, uP, uP.mean(1, keepdims=True))
    res["F2 u-bar the rows' own mean, se of d_adj"] = (est2, se2, t15)
    xc = uP - uP.mean(1, keepdims=True)
    sxx = (xc * xc).sum(1)
    b = (xc * (d - d.mean(1, keepdims=True))).sum(1) / sxx
    s2 = ((d - d.mean(1, keepdims=True) - b[:, None] * xc) ** 2).sum(1) / (n - 2)
    res["F3 regression, intercept at the rows' mean u"] = (d.mean(1), np.sqrt(s2 / n), t14)
    gap = uP.mean(1) - ubar
    res["F4 regression, intercept at the span's u-bar"] = (d.mean(1) - b * gap, np.sqrt(s2 * (1 / n + gap ** 2 / sxx)), t14)
    _, est5, se5 = centred(d, uP, u_now)
    res["F5 u-bar a constant fixed now"] = (est5, se5, t15)
    adj6, est6, se6 = centred(d, uP, ema_u)
    res["F6 u-bar_P the average's own mean of u"] = (est6, se6, t15)
    res[REG] = (est6, se6 * rho_rule(adj6)[1], LINE)
    return {k: (est > crit * se, est, se) for k, (est, se, crit) in res.items()}


def gather(n, seed, batch=1000, **kw):
    rng = np.random.default_rng(seed)
    parts, x = [], None
    for _ in range(n // batch):
        sims_b, x_b = simulate(batch, rng, **kw)
        x = x_b if x is None else x
        parts.append(sims_b)
    return {d: tuple(np.concatenate([p[d][i] for p in parts]) for i in range(4)) for d in ROWS}, x


def table(label, sims, shape=None):
    """Per form: false-firing at 0, power at 0.01/0.02/0.03, bias, sd of the estimate, mean reported se."""
    rows = {}
    for delta in (0.0, 0.01, 0.02, 0.03):
        per = {}
        for d in ROWS:
            dd, uP, ubar, ema_u = sims[d]
            ben = np.full_like(dd, delta) if shape is None or delta == 0.0 else shape(sims[d], delta)
            per[d] = (forms(dd, uP, ubar, ema_u, ben, MU), ben.mean(1))
        for name in per[0.99][0]:
            (f1, e1, s1), m1 = per[0.99][0][name], per[0.99][1]
            (f2, e2, s2), m2 = per[0.998][0][name], per[0.998][1]
            rows.setdefault(name, {})[delta] = (f1.mean(), f2.mean(), (f1 | f2).mean(), np.mean(e1 - m1), e1.std(),
                                                s1.mean(), np.mean(e2 - m2), e2.std(), s2.mean(),
                                                np.corrcoef(e1, e2)[0, 1])
    print(f"\n-- {label} ({len(sims[0.99][0])} runs)")
    print(f"   {'form':44s} {'fires at 0: 0.99, 0.998, either':32s} {'power at 0.01, 0.02, 0.03 (0.99 | 0.998 | either at 0.02)':58s} "
          f"{'0.99: bias, sd of est, mean se':31s} {'0.998: the same':24s} corr")
    for name, r in rows.items():
        f0 = r[0.0]
        print(f"   {name:44s} {f0[0]:.3f}, {f0[1]:.3f}, {f0[2]:.3f}{'':13s} "
              f"{r[0.01][0]:.3f}, {r[0.02][0]:.3f}, {r[0.03][0]:.3f} | {r[0.01][1]:.3f}, {r[0.02][1]:.3f}, "
              f"{r[0.03][1]:.3f} | {r[0.02][2]:.3f}{'':8s} {f0[3]:+.5f} {f0[4]:.5f} {f0[5]:.5f}{'':6s} "
              f"{f0[6]:+.5f} {f0[7]:.5f} {f0[8]:.5f}  {f0[9]:.2f}")
    return rows


def diagnostics(sims, x):
    xs = x[:, ::200].ravel()
    lag = [np.corrcoef(x[:, :-h].ravel(), x[:, h:].ravel())[0, 1] for h in (1, 12, 100)]
    print(f"   the simulated iterate's KL: sd {xs.std():.4f}; autocorrelation at 1, 12, 100 steps "
          f"{lag[0]:.3f}, {lag[1]:.3f}, {lag[2]:.3f}")
    for d in ROWS:
        dd, uP, ubar, ema_u = sims[d]
        adj1 = dd - CV_COEF * (uP - ubar[:, None])
        adj6 = dd - CV_COEF * (uP - ema_u)
        rho6, _ = rho_rule(adj6)

        def r200(a):
            return np.corrcoef(a[:, :-1].ravel(), a[:, 1:].ravel())[0, 1]
        print(f"   {d}: per-row sd(d) {dd.std():.4f}, sd(d_adj) F1 {adj1.std():.4f}, R {adj6.std():.4f}; rows 200 apart: "
              f"corr of d {r200(dd):+.3f}, of d_adj F1 {r200(adj1):+.3f}, R {r200(adj6):+.3f}; R's rho-hat above 0.5 "
              f"in {100 * np.mean(rho6 > 0.5):.1f}% of runs; mean u_P - u-bar (F1) {(uP.mean(1) - ubar).mean():+.5f}, "
              f"sd {(uP.mean(1) - ubar).std():.5f}")
    d1, d2 = sims[0.99][0], sims[0.998][0]
    com = [i for i, P in enumerate(ROWS[0.99]) if P in ROWS[0.998]]
    com2 = [ROWS[0.998].index(ROWS[0.99][i]) for i in com]
    print(f"   corr(d_0.99, d_0.998) at the same step {np.corrcoef(d1[:, com].ravel(), d2[:, com2].ravel())[0, 1]:.2f}")


def run(label, n, seed, diag=False, **kw):
    sims, x = gather(n, seed, **kw)
    if diag:
        print(f"\n-- {label}: diagnostics")
        diagnostics(sims, x)
    return sims, table(label, sims)


print(f"\n== The rule by simulation: S 5,000, N 16 a decay; the line t15 ({t15:.4f}; t14 for the regressions), "
      f"and {LINE} for R")
TR = kl_trends()
lag_hi = TR[(2000, True)]
lag_lo = TR[(3000, False)]


def trend_path(c, beta):
    return (beta[0] + beta[1] * np.exp(-(np.arange(S0, END + 1) - 4000.0) / c))[None, :]


base_sims, base = run("base: B 3.0, no drift", 8000, 1, diag=True)
drift_sims, _ = run("u rises by 2.3e-6 a step (the slope over 2,001-4,600)", 3000, 3, drift=2.3e-6)
run("u falls by 2e-6 a step from the source's centre (F5's u-bar stays 0.0517)", 3000, 2, drift=-2e-6)
run(f"u's level at 4,501-4,600's ({U2[4500:4600].mean():.4f}) from now on", 3000, 4,
    shift=float(U2[4500:4600].mean()) - MU)
run("the true tie B 2.2 (the steps' own games), the coefficient still 3.0", 3000, 5, B=2.2)
run("the true tie B 3.8, the coefficient still 3.0", 3000, 6, B=3.8)
run("the true tie B 3.8 and u rising 2.3e-6 a step (R's bias from a wrong coefficient)", 3000, 11, B=3.8, drift=2.3e-6)
_, vn16, vm16, _, _ = profu[16]
run(f"the noise left after u at T 16 (its profile: nugget sd {math.sqrt(vn16):.4f}, AR sd {math.sqrt(vm16):.4f})",
    3000, 9, noise=(vn16, vm16, 16))
run("the noise left after u as a pure AR(1) of T 25, sd 0.0235", 3000, 10, noise=(0.0, 0.0235 ** 2, 25), diag=True)
run("a slow AR(1) of T 400, sd 0.020 beside the base (s1's 2-unit bound)", 3000, 12, slow=(400.0, 0.020), diag=True)
lag_sims, lag_rows = run(f"the lag of the trend net of 3.0 u, probes 2,000-4,600 (c {lag_hi[0]:.0f}), first order",
                         3000, 7, lag_trend=trend_path(*lag_hi))
run(f"the lag of the trend alone, probes 3,000-4,600 (c {lag_lo[0]:.0f}), first order", 3000, 13,
    lag_trend=trend_path(*lag_lo))

print("\n== The benefit tied to u: power of R and F1 (0.99 / 0.998 / either) and the bias against the rows' mean benefit")
SHAPES = {
    "A2 the curvature reading: delta x u-bar_P / mean u": lambda z, dl: dl * z[3] / MU,
    "A3 delta x u_P / mean u": lambda z, dl: dl * z[1] / MU,
    "A4 an extreme: delta + 3.0 (u_P - mean u)": lambda z, dl: dl + CV_COEF * (z[1] - MU),
}
for label, sims in (("base", base_sims), ("with the lag of the trend net of 3.0 u", lag_sims)):
    for shape, fn in SHAPES.items():
        out = []
        for dl in (0.01, 0.02, 0.03):
            per = {d: (forms(*sims[d], fn(sims[d], dl), MU), fn(sims[d], dl).mean(1)) for d in ROWS}
            cells = []
            for name in (REG, "F1 u-bar over the span's steps"):
                (f1, e1, _), m1 = per[0.99][0][name], per[0.99][1]
                (f2, e2, _), m2 = per[0.998][0][name], per[0.998][1]
                cells.append(f"{name[:2].strip()} {f1.mean():.2f}/{f2.mean():.2f}/{(f1 | f2).mean():.2f} "
                             f"(bias {np.mean(e1 - m1):+.4f}/{np.mean(e2 - m2):+.4f})")
            out.append(f"{dl}: " + ", ".join(cells))
        print(f"  {label}, {shape}:\n    " + "\n    ".join(out))

print("\n== The line that holds a false proposal over both decays to 2.5%: F1 and F6 (both with the rho-hat rule)")


def est_se(sims, centre_of):
    out = {}
    for d in ROWS:
        dd, uP, ubar, ema_u = sims[d]
        adj, est, se = centred(dd, uP, centre_of(ubar, ema_u))
        out[d] = (est, se * rho_rule(adj)[1])
    return out


for fname, centre_of in (("F1", lambda ub, eu: ub[:, None]), ("F6", lambda ub, eu: eu)):
    nul, dri, lag = est_se(base_sims, centre_of), est_se(drift_sims, centre_of), est_se(lag_sims, centre_of)
    for line in (t15, 2.25, 2.30, LINE, 2.40, 2.50):
        def fires(st, dl=0.0, line=line):
            f = [st[d][0] + dl > line * st[d][1] for d in ROWS]
            return f"{100 * f[0].mean():.1f}/{100 * f[1].mean():.1f}/either {100 * (f[0] | f[1]).mean():.1f}%"

        def power(st, dl, line=line):
            f = [st[d][0] + dl > line * st[d][1] for d in ROWS]
            return f"{f[0].mean():.2f}/{f[1].mean():.2f}/{(f[0] | f[1]).mean():.2f}"
        print(f"  {fname} line {line:.4f} (t15 one-sided {100 * (1 - stats.t.cdf(line, 15)):.2f}%): null {fires(nul)}; "
              f"u +2.3e-6 {fires(dri)}; power at 0.01/0.02/0.03 {power(nul, 0.01)}, {power(nul, 0.02)}, "
              f"{power(nul, 0.03)}; with the lag (net of u) at 0.02 {power(lag, 0.02)}, at 0.03 {power(lag, 0.03)}")

print("\n== R's line in nats and Elo, and the lag against R's standard error")
se_r = {d: base[REG][0.0][5 if d == 0.99 else 8] for d in ROWS}
sd_est = {d: base[REG][0.0][4 if d == 0.99 else 7] for d in ROWS}
se_f0 = {d: base["F0 plain mean"][0.0][5 if d == 0.99 else 8] for d in ROWS}
for d in ROWS:
    lag_mean = -lag_rows[REG][0.0][3 if d == 0.99 else 6]
    const = AGE[d] * 5e-5
    print(f"  {d}: R's estimate sd {sd_est[d]:.4f}, mean reported se {se_r[d]:.4f}; the line {LINE} x se = "
          f"{LINE * se_r[d]:.4f} nats = {755 * LINE * se_r[d]:.1f} Elo at 755 a nat; the lag (trend net of u) "
          f"{lag_mean:.4f} = {lag_mean / se_r[d]:.2f} se; a constant 5e-5 ({const:.4f}) = {const / se_r[d]:.2f} se "
          f"(the plain mean's se {se_f0[d]:.4f}: {const / se_f0[d]:.2f})")
