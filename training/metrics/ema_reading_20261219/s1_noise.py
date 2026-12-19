"""The probe's noise (the draft's "Why", "Independence", "The expected size:
what an average keeps", and the Facts' "probe's scatter" and "noise
model"): the swings, the close pairs, the scatter about a local line, the
100-step differences, the noise model's time constant about the trend
alone and after 3.0 u, a slower part beside it, the probes at multiples of
100, and update_norm squared's autocorrelation. Reads probe_rows.csv and
step_rows.csv."""
import math
import statistics as st

import numpy as np

from ema_common import (C_GRID, CV_COEF, PROBE_END, PROBE_END_DRAFT, best_exp_fit, exp_design, fit_noise_grid,
                        kl_trends, probes, steps, u_windows)

P_ALL = probes(PROBE_END)
P_DRAFT = probes(PROBE_END_DRAFT)
KL = {r["step"]: r["teacher_kl"] for r in P_ALL}

print("== The swings named in the draft")
for a, b in ((4500, 4519), (4200, 4210), (4519, 4600)):
    print(f"  {a}: {KL[a]:.4f}, {b}: {KL[b]:.4f}, difference {KL[b] - KL[a]:+.4f}")

print("\n== Close pairs: consecutive probes fewer than 50 steps apart, the first at step 1,754 or later")
pairs = [(a["step"], b["step"], b["teacher_kl"] - a["teacher_kl"])
         for a, b in zip(P_ALL, P_ALL[1:]) if b["step"] - a["step"] < 50 and a["step"] >= 1754]
for a, b, d in pairs:
    print(f"  {a}->{b} ({b - a} steps): {d:+.4f}")
mags = sorted(abs(d) for _, _, d in pairs)
print(f"  n {len(pairs)}, rms {math.sqrt(sum(d * d for _, _, d in pairs) / len(pairs)):.4f}; "
      f"|difference| from {mags[0]:.4f} to {mags[-1]:.4f}, median {st.median(mags):.4f}, "
      f"{sum(m >= 0.03 for m in mags)} of {len(mags)} at 0.03 or more")


def loo(sel_lo, sel_hi, pool):
    """Leave-one-out residuals against a line over +-500 steps (the pool's probes)."""
    res = []
    for r in [x for x in pool if sel_lo <= x["step"] <= sel_hi]:
        nb = [x for x in pool if x is not r and abs(x["step"] - r["step"]) <= 500]
        xs = [x["step"] for x in nb]
        ys = [x["teacher_kl"] for x in nb]
        mx, my = st.mean(xs), st.mean(ys)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        res.append(r["teacher_kl"] - (my + b * (r["step"] - mx)))
    return len(res), st.stdev(res), st.pstdev(res), math.sqrt(sum(x * x for x in res) / len(res))


print("\n== Scatter about a local line, leave-one-out, line over +-500 steps")
print("   (the lines from every probe within 500 steps, or only from the selected span's probes)")
for lo, hi, last in ((3000, 4519, PROBE_END_DRAFT), (3000, 4500, PROBE_END_DRAFT), (3000, 4500, 4500),
                     (3000, 4600, PROBE_END)):
    pool = [x for x in P_ALL if x["step"] <= last]
    n, sd, psd, rms = loo(lo, hi, pool)
    n2, sd2, psd2, rms2 = loo(lo, hi, [x for x in pool if lo <= x["step"] <= hi])
    print(f"  probes {lo}-{hi}, data to {last}: n {n}; every probe: sd {sd:.4f} (ddof 1), {psd:.4f} (ddof 0), "
          f"rms {rms:.4f}; span's probes only: sd {sd2:.4f} (ddof 1), {psd2:.4f} (ddof 0), rms {rms2:.4f}")

print("\n== 100-step first differences of the probes at multiples of 100 since 3,000 (the others left out)")
for last, label in ((PROBE_END_DRAFT, "to 4,519"), (PROBE_END, "to 4,600")):
    pp = [x for x in P_ALL if x["step"] <= last and x["step"] % 100 == 0]
    d = [b["teacher_kl"] - a["teacher_kl"] for a, b in zip(pp, pp[1:])
         if a["step"] >= 3000 and b["step"] - a["step"] == 100]
    print(f"  {label}: n {len(d)}, sd {st.stdev(d):.4f} (ddof 1), {st.pstdev(d):.4f} (ddof 0); "
          f"per probe {st.stdev(d) / math.sqrt(2):.4f}; mean {st.mean(d):+.5f}")

# The fall at step 4,550 on the four exponential trends the lag is read on (s3_lag.py).
FALLS = [beta[1] / c * math.exp(-(4550 - 4000) / c) for c, beta in kl_trends(PROBE_END).values()]
print(f"\n== Progress equivalent: 0.03 to 0.13 nats at the trends' fall at step 4,550, "
      f"{min(FALLS):.2e} to {max(FALLS):.2e} nats a step (the four trends to {PROBE_END}, as s3_lag.py)")
print(f"  0.03 / {max(FALLS):.2e} = {0.03 / max(FALLS):.0f} steps; "
      f"0.13 / {min(FALLS):.2e} = {0.13 / min(FALLS):.0f} steps")

print("\n== The noise model: nugget + AR(1) about an exponential trend, REML-like Gaussian likelihood")
print("   (the reviews' grid: c in 1000, 1300, 1436, 1700, 2200; total variance 0.0010-0.0040 in 31; AR share in 21)")
T_GRID = [1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40, 50, 70, 100, 150, 250]
for last in (PROBE_END_DRAFT, PROBE_END):
    sel = [x for x in P_ALL if 2000 <= x["step"] <= last]
    s = np.array([x["step"] for x in sel], float)
    k = np.array([x["teacher_kl"] for x in sel])
    best, prof = fit_noise_grid(s, k, (1000, 1300, 1436, 1700, 2200), T_GRID)
    ll, vn, vm, T, c, beta = best
    print(f"  probes 2,000 to {last} (n {len(s)}): best T {T}, nugget sd {math.sqrt(vn):.4f}, AR sd {math.sqrt(vm):.4f}, "
          f"c {c}, floor {beta[0]:.4f}")
    within1 = [t for t in T_GRID if prof[t][0] - ll >= -1.0]
    beyond2 = [t for t in T_GRID if prof[t][0] - ll < -2.0]
    print("    profile (T: loglik - best, nugget sd, AR sd): " + "; ".join(
        f"{t}: {prof[t][0] - ll:+.3f}, {math.sqrt(prof[t][1]):.4f}, {math.sqrt(prof[t][2]):.4f}" for t in T_GRID))
    print(f"    within one unit: T in {within1}; more than two units worse: T in {beyond2}")

print("\n== update_norm squared's autocorrelation, steps 2,001 to 4,600 and 2,001 to the draft's 4,592")
S = steps()
u2 = S["update_norm"] ** 2
for hi in (4600, 4592):
    x = u2[2000:hi] - u2[2000:hi].mean()
    print(f"  to {hi}: " + ", ".join(f"lag {g} {np.corrcoef(x[:-g], x[g:])[0, 1]:+.3f}" for g in (1, 2, 5, 10, 20, 50, 100)))

print("\n== The noise left after 3.0 u: teacher_kl - 3.0 u_P about its exponential trend, probes 2,000-4,600")
U = u_windows(u2[:PROBE_END])
sel = [x for x in P_ALL if x["step"] >= 2000]
s39 = np.array([x["step"] for x in sel], float)
y39 = np.array([x["teacher_kl"] for x in sel]) - CV_COEF * U[s39.astype(int) - 1]
_, c39, _, _, _ = best_exp_fit(s39, y39, C_GRID)
T_AFTER = [1, 2, 3, 5, 8, 12, 16, 25, 35, 50, 70, 100, 200]
best_u, prof_u = fit_noise_grid(s39, y39, (c39,), T_AFTER, tot_grid=np.linspace(0.0002, 0.0020, 37))
ll_u, vn_u, vm_u, T_u, _, _ = best_u
print(f"  n {len(s39)}, c {c39:.0f} (least squares); best T {T_u}, nugget sd {math.sqrt(vn_u):.4f}, AR sd {math.sqrt(vm_u):.4f}, "
      f"total sd {math.sqrt(vn_u + vm_u):.4f}")
print("    profile (T: loglik - best, nugget sd, AR sd): " + "; ".join(
    f"{t}: {prof_u[t][0] - ll_u:+.2f}, {math.sqrt(prof_u[t][1]):.4f}, {math.sqrt(prof_u[t][2]):.4f}" for t in T_AFTER))
print(f"    every T from 1 to 200 within {max(ll_u - prof_u[t][0] for t in T_AFTER):.2f} log-likelihood units of the best")


def loglik_cov(y, X, C):
    """The REML-like Gaussian log-likelihood of y about X beta under covariance C (as ema_common.reml_loglik)."""
    Ci = np.linalg.inv(C)
    A = X.T @ Ci @ X
    r = y - X @ np.linalg.solve(A, X.T @ Ci @ y)
    return -0.5 * (np.linalg.slogdet(C)[1] + r @ Ci @ r + np.linalg.slogdet(A)[1])


print("\n== A slower part beside it: a fast AR(1) (T 1 to 12, its variance on a grid) plus a slow AR(1) of T_s steps")
H = np.abs(s39[:, None] - s39[None, :])
X39 = exp_design(s39, c39)
FAST_T = (1, 2, 3, 5, 8, 12)
FAST_V = np.linspace(0.00005, 0.0010, 39)
SLOW_SD = np.round(np.arange(0.0, 0.0401, 0.002), 3)
for Ts in (100, 200, 400, 800):
    slow_k = np.exp(-H / Ts)
    fast_k = {T: np.exp(-H / T) for T in FAST_T}
    prof_s = []
    for ssd in SLOW_SD:
        prof_s.append(max(loglik_cov(y39, X39, v * fast_k[T] + ssd ** 2 * slow_k + 1e-9 * np.eye(len(s39)))
                          for T in FAST_T for v in FAST_V))
    prof_s = np.array(prof_s)
    i = int(np.argmax(prof_s))
    within2 = SLOW_SD[prof_s >= prof_s.max() - 2.0]
    print(f"  T_s {Ts}: best slow sd {SLOW_SD[i]:.3f} (gain over none {prof_s[i] - prof_s[0]:+.2f}); the largest within "
          f"2 units {within2.max():.3f}")

print("\n== The probes at multiples of 100, 2,000-4,600: residuals about the trend (c by least squares on them)")
on = (s39 % 100) == 0
s27, k27 = s39[on], np.array([x["teacher_kl"] for x in sel])[on]
for label, y in (("the trend alone", k27), ("the trend and 3.0 u", k27 - CV_COEF * U[s27.astype(int) - 1])):
    _, c27, _, r, _ = best_exp_fit(s27, y, C_GRID)
    d = np.diff(r)
    print(f"  {label} (n {len(r)}, c {c27:.0f}): residual sd {r.std(ddof=2):.4f} (ddof 2), lag-100 r "
          f"{np.corrcoef(r[:-1], r[1:])[0, 1]:+.2f}, sd of 100-step differences {d.std(ddof=1):.4f} "
          f"({d.std(ddof=1) / math.sqrt(2):.4f} a probe)")

print("\n== The probe's own seconds")
secs4519 = [x["seconds"] for x in P_DRAFT if x["step"] >= 3000]
print(f"  3,000 to 4,519 (n {len(secs4519)}): median {st.median(secs4519):.1f}")
secs = [x["seconds"] for x in P_ALL if x["step"] >= 3000]
before = [x for x in P_ALL if x["step"] < 4600][-12:]
print(f"  since 3,000 (n {len(secs)}): median {st.median(secs):.1f}, min {min(secs):.1f}, max {max(secs):.1f}")
print(f"  the twelve before 4,600 (steps {before[0]['step']} to {before[-1]['step']}): "
      f"{min(x['seconds'] for x in before):.1f} to {max(x['seconds'] for x in before):.1f}; at 4,600 {P_ALL[-1]['seconds']:.1f}")
gap = [x["teacher_kl"] - x["policy_ce"] for x in P_ALL]
print(f"  teacher_kl - policy_ce over the {len(gap)} probes: {min(gap):.7f} to {max(gap):.7f}")
