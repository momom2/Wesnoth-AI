"""The KL's present slope and each average's lag at the counted rows, what
an average keeps of the probe's noise, and the expected size (the draft's
"Lag", "Why these thresholds", "What an average keeps", "So", "Where the
averages' probes fall"). Reads probe_rows.csv and step_rows.csv; the
averages' schedule is wesnoth_ai/weight_ema.py's at warm-up 2 (ema_common)."""
import math

import numpy as np
from scipy.signal import lfilter

from ema_common import (CV_COEF, PROBE_END, PROBE_END_DRAFT, counted_rows, ema_weights, kl_trends, probes,
                        schedule_facts, steps, u_windows)

TRENDS = {last: kl_trends(last) for last in (PROBE_END_DRAFT, PROBE_END)}
CONST = 5e-5   # the draft's "constant slope" case, nats a step


def name(key):
    return f"{'net of 3.0 u' if key[1] else 'trend alone'}, probes {key[0]}"


def slope(c, beta, t):
    """The trend's slope, nats a step (negative while the KL falls)."""
    return -beta[1] / c * math.exp(-(t - 4000) / c)


print("== The probes' exponential trends, a + b exp(-(s - 4000)/c), c over 300..20000 (400 values), as ema_noise.py;")
print("   fitted to teacher_kl alone, or to teacher_kl - 3.0 u_P (the KL's path net of the update sizes)")
for last, fits in TRENDS.items():
    for key, (c, beta) in fits.items():
        print(f"  {name(key)}-{last}: floor {beta[0]:.4f}, c {c:.0f}; slope at 4,550 {slope(c, beta, 4550):.2e}, "
              f"6,000 {slope(c, beta, 6000):.2e}, 8,000 {slope(c, beta, 8000):.2e} nats a step")

print("\n== The steps' own KL: decision-weighted means of 200-step windows from step 1 (150 rows or more)")
S = steps()
for last in (4592, 4600, 4605):
    kl, dec = S["teacher_kl"][:last], S["decisions"][:last].astype(float)
    means = []
    for a in range(1, last + 1, 200):
        m = slice(a - 1, min(a + 199, last))
        if m.stop - m.start >= 150:
            means.append((a + 100, float(np.average(kl[m], weights=dec[m]))))
    sel = [(x, y) for x, y in means if x - 100 >= means[-1][0] - 100 - 1000 + 200]
    b = np.polyfit([x for x, _ in sel], [y for _, y in sel], 1)[0]
    print(f"  log to {last}: the last five windows {[round(y, 4) for _, y in sel]}, slope {b:.2e} a step")

print("\n== The schedule at warm-up 2 (mean age in steps, effective iterates)")
for decay in (0.99, 0.998):
    print(f"  {decay}: " + "; ".join(f"{n}: {a:.1f}, {e:.1f}" for n in (99, 100, 200, 250, 280, 1000, 1050, 3200, 4000)
                                       for a, e in [schedule_facts(decay, n)]))
t = 0
while min(0.99, (1 + t) / (2 + t)) == min(0.998, (1 + t) / (2 + t)):
    t += 1
print(f"  the two decays' schedules first differ at update t = {t} (0 first), so they are one average for {t} updates")

print("\n== The counted rows (updates P - S >= 2/(1 - decay) at multiples of 200) and their mean ages")
for S0 in (5000, 4900, 4801, 4750, 4722):
    for decay in (0.99, 0.998):
        rows = counted_rows(decay, S0)
        ages = [schedule_facts(decay, p - S0)[0] for p in rows]
        print(f"  S {S0}, {decay}: rows {rows[0]} ({rows[0] - S0} updates) to {rows[-1]} (N = 16 at {rows[-1]}; "
              f"N = 10 at {rows[9]}), mean ages {ages[0]:.1f} to {ages[-1]:.1f} (mean {np.mean(ages):.1f})")
    shared = set(counted_rows(0.99, S0)) & set(counted_rows(0.998, S0))
    print(f"    rows shared by the two 16-row sets: {len(shared)}")


def lag_exact(decay, S0, P, c, beta):
    """The average's trend minus the raw's at P: sum_s w_s trend(s) - trend(P)."""
    w = ema_weights(decay, P - S0)
    tr = beta[0] + beta[1] * np.exp(-(np.arange(S0, P + 1) - 4000.0) / c)
    return float(w @ tr - tr[-1])


print("\n== The lag over the 16 counted rows (the average reads higher by it while the KL falls): per row and mean")
LAGS, CONST_LAG = {}, {}
for S0 in (5000, 4750):
    for decay in (0.99, 0.998):
        rows = counted_rows(decay, S0)
        ages = np.array([schedule_facts(decay, p - S0)[0] for p in rows])
        CONST_LAG[(S0, decay)] = float(ages.mean() * CONST)
        print(f"  S {S0}, {decay} (rows {rows[0]}-{rows[-1]}, mean age {ages.mean():.1f}):")
        for last, fits in TRENDS.items():
            for key, (c, beta) in fits.items():
                lag = np.array([lag_exact(decay, S0, p, c, beta) for p in rows])
                approx = np.mean([a * -slope(c, beta, p) for a, p in zip(ages, rows)])
                if last == PROBE_END:
                    LAGS.setdefault((S0, decay), []).append((float(lag.mean()), float(lag.min()), float(lag.max())))
                print(f"    {name(key)}-{last}: {lag.min():.4f} to {lag.max():.4f}, mean {lag.mean():.4f} "
                      f"(mean age x slope {approx:.4f})")
        print(f"    a constant 5e-5 a step: mean age x 5e-5 = {CONST_LAG[(S0, decay)]:.4f} (oldest row "
              f"{ages[-1] * CONST:.4f}); the ages' drift across the rows x 5e-5 = {(ages[-1] - ages[0]) * CONST:.4f}")
for (S0, decay), v in LAGS.items():
    print(f"  over the four trends to 4,600, S {S0}, {decay}: the mean lag {min(x[0] for x in v):.4f} to "
          f"{max(x[0] for x in v):.4f}; by row {min(x[1] for x in v):.4f} to {max(x[2] for x in v):.4f}")

print("\n== What an average keeps of an AR(1) noise of time constant T steps (variance kept / the raw's)")


def kept(decay, n, T):
    w = ema_weights(decay, n)
    rho = math.exp(-1.0 / T)
    f = lfilter([1.0], [1.0, -rho], w)
    b = lfilter([1.0], [1.0, -rho], w[::-1])[::-1]
    return float(w @ (f + b - w))


def kept_steady(decay, T):
    rho = math.exp(-1.0 / T)
    return (1 - decay) / (1 + decay) * (1 + decay * rho) / (1 - decay * rho)


for T in (5, 12, 16, 25, 50):
    print(f"  T {T}: 0.99 at 100 updates {kept(0.99, 100, T):.3f}, 200 {kept(0.99, 200, T):.3f}, "
          f"250 {kept(0.99, 250, T):.3f}, steady {kept_steady(0.99, T):.3f}; "
          f"0.998 at 1,000 {kept(0.998, 1000, T):.3f}, 1,050 {kept(0.998, 1050, T):.3f}, steady {kept_steady(0.998, T):.3f}")

print("\n== What an average keeps of the u-tied part, on the logged update sizes (steps 2,001-4,600):")
print("   u-bar_P (ema_common.u_bar_own's weights) against u_P, at every step P with a full window and history")
U2 = S["update_norm"] ** 2
U = u_windows(U2[:PROBE_END])
src = U[2019:PROBE_END]                  # u_s for s = 2,020 .. 4,600: windows inside steps 2,001-4,600
KEPT_U = {}
for decay, n in ((0.99, 200), (0.99, 1000), (0.998, 1000), (0.998, 1500)):
    w = ema_weights(decay, n)
    own = np.correlate(src, w, mode="valid")   # own[i] = sum_j w_j src[i + j]: the average over src[i .. i + n]
    cur = src[n:]
    KEPT_U[(decay, n)] = own.var() / cur.var()
    print(f"  {decay} after {n} updates (n {len(cur)}): keeps {100 * KEPT_U[(decay, n)]:.1f}% of u's variance; "
          f"sd of 3.0 x (u_P - u-bar_P) {CV_COEF * (cur - own).std():.4f} nats; corr(u_P, u-bar_P) "
          f"{np.corrcoef(cur, own)[0, 1]:+.2f}")

print("\n== The expected size at 0.99 under the second-order reading: (1 - kept) x the u-varying cost - the lag")
sel = [r for r in probes(PROBE_END_DRAFT) if r["step"] >= 2000]
up = U[np.array([r["step"] for r in sel]) - 1]
size = CV_COEF * (up.mean() - np.percentile(up, 10))
lag99 = [x[0] for x in LAGS[(5000, 0.99)]]
lag998 = [x[0] for x in LAGS[(5000, 0.998)]]
c99, c998 = CONST_LAG[(5000, 0.99)], CONST_LAG[(5000, 0.998)]
print(f"  the u-varying cost 3.0 x (mean u {up.mean():.4f} - 10th percentile {np.percentile(up, 10):.4f}) = {size:.4f} "
      f"(probes 2,000-4,519)")
for k in (0.05, 0.10, 0.123, 0.15):
    print(f"  kept {k:.3f}: lag {min(lag99):.4f} -> {(1 - k) * size - min(lag99):+.4f}; lag {max(lag99):.4f} -> "
          f"{(1 - k) * size - max(lag99):+.4f}; a constant 5e-5 (lag {c99:.4f}) -> {(1 - k) * size - c99:+.4f}")
gain = (KEPT_U[(0.99, 1000)] - KEPT_U[(0.998, 1000)]) * size
extra = (min(lag998) - max(lag99), max(lag998) - min(lag99))
print(f"  0.998 against 0.99: {100 * (KEPT_U[(0.99, 1000)] - KEPT_U[(0.998, 1000)]):.1f} points more of u's variance "
      f"removed = {gain:+.4f}; extra lag {extra[0]:.4f} to {extra[1]:.4f} on the trends, {c998 - c99:.4f} at a "
      f"constant 5e-5: the difference 0.998 - 0.99 {gain - extra[1]:+.4f} to {gain - extra[0]:+.4f} "
      f"(a constant 5e-5: {gain - (c998 - c99):+.4f})")
