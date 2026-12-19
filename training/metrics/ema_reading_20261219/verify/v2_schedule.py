"""v2: the averages' schedule (mean age, effective iterates, variance
kept), the counted rows by the stop's step S, and the lag of each decay
under the probe's exponential trend and under a drifting u."""
import math

import numpy as np

from vcommon import COEF, ols, probe_series, profiled_scale, schedule_weights, trend_cols, u_at, update_squares

DECAYS = (0.99, 0.998)
NEED = {0.99: 200, 0.998: 1000}           # rows count from updates >= 2/(1 - decay)


def ages(w):
    n = len(w) - 1
    return float(w @ np.arange(n, -1, -1)), float(1.0 / (w @ w))


def kept(w, T):
    """Variance an average with weights w keeps of an AR(1) of time constant T (unit variance)."""
    idx = np.arange(len(w))
    rho = math.exp(-1.0 / T)
    C = rho ** np.abs(idx[:, None] - idx[None, :])
    return float(w @ C @ w)


print("== The schedule (WeightEMA's recursion run on the iterates' weights, warm-up 2)")
for decay in DECAYS:
    first_diff = next(t for t in range(2000) if min(0.99, (1 + t) / (2 + t)) != min(0.998, (1 + t) / (2 + t)))
    line = []
    for n in (99, 100, 200, 250, 280, 1000, 1050, 3000, 4000):
        w = schedule_weights(decay, n)
        a, e = ages(w)
        line.append(f"{n}: age {a:.1f}, eff {e:.1f}")
    print(f"  {decay}: " + "; ".join(line))
print(f"  the decays' d_t first differ at t = {first_diff}")
print("\n== Variance an average keeps of an AR(1) noise (time constant T), after n updates")
for T in (5, 12, 25):
    parts = []
    for decay, ns in ((0.99, (100, 200, 250, 3000)), (0.998, (1000, 1050, 4000))):
        for n in ns:
            parts.append(f"{decay}@{n}: {100 * kept(schedule_weights(decay, n), T):.1f}%")
    print(f"  T {T}: " + ", ".join(parts))

# ---------------------------------------------------------------- the counted rows by S
print("\n== Counted rows (updates = P - S >= 2/(1 - decay); probes at multiples of 200 after S, and at S when S is one)")


def rows_for(S, decay):
    first = 200 * math.ceil(S / 200)
    probes = list(range(first, 12001, 200))
    counted = [p for p in probes if p - S >= NEED[decay]]
    return probes, counted


for S in (4722, 4740, 4750, 4801, 4850, 4900, 5000):
    out = []
    for decay in DECAYS:
        probes, counted = rows_for(S, decay)
        upto6 = [p for p in probes if p <= 6000]
        c6 = [p for p in counted if p <= 6000]
        out.append(f"{decay}: first counted {counted[0]} ({counted[0] - S} updates), 10th {counted[9]}, "
                   f"16th {counted[15]}; probes to 6,000 {len(upto6)}, counted {len(c6)}")
    both = sorted(set(rows_for(S, 0.99)[1][:16]) & set(rows_for(S, 0.998)[1][:16]))
    print(f"  S {S}: " + " | ".join(out) + f" | rows shared by the two 16-row sets {len(both)}")

# ---------------------------------------------------------------- the lag
SQ = update_squares(4624)
GRID = np.geomspace(300, 20000, 240)
trends = {}
for first in (2000, 3000):
    s, k = probe_series(first, 4600)
    u = np.array([u_at(SQ, p) for p in s])
    for label, y in (("trend alone", k), ("net of 3.0 u", k - COEF * u)):
        c = profiled_scale(s, y, [], GRID)
        beta, _, _, _ = ols(trend_cols(s, c), y)
        trends[(first, label)] = (beta[0], beta[1], c)

print("\n== The exponential trends (a + b exp(-(t - 4000)/c)) and their slopes, nats a step")
for key, (a, b, c) in trends.items():
    sl = [b / c * math.exp(-(t - 4000) / c) for t in (4550, 6000, 8000)]
    print(f"  probes from {key[0]}, {key[1]}: a {a:.4f}, b {b:.4f}, c {c:.0f}; slope at 4,550 {sl[0] * 1e5:.2f}e-5, "
          f"6,000 {sl[1] * 1e5:.2f}e-5, 8,000 {sl[2] * 1e5:.2f}e-5")

print("\n== The lag at the counted rows: (the average's reading) - (the raw's) under each trend, which makes d")
print("   negative when positive; and under the null, a drift of u adds 3.0 x drift x (P - the average's mean step)")
for S in (4722, 4801, 5000):
    for decay in DECAYS:
        rows = rows_for(S, decay)[1][:16]
        ws = [schedule_weights(decay, P - S) for P in rows]
        age = [ages(w)[0] for w in ws]
        parts = [f"ages {age[0]:.1f}-{age[-1]:.1f} (mean {np.mean(age):.1f})"]
        for key, (a, b, c) in trends.items():
            lag = []
            for P, w in zip(rows, ws):
                t = np.arange(S, P + 1)
                tau = a + b * np.exp(-(t - 4000.0) / c)
                lag.append(float(w @ tau) - tau[-1])
            parts.append(f"from {key[0]} {key[1]}: {min(lag):.4f} to {max(lag):.4f} (mean {np.mean(lag):.4f})")
        parts.append(f"constant 5e-5: mean {5e-5 * np.mean(age):.4f}")
        for drift in (2e-6, 2.3e-6):
            parts.append(f"u drift +{drift * 1e6:.1f}e-6: d moves by {COEF * drift * np.mean(age):+.4f}")
        print(f"  S {S}, {decay}, rows {rows[0]}-{rows[-1]}:\n    " + "\n    ".join(parts))
