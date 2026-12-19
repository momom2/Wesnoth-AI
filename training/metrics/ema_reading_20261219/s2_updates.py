"""The probe's tie to the update sizes (the draft's "The expected size: the
swings follow the step sizes", "Its size", "The map", and the Facts' "tie
to the update sizes"): the control variate's slope, t and partial r on the
probe and on the steps' own games, the out-of-sample check, the 4,600
prediction, the legs' predicted residuals, and the trend of update_norm.
Reads probe_rows.csv, step_rows.csv and run_facts.csv."""
import csv
import math

import numpy as np
from scipy import stats

from ema_common import HERE, LOG_END, PROBE_END, PROBE_END_DRAFT, best_exp_fit, exp_design, probes, steps, window_mean

S = steps()
U2 = S["update_norm"] ** 2
G2 = S["grad_norm"] ** 2
P_ALL = probes(PROBE_END)


def probe_arrays(first, last):
    sel = [r for r in P_ALL if first <= r["step"] <= last]
    return np.array([r["step"] for r in sel], float), np.array([r["teacher_kl"] for r in sel])


def u_at(s, win=20, series=U2):
    return np.array([window_mean(series, int(p), win) for p in s])


print("== The probe's residual about its exponential trend against u_P (the mean update_norm^2 of the steps P-w+1..P)")
print("   c of the trend fitted jointly over 400..6000 (281 values), as d15_check.py")
C_GRID = np.linspace(400, 6000, 281)
for last in (PROBE_END, PROBE_END_DRAFT):
    for first in (2000, 3000):
        s, k = probe_arrays(first, last)
        for win in (20, 10):
            u = u_at(s, win)
            sse, c, b, r, X = best_exp_fit(s, k, C_GRID, (u,))
            dof = len(s) - 4
            s2 = sse / dof
            se = math.sqrt(s2 * np.linalg.inv(X.T @ X)[2, 2])
            X0 = X[:, :2]
            r0 = k - X0 @ np.linalg.lstsq(X0, k, rcond=None)[0]
            ru = u - X0 @ np.linalg.lstsq(X0, u, rcond=None)[0]
            pr = float(np.corrcoef(r0, ru)[0, 1])
            sd0 = math.sqrt(float(r0 @ r0) / (len(s) - 3))
            print(f"  probes {first}-{last} (n {len(s)}), w {win}: slope {b[2]:.2f} +- {se:.2f} (t {b[2] / se:.1f}), "
                  f"partial r {pr:+.2f}, residual sd {sd0:.4f} -> {math.sqrt(s2):.4f} "
                  f"(variance carried {1 - s2 / sd0 ** 2:.2f}, partial r^2 {pr * pr:.2f}), c {c:.0f}")

print("\n== Robustness, probes 2,000-4,519 (n 38), c fixed (ema_shock.py)")
s, k = probe_arrays(2000, PROBE_END_DRAFT)
for win in (20, 10):
    u = u_at(s, win)
    g = u_at(s, win, G2)
    for c in (1300, 1700):
        tt = (s - 3500) / 1000
        for name, extra in (("trend alone", []), ("+ linear and quadratic time", [tt, tt ** 2])):
            X1 = exp_design(s, c, (*extra, u))
            b1 = np.linalg.lstsq(X1, k, rcond=None)[0]
            r1 = k - X1 @ b1
            s2 = float(r1 @ r1) / (len(k) - X1.shape[1])
            se = math.sqrt(s2 * np.linalg.inv(X1.T @ X1)[-1, -1])
            print(f"  w {win}, c {c}, {name}: slope {b1[-1]:.3f} (se {se:.3f}, t {b1[-1] / se:.1f})")
    X0 = exp_design(s, 1700)
    r0 = k - X0 @ np.linalg.lstsq(X0, k, rcond=None)[0]
    keep = s != 4519
    print(f"  w {win}, c 1700: Pearson {np.corrcoef(u, r0)[0, 1]:+.2f}, Spearman {stats.spearmanr(u, r0)[0]:+.2f}, "
          f"without 4,519 {np.corrcoef(u[keep], r0[keep])[0, 1]:+.2f}, grad_norm^2 in u's place "
          f"{np.corrcoef(g, r0)[0, 1]:+.2f}")

print("\n== Out of sample (ema_split.py): c 1700, fitted on the probes 2,000-3,400, predicting 3,500-4,519")
for win in (20, 10):
    u = u_at(s, win)
    X = exp_design(s, 1700, (u,))
    X0 = exp_design(s, 1700)
    tr, te = s < 3450, s >= 3450
    b = np.linalg.lstsq(X[tr], k[tr], rcond=None)[0]
    b0 = np.linalg.lstsq(X0[tr], k[tr], rcond=None)[0]
    print(f"  w {win}: {tr.sum()} fitted, slope {b[2]:.2f}; {te.sum()} predicted: rms {math.sqrt(np.mean((k[te] - X[te] @ b) ** 2)):.4f} "
          f"with u, {math.sqrt(np.mean((k[te] - X0[te] @ b0) ** 2)):.4f} with the trend alone")
    bf = np.linalg.lstsq(X, k, rcond=None)[0]
    u4600 = window_mean(U2, 4600, win)
    pred = bf[0] + bf[1] * math.exp(-600 / 1700) + bf[2] * u4600
    p4500 = bf[0] + bf[1] * math.exp(-500 / 1700) + bf[2] * window_mean(U2, 4500, win)
    p4519 = bf[0] + bf[1] * math.exp(-519 / 1700) + bf[2] * window_mean(U2, 4519, win)
    kl = {r["step"]: r["teacher_kl"] for r in P_ALL}
    print(f"      fitted on all 38 (slope {bf[2]:.3f}): u at 4,600 {u4600:.4f}, predicted 4,600 {pred:.4f} "
          f"(read {kl[4600]:.4f}, error {kl[4600] - pred:+.4f}); predicted 4,519 - 4,500 {p4519 - p4500:+.4f} "
          f"(read {kl[4519] - kl[4500]:+.4f})")

later = [r for r in probes(10 ** 9) if r["step"] == 4622]
if later:
    u20 = u_at(s, 20)
    bf = np.linalg.lstsq(exp_design(s, 1700, (u20,)), k, rcond=None)[0]
    u4622 = window_mean(U2, 4622, 20)
    pred = bf[0] + bf[1] * math.exp(-622 / 1700) + bf[2] * u4622
    print(f"  a probe the draft did not have, 4,622 (written {later[0]['time']}): the same fit (38 probes, w 20) predicts "
          f"{pred:.4f} from u {u4622:.4f}; it read {later[0]['teacher_kl']:.4f} (error {later[0]['teacher_kl'] - pred:+.4f}; "
          f"the trend alone {bf[0] + bf[1] * math.exp(-622 / 1700) + bf[2] * u20.mean():.4f})")

print("\n== The steps' own games: a step's KL (read before its own update) against u of the w steps before it")
KLs, DEC = S["teacher_kl"], S["decisions"].astype(float)


def own_games_session(last, win):
    """d15_check.py: steps 2,001..last, a centred 201-step decision-weighted
    running mean, weighted least squares, 50-step block bootstrap (seed 1)."""
    idx = np.arange(2000, last)
    res = np.empty(len(idx))
    for j, i in enumerate(idx):
        lo, hi = max(0, i - 100), min(last, i + 101)
        res[j] = KLs[i] - np.average(KLs[lo:hi], weights=DEC[lo:hi])
    u = np.array([window_mean(U2, i + 1, win, lag=1) for i in idx])
    w = DEC[idx]
    X = np.column_stack([np.ones(len(idx)), u])
    b = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (res * w))
    blocks = [np.arange(len(idx))[i:i + 50] for i in range(0, len(idx), 50)]
    rng = np.random.default_rng(1)
    bs = []
    for _ in range(400):
        pick = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        bs.append(np.linalg.solve(X[pick].T @ (X[pick] * w[pick][:, None]), X[pick].T @ (res[pick] * w[pick]))[1])
    bm_r = [np.average(res[bl], weights=w[bl]) for bl in blocks]
    bm_u = [np.mean(u[bl]) for bl in blocks]
    return len(idx), b[1], np.std(bs), np.corrcoef(bm_r, bm_u)[0, 1]


def own_games_review(last, win):
    """ema_fresh.py: steps 2,001 to last - 200 (a centred 401-step
    decision-weighted mean from step 1,801), ordinary least squares, 100-step
    block bootstrap (seed 0), and 50-step block means."""
    xs, ys = [], []
    for t in range(2001, last - 199):
        i = t - 1
        trend = float(np.average(KLs[i - 200:i + 201], weights=DEC[i - 200:i + 201]))
        xs.append(window_mean(U2, t, win, lag=1))
        ys.append(KLs[i] - trend)
    x, y = np.array(xs), np.array(ys)
    X = np.column_stack([np.ones_like(x), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    rng = np.random.default_rng(0)
    nb = len(x) // 100
    bs = []
    for _ in range(400):
        idx = np.concatenate([np.arange(j * 100, j * 100 + 100) for j in rng.integers(0, nb, nb)])
        bs.append(np.linalg.lstsq(X[idx], y[idx], rcond=None)[0][1])
    xb = [x[j:j + 50].mean() for j in range(0, len(x) - 50, 50)]
    yb = [y[j:j + 50].mean() for j in range(0, len(y) - 50, 50)]
    return len(x), b[1], np.std(bs), np.corrcoef(xb, yb)[0, 1]


for last in (LOG_END, PROBE_END):
    for win in (10, 20):
        n, b, se, r = own_games_session(last, win)
        print(f"  this session's (log to {last}), w {win}: n {n}, slope {b:.2f} (block-bootstrap se {se:.2f}), "
              f"50-step block r {r:+.2f}")
for last in (4595, PROBE_END):
    for win in (10, 20):
        n, b, se, r = own_games_review(last, win)
        print(f"  the review's (log to {last}), w {win}: n {n}, slope {b:.2f} (block-bootstrap se {se:.2f}), "
              f"50-step block r {r:+.2f}")

print("\n== Its size: the part of the cost that varies with u (probes 2,000-4,519, w 20)")
u = u_at(s, 20)
u10 = u_at(s, 10)
p10 = float(np.percentile(u, 10))
print(f"  mean u {u.mean():.4f}, 10th percentile {p10:.4f}, minimum {u.min():.4f}: "
      f"3.0 x (mean - 10th) = {3.0 * (u.mean() - p10):.4f}; 3.0 x (mean - min) = {3.0 * (u.mean() - u.min()):.4f}")
print(f"  a line through u = 0: 3.0 x mean u at the probes {3.0 * u.mean():.3f} (w 10: mean {u10.mean():.4f}, "
      f"{3.0 * u10.mean():.3f}); 3.0 x mean update_norm^2 over steps 2,001-4,600 "
      f"{U2[2000:4600].mean():.4f} = {3.0 * U2[2000:4600].mean():.3f}")

print("\n== The legs: the update sizes' predicted map residuals (d15_legs.py)")
facts = {}
with open(HERE / "run_facts.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        facts[(r["what"], r["key"])] = float(r["value"])
for c in (1000, 2000, 3000, 4000):
    uc = window_mean(U2, c, 20)
    u20 = np.mean([window_mean(U2, t, 20) for t in range(c - 99, c + 101)])
    print(f"  {c}: u {uc:.4f}, the window's mean u {u20:.4f}, difference {uc - u20:+.4f}, "
          f"x 3.0 = {3.0 * (uc - u20):+.4f} nats, x -754.9 = {-754.9 * 3.0 * (uc - u20):+.1f} Elo")
xs = np.array([np.average(KLs[c - 100:c + 100], weights=DEC[c - 100:c + 100]) for c in (1000, 2000, 3000, 4000)])
ys = np.array([facts[(f"leg_{c}", "elo")] for c in (1000, 2000, 3000, 4000)])
ses = np.array([facts[(f"leg_{c}", "se")] for c in (1000, 2000, 3000, 4000)])
W = 1 / ses ** 2
X = np.column_stack([np.ones(4), xs])
b = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (ys * W))
print(f"  the four-point line (windows {np.round(xs, 4)}, steps c-99..c+100, weighted by the matches' se): "
      f"{-b[1]:.1f} Elo a nat, residuals {np.round(ys - X @ b, 1)}")

print("\n== The update sizes' trend (update_norm and its square)")
un = S["update_norm"]
for a in range(1, 4601, 500):
    m = slice(a - 1, min(a + 499, 4600))
    print(f"  steps {a}-{min(a + 499, 4600)}: update_norm {un[m].mean():.4f}, update_norm^2 {U2[m].mean():.5f}")
print("  50-step means of update_norm from 4,101: " + ", ".join(
    f"{un[a - 1:a + 49].mean():.3f}" for a in range(4101, 4601, 50)))
for lo, hi in ((1001, 4600), (2001, 4600), (2001, 4500), (3001, 4600)):
    t = np.arange(lo, hi + 1)
    y = U2[lo - 1:hi]
    nb = len(t) // 100
    xb = t[:nb * 100].reshape(nb, 100).mean(1)
    yb = y[:nb * 100].reshape(nb, 100).mean(1)
    bb = np.polyfit(xb, yb, 1)
    rr = yb - np.polyval(bb, xb)
    se = math.sqrt(rr.var(ddof=2) / ((xb - xb.mean()) ** 2).sum())
    print(f"  update_norm^2 slope over {lo}-{hi}: {bb[0]:+.2e} a step (100-step block means, se {se:.1e}); "
          f"mean {y.mean():.5f}")
