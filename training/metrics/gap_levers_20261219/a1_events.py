"""Item 1, continued: jumps of the held-out curve at process starts, pins and
mode switches; the probe against the steps' own curve; the curve against
the update sizes."""
import warnings

import numpy as np
from scipy.optimize import curve_fit

from a1_common import PIN_STEPS, block_means, log_table, probe_table, process_starts, wmean

warnings.filterwarnings("ignore")
t = log_table()
s, d, kl, k = t["step"], t["decisions"], t["teacher_kl"], t["game_sides"]
U = t["update_norm"]


def expf(x, c, a, tau):
    return c + a * np.exp(-x / tau)


blk = block_means(s, kl, d, 100, first=1, last=4900)
bx = np.array([b[0] for b in blk], float)
by = np.array([b[1] for b in blk])
m = bx >= 1100
pe, _ = curve_fit(expf, bx[m], by[m], p0=(0.7, 2.0, 1000), maxfev=20000)
post = s > 1000
res = kl - expf(s, *pe)
side = d / k
X = np.column_stack([np.ones(post.sum()), np.log(side[post]), (k[post] < 4).astype(float)])
w = np.sqrt(d[post])
beta, *_ = np.linalg.lstsq(X * w[:, None], res[post] * w, rcond=None)
adj = np.full(len(s), np.nan)
adj[post] = res[post] - X @ beta          # residual net of the trend and the group's length
sd1 = np.sqrt(wmean(adj[post] ** 2, d[post]))
print(f"trend: exponential on 100-step blocks 1,001-4,900: floor {pe[0]:.4f}, tau {pe[2]:.0f};"
      f" per-step residual sd net of length {sd1:.4f}")
# lag-1..5 autocorrelation of the adjusted residual
a = adj[post]
for lag in (1, 2, 5, 10, 20):
    print(f"  autocorrelation of the adjusted residual at lag {lag}: {np.corrcoef(a[:-lag], a[lag:])[0, 1]:+.3f}")


def jump(s0, width=50):
    before = post & (s >= s0 - width) & (s <= s0 - 1)
    after = post & (s >= s0) & (s <= s0 + width - 1)
    if before.sum() < 10 or after.sum() < 10:
        return None
    mb, ma = wmean(adj[before], d[before]), wmean(adj[after], d[after])
    # SE from the block's own residuals (independent steps), each side
    se = np.sqrt(np.var(adj[before], ddof=1) / before.sum() + np.var(adj[after], ddof=1) / after.sum())
    return ma - mb, se, int(before.sum()), int(after.sum())


print("\n== A. Jumps at process starts (mean adjusted residual over 50 steps after minus 50 before) ==")
starts = [p for p in process_starts() if p[0] > 1050]
seen = set()
js = []
for s0, when in starts:
    if s0 in seen:
        continue
    seen.add(s0)
    r = jump(s0)
    if r is None:
        continue
    tag = PIN_STEPS.get(s0, "")
    js.append(r[0])
    print(f"  step {s0:5d} ({when}): {r[0]:+.4f} ± {r[1]:.4f}  [{r[2]} before, {r[3]} after] {tag}")
js = np.array(js)
print(f"  pooled over {len(js)} starts: mean {js.mean():+.4f} ± {js.std(ddof=1)/np.sqrt(len(js)):.4f};"
      f" sd of the jumps {js.std(ddof=1):.4f} against a typical single SE"
      f" {np.sqrt(2 * sd1**2 / 50):.4f}")
# placebo: the same statistic at every 50th step that is not within 50 of a start
plac = []
start_steps = np.array(sorted(seen))
for s0 in range(1101, 4876, 25):
    if np.min(np.abs(start_steps - s0)) > 50:
        r = jump(s0)
        if r is not None:
            plac.append(r[0])
plac = np.array(plac)
print(f"  placebo (steps 25 apart, none within 50 of a start): {len(plac)} points, mean {plac.mean():+.4f},"
      f" sd {plac.std(ddof=1):.4f}")

print("\n== B. Mode switches and pins (the same statistic) ==")
for s0, lab in ((1813, "layers kept together from here (0.47.0)"), (1964, "layers in turn (room)"),
                (2000, "layers together again"), (2475, "no launch wait (departure 11)"),
                (2492, "launch wait back"), (2505, "copies-only wait"), (3090, "driver update, serialized"),
                (3112, "copies-only again"), (4211, PIN_STEPS[4211]), (4415, PIN_STEPS[4415]),
                (4623, PIN_STEPS[4623])):
    r = jump(s0)
    print(f"  step {s0}: {r[0]:+.4f} ± {r[1]:.4f}  {lab}")

print("\n== C. The probe against the steps' curve ==")
p = probe_table()
ps = p["step"].astype(int)
print("  step  probe KL  steps' KL (s-49..s+50)  probe - steps  row s+1 KL (same weights)  row s+1 adjusted residual")
diffs, pres, rres = [], [], []
for i, st in enumerate(ps):
    if st < 1000 or st % 100 or st > 4900:
        continue
    sel = (s >= st - 49) & (s <= st + 50)
    sk = wmean(kl[sel], d[sel])
    j = np.flatnonzero(s == st + 1)
    rk = kl[j[0]] if len(j) else np.nan
    ra = adj[j[0]] if len(j) else np.nan
    diffs.append(p["teacher_kl"][i] - sk)
    pres.append(p["teacher_kl"][i] - expf(st, *pe))
    rres.append(ra)
    print(f"  {st:5d}  {p['teacher_kl'][i]:.4f}   {sk:.4f}                 {p['teacher_kl'][i]-sk:+.4f}"
          f"        {rk:.4f}                    {ra:+.4f}")
diffs, pres, rres = map(np.array, (diffs, pres, rres))
print(f"  probe - steps: mean {diffs.mean():+.4f}, sd {diffs.std(ddof=1):.4f} ({len(diffs)} probes);"
      f" first half {diffs[:len(diffs)//2].mean():+.4f}, second half {diffs[len(diffs)//2:].mean():+.4f}")
ok = ~np.isnan(rres)
print(f"  correlation of the probe's residual with the row at s+1 (the same weights, other games):"
      f" {np.corrcoef(pres[ok], rres[ok])[0, 1]:+.3f} over {ok.sum()} probes")
# rows s+1..s+5: nearly the same weights
r5 = []
for st in ps:
    if st < 1000 or st % 100 or st > 4900:
        continue
    sel = post & (s >= st + 1) & (s <= st + 5)
    r5.append(wmean(adj[sel], d[sel]))
r5 = np.array(r5)
print(f"  ... with rows s+1..s+5: {np.corrcoef(pres, r5)[0, 1]:+.3f}")

print("\n== D. The steps' curve against the update sizes (50-step blocks, 1,001-4,900) ==")
xs, ys = [], []
for a0 in range(1001, 4901, 50):
    sel = post & (s >= a0) & (s <= a0 + 49)
    # the update sizes of the 20 steps before each step's reading, averaged over the block
    u2 = np.array([np.mean(U[(s >= q - 20) & (s <= q - 1)] ** 2) for q in s[sel]])
    xs.append(float(np.mean(u2)))
    ys.append(wmean(adj[sel], d[sel]))
xs, ys = np.array(xs), np.array(ys)
A = np.column_stack([np.ones(len(xs)), xs])
bb, *_ = np.linalg.lstsq(A, ys, rcond=None)
rr = ys - A @ bb
se = np.sqrt(np.sum(rr ** 2) / (len(xs) - 2) / np.sum((xs - xs.mean()) ** 2))
print(f"  slope of the block's adjusted residual on its mean u (mean squared update_norm of the 20 steps before):"
      f" {bb[1]:.2f} ± {se:.2f}, r {np.corrcoef(xs, ys)[0, 1]:+.2f}, {len(xs)} blocks; u from {xs.min():.4f} to"
      f" {xs.max():.4f}, mean {xs.mean():.4f}")
print(f"  at that slope, the spread of u (sd {xs.std():.4f}) moves a block by {bb[1]*xs.std():.4f} nats;"
      f" 3.0 x the mean u (the line through u = 0, an extrapolation) is {3.0 * xs.mean():.3f}")
