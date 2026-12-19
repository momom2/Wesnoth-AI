"""Loose ends: the value head's slope with its error; the jumps at process
starts net of the update sizes; the noise scale in game-sides as a bound;
the update against the initial weights' scale (arithmetic from torch's
default initialisation, not read from a checkpoint)."""
import warnings

import numpy as np
from scipy.optimize import curve_fit

from a1_common import block_means, log_table, process_starts, wmean

warnings.filterwarnings("ignore")
t = log_table()
s, d, kl, k, v, U, g = (t["step"], t["decisions"], t["teacher_kl"], t["game_sides"], t["value_ce"],
                        t["update_norm"], t["grad_norm"])
rng = np.random.default_rng(20261219)


def wline(y, dd, a, b):
    m = (s >= a) & (s <= b)
    x, w, yy = s[m].astype(float), dd[m], y[m]
    xm, ym = np.sum(x * w) / w.sum(), np.sum(yy * w) / w.sum()
    return float(np.sum(w * (x - xm) * (yy - ym)) / np.sum(w * (x - xm) ** 2))


def boot_line(y, a, b, reps=2000, block=50):
    """Pairs moving-block bootstrap: blocks of 50 (step, reading, decisions)
    drawn within the window and the weighted line refitted."""
    idx = np.flatnonzero((s >= a) & (s <= b))
    n = len(idx)
    out = []
    for _ in range(reps):
        st = rng.integers(0, n - block + 1, n // block + 1)
        take = idx[np.concatenate([np.arange(q, q + block) for q in st])[:n]]
        x, w, yy = s[take].astype(float), d[take], y[take]
        xm, ym = np.sum(x * w) / w.sum(), np.sum(yy * w) / w.sum()
        out.append(np.sum(w * (x - xm) * (yy - ym)) / np.sum(w * (x - xm) ** 2))
    return float(np.std(out))


print("== A. The value head's held-out cross-entropy ==")
for a, b in ((2926, 3925), (3426, 4425), (3926, 4925)):
    print(f"  line through {a}-{b}: {wline(v, d, a, b) * 1000:+.4f} ± {boot_line(v, a, b) * 1000:.4f} a 1,000 steps")
side = d / k
post = s > 1000
X = np.column_stack([np.ones(post.sum()), np.log(side[post]), (k[post] < 4).astype(float)])
beta, *_ = np.linalg.lstsq(X * np.sqrt(d[post])[:, None], v[post] * np.sqrt(d[post]), rcond=None)
vadj = v.copy()
vadj[post] = v[post] - (X @ beta - beta[0])
print(f"  length-adjusted, 3,926-4,925: {wline(vadj, d, 3926, 4925) * 1000:+.4f} ± {boot_line(vadj, 3926, 4925) * 1000:.4f}")
print(f"  value_ce against log(decisions per side): coefficient {beta[1]:+.4f}")

print("\n== B. Jumps at process starts net of the update sizes ==")


def expf(x, c, a, tau):
    return c + a * np.exp(-x / tau)


blk = block_means(s, kl, d, 100, first=1, last=4900)
bx = np.array([q[0] for q in blk], float)
by = np.array([q[1] for q in blk])
m = bx >= 1100
pe, _ = curve_fit(expf, bx[m], by[m], p0=(0.7, 2.0, 1000), maxfev=20000)
res = kl - expf(s, *pe)
u20 = np.array([np.mean(U[(s >= q - 20) & (s <= q - 1)] ** 2) if q > 1 else np.nan for q in s])
X = np.column_stack([np.ones(post.sum()), np.log(side[post]), (k[post] < 4).astype(float), u20[post]])
w = np.sqrt(d[post])
bb, *_ = np.linalg.lstsq(X * w[:, None], res[post] * w, rcond=None)
adj = np.full(len(s), np.nan)
adj[post] = res[post] - X @ bb
print(f"  per-step coefficient on u20 (mean squared update_norm of the 20 steps before): {bb[3]:.2f}")


def jump(s0, width=50):
    before = post & (s >= s0 - width) & (s <= s0 - 1)
    after = post & (s >= s0) & (s <= s0 + width - 1)
    if before.sum() < 10 or after.sum() < 10:
        return None
    return wmean(adj[after], d[after]) - wmean(adj[before], d[before])


seen = sorted({p[0] for p in process_starts() if p[0] > 1050})
js = np.array([j for j in (jump(q) for q in seen) if j is not None])
plac = np.array([jump(q) for q in range(1101, 4876, 25) if min(abs(np.array(seen) - q)) > 50])
print(f"  starts: {len(js)}, mean {js.mean():+.4f} ± {js.std(ddof=1)/np.sqrt(len(js)):.4f}, sd {js.std(ddof=1):.4f};"
      f" placebo: {len(plac)}, mean {plac.mean():+.4f}, sd {plac.std(ddof=1):.4f}")
# starts that stand apart (no other start within 100 steps)
iso = [q for q in seen if all(abs(q - r) > 100 for r in seen if r != q)]
ji = np.array([jump(q) for q in iso])
print(f"  starts with no other start within 100 steps: {len(iso)} {iso}; sd {ji.std(ddof=1):.4f},"
      f" mean {ji.mean():+.4f}")
print("  net of u, at the pins and mode switches: " + "; ".join(
    f"{q} {jump(q):+.4f}" for q in (1813, 1964, 2000, 2475, 2505, 3112, 4211, 4415, 4623)))

print("\n== C. The noise scale in game-sides, as a bound (a1_noise2's model a + c/k, normalised) ==")
four = k == 4
level = np.full(len(s), np.nan)
idx_all = np.flatnonzero(post)
y = g ** 2
for i in idx_all:
    ww = (s >= s[i] - 150) & (s <= s[i] + 150) & four
    level[i] = np.median(y[ww])
yn = y / level
X = np.column_stack([np.ones(len(idx_all)), 1.0 / k[idx_all]])
n = len(idx_all)
ratios = []
for _ in range(2000):
    st = rng.integers(0, n - 50 + 1, n // 50 + 1)
    take = np.concatenate([np.arange(q, q + 50) for q in st])[:n]
    be, *_ = np.linalg.lstsq(X[take], yn[idx_all][take], rcond=None)
    ratios.append(be[1] / be[0] if be[0] > 0 else np.inf)
ratios = np.array(ratios)
q = np.percentile(ratios, [2.5, 5, 16])
print(f"  B_simple = c / a in game-sides: a <= 0 in {np.mean(~np.isfinite(ratios)):.0%} of 2,000 draws;"
      f" 2.5%, 5%, 16% points {q[0]:.0f}, {q[1]:.0f}, {q[2]:.0f} game-sides"
      f" (x 259 decisions a side: {q[0]*259:,.0f}, {q[1]*259:,.0f}, {q[2]*259:,.0f} decisions)")

print("\n== D. The update against the initial weights' scale ==")
dm, ff, L = 1024, 4096, 12
# torch defaults: MultiheadAttention in_proj xavier_uniform (var 2/(fan_in+fan_out)), out_proj and the
# feed-forward linears kaiming_uniform(a=sqrt 5) (var 1/(3 fan_in)), linear biases U(+-1/sqrt fan_in) (var 1/(3 fan_in)),
# the attention's biases 0, LayerNorm gains 1 and biases 0.
layer = (3 * dm * dm * 2 / (dm + 3 * dm) + dm * dm / (3 * dm) + ff * dm / (3 * dm) + ff / (3 * dm)
         + dm * ff / (3 * ff) + dm / (3 * ff))
gains = 2 * dm
print(f"  a layer's matrices and biases: sum of squares {layer:.1f}; the LayerNorm gains {gains}")
for lab, ss in (("matrices", L * layer), ("matrices and gains", L * (layer + gains))):
    print(f"  the 12 layers' {lab}: norm {np.sqrt(ss):.1f}")
ut = np.sqrt(np.mean(t["u_trunk"][s > 3925] ** 2))
print(f"  the trunk's rms update over steps 3,926-4,925: {ut:.4f}: {ut / np.sqrt(L * (layer + gains)):.2e} to"
      f" {ut / np.sqrt(L * layer):.2e} of that norm a step")
print(f"  over 1,000 steps: {np.sqrt(1000) * ut:.1f} if the steps were independent, {1000 * ut:.0f} if they all"
      f" pointed one way (path length)")
