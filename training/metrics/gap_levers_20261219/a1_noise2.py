"""Item 2, pooled: grad_norm^2 against 1/(game-sides) and 1/(decisions) over
steps 1,001-4,925, each step's value divided by the local level of the
4-side groups (a running median over +-150 steps), so that the slow fall of
the gradient's size does not enter the fit. Block bootstrap (blocks of 50
steps). The groups of 1 to 3 game-sides carry all the leverage on 1/k."""
import numpy as np

from a1_common import log_table

t = log_table()
s, B, k, g = t["step"], t["decisions"], t["game_sides"], t["grad_norm"]
y = g ** 2
rng = np.random.default_rng(20261219)
sel = s > 1000
idx_all = np.flatnonzero(sel)
four = (k == 4)
level = np.full(len(s), np.nan)
for i in idx_all:
    w = (s >= s[i] - 150) & (s <= s[i] + 150) & four
    level[i] = np.median(y[w])
yn = y / level
print("level (running median of grad_norm^2 over 4-side groups): at 1,500", round(float(level[s == 1500][0]), 2),
      "at 3,000", round(float(level[s == 3000][0]), 2), "at 4,800", round(float(level[s == 4800][0]), 2))


def fit(idx, cols):
    X = np.column_stack([np.ones(len(idx))] + [c[idx] for c in cols])
    beta, *_ = np.linalg.lstsq(X, yn[idx], rcond=None)
    return beta


def boot(idx, cols, reps=2000, bl=50):
    n = len(idx)
    nb = n // bl
    out = []
    for _ in range(reps):
        st = rng.integers(0, n - bl + 1, nb)
        take = idx[np.concatenate([np.arange(q, q + bl) for q in st])]
        out.append(fit(take, cols))
    return np.array(out)


def show(name, idx, cols, labels):
    beta = fit(idx, cols)
    bs = boot(idx, cols)
    lo, hi = np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)
    parts = [f"{lab} {b:+.3f} [{lw:+.3f}, {h:+.3f}]" for lab, b, lw, h in zip(["a"] + labels, beta, lo, hi)]
    print(f"  {name}: " + "; ".join(parts))
    return beta, bs


invk = 1.0 / k
invB = 1000.0 / B          # per 1,000 decisions
logn = np.log(B / k / 250.0)
print("\n== Normalised grad_norm^2 (1 = the local 4-side median); 95% block-bootstrap intervals ==")
print(" steps 1,001-4,925, all groups (", len(idx_all), "steps;", int(np.sum(sel & (k < 4))), "of fewer than 4 sides )")
b1, _ = show("a + b/B (B in thousands of decisions)", idx_all, [invB], ["b"])
b2, bs2 = show("a + c/k", idx_all, [invk], ["c"])
b3, bs3 = show("a + c/k + b/B", idx_all, [invk, invB], ["c", "b"])
b4, bs4 = show("a + c/k + e log(decisions per side/250)", idx_all, [invk, logn], ["c", "e"])
idx4 = np.flatnonzero(sel & four)
b5, _ = show("4-side groups only: a + b/B", idx4, [invB], ["b"])
b6, _ = show("4-side groups only: a + e log(decisions per side/250)", idx4, [logn], ["e"])
# what share of a 4-side group's mean square does not average away with more game-sides
for name, beta, bs in (("a + c/k", b2, bs2), ("a + c/k + b/B", b3, bs3), ("a + c/k + e log n", b4, bs4)):
    tot = beta[0] + beta[1] / 4 + (beta[2] * np.mean(invB[idx4]) if name == "a + c/k + b/B" else 0)
    share = beta[0] / tot
    tots = bs[:, 0] + bs[:, 1] / 4 + (bs[:, 2] * np.mean(invB[idx4]) if name == "a + c/k + b/B" else 0)
    shares = bs[:, 0] / tots
    print(f"  {name}: the part that does not average down, a / (mean square at 4 sides) = {share:+.3f}"
          f" [{np.percentile(shares, 2.5):+.3f}, {np.percentile(shares, 97.5):+.3f}]; its 97.5% bound gives"
          f" noise/signal at 4 sides >= {(1 - np.percentile(shares, 97.5)) / max(np.percentile(shares, 97.5), 1e-9):.1f}")
print("\n== By kind of group (normalised mean square, steps 1,001-4,925) ==")
for kk in (1, 2, 3, 4):
    m = sel & (k == kk)
    print(f"  {kk} sides: {m.sum():4d} steps, mean decisions {B[m].mean():6.0f}, decisions per side {np.mean(B[m]/kk):5.0f},"
          f" mean normalised |g|^2 {yn[m].mean():.3f} ± {yn[m].std(ddof=1)/np.sqrt(m.sum()):.3f}")
for lo, hi in ((0, 150), (150, 250), (250, 350), (350, 500), (500, 2000)):
    m = sel & four & (B / k >= lo) & (B / k < hi)
    print(f"  4 sides, {lo}-{hi} decisions per side: {m.sum():4d} steps, mean normalised |g|^2 {yn[m].mean():.3f}"
          f" ± {yn[m].std(ddof=1)/np.sqrt(m.sum()):.3f}")
