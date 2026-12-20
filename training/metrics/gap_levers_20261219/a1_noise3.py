"""Item 2, robustness of the game-side model: a + c/k on the normalised
grad_norm^2 (as a1_noise2) leaving out one kind of short-handed group at a
time, and the bound on B_simple = c/a in game-sides from each."""
import numpy as np

from a1_common import log_table

t = log_table()
s, k, g = t["step"], t["game_sides"], t["grad_norm"]
y = g ** 2
rng = np.random.default_rng(20261219)
post = s > 1000
four = k == 4
level = np.full(len(s), np.nan)
for i in np.flatnonzero(post):
    w = (s >= s[i] - 150) & (s <= s[i] + 150) & four
    level[i] = np.median(y[w])
yn = y / level
for lab, keep in (("all groups", post), ("without the 1-side groups", post & (k != 1)),
                  ("without the 3-side groups", post & (k != 3)), ("only 3- and 4-side groups", post & (k >= 3)),
                  ("only 2- and 4-side groups", post & ((k == 2) | (k == 4)))):
    idx = np.flatnonzero(keep)
    X = np.column_stack([np.ones(len(idx)), 1.0 / k[idx]])
    be, *_ = np.linalg.lstsq(X, yn[idx], rcond=None)
    n = len(idx)
    bs = []
    for _ in range(2000):
        st = rng.integers(0, n - 50 + 1, n // 50 + 1)
        take = np.concatenate([np.arange(q, q + 50) for q in st])[:n]
        b2, *_ = np.linalg.lstsq(X[take], yn[idx][take], rcond=None)
        bs.append(b2)
    bs = np.array(bs)
    rat = np.where(bs[:, 0] > 0, bs[:, 1] / np.where(bs[:, 0] > 0, bs[:, 0], 1), np.inf)
    share = bs[:, 0] / (bs[:, 0] + bs[:, 1] / 4)
    print(f"  {lab:28s}: a {be[0]:+.3f} [{np.percentile(bs[:,0],2.5):+.3f}, {np.percentile(bs[:,0],97.5):+.3f}],"
          f" c {be[1]:.2f}; a/(a+c/4) {be[0]/(be[0]+be[1]/4):+.3f}, 97.5% point {np.percentile(share,97.5):+.3f};"
          f" c/a 2.5% point {np.percentile(rat, 2.5):.0f} game-sides; a <= 0 in {np.mean(bs[:,0] <= 0):.0%}")
