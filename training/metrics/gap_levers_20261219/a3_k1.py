"""a3: per-decision readings of the probe's 4,956 decisions, from this
folder's copies of training/metrics/players_kl_20261219/k1_rows/
(pair_s1040_leg4000.json.gz, pair_s1040_s1024.json.gz, probe_leg4000.json,
probe_s1040.json). Plain python and numpy: no torch, no repository import.

Per decision the pair rows hold d_a = logged - log q_s1040(a), d_b = logged
- log q_leg4000(a), the exact KL both ways, each law's entropy, the
player's logged entropy, the legal count and the kind; the probe rows hold
the logged log probability. So per decision:
  - the players' collision mass sum_b p(b)^2 has the unbiased one-sample
    estimate p(a) = exp(logged) (E_{a~p} p(a) = sum p^2);
  - sum_b p(b) q(b) has the estimate q(a) = exp(logged - d);
  - the cross-entropy is -log q(a) and the student's entropy is exact.
"""
from __future__ import annotations

import gzip
import json
import math
import os

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "a3_k1")
KINDS = {0: "attack", 1: "move", 2: "recruit", 3: "end_turn"}


def load_pair(name):
    with gzip.open(os.path.join(HERE, name), "rt", encoding="utf-8") as f:
        return json.load(f)


probe = json.load(open(os.path.join(HERE, "probe_leg4000.json"), encoding="utf-8"))
pair = load_pair("pair_s1040_leg4000.json.gz")
# a pair row's `index` is the game's decision index (both sides, play order); the probe's lists are
# one side's decisions in order, so a row's place is its rank among its side's indices
ranks = {}
for key in {f"{r['game']}:{r['side']}" for r in pair}:
    ranks[key] = {i: j for j, i in enumerate(sorted(r["index"] for r in pair if f"{r['game']}:{r['side']}" == key))}
place = [ranks[f"{r['game']}:{r['side']}"][r["index"]] for r in pair]
logged = np.array([probe[f"{r['game']}:{r['side']}"]["logp"][j] for r, j in zip(pair, place)])
kind = np.array([r["kind"] for r in pair])
n_legal = np.array([r["n_legal"] for r in pair])
H_p = np.array([r["H_player"] for r in pair])
H_s = np.array([r["H_a"] for r in pair])          # s1040
H_q = np.array([r["H_b"] for r in pair])          # leg4000
lp_s = logged - np.array([r["d_a"] for r in pair])
lp_q = logged - np.array([r["d_b"] for r in pair])
kl_sq = np.array([r["kl_ab"] for r in pair])      # KL(s1040 || leg4000)
kl_qs = np.array([r["kl_ba"] for r in pair])
# the probe's own d for the student must equal d_b
dq = np.array([probe[f"{r['game']}:{r['side']}"]["d"][j] for r, j in zip(pair, place)])
print(f"decisions {len(pair)}; |probe d - pair d_b| max {np.max(np.abs(dq - np.array([r['d_b'] for r in pair]))):.2e}")
n = len(pair)


def se(x):
    return float(np.std(x, ddof=1) / math.sqrt(len(x)))


print("\n## The players (logged)")
c_p = np.exp(logged)
print(f"mean H {H_p.mean():.4f}; mean -logp {-logged.mean():.4f} (+- {se(-logged):.4f}); "
      f"varentropy E[(logp + H)^2] {np.mean((logged + H_p) ** 2):.3f}")
print(f"collision mass sum p^2: mean {c_p.mean():.4f} +- {se(c_p):.4f} -> label noise 1 - sum p^2 = {1 - c_p.mean():.4f}; "
      f"Renyi bound mean(1 - exp(-H)) {np.mean(1 - np.exp(-H_p)):.4f}")
for lim in (0.01, 0.1, 0.5, 1.0, 2.0):
    m = H_p < lim
    print(f"  H < {lim}: {m.mean():.3f} of decisions, {H_p[m].sum() / H_p.sum():.3f} of the entropy")
print("by kind: decisions, mean H, 1 - sum p^2, share of all label noise, share of entropy")
for k, name in KINDS.items():
    m = kind == k
    print(f"  {name:8s} {m.sum():5d}  H {H_p[m].mean():.3f}  gini {1 - c_p[m].mean():.3f}  "
          f"noise share {np.sum(1 - c_p[m]) / np.sum(1 - c_p):.3f}  entropy share {H_p[m].sum() / H_p.sum():.3f}")

print("\n## Calibration: cross-entropy against the players' actions vs the network's own entropy")
print("(CE - H(q) is the derivative of the CE in a common inverse temperature of the laws, to first order:")
print(" > 0 the law is sharper than its errors warrant, < 0 flatter)")
for name, lp, H in (("s1040", lp_s, H_s), ("leg4000", lp_q, H_q)):
    ce = -lp
    print(f"{name:8s} all: CE {ce.mean():.4f}, H(q) {H.mean():.4f}, CE - H {ce.mean() - H.mean():+.4f} +- {se(ce - H):.4f}, "
          f"KL from the players {np.mean(logged - lp):.4f}")
    for k, kn in KINDS.items():
        m = kind == k
        print(f"   {kn:8s}: CE {ce[m].mean():.3f}, H(q) {H[m].mean():.3f}, CE - H {ce[m].mean() - H[m].mean():+.3f} "
              f"+- {se(ce[m] - H[m]):.3f}, H(player) {H_p[m].mean():.3f}, KL {np.mean(logged[m] - lp[m]):.3f}")

print("\n## Where the student's extra entropy sits (leg4000 H - player H), by the player's entropy")
ex = H_q - H_p
for a, b in ((0, 0.01), (0.01, 0.1), (0.1, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 99)):
    m = (H_p >= a) & (H_p < b)
    if m.any():
        print(f"  player H in [{a}, {b}): {m.sum():5d} dec., player H {H_p[m].mean():.3f}, student H {H_q[m].mean():.3f}, "
              f"excess {ex[m].mean():+.3f} (share of all excess {ex[m].sum() / ex.sum():.3f}), KL {np.mean(logged[m] - lp_q[m]):.3f}, "
              f"student q(a) {np.mean(np.exp(lp_q[m])):.3f}, player p(a) {np.mean(np.exp(logged[m])):.3f}")
print(f"  total excess {ex.mean():+.4f}; corr(excess, KL per decision) "
      f"{np.corrcoef(ex, logged - lp_q)[0, 1]:.3f}; corr(excess, exact KL(s1040||student)) {np.corrcoef(ex, kl_sq)[0, 1]:.3f}")
print("by legal count:")
for a, b in ((1, 10), (10, 50), (50, 150), (150, 400), (400, 100000)):
    m = (n_legal >= a) & (n_legal < b)
    if m.any():
        print(f"  n in [{a}, {b}): {m.sum():5d}, player H {H_p[m].mean():.3f}, student H {H_q[m].mean():.3f}, "
              f"KL {np.mean(logged[m] - lp_q[m]):.3f}")

print("\n## Logit-space gradient second moments a decision (one flat softmax over the legal set)")
# hard: E_a |q - e_a|^2 = 1 - 2 sum p q + sum q^2; soft: |q - p|^2 = sum q^2 - 2 sum p q + sum p^2
spq = np.exp(lp_q)                 # one-sample estimate of sum_b p(b) q(b)
lo_q2 = np.exp(-H_q)               # Renyi: sum q^2 >= exp(-H)


def max_mass_bound(H, n):
    """The largest top mass m a law on n actions can have with entropy H
    (h(m) + (1 - m) log(n - 1) >= H): sum q^2 <= max q <= m."""
    if n <= 1:
        return 1.0
    lo, hi = 1.0 / n, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        h = -(mid * math.log(mid) + ((1 - mid) * math.log(1 - mid) if mid < 1 else 0.0)) + (1 - mid) * math.log(n - 1)
        if h >= H:
            lo = mid
        else:
            hi = mid
    return lo


hi_q2 = np.array([max_mass_bound(h, k) for h, k in zip(H_q, n_legal)])
# the players' own ratio of sum p^2 to exp(-H), at the population level, as a plug-in for the student
ratio = c_p.mean() / np.mean(np.exp(-H_p))
mid_q2 = np.minimum(lo_q2 * ratio, hi_q2)
label = 1 - c_p
for nm, q2 in (("sum q^2 at its lower bound exp(-H_q)", lo_q2), ("plug-in (players' ratio %.2f)" % ratio, mid_q2),
               ("sum q^2 at its upper bound max q", hi_q2)):
    soft = q2 - 2 * spq + c_p
    hard = 1 - 2 * spq + q2
    print(f"{nm}: soft |q-p|^2 {soft.mean():.3f}, hard E|q-e_a|^2 {hard.mean():.3f}, label noise {label.mean():.3f} "
          f"= {label.mean() / hard.mean():.2f} of the hard second moment")
print(f"(mean sum p q estimate {spq.mean():.4f}; mean exp(-H_q) {lo_q2.mean():.4f}; mean max-q bound {hi_q2.mean():.4f})")

print("\n## The nearest stored network as a soft target: bias by rounds apart")
pr = load_pair("pair_s1040_s1024.json.gz")
kl16 = np.mean([r["kl_ab"] for r in pr])
pts = {1: 0.00003, 16: kl16, 48: 0.02661, 80: 0.04757, 176: 0.06485, 240: 0.08869}   # k1_table.txt
alpha = math.log(pts[16] / pts[1]) / math.log(16)
print(f"KL(s1040||s1024) recomputed {kl16:.5f}; power through 1 and 16 rounds: exponent {alpha:.2f}")
kl_at = {d: pts[1] * d ** alpha for d in range(0, 9)}
mean_off = (kl_at[0] + 2 * sum(kl_at[d] for d in range(1, 8)) + kl_at[8]) / 16
lin = {d: pts[16] * d / 16 for d in range(0, 9)}      # linear in rounds: an upper envelope below 16
mean_lin = (lin[0] + 2 * sum(lin[d] for d in range(1, 8)) + lin[8]) / 16
print(f"KL at 8 rounds: {kl_at[8]:.5f} (power), {lin[8]:.5f} (linear); mean over a player's offset 0..8 from the "
      f"nearest stored: {mean_off:.5f} (power), {mean_lin:.5f} (linear)")
print(f"power law's check at 48 rounds: {pts[1] * 48 ** alpha:.4f} against the measured {pts[48]:.4f}")

print("\n## Calibration by state-level bins (the player's entropy, the legal count), leg4000")
print("(by the logged action's kind above, the bins select on the outcome and are not a calibration reading)")
ce_q = -lp_q
for a, b in ((0, 0.1), (0.1, 0.5), (0.5, 1.0), (1.0, 99)):
    m = (H_p >= a) & (H_p < b)
    print(f"  player H in [{a}, {b}): {m.sum():5d}, CE {ce_q[m].mean():.3f}, H(q) {H_q[m].mean():.3f}, "
          f"CE - H {ce_q[m].mean() - H_q[m].mean():+.3f} +- {se(ce_q[m] - H_q[m]):.3f}")
for a, b in ((1, 50), (50, 150), (150, 400), (400, 100000)):
    m = (n_legal >= a) & (n_legal < b)
    print(f"  n in [{a}, {b}): {m.sum():5d}, CE {ce_q[m].mean():.3f}, H(q) {H_q[m].mean():.3f}, "
          f"CE - H {ce_q[m].mean() - H_q[m].mean():+.3f} +- {se(ce_q[m] - H_q[m]):.3f}")
# clustered by game-side, the overall derivative
keys = np.array([f"{r['game']}:{r['side']}" for r in pair])
x = ce_q - H_q
sums = {k: (x[keys == k].sum(), (keys == k).sum()) for k in set(keys.tolist())}
mean = x.mean()
resid = np.array([s - cnt * mean for s, cnt in sums.values()])
se_cl = math.sqrt(len(resid) / (len(resid) - 1) * np.sum(resid ** 2)) / len(x)
print(f"overall CE - H {mean:+.4f}, standard error clustered by the 15 game-sides {se_cl:.4f}")

print("\n## The step readings' KL estimate with the logged entropy as a control variate")
# KL_c = mean(logged - lp) - c * mean(logged + H_player): unbiased for every c, since E_{a~p}[log p(a)] = -H
y0 = logged - lp_q
z = logged + H_p
c_opt = float(np.cov(y0, z)[0, 1] / np.var(z, ddof=1))
for nm, cc in (("c = 0 (today's teacher_kl)", 0.0), ("c = 1 (mean -log q - mean H)", 1.0), (f"c = {c_opt:.2f} (the best)", c_opt)):
    yy = y0 - cc * z
    print(f"  {nm}: mean {yy.mean():.4f}, sd a decision {yy.std(ddof=1):.3f}, sd of a 1,000-decision mean if independent "
          f"{yy.std(ddof=1) / math.sqrt(1000):.4f}")
