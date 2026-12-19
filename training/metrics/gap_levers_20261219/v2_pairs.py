"""Verifier's recomputation (v2): the pair rows (A2 §D, A3 §1.3 and §3.2) and a
check of the |g|^2 decomposition against the groups' difficulty (the
heterogeneity confound A1 §2c names). Plain python + numpy, no torch, no repo
import. Reads only this folder's copies."""
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
probe = json.loads((HERE / "a3_k1" / "probe_leg4000.json").read_text(encoding="utf-8"))
with gzip.open(HERE / "a3_k1" / "pair_s1040_leg4000.json.gz", "rt", encoding="utf-8") as f:
    pair = json.load(f)
print("pair rows", len(pair), "keys", sorted(pair[0].keys()))
keyof = [f"{r['game']}:{r['side']}" for r in pair]
order = {}
for k in set(keyof):
    order[k] = {i: j for j, i in enumerate(sorted(r["index"] for r, kk in zip(pair, keyof) if kk == k))}
logged = np.array([probe[k]["logp"][order[k][r["index"]]] for r, k in zip(pair, keyof)])
d_s = np.array([r["d_a"] for r in pair])   # s1040
d_q = np.array([r["d_b"] for r in pair])   # student at 4000
Hq = np.array([r["H_b"] for r in pair])
Hs = np.array([r["H_a"] for r in pair])
Hp = np.array([r["H_player"] for r in pair])
kind = np.array([r["kind"] for r in pair])
nl = np.array([r["n_legal"] for r in pair])
cl = np.array([hash(k) for k in keyof])
uc = np.unique(cl)
print("game-sides", len(uc))


def clustered_se(x):
    # SE of the mean, clustered by game-side
    n = len(x)
    m = x.mean()
    s = sum((x[cl == c] - m).sum() ** 2 for c in uc)
    g = len(uc)
    return float(np.sqrt(s * g / (g - 1)) / n)


ce_q = -(logged - d_q)
ce_s = -(logged - d_s)
print(f"student CE {ce_q.mean():.4f} H {Hq.mean():.4f} CE-H {np.mean(ce_q - Hq):+.4f} "
      f"(iid SE {np.std(ce_q - Hq, ddof=1) / np.sqrt(len(ce_q)):.4f}, clustered SE {clustered_se(ce_q - Hq):.4f})")
print(f"s1040   CE {ce_s.mean():.4f} H {Hs.mean():.4f} CE-H {np.mean(ce_s - Hs):+.4f} (clustered SE {clustered_se(ce_s - Hs):.4f})")
print(f"KL est student {d_q.mean():.4f} (clustered SE {clustered_se(d_q):.4f}); s1040 {d_s.mean():.4f} (SE {clustered_se(d_s):.4f})")
print(f"players: mean H {Hp.mean():.4f}, mean -logp {-logged.mean():.4f}, label noise 1 - mean exp(logp) {1 - np.exp(logged).mean():.4f}")
for lo, hi in [(0, 0.1), (0.1, 0.5), (0.5, 1.0), (1.0, 99)]:
    m = (Hp >= lo) & (Hp < hi)
    x = ce_q[m] - Hq[m]
    print(f"  H_player {lo}-{hi}: n {m.sum()}  CE {ce_q[m].mean():.3f} H(q) {Hq[m].mean():.3f}  CE-H {x.mean():+.3f}")
gap = d_q - d_s
print(f"gap a decision {gap.mean():.4f}")
names = {0: "attack", 1: "move", 2: "recruit", 3: "end_turn"}
for k, nm in names.items():
    m = kind == k
    print(f"  {nm:8s} n {m.sum():5d} share {gap[m].sum() / gap.sum():.3f} gap/dec {gap[m].mean():.3f} "
          f"student KL {d_q[m].mean():.3f} s1040 KL {d_s[m].mean():.3f}")
for lo, hi in [(0, 10), (10, 50), (50, 150), (150, 400), (400, 10 ** 6)]:
    m = (nl >= lo) & (nl < hi)
    print(f"  n_legal {lo}-{hi}: n {m.sum()} student KL {d_q[m].mean():.3f} s1040 {d_s[m].mean():.3f}")
mm = kind == 1
print("  moves: corr(n_legal, gap) =", round(float(np.corrcoef(nl[mm], gap[mm])[0, 1]), 3),
      " corr(log n_legal, gap) =", round(float(np.corrcoef(np.log(nl[mm]), gap[mm])[0, 1]), 3),
      " corr(H_player, gap) =", round(float(np.corrcoef(Hp[mm], gap[mm])[0, 1]), 3))

# ---- |g|^2 against difficulty ------------------------------------------------
rows = [json.loads(x) for x in (HERE / "log.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
R = [r for r in rows if 2001 <= r["step"] <= 4925]
st = np.array([r["step"] for r in R], float)
g2 = np.array([r["grad_norm"] for r in R]) ** 2
dec = np.array([r["decisions"] for r in R], float)
gs = np.array([r["game_sides"] for r in R], float)
pce = np.array([r["policy_ce"] for r in R])
kl = np.array([r["teacher_kl"] for r in R])
hp = pce - kl           # the players' mean surprisal on the group's decisions
tr = (st - 3500) / 1000
m4 = gs == 4
print("\n|g|^2 vs difficulty, 4-side groups 2001-4925, n", m4.sum())
y = np.log(g2[m4])
for label, cols in [("log dec", [np.log(dec[m4])]),
                    ("log dec + log policy_ce", [np.log(dec[m4]), np.log(pce[m4])]),
                    ("log dec + log KL + log H_players", [np.log(dec[m4]), np.log(kl[m4]), np.log(hp[m4])]),
                    ("log dec + log policy_ce + trend", [np.log(dec[m4]), np.log(pce[m4]), tr[m4]])]:
    X = np.column_stack([np.ones(m4.sum())] + cols)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    cov = np.linalg.inv(X.T @ X) * np.sum(res ** 2) / (len(y) - X.shape[1])
    print(f"  log|g|^2 ~ {label}: coefs {np.round(b[1:], 3)} SE {np.round(np.sqrt(np.diag(cov))[1:], 3)}")
print("  corr(log dec, log policy_ce) in 4-side:", round(float(np.corrcoef(np.log(dec[m4]), np.log(pce[m4]))[0, 1]), 3))
# all groups: a + b/sides + c*(H_players/dec) + e*(policy_ce/dec) + trend
X = np.column_stack([np.ones(len(st)), 1 / gs, hp / dec, pce / dec, tr])
b, *_ = np.linalg.lstsq(X, g2, rcond=None)
print("  |g|^2 = a + b/sides + c*H_players/dec + e*policy_ce/dec + trend:", np.round(b, 1))
