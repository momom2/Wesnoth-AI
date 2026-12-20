"""Verifier's recomputation (v1) of A1/A2/A3's key numbers from this folder's
copies of log.jsonl and probe.jsonl. Plain python + numpy, no torch, no repo
import. Independent code: shares nothing with the a1_/a2_/a3_ scripts."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = [json.loads(x) for x in (HERE / "log.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
prs = [json.loads(x) for x in (HERE / "probe.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
CUT = 4925
R = [r for r in rows if r["step"] <= CUT]
st = np.array([r["step"] for r in R], float)
kl = np.array([r["teacher_kl"] for r in R])
dec = np.array([r["decisions"] for r in R], float)
gs = np.array([r["game_sides"] for r in R], float)
gn = np.array([r["grad_norm"] for r in R])
un = np.array([r["update_norm"] for r in R])
ut = np.array([r["update_norms"]["trunk"] for r in R])
lr = np.array([r["lr"] for r in R])
vce = np.array([r["value_ce"] for r in R])
print("rows", len(rows), "cut rows", len(R), "contiguous", bool(np.all(np.diff(st) == 1)))
print("decisions taught to 4925:", int(dec.sum()))


def win(a, b, x=kl):
    m = (st >= a) & (st <= b)
    return float(np.sum(x[m] * dec[m]) / np.sum(dec[m]))


print("\n[A] windows (decision-weighted teacher_kl)")
for a, b in [(901, 1100), (1901, 2100), (2901, 3100), (3901, 4100), (3726, 3925), (4326, 4525), (4526, 4725), (4726, 4925)]:
    print(f"  {a}-{b}: {win(a, b):.4f}")
print("  4726-4925 minus 3726-3925:", round(win(4726, 4925) - win(3726, 3925), 4))
print("  100-step blocks from 4001:", [round(win(a, min(a + 99, CUT)), 3) for a in range(4001, 4926, 100)])

rng = np.random.default_rng(1)


def wls(X, y, w):
    W = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)
    return beta


def slope(a, b, adjust):
    m = (st >= a) & (st <= b)
    s, y, w = st[m], kl[m], dec[m]
    X = [np.ones_like(s), (s - s.mean()) / 1000.0]
    if adjust:
        X += [np.log(dec[m] / gs[m]), (gs[m] < 4).astype(float)]
    X = np.column_stack(X)
    b0 = wls(X, y, w)[1]
    n = len(s)
    nb = n // 50
    bs = []
    for _ in range(400):
        idx = np.concatenate([np.arange(k * 50, k * 50 + 50) for k in rng.integers(0, nb, nb)])
        bs.append(wls(X[idx], y[idx], w[idx])[1])
    return b0, float(np.std(bs))


print("\n[B] slope a 1,000 steps (weighted LS, block bootstrap 50)")
for a, b in [(2926, 3925), (3426, 4425), (3926, 4925), (4426, 4925)]:
    r0 = slope(a, b, False)
    r1 = slope(a, b, True)
    print(f"  {a}-{b}: raw {r0[0]:+.4f} ± {r0[1]:.4f}   length-adj {r1[0]:+.4f} ± {r1[1]:.4f}")

# 100-step block means, placed at block's last step
ends = np.arange(1100, 4901, 100)


def blocks(last):
    e = ends[ends <= last]
    return e.astype(float), np.array([win(x - 99, x) for x in e])


def fit_exp(x, y):
    best = None
    for tau in np.linspace(200, 6000, 2901):
        X = np.column_stack([np.ones_like(x), np.exp(-x / tau)])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        rss = float(np.sum((X @ beta - y) ** 2))
        if best is None or rss < best[0]:
            best = (rss, tau, beta)
    rss, tau, beta = best
    return dict(floor=beta[0], tau=tau, rms=np.sqrt(rss / len(x)),
                at5000=beta[0] + beta[1] * np.exp(-5000 / tau),
                slope4800=-beta[1] / tau * np.exp(-4800 / tau) * 1000)


def fit_pow(x, y, free=True):
    best = None
    for p in np.linspace(0.05, 4.0, 3951):
        X = np.column_stack([np.ones_like(x), x ** -p]) if free else (x ** -p)[:, None]
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        rss = float(np.sum((X @ beta - y) ** 2))
        if best is None or rss < best[0]:
            best = (rss, p, beta)
    rss, p, beta = best
    c, A = (beta[0], beta[1]) if free else (0.0, beta[0])
    return dict(floor=c, p=p, rms=np.sqrt(rss / len(x)), at5000=c + A * 5000 ** -p,
                slope4800=-A * p * 4800 ** (-p - 1) * 1000,
                win4726_4925=float(np.mean([c + A * s ** -p for s in np.arange(4726, 4926)])))


print("\n[C] fits to 100-step block means from 1,001")
for last in (4500, 4900):
    x, y = blocks(last)
    e = fit_exp(x, y)
    e["win4726_4925"] = float(np.mean([e["floor"] + (y[0] - e["floor"]) * 0 + 0 for _ in [0]]))  # placeholder
    pf = fit_pow(x, y, True)
    p0 = fit_pow(x, y, False)
    # exponential's window prediction
    X = np.column_stack([np.ones_like(x), np.exp(-x / e["tau"])])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    ewin = float(np.mean(beta[0] + beta[1] * np.exp(-np.arange(4726, 4926) / e["tau"])))
    print(f"  to {last}: exp floor {e['floor']:.3f} tau {e['tau']:.0f} rms {e['rms']:.4f} at5000 {e['at5000']:.3f} "
          f"slope4800 {e['slope4800']:+.3f} win4726-4925 {ewin:.4f}")
    print(f"           pow-free floor {pf['floor']:.3f} p {pf['p']:.2f} rms {pf['rms']:.4f} at5000 {pf['at5000']:.3f} "
          f"slope4800 {pf['slope4800']:+.3f} win {pf['win4726_4925']:.4f}")
    print(f"           pow-0 p {p0['p']:.2f} rms {p0['rms']:.4f} at5000 {p0['at5000']:.3f} slope4800 {p0['slope4800']:+.3f} "
          f"win {p0['win4726_4925']:.4f}")
print("  logged window 4726-4925 (unweighted mean of per-step? no: decision-weighted):", round(win(4726, 4925), 4))

print("\n[D] |g|^2 by game-sides")
g2 = gn ** 2
for a, b in [(3501, 4926), (2001, 4926)]:
    m = (st >= a) & (st <= min(b, CUT))
    out = []
    for k in (1, 2, 3, 4):
        mk = m & (gs == k)
        out.append(f"{k}:n={mk.sum()} mean={g2[mk].mean():.1f} med={np.median(g2[mk]):.1f}")
    print(f"  {a}-{b}: " + "  ".join(out))
m4 = (st >= 3501) & (gs == 4)
for lo, hi in [(0, 400), (400, 700), (700, 1000), (1000, 1500), (1500, 2600)]:
    mk = m4 & (dec >= lo) & (dec < hi)
    print(f"  4-side 3501+: dec {lo}-{hi}: n={mk.sum()} mean |g|^2 {g2[mk].mean():.1f} median {np.median(g2[mk]):.1f}")
# A3's regression with trend, steps 2001-4925
m = st >= 2001
X = np.column_stack([np.ones(m.sum()), 1 / gs[m], 1 / dec[m], (st[m] - 3500) / 1000])
y = g2[m]
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
res = y - X @ beta
cov = np.linalg.inv(X.T @ X) * np.var(res, ddof=4)
print("  A3 OLS |g|^2 = a + b/sides + c/dec + trend:", np.round(beta, 1), "SE", np.round(np.sqrt(np.diag(cov)), 1))
# block bootstrap of the same
bs = []
idx_all = np.arange(m.sum())
nb = len(idx_all) // 50
for _ in range(400):
    idx = np.concatenate([np.arange(k * 50, k * 50 + 50) for k in rng.integers(0, nb, nb)])
    bb, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None)
    bs.append(bb)
print("  block-bootstrap SE:", np.round(np.std(bs, axis=0), 1))
# robust: without 1-side groups
mm = m & (gs > 1)
X2 = np.column_stack([np.ones(mm.sum()), 1 / gs[mm], 1 / dec[mm], (st[mm] - 3500) / 1000])
b2, *_ = np.linalg.lstsq(X2, g2[mm], rcond=None)
print("  same without 1-side groups:", np.round(b2, 1))
# medians fit: noise scale lower bound a <= 4 => b/4
print("  4-side median |g|^2 2001+:", round(float(np.median(g2[m & (gs == 4)])), 1),
      " mean:", round(float(np.mean(g2[m & (gs == 4)])), 1))

print("\n[E] Adam's normalised update r = update_norm / (lr sqrt N)")
N = 159_959_355
for a, b in [(1001, 2000), (2001, 3000), (3001, 4000), (4001, 4925), (3001, 4925)]:
    mk = (st >= a) & (st <= b)
    r_mean = float(np.mean(un[mk]) / (1e-4 * np.sqrt(N)))
    r_rms = float(np.sqrt(np.mean(un[mk] ** 2)) / (1e-4 * np.sqrt(N)))
    tr2 = float(np.mean((ut[mk] / 1e-4) ** 2) / 139_510_596)
    share = float(np.sum(ut[mk] ** 2) / np.sum(un[mk] ** 2))
    print(f"  {a}-{b}: mean update_norm {np.mean(un[mk]):.4f}  r(mean) {r_mean:.3f}  r(rms) {r_rms:.3f}  "
          f"trunk r^2 (N1=139.5M) {tr2:.4f}  trunk share of u^2 {share:.3f}")
print("  sqrt((1-b1)/(1+b1)) =", round(np.sqrt(0.1 / 1.9), 4))
# walk references at the observed step norm
u_obs = float(np.mean(un[(st >= 3926)]))
print(f"  observed mean update_norm 3926-4925: {u_obs:.4f}; naive sqrt(1000)*u = {np.sqrt(1000) * u_obs:.1f}; "
      f"momentum-corrected sqrt(1000*19)*u = {np.sqrt(1000 * 19) * u_obs:.1f}; lr sqrt(N T) = {1e-4 * np.sqrt(N * 1000):.1f}")
# |g|^2 trend (v's lag)
for a, b in [(2001, 3000), (3001, 4000), (4001, 4925)]:
    mk = (st >= a) & (st <= b)
    print(f"  mean |g|^2 {a}-{b}: {g2[mk].mean():.1f}  median {np.median(g2[mk]):.1f}")

print("\n[F] probe")
ps = np.array([p["step"] for p in prs], float)
pk = np.array([p["teacher_kl"] for p in prs])
pv = np.array([p["value_ce"] for p in prs])
pse = np.array([p["value_se"] for p in prs])
for s in (3000, 4000, 4500, 4600, 4700, 4800, 4900):
    i = np.where(ps == s)[0]
    if len(i):
        print(f"  probe {s}: teacher_kl {pk[i[0]]:.4f} value_ce {pv[i[0]]:.3f} value_se {pse[i[0]]:.3f}")
m = ps >= 2261
print("  value_ce since 2261: min", round(pv[m].min(), 3), "max", round(pv[m].max(), 3), "n", m.sum())
m = (ps >= 3000) & (ps % 100 == 0)
X = np.column_stack([np.ones(m.sum()), (ps[m] - 4000) / 1000])
b, *_ = np.linalg.lstsq(X, pk[m], rcond=None)
res = pk[m] - X @ b
d = np.diff(res)
print(f"  probe trend from 3000: slope {b[1]:+.4f}/1000, resid sd {res.std(ddof=2):.4f}, rms of successive diffs {np.sqrt(np.mean(d ** 2)):.4f}, "
      f"lag-1 corr {np.corrcoef(res[:-1], res[1:])[0, 1]:+.2f}, n {m.sum()}")
# tie to u_P (mean update_norm^2 over 20 steps up to and including the probe step's last step)
allst = np.array([r["step"] for r in rows], float)
allun = np.array([r["update_norm"] for r in rows])
uP = []
for s in ps[m]:
    k = (allst > s - 20) & (allst <= s)
    uP.append(float(np.mean(allun[k] ** 2)))
uP = np.array(uP)
X = np.column_stack([np.ones(m.sum()), (ps[m] - 4000) / 1000, uP])
b, *_ = np.linalg.lstsq(X, pk[m], rcond=None)
res = pk[m] - X @ b
cov = np.linalg.inv(X.T @ X) * np.sum(res ** 2) / (len(res) - 3)
print(f"  probe ~ trend + u_P (from 3000): coef on u_P {b[2]:.2f} ± {np.sqrt(cov[2, 2]):.2f}; mean u_P {uP.mean():.4f}; "
      f"10th pct {np.percentile(uP, 10):.4f}; coef*mean {b[2] * uP.mean():.3f}; coef*(mean-p10) {b[2] * (uP.mean() - np.percentile(uP, 10)):.3f}")

print("\n[G] per-decision minus per-step KL by 500-step window")
for a in range(2001, 4926, 500):
    b_ = min(a + 499, CUT)
    mk = (st >= a) & (st <= b_)
    print(f"  {a}-{b_}: per-dec {win(a, b_):.4f} per-step {kl[mk].mean():.4f} diff {win(a, b_) - kl[mk].mean():+.4f}")

print("\n[H] value_ce of the steps, 500-step windows from 2001")
for a in range(2001, 4926, 500):
    b_ = min(a + 499, CUT)
    print(f"  {a}-{b_}: {win(a, b_, vce):.4f}")
