"""Item 3, the bound: the trunk's r^2 = mean S / N with block-bootstrap
errors, against the independent-noise benchmarks, and the share f of a
step's whitened energy that persists over the momentum's span.

Per coordinate, E[m^2] = mu^2 + Var(m) >= mu^2 and v ~ mu^2 + sigma^2 (the
mean square over v's span), so f = mu^2/v <= E[m^2/v]: f <= r^2 needs no
model of the noise. Against the independent-noise value p (0.0526 at a
steady state, or the profile-aware pred of a1_adam), r^2 = (1-f) p + f gives
the point reading f = (r^2 - p)/(1 - p)."""
import numpy as np

from a1_common import log_table

t = log_table()
s, lr, G = t["step"], t["lr"], t["grad_norm"]
St = (t["u_trunk"] / lr) ** 2
N_EFF, N_REG = 139_510_596.0, 151.0e6          # a1_adam section A; docs/large_network_prereg_20261204.md:67-69
rng = np.random.default_rng(20261219)
G2 = G ** 2
n = len(s)
M = np.zeros(n)
V = np.zeros(n)
ma = va = 0.0
for i in range(n):
    ma = 0.81 * ma + 0.01 * G2[i]
    va = 0.999 * va + 0.001 * G2[i]
    M[i] = ma / (1 - 0.9 ** (i + 1)) ** 2
    V[i] = va / (1 - 0.999 ** (i + 1))
pred = M / V


def stats(idx):
    r2 = St[idx].mean() / N_EFF
    p = pred[idx].mean()
    return r2, p


print("window        r2 trunk (N_eff) ± SE    p_steady  p_profile   f point (steady)  f point (profile)  f bound r2 (97.5%)"
      "   noise/signal >= ")
for a, b in ((1001, 2000), (2001, 3000), (3001, 4000), (3926, 4925), (2001, 4925)):
    idx = np.flatnonzero((s >= a) & (s <= b))
    r2, p = stats(idx)
    L = len(idx)
    bs = []
    for _ in range(2000):
        st = rng.integers(0, L - 50 + 1, L // 50 + 1)
        take = idx[np.concatenate([np.arange(q, q + 50) for q in st])[:L]]
        bs.append(St[take].mean() / N_EFF)
    bs = np.array(bs)
    se = bs.std()
    hi = np.percentile(bs, 97.5)
    f_s = (r2 - 0.0526) / (1 - 0.0526)
    f_p = (r2 - p) / (1 - p)
    print(f"  {a}-{b}   {r2:.4f} ± {se:.4f}          0.0526    {p:.4f}      {f_s:+.4f}           {f_p:+.4f}"
          f"            {hi:.4f}              {(1 - hi) / hi:.0f}")
print("\nsensitivity of the bound to the count of live coordinates (window 3,926-4,925):")
idx = np.flatnonzero(s >= 3926)
for lab, N in (("N_eff (step 1)", N_EFF), ("151.0M (the layers)", N_REG), ("0.7 N_eff (30% dead)", 0.7 * N_EFF),
               ("0.5 N_eff (half dead)", 0.5 * N_EFF)):
    r2 = St[idx].mean() / N
    print(f"  {lab:24s}: r2 {r2:.4f}; f <= {r2:.3f}; noise/signal >= {(1 - r2) / r2:.0f};"
          f" point reading against 0.0526 {(r2 - 0.0526) / 0.9474:+.4f}")
print("\nv's lag: the bias-corrected 1,000-step average of grad_norm^2 over its last 100 steps' mean,"
      " median over steps 3,926-4,925:", round(float(np.median([V[i] / G2[max(0, i - 99):i + 1].mean()
                                                              for i in idx])), 3))
