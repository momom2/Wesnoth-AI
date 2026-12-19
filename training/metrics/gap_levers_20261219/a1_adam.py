"""Item 3 (and a second reading of item 2): what Adam's own update sizes say
about signal and noise.

The optimizer is torch.optim.Adam with betas (0.9, 0.999), eps 1e-8, no
weight decay, maximize (tools/pg_teach.py:344, tools/pg_adam_step.py:49);
update = lr * m_hat / (sqrt(v_hat) + eps). So S_t = (update_norm_t / lr_t)^2
= sum_i m_hat_i^2 / v_hat_i, a sum over coordinates.
- At step 1, m_hat = g and v_hat = g^2: S_1 = the number of coordinates whose
  gradient is well above eps (N_eff).
- If successive gradients were independent noise, E sum m^2 = 0.01 sum_k 0.81^k
  E|g_{t-k}|^2 and v tracks the long-run mean square: S/N = 0.0526 at a
  steady state; a gradient that repeats (signal) gives S/N -> 1.
- m_t = 0.9 m_{t-1} + 0.1 g_t, so S_t - 0.81 S_{t-1} = 0.01 W_t + 0.18 C_t,
  W_t = sum g_t^2/v (the step's whitened energy), C_t = m_{t-1}.g_t / v
  (the new gradient against the momentum, whitened). If every coordinate's
  share of the energy is steady, W_t = N grad_norm_t^2 / V_t, V_t the same
  bias-corrected average of grad_norm^2 that v is of g^2. Regressing
  S_t - 0.81 S_{t-1} on grad_norm_t^2 / V_t estimates N (slope / 0.01) and
  the mean of C_t (intercept / 0.18), without taking N from elsewhere."""
import numpy as np

from a1_common import MODULES, log_table

t = log_table()
s, lr, U, G = t["step"], t["lr"], t["update_norm"], t["grad_norm"]
B1, B2 = 0.9, 0.999
n = len(s)
rng = np.random.default_rng(20261219)

# ---- N_eff at step 1, per module ----
print("== A. Coordinates with a gradient well above eps at step 1 (S_1 = (update/lr)^2) ==")
N1 = {}
for m in ("total",) + MODULES:
    u1 = U[0] if m == "total" else t["u_" + m][0]
    N1[m] = (u1 / lr[0]) ** 2
    print(f"  {m:15s} {N1[m]:14,.0f}")
print("  registered: 159,959,355 parameters in all; the trunk's 12 layers about 151.0M"
      " (docs/large_network_prereg_20261204.md:67-72)")
s2 = (U[1] / lr[1]) ** 2
print(f"  step 2: S_2/N_eff = {s2 / N1['total']:.3f} (0.50 if g_1, g_2 were independent with equal energy, 1.00 if equal)")

# ---- the independent-noise prediction from the grad_norm series ----
G2 = G ** 2
M = np.zeros(n)
V = np.zeros(n)
m_acc = v_acc = 0.0
for i in range(n):
    m_acc = B1 * B1 * m_acc + (1 - B1) ** 2 * G2[i]          # E sum m^2 if the g's are independent
    v_acc = B2 * v_acc + (1 - B2) * G2[i]
    stp = i + 1
    M[i] = m_acc / (1 - B1 ** stp) ** 2
    V[i] = v_acc / (1 - B2 ** stp)
S = (U / lr) ** 2
St = (t["u_trunk"] / lr) ** 2
print("\n== B. S/N against the independent-noise value (windows of 500 steps) ==")
print("  r2 = mean S / N; pred = mean of N*M_t/V_t / N (independent noise, the logged grad_norm's own"
      " profile); R = r2 / pred (1: independent; above: gradients repeat; below: successive ones cancel)")
print("  window        r2(N=N_eff)  r2(N=1.60e8)  r2 trunk(N_eff)  r2 trunk(1.512e8)  pred    R(N_eff)  R(1.60e8)  R trunk")
for a in list(range(101, 4925, 500)):
    b = min(a + 499, 4925)
    sel = (s >= a) & (s <= b)
    pred = float(np.mean(M[sel] / V[sel]))
    r_e = S[sel].mean() / N1["total"]
    r_r = S[sel].mean() / 1.5995935e8
    rt_e = St[sel].mean() / N1["trunk"]
    rt_r = St[sel].mean() / 1.512e8
    print(f"  {a:5d}-{b:5d}   {r_e:9.4f}   {r_r:10.4f}   {rt_e:12.4f}   {rt_r:14.4f}   {pred:.4f}  {r_e/pred:7.3f}"
          f"  {r_r/pred:8.3f}  {rt_e/pred:7.3f}")
print("  (pred is 0.0526 at a steady state; it differs where grad_norm trends or varies over the momentum's span)")

# ---- C. self-calibrated: S_t - 0.81 S_{t-1} on grad_norm^2/V ----
print("\n== C. S_t - 0.81 S_{t-1} = 0.01 N x_t + 0.18 C, x_t = grad_norm_t^2 / V_t (windows of 1,000 steps; total"
      " and trunk) ==")


def reg(sel, SS):
    idx = np.flatnonzero(sel)
    idx = idx[idx > 0]
    y = SS[idx] - B1 * B1 * SS[idx - 1]
    x = G2[idx] / V[idx]
    X = np.column_stack([np.ones(len(idx)), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    # moving-block bootstrap, blocks of 20 steps
    bl = 20
    nb = len(idx) // bl
    bs = []
    for _ in range(1000):
        st = rng.integers(0, len(idx) - bl + 1, nb)
        take = np.concatenate([np.arange(q, q + bl) for q in st])
        bb, *_ = np.linalg.lstsq(X[take], y[take], rcond=None)
        bs.append(bb)
    bs = np.array(bs)
    return beta, bs.std(axis=0), float(np.mean(y)), float(np.mean(x)), float(np.mean(SS[idx]))


for a, b in ((1001, 2000), (2001, 3000), (3001, 4000), (3926, 4925)):
    sel = (s >= a) & (s <= b)
    for lab, SS, Nref in (("total", S, N1["total"]), ("trunk", St, N1["trunk"])):
        beta, se, my, mx, mS = reg(sel, SS)
        Nhat = beta[1] / 0.01
        C = beta[0] / 0.18
        W = Nhat * mx
        print(f"  {a}-{b} {lab}: N_hat {Nhat:,.0f} ± {se[1]/0.01:,.0f} (step 1: {Nref:,.0f});"
              f" mean C {C:,.0f} ± {se[0]/0.18:,.0f}; mean S {mS:,.0f}; mean W {W:,.0f};"
              f" C / W {C / W:+.4f}; S / W {mS / W:.4f}")
print("  (C / W: the new gradient's whitened projection on the momentum, over its own whitened energy;"
      " 0 for independent noise)")

# ---- D. what S/N says in the steady-state reading ----
print("\n== D. Steady-state reading: with lag-j correlations rho_j of the whitened gradients,"
      " S/W = 0.0526 (1 + 2 sum_j 0.9^j rho_j) ==")
for a, b in ((1001, 2000), (2001, 3000), (3001, 4000), (3926, 4925)):
    sel = (s >= a) & (s <= b)
    for lab, SS, N in (("total, N_eff", S, N1["total"]), ("total, 1.60e8", S, 1.5995935e8),
                       ("trunk, N_eff", St, N1["trunk"]), ("trunk, 1.512e8", St, 1.512e8)):
        W = N * float(np.mean(G2[sel] / V[sel]))
        q = float(np.mean(SS[sel])) / W
        summ = (q / (0.01 / 0.19) - 1) / 2
        print(f"  {a}-{b} {lab:15s}: S/W {q:.4f}, sum_j 0.9^j rho_j {summ:+.3f}"
              f" (a gradient that repeats with a share f of the energy gives +9 f)")

# ---- E. per-module update norms and their ratios ----
print("\n== E. Update norms by module: means over windows, and r = update/(lr sqrt(N_eff)) ==")
hdr = "  window      " + " ".join(f"{m[:10]:>10s}" for m in ("total",) + MODULES)
print(hdr)
for a, b in ((101, 1000), (1001, 2000), (2001, 3000), (3001, 4000), (4001, 4925)):
    sel = (s >= a) & (s <= b)
    vals = [np.sqrt(np.mean(U[sel] ** 2))] + [np.sqrt(np.mean(t["u_" + m][sel] ** 2)) for m in MODULES]
    print(f"  {a:4d}-{b:4d}  " + " ".join(f"{v:10.5f}" for v in vals))
for a, b in ((101, 1000), (1001, 2000), (2001, 3000), (3001, 4000), (4001, 4925)):
    sel = (s >= a) & (s <= b)
    vals = [np.sqrt(np.mean(S[sel]) / N1["total"])] + \
           [np.sqrt(np.mean((t["u_" + m][sel] / lr[sel]) ** 2) / N1[m]) if N1[m] > 0 else np.nan for m in MODULES]
    print(f"  r {a:4d}-{b:4d}" + " ".join(f"{v:10.4f}" for v in vals))
print("  (r = 0.229 for independent noise at a steady state, 1 for a gradient that repeats)")
sel = s > 1000
print("\n  update_norm against group size (steps 1,001-4,925), and the step's share of the energy x_t:")
B = t["decisions"]
for lo, hi in ((0, 400), (400, 700), (700, 1000), (1000, 1400), (1400, 2000), (2000, 2700)):
    mm = sel & (B >= lo) & (B < hi)
    print(f"    B {lo:4d}-{hi:4d}: {mm.sum():4d} steps, rms update {np.sqrt(np.mean(U[mm]**2)):.4f},"
          f" mean x {np.mean(G2[mm]/V[mm]):.2f}")
print(f"\n  rms update over steps 4,726-4,925: {np.sqrt(np.mean(U[s > 4725] ** 2)):.4f};"
      f" a coordinate's rms step lr*r: {1e-4 * np.sqrt(np.mean(S[s > 4725]) / N1['total']):.2e}")
