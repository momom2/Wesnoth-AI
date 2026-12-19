"""v6: the line that holds a false proposal over both decays to 2.5%, for
the registered form (F1) and for F6, and the power it leaves; in the base
null and with u rising 2.3e-6 a step."""
import numpy as np
from scipy import stats

from vcommon import COEF
from vsim import DECAYS, run_batches

FORMS = ("F1", "F6")


def stats_of(sims):
    """Per form and decay: (estimate, reported SE) under the null."""
    out = {}
    for decay in DECAYS:
        z = sims[decay]
        n = z["d"].shape[1]
        for name, centre in (("F1", z["ubar"][:, None]), ("F6", z["ema_u"])):
            adj = z["d"] - COEF * (z["uP"] - centre)
            out[(name, decay)] = (adj.mean(1), adj.std(1, ddof=1) / np.sqrt(n))
    return out


base = stats_of(run_batches(31, 8000))
drift = stats_of(run_batches(32, 4000, drift=2.3e-6))
for name in FORMS:
    print(f"== {name}")
    for line in (2.1314, 2.25, 2.30, 2.35, 2.40, 2.50):
        p = 1 - stats.t.cdf(line, 15)
        row = []
        for label, st in (("base", base), ("u +2.3e-6", drift)):
            f = [st[(name, d)][0] > line * st[(name, d)][1] for d in DECAYS]
            row.append(f"{label}: {f[0].mean() * 100:.1f}/{f[1].mean() * 100:.1f}/either {(f[0] | f[1]).mean() * 100:.1f}%")
        pw = []
        for dl in (0.01, 0.02, 0.03):
            f = [base[(name, d)][0] + dl > line * base[(name, d)][1] for d in DECAYS]
            pw.append(f"{dl}: {f[0].mean():.2f}/{f[1].mean():.2f}")
        print(f"  line {line:.4f} (t15 one-sided {p * 100:.2f}%): " + "; ".join(row) + "; power (constant benefit) "
              + ", ".join(pw))
