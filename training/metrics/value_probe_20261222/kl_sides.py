"""Is the copying slowing? The averages' KL from the players on the 56 held-out game-sides of value_probe.py's first
seven groups, paired by game-side; what the next legs take off it, by three forms of the fall; and the Elo that goes
with it, by one curve through every match whose network was read here.

    python kl_sides.py [LAST]       the 0.998 averages of steps 7,000 to LAST (10000 unless given), each read into
                                    wesnoth_runs/value_probe_20261222/ema0998_<step>_a

+- is one standard error over the games drawn again. The matches' own errors are in the curve's fit, and not in the
errors of the KL.
"""
import glob
import json
import sys

import numpy as np
from rows import D
from scipy.optimize import least_squares

LAST = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
STEPS = list(range(7000, LAST + 1, 1000))
AHEAD = (LAST + 1000, LAST + 2000, 15000, 24540)            # 24,540: about where the stored games run out
LEGS = "C:/Users/momom2/wesnoth_runs/large_network/teaching/legs.json"
SMALL = ("small_1024_a", 195.6)                             # the network that played round 1024, and its matches' mean
AVERAGE_7000 = (102.6, 12.8)                                # played beside that leg's own match, and not in legs.json


def sides(name):
    """{game-side: (the sum of the KL over its decisions, their number)}: the real decisions, as value_probe reads."""
    out = {}
    for f in sorted(glob.glob(D + name + "/group_*.npz")):
        d = np.load(f)
        for i, side in enumerate(d["names"]):
            m = d["meta"][d["side"] == i]
            real = m[:, 11] == 0
            out[str(side)] = (m[real, 4] - m[real, 3]).sum(), real.sum()
    return out


def forms(kl, floor):
    """The KL at a step by each form of the fall through the averages' readings `kl`."""
    x, ln = np.log(np.array(STEPS) / LAST), np.log
    b, a = np.polyfit(x, ln(kl), 1)
    b2, a2 = np.polyfit(x, ln(kl - floor), 1)
    falls = -np.diff(kl)
    keep = min(0.97, max(0.0, falls[-1] / falls[0])) ** (1 / (len(falls) - 1))  # of one leg's fall, the next one's
    return {"a power of the steps": lambda s: np.exp(a + b * ln(s / LAST)),
            "the same, down to the small network's": lambda s: floor + np.exp(a2 + b2 * ln(s / LAST)),
            f"each leg {keep:.2f} of the one before": lambda s: kl[-1] - falls[-1] * keep * (
                1 - keep ** ((s - LAST) / 1000)) / (1 - keep)}


raw = {3000: "large_3000_a", 6000: "large_6000_a"}          # the last weights of two steps, read on the same games
names = [*raw.values(), *(f"ema0998_{s}_a" for s in STEPS), SMALL[0]]
read = {n: sides(n) for n in names}
common = sorted(set.intersection(*(set(v) for v in read.values())))
draws = np.random.default_rng(0).integers(0, len(common), (4000, len(common)))
table = {n: np.array([v[s] for s in common], float) for n, v in read.items()}
mean = {n: t[:, 0].sum() / t[:, 1].sum() for n, t in table.items()}
boot = {n: t[draws, 0].sum(1) / t[draws, 1].sum(1) for n, t in table.items()}
print(f"{len(common)} game-sides, {int(table[names[0]][:, 1].sum())} decisions")
for before, n in zip([None, *names], names):
    less = (f"; less the average before {mean[n] - mean[before]:+.4f} +- {(boot[n] - boot[before]).std():.4f}"
            if n.startswith("ema") and str(before).startswith("ema") else "")
    print(f"  {n:16} KL {mean[n]:.4f} +- {boot[n].std():.4f}{less}")

played = {q["step"]: (q["elo"], q["se"]) for q in json.load(open(LEGS, encoding="utf-8"))}
played[7000] = AVERAGE_7000
floor = mean[SMALL[0]]
gap = np.array([mean[n] - floor for n in names[:-1]])
elo, se = np.array([played[s] for s in (*raw, *STEPS)]).T
fit = least_squares(lambda p: (SMALL[1] - p[0] * gap ** p[1] - elo) / se, [400.0, 1.4])
a, b = fit.x
print(f"Elo = {SMALL[1]} - {a:.0f} (KL - {floor:.4f})^{b:.2f}, through {len(gap)} matches, chi2 {2 * fit.cost:.1f}: "
      f"{SMALL[1] - a * gap[-1] ** b:+.0f} at step {LAST:,}, where a nat is worth {a * b * gap[-1] ** (b - 1):.0f}")
kl = np.array([mean[f"ema0998_{s}_a"] for s in STEPS])
for name, at in forms(kl, floor).items():
    print(f"  {name}: " + "; ".join(
        f"step {s:,}: KL {at(s):.3f}, {SMALL[1] - a * max(at(s) - floor, 0) ** b:+.0f}" for s in AHEAD))
