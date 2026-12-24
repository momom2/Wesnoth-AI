# What a start from the averaged weights changes (2026-12-23): the average's level by the switch, and the rounds from
# there to within 5 Elo of the small network's level, with every error carried through by drawing it.
#
#     python from_average.py [LAST]       from the run as it stood at step LAST, a leg's end (7000 unless given)
import json
import sys

import numpy as np
import psutil
from scipy.optimize import least_squares

psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
RUNS = "C:/Users/momom2/wesnoth_runs/"
TEACHERS = (0.090, 195.6)       # KL from the players on the probe, Elo sampling: the small networks themselves
AVERAGE = {7000: (102.6, 12.8)}  # the average's matches: step 7,000's, played beside the leg's own; the legs' own after it
RULES = (22.0, 19.5)            # the same network's match after round 609's rules less the one before
DRAWS = 4000
LAST = int(sys.argv[1]) if len(sys.argv) > 1 else 7000
rng = np.random.default_rng(0)


def lines(path):
    return [json.loads(x) for x in open(RUNS + path, encoding="utf-8") if x.strip()]


# 1. The average's KL from the players: its own rows give the pace now, the last weights' log the form of the fall.
rows = [q for q in lines("large_network/teaching/probe_ema.jsonl") if q["decay"] == 0.998 and LAST - 1000 <= q["step"] <= LAST]
x, y = np.array([[q["step"], q["teacher_kl"]] for q in rows], float).T
pace = -np.polyfit(x / 1000, y, 1)[0]
print(f"the average's KL: {y[-1]:.4f} at step {LAST:,}, falling {pace:.4f} a leg over steps {LAST - 1000:,} to {LAST:,}")
log = [q for q in lines("large_network/teaching/log.jsonl") if q["step"] <= LAST]
S, D, K = (np.array(v, float) for v in zip(*[(q["step"], q["decisions"], q["teacher_kl"]) for q in log]))
forms = [(lambda p, t: p[0] + p[1] * np.exp(-t / p[2]), [0.6, 1.5, 1500.0]),
         (lambda p, t: p[0] + p[1] * (t / 1000) ** -p[2], [0.3, 1.4, 0.8]),
         (lambda p, t: p[0] * (t / 1000) ** -p[1], [1.6, 0.5]),
         (lambda p, t: 0.09 + p[0] * (t / 1000) ** -p[1], [1.5, 0.6])]
legs = {step: [] for step in (LAST + 1000, 15000, 24600)}   # a fall from step LAST, in legs of the pace now
for low in (2001, 3001):
    ks = [(S >= a) & (S < a + 100) for a in range(low, LAST - 98, 100)]
    t = np.arange(low, LAST - 98, 100) + 49.5
    mean = np.array([np.average(K[k], weights=D[k]) for k in ks])
    err = np.array([np.sqrt(((D[k] * (K[k] - m)) ** 2).sum()) / D[k].sum() for k, m in zip(ks, mean)])
    for f, start in forms:
        p = least_squares(lambda p, f=f: (f(p, t) - mean) / err, start, max_nfev=20000).x
        for step, got in legs.items():
            got.append((f(p, float(LAST)) - f(p, float(step))) / (f(p, LAST - 1000.0) - f(p, float(LAST))))
for step, got in legs.items():
    print(f"by step {step:,} it falls {pace * min(got):.3f} to {pace * max(got):.3f} more (eight fits, median {pace * np.median(got):.3f})")

# 2. A KL's worth: Elo = the teachers' less A (KL - theirs) ^ B, through the legs' matches and the average's.
probe = {q["step"]: q["teacher_kl"] for q in lines("large_network/teaching/probe.jsonl")}
ends = [q for q in json.load(open(RUNS + "large_network/teaching/legs.json", encoding="utf-8")) if 3000 <= q["step"] <= LAST]
played = [(np.mean([probe[s] for s in range(q["step"] - 200, q["step"] + 1, 100)]), q["elo"], q["se"])
          for q in ends if "weights" not in q]              # the last weights'; the average's lines name it
AVERAGE.update({q["step"]: (q["elo"], q["se"]) for q in ends if "weights" in q})
own = {q["step"]: q["teacher_kl"] for q in lines("large_network/teaching/probe_ema.jsonl") if q["decay"] == 0.998}
gap = float(np.mean([probe[q["step"]] - q["teacher_kl"] for q in rows if q["step"] > LAST - 1000]))
kl, elo, se = np.array([*played, *((own[step], *AVERAGE[step]) for step in sorted(AVERAGE))]).T


def worth(e):
    """The map through the matches `e` as they are (their readings, or a draw of them)."""
    a, b = least_squares(lambda p: (TEACHERS[1] - p[0] * (kl - TEACHERS[0]) ** p[1] - e) / se, [330.0, 1.4]).x
    return lambda k: TEACHERS[1] - a * np.maximum(k - TEACHERS[0], 0.0) ** b


m = worth(elo)
print(f"the map gives {m(kl[-1]):+.0f} at the average's KL, {(m(kl[-1] - 0.05) - m(kl[-1])) / 0.05:.0f} Elo a nat there")

# 3. The small network's climb, in the rules it plays under since round 609.
match = [q for q in json.load(open(RUNS + "simple_loop/matches.json", encoding="utf-8")) if q["step"] <= 1027]
r, e, s = (np.array(v, float) for v in zip(*[(q["step"], q["elo"], q["se"]) for q in match]))
grid = np.arange(4000.0)


def climb(e, shift, smooth):
    """The level after each round of `grid`, the matches before round 609 moved by the shift."""
    moved = np.where(r < 609, e + shift, e)
    if smooth:
        p = least_squares(lambda p: (p[0] + p[1] * (1 - np.exp(-r / p[2])) - moved) / s, [70.0, 130.0, 250.0],
                          bounds=([0, 10, 20], [150, 300, 3000])).x
        return p[0] + p[1] * (1 - np.exp(-grid / p[2]))
    v = np.exp(-0.5 * ((r - grid[:1028, None]) / (12 + 0.08 * grid[:1028, None])) ** 2) / s ** 2
    return np.maximum.accumulate((v * moved).sum(1) / v.sum(1))


def rounds(curve, start, goal=190.0):
    """Rounds from one level to the other; endless where the curve does not get there."""
    if start >= goal:
        return 0.0
    return float(np.argmax(curve >= goal) - np.argmax(curve >= start)) if curve[-1] >= goal else np.inf


for smooth in (True, False):
    c = [climb(e, shift, smooth) for shift in (0.0, RULES[0])]
    for start in (110, 140, 157):
        print(f"{'a smooth climb' if smooth else 'the local mean'}: from +{start} to +190 "
              f"{rounds(c[0], start):.0f} rounds, {rounds(c[1], start):.0f} with the rules' {RULES[0]:.0f} Elo counted")

# 4. All of it drawn together.
def quantiles(v, form):
    return " ".join(form.format(q) for q in np.quantile(v, (0.1, 0.5, 0.9), method="nearest"))


for step in (LAST + 1000, 15000, 24600):
    level, weeks, slowed = ({"the average": [], "the last weights": []} for _ in range(3))
    for _ in range(DRAWS):
        m = worth(rng.normal(elo, se))
        k = y[-1] - pace * rng.normal(1, 0.1) * rng.choice(legs[step])
        curve = climb(rng.normal(e, s), rng.normal(*RULES), rng.random() < 0.5) if step == 15000 else None
        a_day, share = rng.uniform(10, 12.4), rng.uniform(0.6, 0.8)
        for who, more in (("the average", 0.0), ("the last weights", gap)):
            level[who].append(float(m(k + more)))
            if curve is not None:
                weeks[who].append(rounds(curve, level[who][-1]) / a_day / 7)
                slowed[who].append(weeks[who][-1] / share)
    for who in level:
        print(f"step {step:,}, {who}: level (10%, 50%, 90%) {quantiles(level[who], '{:+.0f}')}, spread {np.std(level[who]):.0f}"
              + (f"; weeks to +190 {quantiles(weeks[who], '{:.1f}')}, at the pace of the win estimate as it stands "
                 f"{quantiles(slowed[who], '{:.1f}')}" if weeks[who] else ""))
    if weeks["the average"]:
        last, average = np.array(weeks["the last weights"]), np.array(weeks["the average"])
        some = np.isfinite(average)
        print(f"  weeks the average saves: {quantiles(last[some] - average[some], '{:.1f}')} "
              f"({some.mean():.0%} of the draws, those where it gets there)")
