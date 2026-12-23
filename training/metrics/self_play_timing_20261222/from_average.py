# What a start from the averaged weights changes (2026-12-23, after the match of the 0.998 average at step 7,000):
# the average's level by the switch, and the rounds from there to the small network's level.
import json

import numpy as np
from scipy.optimize import least_squares

RUNS = "C:/Users/momom2/wesnoth_runs/"
AVERAGE, LAST, TEACHERS = (0.5169, 102.6), (0.6345, 48.0), (0.09, 195.6)  # (KL from the players on the probe, Elo)
STEPS = np.array([7000.0, 10000.0, 15000.0, 24600.0])


def lines(path):
    return [json.loads(x) for x in open(RUNS + path, encoding="utf-8") if x.strip()]


# catchup.py's curve of the small network
m = [q for q in json.load(open(RUNS + "simple_loop/matches.json", encoding="utf-8")) if q["step"] <= 1027]
r, e, w = (np.array(x, float) for x in zip(*[(q["step"], q["elo"], q["se"] ** -2) for q in m]))
grid = np.arange(1028)
v = w * np.exp(-0.5 * ((r - grid[:, None]) / (12 + 0.08 * grid[:, None])) ** 2)
level = np.maximum.accumulate((v * e).sum(1) / v.sum(1))


def rounds_to_190(start):
    return int(np.argmax(level >= 190) - np.argmax(level >= start))


for s in (110, 120, 130, 140, 150, 155, 160, 170, 180):
    n = rounds_to_190(s)
    print(f"from +{s}: {n} rounds to +190, {n / 12.4 / 7:.1f} to {n / 10 / 7:.1f} weeks at 12.4 to 10 rounds a day")

# teach_proj.py's forms, on the steps' own games in means of 100 steps, to step 7,000
log = [q for q in lines("large_network/teaching/log.jsonl") if q["step"] <= 7000]
S, D, K = (np.array(x, float) for x in zip(*[(q["step"], q["decisions"], q["teacher_kl"]) for q in log]))
forms = {
    "exponential to a floor": (lambda p, t: p[0] + p[1] * np.exp(-t / p[2]), [0.6, 1.5, 1500.0]),
    "power law to a floor": (lambda p, t: p[0] + p[1] * (t / 1000) ** -p[2], [0.3, 1.4, 0.8]),
    "power law to zero": (lambda p, t: p[0] * (t / 1000) ** -p[1], [1.6, 0.5]),
    "power law to the teachers' 0.09": (lambda p, t: 0.09 + p[0] * (t / 1000) ** -p[1], [1.5, 0.6]),
}
falls = []
for low in (2001, 3001):
    x, y, s = [], [], []
    for a in range(low, 6902, 100):
        k = (S >= a) & (S < a + 100)
        mean = np.average(K[k], weights=D[k])
        x.append(a + 49.5)
        y.append(mean)
        s.append(np.sqrt(((D[k] * (K[k] - mean)) ** 2).sum()) / D[k].sum())
    x, y, s = map(np.array, (x, y, s))
    for name, (f, start) in forms.items():
        at = f(least_squares(lambda p, f=f, x=x, y=y, s=s: (f(p, x) - y) / s, start, max_nfev=20000).x, STEPS)
        falls.append(at[0] - at[1:])
        print(f"fitted from step {low}, {name}: the KL falls by {', '.join(f'{d:.3f}' for d in falls[-1])} from step 7,000 to "
              "10,000, 15,000 and 24,600")
falls = np.array(falls)
flat, steep = ((b[1] - a[1]) / (a[0] - b[0]) for a, b in ((AVERAGE, TEACHERS), (LAST, AVERAGE)))
print(f"Elo a nat: {flat:.0f} from the average to the teachers' point, {steep:.0f} between the two matches of step 7,000")
for i, step in ((1, "15,000"), (2, "24,600")):
    low, high = AVERAGE[1] + falls[:, i].min() * flat, min(TEACHERS[1], AVERAGE[1] + falls[:, i].max() * steep)
    middle = AVERAGE[1] + np.median(falls[:, i]) * (flat + steep) / 2
    print(f"the average at step {step}: about {middle:+.0f}, between {low:+.0f} and {high:+.0f}; from the middle "
          f"{rounds_to_190(min(middle, 189)) if middle < 190 else 0} rounds to +190")
gap = {q["step"]: q["teacher_kl"] for q in lines("large_network/teaching/probe.jsonl")}
gaps = [gap[q["step"]] - q["teacher_kl"] for q in lines("large_network/teaching/probe_ema.jsonl")
        if q["decay"] == 0.998 and 6200 <= q["step"] <= 7000]
print("KL of the last weights less the average's, steps 6,200 to 7,000:", " ".join(f"{g:.3f}" for g in gaps), f"mean {np.mean(gaps):.3f}")
