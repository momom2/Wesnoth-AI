# At each step: the teaching's level and pace, and what self-play gained a day at that same level for the small network.
# Two starts: the latest weights, and the averages if they are worth +40 Elo (their gap on the probe; not tested in games).
import json
import math
import numpy as np
from scipy.optimize import least_squares

RUN = "C:/Users/momom2/wesnoth_runs/"
m = json.load(open(RUN + "simple_loop/matches.json", encoding="utf-8"))
r = np.array([q["step"] for q in m], float)
e = np.array([q["elo"] for q in m])
w = np.array([1 / q["se"] ** 2 for q in m])


def local(c, half):  # a local straight line: level and slope at round c
    k = np.abs(r - c) <= half
    x, y, v = r[k], e[k], w[k]
    xm = (v * x).sum() / v.sum()
    ym = (v * y).sum() / v.sum()
    s = (v * (x - xm) ** 2).sum()
    b = (v * (x - xm) * (y - ym)).sum() / s
    return ym + b * (c - xm), b, 1 / math.sqrt(s)


tab = [
    (c, *local(c, h))
    for c, h in (
        (32, 48),
        (64, 64),
        (96, 64),
        (128, 80),
        (160, 96),
        (208, 96),
        (256, 112),
        (320, 128),
        (416, 160),
        (512, 160),
        (608, 160),
        (704, 160),
    )
]
print("small network by round: level, Elo a round +- SE")
print("  " + "  ".join(f"{c}: {L:.0f}, {b:.2f}+-{s:.2f}" for c, L, b, s in tab))
lev = np.maximum.accumulate(np.array([t[1] for t in tab]))
rat = np.array([t[2] for t in tab])
log = {}
for text in open(RUN + "large_network/teaching/log.jsonl", encoding="utf-8"):
    if text.strip():
        q = json.loads(text)
        log[q["step"]] = (q["decisions"], q["teacher_kl"])
St = np.array(sorted(log))
D = np.array([log[s][0] for s in St], float)
K = np.array([log[s][1] for s in St])
last = int(St[-1])
X, Y, Z = [], [], []
for a in range(1001, last - 98, 100):
    k = (St >= a) & (St <= a + 99)
    n = D[k].sum()
    mm = (D[k] * K[k]).sum() / n
    X.append(a + 49.5)
    Y.append(mm)
    Z.append(math.sqrt(((D[k] * (K[k] - mm)) ** 2).sum()) / n)
X, Y, Z = map(np.array, (X, Y, Z))
LEG = (1000 / 36.3 + 1.2) / 24
MAP = 313.0
for name, f, p0 in (
    ("slows sooner", lambda p, t: p[0] + p[1] * (t / 1000) ** (-p[2]), [0.3, 1.4, 0.8]),
    ("slows later", lambda p, t: p[0] * (t / 1000) ** (-p[1]), [1.6, 0.5]),
):
    p = least_squares(lambda q: (f(q, X) - Y) / Z, p0, max_nfev=20000).x
    for start, off in (("latest weights", 0), ("averages at +40", 40)):
        print(
            f"teaching {name}, {start}: step: level, teaching a day | self-play a day at that level (10.1 and 12.4 rounds)"
        )
        for T in (7000, 8000, 9000, 10000, 11000, 12000, 13000, 15000, 18000):
            L = 32.2 + off + MAP * (f(p, 6000.0) - f(p, float(T)))
            g = (f(p, T - 500.0) - f(p, T + 500.0)) * MAP / LEG
            b = float(np.interp(L, lev, rat))
            print(
                f"    {T:5d}: {L:4.0f}, {g:4.1f} | {b * 10.1:3.1f} {b * 12.4:3.1f}"
                + ("   <- self-play ahead" if b * 11.2 > g else "")
            )
