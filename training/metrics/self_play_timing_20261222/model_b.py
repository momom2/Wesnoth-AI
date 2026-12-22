# If self-play's rate falls with the level as it did for the small network: which switch step does best?
import json
import math
import numpy as np
from scipy.optimize import least_squares

RUN = "C:/Users/momom2/wesnoth_runs/"
m = json.load(open(RUN + "simple_loop/matches.json", encoding="utf-8"))
r = np.array([q["step"] for q in m], float)
e = np.array([q["elo"] for q in m])
w = np.array([1 / q["se"] ** 2 for q in m])
o = np.argsort(r)
r, e, w = r[o], e[o], w[o]


def iso(y, w):  # pool adjacent violators
    b = [[v, u, 1] for v, u in zip(y, w)]
    out = []
    for q in b:
        out.append(q)
        while len(out) > 1 and out[-2][0] > out[-1][0]:
            a, c = out[-2], out.pop()
            out[-1] = [(a[0] * a[1] + c[0] * c[1]) / (a[1] + c[1]), a[1] + c[1], a[2] + c[2]]
    return np.concatenate([[q[0]] * q[2] for q in out])


smooth = np.array(
    [np.average(e, weights=w * np.exp(-0.5 * ((r - c) / (12 + 0.08 * c)) ** 2)) for c in r]
)  # a kernel, wider with the round
S = iso(smooth, w)
S = S + np.arange(len(S)) * 1e-6
print(
    "small network's smoothed level at rounds",
    {int(c): round(float(np.interp(c, r, S))) for c in (0, 16, 32, 64, 96, 128, 160, 256, 416, 608, 736, 1027)},
)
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
forms = {
    "KL to a floor (slows sooner)": (lambda p, t: p[0] + p[1] * (t / 1000) ** (-p[2]), [0.3, 1.4, 0.8]),
    "KL to zero (slows later)": (lambda p, t: p[0] * (t / 1000) ** (-p[1]), [1.6, 0.5]),
}
SW = [7000, 8000, 9000, 10000, 11000, 12000, 15000, 20000, 24600]
for H in (45, 90):
    print(
        f"\nlevel {H} days after step 7,000, by the switch step (teaching's level from the KL; self-play climbs the small network's own curve)"
    )
    for name, (f, p0) in forms.items():
        p = least_squares(lambda q: (f(q, X) - Y) / Z, p0, max_nfev=20000).x
        for gain, gname in ((313.0, "KL's map"), (550.0, "matches' pace")):
            L = lambda t: 32.2 + gain * (f(p, 6000.0) - f(p, float(t)))
            for rpd, speed in ((10.1, 1.0), (12.4, 1.0), (12.4, 0.5), (12.4, 2.0)):
                out = []
                for T in SW:
                    d = H - (T - 7000) / 1000 * LEG
                    r0 = float(np.interp(L(T), S, r))
                    out.append(float(np.interp(min(r0 + d * rpd * speed, r[-1]), r, S)) if d > 0 else L(T))
                b = max(out)
                print(
                    f"  {name:29s} {gname:14s} {rpd:4.1f} rounds/day x{speed:<3}  "
                    + "  ".join(f"{T / 1000:g}k {v:.0f}" for T, v in zip(SW, out))
                    + f"   | best {SW[out.index(b)]}, 10k loses {b - out[3]:.0f}, 24.6k loses {b - out[-1]:.0f}"
                )
