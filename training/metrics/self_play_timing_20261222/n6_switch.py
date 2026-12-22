"""(a) the draft's own model_b table by switch step; (b) my own model; (c) hindcast of the pace; (d) bent map; (e) dates."""

import json
import math
import re
from datetime import datetime, timedelta
import numpy as np
from scipy.optimize import least_squares

SC = str(__import__("pathlib").Path(__file__).resolve().parent) + "/"
# (a)
H = None
tab = {45: [], 90: []}
for text in open(SC + "model_b.txt", encoding="utf-8"):
    m = re.match(r"level (\d+) days", text)
    if m:
        H = int(m.group(1))
        continue
    if "rounds/day" in text and "| best" in text:
        v = {
            float(a): float(b)
            for a, b in re.findall(r"([\d.]+)k (-?\d+)(?=\s|$)", text.split("|")[0].split("rounds/day", 1)[1])
        }
        tab[H].append((text.split("7k")[0].strip(), v))
for H in (45, 90):
    ks = sorted(tab[H][0][1])
    A = np.array([[v[k] for k in ks] for _, v in tab[H]])
    loss = A.max(1, keepdims=True) - A
    print(f"DRAFT'S OWN TABLE, {H} days, {len(A)} cases: switch step, mean loss, worst loss, times best (ties count)")
    for j, k in enumerate(ks):
        print(
            f"   {k:5.1f}k  mean {loss[:, j].mean():5.1f}  worst {loss[:, j].max():4.0f}  within 1 of best {int((loss[:, j] <= 1).sum())}/{len(A)}"
        )
    sub = np.array(["x1.0" in n for n, _ in tab[H]])
    print(
        "   the 8 cases at speed x1.0 only: mean loss",
        {k: round(loss[sub][:, j].mean(), 1) for j, k in enumerate(ks)},
        "worst",
        {k: loss[sub][:, j].max() for j, k in enumerate(ks)},
    )

# ---- data
T = "C:/Users/momom2/wesnoth_runs/large_network/teaching/"
L = [json.loads(text) for text in open(T + "log.jsonl", encoding="utf-8") if text.strip()]
S = np.array([r["step"] for r in L])
D = np.array([r["decisions"] for r in L], float)
KL = np.array([r["teacher_kl"] for r in L])
Hh = np.array([r["policy_ce"] for r in L]) - KL
Hm = np.average(Hh[S > 1000], weights=D[S > 1000])
Y0 = KL - 0.95 * (Hh - Hm)
last = 6739


def win(a, b):
    m = (S >= a) & (S <= b)
    return np.average(Y0[m], weights=D[m])


def bins(lo, hi):
    a = np.arange(lo, hi - 98, 100)
    return a + 49.5, np.array([win(q, q + 99) for q in a])


F = {
    "pow+floor": (lambda p, x: p[0] + math.exp(p[1]) * (x / 1000) ** (-math.exp(p[2])), [0.3, 0.3, 0.0]),
    "pow0": (lambda p, x: math.exp(p[0]) * (x / 1000) ** (-math.exp(p[1])), [0.5, -0.5]),
    "exp+floor": (lambda p, x: p[0] + math.exp(p[1]) * np.exp(-(x - 1000) / math.exp(p[2])), [0.6, 0.0, 7.0]),
}


def fit(n, x, y):
    return least_squares(lambda p: (F[n][0](p, x) - y) / 0.02, F[n][1], max_nfev=5000).x


# (c) the pace itself: the fall forecast over the next h steps against the fall seen (window to window)
print("\nHINDCAST OF THE PACE: fall over the next h steps, seen / forecast (nats), fits from step 1,001 to T")
for h in (1000, 2000):
    for n in F:
        s, f = [], []
        for t in range(3000, last - h - 99, 200):
            x, y = bins(1001, t)
            p = fit(n, x, y)
            s.append(win(t - 199, t) - win(t + h - 199, t + h))
            f.append(F[n][0](p, t - 99.5) - F[n][0](p, t + h - 99.5))
        s, f = np.array(s), np.array(f)
        k = len(s) // 2
        print(
            f"   h={h} {n:9s} n={len(s)}: seen {s.mean():.3f}, forecast {f.mean():.3f}; later half seen {s[k:].mean():.3f}, forecast {f[k:].mean():.3f}"
        )

# (d) a bent map through legs 2-6 and the teachers' point (0.090, +190.3): quadratic in KL
leg = {2000: (-258.6, 15.8), 3000: (-97.9, 12.8), 4000: (-31.3, 12.3), 5000: (-4.3, 12.3), 6000: (32.2, 12.3)}
xs = np.array([win(k - 99, k + 100) for k in leg] + [0.090])
ys = np.array([v[0] for v in leg.values()] + [190.3])
es = np.array([v[1] for v in leg.values()] + [5.4])
X = np.stack([np.ones(6), xs, xs**2], 1)
W = 1 / es**2
A = (X * W[:, None]).T @ X
c = np.linalg.solve(A, (X * W[:, None]).T @ ys)
chi = (((ys - X @ c) / es) ** 2).sum()
V = np.linalg.inv(A)
print(
    f"\nBENT MAP (legs 2-6 and the teachers): chi2 {chi:.1f}/3; Elo a nat at KL 0.66/0.60/0.55/0.50/0.40:",
    [round(-(c[1] + 2 * c[2] * k)) for k in (0.66, 0.60, 0.55, 0.50, 0.40)],
)
bent = lambda k: c[0] + c[1] * k + c[2] * k * k
print(
    "   its level at KL 0.66, 0.60, 0.55, 0.50, 0.45:", [round(float(bent(k))) for k in (0.66, 0.60, 0.55, 0.50, 0.45)]
)

DAY = 1.20
P = {}
for start in (1001, 2001, 3001):
    x, y = bins(start, last)
    for n in ("pow+floor", "pow0"):
        P[(n, start)] = fit(n, x, y)
print("\nstep where the teaching's pace falls under r Elo a day, straight 313 / bent map")
for k, p in P.items():
    f = lambda t: F[k[0]][0](p, t)
    g = np.arange(6740, 40000, 20.0)
    fall = f(g - 500) - f(g + 500)
    v1 = 313 * fall / DAY
    v2 = (bent(f(g + 500)) - bent(f(g - 500))) / DAY
    fs = lambda v, r: int(g[np.where(v < r)[0][0]]) if (v < r).any() else ">40000"
    print(f"   {k[0]:9s} from {k[1]}: " + "; ".join(f"r={r}: {fs(v1, r)} / {fs(v2, r)}" for r in (10, 8, 5, 3, 2.6)))

# (b) my own model of the switch: the small network's climb, smooth: a + b(1-exp(-r/tau)) + c(1-exp(-r/tau2))
M = json.load(open("C:/Users/momom2/wesnoth_runs/simple_loop/matches.json", encoding="utf-8"))
r = np.array([m["step"] for m in M], float)
e = np.array([m["elo"] for m in M])
se = np.array([m["se"] for m in M])
q = least_squares(lambda p: (p[0] + p[1] * (1 - np.exp(-r / math.exp(p[2]))) - e) / se, [45, 150, 5.5]).x
curve = lambda x: q[0] + q[1] * (1 - np.exp(-np.asarray(x, float) / math.exp(q[2])))
print(
    f"\nMY MODEL. the small network's climb: {q[0]:.0f} + {q[1]:.0f}(1-exp(-r/{math.exp(q[2]):.0f})), chi2 {(((curve(r) - e) / se) ** 2).sum():.0f}/{len(r) - 3}; Elo a round at level 50/80/100/120/140:",
    [round((q[0] + q[1] - z) / math.exp(q[2]), 2) for z in (50, 80, 100, 120, 140)],
)
inv = lambda z: (
    -math.exp(q[2]) * math.log(max(1e-9, 1 - (min(z, q[0] + q[1] - 0.5) - q[0]) / q[1])) if z > q[0] else 0.0
)
SW = [7000, 8000, 9000, 10000, 12000, 15000, 20000, 24600]
for basis in ("by level", "by rounds since the switch"):
    for H in (45,):
        LL = []
        for k in (("pow+floor", 1001), ("pow0", 1001), ("pow0", 3001)):
            p = P[k]
            f = lambda t: F[k[0]][0](p, float(t))
            for mp, mn in (
                (lambda a: 13.0 + 313 * (f(6000) - f(a)), "313"),
                (lambda a: 13.0 + float(bent(f(a)) - bent(f(6000))), "bent"),
            ):
                for avg in (0, 40):
                    for rpd in (9.0, 10.1, 12.4):
                        o = []
                        for t in SW:
                            d = H - (t - 7000) / 1000 * DAY
                            z = mp(t) + avg
                            if basis == "by level":
                                o.append(
                                    float(curve(inv(z) + d * rpd)) if z > q[0] else float(curve(d * rpd)) - (q[0] - z)
                                )
                            else:
                                o.append(z + float(curve(d * rpd) - curve(0)))
                        LL.append(max(o) - np.array(o))
        LL = np.array(LL)
        print(
            f"  self-play's climb {basis}, {H} days, {len(LL)} cases: mean loss",
            {t: round(v, 1) for t, v in zip(SW, LL.mean(0))},
            " worst",
            {t: round(v) for t, v in zip(SW, LL.max(0))},
        )

# (e) dates, the realised calendar

now = datetime(2026, 12, 22, 17, 39)
for dl, nm in (
    (1.20, "no stops"),
    (
        ((datetime(2026, 12, 21, 18, 48) - datetime(2026, 12, 17, 9, 39)).total_seconds() / 86400 / 3),
        "as legs 4-6 really went",
    ),
):
    print(
        f"\n{nm}: {dl:.2f} days a leg;",
        {
            k: (now + timedelta(days=(k - 6739) / 1000 * dl)).strftime("%m-%d %Hh")
            for k in (8000, 8500, 10000, 12000, 15000, 24600)
        },
    )
# (f) can one leg read the C8 threshold? slope error over 1,000 steps of the steps' own games
for a in (4700, 5200, 5700):
    m = (S > a) & (S <= a + 1000)
    t = (S[m] - a - 500) / 1000
    X = np.stack([np.ones(m.sum()), t, Hh[m] - Hm], 1)
    w = D[m]
    Ai = np.linalg.inv((X * w[:, None]).T @ X)
    c1 = Ai @ ((X * w[:, None]).T @ KL[m])
    rr = KL[m] - X @ c1
    ME = (X * (w * rr)[:, None]).T @ (X * (w * rr)[:, None])
    print(f"one leg's slope, steps {a + 1}-{a + 1000}: {-c1[1]:.3f} +- {math.sqrt((Ai @ ME @ Ai)[1, 1]):.3f} nats")
# (g) the play's time from the match itself
A = 237
B = 239
for ratio in (5, 7):
    print(
        "large positions' time ms",
        72.1 * 60e3 / (800 * (A + B / ratio)),
        "-> a round's 128 games, minutes",
        128 * (A + B) * 72.1 * 60 / (800 * (A + B / ratio)) / 60,
    )
