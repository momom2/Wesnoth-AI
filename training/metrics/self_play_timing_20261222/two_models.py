# r3's last part again, with each case's own curve (r3 bound them all to the last one), more speeds, and the rule change at round 609.
import json
import math
import numpy as np
from scipy.optimize import least_squares

RUN = "C:/Users/momom2/wesnoth_runs/"
m = json.load(open(RUN + "simple_loop/matches.json", encoding="utf-8"))
r = np.array([q["step"] for q in m], float)
e0 = np.array([q["elo"] for q in m])
w = np.array([1 / q["se"] ** 2 for q in m])
o = np.argsort(r, kind="stable")
r, e0, w = r[o], e0[o], w[o]
log = {}
for text in open(RUN + "large_network/teaching/log.jsonl", encoding="utf-8"):
    if text.strip():
        q = json.loads(text)
        log[q["step"]] = (q["decisions"], q["teacher_kl"])
St = np.array(sorted(log))
D = np.array([log[s][0] for s in St], float)
K = np.array([log[s][1] for s in St])
last = int(St[-1])


def bins(lo):
    X, Y, Z = [], [], []
    for a in range(lo, last - 98, 100):
        k = (St >= a) & (St <= a + 99)
        n = D[k].sum()
        mm = (D[k] * K[k]).sum() / n
        X.append(a + 49.5)
        Y.append(mm)
        Z.append(math.sqrt(((D[k] * (K[k] - mm)) ** 2).sum()) / n)
    return tuple(map(np.array, (X, Y, Z)))


LEG = (1000 / 36.3 + 1.2) / 24
T = np.arange(7000, 24601, 100.0)
days = (T - 7000) / 1000 * LEG


def mk(f, q, mp, off):
    return lambda t: mp(np.maximum(0.05, f(q, np.asarray(t, float)) - off))


curve = lambda k: 195.47 - 372.14 * np.asarray(k) ** 1.81
line = lambda k: 32.2 + 313 * (0.6567 - np.asarray(k))
forms = {
    "floor": (lambda q, t: q[0] + q[1] * (t / 1000) ** (-q[2]), [0.3, 1.4, 0.8]),
    "zero": (lambda q, t: q[0] * (t / 1000) ** (-q[1]), [1.6, 0.5]),
}
cases = {}
for lo in (1001, 3001):
    X, Y, Z = bins(lo)
    for n, (f, p0) in forms.items():
        q = least_squares(lambda z: (f(z, X) - Y) / Z, p0, max_nfev=20000).x
        for mn, mp in (("curved", curve), ("straight", line)):
            for off, on in ((0.0, "latest"), (0.12, "averages")):
                cases[(lo, n, mn, on)] = mk(f, q, mp, off)
idx = [int((t - 7000) / 100) for t in (7000, 8000, 10000, 12000, 15000, 20000, 24600)]
for shift in (0.0, 22.0):
    e = np.where(r <= 608, e0 + shift, e0)
    p = least_squares(lambda q: (q[0] + q[1] * (1 - np.exp(-r / q[2])) - e) * np.sqrt(w), [40.0, 160.0, 250.0]).x
    print(
        f"\n#### matches to round 608 moved by +{shift:.0f} (the same network read +161.7 before and +183.7 after round 609's rules): climb {p[0]:.0f} -> {p[0] + p[1]:.0f}, time constant {p[2]:.0f} rounds, first rounds {p[1] / p[2]:.2f} Elo a round"
    )
    sc = lambda n: p[0] + p[1] * (1 - np.exp(-np.asarray(n, float) / p[2]))
    top = p[0] + p[1] - 1
    inv = lambda L: -p[2] * np.log(np.maximum(1e-9, 1 - (np.minimum(L, top) - p[0]) / p[1]))
    for start in ("latest", "averages"):
        cr = []
        for key, L in cases.items():
            if key[3] != start:
                continue
            g = (L(T + 500) - L(T - 500)) / LEG
            sp = p[1] / p[2] * np.exp(-inv(L(T)) / p[2]) * 11.2
            k = np.where(sp > g)[0]
            cr.append(int(T[k[0]]) if len(k) else 24600)
        print(
            f"  copying's pace meets self-play's pace AT THE SAME LEVEL, starting from the {start}: over 8 cases, sorted {sorted(cr)}"
        )
    for H in (45, 60, 90):
        for model in ("by level", "by rounds since the switch"):
            for start in ("latest", "averages"):
                reg, bt = [], []
                for key, L in cases.items():
                    if key[3] != start:
                        continue
                    for speed in (0.5, 1.0, 2.0, 3.0):
                        d = np.maximum(0, H - days) * 11.2 * speed
                        lv = L(T)
                        fin = np.where(lv >= top, lv, sc(inv(lv) + d)) if model == "by level" else lv + (sc(d) - sc(0))
                        reg.append(fin.max() - fin)
                        bt.append(T[fin.argmax()])
                loss = np.array(reg)
                print(
                    f"  {H} days, {model:27s} {start:8s} best T median {np.median(bt):.0f}; mean loss at 7k/8k/10k/12k/15k/20k/24.6k "
                    + "/".join(f"{loss[:, i].mean():.0f}" for i in idx)
                    + "; worst "
                    + "/".join(f"{loss[:, i].max():.0f}" for i in idx)
                )
# how much of the climb shows at the reference's own decode
print("\nAT THE REFERENCE'S DECODE (PURE): start +114.7+-6.5, round 208 +152.2+-13.5, round 1040 +231.1+-15.1")
for a, b, sa, sb, n in ((114.7, 152.2, 6.5, 13.5, 208), (114.7, 231.1, 6.5, 15.1, 1040)):
    g = (b - a) / n
    s = math.hypot(sa, sb) / n
    print(
        f"  rounds 0-{n}: {g:.3f} +- {s:.3f} Elo a round -> {g * 10.1:.1f} to {g * 12.4:.1f} a day (+-{s * 11.2:.1f})"
    )


def wl(lo, hi):
    k = (r >= lo) & (r <= hi)
    x, y, v = r[k], e0[k], w[k]
    xm = (v * x).sum() / v.sum()
    ym = (v * y).sum() / v.sum()
    sx = (v * (x - xm) ** 2).sum()
    return (v * (x - xm) * (y - ym)).sum() / sx, 1 / math.sqrt(sx)


print(
    "  the same rounds sampling at temperature 1: 0-208 %.3f +- %.3f, 0-1040 %.3f +- %.3f" % (*wl(0, 208), *wl(0, 1040))
)
