"""Independent arithmetic on k1_read's rows (no torch, no game read): each
network's KL and its clustered error recomputed from k1_rows, K_teacher on
both spans, the probe-scale map's refits, the probe/window ratios, the
matched-lag test, each game-side's difficulty, and end_turn by network.

    python k2_rows.py --runs <the runs' folder>      (or K1_RUNS: k1_paths.py)
"""
import argparse
import json
import math
import statistics
from pathlib import Path

from k1_paths import runs

HERE = Path(__file__).resolve().parent
_ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
_ap.add_argument("--runs", default=None, help="the runs' folder (default: K1_RUNS)")
RUN = runs(_ap.parse_args().runs).run
R = {json.loads(x)["net"]: json.loads(x) for x in (HERE / "readings.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()}


def rows(net):
    return json.loads((HERE / "k1_rows" / f"probe_{net}.json").read_text(encoding="utf-8"))


def clus(vals):
    games = {}
    for k, v in vals.items():
        games.setdefault(k.rsplit(":", 1)[0], []).extend(v)
    n = sum(len(v) for v in games.values())
    m = sum(sum(v) for v in games.values()) / n
    g = len(games)
    var = sum((sum(v) - m * len(v)) ** 2 for v in games.values()) / n ** 2 * g / (g - 1)
    return m, math.sqrt(var), n


st = {k: v["d"] for k, v in rows("leg4000").items()}
print("net     KL      se     n    student-net  se   recomputed-vs-row")
for net in sorted(R, key=lambda x: (x.startswith("leg"), x)):
    d = {k: v["d"] for k, v in rows(net).items()}
    m, se, n = clus(d)
    line = f"{net:8} {m:.4f} {se:.4f} {n}"
    if net != "leg4000":
        dm, ds, _ = clus({k: [a - b for a, b in zip(st[k], d[k])] for k in d})
        line += f"  {dm:.4f} {ds:.4f}"
    print(line, f"{m - R[net]['teacher_kl']:+.1e}")
T = [R[f"s{r:04d}"]["teacher_kl"] for r in (736, 800, 864, 960, 992, 1024)]
print("K_teacher 736-1024:", statistics.mean(T), statistics.stdev(T), min(T), max(T))
T2 = T + [R["s1039"]["teacher_kl"], R["s1040"]["teacher_kl"]]
print("K_teacher 736-1040 (prereg span, 8 nets):", statistics.mean(T2), statistics.stdev(T2))
allsmall = [R[n]["teacher_kl"] for n in R if n.startswith("s")]
print("all small nets:", min(allsmall), max(allsmall), statistics.mean(allsmall))

# The probe-scale map from probe.jsonl and legs.json.
probe = {int(json.loads(x)["step"]): json.loads(x) for x in (RUN / "probe.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()}
legs = json.loads((RUN / "legs.json").read_text(encoding="utf-8"))
pts = [(probe[r["step"]]["teacher_kl"], r["elo"], r["se"]) for r in legs]


def fit(p):
    w = [1 / s ** 2 for _, _, s in p]
    W = sum(w)
    mx = sum(wi * x for wi, (x, _, _) in zip(w, p)) / W
    my = sum(wi * y for wi, (_, y, _) in zip(w, p)) / W
    b = sum(wi * (x - mx) * (y - my) for wi, (x, y, _) in zip(w, p)) / sum(wi * (x - mx) ** 2 for wi, (x, _, _) in zip(w, p))
    a = my - b * mx
    chi = sum(((y - a - b * x) / s) ** 2 for x, y, s in p)
    return a, b, chi


for name, p in (("legs1-4", pts), ("legs2-4", pts[1:]), ("legs3-4", pts[2:])):
    a, b, chi = fit(p)
    print(f"{name}: Elo = {a:.1f} {b:+.1f} KL, chi2 {chi:.2f}; +195.6 at KL {(195.6 - a) / b:.3f}; "
          f"at K_teacher {statistics.mean(T):.4f}: {a + b * statistics.mean(T):+.0f}; at s1040 {a + b * R['s1040']['teacher_kl']:+.0f}")
print("forecast map at K_teacher:", 560.5 - 754.9 * statistics.mean(T), " at 0.107:", 560.5 - 754.9 * 0.1071)
print("ratios probe/window:", [round(probe[s]["teacher_kl"] / w, 3) for s, w in ((1000, 1.702), (2000, 1.097), (3000, 0.880), (4000, 0.772))])
# Chord from leg4000 to the teachers' point, and the KL of +195.6 on it.
x0, y0 = probe[4000]["teacher_kl"], -31.3
x1, y1 = statistics.mean(T), 195.6
print("chord slope (Elo/nat) leg4000 -> teachers:", (y1 - y0) / (x0 - x1), " chord at 0.483/0.51:", y0 + (x0 - 0.483) * (y1 - y0) / (x0 - x1), y0 + (x0 - 0.51) * (y1 - y0) / (x0 - x1))

# Matched lag comparison: for each game-side, networks before vs after the player at similar distance.
print("\nmatched lag (same game-side): network before the player vs after, |lag| within 40 rounds of each other")
pairs = []
small = [n for n in R if n.startswith("s")]
for net in small:
    for s in R[net]["sides"]:
        s["_net"] = net
cells = {}
for net in small:
    for s in R[net]["sides"]:
        cells.setdefault((s["game"], s["side"]), []).append((int(net[1:]) - s["player_round"], s["teacher_kl"], s["decisions"], net))
for key, cs in cells.items():
    neg = [c for c in cs if c[0] < 0]
    pos = [c for c in cs if c[0] > 0]
    for a in neg:
        best = min(pos, key=lambda c: abs(c[0] + a[0]), default=None)
        if best and abs(best[0] + a[0]) <= 40:
            pairs.append((key, a, best))
dn = [b[1] - a[1] for _, a, b in pairs]
wts = [a[2] for _, a, b in pairs]
print(f"{len(pairs)} matched pairs; mean (after - before) KL {statistics.mean(dn):+.4f} (decision-weighted {sum(d * w for d, w in zip(dn, wts)) / sum(wts):+.4f}); "
      f"after lower in {sum(d < 0 for d in dn)} of {len(dn)}")
for key, a, b in sorted(pairs, key=lambda p: p[0])[:40]:
    print(f"  {key[0][5:10]}:{key[1]}  {a[3]} lag {a[0]:+4d} KL {a[1]:.3f}  |  {b[3]} lag {b[0]:+4d} KL {b[1]:.3f}")
# Game difficulty confound: mean KL per player round over all small nets
print(f"\nper game-side mean KL over all {len(small)} small networks (difficulty):")
for key, cs in sorted(cells.items(), key=lambda kv: kv[1][0][0] - int(kv[1][0][3][1:])):
    pr = int(cs[0][3][1:]) - cs[0][0]
    print(f"  {key[0][5:10]}:{key[1]} player {pr}  mean KL {statistics.mean(c[1] for c in cs):.3f}  n {cs[0][2]}")
# end_turn by net
print("\nend_turn KL by net:", {n: round(R[n]["kinds"]["end_turn"]["teacher_kl"], 3) for n in R})
print("decisions by kind:", {k: v["decisions"] for k, v in R["s1040"]["kinds"].items()})
