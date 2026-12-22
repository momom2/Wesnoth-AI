# The small network's self-play: Elo against rounds, days and decisions.
import json
import math
import datetime as dt
import numpy as np

R = "C:/Users/momom2/wesnoth_runs/simple_loop/"
m = json.load(open(R + "matches.json", encoding="utf-8"))
prog = {}
for text in open(R + "progress.jsonl", encoding="utf-8"):
    if text.strip():
        r = json.loads(text)
        prog[r["round"]] = r
print("matches", len(m), "rounds", len(prog), min(prog), max(prog))
steps = np.array([r["step"] for r in m], float)
elo = np.array([r["elo"] for r in m])
se = np.array([r["se"] for r in m])


def line(lo, hi):
    k = (steps >= lo) & (steps <= hi)
    x, y, w = steps[k], elo[k], 1 / se[k] ** 2
    xm = (w * x).sum() / w.sum()
    ym = (w * y).sum() / w.sum()
    sxx = (w * (x - xm) ** 2).sum()
    b = (w * (x - xm) * (y - ym)).sum() / sxx
    return k.sum(), ym, b, 1 / math.sqrt(sxx)


def mean(lo, hi):
    k = (steps >= lo) & (steps <= hi)
    w = 1 / se[k] ** 2
    return (w * elo[k]).sum() / w.sum(), 1 / math.sqrt(w.sum()), int(k.sum())


print("\nstraight lines: rounds, matches, mean Elo, Elo a round +- SE")
for lo, hi in (
    (0, 160),
    (0, 256),
    (0, 416),
    (128, 416),
    (256, 608),
    (416, 608),
    (0, 608),
    (609, 736),
    (736, 1027),
    (0, 736),
):
    n, ym, b, s = line(lo, hi)
    print(f"  {lo:4d}-{hi:4d}  n={n:2d}  {ym:6.1f}  {b:+.3f} +- {s:.3f}")
print("\nmeans over blocks")
for lo, hi in (
    (0, 16),
    (32, 64),
    (80, 128),
    (144, 192),
    (208, 256),
    (272, 336),
    (352, 416),
    (432, 512),
    (528, 608),
    (624, 736),
    (752, 880),
    (896, 1027),
):
    a, s, n = mean(lo, hi)
    print(f"  {lo:4d}-{hi:4d}  n={n:2d}  {a:6.1f} +- {s:.1f}")
dec = np.array([prog[r]["decisions"] for r in sorted(prog)])
ps = np.array([prog[r]["pass_seconds"] for r in sorted(prog) if prog[r]["pass_seconds"] > 60])
pl = np.array([prog[r]["play_seconds"] for r in sorted(prog) if prog[r]["play_seconds"] > 60])
print("\ndecisions a round: mean", dec.mean().round(), "last 100", dec[-100:].mean().round(), "total", dec.sum())
print("pass s median", np.median(ps), "play s median", np.median(pl))
t = [dt.datetime.fromisoformat(prog[r]["time"]) for r in (1, 608)]
print("days for rounds 1-608:", (t[1] - t[0]).total_seconds() / 86400)
print("game sides", np.mean([prog[r]["game_sides"] for r in prog]))
