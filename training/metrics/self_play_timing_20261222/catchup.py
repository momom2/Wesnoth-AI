# After a switch at step 15,000: how many rounds, and days, until the small network's level, if a round is worth the same?
import json
import numpy as np

m = json.load(open("C:/Users/momom2/wesnoth_runs/simple_loop/matches.json", encoding="utf-8"))
r = np.array([q["step"] for q in m], float)
e = np.array([q["elo"] for q in m])
w = np.array([1 / q["se"] ** 2 for q in m])
k = r <= 1027
r, e, w = r[k], e[k], w[k]


def level(c, h=None):
    h = h or 12 + 0.08 * c
    v = w * np.exp(-0.5 * ((r - c) / h) ** 2)
    return float((v * e).sum() / v.sum())


grid = np.arange(0, 1028)
L = np.maximum.accumulate(np.array([level(c) for c in grid]))
first = lambda x: int(grid[np.argmax(L >= x)]) if (L >= x).any() else None
print(
    "small network, first round at each smoothed level:",
    {x: first(x) for x in (45, 60, 80, 95, 110, 120, 130, 140, 150, 160, 180, 190)},
)
for start in (85, 95, 110, 125, 140, 150):
    a = first(start)
    for goal in (180, 190):
        b = first(goal)
        n = b - a
        print(f"from +{start} to +{goal}: {n} rounds; at 10 a day {n / 10:.0f} days, at 12.4 a day {n / 12.4:.0f} days")
