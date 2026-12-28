# When to end the copying, with what is known on 2026-12-28 (the user: "Plan for switching training to self-play
# earlier. When would be the ideal time?"). The level reached some weeks after step 11,000's match, by the step at which
# copying ends, over draws of what is not known, in six ways of counting what a round of its own games is worth.
# Written anew the same day, after two analysts and a judge had taken its first version apart (README, "An earlier switch").
#
#     python switch_20261228.py            under a minute, one idle thread
import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
import psutil
from scipy.optimize import least_squares

psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "value_probe_20261222"))
sys.stdout, quiet = open(os.devnull, "w"), sys.stdout          # kl_sides prints its own reading at its import
sys.argv = ["kl_sides.py", "10000"]
import kl_sides as ks  # noqa: E402

sys.stdout = quiet
rng = np.random.default_rng(0)
DRAWS = 3000
LEG_H = 1000 * 94.7 / 3600 + 70 / 60                     # hours of the card: a leg's steps and its match
AT = np.append(np.arange(11000, 24001, 1000), 24540)     # the steps at which copying may end; the last, the stored games'
LEGS = (AT - 11000) / 1000
NOW, TO_11000 = dt.datetime(2026, 12, 28, 8, 42), 311 * 94.7 / 3600 + 70 / 60      # step 10,689, and the hours left


# 1. Copying: the average's KL from the players on 56 held-out game-sides at steps 7,000 to 10,000, the game-sides drawn
# again, carried on by one of three forms, and worth Elo by a map through the matches, drawn within their errors.
def copying():
    i = rng.integers(0, len(ks.common), len(ks.common))
    kl = {n: t[i, 0].sum() / t[i, 1].sum() for n, t in ks.table.items()}
    floor = kl[ks.SMALL[0]]
    gap = np.array([kl[n] - floor for n in ks.names[:-1]])
    small = ks.SMALL[1] + rng.normal(0, 2.8)
    elo = rng.normal(ks.elo, ks.se)
    a, b = least_squares(lambda p: (small - p[0] * gap ** p[1] - elo) / ks.se, [400.0, 1.4],
                         bounds=([50, 0.7], [3000, 3.0])).x
    average = np.array([kl[f"ema0998_{s}_a"] for s in ks.STEPS])
    which = rng.integers(3)
    form = list(ks.forms(average, floor).values())[which]
    return np.append(small - a * np.maximum([form(float(s)) - floor for s in AT], 0) ** b, which)


# 2. Its own games: the small network's climb over its rounds, in two shapes, fitted to its 66 matches of rounds 0 to
# 1024 drawn within their errors. The change of the game's rules at round 609 (22 +- 19.5 Elo by the two matches of one
# network) is fitted too.
match = [q for q in json.load(open("C:/Users/momom2/wesnoth_runs/simple_loop/matches.json", encoding="utf-8"))
         if q["step"] <= 1027]
r, e, s = (np.array(v, float) for v in zip(*[(q["step"], q["elo"], q["se"]) for q in match]))
SHAPES = {"exponential": (lambda p: p[0] + p[1] * (1 - np.exp(-r / p[2])), [60, 140, 270], [0, 40, 60], [150, 300, 1500]),
          "logarithm": (lambda p: p[0] + p[1] * np.log1p(r / p[2]), [45, 45, 25], [-50, 5, 1], [150, 200, 1000])}


def climb(shape):
    """The shape's three numbers, and what the change of the rules was worth."""
    curve, start, low, high = SHAPES[shape]
    read, change = rng.normal(e, s), rng.normal(22, 19.5)
    return least_squares(lambda p: np.append((curve(p) - p[3] * (r < 609) - read) / s, (p[3] - change) / 19.5),
                         [*start, 10.0], bounds=([*low, -60], [*high, 90])).x


COPY, FORM = np.split(np.array([copying() for _ in range(DRAWS)]), [-1], axis=1)  # the same draws in every case
CLIMB = {k: np.array([climb(k) for _ in range(DRAWS)]).T[:, :, None] for k in SHAPES}
NORMAL, UNIFORM = rng.normal(size=(DRAWS, 1)), rng.random((DRAWS, 2, 1))
CLOCK = np.clip(rng.normal(0.82, 0.05, (DRAWS, 1)), 0.65, 0.97)  # the card's share of the calendar: 0.82 over legs 4 to 10
ROUND_H = np.clip(rng.normal(97, 5, (DRAWS, 1)), 85, 115) / 60   # a round, with a sixteenth of a match
RISE = np.maximum(rng.normal(0.010, 0.007, (DRAWS, 1)), 0)       # what a further leg of copying adds to the pace, by a
#                                                                  better win estimate (0.014 +- 0.008 of it read, not
#                                                                  established, and so drawn in towards 0)
ABOVE = np.maximum(rng.normal(25, 30, (DRAWS, 1)), -15)          # a guess: where the exponential ends, above the small
#                                                                  network's; it starts as fast. A logarithm has no end.
WAYS = {f"{shape}, {name}": (shape, least) for shape in SHAPES
        for name, least in (("by the level", 1.0), ("half to all by the level", 0.5), ("none to all by the level", 0.0))}


def grown(shape, level, rounds, by_level, above):
    """The level after `rounds` of its own games from `level`. by_level 1: a round is worth what it was to the small
    network at the same level; 0: what it was that many rounds after the small network's start, whatever the level.
    Both hold with `above` 0 only: an exponential that ends 25 higher makes a round worth 1.2 times as much at +140.
    With by_level under 1, that part of a head start lasts for good."""
    low, height, tau = CLIMB[shape][:3]
    if shape == "exponential":
        whole = height + above
        return level + (whole - by_level * np.maximum(level - low, 0)) * (1 - np.exp(-rounds * height / (tau * whole)))
    return level + height * np.log1p(rounds / (tau * np.exp(np.clip(by_level * (level - low) / height, 0, 12))))


def copied(legs):
    """Copying's level `legs` legs after step 11,000, by a line between the legs' ends."""
    legs = np.clip(legs, 0, LEGS[-1])
    i = np.clip(np.searchsorted(LEGS, legs, side="right") - 1, 0, len(LEGS) - 2)
    part, row = (legs - LEGS[i]) / (LEGS[i + 1] - LEGS[i]), np.arange(DRAWS)[:, None]
    return COPY[row, i] * (1 - part) + COPY[row, i + 1] * part


def level(way, days, median=0.9, spread=0.65, fault=0.20, never=0.05, legs=LEGS, above=ABOVE, rise=RISE):
    """[draw, switch]: the level `days` calendar days after step 11,000's match, for a switch `legs` legs after it. The
    pace is `median` of the small network's, within a factor of exp(spread). A fault costs 20 days, with copying at work
    in 4 of them; where the loop never works, copying is taken up again after those 20 days."""
    shape, least = way
    hours = days * 24 * CLOCK - legs * LEG_H                                    # of the card, for its own games
    by_level = least + (1 - least) * UNIFORM[:, 1]
    pace = median * np.exp(spread * NORMAL) * (1 + rise * legs) / ROUND_H
    lost, more = 20 * 24 * CLOCK, 4 * 24 * CLOCK / LEG_H
    begun = np.maximum(hours, 0)
    fine = grown(shape, copied(legs + 0 * CLOCK), begun * pace, by_level, above)
    late = grown(shape, copied(legs + np.minimum(begun / LEG_H, more)), np.maximum(hours - lost, 0) * pace, by_level, above)
    dead = copied(legs + np.maximum(hours - lost, 0) / LEG_H)
    u = UNIFORM[:, 0]
    after = np.where(u < never, dead, np.where(u < never + fault, late, fine))
    return np.where(hours >= 0, after, copied(days * 24 * CLOCK / LEG_H))


def costs(days, **case):
    """[way, step]: the Elo lost on average against the way's best step."""
    means = np.array([level(w, days, **case).mean(0) for w in WAYS.values()])
    return means.max(1, keepdims=True) - means


def spread_of(x, at=(0.1, 0.5, 0.9), form="{:.1f}"):
    return " / ".join(form.format(v) for v in np.quantile(x, at, method="nearest"))


print("copying alone, Elo (10 / 50 / 90% of the draws):",
      "; ".join(f"{x:,} {spread_of(COPY[:, i], form='{:+.0f}')}" for i, x in enumerate(AT) if x in (11000, 15000, 20000, 24540)))
print("  a leg's Elo:", ", ".join(f"to {x // 1000}k {d:.1f}" for x, d in zip(AT[1:-1], np.diff(COPY.mean(0)))))
for i in (0, 4):
    print(f"its own games in the time of a leg, from step {AT[i]:,}'s level, were a round worth what it was to the small "
          "network at that level: " + "; ".join(
              f"{shape} {spread_of(grown(shape, COPY[:, [i]], LEG_H / ROUND_H * p, 1.0, 0.0) - COPY[:, [i]])}"
              + (f" at {p:g} of its pace" if p < 1 else "") for p in (1.0, 0.77) for shape in SHAPES))

HORIZONS = (30, 45, 60, 90)
table = {d: costs(d) for d in HORIZONS}
print("\nstep | its match ends, the card at work 1.0 / 0.82 / 0.66 of the clock | copying alone | Elo lost on average against"
      " the best step " + " / ".join(map(str, HORIZONS)) + " days on: least to most of the six ways (their mean)")
for i, x in enumerate(AT):
    ends = " / ".join(f"{NOW + dt.timedelta(hours=float(TO_11000 + LEGS[i] * LEG_H) / q):%b %d %H:%M}" for q in (1.0, 0.82, 0.66))
    print(f"{x:,} | {ends} | {COPY[:, i].mean():+.0f} | "
          + " | ".join(f"{c[:, i].min():.1f} to {c[:, i].max():.1f} ({c[:, i].mean():.1f})" for c in table.values()))
EVERY = np.ones(DRAWS, bool)
ALONE = [w for w in WAYS if w.endswith(", by the level")]
FALLS = ("a power of the steps", "the same, down to the small network's", "a leg a share of the one before")
for name, days, ways, draws in (
        ("30, 45 or 60 days in any way", HORIZONS[:3], WAYS, EVERY),
        ("any of the four horizons in any way", HORIZONS, WAYS, EVERY),
        ("30, 45 or 60 days in the two ways by the level alone", HORIZONS[:3], ALONE, EVERY),
        *((f"30, 45 or 60 days in any way, copying's fall {fall}", HORIZONS[:3], WAYS, FORM[:, 0] == k)
          for k, fall in enumerate(FALLS))):
    means = np.array([[level(WAYS[w], d)[draws].mean(0) for w in ways] for d in days])
    worst = (means.max(2, keepdims=True) - means).max((0, 1))
    print(f"the most lost at {name}:", ", ".join(f"{x / 1000:g}k {v:.1f}" for x, v in zip(AT, worst)))
for d, c in table.items():
    print(f"best step at {d} days:", "; ".join(f"{name}: {AT[v.argmin()]:,}" for name, v in zip(WAYS, c)))

print("\none assumption changed, 45 days on, the most lost in any way (mean) at 12,000, 13,000, 15,000, 18,000, 24,540:")
for name, case in {"as above": {}, "a round worth half as much": dict(median=0.45), "worth twice as much": dict(median=1.8),
                   "no fault": dict(fault=0.0, never=0.0), "a fault in half the draws": dict(fault=0.5),
                   "no better win estimate by a further leg": dict(rise=0.0),
                   "the exponential ends with the small network's": dict(above=0.0)}.items():
    c = costs(45, **case)[:, [1, 2, 4, 7, 14]]
    print(f"  {name}: " + ", ".join(f"{a:.1f} ({b:.1f})" for a, b in zip(c.max(0), c.mean(0))))

# 3. The calendar weeks from a switch at step 15,000 until it stands 5.6 under the small network, and level with it.
print("\ncalendar weeks from the switch at step 15,000 to +190 | to +195.6, 10 / 25 / 50 / 75 / 90% of the draws:")
quarters, at, DAYS = (0.1, 0.25, 0.5, 0.75, 0.9), LEGS[[4]], np.arange(6, 407, 2)
SAME = dict(spread=0.0, fault=0.0, never=0.0, above=0.0)
for name, case, leasts in (("a round worth what it was to the small network at the same level, no fault", dict(median=1.0, **SAME), (1.0,)),
                           ("0.77 of that, no fault", dict(median=0.77, **SAME), (1.0,)), ("everything drawn", {}, (1.0, 0.5, 0.0))):
    for shape, least in ((k, w) for k in SHAPES for w in leasts):
        stands, out = np.array([level((shape, least), d, legs=at, **case)[:, 0] for d in DAYS]), []
        for goal in (190.0, 195.6):
            day = np.where((stands >= goal).any(0), DAYS[(stands >= goal).argmax(0)], np.inf)
            out.append(spread_of((day - at * LEG_H / 24 / CLOCK[:, 0]) / 7, quarters))
        print(f"  {name}, {shape}" + (f", at least {least:g} by the level" if len(leasts) > 1 else "") + ": " + " | ".join(out))
