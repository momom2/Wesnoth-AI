"""Whether a gain in direct play shows against other players (docs/small_main_prereg_20261229.md, "Round 20's network
against other players").

    python other_players.py pairs NAME=GAMES_DIR ...    matches of several networks against one opponent on the same
                                                        seeds: who won which, the first network against each other one
    python other_players.py past LOOP_DIR               a loop's games against its past selves: the learner's score by
                                                        its own round and by the past self's, beside what the loop's
                                                        matches against the reference say of the same two
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

AGES = ((0, 0), (1, 32), (33, 100), (101, 300), (301, 600), (601, 800), (801, 1040))


def results(folder):
    """{seed: the candidate won} of a match's decisive games."""
    out = {}
    for path in Path(folder).glob("game_*.json"):
        game = json.loads(path.read_text(encoding="utf-8"))
        if game.get("outcome_a") in ("win", "loss"):
            out[game["seed"]] = game["outcome_a"] == "win"
    return out


def pairs(named):
    (first, base), *others = [(name, results(folder)) for name, folder in (n.split("=", 1) for n in named)]
    print(f"{first}: {sum(base.values())} of {len(base)}")
    for name, won in others:
        both = sorted(base.keys() & won.keys())
        a, b = (np.array([w[s] for s in both], float) for w in (base, won))
        d = b - a
        print(f"{name}: {sum(won.values())} of {len(won)}; against {first} on {len(both)} seeds {100 * d.mean():+.1f} "
              f"+- {100 * d.std() / len(d) ** 0.5:.1f} points ({int((d > 0).sum())} gained, {int((d < 0).sum())} lost, "
              f"correlation {np.corrcoef(a, b)[0, 1]:.2f})")


def past(loop):
    level = {}
    for path in (Path(loop) / "matches").glob("step_*/*.json"):
        r = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(r, dict) and r.get("elo") is not None:
            level[int(path.parent.name[5:])] = r["elo"]
    rows = []
    for path in Path(loop).glob("round_*/past.json"):
        won = results(path.parent / "games_past")
        rows.append((int(path.parent.name[6:]), json.loads(path.read_text(encoding="utf-8"))["step"],
                     sum(won.values()), len(won)))
    rows = np.array(rows)

    def mean_level(lo, hi):
        found = [e for s, e in level.items() if lo <= s <= hi]
        return sum(found) / len(found) if found else float("nan")

    print("the learner's rounds, the past self's step: its score, that in Elo, the difference against the reference")
    for lo, hi in AGES[1:]:
        for x, y in AGES:
            at = rows[(rows[:, 0] >= lo) & (rows[:, 0] <= hi) & (rows[:, 1] >= x) & (rows[:, 1] <= y)]
            games = at[:, 3].sum()
            if y > hi or games < 50:
                continue
            p = at[:, 2].sum() / games
            se = math.sqrt(p * (1 - p) / games)
            elo, slope = 400 * math.log10(p / (1 - p)), 400 / math.log(10) / (p * (1 - p))
            print(f"{lo:4d}-{hi:<4d} {x:4d}-{y:<4d} {games:5d} games {100 * p:5.1f} +- {100 * se:3.1f}% "
                  f"{elo:+6.0f} +- {slope * se:3.0f}   {mean_level(lo, hi) - mean_level(x, y):+6.0f}")


if __name__ == "__main__":
    if sys.argv[1] == "pairs":
        pairs(sys.argv[2:])
    else:
        past(sys.argv[2])
