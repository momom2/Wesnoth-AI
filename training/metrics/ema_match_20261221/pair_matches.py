"""The two matches of a step, game by game: their difference as registered
(prereg.md), and with the seeds they share counted.

    python pair_matches.py <teaching>/matches ema_007000 step_007000 > pair_007000.txt
"""
import collections
import glob
import json
import math
import sys

import numpy as np

DEAL = ("scenario_id", "faction_a", "faction_b", "leader_a", "leader_b")


def games(folder):
    """{(seed, side of the candidate): the game's record}."""
    found = (json.load(open(f, encoding="utf-8")) for f in glob.glob(f"{folder}/games/game_*.json"))
    return {(d["seed"], d["side_a"]): d for d in found}


def main():
    root, *names = sys.argv[1:]
    a, b = (games(f"{root}/{n}") for n in names)
    ra, rb = (json.load(open(f"{root}/{n}/result.json", encoding="utf-8")) for n in names)
    for n, r in zip(names, (ra, rb)):
        print(f"{n}: {r['elo']:+.1f} +- {r['se']:.1f} Elo, {r['wins']} of {r['decisive']} decisive games, "
              f"{r['no_result']} without a result, complete {r['complete']}, {r['procedures']}")
    d, se = ra["elo"] - rb["elo"], math.hypot(ra["se"], rb["se"])
    print(f"difference {d:+.1f} +- {se:.1f} (the matches as independent), line {2 * se:.1f}")
    both = [k for k in a if k in b and {a[k]["outcome_a"], b[k]["outcome_a"]} <= {"win", "loss"}]
    x, y = (np.array([m[k]["outcome_a"] == "win" for k in both], float) for m in (a, b))
    diff, c = x - y, np.corrcoef(x, y)[0, 1]
    err = diff.std(ddof=1) / len(diff) ** 0.5
    print(f"{len(both)} games shared by seed and side, dealt alike: "
          f"{all(a[k][f] == b[k][f] for k in both for f in DEAL)}")
    print(f"wins a game {x.mean():.4f} and {y.mean():.4f}: {diff.mean():+.4f} +- {err:.4f} "
          f"({diff.mean() / err:.2f} errors); results correlated {c:+.2f}, so the difference's error is "
          f"about {se * math.sqrt(1 - c):.1f} Elo")
    for n, m in zip(names, (a, b)):
        whole = [g for g in m.values() if "turns" in g]
        print(f"{n}: ended by {dict(collections.Counter(g.get('ended_by', 'none') for g in m.values()))}, "
              f"{np.mean([g['turns'] for g in whole]):.1f} turns, decisions a game "
              f"{np.mean([g['forwards_a'] for g in whole]):.0f} against {np.mean([g['forwards_b'] for g in whole]):.0f}, "
              f"checkpoint {sorted({g['checkpoint_sha256_a'][:12] for g in m.values()})}, "
              f"code {sorted({g['code_version'] for g in whole})}")


main()
