"""Whether a judge sees a loss or only finds it strange (README.md, "Is it sight, or only strangeness?"): what it says along
the known loss, by how many of the loss's own games it had learned from when it read each one.

    python sight.py --runs WESNOTH_RUNS --judge FOLDER [--parts 4]

FOLDER is one that tools/critic.py wrote, with the known loss's games as a set named `harm` that it learned from.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from directions import ELO, LAMS, WORTH, Games, Part, critics_of


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--judge", type=Path, required=True)
    ap.add_argument("--parts", type=int, default=4)
    a = ap.parse_args()
    harm = a.runs / "known_harm_20261230"
    g = Games([Part(1, harm / "rows", harm / "games/round_0001/games_self")])
    said = critics_of(a.judge, "harm", g)
    log = [json.loads(x) for x in (a.judge / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    at = [r["name"] for r in log].index("harm")
    order = sorted((harm / "games/round_0001/games_self").glob("*.game.jsonl.gz"))      # as tools/critic.py `go_over` drew it
    if not log[at]["taught"] or len(order) != log[at]["games"]:
        raise SystemExit("the judge did not learn from the known loss's games, all of them")
    before = log[at]["steps"] - -(-len(order) // 16)
    random.Random(f"harm {before} 0").shuffle(order)
    place = {p.name.removesuffix(".game.jsonl.gz"): i for i, p in enumerate(order)}
    names = g.parts[0][1]
    part = np.array([place[n] for n in names]) * a.parts // len(order)
    unit = ELO / np.sqrt(g.kl) / 2
    decisions = np.bincount(g.game, minlength=g.games)
    forms = {"by what each decision changed": g.reading_of(np.stack([said["critic"], said["after"]])),
             "along a side's own decisions": g.reading(g.seen(said["critic"], both=False))}
    miss = np.bincount(g.game, (g.result - said["critic"]) ** 2, g.games)
    own = np.bincount(g.game, (g.result - g.v) ** 2, g.games)
    print(f"{before} steps before the first of these games; {len(order)} games, worth {WORTH['harm'][0]:+d} ± {WORTH['harm'][1]} Elo a root nat")
    for k in range(a.parts):
        on = part == k
        print(f"part {k + 1} of {a.parts}: squared error {miss[on].sum() / decisions[on].sum():.4f}, the players' {own[on].sum() / decisions[on].sum():.4f}")
    for name, r in forms.items():
        print(name)
        for what, on in [*((f"part {k + 1}", part == k) for k in range(a.parts)), ("last half", part >= a.parts / 2), ("all", part >= 0)]:
            x = r["games"][:, on] * unit
            print(f"  {what:10s}" + "  ".join(f"{lam:g}: {m:+.0f} ± {s:.0f}" for lam, m, s in zip(LAMS, x.mean(1), x.std(1) / np.sqrt(on.sum()))))
        print("  the credits' mean square " + " ".join(f"{lam:g}: {s:.4f}" for lam, s in zip(LAMS, r["squares"])))
        half = r["games"][:len(LAMS), part >= a.parts / 2].mean(1) * unit
        print("  a game's worth by the last half " + " ".join(f"{lam:g}: {w:.1f}" for lam, w in zip(LAMS, (half / WORTH["harm"][0]) ** 2 / r["squares"])))


if __name__ == "__main__":
    main()
