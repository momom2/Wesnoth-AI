"""What a critic's estimate does where the turn passes from one side to the other, read on the known loss's games (README.md,
"A reading once the turn is over"). A critic reads each turn from the view of the side that moves, so its estimate can jump
there without anything having happened.

    python turn_ends.py --runs WESNOTH_RUNS --critic DIR --name more

Prints how the jumps go with those before them, in side 1's view (errors that a turn's reading makes afresh: -0.5 at one end
apart, 0 at the later ones; errors that stay with a side's view: -1, +1, -1, +1), the mean squares of the changes, and the
credits' readings (directions.py) along a side's own decisions, along every decision of both sides, and along these with no
change at the turns' ends.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from directions import ELO, LAMS, WORTH, Games, Part, critics_of


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--critic", type=Path, required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    harm = a.runs / "known_harm_20261230"
    g = Games([Part(1, harm / "rows", harm / "games/round_0001/games_self")])
    v = critics_of(a.critic, "harm", g)[a.name]
    first = v * g.sign                                                      # side 1's chances, in the order played
    last = np.append(np.diff(g.game) != 0, True)
    after = np.where(last, g.result * g.sign, np.append(first[1:], 0.0))
    passes = ~last & np.append(np.diff(g.side) != 0, True)
    jumps, of = (after - first)[passes], g.game[passes]
    square = np.mean(jumps ** 2)
    print(f"{passes.mean():.3f} of the decisions end a turn; the mean square of the change there {square:.4f}, elsewhere "
          f"{np.mean((after - first)[~passes] ** 2):.4f}")
    for apart in (1, 2, 3, 4):
        same = of[apart:] == of[:-apart]
        print(f"  the jumps {apart} apart: {np.mean(jumps[apart:][same] * jumps[:-apart][same]) / square:+.2f}")
    still = np.where(passes, first, after)
    unit, forms = ELO / np.sqrt(g.kl) / (2 * g.games), {
        "along a side's own decisions": g.reading(g.seen(v, both=False)),
        "along every decision": g.reading_of(np.stack([first, after]) * g.sign),
        "the same without the jumps": g.reading_of(np.stack([first, still]) * g.sign)}
    for name, r in forms.items():
        total, error = r["games"].sum(1) * unit, r["games"].std(1) * np.sqrt(g.games) * unit
        print(f"{name}\n  " + "  ".join(f"{lam:g}: {t:+.0f} ± {e:.1f}" for lam, t, e in zip(LAMS, total, error)))
        worth = (total[:len(LAMS)] / WORTH["harm"][0]) ** 2 / r["squares"]
        print("  mean square " + " ".join(f"{lam:g}: {s:.4f}" for lam, s in zip(LAMS, r["squares"])))
        print("  a game's worth along the loss " + " ".join(f"{lam:g}: {w:.1f}" for lam, w in zip(LAMS, worth)))


if __name__ == "__main__":
    main()
