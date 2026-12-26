"""The straight line through the loop's matches at its present learning rate: whether the rate is to be halved, and
whether the loop trains its network (the rules of docs/own_games_rate_prereg_20261225.md).

    python line.py <the loop's folder> [--through ROUND]        as of that round's match
"""
import json
import sys
from pathlib import Path

import numpy as np

HALVES, TRAINS = (11, 16), 20            # the matches the halving's line goes through, fewest and most; the test's


def line(matches):
    """(slope in Elo a round, its error), each match weighed by its own error."""
    x, y, se = (np.array([m[k] for m in matches], float) for k in ("step", "elo", "se"))
    w = se ** -2
    x = x - (w * x).sum() / w.sum()
    return float((w * x * y).sum() / (w * x * x).sum()), float((w * x * x).sum() ** -0.5)


def main() -> None:
    loop = Path(sys.argv[1])
    last = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 9
    matches = [m for m in json.loads((loop / "matches.json").read_text(encoding="utf-8")) if m["step"] <= last]
    rounds = [json.loads(r) for r in (loop / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
    rounds = [r for r in rounds if r["round"] <= last]
    rate = rounds[-1]["lr"]
    before = max((r["round"] for r in rounds if r["lr"] != rate), default=0)
    here = [m for m in matches if m["step"] >= before]      # the match after the old rate's last round is the first
    print(f"{len(here)} matches at the rate {rate:g}, rounds {here[0]['step']} to {here[-1]['step']}")
    if len(here) < HALVES[0]:
        print(f"the halving is read from {HALVES[0]} matches on")
    else:
        used = here[-HALVES[1]:]
        slope, error = line(used)
        print(f"through the last {len(used)}: {slope:+.3f} +- {error:.3f} Elo a round: "
              + ("HALVE the rate" if slope <= 0 else "the rate stays"))
    if len(matches) >= TRAINS:
        slope, error = line(matches[-TRAINS:])
        print(f"through the last {TRAINS} at any rate: {slope:+.3f} +- {error:.3f}, {slope / error:.1f} of its errors: "
              + ("the loop trains the network" if slope > 3 * error else "not shown that the loop trains the network"))


if __name__ == "__main__":
    main()
