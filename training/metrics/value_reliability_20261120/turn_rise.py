#!/usr/bin/env python3
"""Where in a side's turn the estimate rises
(docs/audit_fixes_prereg_20261125.md, "2026-12-16"), read from the
decision logs of the loop's own games. No game is played and no network
is run.

For each of a side's first own turns:
- `by_kind`: the estimate's change from the turn's first decision to its
  last, split by the kind of decision the change follows (the estimate
  at the next decision of the turn less the estimate at this one), and
  the change across the enemy's turn that follows. The parts add up to
  the turn's rise.
- `by_place`: the estimate less the result at each decision of the turn
  by its place in it (the first, the second, ...; PLACES and later
  together).

    python training/metrics/value_reliability_20261120/turn_rise.py \\
        --run C:/Users/momom2/wesnoth_runs/simple_loop --rounds 996 1027 --out turn_rise_996_1027.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from where_optimism import END_TURN, KINDS, gap, load  # noqa: E402

PLACES = 10                        # a turn's decisions read one by one; later ones together


def by_place(d: Dict[str, np.ndarray], turns: int) -> dict:
    out: dict = {}
    for t in range(turns):
        in_turn = d["turn"] == t
        row = {str(k + 1): gap(d, in_turn & (d["place"] == k)) for k in range(PLACES)}
        row[f"{PLACES + 1}+"] = gap(d, in_turn & (d["place"] >= PLACES))
        out[str(t + 1)] = row
    return out


def by_kind(d: Dict[str, np.ndarray], turns: int) -> dict:
    last = d["kind"] == END_TURN
    same_side_next = np.r_[d["gside"][1:] == d["gside"][:-1], False]
    change = np.r_[d["v"][1:] - d["v"][:-1], 0.0]          # the next decision's estimate less this one's
    within = same_side_next & ~last                         # the next decision is in the same turn
    across = same_side_next & last                          # the next decision opens the side's next turn
    size = int(d["game"].max()) + 1

    def per_turn(mask: np.ndarray, started: np.ndarray) -> dict:
        """The summed change over `mask`, per turn started: a ratio of
        sums over games, with its linearised standard error."""
        s = np.bincount(d["game"][mask], weights=change[mask], minlength=size)
        m = float(s.sum() / started.sum())
        return {"per_turn": m, "se": float(math.sqrt(((s - m * started) ** 2).sum()) / started.sum()),
                "decisions_per_turn": float(mask.sum() / started.sum()),
                "per_decision": float(change[mask].mean()) if mask.any() else 0.0}

    out: dict = {}
    for t in range(turns):
        in_turn = d["turn"] == t
        started = np.bincount(d["game"][in_turn & (d["place"] == 0)], minlength=size).astype(float)
        row = {"turns": int(started.sum()), "rise": per_turn(in_turn & within, started),
               "across_the_enemy_turn": per_turn(in_turn & across, started)}
        for k, name in KINDS.items():
            if k != END_TURN:
                row[f"after_{name}"] = per_turn(in_turn & within & (d["kind"] == k), started)
        out[str(t + 1)] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--rounds", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--turns", type=int, default=8, help="the side's first own turns to read")
    args = ap.parse_args()
    d = load(args.run, *args.rounds)
    res = {"rounds": list(args.rounds), "by_kind": by_kind(d, args.turns), "by_place": by_place(d, args.turns)}
    args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    names = [f"after_{name}" for k, name in KINDS.items() if k != END_TURN]
    print("own turn   rise          " + "".join(f"{n:26s}" for n in names) + "across the enemy's turn")
    for t, row in res["by_kind"].items():
        cells = [f"{row['rise']['per_turn']:+.3f} +- {row['rise']['se']:.3f}"]
        cells += [f"{row[n]['per_turn']:+.3f} +- {row[n]['se']:.3f} ({row[n]['decisions_per_turn']:4.1f})" for n in names]
        cells.append(f"{row['across_the_enemy_turn']['per_turn']:+.3f} +- {row['across_the_enemy_turn']['se']:.3f}")
        print(f"{t:>8s}   " + "   ".join(cells))
    print("the estimate less the result by the decision's place in the turn")
    print("own turn   " + "".join(f"{k:>8s}" for k in next(iter(res["by_place"].values()))))
    for t, row in res["by_place"].items():
        print(f"{t:>8s}   " + "".join(f"{g['v_minus_z']:+8.3f}" if g["n"] else "        " for g in row.values()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
