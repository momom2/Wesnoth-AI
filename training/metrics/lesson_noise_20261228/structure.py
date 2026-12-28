"""How a side's win estimate moves over a game, for its own estimate and for the mean of both sides': the mean squared change over k of the
side's decisions. A true chance moves by independent steps, so its squared change grows in proportion to k; an error that comes and goes adds a
constant once k is longer than its memory. From the logs the survey extracted, games against itself.

    python structure.py FIRST_ROUND LAST_ROUND
"""
import sys
from pathlib import Path

import numpy as np
import psutil

LOGS = Path("C:/Users/momom2/wesnoth_runs/surveys_20261228/logs")
LAGS = [1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120]


def both_views(log: dict) -> tuple:
    """(own estimates, the mean with the other side's latest one, which decisions exist), a row a game-side of games against itself."""
    length = log["s_T"]
    n, longest = len(length), int(length.max())
    there = np.arange(longest)[None] < length[:, None]
    v, turn = np.zeros((n, longest), np.float32), np.zeros((n, longest), np.int32)
    v[there], turn[there] = log["v"], log["turn"]
    sides = {}
    for i in np.where(~log["s_past"])[0]:
        sides.setdefault(int(log["s_game"][i]), []).append(i)
    other = np.full(n, -1)
    for pair in sides.values():
        if len(pair) == 2:
            other[pair] = pair[::-1]
    last = np.full((n, int(turn.max()) + 1), np.nan, np.float32)          # a turn's last estimate
    row, at = np.where(there)
    last[row, turn[row, at]] = v[row, at]
    before = turn - (log["s_side"] == 1)[:, None]                         # the other side's latest turn before this decision
    theirs = np.where(before >= 0, -last[np.maximum(other, 0)[:, None], np.maximum(before, 0)], np.nan)
    pairs = other >= 0
    return v[pairs], np.where(np.isnan(theirs), v, (v + theirs) / 2)[pairs], there[pairs]


def main() -> None:
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    first, last = int(sys.argv[1]), int(sys.argv[2])
    moved, count = np.zeros((2, len(LAGS))), np.zeros(len(LAGS))
    for p in sorted(LOGS.glob("r_*.npz")):
        if int(p.stem[2:6]) < first or int(p.stem[7:11]) > last:
            continue
        with np.load(p) as log:
            *views, there = both_views(log)
        for i, k in enumerate(LAGS):
            if k < there.shape[1]:
                count[i] += there[:, k:].sum()
                for j, u in enumerate(views):
                    moved[j, i] += ((u[:, k:] - u[:, :-k]) ** 2 * there[:, k:]).sum()
    print(f"rounds {first} to {last}\nover        " + " ".join(f"{k:7d}" for k in LAGS))
    for name, x in zip(("own", "both"), moved / count):
        print(f"{name:11s} " + " ".join(f"{y:7.4f}" for y in x))
        print("  each more " + " " * 8 + " ".join(f"{y:7.4f}" for y in np.diff(x) / np.diff(LAGS)))


if __name__ == "__main__":
    main()
