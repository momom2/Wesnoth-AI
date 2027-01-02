"""What of a game's later events a walk is credited with.

A decision is weighed by what came after it, by the critic's word from move to move (tools/pg_game_pass.py), and most of what
comes after a walk has nothing to do with it: the fights at the other end of the map go on as they would have. Of WHERE a unit
goes, given that it walks now, later events say something if they are the same unit's, or if they happen near the hex where it
set out; those farther away are noise (training/metrics/lesson_truth_20261230/README.md, "Credit by nearness"). So that part of
a walk may be weighed by `near_changes` alone. The choices before it, which unit acts and that it walks, are weighed by all
that came after, like every other decision.

Near is what lies near the hex a walk begins at: that hex is the same whichever way the unit goes.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

# Whom and where an order concerns: the unit that walks or fights, the one it attacks (numbers within the game), and two
# hexes, x and y each: where a walk begins and ends, those of the two that fight, twice a recruit's. -1: none.
Event = Tuple[int, int, int, int, int, int]
NO_EVENT: Event = (-1,) * 6


def event_of(core, command: Sequence, numbers: Dict[str, int], last: Event = NO_EVENT) -> Event:
    """The event of `command`, about to be applied to the Rust `core`. `numbers` gives each unit its number and grows with them;
    `last`: the event before it, which the choice of an advancement belongs to."""
    def number(x: int, y: int) -> int:
        uid = core.unit_id_at(x, y)
        return -1 if uid is None else numbers.setdefault(uid, len(numbers))

    kind, *rest = command
    if kind == "move":
        xs, ys = rest[:2]
        return number(xs[0], ys[0]), -1, int(xs[0]), int(ys[0]), int(xs[-1]), int(ys[-1])
    if kind == "attack":
        ax, ay, dx, dy = (int(v) for v in rest[:4])
        return number(ax, ay), number(dx, dy), ax, ay, dx, dy
    if kind == "recruit":
        x, y = (int(v) for v in rest[1:3])
        return -1, -1, x, y, x, y
    return last if kind == "advance" else NO_EVENT


def hexes_apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The distance between 0-indexed hexes [..., 2], the odd columns half a hex lower."""
    dq = a[..., 0] - b[..., 0]
    dr = (a[..., 1] - (a[..., 0] >> 1)) - (b[..., 1] - (b[..., 0] >> 1))
    return np.maximum(np.maximum(np.abs(dq), np.abs(dr)), np.abs(dq + dr))


def near_changes(changes: np.ndarray, events: np.ndarray, at: Sequence[int], lam: float, radius: int) -> np.ndarray:
    """For each walk of `at` (its place in the game's log) the change there and those after it that are of its own unit, or of a
    fight against it, or that lie within `radius` hexes of where it began; each counts for lam to the power of the decisions
    between, all of them. `changes` [n] and `events` [n, 6] are of every decision of the game, of both sides."""
    at, n = np.asarray(at, dtype=np.int64), len(changes)
    later = np.arange(n) - at[:, None]
    unit = events[at, 0][:, None]
    own = (unit >= 0) & ((events[:, 0] == unit) | (events[:, 1] == unit))
    places = events[:, 2:].reshape(n, 2, 2)
    near = (places[:, 0, 0] >= 0) & (hexes_apart(places[at, 0][:, None, None], places).min(-1) <= radius)
    return np.where((later >= 0) & (own | near), float(lam) ** np.maximum(later, 0), 0.0) @ changes
