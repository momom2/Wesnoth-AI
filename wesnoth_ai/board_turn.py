"""The board as the second side sees it, laid so that both sides play it from the same end.

Most boards for two look the same from either end: turned by half a circle, or mirrored, the board comes to lie on itself, one
start on the other. A network that reads coordinates learns such a board twice, once from each end. Under the unit row's version 4
(encoder.py) the second side's rows carry the coordinates they have on the board laid so. The rules know no direction, and
distances and neighbours stay what they are, so nothing else changes; actions name rows, not places.

`board_turn(hexes)` finds the turn or mirror of the hex grid that lays the board best on itself. It is None for a board without
one (SAME), which both sides go on seeing as it lies.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

SAME = 0.65             # the share of a board's hexes that must fall on one of the same terrain (the pool's boards lie over 0.65 or under 0.60)
REACH = 8               # how far from the board's own middle, in half hexes, the middle of the turn is looked for
COVER = 0.6             # the share of the hexes that must fall on the board at all
TABLE = 128             # encoder.MAX_MAP_SIZE: a coordinate that falls off the board's low end is read from the tables' high end


@dataclass(frozen=True)
class BoardTurn:
    """x' = across - x; the height Y = 2 y + (x odd) becomes down - Y in a turn, down + Y in a mirror (0-indexed, in half hexes:
    the odd columns lie half a hex lower)."""
    mirror: bool
    across: int
    down: int

    def places(self, xs: np.ndarray, ys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = self.across - xs
        height = self.down + (1 if self.mirror else -1) * (2 * ys + (xs & 1))
        return x, (height - (x & 1)) // 2

    def __call__(self, xs, ys) -> Tuple[np.ndarray, np.ndarray]:
        x, y = self.places(np.asarray(xs), np.asarray(ys))
        return (x % TABLE).astype(np.asarray(xs).dtype), (y % TABLE).astype(np.asarray(ys).dtype)


def best_turn(xs: np.ndarray, ys: np.ndarray, codes: np.ndarray) -> Tuple[float, Optional[BoardTurn]]:
    """(the share of hexes that fall on one of the same terrain, the turn or mirror) that lays the board best on itself."""
    W, H = int(xs.max()) + 1, int(ys.max()) + 1
    grid = np.full((W, H), -1, dtype=np.int64)
    grid[xs, ys] = codes
    best = (0.0, None)
    for mirror in (False, True):
        for across in range(W - 1 - REACH, W + REACH):
            for down in range((0 if mirror else 2 * H - 1) - REACH, (0 if mirror else 2 * H - 1) + REACH + 1):
                if (across + down) & 1:
                    continue                                        # it would lay hexes between hexes
                turn = BoardTurn(mirror, across, down)
                x, y = turn.places(xs, ys)
                on = (x >= 0) & (x < W) & (y >= 0) & (y < H)
                if on.mean() < COVER:
                    continue
                share = float((grid[x[on], y[on]] == codes[on]).mean())
                if share > best[0]:
                    best = (share, turn)
    return best


_FOUND: Dict[bytes, Optional[BoardTurn]] = {}


def board_turn(hexes) -> Optional[BoardTurn]:
    """The turn or mirror that lays the board of `hexes` (classes.Hex) on itself, or None."""
    at = sorted((h.position.x, h.position.y, tuple(sorted(int(t) for t in h.terrain_types)), tuple(sorted(int(m) for m in h.modifiers)))
                for h in hexes)
    names = {t: i for i, t in enumerate(sorted({a[2:] for a in at}))}
    table = np.array([(a[0], a[1], names[a[2:]]) for a in at], dtype=np.int64)
    key = table.tobytes()
    if key not in _FOUND:
        share, turn = best_turn(table[:, 0], table[:, 1], table[:, 2])
        _FOUND[key] = turn if share >= SAME else None
    return _FOUND[key]
