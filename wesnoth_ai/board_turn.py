"""A board from its other end.

Most boards for two look the same from either end: turned by half a circle, or mirrored, the board comes to lie on itself, one
start on the other. A network that reads coordinates learns such a board twice, once from each end, and nearly apart
(docs/board_turn_prereg_20261229.md, "The measure again"). So a judge that reads a board from both ends has two opinions of it,
and their mean is truer than either (training/metrics/lesson_truth_20261230/README.md, "A board read from both ends").

`board_turn(hexes)` finds the turn or mirror of the hex grid that lays a board best on itself; it is None for a board without one
(SAME). `laid(staged, turns)` is a batch of observations on boards laid so. Distances and neighbours stay what they are.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from wesnoth_ai.encoder import FIGHT_COLS, MAX_MAP_SIZE, PARITY_WEAPON_SLOTS, ROWS2_FIGHT_AT, StagedBatch
from wesnoth_ai.host_copy import to_device

SAME = 0.65             # the share of a board's hexes that must fall on one of the same terrain (the pool's boards lie over 0.65 or under 0.60)
REACH = 8               # how far from the board's own middle, in half hexes, the middle of the turn is looked for
COVER = 0.6             # the share of the hexes that must fall on the board at all
FIGHTS = slice(ROWS2_FIGHT_AT, ROWS2_FIGHT_AT + 6 * PARITY_WEAPON_SLOTS * FIGHT_COLS)   # a unit row's fights, by the six hexes around it


@dataclass(frozen=True)
class BoardTurn:
    """x' = across - x; the height Y = 2 y + (x odd) becomes down + way Y (0-indexed, in half hexes: the odd columns lie half a
    hex lower), way -1 in a turn by half a circle and 1 in a mirror. Numbers, or a tensor's entries, one a row."""
    way: int
    across: int
    down: int

    def places(self, xs, ys) -> Tuple:
        x = self.across - xs
        return x, (self.down + self.way * (2 * ys + (xs & 1)) - (x & 1)) // 2


def best_turn(xs: np.ndarray, ys: np.ndarray, codes: np.ndarray) -> Tuple[float, Optional[BoardTurn]]:
    """(the share of hexes that fall on one of the same terrain, the turn or mirror) that lays the board best on itself."""
    W, H = int(xs.max()) + 1, int(ys.max()) + 1
    grid = np.full((W, H), -1, dtype=np.int64)
    grid[xs, ys] = codes
    best = (0.0, None)
    for way, middle in ((-1, 2 * H - 1), (1, 0)):
        for across in range(W - 1 - REACH, W + REACH):
            for down in range(middle - REACH, middle + REACH + 1):
                if (across + down) & 1:
                    continue                                        # it would lay hexes between hexes
                turn = BoardTurn(way, across, down)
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


def laid(staged: StagedBatch, turns: Sequence[Optional[BoardTurn]]) -> StagedBatch:
    """The batch as it reads with each sample's board laid by its turn, where it has one (rows of unit row version 2 or later):
    other places, and the columns that go by the six hexes around a unit, north first and then clockwise, change places with
    these. A place off the board's low end is read from the tables' high end, so a network with a distance term cannot read the
    batch."""
    views = dict(staged.views)
    sizes = {**dict(zip(("unit", "recruit", "hex"), zip(*staged.sizes))), "sight": staged.sighting_counts or ()}
    each = np.array([(0, 0, 0) if t is None else dataclasses.astuple(t) for t in turns], dtype=np.int64)
    rows = {of: np.repeat(each, n, axis=0) for of, n in sizes.items() if sum(n)}
    every = to_device(torch.from_numpy(np.concatenate(list(rows.values())).T.copy()), views["global_feats"].device, pin=False)
    for of, own in zip(rows, every.split([len(r) for r in rows.values()], dim=1)):
        turn = BoardTurn(*own)
        before = [views[f"{of}_{axis}"] for axis in ("xs", "ys")]
        views[f"{of}_xs"], views[f"{of}_ys"] = (torch.where(turn.way == 0, v, new % MAX_MAP_SIZE)
                                                for v, new in zip(before, turn.places(*before)))
        if of in ("unit", "recruit"):
            feats = views[f"{of}_feats"].clone()
            fights = feats[:, FIGHTS].reshape(len(feats), 6, -1)
            way = turn.way[:, None, None]
            there = torch.where(way > 0, fights.flip(1).roll(1, 1), fights.roll(3, 1))
            feats[:, FIGHTS] = torch.where(way == 0, fights, there).flatten(1)
            views[f"{of}_feats"] = feats
    return dataclasses.replace(staged, views=views)
