"""The trunk's weight gradients told apart, beside the pass that sums them: by the kind of row they come from, by the stretch of the
game and by the side's faction; and the gradient of a vector for each hex of each map, added to the rows that stand there
(docs/weights_by_kind_prereg_20261230.md). It asks whether rows or games of different kinds would teach weights of their own different things, and
what a map known by heart would. Nothing is told apart unless a pass over kept memories records (`recording`), and what it sums is the same gradient.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from wesnoth_ai.host_copy import to_device, to_host
from wesnoth_ai.model_output import TokenKind
from wesnoth_ai.tables import add_rows

KINDS = ("hexes", "own units", "other units", "the rest")
STRETCHES = (3, 8)                          # a side's turns 1 to 3, 4 to 8, and from the 9th on
WEIGHTS = ("self_attn.in_proj_weight", "self_attn.out_proj.weight", "linear1.weight", "linear2.weight")
SPAN = 64                                   # a map's width and height at most
PLACES = 40_000                             # the hexes of the pool's 21 maps, for each of the two sides: 38,726 in the maps' boxes

ACTIVE: Optional["GradientParts"] = None    # what the trunk's backward sums into, while a pass records


class GradientParts:
    """Sums by (stretch, kind, layer, weight), float32 on the device: of the group in hand at its loss scale, and of the groups of one
    faction, which come one after the other. A faction's sums then go to main memory, float16 at a scale of their own. The hexes'
    vectors are summed over all factions, by map and side (`boards`)."""

    def __init__(self, device: torch.device, width: int):
        self.device = device
        self.boards: List[Tuple[str, int]] = []               # (map, side), numbered as they come
        self.sides: Sequence[int] = ()                        # the game-sides of the forward in hand, by number in the group
        self.group: List[int] = []                            # the board of each game-side of the group
        self.place_of = np.zeros(0, dtype=np.int64)           # by board, x and y: 1 + the hex's vector, 0 for none
        self.codes: List[np.ndarray] = []                     # the reverse: the hexes in their vectors' order
        self.placed = (None, None, None)                      # the rows that stand on a hex, which of the forward's hexes, their vectors
        self.held_places, self.places = (torch.zeros(PLACES, width, device=device) for _ in range(2))
        self.rows: List[Optional[torch.Tensor]] = []          # by kind, the rows of the forward in hand
        self.stretch = 0
        self.held: Dict[Tuple[int, int, int, int], torch.Tensor] = {}
        self.total: Dict[Tuple[int, int, int, int], torch.Tensor] = {}
        self.faction: Optional[str] = None
        self.parts: Dict[Tuple[str, int, int], Dict[str, torch.Tensor]] = {}          # by (faction, stretch, kind)
        self.scales: Dict[Tuple[str, int, int], Dict[str, float]] = {}

    def read(self, layout, turns: Sequence) -> None:
        """The rows of a forward over `layout` of `turns` (tools/turn_walk.py), each the same number of its game-side's turns."""
        raws, turn = [r for x in turns for r in x.rows.raws], turns[0].place
        units = np.flatnonzero(layout.kind == TokenKind.UNIT)             # in the raws' order: decision after decision
        own = np.concatenate([r.unit_side_ids for r in raws]) == 0
        hexes = layout.kind == TokenKind.HEX
        rows = [np.flatnonzero(hexes), units[own], units[~own], np.flatnonzero(~hexes & (layout.kind != TokenKind.UNIT))]
        on = to_device(torch.from_numpy(np.concatenate(rows)), self.device).split([len(r) for r in rows])
        self.rows = [r if len(r) else None for r in on]
        self.stretch = int(np.searchsorted(STRETCHES, turn, side="right"))
        self._read_places(layout, raws, np.repeat([self.group[i] for i in self.sides], [len(x.rows.raws) for x in turns]))

    def _read_places(self, layout, raws: Sequence, board: np.ndarray) -> None:
        """Which rows stand on which hex: the tokens are every hex, unit, recruit and sighting of the raws, then those without a place."""
        some = [getattr(r, f"{what}_{axis}s") for axis in "xy" for what in ("hex", "unit", "recruit", "sight") for r in raws]
        xs, ys = some[:len(some) // 2], some[len(some) // 2:]
        n = [0 if x is None else len(x) for x in xs]
        x, y = (np.concatenate([a for a in of if a is not None]) for of in (xs, ys))
        if x.max() >= SPAN or y.max() >= SPAN:
            raise ValueError(f"a map wider or higher than {SPAN} hexes")
        code = (np.repeat(np.tile(board, 4), n) * SPAN + x) * SPAN + y
        rows = np.flatnonzero(layout.src < len(code))
        hexes, which = np.unique(code[layout.src[rows]], return_inverse=True)
        new = hexes[self.place_of[hexes] == 0]
        if len(new):
            known = sum(map(len, self.codes))
            if known + len(new) > PLACES:
                raise ValueError(f"more than {PLACES} hexes of maps")
            self.place_of[new] = np.arange(known + 1, known + 1 + len(new))
            self.codes.append(new)
        self.placed = tuple(to_device(torch.from_numpy(a.astype(np.int64)), self.device) for a in (rows, which, self.place_of[hexes] - 1))

    def at_input(self, dx: torch.Tensor) -> None:
        """The gradient in the layers' input rows: summed by hex, it is that of the hexes' vectors."""
        rows, which, vectors = self.placed
        self.held_places.index_add_(0, vectors, add_rows(dx.index_select(0, rows).float(), which, len(vectors)))       # each vector once

    def gradients(self, layer: int, kernels, dys: Sequence[torch.Tensor], xs: Sequence[torch.Tensor],
                  parts: Sequence[torch.Tensor]):
        """`TrunkKernels.gradients` of all the rows, taken a kind at a time."""
        whole = None
        for kind, rows in enumerate(self.rows):
            if rows is None:
                continue
            weights, biases, norms = kernels.gradients([t.index_select(0, rows) for t in dys], [t.index_select(0, rows) for t in xs], parts)
            for n, g in enumerate(weights):
                key = (self.stretch, kind, layer, n)
                if key in self.held:
                    self.held[key] += g
                else:
                    self.held[key] = g.clone()
            if whole is None:
                whole = weights, biases, norms                             # the norms' come from `parts`: every time the same
            else:
                for to, g in zip((*whole[0], *whole[1]), (*weights, *biases)):
                    to += g
        return whole

    def next_group(self, faction: str, boards: Sequence[Tuple[str, int]]) -> None:
        """The game-sides of the group to come are all of `faction`; `boards`: the map and the side of each."""
        self.boards += [b for b in dict.fromkeys(boards) if b not in self.boards]
        self.group = [self.boards.index(b) for b in boards]
        self.place_of = np.concatenate([self.place_of, np.zeros(len(self.boards) * SPAN ** 2 - len(self.place_of), dtype=np.int64)])
        if faction != self.faction:
            self.put_away()
            self.faction = faction

    def keep(self, scale: float) -> None:
        """The group in hand counts: its sums, a loss's, go into the faction's as an ascent direction."""
        for key, g in self.held.items():
            if key not in self.total:
                self.total[key] = torch.zeros_like(g)
            self.total[key].sub_(g, alpha=1.0 / scale)
            g.zero_()
        self.places.sub_(self.held_places, alpha=1.0 / scale)
        self.held_places.zero_()

    def drop(self) -> None:
        for g in (*self.held.values(), self.held_places):
            g.zero_()

    def put_away(self) -> None:
        """The faction's sums, to main memory."""
        if not self.total or self.faction is None:
            return
        tops = torch.stack([g.abs().max() for g in self.total.values()]).tolist()
        for ((stretch, kind, layer, n), g), top in zip(self.total.items(), tops):
            cell, name = (self.faction, stretch, kind), f"model.encoder.layers.{layer}.{WEIGHTS[n]}"
            if cell in self.parts and name in self.parts[cell]:
                raise ValueError(f"the groups of {self.faction} do not come one after the other")
            self.parts.setdefault(cell, {})[name] = to_host((g / max(top, 1e-30)).half())
            self.scales.setdefault(cell, {})[name] = top
            g.zero_()

    def summary(self, sides: int) -> Dict:
        """What torch.save takes: `parts` times `scales` over `game_sides` add up to the pass's mean over its game-sides. The hexes'
        vectors: `places` [hexes, width] times `place_scale`, each hex a board's number, x and y in base SPAN (`place_codes`)."""
        self.put_away()
        codes = np.concatenate([*self.codes, np.zeros(0, dtype=np.int64)])
        vectors = self.places[:len(codes)]
        top = float(vectors.abs().max()) if len(codes) else 0.0
        return {"kinds": KINDS, "stretches": STRETCHES, "game_sides": int(sides), "parts": self.parts, "scales": self.scales,
                "boards": self.boards, "place_codes": torch.from_numpy(codes), "places": to_host((vectors / max(top, 1e-30)).half()), "place_scale": top}


@contextmanager
def recording(parts: Optional[GradientParts]):
    """The trunk's backward passes within sum into `parts` (None: nothing is recorded)."""
    global ACTIVE
    before, ACTIVE = ACTIVE, parts
    try:
        yield
    finally:
        ACTIVE = before
