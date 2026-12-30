"""The trunk's weight gradients told apart, beside the pass that sums them: by the kind of row they come from, by the stretch of the
game and by the side's faction; and the gradient of a vector for each hex of each map, added to the rows that stand there, and for each type of
row, before the first layer and after the last (docs/weights_by_kind_prereg_20261230.md). It asks whether rows or games of different kinds would teach
weights of their own different things, and what a map known by heart would. Nothing is told apart unless a pass over kept memories records
(`recording`), and what it sums is the same gradient, over the same rows where the way back goes over drawn ones
(wesnoth_ai/turn_trunk.py).
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch

from wesnoth_ai.hip_trunk import _NORM_ROWS
from wesnoth_ai.hip_turns import SPARE, Listed
from wesnoth_ai.host_copy import to_device, to_host
from wesnoth_ai.model_output import TokenKind

KINDS = ("hexes", "own units", "other units", "the rest")
STRETCHES = (3, 8)                          # a side's turns 1 to 3, 4 to 8, and from the 9th on
WEIGHTS = ("self_attn.in_proj_weight", "self_attn.out_proj.weight", "linear1.weight", "linear2.weight")
SPAN = 64                                   # a map's width and height at most
PLACES = 41_452                             # the hexes of the pool's 21 maps, for each of the two sides
TYPES = ("the types of rows", 0)            # the first board: its "hexes" are what a row is, IDS to a slot (`_types`)
IDS = 512
PIECE = 64                                  # the rows a thread sums at most: some types have thousands in a forward

ACTIVE: Optional["GradientParts"] = None    # what the trunk's backward sums into, while a pass records


class _ByKind(NamedTuple):
    """A list of rows told apart."""
    whole: Listed
    n: int                                      # how many rows it has
    kinds: List[Tuple[Listed, torch.Tensor]]    # by kind, its rows as a list of their own, and where they stand in the whole


class GradientParts:
    """Sums by (stretch, kind, layer, weight), float32 on the device: of the group in hand at its loss scale, and of the groups of one
    faction, which come one after the other. A faction's sums then go to main memory, float16 at a scale of their own. The vectors of
    hexes and types are summed over all factions, by map and side (`boards`), before the first layer and after the last."""

    def __init__(self, device: torch.device, width: int, layers: int):
        self.device, self.layers = device, layers
        self.boards: List[Tuple[str, int]] = [TYPES]          # (map, side), numbered as they come
        self.sides: Sequence[int] = ()                        # the game-sides of the forward in hand, by number in the group
        self.turn = 0                                         # and which of its turns the forward has of each
        self.group: List[int] = []                            # the board of each game-side of the group
        self.place_of = np.zeros(0, dtype=np.int64)           # by board, x and y: 1 + the hex's vector, 0 for none
        self.codes: List[np.ndarray] = []                     # the reverse: the hexes in their vectors' order
        self.placed: Sequence[torch.Tensor] = ()              # the forward's rows in the order of their vectors, and how to sum them
        self.held_places, self.places = (torch.zeros(2, PLACES + SPAN ** 2, width, device=device) for _ in range(2))
        self.kind = np.zeros(0, dtype=np.int64)               # of each row of the forward in hand
        self.split: Dict[int, _ByKind] = {}                   # the lists of its rows that its way back has gone over
        self.ends: Tuple[Dict[int, torch.Tensor], ...] = ({}, {})               # before the first layer and after the last, its parts' gradients by their first row
        self.stretch = 0
        self.held: Dict[Tuple[int, int, int, int], torch.Tensor] = {}
        self.total: Dict[Tuple[int, int, int, int], torch.Tensor] = {}
        self.faction: Optional[str] = None
        self.parts: Dict[Tuple[str, int, int], Dict[str, torch.Tensor]] = {}          # by (faction, stretch, kind)
        self.scales: Dict[Tuple[str, int, int], Dict[str, float]] = {}

    def read(self, layout, turns: Sequence) -> None:
        """The rows of a forward over `layout` of `turns` (tools/turn_walk.py), `self.turn` of each of `self.sides`."""
        raws = [r for x in turns for r in x.rows.raws]
        units = layout.kind == TokenKind.UNIT                             # in the raws' order: decision after decision
        self.kind, self.split, self.ends = np.where(layout.kind == TokenKind.HEX, 0, 3), {}, ({}, {})
        self.kind[units] = np.where(np.concatenate([r.unit_side_ids for r in raws]) == 0, 1, 2)
        self.stretch = int(np.searchsorted(STRETCHES, self.turn, side="right"))
        self._read_places(layout, raws, np.repeat([self.group[i] for i in self.sides], [len(x.rows.raws) for x in turns]))

    def _read_places(self, layout, raws: Sequence, board: np.ndarray) -> None:
        """Which rows stand on which hex, and which are of which type, each row once for either. The tokens are every hex, unit,
        recruit and sighting of the raws, then those without a place."""
        some = [getattr(r, f"{what}_{axis}s") for axis in "xy" for what in ("hex", "unit", "recruit", "sight") for r in raws]
        xs, ys = some[:len(some) // 2], some[len(some) // 2:]
        n = [0 if x is None else len(x) for x in xs]
        x, y = (np.concatenate([a for a in of if a is not None]) for of in (xs, ys))
        if x.max() >= SPAN or y.max() >= SPAN:
            raise ValueError(f"a map wider or higher than {SPAN} hexes")
        code = (np.repeat(np.tile(board, 4), n) * SPAN + x) * SPAN + y
        some = np.flatnonzero(layout.src < len(code))
        types = np.full(len(layout.src), 5 * IDS) + layout.kind
        types[some] = _types(raws)[layout.src[some]]
        rows, code = np.concatenate([some, np.arange(len(types))]), np.concatenate([code[layout.src[some]], types])
        order = np.argsort(code, kind="stable")
        hexes, count = np.unique(code[order], return_counts=True)
        new = hexes[self.place_of[hexes] == 0]
        if len(new):
            known = sum(map(len, self.codes))
            if known + len(new) > self.places.shape[1]:
                raise ValueError(f"more than {PLACES} hexes of maps")
            self.place_of[new] = np.arange(known + 1, known + 1 + len(new))
            self.codes.append(new)
        pieces = -(-count // PIECE)                                          # of each hex or type: the last may be short
        long = np.full(pieces.sum(), PIECE)
        long[np.cumsum(pieces) - 1] = count - (pieces - 1) * PIECE
        self.placed = tuple(to_device(torch.from_numpy(a.astype(np.int64)), self.device) for a in (rows[order], long, pieces, self.place_of[hexes] - 1))

    def at_ends(self, layer: int, first: int, before: torch.Tensor, after: torch.Tensor) -> None:
        """The gradients in the rows before and after `layer`, of the forward's part from row `first` on. Before the first layer and
        after the last, their sums over the forward by hex and by type are the gradients of vectors added there."""
        rows, long, pieces, vectors = self.placed
        for end, at, g in ((0, 0, before), (1, self.layers - 1, after)):
            if layer != at:
                continue
            parts = self.ends[end]
            parts[first] = g
            if sum(map(len, parts.values())) == len(self.kind):
                g = torch.cat([parts[lo] for lo in sorted(parts)])
                parts.clear()
                sums = torch.segment_reduce(g.index_select(0, rows).float(), "sum", lengths=long)
                self.held_places[end].index_add_(0, vectors, torch.segment_reduce(sums, "sum", lengths=pieces))         # each vector once

    def _by_kind(self, first: int, listed: Listed) -> _ByKind:
        """The host reads the list, of the forward's part from row `first` on: the card may have drawn it."""
        if id(listed) not in self.split:
            rows = to_host(listed.rows).numpy()
            rows = rows[1:1 + rows[0]]
            at = [np.flatnonzero(self.kind[first + rows] == k) for k in range(len(KINDS))]
            flat = [a.astype(np.int32) for some in at for a in (np.concatenate([[len(some)], rows[some], np.zeros(SPARE)]), some)]
            on = to_device(torch.from_numpy(np.concatenate(flat)), self.device).split([len(a) for a in flat])
            self.split[id(listed)] = _ByKind(listed, len(rows), [(Listed(r, listed.before), a) for r, a in zip(on[::2], on[1::2])])
        return self.split[id(listed)]

    def gradients(self, layer: int, first: int, kernels, dys: Sequence[torch.Tensor], xs: Sequence[torch.Tensor],
                  parts: Sequence[torch.Tensor], listed: Listed, listed_in: Listed):
        """`TrunkKernels.gradients` of the listed rows of the forward's part from row `first` on, taken a kind at a time."""
        rows, rows_in, whole = self._by_kind(first, listed), self._by_kind(first, listed_in), None
        norms = [p[:-(-rows.n // _NORM_ROWS)].sum(0) for p in parts]       # the parts are of all the kinds' rows together
        for kind, ((some, at), (some_in, at_in)) in enumerate(zip(rows.kinds, rows_in.kinds)):
            if not len(at) and not len(at_in):
                continue
            of = [d.index_select(0, a) if len(a) else d for d, a in zip(dys, (at_in, at, at, at))]           # none are read of no rows
            weights, biases, _ = kernels.gradients(of, xs, parts, some, some_in)
            for n, g in enumerate(weights):
                key = (self.stretch, kind, layer, n)
                if key in self.held:
                    self.held[key] += g
                else:
                    self.held[key] = g.clone()
            if whole is None:
                whole = weights, biases, norms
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
        and the types' vectors: `places` [before the first layer or after the last, hexes, width] times the end's `place_scales`, each
        hex a board's number, x and y in base SPAN (`place_codes`)."""
        self.put_away()
        codes = np.concatenate([*self.codes, np.zeros(0, dtype=np.int64)])
        vectors = self.places[:, :len(codes)]
        tops = [float(v.abs().max()) if len(codes) else 0.0 for v in vectors]
        return {"kinds": KINDS, "stretches": STRETCHES, "game_sides": int(sides), "parts": self.parts, "scales": self.scales,
                "boards": self.boards, "place_codes": torch.from_numpy(codes), "place_scales": tops,
                "places": torch.stack([to_host((v / max(top, 1e-30)).half()) for v, top in zip(vectors, tops)])}


def _types(raws: Sequence) -> np.ndarray:
    """What every hex, unit, recruit and sighting of the raws is, in that order: its slot times IDS and a number, of a hex its first
    terrain and of the others the unit type. The slots: hexes, own units, other units, recruits, sightings; 5 is the rest's."""
    def of(name: str) -> np.ndarray:
        return np.concatenate([np.zeros(0, dtype=np.int64), *(a for a in (getattr(r, name) for r in raws) if a is not None)]).astype(np.int64)
    terrain, units = of("hex_terrain_ids"), of("unit_type_ids")
    numbers = (np.log2((terrain & -terrain).clip(1)).astype(np.int64), units, of("recruit_type_ids"), of("sight_type_ids"))
    if max(int(a.max(initial=0)) for a in numbers) >= IDS:
        raise ValueError(f"a type's number is not under {IDS}")
    slots = (0, 1 + (of("unit_side_ids") != 0), 3, 4)
    return np.concatenate([a + slot * IDS for a, slot in zip(numbers, slots)])


@contextmanager
def recording(parts: Optional[GradientParts]):
    """The trunk's backward passes within sum into `parts` (None: nothing is recorded)."""
    global ACTIVE
    before, ACTIVE = ACTIVE, parts
    try:
        yield
    finally:
        ACTIVE = before
