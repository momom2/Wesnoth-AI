"""The trunk's weight gradients told apart, beside the pass that sums them: by the kind of row they come from, by the stretch of the
game and by the side's faction (docs/weights_by_kind_prereg_20261230.md). It asks whether rows or games of different kinds would teach weights
of their own different things. Nothing is told apart unless a pass over kept memories records (`recording`), and what it sums is the same gradient.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from wesnoth_ai.host_copy import to_device, to_host
from wesnoth_ai.model_output import TokenKind

KINDS = ("hexes", "own units", "other units", "the rest")
STRETCHES = (3, 8)                          # a side's turns 1 to 3, 4 to 8, and from the 9th on
WEIGHTS = ("self_attn.in_proj_weight", "self_attn.out_proj.weight", "linear1.weight", "linear2.weight")

ACTIVE: Optional["GradientParts"] = None    # what the trunk's backward sums into, while a pass records


class GradientParts:
    """Sums by (stretch, kind, layer, weight), float32 on the device: of the group in hand at its loss scale, and of the groups of one
    faction, which come one after the other. A faction's sums then go to main memory, float16 at a scale of their own."""

    def __init__(self, device: torch.device):
        self.device = device
        self.rows: List[Optional[torch.Tensor]] = []          # by kind, the rows of the forward in hand
        self.stretch = 0
        self.held: Dict[Tuple[int, int, int, int], torch.Tensor] = {}
        self.total: Dict[Tuple[int, int, int, int], torch.Tensor] = {}
        self.faction: Optional[str] = None
        self.parts: Dict[Tuple[str, int, int], Dict[str, torch.Tensor]] = {}          # by (faction, stretch, kind)
        self.scales: Dict[Tuple[str, int, int], Dict[str, float]] = {}

    def read(self, layout, raws: Sequence, turn: int) -> None:
        """The rows of a forward over `layout`, each side's turn number `turn` (from 0)."""
        units = np.flatnonzero(layout.kind == TokenKind.UNIT)             # in the raws' order: decision after decision
        own = np.concatenate([r.unit_side_ids for r in raws]) == 0
        hexes = layout.kind == TokenKind.HEX
        rows = [np.flatnonzero(hexes), units[own], units[~own], np.flatnonzero(~hexes & (layout.kind != TokenKind.UNIT))]
        on = to_device(torch.from_numpy(np.concatenate(rows)), self.device).split([len(r) for r in rows])
        self.rows = [r if len(r) else None for r in on]
        self.stretch = int(np.searchsorted(STRETCHES, turn, side="right"))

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

    def next_group(self, faction: str) -> None:
        """The game-sides of the group to come are all of `faction`."""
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

    def drop(self) -> None:
        for g in self.held.values():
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
        """What torch.save takes: `parts` times `scales` over `game_sides` add up to the pass's mean over its game-sides."""
        self.put_away()
        return {"kinds": KINDS, "stretches": STRETCHES, "game_sides": int(sides), "parts": self.parts, "scales": self.scales}


@contextmanager
def recording(parts: Optional[GradientParts]):
    """The trunk's backward passes within sum into `parts` (None: nothing is recorded)."""
    global ACTIVE
    before, ACTIVE = ACTIVE, parts
    try:
        yield
    finally:
        ACTIVE = before
