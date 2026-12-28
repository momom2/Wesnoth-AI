"""The self-play pass's loss for a network that reads a side's turn as one
sequence (wesnoth_ai/turn_form.py): tools/pg_game_pass.py's, over a group of
game-sides walked a turn at a time.

Every decision has the loss it has in the other form: minus its weight times
the log probability of its action, and the value head's cross-entropy against
the result, on the trunk's detached row. What differs is what a forward holds:
one turn of each game-side, all its decisions at once, each reading what
entered the turn up to it. The memory is written once a turn, and its gradient
goes back through every turn of the game-side.

A refused decision is a decision like any other: the next one reads the board
as the refusal left it, and the memory is written after the turn's last one.

A turn holds from one decision to over a hundred, so the live game-sides of a
step are forwarded in parts of at most `rows` rows: the device's memory is
bounded by the longest turn, not by how many long ones meet.
"""
from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from tools.pg_pass import head_shapes  # noqa: E402
from wesnoth_ai.host_copy import to_device  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.pg_loss import READINGS, add_readings, signed_loss, stage_actions  # noqa: E402
from wesnoth_ai.turn_form import layout_of, turn_index, whole_turn  # noqa: E402
from wesnoth_ai.turn_rows import TurnRows  # noqa: E402

# The rows a forward holds at most. A turn is about 1,500 rows, the longest of 1,000 games under 10,000.
ROWS = 12_000


@dataclass
class _Turn:
    """One turn of a game-side: its rows, its decisions and the weight of each."""
    rows: TurnRows
    positions: List                         # tools/pg_positions.PGPosition
    weights: Sequence[float]


def turns_of(positions: Sequence, weights: Sequence[float]) -> List[_Turn]:
    """A game-side's turns, from its positions in play order."""
    out, at = [], 0
    for _, group in itertools.groupby(positions, key=lambda p: p.turn):
        ps = list(group)
        out.append(_Turn(rows=whole_turn([p.raw for p in ps]), positions=ps, weights=weights[at:at + len(ps)]))
        at += len(ps)
    return out


class TurnWalk:
    """The loss of groups of game-sides (module docstring). `autocast`: the
    device's, or None; `recompute`: whether a turn's forward is taken again in
    the backward pass, so that the graph keeps the memories alone."""

    def __init__(self, encoder, model, device: torch.device, *, autocast: Optional[torch.dtype], slots: int,
                 recompute: bool, value_loss: bool, rows: int = ROWS):
        self.encoder, self.model, self.device = encoder, model, device
        self.autocast, self.slots, self.recompute = autocast, int(slots), bool(recompute)
        self.value_loss, self.rows = bool(value_loss), int(rows)

    def _parts(self, sides: Sequence[Sequence[_Turn]], live: Sequence[int], t: int) -> List[List[int]]:
        """The live game-sides of turn step `t`, in forwards of at most `rows` rows (a longer turn goes alone)."""
        parts: List[List[int]] = []
        held = 0
        for i in live:
            n = sides[i][t].rows.rows + 2 * self.slots
            if not parts or held + n > self.rows:
                parts.append([])
                held = 0
            parts[-1].append(i)
            held += n
        return parts

    def _step(self, staged, index, batch, memory, w, z, logged):
        """One turn of each game-side of a forward: its summed loss, the
        memories written and its decisions' readings (`pg_loss.signed_loss`)."""
        held = MemoryBatch(padded=memory, counts=[self.slots] * memory.shape[0])
        sink: List[dict] = []
        with self.model.autocast_with_copy(self.device.type, self.autocast, self.autocast is not None):
            streams = self.encoder.embed_staged(staged)
            with self.model.keeping_head_inputs(sink):
                out, written = self.model.forward_turns(streams, index, held)
            value_logits = self.model.value_logits_detached(sink[-1]) if self.value_loss else None
        return (*signed_loss(out.float32(), value_logits, batch, w, z, logged), written)

    def _staged(self, turns: Sequence[_Turn], results: Sequence[float], closing: bool):
        """`_step`'s arguments but for the memory, on the device."""
        layout = layout_of([x.rows for x in turns], self.slots, closing=closing)
        positions = [p for x in turns for p in x.positions]
        staged = self.encoder.stage_raws([r for x in turns for r in x.rows.raws], device=self.device)
        batch = stage_actions(range(len(positions)), [p.masks for p in positions], [p.action for p in positions],
                              layout.A_max, layout.H_max, *head_shapes(self.model), self.device)
        w = to_device(torch.tensor([a for x in turns for a in x.weights]), self.device, pin=False)
        z = to_device(torch.tensor([results[j] for j in layout.turn_of]), self.device, pin=False)
        logged = to_device(torch.tensor([p.logp for p in positions], dtype=torch.float64), self.device, pin=False)
        return staged, turn_index(layout, self.device), batch, w, z, logged

    def forward(self, positions: Sequence[Sequence], weights: Sequence[Sequence[float]],
                z: Sequence[float]) -> Tuple[torch.Tensor, Dict]:
        """(a group's summed loss, its readings): per game-side its positions
        in play order, the weight of each, and the game-side's result."""
        sides = [turns_of(ps, ws) for ps, ws in zip(positions, weights)]
        memory = self.model.initial_memory(self.slots).to(self.device)[None].expand(len(sides), -1, -1)
        total = torch.zeros((), device=self.device)
        sums = torch.zeros(READINGS, dtype=torch.float64, device=self.device)
        n = shadow = forwards = rows = 0
        for t in range(max(len(s) for s in sides)):
            live = [i for i, s in enumerate(sides) if t < len(s)]
            for part in self._parts(sides, live, t):
                turns = [sides[i][t] for i in part]
                more = any(t + 1 < len(sides[i]) for i in part)
                staged, index, batch, *targets = self._staged(turns, [z[i] for i in part], closing=more)
                at = to_device(torch.tensor(part), self.device, pin=False)
                args = (staged, index, batch, memory.index_select(0, at), *targets)
                loss, diff, ce, error, written = (
                    checkpoint(self._step, *args, use_reentrant=False, preserve_rng_state=False)
                    if self.recompute else self._step(*args))
                if written is not None:
                    memory = memory.index_copy(0, at, written)
                total = total + loss
                add_readings(sums, diff, ce, error)
                n += len(diff)
                shadow += sum(p.shadow for x in turns for p in x.positions)
                forwards += 1
                rows += index.cu_host[-1]
        return total, {"sums": sums, "decisions": n, "shadow": shadow, "steps": forwards, "rows": rows}
