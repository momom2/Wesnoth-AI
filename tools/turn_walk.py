"""The loss of a pass over whole games for a network that reads a side's turn as
one sequence (wesnoth_ai/turn_form.py): tools/pg_game_pass.py's, over a group
of game-sides walked a turn at a time.

Every decision has the loss it has in the other form: minus its weight times
the log probability of its action, and the value head's cross-entropy against
the result, on the trunk's detached row. What differs is what a forward holds:
one turn of each game-side, all its decisions at once, each reading what
entered the turn up to it. The memory is written once a turn, and its gradient
goes back through every turn of the game-side.

Given a teacher (`TurnWalk.teachers`), a decision's loss is instead the KL from the
teacher's whole legal law plus the KL from its law of the win estimate, whose
gradient reaches the trunk too; the readings against the played action and the
result are taken all the same. The teacher is another network of this form: it
reads the very rows that are staged for the one it teaches, with a memory of
its own. Several teachers, or one that reads each board from both of its ends,
teach the law on which their readings agree (law_loss.taught_by): what one
reading alone holds is in part the noise of its learning.

A refused decision is a decision like any other: the next one reads the board
as the refusal left it, and the memory is written after the turn's last one.

A turn holds from one decision to over a hundred, so the live game-sides of a
step are forwarded in parts of at most `rows` rows: the device's memory is
bounded by the longest turn, not by how many long ones meet.

`TurnWalk.walk_back` takes the same gradient from each game-side's last turn to
its first over the memories the play kept (tools/memory_log.py): one forward and
one backward a turn, where `forward` with `recompute` has two forwards.

With `read_rows` the readings have what the value head read at each decision too,
which wesnoth_ai/value_teaching.py teaches it on.
"""
from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from tools.pg_pass import head_shapes  # noqa: E402
from wesnoth_ai.board_turn import BoardTurn, laid  # noqa: E402
from wesnoth_ai.host_copy import to_device, to_host  # noqa: E402
from wesnoth_ai.law_loss import ChoiceBatch, choices_of, law_kl, stage_choices, taught_by, value_kl  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.own_loss import PARTS  # noqa: E402
from wesnoth_ai.pg_loss import READINGS, PartWeights, add_readings, signed_loss, stage_actions  # noqa: E402
from wesnoth_ai.turn_form import layout_of, turn_index  # noqa: E402
from wesnoth_ai.turn_rows import TurnRows, rows_of  # noqa: E402

# The rows a forward holds at most. A turn is about 1,500 rows, the longest of 1,000 games under 10,000.
ROWS = 12_000


@dataclass
class _Turn:
    """One turn of a game-side: its rows, its decisions and their weights."""
    rows: TurnRows
    positions: List                         # tools/pg_positions.PGPosition
    weights: Sequence                       # a number each; a list: its own move's, then those of the moves drawn beside it; or
    #                                         the one and the other apart from those of its own move's parts (`PartWeights`)


def turns_of(positions: Sequence, weights: Sequence) -> List[_Turn]:
    """A game-side's turns, from its positions in play order, each with its `step`."""
    out, at = [], 0
    for _, group in itertools.groupby(positions, key=lambda p: p.turn):
        ps = list(group)
        out.append(_Turn(rows=rows_of([p.step for p in ps]), positions=ps, weights=weights[at:at + len(ps)]))
        at += len(ps)
    return out


class _Forwarded(NamedTuple):
    """What a forward leaves: its summed loss, its decisions' readings
    (`pg_loss.signed_loss`), the memories written (None: no turn follows),
    under a teacher's laws the sums of the two KLs, and what the value head
    read at each decision, in float16, where that is asked for."""
    loss: torch.Tensor
    diff: torch.Tensor
    ce: torch.Tensor
    error: torch.Tensor
    written: Optional[torch.Tensor]
    kls: Optional[torch.Tensor]
    read: Optional[torch.Tensor] = None


class _Read:
    """What the value head read at the decisions of a group, forward by forward."""

    def __init__(self):
        self.rows: List[torch.Tensor] = []
        self.at: Dict[Tuple[int, int], range] = {}              # by (game-side, its turn): which of the rows are its decisions'
        self.n = 0

    def take(self, part: Sequence[int], t: int, turns: Sequence[_Turn], rows: torch.Tensor) -> None:
        self.rows.append(rows)
        for i, x in zip(part, turns):
            self.at[(i, t)] = range(self.n, self.n + len(x.positions))
            self.n += len(x.positions)

    def by_side(self, sides: int) -> List[torch.Tensor]:
        """Per game-side its decisions' rows in play order, in main memory."""
        of: List[List[int]] = [[] for _ in range(sides)]
        for (i, _), at in sorted(self.at.items()):
            of[i] += at
        rows = to_host(torch.cat(self.rows))
        return [rows[torch.tensor(at)] for at in of]


class TurnWalk:
    """The loss of groups of game-sides (module docstring). `autocast`: the
    device's, or None; `recompute`: whether a turn's forward is taken again in
    the backward pass, so that the graph keeps the memories alone. `teachers`:
    the (encoder, model) of each network whose laws `forward` teaches;
    `both_ends`: they read each board from its other end too."""

    teachers: Sequence[Tuple] = ()
    both_ends = False
    read_rows = False                       # the readings have `read`: per game-side what the value head read (module docstring)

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

    def _step(self, staged, index, batch, laws: Optional[ChoiceBatch], memory, w, z, logged, parts=None) -> _Forwarded:
        """One turn of each game-side of a forward."""
        held = MemoryBatch(padded=memory, counts=[self.slots] * memory.shape[0])
        sink: List[dict] = []
        with self.model.autocast_with_copy(self.device.type, self.autocast, self.autocast is not None):
            streams = self.encoder.embed_staged(staged)
            with self.model.keeping_head_inputs(sink):
                out, written = self.model.forward_turns(streams, index, held)
            value_logits = self.model.value_logits_detached(sink[-1]) if self.value_loss and laws is None else None
            read = self.model.value_rows(sink[-1]).half() if self.read_rows else None
        out = out.float32()
        if laws is None:
            return _Forwarded(*signed_loss(out, value_logits, batch, w, z, logged, parts), written, None, read)
        policy, value = law_kl(out, laws).sum(), value_kl(out.value_logits, laws).sum()
        with torch.no_grad():
            _, *readings = signed_loss(out, out.value_logits, batch, w, z, logged)
            kls = torch.stack([policy, value]).double()
        return _Forwarded(policy + value, *readings, written, kls, read)

    @torch.no_grad()
    def _laws(self, staged, index, choices: ChoiceBatch, memories: Sequence[torch.Tensor],
              boards: Sequence[Optional[BoardTurn]]) -> Tuple[ChoiceBatch, List[Optional[torch.Tensor]]]:
        """(`choices` with the laws the teachers agree on at a forward's
        decisions, the memories each reading writes, None where no turn
        follows). `boards`: what lays each sample's board for its other end."""
        ends = [staged, laid(staged, boards)] if self.both_ends else [staged]
        outs, wrote = [], []
        for (encoder, model), end in itertools.product(self.teachers, ends):
            memory = memories[len(outs)]
            held = MemoryBatch(padded=memory, counts=[self.slots] * memory.shape[0])
            with model.autocast_with_copy(self.device.type, self.autocast, self.autocast is not None):
                out, written = model.forward_turns(encoder.embed_staged(end), index, held)
            outs.append(out.float32())
            wrote.append(written)
        return taught_by(outs[0], choices, *outs[1:]), wrote

    def _first_memories(self, model, sides: int) -> torch.Tensor:
        return model.initial_memory(self.slots).to(self.device)[None].expand(sides, -1, -1)

    def _staged(self, turns: Sequence[_Turn], results: Sequence[float], closing: bool):
        """`_step`'s arguments but for the memory, on the device."""
        layout = layout_of([x.rows for x in turns], self.slots, closing=closing)
        positions = [p for x in turns for p in x.positions]
        staged = self.encoder.stage_raws([r for x in turns for r in x.rows.raws], device=self.device)
        weights = [a for x in turns for a in x.weights]
        parts = None
        if any(isinstance(a, PartWeights) for a in weights):
            parts = to_device(torch.tensor([a.parts if isinstance(a, PartWeights) else [0.0] * PARTS for a in weights]),
                              self.device, pin=False)
            weights = [a.moves if isinstance(a, PartWeights) else a for a in weights]
        several = any(isinstance(a, list) for a in weights)             # moves drawn beside weigh too (`pg_loss.weights_beside`)
        batch = stage_actions(range(len(positions)), [p.masks for p in positions], [p.action for p in positions],
                              layout.A_max, layout.H_max, *head_shapes(self.model), self.device,
                              [p.beside if isinstance(a, list) else () for p, a in zip(positions, weights)] if several else None)
        if several:
            padded = np.zeros(batch.actor.shape, dtype=np.float32)
            for row, a in zip(padded, weights):
                row[:len(a) if isinstance(a, list) else 1] = a
            weights = padded
        w = to_device(torch.as_tensor(weights, dtype=torch.float32), self.device, pin=False)
        z = to_device(torch.tensor([results[j] for j in layout.turn_of]), self.device, pin=False)
        logged = to_device(torch.tensor([p.logp for p in positions], dtype=torch.float64), self.device, pin=False)
        choices = stage_choices([choices_of(p.masks) for p in positions], layout.A_max, layout.H_max,
                                self.device) if self.teachers else None
        return staged, turn_index(layout, self.device), batch, choices, w, z, logged, parts

    def forward(self, positions: Sequence[Sequence], weights: Sequence[Sequence],
                z: Sequence[float]) -> Tuple[torch.Tensor, Dict]:
        """(a group's summed loss, its readings): per game-side its positions
        in play order, the weight of each and the game-side's result."""
        sides = [turns_of(*side) for side in zip(positions, weights)]
        memory = self._first_memories(self.model, len(sides))
        theirs = [self._first_memories(model, len(sides)) for _, model in self.teachers for _ in range(1 + self.both_ends)]
        total = torch.zeros((), device=self.device)
        sums = torch.zeros(READINGS, dtype=torch.float64, device=self.device)
        kls = torch.zeros(2, dtype=torch.float64, device=self.device)
        read = _Read()
        n = shadow = forwards = rows = 0
        for t in range(max(len(s) for s in sides)):
            live = [i for i, s in enumerate(sides) if t < len(s)]
            for part in self._parts(sides, live, t):
                turns = [sides[i][t] for i in part]
                more = any(t + 1 < len(sides[i]) for i in part)
                staged, index, batch, laws, *targets = self._staged(turns, [z[i] for i in part], closing=more)
                at = to_device(torch.tensor(part), self.device, pin=False)
                if self.teachers:
                    laws, wrote = self._laws(staged, index, laws, [x.index_select(0, at) for x in theirs],
                                             [x.positions[0].board for x in turns for _ in x.rows.raws])
                    theirs = [x if new is None else x.index_copy(0, at, new) for x, new in zip(theirs, wrote)]
                args = (staged, index, batch, laws, memory.index_select(0, at), *targets)
                done = (checkpoint(self._step, *args, use_reentrant=False, preserve_rng_state=False)
                        if self.recompute else self._step(*args))
                if done.written is not None:
                    memory = memory.index_copy(0, at, done.written)
                total = total + done.loss
                add_readings(sums, done.diff, done.ce, done.error)
                if done.kls is not None:
                    kls += done.kls
                if done.read is not None:
                    read.take(part, t, turns, done.read)
                n += len(done.diff)
                shadow += sum(p.shadow for x in turns for p in x.positions)
                forwards += 1
                rows += index.cu_host[-1]
        readings = {"sums": sums, "decisions": n, "shadow": shadow, "steps": forwards, "rows": rows}
        if self.teachers:
            readings.update(law_kls=kls, logged=sum(p.logp for ps in positions for p in ps))
        if self.read_rows:
            readings["read"] = read.by_side(len(sides))
        return total, readings

    def walk_back(self, positions: Sequence[Sequence], weights: Sequence[Sequence[float]], z: Sequence[float],
                  kept: Sequence[np.ndarray], scale: float) -> Tuple[torch.Tensor, Dict]:
        """`forward`'s loss and readings; `scale` times its gradient is added
        to the parameters'. `kept`: per game-side the memory each of its turns
        read [turns, slots, d]; the first turn's is the network's own initial
        memory. `owed`: per game-side, that gradient in the memory written by
        the turn being walked. The readings have `memory_gap` too: the largest,
        over the game-sides, of how far a memory the walk writes is from the
        one the play read next, in units of a turn's own mean change of it
        (squares; tools/pg_game_pass.py)."""
        sides = [turns_of(*side) for side in zip(positions, weights)]
        owed, after = (torch.zeros(len(sides), self.slots, self.model.d_model, device=self.device) for _ in range(2))
        apart, changed = (torch.zeros(len(sides), dtype=torch.float64, device=self.device) for _ in range(2))
        total = torch.zeros((), device=self.device)
        sums = torch.zeros(READINGS, dtype=torch.float64, device=self.device)
        read = _Read()
        n = forwards = rows = 0
        for t in reversed(range(max(len(s) for s in sides))):
            live = [i for i, s in enumerate(sides) if t < len(s)]
            for part in self._parts(sides, live, t):
                turns = [sides[i][t] for i in part]
                more = [t + 1 < len(sides[i]) for i in part]
                staged, index, batch, _, *targets = self._staged(turns, [z[i] for i in part], closing=any(more))
                at = to_device(torch.tensor(part), self.device, pin=False)
                if t:
                    memory = to_device(torch.from_numpy(np.stack([kept[i][t] for i in part]).astype(np.float32)),
                                       self.device).requires_grad_()
                else:
                    memory = self._first_memories(self.model, len(part))
                done = self._step(staged, index, batch, None, memory, *targets)
                if any(more):
                    wrote = done.written.float()
                    torch.autograd.backward((done.loss * scale, wrote), (None, owed.index_select(0, at)))
                    with torch.no_grad():
                        on = to_device(torch.tensor(more), self.device, pin=False)[:, None, None]
                        following = after.index_select(0, at)
                        off, own = (((x.double() - following) ** 2 * on).sum((1, 2)) for x in (wrote, memory))
                        apart.index_copy_(0, at, torch.maximum(apart.index_select(0, at), off))
                        changed.index_add_(0, at, own)
                else:
                    (done.loss * scale).backward()
                with torch.no_grad():
                    if t:
                        owed.index_copy_(0, at, memory.grad)
                    after.index_copy_(0, at, memory)
                total += done.loss.detach()
                add_readings(sums, done.diff, done.ce, done.error)
                if done.read is not None:
                    read.take(part, t, turns, done.read)
                n += len(done.diff)
                forwards += 1
                rows += index.cu_host[-1]
        writes = torch.tensor([len(s) - 1 for s in sides])
        gap = to_host(apart) * writes / to_host(changed).clamp_min(1e-30)                    # 0: a side of one turn
        readings = {"sums": sums, "decisions": n, "shadow": sum(p.shadow for ps in positions for p in ps),
                    "steps": forwards, "rows": rows, "memory_gap": float(gap.max())}
        if self.read_rows:
            readings["read"] = read.by_side(len(sides))
        return total, readings
