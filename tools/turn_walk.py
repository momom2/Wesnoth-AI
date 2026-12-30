"""The loss of a pass over whole games for a network that reads a side's turn as
one sequence (wesnoth_ai/turn_form.py): tools/pg_game_pass.py's, over a group
of game-sides walked a turn at a time.

Every decision has the loss it has in the other form: minus its weight times
the log probability of its action, and the value head's cross-entropy against
the result, on the trunk's detached row. What differs is what a forward holds:
one turn of each game-side, all its decisions at once, each reading what
entered the turn up to it. The memory is written once a turn, and its gradient
goes back through every turn of the game-side.

Given a teacher's laws (tools/turn_laws.py), a decision's loss is instead the
KL from the teacher's whole legal law plus the KL from its law of the win
estimate, whose gradient reaches the trunk too; the readings against the
played action and the result are taken all the same.

A refused decision is a decision like any other: the next one reads the board
as the refusal left it, and the memory is written after the turn's last one.

A turn holds from one decision to over a hundred, so the live game-sides of a
step are forwarded in parts of at most `rows` rows: the device's memory is
bounded by the longest turn, not by how many long ones meet.

`TurnWalk.walk_back` takes the same gradient from each game-side's last turn to
its first over the memories the play kept (tools/memory_log.py): one forward and
one backward a turn, where `forward` with `recompute` has two forwards.

`TurnWalk.kl_from` reads how far this network is from the one that played.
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
from wesnoth_ai import gradient_parts  # noqa: E402
from wesnoth_ai.host_copy import to_device, to_host  # noqa: E402
from wesnoth_ai.law_loss import ChoiceBatch, Law, choices_of, law_kl, stage_choices, value_kl  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.pg_loss import READINGS, add_readings, signed_loss, stage_actions  # noqa: E402
from wesnoth_ai.turn_form import layout_of, turn_index  # noqa: E402
from wesnoth_ai.turn_rows import TurnRows, rows_of  # noqa: E402

# The rows a forward holds at most. A turn is about 1,500 rows, the longest of 1,000 games under 10,000.
ROWS = 12_000


@dataclass
class _Turn:
    """One turn of a game-side: its rows, its decisions, and of each the
    weight and the teacher's law where there is one."""
    rows: TurnRows
    positions: List                         # tools/pg_positions.PGPosition
    weights: Sequence[float]
    laws: Optional[Sequence[Law]] = None
    place: int = 0                          # among its game-side's turns
    times: float = 1.0                      # how many times it counts (tools/turn_draw.py)


def turns_of(positions: Sequence, weights: Sequence[float], laws: Optional[Sequence[Law]] = None,
             times: Optional[Sequence[float]] = None) -> List[_Turn]:
    """A game-side's turns, from its positions in play order, each with its
    `step`. `times`: how many times each turn counts, those at 0 left out;
    None: every turn, once."""
    if laws is not None and len(laws) != len(positions):
        raise ValueError(f"{len(laws)} laws for {len(positions)} decisions")
    groups = [list(group) for _, group in itertools.groupby(positions, key=lambda p: p.turn)]
    if times is None:
        times = [1.0] * len(groups)
    if len(times) != len(groups):
        raise ValueError(f"a draw of {len(times)} turns for a game-side of {len(groups)}")
    out, at = [], 0
    for place, (ps, n) in enumerate(zip(groups, times)):
        if n:
            out.append(_Turn(rows=rows_of([p.step for p in ps]), positions=ps, weights=weights[at:at + len(ps)],
                             laws=None if laws is None else laws[at:at + len(ps)], place=place, times=float(n)))
        at += len(ps)
    return out


class _Forwarded(NamedTuple):
    """What a forward leaves: its summed loss, its decisions' readings
    (`pg_loss.signed_loss`), the memories written (None: no turn follows) and,
    under a teacher's laws, the sums of the two KLs."""
    loss: torch.Tensor
    diff: torch.Tensor
    ce: torch.Tensor
    error: torch.Tensor
    written: Optional[torch.Tensor]
    kls: Optional[torch.Tensor]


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

    def _step(self, staged, index, batch, laws: Optional[ChoiceBatch], memory, w, z, logged, times=None) -> _Forwarded:
        """One turn of each game-side of a forward."""
        held = MemoryBatch(padded=memory, counts=[self.slots] * memory.shape[0])
        sink: List[dict] = []
        with self.model.autocast_with_copy(self.device.type, self.autocast, self.autocast is not None):
            streams = self.encoder.embed_staged(staged)
            with self.model.keeping_head_inputs(sink):
                out, written = self.model.forward_turns(streams, index, held)
            value_logits = self.model.value_logits_detached(sink[-1]) if self.value_loss and laws is None else None
        out = out.float32()
        if laws is None:
            return _Forwarded(*signed_loss(out, value_logits, batch, w, z, logged, times), written, None)
        policy, value = law_kl(out, laws).sum(), value_kl(out.value_logits, laws).sum()
        with torch.no_grad():
            _, *readings = signed_loss(out, out.value_logits, batch, w, z, logged)
            kls = torch.stack([policy, value]).double()
        return _Forwarded(policy + value, *readings, written, kls)

    def _staged(self, turns: Sequence[_Turn], results: Sequence[float], closing: bool):
        """`_step`'s arguments but for the memory, on the device."""
        layout = layout_of([x.rows for x in turns], self.slots, closing=closing)
        positions = [p for x in turns for p in x.positions]
        raws = [r for x in turns for r in x.rows.raws]
        if gradient_parts.ACTIVE is not None:
            gradient_parts.ACTIVE.read(layout, turns)
        staged = self.encoder.stage_raws(raws, device=self.device)
        batch = stage_actions(range(len(positions)), [p.masks for p in positions], [p.action for p in positions],
                              layout.A_max, layout.H_max, *head_shapes(self.model), self.device)
        w = to_device(torch.tensor([a for x in turns for a in x.weights]), self.device, pin=False)
        z = to_device(torch.tensor([results[j] for j in layout.turn_of]), self.device, pin=False)
        logged = to_device(torch.tensor([p.logp for p in positions], dtype=torch.float64), self.device, pin=False)
        laws = None if turns[0].laws is None else stage_choices(
            [choices_of(p.masks) for p in positions], layout.A_max, layout.H_max, self.device,
            [a for x in turns for a in x.laws])
        times = (to_device(torch.tensor([turns[j].times for j in layout.turn_of]), self.device, pin=False)
                 if any(x.times != 1.0 for x in turns) else None)
        return staged, turn_index(layout, self.device), batch, laws, w, z, logged, times

    def forward(self, positions: Sequence[Sequence], weights: Sequence[Sequence[float]], z: Sequence[float],
                laws: Optional[Sequence[Sequence[Law]]] = None) -> Tuple[torch.Tensor, Dict]:
        """(a group's summed loss, its readings): per game-side its positions
        in play order, the weight of each, the game-side's result, and the
        teacher's laws where the loss is theirs."""
        sides = [turns_of(*side) for side in zip(positions, weights, laws or [None] * len(positions))]
        memory = self.model.initial_memory(self.slots).to(self.device)[None].expand(len(sides), -1, -1)
        total = torch.zeros((), device=self.device)
        sums = torch.zeros(READINGS, dtype=torch.float64, device=self.device)
        kls = torch.zeros(2, dtype=torch.float64, device=self.device)
        n = shadow = forwards = rows = 0
        for t in range(max(len(s) for s in sides)):
            live = [i for i, s in enumerate(sides) if t < len(s)]
            for part in self._parts(sides, live, t):
                turns = [sides[i][t] for i in part]
                more = any(t + 1 < len(sides[i]) for i in part)
                staged, index, batch, taught, *targets = self._staged(turns, [z[i] for i in part], closing=more)
                at = to_device(torch.tensor(part), self.device, pin=False)
                args = (staged, index, batch, taught, memory.index_select(0, at), *targets)
                done = (checkpoint(self._step, *args, use_reentrant=False, preserve_rng_state=False)
                        if self.recompute else self._step(*args))
                if done.written is not None:
                    memory = memory.index_copy(0, at, done.written)
                total = total + done.loss
                add_readings(sums, done.diff, done.ce, done.error)
                if done.kls is not None:
                    kls += done.kls
                n += len(done.diff)
                shadow += sum(p.shadow for x in turns for p in x.positions)
                forwards += 1
                rows += index.cu_host[-1]
        readings = {"sums": sums, "decisions": n, "shadow": shadow, "steps": forwards, "rows": rows}
        if laws is not None:
            readings.update(law_kls=kls, logged=sum(p.logp for ps in positions for p in ps))
        return total, readings

    @torch.no_grad()
    def kl_from(self, positions: Sequence[Sequence]) -> Tuple[float, int]:
        """(the KL a decision from the policy that played game-sides to this
        network's, over how many decisions): the mean of x + exp(-x) - 1, x the
        log probability a decision was logged at less its own here. Its mean is
        that of x, the KL, and no term of it is below 0, so it takes far fewer
        decisions than x does (J. Schulman, "Approximating KL Divergence",
        2020). The memory is this network's own."""
        sides = [turns_of(p, [0.0] * len(p)) for p in positions]
        memory = self.model.initial_memory(self.slots).to(self.device)[None].expand(len(sides), -1, -1)
        total, n = torch.zeros((), dtype=torch.float64, device=self.device), 0
        for t in range(max(len(s) for s in sides)):
            live = [i for i, s in enumerate(sides) if t < len(s)]
            for part in self._parts(sides, live, t):
                more = any(t + 1 < len(sides[i]) for i in part)
                staged, index, batch, _, *targets = self._staged([sides[i][t] for i in part], [0.0] * len(part), closing=more)
                at = to_device(torch.tensor(part), self.device, pin=False)
                done = self._step(staged, index, batch, None, memory.index_select(0, at), *targets)
                if done.written is not None:
                    memory = memory.index_copy(0, at, done.written)
                total += (done.diff + torch.exp(-done.diff) - 1).sum()
                n += len(done.diff)
        return float(total) / n, n

    def walk_back(self, positions: Sequence[Sequence], weights: Sequence[Sequence[float]], z: Sequence[float],
                  kept: Sequence[np.ndarray], scale: float,
                  times: Optional[Sequence[Sequence[float]]] = None) -> Tuple[torch.Tensor, Dict]:
        """`forward`'s loss and readings; `scale` times its gradient is added
        to the parameters'. `kept`: per game-side the memory each of its turns
        read [turns, slots, d]; the first turn's is the network's own initial
        memory. `owed`: per game-side, that gradient in the memory the last
        turn walked read. `times`: per game-side how many times each turn
        counts, where the turns were drawn (tools/turn_draw.py; None: once
        each). A turn that was not drawn is not forwarded, and hands no
        gradient to the one before it; one that was counts, with all it hands
        on, for those that were not. So each draw's gradient is on average the
        whole one, through the memories too.

        The readings have `memory_gap` too: the largest, over the game-sides,
        of how far a memory the walk writes is from the one the play read next,
        in units of a turn's own mean change of it (squares;
        tools/pg_game_pass.py). A write is read where the next turn is walked."""
        sides = [turns_of(ps, ws, times=ts)
                 for ps, ws, ts in zip(positions, weights, times or [None] * len(positions))]
        owed, after = (torch.zeros(len(sides), self.slots, self.model.d_model, device=self.device) for _ in range(2))
        apart, changed = (torch.zeros(len(sides), dtype=torch.float64, device=self.device) for _ in range(2))
        total = torch.zeros((), device=self.device)
        sums = torch.zeros(READINGS, dtype=torch.float64, device=self.device)
        writes = torch.zeros(len(sides), dtype=torch.float64)
        n = shadow = forwards = rows = 0
        for t in reversed(range(max(len(s) for s in sides))):
            live = [i for i, s in enumerate(sides) if t < len(s)]
            for part in self._parts(sides, live, t):
                turns = [sides[i][t] for i in part]
                more = [t + 1 < len(sides[i]) and sides[i][t + 1].place == x.place + 1 for i, x in zip(part, turns)]
                if gradient_parts.ACTIVE is not None:
                    gradient_parts.ACTIVE.sides = part
                staged, index, batch, _, *targets = self._staged(turns, [z[i] for i in part], closing=any(more))
                at = to_device(torch.tensor(part), self.device, pin=False)
                held = to_device(torch.from_numpy(np.stack([kept[i][x.place] for i, x in zip(part, turns)])
                                                  .astype(np.float32)), self.device).requires_grad_()
                starts = to_device(torch.tensor([x.place == 0 for x in turns]), self.device, pin=False)[:, None, None]
                memory = torch.where(starts, self.model.initial_memory(self.slots).to(self.device), held)
                done = self._step(staged, index, batch, None, memory, *targets)
                if any(more):
                    wrote = done.written.float()
                    on = to_device(torch.tensor([x.times * m for x, m in zip(turns, more)]), self.device,
                                   pin=False)[:, None, None]
                    torch.autograd.backward((done.loss * scale, wrote), (None, owed.index_select(0, at) * on))
                    with torch.no_grad():
                        following = after.index_select(0, at)
                        off, own = (((x.double() - following) ** 2 * (on > 0)).sum((1, 2)) for x in (wrote, memory))
                        apart.index_copy_(0, at, torch.maximum(apart.index_select(0, at), off))
                        changed.index_add_(0, at, own)
                    writes[part] += torch.tensor(more, dtype=torch.float64)
                else:
                    (done.loss * scale).backward()
                with torch.no_grad():
                    owed.index_copy_(0, at, held.grad)
                    after.index_copy_(0, at, memory)
                total += done.loss.detach()
                add_readings(sums, done.diff, done.ce, done.error)
                n += len(done.diff)
                shadow += sum(p.shadow for x in turns for p in x.positions)
                forwards += 1
                rows += index.cu_host[-1]
        gap = to_host(apart) * writes / to_host(changed).clamp_min(1e-30)             # 0: a side with no write walked
        return total, {"sums": sums, "decisions": n, "shadow": shadow, "steps": forwards, "rows": rows,
                       "memory_gap": float(gap.max())}
