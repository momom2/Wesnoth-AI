"""The policy's Fisher matrix over some game-sides, multiplied by a direction, and the KL a change of the weights makes.

For a network that reads a side's turn as one sequence. F, a decision's, is the curvature of the KL between the policy as it
stands and the policy moved: F d is the gradient, at the network moved by d, of the KL a decision from the laws it has now to
the moved network's, to first order in d. The laws are whole (wesnoth_ai/law_loss.py), so nothing is sampled, and the memory
that a game-side carries from turn to turn is moved with the rest. A product costs two forwards and a backward over the
game-sides. wesnoth_ai/fisher_solve.py solves with it.

A direction is a flat float32 vector over the policy's parameters in main memory (wesnoth_ai/natural_step.py, `Flat`).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterator, List, Mapping, Optional, Sequence, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from tools.pg_loss_scale import LossScale  # noqa: E402
from tools.turn_walk import TurnWalk, _Forwarded, turns_of  # noqa: E402
from wesnoth_ai.host_copy import to_device, to_host  # noqa: E402
from wesnoth_ai.law_loss import ChoiceBatch, choices_of, law_kl, stage_choices, taught_by  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.natural_step import Flat  # noqa: E402
from wesnoth_ai.turn_form import layout_of, turn_index  # noqa: E402

# The KL a decision at which a product is taken: enough for float16's rounding, little enough for the first order.
AT = 0.0015
TRIES = 4                           # forwards that look for the length of that KL at most
SCALE = 2.0 ** 12                   # its loss scale under float16 to begin with: from 2^19 the card came down to it (2026-12-29)


class PolicyWalk(TurnWalk):
    """The walk whose loss is the KL from the policy's whole laws alone: `own`, those that `laws` kept of the same
    game-sides, a batch a forward, in the forwards' order."""

    own: Iterator[ChoiceBatch] = iter(())

    def _staged(self, turns, results, closing):
        staged, index, batch, _, *targets = super()._staged(turns, results, closing)
        return (staged, index, batch, next(self.own), *targets)

    def _step(self, staged, index, batch, laws, memory, w, z, logged) -> _Forwarded:
        held = MemoryBatch(padded=memory, counts=[self.slots] * memory.shape[0])
        with self.model.autocast_with_copy(self.device.type, self.autocast, self.autocast is not None):
            out, written = self.model.forward_turns(self.encoder.embed_staged(staged), index, held)
        kl = law_kl(out.float32(), laws)
        none = torch.zeros(len(kl), dtype=torch.float64, device=self.device)
        return _Forwarded(kl.sum(), none, none, none, written, torch.stack([kl.detach().sum(), kl.new_zeros(())]).double())

    @torch.no_grad()
    def laws(self, positions: Sequence[Sequence]) -> List[ChoiceBatch]:
        """The network's own laws at the decisions of a group of game-sides, a batch for each forward of `forward`.
        They stay on the device in float32: float16 would round them by more than a small step moves them."""
        sides = [turns_of(p, [0.0] * len(p)) for p in positions]
        memory = self.model.initial_memory(self.slots).to(self.device)[None].expand(len(sides), -1, -1)
        got: List[ChoiceBatch] = []
        for t in range(max(len(s) for s in sides)):
            for part in self._parts(sides, [i for i, s in enumerate(sides) if t < len(s)], t):
                turns = [sides[i][t] for i in part]
                layout = layout_of([x.rows for x in turns], self.slots, closing=any(t + 1 < len(sides[i]) for i in part))
                choices = [choices_of(p.masks) for x in turns for p in x.positions]
                at = to_device(torch.tensor(part), self.device, pin=False)
                staged = self.encoder.stage_raws([r for x in turns for r in x.rows.raws], device=self.device)
                held = MemoryBatch(padded=memory.index_select(0, at), counts=[self.slots] * len(part))
                with self.model.autocast_with_copy(self.device.type, self.autocast, self.autocast is not None):
                    out, written = self.model.forward_turns(self.encoder.embed_staged(staged), turn_index(layout, self.device), held)
                if written is not None:
                    memory = memory.index_copy(0, at, written)
                got.append(taught_by(out.float32(), stage_choices(choices, layout.A_max, layout.H_max, self.device)))
        return got


class PolicyCurvature:
    """Products with F over `groups` of game-sides, each its positions in play order (tools/pg_positions.py), at the
    network as it stands now. Between calls the network is as it was. `params`: the policy's parameters by name. The
    device holds what a pass holds and the laws: the start and the sums, each as large as the network, are in main memory."""

    def __init__(self, walk: PolicyWalk, params: Mapping[str, torch.nn.Parameter], groups: Sequence[Sequence[Sequence]],
                 loss_scale: Optional[LossScale] = None):
        self.walk, self.params, self.groups, self.loss_scale = walk, dict(params), list(groups), loss_scale
        self.flat = Flat({n: p.shape for n, p in self.params.items()})
        self.start = self.flat.vector({n: to_host(p.detach()) for n, p in self.params.items()})
        self.held = [walk.laws(g) for g in self.groups]
        self.decisions = sum(len(side) for g in self.groups for side in g)
        self.per_square = 0.0                       # the last product's KL over the square of the change's norm

    @torch.no_grad()
    def _move(self, d: Optional[torch.Tensor] = None, scale: float = 1.0) -> None:
        """Puts the network at `scale` times `d` from its start (None: at its start)."""
        at = self.start if d is None else torch.add(self.start, d, alpha=scale)
        for n, t in self.flat.tensors(at).items():
            self.params[n].copy_(to_device(t, self.params[n].device, pin=False))
        self.walk.model.weights_changed()

    def _forward(self, k: int) -> Tuple[torch.Tensor, int]:
        rows = self.groups[k]
        self.walk.own = iter(self.held[k])
        loss, r = self.walk.forward(rows, [[0.0] * len(x) for x in rows], [0.0] * len(rows))
        return loss, r["decisions"]

    @torch.no_grad()
    def _kl(self, groups: Sequence[int]) -> float:
        """The KL a decision of the network as it is moved, by forwards alone."""
        recompute, self.walk.recompute = self.walk.recompute, False
        try:
            read = [self._forward(k) for k in groups]
        finally:
            self.walk.recompute = recompute
        return sum(float(x) for x, _ in read) / sum(n for _, n in read)

    def kl(self, change: torch.Tensor) -> float:
        """The KL a decision that `change` makes, over every game-side."""
        self._move(change)
        try:
            return self._kl(range(len(self.groups)))
        finally:
            self._move()

    def product(self, d: torch.Tensor) -> torch.Tensor:
        """F d."""
        square = float(torch.dot(d, d))
        s = (AT / (self.per_square * square)) ** 0.5 if self.per_square else 0.1 / square ** 0.5
        try:
            for _ in range(TRIES):
                self._move(d, s)
                seen = self._kl([len(self.groups) - 1])
                if AT / 1.5 < seen < AT * 1.5:
                    break
                s *= (AT / max(seen, AT / 100)) ** 0.5
            kl, grad = self._gradient()
        finally:
            self._move()
        self.per_square = kl / (s * s * square)
        return grad.div_(s)

    def _gradient(self) -> Tuple[float, torch.Tensor]:
        """The KL a decision of the network as it is moved, and its gradient."""
        total = torch.zeros(self.flat.size)
        parts = self.flat.tensors(total)
        kl, k = 0.0, 0
        while k < len(self.groups):
            scale = 1.0 if self.loss_scale is None else self.loss_scale.scale
            loss, _ = self._forward(k)
            (loss * scale).backward()
            grads = {n: p.grad for n, p in self.params.items() if p.grad is not None}
            for p in (*self.walk.model.parameters(), *self.walk.encoder.parameters()):
                p.grad = None
            if self.loss_scale is not None:
                if not bool(torch.stack([torch.isfinite(g).all() for g in grads.values()]).all()):
                    self.loss_scale.overflowed()
                    continue
                self.loss_scale.finite()
            while grads:
                n, g = grads.popitem()
                parts[n].add_(to_host(g).float(), alpha=1.0 / (scale * self.decisions))
            kl += float(loss.detach())
            k += 1
        return kl / self.decisions, total
