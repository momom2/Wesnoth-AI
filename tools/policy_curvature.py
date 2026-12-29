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
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from tools.pg_loss_scale import LossScale  # noqa: E402
from tools.turn_walk import TurnWalk, _Forwarded, turns_of  # noqa: E402
from wesnoth_ai import law_loss  # noqa: E402
from wesnoth_ai.host_copy import to_device, to_host  # noqa: E402
from wesnoth_ai.law_loss import Law, choices_of, law_kl, stage_choices  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.natural_step import Flat  # noqa: E402
from wesnoth_ai.turn_form import layout_of, turn_index  # noqa: E402

# The KL a decision at which a product is taken: enough for float16's rounding, little enough for the first order.
AT = 0.0015
TRIES = 4                           # forwards that look for the length of that KL at most
SCALE = 2.0 ** 12                   # its loss scale under float16 to begin with: from 2^19 the card came down to it (2026-12-29)


def exact_laws(out, choices, batch) -> List[Law]:
    """law_loss.laws_of in float32: float16 would round the laws by more than a small step moves them."""
    q = law_loss._factors(out, batch)
    rows = np.cumsum([0] + [len(c.row_actor) for c in choices])
    per_row = to_host(batch.row_ok.sum(dim=1)).numpy()
    counts = {"actor": [int(c.actor_ok.sum()) for c in choices], "type": [int(c.type_ok.sum()) for c in choices],
              "target": [int(per_row[lo:hi].sum()) for lo, hi in zip(rows[:-1], rows[1:])],
              "weapon": [int(c.hit_weapons.sum()) for c in choices]}
    flat = {"actor": q.actor[batch.actor_ok], "type": q.type[batch.type_ok], "target": q.target[batch.row_ok],
            "weapon": q.weapon[q.weapon_ok]}
    flat = {k: np.split(to_host(t.detach()).numpy().copy(), np.cumsum(counts[k])[:-1]) for k, t in flat.items()}
    value = to_host(F.log_softmax(out.value_logits.float(), dim=-1).detach()).numpy().copy()
    return [Law(**{k: flat[k][i] for k in flat}, value=value[i]) for i in range(len(choices))]


class PolicyWalk(TurnWalk):
    """The walk whose loss is the KL from the policy's whole laws alone."""

    def _step(self, staged, index, batch, laws, memory, w, z, logged, times=None) -> _Forwarded:
        held = MemoryBatch(padded=memory, counts=[self.slots] * memory.shape[0])
        with self.model.autocast_with_copy(self.device.type, self.autocast, self.autocast is not None):
            out, written = self.model.forward_turns(self.encoder.embed_staged(staged), index, held)
        kl = law_kl(out.float32(), laws)
        none = torch.zeros(len(kl), dtype=torch.float64, device=self.device)
        return _Forwarded(kl.sum(), none, none, none, written, torch.stack([kl.detach().sum(), kl.new_zeros(())]).double())

    @torch.no_grad()
    def laws(self, positions: Sequence[Sequence]) -> List[List[Law]]:
        """Per game-side the network's own laws at its decisions."""
        sides = [turns_of(p, [0.0] * len(p)) for p in positions]
        memory = self.model.initial_memory(self.slots).to(self.device)[None].expand(len(sides), -1, -1)
        got: List[List[Law]] = [[] for _ in sides]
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
                read = iter(exact_laws(out.float32(), choices, stage_choices(choices, layout.A_max, layout.H_max, self.device)))
                for i, x in zip(part, turns):
                    got[i] += [next(read) for _ in x.positions]
        return got


class PolicyCurvature:
    """Products with F over `groups` of game-sides, each its positions in play order (tools/pg_positions.py), at the
    network as it stands now. Between calls the network is as it was. `params`: the policy's parameters by name."""

    def __init__(self, walk: PolicyWalk, params: Mapping[str, torch.nn.Parameter], groups: Sequence[Sequence[Sequence]],
                 loss_scale: LossScale = None):
        self.walk, self.params, self.groups, self.loss_scale = walk, dict(params), list(groups), loss_scale
        self.flat = Flat({n: p.shape for n, p in self.params.items()})
        self.start = {n: p.detach().clone() for n, p in self.params.items()}
        self.held = [walk.laws(g) for g in self.groups]
        self.decisions = sum(len(side) for g in self.groups for side in g)
        self.per_square = 0.0                       # the last product's KL over the square of the change's norm

    @torch.no_grad()
    def _move(self, change: Mapping[str, torch.Tensor] = None, scale: float = 1.0) -> None:
        for n, p in self.params.items():
            p.copy_(self.start[n] if change is None else
                    self.start[n] + scale * to_device(change[n], p.device, pin=False).to(p.dtype))
        self.walk.model.weights_changed()

    def _forward(self, k: int) -> Tuple[torch.Tensor, int]:
        rows = self.groups[k]
        loss, r = self.walk.forward(rows, [[0.0] * len(x) for x in rows], [0.0] * len(rows), self.held[k])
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
        self._move(self.flat.tensors(change))
        try:
            return self._kl(range(len(self.groups)))
        finally:
            self._move()

    def product(self, d: torch.Tensor) -> torch.Tensor:
        """F d."""
        change, square = self.flat.tensors(d), float(torch.dot(d, d))
        s = (AT / (self.per_square * square)) ** 0.5 if self.per_square else 0.1 / square ** 0.5
        try:
            for _ in range(TRIES):
                self._move(change, s)
                seen = self._kl([len(self.groups) - 1])
                if AT / 1.5 < seen < AT * 1.5:
                    break
                s *= (AT / max(seen, AT / 100)) ** 0.5
            kl, grad = self._gradient()
        finally:
            self._move()
        self.per_square = kl / (s * s * square)
        return to_host(self.flat.vector(grad)) / s

    def _gradient(self) -> Tuple[float, Dict[str, torch.Tensor]]:
        """The KL a decision of the network as it is moved, and its gradient."""
        total: Dict[str, torch.Tensor] = {}
        kl, k = 0.0, 0
        while k < len(self.groups):
            scale = 1.0 if self.loss_scale is None else self.loss_scale.scale
            loss, _ = self._forward(k)
            (loss * scale).backward()
            grads = {n: p.grad for n, p in self.params.items() if p.grad is not None}
            for p in self.walk.model.parameters():
                p.grad = None
            for p in self.walk.encoder.parameters():
                p.grad = None
            if self.loss_scale is not None:
                if not bool(torch.stack([torch.isfinite(g).all() for g in grads.values()]).all()):
                    self.loss_scale.overflowed()
                    continue
                self.loss_scale.finite()
            for n, g in grads.items():
                g = g.float() / scale / self.decisions
                total[n] = total[n] + g if n in total else g
            kl += float(loss.detach())
            k += 1
        return kl / self.decisions, total
