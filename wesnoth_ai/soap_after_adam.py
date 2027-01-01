"""SOAP (Vyas and others 2024, https://arxiv.org/abs/2409.11321) for a network that Adam has taught so far: Adam along the
axes in which each matrix's gradients vary. The judge learns by it (tools/critic.py). The form of the authors' own code,
which begins from nothing, is in soap.py, for the imitation tools.

Adam divides each weight's gradient by that weight's own size. Where one direction is strong in all of them it sets every
weight's size, and what differs beside it is learned by small steps. In the judge that direction is what all boards have in
common, and what tells two boards apart lies beside it. SOAP keeps, for a matrix whose gradients are G, the running means of
G G' and G' G. Their eigenvectors are the axes along which the gradients vary, and along those each part is divided by its
own size.

What differs from the paper:

- Only the sides `width` long are turned, the network's rows. Axes for a feed-forward block's hidden side, four times as
  long, would cost 64 times as much.
- The first WARM steps are Adam's, while the axes and the sizes along them are learned. The sizes begin as Adam's own
  squares, turned, with the weight of PRIOR steps: the momentum holds gradients from before the axes, and along an axis
  whose size has not seen them a step would be thousands of times too long.
- At new axes the sizes are turned with them, as if the gradient's parts along the old ones were independent.
- No size counts for less than FLOOR of its matrix's largest: under that lies the rounding of the half-precision passes.

On the judge's teaching: training/metrics/lesson_truth_20261230/README.md, "The judge's teaching rings", item 3.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

from wesnoth_ai.host_copy import to_device, to_host

FIRST, WARM, EVERY = 32, 64, 16         # a matrix's step that its first axes come after, the last one that is Adam's, and the steps between new axes
DECAY = 0.99                            # what a step leaves of the running means before it
PRIOR = 8
FLOOR = 1e-4
# How many matrices' axes are looked for at a time. numpy's linear algebra must then keep to the thread that calls it, as it does where
# this stands in the process's environment (scripts/local_machine.py, tool_env): with threads of its own it crashes when two calls meet.
AT_ONCE = 4 if os.environ.get("OPENBLAS_NUM_THREADS") == "1" else 1


def turned(x: torch.Tensor, left: Optional[torch.Tensor], right: Optional[torch.Tensor], back: bool = False) -> torch.Tensor:
    """x along the axes `left` (of its rows) and `right` (of its columns), or `back` from them; None: that side as it is."""
    if left is not None:
        x = (left if back else left.mT) @ x
    return x if right is None else x @ (right.mT if back else right)


class SoapAfterAdam(torch.optim.Adam):
    """Adam at `lr` for all but the matrices with a side `width` long, and for their first WARM steps. After those they learn along
    their own axes at `turned_lr`."""

    def __init__(self, params: Iterable[torch.nn.Parameter], lr: float, turned_lr: float, width: int, betas: Tuple[float, float],
                 eps: float):
        super().__init__(params, lr=lr, betas=betas, eps=eps)
        self.turned_lr, self.width = turned_lr, width

    @torch.no_grad()
    def step(self, closure: None = None) -> None:
        assert closure is None, "a step takes the gradients as they stand"
        wide = [p for group in self.param_groups for p in group["params"]
                if p.grad is not None and p.dim() == 2 and self.width in p.shape]
        turning = [(p, p.grad) for p in wide if self.state[p].get("seen", 0) >= WARM]
        for p, grad in turning:
            self._see(self.state[p], grad)
            self._turned_step(p, self.state[p])
            p.grad = None                           # Adam passes over it
        super().step()
        for p, grad in turning:
            p.grad = grad
        for p in wide:
            if self.state[p].get("seen", 0) < WARM:             # only now: Adam begins a state that is empty
                self._see(self.state[p], p.grad)
        due = [s for s in map(self.state.get, wide) if s["seen"] >= FIRST and s["seen"] % EVERY == 0]
        if due:
            self._new_axes(due)

    def _see(self, s: Dict, g: torch.Tensor) -> None:
        """Takes a gradient into the running means."""
        s["seen"] = s.get("seen", 0) + 1
        for side, n in (("left", g.shape[0]), ("right", g.shape[1])):
            if n == self.width:
                square = g @ g.mT if side == "left" else g.mT @ g
                s[side] = s[side].lerp_(square, max(1 - DECAY, 1 / s["seen"])) if side in s else square
        if "size" in s:
            s["sized"] += 1
            s["size"].lerp_(turned(g, s.get("left_axes"), s.get("right_axes")).square_(), max(1 - DECAY, 1 / s["sized"]))

    def _turned_step(self, p: torch.Tensor, s: Dict) -> None:
        beta = self.defaults["betas"][0]
        s["step"] += 1
        s["exp_avg"].lerp_(p.grad, 1 - beta)
        axes = s.get("left_axes"), s.get("right_axes")
        size = s["size"].sqrt()
        size = size.clamp_(min=size.max() * FLOOR + self.defaults["eps"])
        p.add_(turned(turned(s["exp_avg"], *axes).div_(size), *axes, back=True), alpha=-self.turned_lr / (1 - beta ** float(s["step"])))

    def _new_axes(self, states: List[Dict]) -> None:
        """The axes of the matrices with these states, all in one trip to the host."""
        sides = [(s, side) for s in states for side in ("left", "right") if side in s]
        squares = to_host(torch.stack([s[side] for s, side in sides])).double().numpy()
        with ThreadPoolExecutor(AT_ONCE) as threads:        # numpy's own routine: ten times as fast as the ROCm build's
            found = np.stack([axes for _, axes in threads.map(np.linalg.eigh, squares)])
        for s in states:
            if "size" not in s:
                s["size"], s["sized"] = s["exp_avg_sq"] / (1 - self.defaults["betas"][1] ** float(s["step"])), PRIOR
        for (s, side), axes in zip(sides, to_device(torch.from_numpy(found).float(), sides[0][0][sides[0][1]].device, pin=False)):
            turn = (axes.mT @ s[side + "_axes"] if side + "_axes" in s else axes.mT).square()
            s["size"] = turn @ s["size"] if side == "left" else s["size"] @ turn.mT
            s[side + "_axes"] = axes
