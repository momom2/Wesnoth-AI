"""The natural step of self-play's policy, from the covariance of the rounds' gradients
(training/metrics/natural_step_20261229/README.md).

A round's gradient is the sum over its decisions of w grad log pi(a), over the round's sides, and it is nearly all noise.
Were the credits w independent, its covariance would be

    noise x F,        noise = decisions x mean w^2 / sides^2,

with F the policy's Fisher matrix a decision: the metric in which a small step d moves the policy by the KL d'Fd / 2. So the
rounds' gradients, each over the root of its noise, tell F, and the step that gains the most for the KL it costs is F^-1 g
(Kakade 2001; Amari et al. 2020, for noisy labels). A weight matrix with its bias as a last column is given as its F the
product of its two sides' covariances over the rounds, L = mean g g' and R = mean g' g, over their common trace (K-FAC,
Martens and Grosse 2015; from whole gradients, as in Shampoo, Gupta et al. 2018):

    F^-1 g  =  trace (L + d l I)^-1 g (R + d r I)^-1,        l, r: the sides' mean eigenvalues, d: DAMPING

A tensor with fewer than SMALL rows or columns has its squares' mean. The covariances are of the rounds before, so a round's
noise does not bend its own step.

**A step's length** is the KL a decision it is to make. The product is no more than F's shape, and the tensors move the
policy together: by the product's own measure a step would be some hundred times too long. So each round's gradient g
measures the direction d of the round before: E (d'g)^2 = noise x d'Fd. `stretch` is the average of those readings over
what the product says of them.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Sequence, Tuple

import torch

DAMPING = 0.1                       # of a side's mean eigenvalue: 0.01 to 0.3 read alike on the old loop's rounds
SMALL, SMALL_DAMPING = 17, 1e-3     # the diagonal's own damping, of its mean
DECAY = 0.98                        # a round's weight in every average here falls by this much each round: about 50 count

Tensors = Mapping[str, torch.Tensor]


def blocks_of(shapes: Mapping[str, Sequence[int]]) -> List[List[str]]:
    """Each weight matrix with its bias, and every other tensor alone."""
    blocks, taken = [], set()
    for n, shape in shapes.items():
        if n.endswith("weight") and len(shape) == 2 and min(shape) > 1:
            bias = n[:-len("weight")] + "bias"
            blocks.append([n, bias] if bias in shapes else [n])
            taken.update(blocks[-1])
    return blocks + [[n] for n in shapes if n not in taken]


def matrix_of(block: Sequence[str], tensors: Tensors) -> torch.Tensor:
    """A block as one float64 matrix [out, in], a lone vector as one row."""
    first = tensors[block[0]].double()
    if len(block) == 2:
        return torch.cat([first, tensors[block[1]].double()[:, None]], 1)
    return first.flatten(1) if first.dim() > 1 else first[None]


def _solved(side: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """(side + DAMPING x its mean eigenvalue)^-1 m"""
    side = side.clone()
    side.diagonal().add_(DAMPING * float(side.diagonal().mean()))
    return torch.cholesky_solve(m, torch.linalg.cholesky(side))


def product(a: Tensors, b: Tensors) -> float:
    return float(sum((a[n].double() * b[n].double()).sum() for n in a))


class NaturalStep:
    """What the rounds' gradients told so far. `take` each round's; then `step` along the last one."""

    def __init__(self, shapes: Mapping[str, Sequence[int]], decay: float = DECAY):
        self.shapes, self.decay = {n: tuple(s) for n, s in shapes.items()}, decay
        self.blocks = blocks_of(self.shapes)
        self.rounds, self.weight, self.sums = 0, 0.0, {}            # each block's two sides, or its squares, summed
        self.direction, self.square = {}, 0.0                       # the last round's F^-1 g, and g' F^-1 g
        self.stretches, self.readings = 0.0, 0.0                    # the readings of the length, summed, and their weight

    def take(self, grad: Tensors, noise: float) -> None:
        """One more round's gradient (an ascent direction), with its noise."""
        if self.direction:
            read = product(self.direction, grad) ** 2 / (noise * self.square)
            self.stretches, self.readings = read + self.decay * self.stretches, 1.0 + self.decay * self.readings
        known, self.direction, self.square = self.rounds > 0, {}, 0.0
        for block in self.blocks:
            g = matrix_of(block, grad)
            if known:
                d = self._solve(block, g)
                self.square += float((g * d).sum())
                if len(block) == 2:
                    self.direction[block[1]], d = d[:, -1].float(), d[:, :-1]
                self.direction[block[0]] = d.reshape(self.shapes[block[0]]).float()
            g = g / noise ** 0.5
            new = [g ** 2] if min(g.shape) < SMALL else [g @ g.T, g.T @ g]
            old = self.sums.get(block[0])
            self.sums[block[0]] = [(x if old is None else x + self.decay * o.double()).float() for x, o in zip(new, old or new)]
        self.rounds, self.weight = self.rounds + 1, self.decay * self.weight + 1.0

    def _solve(self, block: Sequence[str], g: torch.Tensor) -> torch.Tensor:
        sums = [s.double() / self.weight for s in self.sums[block[0]]]
        if len(sums) == 1:
            floor = SMALL_DAMPING * float(sums[0].mean())
            return g / (sums[0] + floor) if floor > 0 else torch.zeros_like(g)        # a tensor the rounds never moved
        trace = float(sums[0].diagonal().sum())
        return trace * _solved(sums[1], _solved(sums[0], g).T).T if trace > 0 else torch.zeros_like(g)

    def step(self, kl: float) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        """The step of KL `kl` a decision along the last round's natural direction, and its figures."""
        if not (self.readings > 0 and self.square > 0 and kl > 0):
            raise ValueError(f"no step of KL {kl:g} after {self.rounds} rounds: the third is the first that has a length")
        stretch = self.stretches / self.readings
        rate = (2 * kl / (stretch * self.square)) ** 0.5
        return ({n: rate * d for n, d in self.direction.items()},
                {"kl": kl, "rate": rate, "square": self.square, "stretch": stretch, "rounds": self.rounds})

    def state_dict(self) -> Dict[str, object]:
        return {"names": list(self.shapes), "decay": self.decay, "rounds": self.rounds, "weight": self.weight, "sums": self.sums,
                "direction": self.direction, "square": self.square, "stretches": self.stretches, "readings": self.readings}

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        if list(state["names"]) != list(self.shapes) or state["decay"] != self.decay:
            raise ValueError("the rounds' covariances are of other parameters, or decay otherwise")
        for name in ("rounds", "weight", "square", "stretches", "readings"):
            setattr(self, name, state[name])
        self.sums, self.direction = dict(state["sums"]), dict(state["direction"])
