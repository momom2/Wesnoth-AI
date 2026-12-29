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

    F  =  (L + d l I) x (R + d r I) / trace  +  d^2 f I,        l, r: the sides' mean eigenvalues, d: DAMPING

and f the mean eigenvalue over the whole policy: without it a part that hardly tells on the policy is thrown far (the
weapon's question went nine times its own length for no gain). A tensor with fewer than SMALL rows or columns has its
squares' mean in the product's place. The covariances are of the rounds before, so a round's noise does not bend its own
step.

**A step's length** is the KL a decision it is to make. The product is no more than F's shape, and the tensors move the
policy together: by the product's own measure a step would be some hundred times too long. `stretch` is how much further a
direction moves the policy than the product has it. Each pass reads it of the last step, by the KL that it really had
(tools/pg_game_pass.py, --moved-from). Before the first such reading the rounds' gradients tell it: each round's g reads the
direction d of the round before, E (d'g)^2 = noise x d'Fd, with an error of 1.4 times the value. Only directions that TOLD
rounds or more told are read: those of a metric of one to three rounds read 3 to 11 times too much.
"""
from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch

DAMPING = 0.1                       # 0.01 to 0.3 read alike on the old loop's rounds
SMALL = 17
DECAY = 0.98                        # a round's weight in the covariances falls by this much each round: about 50 count
READ_DECAY = 0.9                    # and a reading's in the length: about 10 count
TOLD = 4                            # the rounds in the metric from which on its directions are read by gradients
SURE = 100.0                        # how many of the gradients' readings a step's own KL counts for: it errs by about a tenth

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
        self.asked = 0.0                                            # the KL the last step was to make

    def _reads(self, stretch: float, weight: float) -> None:
        self.stretches = weight * stretch + READ_DECAY * self.stretches
        self.readings = weight + READ_DECAY * self.readings

    def take(self, grad: Tensors, noise: float, moved: Optional[float] = None) -> None:
        """One more round's gradient (an ascent direction), with its noise. `moved`: the KL that the last step had, if read."""
        if moved is not None and self.asked > 0:
            self._reads(self.stretches / self.readings * moved / self.asked, SURE)
        elif self.direction and self.rounds > TOLD:
            self._reads(product(self.direction, grad) ** 2 / (noise * self.square), 1.0)
        known, self.direction, self.square = self.rounds > 0, {}, 0.0
        floor = DAMPING ** 2 * self._mean_eigenvalue() if known else 0.0
        for block in self.blocks:
            g = matrix_of(block, grad)
            if known:
                d = self._solve(block, g, floor)
                self.square += float((g * d).sum())
                if len(block) == 2:
                    self.direction[block[1]], d = d[:, -1].float(), d[:, :-1]
                self.direction[block[0]] = d.reshape(self.shapes[block[0]]).float()
            g = g / noise ** 0.5
            new = [g ** 2] if min(g.shape) < SMALL else [g @ g.T, g.T @ g]
            old = self.sums.get(block[0])
            self.sums[block[0]] = [(x if old is None else x + self.decay * o.double()).float() for x, o in zip(new, old or new)]
        self.rounds, self.weight = self.rounds + 1, self.decay * self.weight + 1.0

    def _mean_eigenvalue(self) -> float:
        """Of F over the whole policy: the parameters' mean square, a round's over its noise."""
        of = [s[0] if len(s) == 1 else s[0].diagonal() for s in self.sums.values()]
        return float(sum(x.double().sum() for x in of)) / self.weight / sum(math.prod(s) for s in self.shapes.values())

    def _solve(self, block: Sequence[str], g: torch.Tensor, floor: float) -> torch.Tensor:
        sums = [s.double() / self.weight for s in self.sums[block[0]]]
        if len(sums) == 1:
            return g / (sums[0] + DAMPING ** 2 * sums[0].mean() + floor)
        (left, U), (right, V) = (torch.linalg.eigh(s) for s in sums)
        left, right = (x.clamp_min(0) + DAMPING * x.clamp_min(0).mean() for x in (left, right))
        F = left[:, None] * right / max(float(sums[0].diagonal().sum()), 1e-300) + floor
        return U @ (U.T @ g @ V / F) @ V.T

    def step(self, kl: float) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        """The step of KL `kl` a decision along the last round's natural direction, and its figures."""
        if not (self.readings > 0 and self.square > 0 and kl > 0):
            raise ValueError(f"no step of KL {kl:g} after {self.rounds} rounds: round {TOLD + 2} is the first with a length")
        stretch, self.asked = self.stretches / self.readings, kl
        rate = (2 * kl / (stretch * self.square)) ** 0.5
        return ({n: rate * d for n, d in self.direction.items()},
                {"kl": kl, "rate": rate, "square": self.square, "stretch": stretch, "rounds": self.rounds})

    def state_dict(self) -> Dict[str, object]:
        return {"names": list(self.shapes), "decay": self.decay, "rounds": self.rounds, "weight": self.weight, "sums": self.sums,
                "direction": self.direction, "square": self.square, "stretches": self.stretches, "readings": self.readings,
                "asked": self.asked}

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        if list(state["names"]) != list(self.shapes) or state["decay"] != self.decay:
            raise ValueError("the rounds' covariances are of other parameters, or decay otherwise")
        for name in ("rounds", "weight", "square", "stretches", "readings", "asked"):
            setattr(self, name, state[name])
        self.sums, self.direction = dict(state["sums"]), dict(state["direction"])
