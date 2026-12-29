"""The natural step of self-play's policy: the metric that the rounds' gradients tell, and the step taken with it
(training/metrics/natural_step_20261229/README.md).

A round's gradient g is the sum over its decisions of w grad log pi(a), over the round's sides, and it is nearly all noise.
Were the credits w independent, its covariance would be

    noise x F,        noise = decisions x mean w^2 / sides^2,

with F the policy's Fisher matrix a decision: the metric in which a small step d moves the policy by the KL d'Fd / 2. The
step that gains the most for the KL it costs is F^-1 g (Kakade 2001; Amari et al. 2020, for noisy labels).

`Metric` holds what the rounds' gradients, each over the root of its noise, tell of F. A weight matrix with its bias as a last
column is given as its F the product of its two sides' covariances over the rounds, L = mean g g' and R = mean g' g, over their
common trace (K-FAC, Martens and Grosse 2015; from whole gradients, as in Shampoo, Gupta et al. 2018):

    P  =  (L + d l I) x (R + d r I) / trace  +  d^2 f I,        l, r: the sides' mean eigenvalues, d: DAMPING

and f the mean eigenvalue over the whole policy: without it a part that hardly tells on the policy is thrown far (the
weapon's question went nine times its own length for no gain). A tensor with fewer than SMALL rows or columns has its
squares' mean in the product's place, for the rounds tell its longer side too little; a block whose state holds two sides, told
by the groups of the rounds' games, goes on with two (training/metrics/reach_marks_20261229/start.py). The covariances are of
the rounds before, so a round's noise does not bend its own step.

P is F's shape at best: it knows nothing of what the matrices do together. So it is where the step begins. A few products
with F itself, each over other games of the round, correct it (wesnoth_ai/fisher_solve.py; tools/policy_curvature.py), and
yet others read the KL that the step makes, before it is taken.
"""
from __future__ import annotations

import math
from typing import Dict, List, Mapping, Sequence

import numpy as np
import torch

from wesnoth_ai.host_copy import to_device, to_host

DAMPING = 0.1                       # 0.01 to 0.3 read alike on the old loop's rounds
SMALL = 17
DECAY = 0.98                        # a round's weight in the covariances falls by this much each round: about 50 count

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


def matrix_of(block: Sequence[str], tensors: Tensors, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """A block as one matrix [out, in], a lone vector as one row."""
    first = tensors[block[0]].to(dtype)
    if len(block) == 2:
        return torch.cat([first, tensors[block[1]].to(dtype)[:, None]], 1)
    return first.flatten(1) if first.dim() > 1 else first[None]


class Flat:
    """Named tensors as one float32 vector, in the names' order."""

    def __init__(self, shapes: Mapping[str, Sequence[int]]):
        self.shapes = {n: tuple(s) for n, s in shapes.items()}
        ends = np.cumsum([math.prod(s) for s in self.shapes.values()], dtype=np.int64).tolist()
        self.spans = {n: (lo, hi) for n, lo, hi in zip(self.shapes, [0] + ends[:-1], ends)}
        self.size = ends[-1] if ends else 0

    def vector(self, tensors: Tensors) -> torch.Tensor:
        """Those of `tensors` that are named, on their device; a name without a tensor is 0."""
        device = next(iter(tensors.values())).device
        return torch.cat([tensors[n].detach().float().reshape(-1) if n in tensors else torch.zeros(hi - lo, device=device)
                          for n, (lo, hi) in self.spans.items()])

    def tensors(self, vector: torch.Tensor) -> Dict[str, torch.Tensor]:
        """The vector's parts as tensors, views of it."""
        return {n: vector[lo:hi].reshape(self.shapes[n]) for n, (lo, hi) in self.spans.items()}


class Metric:
    """What the rounds' gradients told so far: `take` each round's, after its step was made."""

    def __init__(self, shapes: Mapping[str, Sequence[int]], decay: float = DECAY):
        self.shapes, self.decay = {n: tuple(s) for n, s in shapes.items()}, decay
        self.blocks = blocks_of(self.shapes)
        self.rounds, self.weight, self.sums = 0, 0.0, {}            # each block's two sides, or its squares, summed

    def take(self, grad: Tensors, noise: float) -> None:
        """One more round's gradient, with its noise."""
        for block in self.blocks:
            g = matrix_of(block, grad) / noise ** 0.5
            old = self.sums.get(block[0])
            new = [g @ g.T, g.T @ g] if (min(g.shape) >= SMALL if old is None else len(old) == 2) else [g ** 2]
            self.sums[block[0]] = [(x if old is None else x + self.decay * o.double()).float() for x, o in zip(new, old or new)]
        self.rounds, self.weight = self.rounds + 1, self.decay * self.weight + 1.0

    def mean_eigenvalue(self) -> float:
        """Of F over the whole policy: the parameters' mean square, a round's over its noise."""
        of = [s[0] if len(s) == 1 else s[0].diagonal() for s in self.sums.values()]
        return float(sum(x.double().sum() for x in of)) / self.weight / sum(math.prod(s) for s in self.shapes.values())

    def state_dict(self) -> Dict[str, object]:
        return {"names": list(self.shapes), "decay": self.decay, "rounds": self.rounds, "weight": self.weight, "sums": self.sums}

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        if list(state["names"]) != list(self.shapes) or state["decay"] != self.decay:
            raise ValueError("the rounds' covariances are of other parameters, or decay otherwise")
        self.rounds, self.weight, self.sums = int(state["rounds"]), float(state["weight"]), dict(state["sums"])


class Preconditioner:
    """P^-1 of a metric, on flat vectors (`Flat`, of the metric's shapes) on `device`. Made in the calling thread by numpy,
    whose LAPACK every build of torch has beside it; a small network's takes some 6 s."""

    def __init__(self, metric: Metric, device: torch.device = torch.device("cpu")):
        if not metric.rounds:
            raise ValueError("no round's gradient has told the metric yet")
        self.flat, self.blocks, self.device = Flat(metric.shapes), metric.blocks, device
        floor, self.axes = DAMPING ** 2 * metric.mean_eigenvalue(), []
        for block in metric.blocks:
            sums = [s.double().numpy() / metric.weight for s in metric.sums[block[0]]]
            if len(sums) == 1:
                self.axes.append([sums[0] + DAMPING ** 2 * sums[0].mean() + floor])
                continue
            (left, U), (right, V) = (np.linalg.eigh(s) for s in sums)
            left, right = (np.maximum(x, 0) + DAMPING * np.maximum(x, 0).mean() for x in (left, right))
            self.axes.append([left[:, None] * right / max(float(np.trace(sums[0])), 1e-300) + floor, U, V])
        self.axes = [[torch.from_numpy(x).float() for x in of] for of in self.axes]

    def __call__(self, r: torch.Tensor) -> torch.Tensor:
        """P^-1 r, where r is."""
        parts, out = self.flat.tensors(to_device(r, self.device, pin=False)), {}
        for block, axes in zip(self.blocks, self.axes):         # a block at a time: together they are far larger than the network
            F, *sides = (to_device(x, self.device, pin=False) for x in axes)
            g = matrix_of(block, parts, torch.float32)
            if sides:
                U, V = sides
                d = U @ ((U.T @ g @ V) / F) @ V.T
            else:
                d = g / F
            if len(block) == 2:
                out[block[1]], d = d[:, -1], d[:, :-1]
            out[block[0]] = d
        d = self.flat.vector(out)
        return to_host(d) if r.device.type == "cpu" else d
