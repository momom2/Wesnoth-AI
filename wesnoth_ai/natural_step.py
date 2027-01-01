"""The natural step of self-play's policy: the metric that a round's gradients tell, and the step taken with it
(training/metrics/natural_step_20261229/README.md).

The pass sums a gradient over groups of game-sides. Each group's, the sum over its decisions of w grad log pi(a), is nearly all
noise. Were the credits w independent, its covariance would be

    noise x F,        noise = the sum of its w^2,

with F the policy's Fisher matrix a decision: the metric in which a small step d moves the policy by the KL d'Fd / 2. The
step that gains the most for the KL it costs is F^-1 g (Kakade 2001; Amari et al. 2020, for noisy labels), g the round's gradient.

`Metric` holds what the groups' gradients tell of F. A weight matrix with its bias as a last column is given as its F the
product of its two sides' covariances over the groups, L = sum g g' / noise and R = sum g' g / noise, over their common trace
(K-FAC, Martens and Grosse 2015; from whole gradients, as in Shampoo, Gupta et al. 2018):

    P  =  (L + d l I) x (R + d r I) / trace,        l, r: the sides' mean eigenvalues, d^2 = DAMPING^2 (1 + f / f_block)

f is the mean eigenvalue over the whole policy, f_block the block's own: a part that hardly tells on the policy is damped more,
or it would be thrown far (the weapon's question went nine times its own length for no gain). A tensor with fewer than SMALL rows
or columns has its squares' mean in the product's place. Four gradients tell a P that is 0.85 as good as twenty-two do, so that the
groups of one pass are plenty, and nothing is carried from round to round.

P is F's shape at best: it knows nothing of what the matrices do together. So it is where the step begins. A few products
with F itself, each over other games of the round, correct it (wesnoth_ai/fisher_solve.py; tools/policy_curvature.py), and
yet others read the KL that the step makes, before it is taken.

F^-1 g takes every direction for as likely to hold the true gradient as any other. It is not so: of two rounds' gradients the
share that both confirm is several times as large along the axes of a matrix in which gradients vary most as along those in
which they vary least. `Lean` puts that into g before F is solved for: each matrix's part times

    (L / l + LEAN_FLOOR I)^p  on the left,  (R / r + LEAN_FLOOR I)^p  on the right

(the steps between the natural one, p = 0, and the gradient itself: Amari et al. 2020, https://arxiv.org/abs/2006.10732).
"""
from __future__ import annotations

import math
from typing import Dict, List, Mapping, Sequence

import numpy as np
import torch

from wesnoth_ai.host_copy import to_device, to_host

DAMPING = 0.1                       # 0.01 to 0.3 read alike on the old loop's rounds
SMALL = 17
LEAN_FLOOR = 0.1                    # of a side's mean eigenvalue: 0 to 0.1 read alike, 0.3 a little worse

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
    """A block as one matrix [out, in], a lone vector as one row."""
    first = tensors[block[0]]
    if len(block) == 2:
        return torch.cat([first, tensors[block[1]][:, None]], 1)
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
    """What gradients of the policy tell of F: `take` each, with its noise. Kept in main memory: for the larger network some
    2.4 GB."""

    def __init__(self, shapes: Mapping[str, Sequence[int]]):
        self.shapes = {n: tuple(s) for n, s in shapes.items()}
        self.blocks = blocks_of(self.shapes)
        self.noise, self.sums = 0.0, {}                         # each block's two sides, or its squares, summed

    @torch.no_grad()
    def take(self, grad: Tensors, noise: float) -> None:
        """One more gradient, wherever it is. A block that it has nothing of adds nothing."""
        for block in self.blocks:
            if block[0] in grad:
                g = matrix_of(block, grad)
                new = [to_host(x) for x in ([g ** 2] if min(g.shape) < SMALL else [g @ g.T, g.T @ g])]
                old = self.sums.get(block[0])
                self.sums[block[0]] = new if old is None else [o.add_(x) for o, x in zip(old, new)]
        self.noise += noise

    def mean_eigenvalue(self) -> float:
        """Of F over the whole policy: the parameters' mean square over the noise."""
        of = [s[0] if len(s) == 1 else s[0].diagonal() for s in self.sums.values()]
        return float(sum(x.double().sum() for x in of)) / self.noise / sum(math.prod(s) for s in self.shapes.values())

    def state_dict(self) -> Dict[str, object]:
        return {"noise": self.noise, "sums": self.sums}

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        self.noise, self.sums = float(state["noise"]), {n: list(s) for n, s in state["sums"].items()}


class Preconditioner:
    """P^-1 of a metric, on flat vectors (`Flat`, of the metric's shapes) in main memory, a block at a time on `device`. Made by
    numpy, whose LAPACK every build of torch has beside it."""

    def __init__(self, metric: Metric, device: torch.device = torch.device("cpu")):
        if not metric.noise > 0:
            raise ValueError("no gradient has told the metric yet")
        self.flat, self.blocks, self.device, self.sides = Flat(metric.shapes), metric.blocks, device, []
        mean = metric.mean_eigenvalue()
        for block in metric.blocks:
            sums = [s.double().numpy() / metric.noise for s in metric.sums.get(block[0], ())]
            if len(sums) == 1:
                sums = [1 / (sums[0] + DAMPING ** 2 * (sums[0].mean() + mean))]
            elif sums:
                size = len(sums[0]) * len(sums[1])
                trace = max(float(np.trace(sums[0])), 1e-12 * mean * size)
                damping = DAMPING * (1 + mean * size / trace) ** 0.5
                sums = [np.linalg.inv(s + damping * trace / len(s) * np.eye(len(s))) for s in sums]
                sums[0] *= trace
            self.sides.append([torch.from_numpy(s).float() for s in sums])

    @torch.no_grad()
    def __call__(self, r: torch.Tensor) -> torch.Tensor:
        """P^-1 r. What no gradient ever moved stays."""
        parts, out = self.flat.tensors(r), torch.zeros_like(r)
        to = self.flat.tensors(out)
        for block, sides in zip(self.blocks, self.sides):
            if not sides:
                continue
            g, *sides = (to_device(x, self.device, pin=False) for x in (matrix_of(block, parts), *sides))
            d = to_host(sides[0] * g if len(sides) == 1 else sides[0] @ g @ sides[1])
            if len(block) == 2:
                to[block[1]].copy_(d[:, -1])
                d = d[:, :-1]
            to[block[0]].copy_(d.reshape(to[block[0]].shape))
        return out


class Lean:
    """The best guess of the true gradient from a round's, on flat vectors like `Preconditioner`: each matrix's part more along the
    axes in which the round's gradients vary most, by the power `power` (module docstring). A tensor without two sides is left as
    it is, and so is one that no gradient has told of."""

    def __init__(self, metric: Metric, power: float, device: torch.device = torch.device("cpu")):
        self.flat, self.blocks, self.device, self.sides = Flat(metric.shapes), metric.blocks, device, []
        for block in metric.blocks:
            sums = [s.double().numpy() for s in metric.sums.get(block[0], ())]
            if len(sums) < 2 or not np.trace(sums[0]) > 0:
                self.sides.append([])
                continue
            of = []
            for s in sums:
                values, axes = np.linalg.eigh(s)
                of.append(torch.from_numpy((axes * (np.maximum(values / values.mean(), 0) + LEAN_FLOOR) ** power) @ axes.T).float())
            self.sides.append(of)

    @torch.no_grad()
    def __call__(self, g: torch.Tensor) -> torch.Tensor:
        parts, out = self.flat.tensors(g), g.clone()
        to = self.flat.tensors(out)
        for block, sides in zip(self.blocks, self.sides):
            if sides:
                m, left, right = (to_device(x, self.device, pin=False) for x in (matrix_of(block, parts), *sides))
                m = to_host(left @ m @ right)
                if len(block) == 2:
                    to[block[1]].copy_(m[:, -1])
                    m = m[:, :-1]
                to[block[0]].copy_(m.reshape(to[block[0]].shape))
        return out
