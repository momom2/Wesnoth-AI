"""The old loop's gradients, from the networks it kept every 16 rounds, and the steps that a preconditioner makes of them.

Between two kept networks lie 16 steps of Adam, each lr m / (sqrt(v) + eps): their sum times sqrt(v), with the v that the
loop's last state holds (an average over its last thousand rounds), is the sum of the averaged gradients. A window's
gradient here is its mean a round: the ascent direction of a side's expected result (tools/pg_game_pass.py). Adam's average
(0.9 a round) lets a round's gradient run into the next windows, so only windows 4 or more apart are independent.
"""
from pathlib import Path
from typing import Optional

import numpy as np
import torch

RUN, EVERY, LR = Path("C:/Users/momom2/wesnoth_runs/simple_loop"), 16, 1e-5
APART = 4


def weights_of(k: int, run: Path = RUN):
    ck = torch.load(run / f"round_{k:04d}/pi.pt", map_location="cpu", weights_only=True)
    return {**{"model." + n: t for n, t in ck["model_state"].items()}, **{"encoder." + n: t for n, t in ck["encoder_state"].items()}}


class Windows:
    """The windows from round `first` to round `last`. A block is a weight with its bias as a last column, or a tensor alone
    as one row. The heads that the policy does not use (the value's, the belief's) are left out. Another loop than the old
    one names its folder, the rounds between its kept networks, its rate and the round whose state is read."""

    def __init__(self, first: int, last: int, run: Path = RUN, every: int = EVERY, lr: float = LR, state: int = 1040):
        self.scale = every * lr
        adam = torch.load(run / f"round_{state:04d}/adam.pt", map_location="cpu", weights_only=True)
        n = int(adam["step"])
        v = {x: adam["optimizer"]["state"][i]["exp_avg_sq"].float() / (1 - 0.999 ** n) for i, x in enumerate(adam["names"])}
        self.marks = list(range(first, last + 1, every))
        self.nets = [weights_of(k, run) for k in self.marks]
        self.count = len(self.marks) - 1
        self.v = {x: t for x, t in v.items() if "value_head" not in x and "belief" not in x and float(t.max()) > 0
                  and all(x in net and net[x].shape == t.shape for net in self.nets)}
        self.blocks, taken = [], set()
        for x, t in self.v.items():
            bias = x.replace("in_proj_weight", "in_proj_bias") if x.endswith("in_proj_weight") else x[:-6] + "bias"
            if x.endswith("weight") and t.dim() == 2 and min(t.shape) > 1:
                self.blocks.append([x] + [bias] * (bias in self.v))
                taken |= {x, bias}
        self.blocks += [[x] for x in self.v if x not in taken]
        # A window's square, a parameter on average, and over a round's: Adam's average takes noise out of a window's mean.
        self.mean = sum(float((self.gradients(b).double() ** 2).sum()) for b in self.blocks) / self.count / sum(t.numel() for t in self.v.values())
        self.ratio = self.mean / (sum(float(t.double().sum()) for t in self.v.values()) / sum(t.numel() for t in self.v.values()))

    @staticmethod
    def _matrix(parts, lead: int):
        first = parts[0].flatten(lead + 1) if parts[0].dim() > lead + 1 else parts[0].unsqueeze(lead)
        return first if len(parts) == 1 else torch.cat([first, parts[1].unsqueeze(-1)], -1)

    def squares(self, block) -> torch.Tensor:
        """The average of the squared gradients of a round, [out, in]."""
        return self._matrix([self.v[x] for x in block], 0)

    def gradients(self, block) -> torch.Tensor:
        """[windows, out, in]"""
        def of(x):
            moved = torch.stack([b[x].double() - a[x].double() for a, b in zip(self.nets, self.nets[1:])])
            return (moved / self.scale * (self.v[x].double().sqrt() + 1e-8)).float()
        return self._matrix([of(x) for x in block], 1)

    def tensors(self, block, matrix: torch.Tensor):
        """A block's matrix as its tensors again."""
        if len(block) == 1:
            return {block[0]: matrix.reshape(self.v[block[0]].shape)}
        return {block[0]: matrix[:, :-1].reshape(self.v[block[0]].shape), block[1]: matrix[:, -1]}


class Sides:
    """The covariances of a block's gradients by its two sides, L = mean g g' and R = mean g' g over the windows `told`."""

    def __init__(self, told: torch.Tensor):
        L, R = (sum(x @ x.transpose(0, 1) for x in side) / len(told) for side in (told.double(), told.double().transpose(1, 2)))
        self.trace = float(torch.trace(L))
        (left, U), (right, V) = (torch.linalg.eigh(m) for m in (L, R))
        self.values, self.U, self.V = [x.clamp_min(0).float() for x in (left, right)], U.float(), V.float()

    def inside(self, G: torch.Tensor) -> torch.Tensor:
        """The gradients G in the sides' own axes, where a step scales each entry."""
        return self.U.T @ G @ self.V

    def scale(self, a: float, damping: float, floor: float) -> torch.Tensor:
        """(L x R / the trace + floor) ** -a there, each side damped by that share of its mean eigenvalue."""
        left, right = (x + damping * x.mean() for x in self.values)
        return (left[:, None] * right / self.trace + floor) ** -a


def small(G: torch.Tensor) -> bool:
    """A block with fewer than 17 rows or columns: every kind of step goes by its squares there."""
    return min(G.shape[1:]) < 17


def steps(kind, G: torch.Tensor, w: Windows, block, sides: Optional[Sides]) -> torch.Tensor:
    """What a preconditioner makes of a block's gradients G [n, out, in]. Kinds: ("diag", a), by the loop's squares to the
    power -a, 0.5 being Adam's; ("kron", a, damping, floor), by `sides`, with that share of the network's mean square added
    everywhere; ("muon",), the orthogonal factor of each gradient."""
    squares = w.squares(block)
    if kind[0] == "diag" or kind[0] == "muon" and small(G):
        return G * (squares + 1e-3 * squares.mean()) ** -(kind[1] if len(kind) > 1 else 0.5)
    if kind[0] == "muon":
        u, _, v = torch.linalg.svd(G, full_matrices=False)
        return u @ v
    _, a, damping, floor = kind
    if small(G):
        return G * (w.ratio * (squares + damping ** 2 * squares.mean()) + floor * w.mean) ** -a
    return sides.U @ (sides.inside(G) * sides.scale(a, damping, floor * w.mean)) @ sides.V.T


def pairs(count: int, apart: int = APART):
    return np.nonzero(np.triu(np.ones((count, count), bool), apart))
