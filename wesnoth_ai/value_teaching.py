"""The win estimate's head, taught on a round's games by many steps.

The lesson credits a decision with how the win estimates change after it
(wesnoth_ai/pg_loss.py, `lambda_weights`), so where they are wrong it is wrong.
A head that takes one step a round keeps its errors: every round then finds the
same ones, and the policy goes where the estimate errs
(training/metrics/lesson_truth_20261230/README.md). So the head learns from each
round what the round's games tell, before the next one is played.

`taught` goes over the decisions of the games `sweeps` times, by Adam. What a
decision is taught is its lambda-return (Sutton 1988; the value targets of PPO,
Schulman et al. 2017): the estimate that its weight counts from, the mean of
both sides', plus its weight at `lam`, over the head's own readings as they stand
when the sweep begins. At `lam` 1 that is the result; under 1 the later readings
stand in for part of it, which is less noisy and teaches the readings of one
game to agree.

It learns on rows brought to mean 0 and spread 1, since Adam's steps are of one
size for every weight, and is handed back in the rows' own units: the function
is the same.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from wesnoth_ai.host_copy import to_device, to_host
from wesnoth_ai.pg_loss import result_cross_entropy

BATCH = 8192                # decisions a step
READ_AT_ONCE = 1 << 18      # decisions a forward that only reads


@dataclass
class ReadSide:
    """What the head read at one game-side's decisions, in play order."""
    places: torch.Tensor            # each decision's place in the game's log
    rows: torch.Tensor              # [decisions, d], float16 in main memory
    z: float                        # the side's result


class Returns:
    """The lambda-returns of games of which both sides' estimates are known. The
    decisions are numbered a game-side after the other, each game's two in a row."""

    def __init__(self, games: Sequence[Tuple[np.ndarray, np.ndarray]], z: Sequence[Tuple[float, float]]):
        sides = [(own, other) for a, b in games for own, other in ((a, b), (b, a))]
        n = np.array([len(own) for own, _ in sides])
        first = np.cumsum(n) - n
        self.n, self.z = n, np.array([x for pair in z for x in pair], dtype=np.float64)
        self.on = np.arange(n.max())[None] < n[:, None]                       # [game-side, its decision]
        self.own = np.where(self.on, first[:, None] + np.arange(n.max()), 0)
        self.latest = np.full(self.own.shape, -1)                              # the other side's last decision before it
        for i, (own, other) in enumerate(sides):
            before = np.searchsorted(other, own) - 1
            self.latest[i, :len(own)] = np.where(before >= 0, first[i ^ 1] + before, -1)

    def __call__(self, v: np.ndarray, lam: float) -> np.ndarray:
        """Per decision the mean of its side's estimate and of the other side's latest
        one with its sign turned (its own alone before there is one;
        `pg_loss.both_sides_estimates`), plus `pg_loss.lambda_weights` over these means."""
        own = v[self.own]
        read = np.where(self.latest >= 0, 0.5 * (own - v[self.latest]), own)
        out, weight = np.empty_like(read), np.zeros(len(read))
        for t in reversed(range(read.shape[1])):
            later = read[:, t + 1] if t + 1 < read.shape[1] else self.z
            more = t + 1 < self.n
            weight = np.where(more, later, self.z) - read[:, t] + lam * np.where(more, weight, 0.0)
            out[:, t] = read[:, t] + weight
        return out[self.on]


def _expectation(logits: torch.Tensor, atoms: torch.Tensor) -> torch.Tensor:
    return (torch.softmax(logits.float(), dim=-1) * atoms).sum(-1)


def taught(head: nn.Sequential, atoms: torch.Tensor, games: Sequence[Tuple[ReadSide, ReadSide]], *, sweeps: int,
           lam: float, lr: float, device: torch.device, seed: int = 0) -> Tuple[Dict[str, torch.Tensor], Dict]:
    """(what to add to each of `head`'s parameters, by its name in the head, in main
    memory; the teaching's figures). `head`: a linear layer first; it is left as it
    is. `atoms`: the values its categorical law is over. The rate falls from `lr` to 0
    in a straight line over the steps. The figures' `error` is the mean squared
    error of the readings against the results of these very games, before and after."""
    begun = time.time()
    sides: List[ReadSide] = [s for pair in games for s in pair]
    returns = Returns([(np.asarray(a.places), np.asarray(b.places)) for a, b in games], [(a.z, b.z) for a, b in games])
    rows = to_device(torch.cat([s.rows for s in sides]), device, pin=False)
    result = np.repeat(returns.z, returns.n)
    n, atoms = len(rows), atoms.to(device).float()
    parts = rows.split(READ_AT_ONCE)
    mean = torch.stack([p.double().sum(0) for p in parts]).sum(0) / n
    spread = (torch.stack([((p.double() - mean) ** 2).sum(0) for p in parts]).sum(0) / n).sqrt().clamp_min(1e-3)
    mean, spread = mean.float(), spread.float()
    learner = copy.deepcopy(head).to(device).float()
    with torch.no_grad():
        learner[0].bias += learner[0].weight @ mean
        learner[0].weight *= spread

    def logits(x: torch.Tensor) -> torch.Tensor:
        return learner((x.float() - mean) / spread)

    @torch.no_grad()
    def readings() -> np.ndarray:
        return to_host(torch.cat([_expectation(logits(p), atoms) for p in parts])).numpy().astype(np.float64)

    optimizer = torch.optim.Adam(learner.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    steps = max(1, n // BATCH)
    v = before = readings()
    for sweep in range(sweeps):
        target = result if lam == 1.0 else returns(v, lam).clip(-1.0, 1.0)
        target = to_device(torch.from_numpy(target.astype(np.float32)), device, pin=False)
        order = to_device(torch.randperm(n, generator=generator), device, pin=False)
        for i, some in enumerate(order[:steps * BATCH].split(BATCH)):
            optimizer.param_groups[0]["lr"] = lr * (1.0 - (sweep * steps + i) / (sweeps * steps))
            loss = result_cross_entropy(logits(rows[some]), target[some]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        v = readings()
    with torch.no_grad():
        learner[0].weight /= spread
        learner[0].bias -= learner[0].weight @ mean
    old = dict(head.named_parameters())
    step = {name: to_host(p.detach()) - to_host(old[name].detach()).float() for name, p in learner.named_parameters()}
    return step, {"decisions": n, "games": len(games), "sweeps": sweeps, "lam": lam, "lr": lr,
                  "error": [float(np.mean((x - result) ** 2)) for x in (before, v)],
                  "moved": float(np.mean((v - before) ** 2) ** 0.5), "seconds": time.time() - begun}
