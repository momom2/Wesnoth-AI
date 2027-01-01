"""How far what comes later strays from an estimate, and what each reading's lesson weighs by that.

An estimate that learns from its own later words (tools/critic.py) has targets of very unequal noise. Before the two armies meet
a word hardly moves for a whole turn; in a melee every fight swings it. The cross-entropy treats all alike. Of unequal
measurements the best mean weighs each by the inverse of its variance (Aitken 1936), and so does the likelihood of a normal law
around the estimate whose variance is learned beside it (Nix and Weigend 1994): its gradient in the estimate's logit is

    (target - word) * (1 - word^2) / variance,    the cross-entropy's being  (target - word),

both times a constant. So a reading's cross-entropy weighs (1 - word^2) / variance here, over what the usual reading's is.

The variance is told by a linear layer from the row that the estimate itself is read from, by that likelihood. Nothing of it
reaches the network, and the weights know of the state alone and not of what came: so they move no target.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch

from wesnoth_ai.host_copy import to_device, to_host

RATE = 1e-3          # Adam's, of the layer
STARTS_AT = 0.02     # the variance that it tells at first: about what lambda-returns at 0.95 have (word and result from -1 to 1)
LEAVES = 0.95        # what a step leaves of the running mean that stands for the usual reading
HELD = 3.0           # a reading weighs a third of the usual one at least, and three times as much at most


class Doubt:
    """The layer with its optimizer, and the usual reading's weight."""

    def __init__(self, width: int, device: torch.device):
        self.layer = torch.nn.Linear(width, 1, device=device)
        with torch.no_grad():
            self.layer.weight.zero_()
            self.layer.bias.fill_(math.log(STARTS_AT))
        self.opt = torch.optim.Adam(self.layer.parameters(), lr=RATE)
        self.usual: Optional[float] = None                                 # None: before the first step
        self.device = device
        self.forget()

    def forget(self) -> None:
        """A step's readings begin, or begin again."""
        self.opt.zero_grad(set_to_none=True)
        self.sums = torch.zeros(7, dtype=torch.float64, device=self.device)

    def weigh(self, rows: torch.Tensor, words: torch.Tensor, later: torch.Tensor, learned: torch.Tensor) -> torch.Tensor:
        """What the cross-entropy weighs at each of the readings `rows` [readings, width], whose `words` learn from `later`, both
        in the reader's view; `learned` is 1 where a reading is learned from and 0 elsewhere. Adds to the layer's gradient."""
        words, later = words.detach().float(), later.detach().float()
        told = self.layer(rows.detach().float())[:, 0]                     # the variance's logarithm
        missed = (later - words) ** 2
        (learned * (told + missed * torch.exp(-told)) / 2).sum().backward()
        with torch.no_grad():
            unsure = learned * (1.0 - words ** 2)
            weight = unsure * torch.exp(-told)
            held = learned * (weight / (self.usual or weight.sum() / learned.sum().clamp_min(1.0))).clamp(1.0 / HELD, HELD)
            self.sums += torch.stack([x.sum() for x in (learned, weight, held, held * unsure, held ** 2 * missed, unsure,
                                                        learned * missed)]).double()
        return held

    def weighed(self) -> float:
        """What the lessons of the readings since the last step weigh in all."""
        return float(to_host(self.sums[2]))

    def step(self) -> float:
        """The layer learns from the readings since the last step. Returns how many times their number would tell as much of a shift
        of all words, if each weighed the same."""
        readings, weight, _, told, noise, plain, plain_noise = to_host(self.sums).tolist()
        for p in self.layer.parameters():
            p.grad.div_(readings)
        self.opt.step()
        self.usual = weight / readings if self.usual is None else LEAVES * self.usual + (1.0 - LEAVES) * weight / readings
        self.forget()
        return told ** 2 / noise * plain_noise / plain ** 2

    def state(self) -> Dict:
        moments = self.opt.state_dict()["state"]
        return {"usual": self.usual, "layer": {k: to_host(v).clone() for k, v in self.layer.state_dict().items()},
                "moments": {i: {k: to_host(v).clone() for k, v in s.items()} for i, s in moments.items()}}

    def take_up(self, state: Dict) -> None:
        """Goes on from what `state` gave."""
        self.usual = state["usual"]
        self.layer.load_state_dict({k: to_device(v, self.device, pin=False) for k, v in state["layer"].items()})
        for p, moments in zip(self.layer.parameters(), state["moments"].values()):
            self.opt.state[p] = {k: v if k == "step" else to_device(v, self.device, pin=False) for k, v in moments.items()}
