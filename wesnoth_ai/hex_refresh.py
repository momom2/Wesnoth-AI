"""The hexes brought up to date before the heads of a turn-form network read them.

In a turn read as one sequence (wesnoth_ai/turn_form.py) a hex's row computes
its output once, when it enters, from the units as they stood then. The heads
that choose a target hex read that output at every later decision, where the
other form computes every hex anew. Here each hex in force first reads the rows
that entered with the decision at hand: the units, recruits and sightings as
they stand now, the global row, the hexes read again. One attention, added to
the hex's output; its last matrix is zero at the start, so the network begins
as the one without it. At a turn's first decision every row has just entered,
and nothing is added.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class Fresh(NamedTuple):
    """The rows that entered with each decision: `count` rows of `rows` from
    `start` on; none at a turn's first decision."""
    rows: torch.Tensor                  # [total, d], outputs of the trunk
    start: torch.Tensor                 # int64 [n]
    count: torch.Tensor                 # int64 [n]
    most: int                           # the largest count


class HexRefresh(nn.Module):
    def __init__(self, d_model: int, heads: int):
        super().__init__()
        self.heads = int(heads)
        self.norm = nn.LayerNorm(d_model)
        self.query, self.key, self.value, self.out = (nn.Linear(d_model, d_model) for _ in range(4))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, hexes: torch.Tensor, fresh: Fresh) -> torch.Tensor:
        """`hexes` [n, H, d], each decision's in force, brought up to date."""
        n, H, d = hexes.shape
        if fresh.most == 0 or H == 0:
            return hexes + 0.0 * self.out.bias.sum()                        # a gradient for every weight, zero
        nth = torch.arange(fresh.most, device=hexes.device)[None]
        ok = nth < fresh.count[:, None]                                     # [n, F]
        rows = fresh.rows.index_select(0, (fresh.start[:, None] + torch.where(ok, nth, 0)).view(-1))
        rows = self.norm(rows).view(n, fresh.most, d)

        def split(t):
            return t.view(n, -1, self.heads, d // self.heads).transpose(1, 2)
        # A decision without new rows reads its first one, and what it reads is not added.
        mask = torch.zeros(ok.shape, dtype=hexes.dtype, device=hexes.device).masked_fill(~(ok | (nth == 0)), float("-inf"))
        q, k, v = split(self.query(self.norm(hexes))), split(self.key(rows)), split(self.value(rows))
        read = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None].to(q.dtype))
        added = self.out(read.transpose(1, 2).reshape(n, H, d))
        return hexes + added * (fresh.count > 0)[:, None, None].to(added.dtype)
