"""What the heads of a turn-form network read of its hexes, and the hexes brought
up to date before they do.

In a turn read as one sequence (wesnoth_ai/turn_form.py) a hex's row computes
its output once, when it enters, from the units as they stood then. The heads
that choose a target hex read that output at every later decision, where the
other form computes every hex anew. With the refresh (`HexRefresh`) each hex in
force first reads the rows that entered with the decision at hand: the units,
recruits and sightings as they stand now, the global row, the hexes read again.
One attention, added to the hex's output:

    h' = h + W_o read + b_o,    read = sum over f of a(h, f) v_f, by head

W_o is zero at the start, so the network begins as the one without it. At a
turn's first decision every row has just entered, and nothing is added.

Nothing here is computed per decision and hex that can be computed per row. The
heads read a hex through two linear maps, the target's key K h' and the weapon
pointer's key P h'. So a hex row gives its K h, its P h and its query in the
attention once, when it enters (`reads_of`), and what a decision adds to the
scores needs no vector h' (`turn_scores`):

    q . K h' = q . K h + sum over f of a(h, f) (q K W_o) . v_f + q . K b_o
"""
from __future__ import annotations

import math
from typing import NamedTuple, Optional, Tuple

import torch
import torch.nn as nn


class HexRefresh(nn.Module):
    def __init__(self, d_model: int, heads: int):
        super().__init__()
        self.heads = int(heads)
        self.norm = nn.LayerNorm(d_model)
        self.query, self.key, self.value, self.out = (nn.Linear(d_model, d_model) for _ in range(4))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def by_head(self, t: torch.Tensor) -> torch.Tensor:
        """[n, rows, d] as [n, heads, rows, d / heads]."""
        n, rows, d = t.shape
        return t.view(n, rows, self.heads, d // self.heads).transpose(1, 2)


class TurnHexes(NamedTuple):
    """The hexes in force at each of n decisions, as the heads read them."""
    reads: torch.Tensor                 # [n, H, width], `reads_of` their rows
    fresh: Optional[torch.Tensor]       # [n, F, d], the rows that entered with each decision, padded; None without them
    count: Optional[torch.Tensor]       # int64 [n], how many they are; 0 at a turn's first decision


def reads_of(model, rows: torch.Tensor) -> torch.Tensor:
    """[R, width]: what the heads and the refresh read of the hex rows whose
    outputs are `rows` [R, d]."""
    parts = [model.target_k_proj(rows)]
    if model.weapon_k_proj is not None:
        parts.append(model.weapon_k_proj(rows))
    if model.hex_refresh is not None:
        parts.append(model.hex_refresh.query(model.hex_refresh.norm(rows)))
    return torch.cat(parts, dim=1)


def turn_scores(model, q: torch.Tensor, hexes: TurnHexes) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """(the target scores [n, A, H] of the actors' queries `q` [n, A, d], the
    weapon pointer's keys [n, H, R] or None)."""
    d, layer = model.d_model, model.hex_refresh
    n, H, width = hexes.reads.shape
    pointer = 0 if model.weapon_k_proj is None else model.weapon_target
    keys, weapon, ask = torch.split(hexes.reads, [d, pointer, width - d - pointer], dim=2)
    scores = torch.bmm(q, keys.transpose(1, 2))
    if layer is not None and hexes.fresh is not None:
        F = hexes.fresh.shape[1]
        rows = layer.norm(hexes.fresh)
        k, v = layer.by_head(layer.key(rows)), layer.by_head(layer.value(rows))                  # [n, heads, F, d / heads]
        nth = torch.arange(F, device=q.device)[None]
        some = (hexes.count > 0)[:, None, None]
        hidden = ~((nth < hexes.count[:, None]) | (nth == 0))          # a decision without new rows reads one, for nothing
        a = torch.matmul(layer.by_head(ask), k.transpose(2, 3)) / math.sqrt(k.shape[3])                # [n, heads, H, F]
        a = torch.softmax(a.masked_fill(hidden[:, None, None], float("-inf")), dim=-1, dtype=a.dtype)
        a = a.transpose(1, 2).reshape(n, H, -1) * some.to(a.dtype)                                     # [n, H, heads F]
        ahead = torch.matmul(q, model.target_k_proj.weight)                                            # q K
        m = torch.matmul(layer.by_head(torch.matmul(ahead, layer.out.weight)), v.transpose(2, 3))      # [n, heads, A, F]
        m = m.transpose(1, 2).reshape(n, q.shape[1], -1)
        scores = scores + torch.bmm(m, a.transpose(1, 2)) + (torch.matmul(ahead, layer.out.bias)[:, :, None]
                                                             * some.to(scores.dtype))
        if pointer:
            p = torch.matmul(layer.out.weight.t(), model.weapon_k_proj.weight.t())                     # W_o P, [d, R]
            u = torch.matmul(v, p.view(layer.heads, -1, pointer)).reshape(n, -1, pointer)              # [n, heads F, R]
            weapon = weapon + torch.bmm(a, u) + (torch.matmul(model.weapon_k_proj.weight, layer.out.bias)
                                                 * some.to(weapon.dtype))
    elif layer is not None:
        scores = scores + 0.0 * (layer.out.bias.sum() + ask.sum())     # no decision has new rows: zero gradients, not none
    return scores, weapon if pointer else None
