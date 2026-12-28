"""The attention of a side's turn read as one sequence: which row sees which
(docs/turn_sequence_prereg_20261228.md).

A segment of the packed layout is one turn of one side. Its rows come in the
order of the decisions at which they entered: the whole board at the turn's
first decision, then at each later decision the rows that are new, among them
the ones that take the place of an older row (a hex whose features changed, a
unit's new state). So every row has a birth, the decision it entered at, and
a death, the decision at which another row took its place or it left the
board (`NEVER` for one still in force at the turn's end).

A row born at decision t computes its output once, at t, from the rows in
force at t:

    the pair (query i, key j) counts  <=>  birth_j <= birth_i < death_j

So no decision reads a row that is out of date, and no row's output depends
on what comes after it: a player that keeps the keys and values of the rows
already read computes, at each decision, the new rows alone, and gets what one
forward over the whole turn gets. That is a decoder's causal attention, with
rows that can also leave.

A row's two numbers travel as one int32, the birth in the low 16 bits and the
death in the high 16. The kernels of the RX 6600 read that code
(wesnoth_ai/hip_turns.py) and are checked against the functions here.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from wesnoth_ai.attention_distance import DistanceTerm, segment_bias

NEVER = 0xFFFF             # the death of a row still in force at the turn's end


def life_codes(birth: np.ndarray, death: np.ndarray) -> np.ndarray:
    """int32 [n]: the rows' codes from their births and deaths (0 <= birth <
    death <= NEVER)."""
    birth = np.asarray(birth, dtype=np.int64)
    death = np.asarray(death, dtype=np.int64)
    if birth.size and not (birth.min() >= 0 and death.max() <= NEVER and (birth < death).all()):
        raise ValueError("a row is born at 0 or later and dies after its birth, at NEVER or before")
    return (birth | (death << 16)).astype(np.uint32).view(np.int32)


def births(life: torch.Tensor) -> torch.Tensor:
    """int64: the rows' births."""
    return life.to(torch.int64) & 0xFFFF


def deaths(life: torch.Tensor) -> torch.Tensor:
    """int64: the rows' deaths."""
    return (life.to(torch.int64) >> 16) & 0xFFFF


def visible(query_life: torch.Tensor, key_life: torch.Tensor) -> torch.Tensor:
    """bool [queries, keys]: the pairs that count."""
    t = births(query_life)[:, None]
    return (births(key_life)[None, :] <= t) & (t < deaths(key_life)[None, :])


def segment_masks(life: torch.Tensor, cu_host: Sequence[int], dtype: torch.dtype,
                  distance: Optional[DistanceTerm] = None) -> List[torch.Tensor]:
    """Each non-empty segment's float mask for F.scaled_dot_product_attention:
    [heads, n, n] with the distance term, [1, n, n] without; the term's number
    (0) where the pair counts and minus infinity where it does not."""
    biases = None if distance is None else distance.segment_biases(cu_host, dtype)
    masks = []
    for lo, hi in zip(cu_host[:-1], cu_host[1:]):
        if hi <= lo:
            continue
        ok = visible(life[lo:hi], life[lo:hi])[None]
        base = biases[len(masks)] if biases is not None else torch.zeros(ok.shape, dtype=dtype, device=life.device)
        masks.append(base.masked_fill(~ok, float("-inf")))
    return masks


def reference_cached_attention(q: torch.Tensor, cu_q: torch.Tensor, max_q: int, qlife: torch.Tensor, k: torch.Tensor,
                               v: torch.Tensor, kstart: torch.Tensor, kcount: torch.Tensor, klife: torch.Tensor,
                               table: Optional[torch.Tensor] = None, qpos: Optional[torch.Tensor] = None,
                               kpos: Optional[torch.Tensor] = None) -> torch.Tensor:
    """`hip_turns.hip_turn_attention_cached` by F.scaled_dot_product_attention,
    segment by segment: the attention [Q, heads, head_dim] of new rows over
    kept keys and values, segment b's being `kcount`[b] rows from row
    `kstart`[b] on."""
    outs = [q.new_zeros((0, *q.shape[1:]))]
    ends = cu_q.tolist()
    for lo, hi, at, n in zip(ends[:-1], ends[1:], kstart.tolist(), kcount.tolist()):
        mask = torch.zeros((1, hi - lo, n), dtype=q.dtype, device=q.device)
        if table is not None:
            mask = segment_bias(table, torch.cat([qpos[lo:hi], kpos[at:at + n]]))[:, :hi - lo, hi - lo:].to(q.dtype)
        mask = mask.masked_fill(~visible(qlife[lo:hi], klife[at:at + n]), float("-inf"))
        qs, ks, vs = (t.transpose(0, 1)[None] for t in (q[lo:hi], k[at:at + n], v[at:at + n]))
        outs.append(F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask[None])[0].transpose(0, 1))
    return torch.cat(outs)


def reference_turn_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_host: Sequence[int],
                             masks: Sequence[torch.Tensor]) -> torch.Tensor:
    """The attention [total, heads, head_dim] by F.scaled_dot_product_attention,
    segment by segment under `segment_masks`, in the operands' dtype."""
    outs = []
    segments = [(lo, hi) for lo, hi in zip(cu_host[:-1], cu_host[1:]) if hi > lo]
    for (lo, hi), mask in zip(segments, masks, strict=True):
        qs, ks, vs = (t[lo:hi].transpose(0, 1)[None] for t in (q, k, v))              # [1, heads, n, d]
        outs.append(F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask[None].to(qs.dtype))[0].transpose(0, 1))
    return torch.cat(outs) if outs else q.new_zeros(q.shape)
