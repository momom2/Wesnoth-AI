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
death in the high 16.

The kernels of the RX 6600 (wesnoth_ai/hip_turns.py) compute the attention in
blocks of a few rows, and are told each block's rows by the tables made here,
so that they read little of what does not count: of a turn's pairs only a
fifth do, most of the others being with rows already replaced. In the forward
the queries of a block were born together and read one list of rows, those in
force there (`reading_blocks`, `turn_blocks`). In the gradient of the keys a
block holds keys with like lives, and the stretch of the queries that read one
of them (`read_blocks`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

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


@dataclass
class TurnLives:
    """The lives of a batch of whole turns, whose rows come in the order of
    their births within each (`cu_host`: the turns' offsets)."""
    codes: torch.Tensor                                     # int32 [total] (`life_codes`), on the compute device
    host: np.ndarray                                        # the same on the host
    cu_host: List[int]
    kept: Dict[int, object] = field(default_factory=dict)   # what the kernels made of them, by head size


@dataclass(frozen=True)
class Blocks:
    """A batch's blocks, as a kernel is told them (both int32)."""
    table: np.ndarray                                       # [blocks, 4]
    rows: np.ndarray                                        # the row numbers of the blocks' lists


def _counted(n: np.ndarray) -> np.ndarray:
    """0 .. n[0] - 1, 0 .. n[1] - 1, ..., in one array."""
    ends = np.cumsum(n)
    return np.arange(ends[-1] if len(n) else 0) - np.repeat(ends - n, n)


def reading_blocks(first: np.ndarray, count: np.ndarray, lists: Sequence[np.ndarray], size: int) -> Blocks:
    """Blocks of at most `size` queries, for groups that read alike: group
    i's queries are the `count`[i] rows from row `first`[i] on, and they read
    the rows `lists`[i]. A block's four numbers: its first query row, its
    queries, where its list begins in `rows`, and the list's length."""
    first, count = np.asarray(first, dtype=np.int64), np.asarray(count, dtype=np.int64)
    lengths = np.array([len(x) for x in lists], dtype=np.int64)
    blocks = -(-count // size)
    group, nth = np.repeat(np.arange(len(count)), blocks), _counted(blocks)
    table = np.stack([first[group] + nth * size, np.minimum(count[group] - nth * size, size),
                      (np.cumsum(lengths) - lengths)[group], lengths[group]], axis=1)
    rows = np.concatenate(lists) if len(lists) else np.zeros(0)
    return Blocks(table.astype(np.int32), rows.astype(np.int32))


def _halves(life: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    codes = life.astype(np.int64)
    return codes & 0xFFFF, (codes >> 16) & 0xFFFF


def _turns(cu_host: Sequence[int]) -> List[Tuple[int, int]]:
    return [(lo, hi) for lo, hi in zip(cu_host[:-1], cu_host[1:]) if hi > lo]


def turn_blocks(life: np.ndarray, cu_host: Sequence[int], size: int) -> Blocks:
    """`reading_blocks` of whole turns: the rows born at one decision read
    the rows in force there."""
    birth, death = _halves(life)
    first, count, lists = [], [], []
    for lo, hi in _turns(cu_host):
        b, d = birth[lo:hi], death[lo:hi]
        if (np.diff(b) < 0).any():
            raise ValueError("a turn's rows come in the order of their births")
        at = np.flatnonzero(np.diff(b, prepend=-1))         # the first row of each decision that brought one
        now = b[at][:, None]
        seen = (b[None] <= now) & (now < d[None])
        lists += np.split(np.nonzero(seen)[1] + lo, np.cumsum(seen.sum(1))[:-1])
        first.append(lo + at)
        count.append(np.diff(at, append=hi - lo))
    return reading_blocks(np.concatenate(first), np.concatenate(count), lists, size)


def read_blocks(life: np.ndarray, cu_host: Sequence[int], size: int) -> Blocks:
    """Blocks of at most `size` keys of whole turns, and the queries that
    read them. A block's four numbers: where its keys begin in `rows`, how
    many they are, and the first and the end of the stretch of rows that
    holds every query of one of them. The keys are taken in the order of
    their births, and of their deaths upwards at one decision and downwards
    at the next: a block that spans the two then holds rows that die about
    together, so its stretch holds few queries that read none of them."""
    birth, death = _halves(life)
    table, rows = [], []
    done = 0
    for lo, hi in _turns(cu_host):
        b, d = birth[lo:hi], death[lo:hi]
        order = np.lexsort((np.where(b % 2 == 0, d, -d), b))
        at = np.arange(0, hi - lo, size)
        first = np.searchsorted(b, b[order[at]])
        end = np.searchsorted(b, np.maximum.reduceat(d[order], at))
        table.append(np.stack([done + at, np.minimum(size, hi - lo - at), lo + first, lo + end], axis=1))
        rows.append(lo + order)
        done += hi - lo
    return Blocks(np.concatenate(table).astype(np.int32), np.concatenate(rows).astype(np.int32))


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


def reference_cached_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_q: Sequence[int],
                               lists: Sequence[np.ndarray], table: Optional[torch.Tensor] = None,
                               qpos: Optional[torch.Tensor] = None, kpos: Optional[torch.Tensor] = None) -> torch.Tensor:
    """`hip_turns.hip_turn_attention_cached` by F.scaled_dot_product_attention,
    turn by turn: the attention [Q, heads, head_dim] of new rows, turn b's from
    `cu_q`[b] to `cu_q`[b + 1], over the kept rows `lists`[b] of k and v."""
    outs = [q.new_zeros((0, *q.shape[1:]))]
    for lo, hi, rows in zip(cu_q[:-1], cu_q[1:], lists):
        at = torch.from_numpy(np.asarray(rows, dtype=np.int64)).to(q.device)
        mask = None
        if table is not None:
            mask = segment_bias(table, torch.cat([qpos[lo:hi], kpos[at]]))[None, :, :hi - lo, hi - lo:].to(q.dtype)
        qs, ks, vs = (t.transpose(0, 1)[None] for t in (q[lo:hi], k[at], v[at]))
        outs.append(F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask)[0].transpose(0, 1))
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
