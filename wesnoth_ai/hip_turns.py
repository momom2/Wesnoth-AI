"""The attention of a side's turn read as one sequence, on the RX 6600: the
HIP varlen attention and its backward (wesnoth_ai/hip_kernels.py,
wesnoth_ai/hip_attention_grad.py) in which a row reads only the rows in force
at its birth (wesnoth_ai/turn_attention.py, which defines the pairs that
count and is the reference these kernels are checked against), with the
distance term (wesnoth_ai/attention_distance.py) or without it.

Three ways in:
- `hip_turn_attention`: whole turns, the queries and the keys the same rows,
  without a backward;
- `hip_turn_attention_trainable`: the same with the backward (q, k, v and
  the distance table);
- `hip_turn_attention_cached`: new rows against the keys and values kept from
  the turn's earlier decisions. A row's output depends on no later row, so a
  player that computes each decision's new rows this way gets what one
  forward over the whole turn gives them.

The kernels are wesnoth_ai/hip_scalar.py's, in modules of their own: the
forward and the backward, each with the term and without it, built when first
asked for. A device where one of them fails keeps the rest. A block is one
wave of 32 rows, and the host tells it what they read
(wesnoth_ai/turn_attention.py, `Blocks`): the kernels compute the pairs that
count and about 15 % more, for the lanes without a row and, in dkdv, for the
queries between those that read a key (tools/check_turn_kernels.py prints the
shares).

The distance table goes to these kernels as it is. They multiply it by
log2 e as they load it (their scores are in base 2), so no product of it is
kept between the layers that share it, and none can go stale.

Built with hiprtc and checked on first use per device, as hip_distance's
kernels are: the forward against SDPA under the mask, the kept rows' way
against the whole turns', and the backward against the closed-form float32
gradients, with the caller's autocast off and without autograd. A device
where a build or a check fails is reported once in the log and answered
False by `hip_turn_applies` and `hip_turn_backward_applies`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from wesnoth_ai.attention_distance import DISTANCE_ENTRIES, DistanceTerm, pair_entries
from wesnoth_ai.hip_distance import (
    _LOG2E, _SELF_TEST_REL, _SELF_TEST_TOL, _built, _Kernels, check_term, fixed_problem,
)
from wesnoth_ai.hip_kernels import HEAD_DIMS, _kernel_view, hip_varlen_applies, launch
from wesnoth_ai.hip_scalar import ROWS, scalar_source
from wesnoth_ai.host_copy import to_device
from wesnoth_ai.turn_attention import (
    NEVER, Blocks, TurnLives, life_codes, read_blocks, reading_blocks, reference_turn_attention, segment_masks,
    turn_blocks, visible,
)

# The entry points have the term's parameters in every module; without the
# term they are null and never read.
_FORWARD_INSTANCES = r'''
#define TURN_FWD_INSTANCE(D) \
extern "C" __global__ void __launch_bounds__(ROWS_VALUE) \
turn_attn_fwd_f16_d##D(const _Float16* q, const _Float16* k, const _Float16* v, _Float16* o, \
                       const int* blocks, const int* rows, int sq, int sk, int sv, int so, float scale_log2, \
                       const int* qpos, const int* kpos, const float* tab) \
{ attn_fwd<D, false, DIST_VALUE>(q, k, v, o, blocks, rows, sq, sk, sv, so, scale_log2, nullptr, 0, qpos, kpos, tab); } \
extern "C" __global__ void __launch_bounds__(ROWS_VALUE) \
turn_attn_fwd_lse_f16_d##D(const _Float16* q, const _Float16* k, const _Float16* v, _Float16* o, \
                           const int* blocks, const int* rows, int sq, int sk, int sv, int so, float scale_log2, \
                           float* lse, int ls, const int* pos, const float* tab) \
{ attn_fwd<D, true, DIST_VALUE>(q, k, v, o, blocks, rows, sq, sk, sv, so, scale_log2, lse, ls, pos, pos, tab); }
TURN_FWD_INSTANCE(32)
TURN_FWD_INSTANCE(64)
'''

_BACKWARD_INSTANCES = r'''
#define TURN_BWD_INSTANCE(D) \
extern "C" __global__ void __launch_bounds__(ROWS_VALUE) \
turn_attn_bwd_dq_f16_d##D(const _Float16* q, const _Float16* k, const _Float16* v, const _Float16* o, \
                          const _Float16* g, const float* lse, float* delta, _Float16* dq, const int* blocks, \
                          const int* rows, int sq, int sk, int sv, int so, int sg, int sdq, int ls, int lsd, \
                          float scale_log2, float scale, const int* pos, const float* tab, float* dtab, \
                          const int* listed, const int* before) \
{ attn_dq<D, DIST_VALUE>(q, k, v, o, g, lse, delta, dq, blocks, rows, sq, sk, sv, so, sg, sdq, ls, lsd, scale_log2, \
                         scale, pos, tab, dtab, listed, before); } \
extern "C" __global__ void __launch_bounds__(ROWS_VALUE) \
turn_attn_bwd_dkdv_f16_d##D(const _Float16* q, const _Float16* k, const _Float16* v, const _Float16* g, \
                            const float* lse, const float* delta, _Float16* dk, _Float16* dv, \
                            const int* blocks, const int* rows, int sq, int sk, int sv, int sg, int sdk, int sdv, \
                            int ls, int lsd, float scale_log2, float scale, const int* life, const int* pos, \
                            const float* tab, const int* listed, const int* before) \
{ attn_dkdv<D, DIST_VALUE>(q, k, v, g, lse, delta, dk, dv, blocks, rows, sq, sk, sv, sg, sdk, sdv, ls, lsd, \
                           scale_log2, scale, life, pos, tab, listed, before); }
TURN_BWD_INSTANCE(32)
TURN_BWD_INSTANCE(64)
'''


def _with_instances(instances: str, distance: bool) -> str:
    return scalar_source() + instances.replace("DIST_VALUE", "true" if distance else "false").replace("ROWS_VALUE", str(ROWS))


def _forward_source(distance: bool) -> str:
    return _with_instances(_FORWARD_INSTANCES, distance)


def _backward_source(distance: bool) -> str:
    return _with_instances(_BACKWARD_INSTANCES, distance)


SPARE = 32                              # the zeros after a list of rows, which the kernels read on into


class Told(NamedTuple):
    """A turn_attention.Blocks on the device."""
    table: torch.Tensor                 # int32 [blocks, 4]
    rows: torch.Tensor                  # int32


class TurnTables(NamedTuple):
    """The blocks of a batch of whole turns, for one head size."""
    forward: Told
    dq: Told                            # its table int32 [blocks, 5] (`query_groups`)
    dkdv: Told


class Listed(NamedTuple):
    """Rows of a batch of whole turns, in ascending order: the queries of the backward (int32)."""
    rows: torch.Tensor                  # [1 + n + SPARE]: how many, their numbers, then zeros
    before: torch.Tensor                # [n + 1]: how many of them come before each row, and before the end


def every_row(n: int, device: torch.device) -> Listed:
    before = torch.arange(n + 1, dtype=torch.int32, device=device)
    return Listed(F.pad(torch.cat([before[n:], before[:n]]), (0, SPARE)), before)


def these_rows(rows: torch.Tensor, n: int) -> Listed:
    """`rows` (int64, in ascending order) of a batch of n."""
    before = torch.searchsorted(rows, torch.arange(n + 1, device=rows.device), out_int32=True)
    return Listed(F.pad(torch.cat([before[n:], rows.to(torch.int32)]), (0, SPARE)), before)


def told(blocks: Sequence[Blocks], device: torch.device) -> List[Told]:
    """`blocks` on the device, in one copy."""
    parts = [x for b in blocks for x in (b.table.reshape(-1), b.rows)]
    flat = torch.split(to_device(torch.from_numpy(np.concatenate(parts)), device), [len(x) for x in parts])
    return [Told(table.view(-1, b.table.shape[1]), rows) for b, table, rows in zip(blocks, flat[::2], flat[1::2])]


def query_groups(table: np.ndarray) -> np.ndarray:
    """int32 [blocks, 5]: `turn_blocks`' blocks as the backward takes them, which says which of its group's listed rows a
    block has: the group's first row and its end, how many of its listed rows come before the block's, where the group's
    list of keys begins and its length."""
    start, n, at, keys = table.astype(np.int64).T
    opens = np.diff(at, prepend=-1) != 0                                # every group's list has a row: a row reads itself
    group, first = np.cumsum(opens) - 1, np.flatnonzero(opens)
    ends = (start + n)[np.append(first[1:], len(at)) - 1]
    begins = start[first][group]
    return np.stack([begins, ends[group], start - begins, at, keys], axis=1).astype(np.int32)


def tables_of(lives: TurnLives, d: int) -> TurnTables:
    """The kernels' blocks of `lives`' turns for heads of `d`, made when
    first asked for."""
    if d not in lives.kept:
        blocks = turn_blocks(lives.host, lives.cu_host, ROWS)
        groups = Blocks(query_groups(blocks.table), blocks.rows[:0])
        queries, back, keys = told([blocks, groups, read_blocks(lives.host, lives.cu_host, ROWS)], lives.codes.device)
        lives.kept[d] = TurnTables(queries, Told(back.table, queries.rows), keys)
    return lives.kept[d]


def blocks_of(blocks: Told, rows: torch.Tensor) -> Told:
    """`blocks` of whole turns cut down to the queries `rows` (in ascending order), a block for each: for a layer of
    which no other row is read."""
    rows = rows.to(torch.int32)
    of = blocks.table.index_select(0, torch.searchsorted(blocks.table[:, 0].contiguous(), rows, right=True) - 1)
    return Told(torch.stack([rows, torch.ones_like(rows), of[:, 2], of[:, 3]], dim=1), blocks.rows)


def kept_blocks(cu_q: Sequence[int], lists: Sequence[np.ndarray], d: int) -> Blocks:
    """The forward's blocks for heads of `d` of a player's new rows: turn b's
    are the rows `cu_q`[b] to `cu_q`[b + 1], and read the kept rows
    `lists`[b]."""
    return reading_blocks(cu_q[:-1], np.diff(cu_q), lists, ROWS)


class TurnForward(_Kernels):
    """The forward's module on one device, with the term (`distance`) or without."""

    def __init__(self, device: torch.device, distance: bool):
        self.distance = distance
        super().__init__(device, _forward_source(distance), "wesnoth_turn_fwd.hip",
                         {"plain": "turn_attn_fwd_f16", "lse": "turn_attn_fwd_lse_f16"})

    def launch(self, q, k, v, out, blocks: Told, places=None, tab=None, lse: Optional[torch.Tensor] = None,
               kplaces=None) -> None:
        """The attention of the rows of q in `blocks`. With `lse` (float32
        [heads, rows]), the variant that also writes each row's log-sum-exp.
        `places` and the raw table `tab` with the term, None without;
        `kplaces`: the keys', where they are other rows than the queries (no
        `lse` then)."""
        _total, heads, d = q.shape
        grid = (heads, blocks.table.shape[0], 1)
        args = [q, k, v, out, blocks.table, blocks.rows, q.stride(0), k.stride(0), v.stride(0), out.stride(0),
                _LOG2E / math.sqrt(d)]
        if lse is None:
            launch(self.hip, self.functions["plain"][d], grid, ROWS,
                   args + [places, places if kplaces is None else kplaces, tab], q.device)
        elif kplaces is not None:
            raise ValueError("the log-sum-exp is written for whole turns only")
        else:
            launch(self.hip, self.functions["lse"][d], grid, ROWS, args + [lse, lse.stride(0), places, tab], q.device)


class TurnBackward(_Kernels):
    """The backward's module on one device, with the term (`distance`) or without."""

    def __init__(self, device: torch.device, distance: bool):
        self.distance = distance
        super().__init__(device, _backward_source(distance), "wesnoth_turn_bwd.hip",
                         {"dq": "turn_attn_bwd_dq_f16", "dkdv": "turn_attn_bwd_dkdv_f16"})

    def launch(self, q, k, v, o, g, lse, delta, dq, dk, dv, tables: TurnTables, life, queries: Listed, places=None,
               tab=None) -> Optional[torch.Tensor]:
        """dq (writing delta and the table's gradient by block), then dk and
        dv, on torch's current stream: what the rows of `queries` give, g, dq
        and delta [heads, rows] with a row for each of them in their order.
        Returns the raw table's gradient, float32 [heads, DISTANCE_ENTRIES];
        None without the term."""
        _total, heads, d = q.shape
        scale = 1.0 / math.sqrt(d)
        ls, lsd = lse.stride(0), delta.stride(0)
        blocks, rows = tables.dq
        # The dq kernel's block b of head h writes row h * blocks + b.
        dtab = None if tab is None else torch.empty((heads, blocks.shape[0], DISTANCE_ENTRIES), dtype=torch.float32,
                                                    device=q.device)
        launch(self.hip, self.functions["dq"][d], (heads, blocks.shape[0], 1), ROWS,
               [q, k, v, o, g, lse, delta, dq, blocks, rows, q.stride(0), k.stride(0), v.stride(0), o.stride(0),
                g.stride(0), dq.stride(0), ls, lsd, _LOG2E * scale, scale, places, tab, dtab, *queries], q.device)
        blocks, rows = tables.dkdv
        launch(self.hip, self.functions["dkdv"][d], (heads, blocks.shape[0], 1), ROWS,
               [q, k, v, g, lse, delta, dk, dv, blocks, rows, q.stride(0), k.stride(0), v.stride(0), g.stride(0),
                dk.stride(0), dv.stride(0), ls, lsd, _LOG2E * scale, scale, life, places, tab, *queries], q.device)
        return None if dtab is None else dtab.sum(dim=1)


# By the term (without, with), then by device.
_forward: Dict[bool, Dict[int, Optional[TurnForward]]] = {False: {}, True: {}}
_backward: Dict[bool, Dict[int, Optional[TurnBackward]]] = {False: {}, True: {}}


def _forward_for(device: torch.device, distance: bool) -> Optional[TurnForward]:
    return _built(_forward[distance], device, lambda on: TurnForward(on, distance), _self_test_forward,
                  "hip turn attention forward" + " with the distance term" * distance)


def _backward_for(device: torch.device, distance: bool) -> Optional[TurnBackward]:
    return _built(_backward[distance], device, lambda on: TurnBackward(on, distance), _self_test_backward,
                  "hip turn attention backward" + " with the distance term" * distance)


# ---------------------------------------------------------------------
# The references and the self-tests
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class Turns:
    """Turns to compute: hip_distance.fixed_problem's tensors, the rows'
    births and deaths on the host, and their codes on the device."""
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    g: torch.Tensor
    places: torch.Tensor
    table: torch.Tensor
    cu_host: List[int]
    cu: torch.Tensor
    birth: np.ndarray
    death: np.ndarray
    lives: TurnLives


def turn_problem(births: Sequence[np.ndarray], deaths: Sequence[np.ndarray], heads: int, d: int,
                 device: torch.device, seed: int) -> Turns:
    """A problem on turns given by their rows' births and deaths."""
    (q, k, v), g, places, table, cu_host, cu = fixed_problem([len(b) for b in births], heads, d, device, seed)
    birth, death = np.concatenate(births), np.concatenate(deaths)
    codes = life_codes(birth, death)
    lives = TurnLives(to_device(torch.from_numpy(codes), device), codes, cu_host)
    return Turns(q, k, v, g, places, table, cu_host, cu, birth, death, lives)


# The self-tests' turns, as {decision: rows born there}. Of a tile of 16 keys
# or less: one row; 12 rows at decisions around 2^15 (a code's halves are
# unsigned), of which one brought no row; a whole tile, of two births and of
# one. Then one decision longer than a block of 64 rows; blocks of 32, 64 and
# 96 rows that span several births and end inside one; more than two blocks of
# 96, the last with fewer rows than threads, and a decision whose first row
# (103) is the last of its tile of 8 queries; and a turn whose first rows all
# die at once, so that whole tiles count for nothing, the first among them.
_TURNS = ({0: 1}, {0x7FFE: 5, 0x7FFF: 3, 0x8001: 4}, {0: 9, 1: 7}, {0: 16}, {0: 70}, {0: 40, 1: 30, 2: 50, 4: 10},
          {0: 103, 1: 37, 2: 37, 5: 20, 6: 2, 7: 1, 9: 10}, {0: 20, 1: 5, 2: 45})


def fixed_turns(d: int, device: torch.device, heads: int = 3, seed: int = 4) -> Turns:
    """The self-tests' problem on _TURNS: a third of the rows never die, and
    the others die at a decision after their birth or at the turn's end; the
    last turn's first rows all die at its second decision."""
    rng = np.random.default_rng(seed)
    births = [np.repeat(list(turn), list(turn.values())) for turn in _TURNS]
    deaths = [np.where(rng.random(len(b)) < 1 / 3, NEVER, rng.integers(b + 1, b.max() + 2)) for b in births]
    deaths[-1][births[-1] == 0] = 1
    return turn_problem(births, deaths, heads, d, device, seed)


def closed_form_gradients(q, k, v, g, cu_host: Sequence[int], life: torch.Tensor,
                          table: Optional[torch.Tensor] = None, places: Optional[torch.Tensor] = None
                          ) -> Dict[str, torch.Tensor]:
    """The attention of whole turns and its gradients for the upstream
    gradient g, in float32 by hip_attention_grad's formulas with the pairs
    that do not count left out of the softmax, segment by segment and without
    autograd: "out", "dq", "dk", "dv" [rows, heads, head_dim] and, with the
    distance term (`table` and `places`), "dtable" [heads,
    DISTANCE_ENTRIES]. Any autocast is off here."""
    outs = {name: [] for name in ("out", "dq", "dk", "dv")}
    dtable = None if table is None else torch.zeros(table.shape, dtype=torch.float32, device=table.device)
    s = 1.0 / math.sqrt(q.shape[-1])
    with torch.autocast(q.device.type, enabled=False):
        for lo, hi in zip(cu_host[:-1], cu_host[1:]):
            qs, ks, vs, gs = (t[lo:hi].float().transpose(0, 1) for t in (q, k, v, g))     # [heads, n, d]
            scores = s * qs @ ks.transpose(1, 2)
            if table is not None:
                entries = pair_entries(places[lo:hi])                                    # [n, n]
                scores = scores + table.float()[:, entries]
            p = torch.softmax(scores.masked_fill(~visible(life[lo:hi], life[lo:hi]), float("-inf")), dim=-1)
            o = p @ vs
            ds = p * (gs @ vs.transpose(1, 2) - (gs * o).sum(-1, keepdim=True))
            if table is not None:
                dtable.index_add_(1, entries.reshape(-1), ds.reshape(ds.shape[0], -1))
            for name, t in (("out", o), ("dq", s * ds @ ks), ("dk", s * ds.transpose(1, 2) @ qs),
                            ("dv", p.transpose(1, 2) @ gs)):
                outs[name].append(t.transpose(0, 1))
    grads = {name: torch.cat(ts) for name, ts in outs.items()}
    return grads if dtable is None else {**grads, "dtable": dtable}


def decision_by_decision(kern: TurnForward, turns: Turns) -> torch.Tensor:
    """The turns' attention as a player computes it: at each decision the
    rows born there, against the keys and values kept so far that are in
    force. Each turn keeps its rows in a stretch of its own, the last turn's
    first, with rows between two stretches that belong to neither: those hold
    not-a-number, as do the places of the rows still to come."""
    device = turns.q.device
    _total, heads, d = turns.q.shape
    spans = list(zip(turns.cu_host[:-1], turns.cu_host[1:]))
    starts, room = [0] * len(spans), 3
    for s in reversed(range(len(spans))):
        starts[s] = room
        room += spans[s][1] - spans[s][0] + 3
    kept = torch.full((room, 2, heads, d), float("nan"), dtype=torch.float16, device=device)
    kept_places = torch.zeros(room, dtype=torch.int32, device=device)
    tab = turns.table if kern.distance else None
    out = torch.full(turns.q.shape, float("nan"), dtype=torch.float16, device=device)
    for now in np.unique(turns.birth):
        fresh, lists = [], []
        for start, (lo, hi) in zip(starts, spans):
            birth, death = turns.birth[lo:hi], turns.death[lo:hi]
            n = int(np.searchsorted(birth, now, side="right"))                      # the turn's rows so far
            here, there = slice(start, start + n), slice(lo, lo + n)
            kept[here, 0], kept[here, 1] = turns.k[there], turns.v[there]
            kept_places[here] = turns.places[there]
            fresh.append(lo + np.flatnonzero(birth == now))
            lists.append(start + np.flatnonzero((birth <= now) & (now < death)))
        rows = to_device(torch.from_numpy(np.concatenate(fresh)), device)
        got = torch.empty((len(rows), heads, d), dtype=torch.float16, device=device)
        k, v = kept.unbind(1)
        places, kplaces = (turns.places[rows], kept_places) if kern.distance else (None, None)
        blocks, = told([kept_blocks(np.cumsum([0] + [len(f) for f in fresh]), lists, d)], device)
        kern.launch(turns.q[rows], k, v, got, blocks, places, tab, kplaces=kplaces)
        out[rows] = got
    return out


def forward_errors(kern: TurnForward, t: Turns) -> Dict[str, float]:
    """The largest absolute errors: of the whole turns' attention against
    SDPA under the mask in float32, and of the turns computed decision by
    decision against the whole turns'."""
    device = t.q.device
    with torch.no_grad(), torch.autocast(device.type, enabled=False):
        places, tab = (t.places, t.table) if kern.distance else (None, None)
        out = torch.empty(t.q.shape, dtype=torch.float16, device=device)
        kern.launch(t.q, t.k, t.v, out, tables_of(t.lives, t.q.shape[-1]).forward, places, tab)
        masks = segment_masks(t.lives.codes, t.cu_host, torch.float32,
                              DistanceTerm(tab, places) if kern.distance else None)
        want = reference_turn_attention(t.q.float(), t.k.float(), t.v.float(), t.cu_host, masks)
        again = decision_by_decision(kern, t)
        return {"whole turns": (out.float() - want).abs().max().item(),
                "decision by decision": (again.float() - out.float()).abs().max().item()}


def backward_errors(fwd: TurnForward, bwd: TurnBackward, t: Turns) -> Dict[str, float]:
    """The forward with its log-sum-exp and each gradient against the
    closed-form float32 reference: the largest error over the reference's
    largest magnitude. The gradients of every row, and of some alone, none of
    them in the first turn."""
    device, n = t.q.device, len(t.q)
    some = np.flatnonzero((np.arange(n) >= t.cu_host[1]) & (np.random.default_rng(n).random(n) < 0.4))
    before = torch.from_numpy(np.searchsorted(some, np.arange(n + 1)).astype(np.int32))
    rows = F.pad(torch.from_numpy(np.append(len(some), some).astype(np.int32)), (0, SPARE))
    with torch.no_grad(), torch.autocast(device.type, enabled=False):
        q, k, v = (_kernel_view(x) for x in (t.q, t.k, t.v))
        places, tab = (t.places, t.table) if bwd.distance else (None, None)
        out = torch.empty(q.shape, dtype=q.dtype, device=device)
        lse = torch.empty((q.shape[1], q.shape[0]), dtype=torch.float32, device=device)
        tables, life = tables_of(t.lives, q.shape[-1]), t.lives.codes
        fwd.launch(q, k, v, out, tables.forward, places, tab, lse=lse)
        errors = {}
        for of, at, listed in (("", np.arange(n), every_row(n, device)),
                               (" of some rows", some, Listed(to_device(rows, device), to_device(before, device)))):
            at = to_device(torch.from_numpy(at), device)
            packed = torch.full_like(t.g, float("nan"))                     # past the listed rows' gradients nothing is held
            packed[:len(at)] = t.g[at]
            dq, dk, dv = (torch.empty(q.shape, dtype=torch.float16, device=device) for _ in range(3))
            dtable = bwd.launch(q, k, v, out, packed, lse, torch.empty_like(lse), dq, dk, dv, tables, life, listed,
                                places, tab)
            want = closed_form_gradients(q, k, v, torch.zeros_like(t.g).index_copy(0, at, t.g[at]), t.cu_host, life, tab, places)
            got = {"out": out, "dq": dq[:len(at)], "dk": dk, "dv": dv, "dtable": dtable}
            want["dq"] = want["dq"][at]
            errors.update({name + of: ((got[name].float() - w).abs().max() / w.abs().max()).item() for name, w in want.items()})
        return errors


def _require(errors: Dict[str, float], bound: float, d: int) -> None:
    if not all(e <= bound for e in errors.values()):              # a not-a-number is above any bound
        raise RuntimeError(f"self-test at head_dim {d}: errors {errors} above {bound}")


def _self_test_forward(kern: TurnForward, device: torch.device) -> None:
    for d in HEAD_DIMS:
        _require(forward_errors(kern, fixed_turns(d, device)), _SELF_TEST_TOL, d)


def _self_test_backward(kern: TurnBackward, device: torch.device) -> None:
    fwd = _forward_for(device, kern.distance)
    if fwd is None:
        raise RuntimeError("the turns' forward is not served")
    for d in HEAD_DIMS:
        _require(backward_errors(fwd, kern, fixed_turns(d, device)), _SELF_TEST_REL, d)


# ---------------------------------------------------------------------
# The entry points
# ---------------------------------------------------------------------

def hip_turn_applies(device: torch.device, dtype: torch.dtype, head_dim: Optional[int] = None,
                     distance: bool = False) -> bool:
    """Whether `hip_turn_attention` and `hip_turn_attention_cached` serve this
    call, with the distance term or without: the plain kernel does
    (hip_kernels.hip_varlen_applies: a ROCm build, a GPU, fp16, an
    instantiated head size), and the turns' is built and self-tested on the
    device (built here on first ask)."""
    return hip_varlen_applies(device, dtype, head_dim) and _forward_for(device, bool(distance)) is not None


def hip_turn_backward_applies(device: torch.device, dtype: torch.dtype, head_dim: Optional[int] = None,
                              distance: bool = False) -> bool:
    """Whether `hip_turn_attention_trainable` serves this call: the forward
    does, and the backward is built and self-tested on the device."""
    return (hip_turn_applies(device, dtype, head_dim, distance)
            and _backward_for(device, bool(distance)) is not None)


def _check_rows(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    """The kernels read raw pointers: refuse what they would misread. The
    queries and the keys may be different rows, of the same heads."""
    if not (q.dtype == k.dtype == v.dtype == torch.float16):
        raise TypeError(f"the turns' attention takes fp16 q, k, v, not {q.dtype}, {k.dtype}, {v.dtype}")
    if q.dim() != 3 or k.shape != v.shape or k.shape[1:] != q.shape[1:]:
        raise ValueError(f"q, k, v are [rows, heads, head_dim] of the same heads: {tuple(q.shape)}, {tuple(k.shape)}, "
                         f"{tuple(v.shape)}")
    if q.shape[-1] not in HEAD_DIMS:
        raise ValueError(f"head_dim {q.shape[-1]} is not one the source instantiates {HEAD_DIMS}")
    if not (q.device == k.device == v.device):
        raise ValueError("q, k, v must be on one device")


def _check_whole(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lives: TurnLives) -> None:
    """`_check_rows` for whole turns, whose rows `lives` counts; the rows past
    the last turn's end are nobody's."""
    _check_rows(q, k, v)
    codes, n = lives.codes, lives.cu_host[-1]
    if q.shape != k.shape:
        raise ValueError(f"the queries and the keys of whole turns are the same rows: {tuple(q.shape)}, {tuple(k.shape)}")
    if codes.dtype != torch.int32 or codes.device != q.device or not codes.numel() == len(lives.host) == n <= q.shape[0]:
        raise ValueError(f"the rows' lives are int32, one a row: {codes.dtype} {codes.numel()} on {codes.device} and "
                         f"{len(lives.host)} on the host, for {n} of {q.shape[0]} rows on {q.device}")


def _term(table: Optional[torch.Tensor], places: Optional[torch.Tensor], rows: torch.Tensor
          ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """(places, raw table) of `rows` as the kernels read them: int32 [total]
    and float32 [heads, DISTANCE_ENTRIES], contiguous; (None, None) without
    the term."""
    if table is None:
        return None, None
    check_term(table, places, rows)
    return places.contiguous(), table.detach().float().contiguous()


def _no_backward(what: str, *tensors: Optional[torch.Tensor]) -> None:
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors):
        raise RuntimeError(f"{what} has no backward")


def hip_turn_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lives: TurnLives,
                       distance: Optional[DistanceTerm] = None, queries: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The attention of whole turns, whose rows' `lives` say which row reads
    which: fp16 q, k, v [rows, heads, head_dim] as
    `hip_kernels.hip_varlen_attention` takes them, with the distance term if
    one is given. The output's rows past the last turn's end are left
    unwritten, and with `queries` (`blocks_of`) every row but these. No
    backward. The caller has checked `hip_turn_applies`."""
    table, places = (None, None) if distance is None else (distance.table, distance.places)
    _no_backward("hip_turn_attention", q, k, v, table)
    _check_whole(q, k, v, lives)
    places, tab = _term(table, places, q)
    q, k, v = (_kernel_view(t) for t in (q, k, v))
    out, blocks = torch.empty(q.shape, dtype=q.dtype, device=q.device), tables_of(lives, q.shape[-1]).forward
    _forward_for(q.device, tab is not None).launch(q, k, v, out, blocks if queries is None else blocks_of(blocks, queries),
                                                   places, tab)
    return out


def hip_turn_attention_cached(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, blocks: Told,
                              table: Optional[torch.Tensor] = None, qpos: Optional[torch.Tensor] = None,
                              kpos: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The attention of new rows q [Q, heads, head_dim] over kept keys and
    values k, v [K, heads, head_dim]: fp16 [Q, heads, head_dim], contiguous.
    No backward.

    `blocks` (`kept_blocks`, `told` to the device) gives each new row to one
    block and each block the kept rows it reads, the new rows' own among
    them; no other kept row is read. A block without a row to read gives
    not-a-number, as a softmax over nothing does. With `table` (the raw
    distance table [heads, DISTANCE_ENTRIES]), `qpos` [Q] and `kpos` [K] are
    the rows' places. The caller has checked `hip_turn_applies`."""
    _no_backward("hip_turn_attention_cached", q, k, v, table)
    _check_rows(q, k, v)
    if blocks.table.dtype != torch.int32 or blocks.rows.dtype != torch.int32 or not (
            blocks.table.device == blocks.rows.device == q.device):
        raise ValueError(f"the blocks are int32 on the rows' device: {blocks.table.dtype}, {blocks.rows.dtype} on "
                         f"{blocks.table.device}, {blocks.rows.device} for rows on {q.device}")
    if (table is None) != (qpos is None) or (table is None) != (kpos is None):
        raise ValueError("the distance term takes the table and both rows' places")
    places, tab = _term(table, qpos, q)
    kplaces, _ = _term(table, kpos, k)
    q, k, v = (_kernel_view(t) for t in (q, k, v))
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    if q.shape[0]:                                                # a launch of no block is refused
        _forward_for(q.device, tab is not None).launch(q, k, v, out, blocks, places, tab, kplaces=kplaces)
    return out


class _HipTurnAttention(torch.autograd.Function):
    """The attention of whole turns and its backward: differentiable in q, k,
    v and the distance table (None without the term). `places` as the kernels
    read them; `kernels`: the device's forward and backward."""

    @staticmethod
    def forward(ctx, q, k, v, table, lives: TurnLives, places, kernels):
        fwd, bwd = kernels
        qk, kk, vk = (_kernel_view(t) for t in (q, k, v))
        total, heads, d = qk.shape
        out = torch.empty(qk.shape, dtype=qk.dtype, device=qk.device)
        lse = torch.empty((heads, total), dtype=torch.float32, device=qk.device)
        tab = None if table is None else table.float().contiguous()
        fwd.launch(qk, kk, vk, out, tables_of(lives, d).forward, places, tab, lse=lse)
        ctx.save_for_backward(qk, kk, vk, out, lse, places, tab)
        ctx.lives, ctx.bwd = lives, bwd
        ctx.table_dtype = None if table is None else table.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, k, v, out, lse, places, tab = ctx.saved_tensors
        g = _kernel_view(grad.to(torch.float16))
        alloc = torch.empty if ctx.lives.cu_host[-1] >= q.shape[0] else torch.zeros
        dq, dk, dv = (alloc(q.shape, dtype=torch.float16, device=q.device) for _ in range(3))
        dtable = ctx.bwd.launch(q, k, v, out, g, lse, torch.empty_like(lse), dq, dk, dv,
                                tables_of(ctx.lives, q.shape[-1]), ctx.lives.codes,
                                every_row(ctx.lives.cu_host[-1], q.device), places, tab)
        return dq, dk, dv, None if dtable is None else dtable.to(ctx.table_dtype), None, None, None


def hip_turn_attention_trainable(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lives: TurnLives,
                                 distance: Optional[DistanceTerm] = None) -> torch.Tensor:
    """`hip_turn_attention` (the same forward arithmetic) with a backward:
    differentiable in q, k, v and the distance table. The caller has checked
    `hip_turn_backward_applies`."""
    _check_whole(q, k, v, lives)
    table, places = (None, None) if distance is None else (distance.table, distance.places)
    places, _ = _term(table, places, q)
    kernels = tuple(f(q.device, distance is not None) for f in (_forward_for, _backward_for))
    return _HipTurnAttention.apply(q, k, v, table, lives, places, kernels)
