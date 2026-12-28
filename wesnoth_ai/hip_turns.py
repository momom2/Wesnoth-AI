"""The attention of a side's turn read as one sequence, on the RX 6600: the
HIP varlen attention and its backward (wesnoth_ai/hip_kernels.py,
wesnoth_ai/hip_attention_grad.py) in which a row reads only the rows in force
at its birth (wesnoth_ai/turn_attention.py, which defines the pairs that
count and is the reference these kernels are checked against), with the
distance term (wesnoth_ai/attention_distance.py) or without it.

Three ways in:
- `hip_turn_attention`: whole segments, the queries and the keys the same
  rows, without a backward;
- `hip_turn_attention_trainable`: the same with the backward (q, k, v and
  the distance table);
- `hip_turn_attention_cached`: new rows against the keys and values kept from
  the turn's earlier decisions. A row's output depends on no later row, so a
  player that computes each decision's new rows this way gets what one
  forward over the whole turn gives them.

The kernels are the two modules' templates instantiated with their LIFE flag
at the tiling the others have, in modules of their own: the forward and the
backward, each with the term and without it, built when first asked for. A
device where one of them fails keeps the rest. A pair that does not count has
the score minus infinity, so the probability 0, and adds nothing to any
gradient. Rows are ordered by birth within a segment, and the kernels do not
read the tiles that hold nothing for a block of rows (in the forward and dq,
the keys born after its last row; in dkdv, the queries born before its first
key). In a turn shaped like the games' that leaves out a bit over a third of
the pairs; the tiles of rows already dead, which hold most of the other pairs
that do not count, are read (tools/check_turn_kernels.py prints both shares).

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
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.autograd.function import once_differentiable

from wesnoth_ai.attention_distance import DISTANCE_ENTRIES, DistanceTerm, pair_entries
from wesnoth_ai.hip_attention_grad import _DQ_QPT, _KV_KPT
from wesnoth_ai.hip_distance import (
    _LOG2E, _SELF_TEST_REL, _SELF_TEST_TOL, _built, _Kernels, _offsets, check_term, fixed_problem, tiled_backward,
    tiled_forward,
)
from wesnoth_ai.hip_kernels import (
    _NT, _QPT, HEAD_DIMS, _check_attention_args, _kernel_view, hip_varlen_applies, launch,
)
from wesnoth_ai.host_copy import to_device
from wesnoth_ai.turn_attention import NEVER, life_codes, reference_turn_attention, segment_masks, visible

# The entry points have the term's parameters in every module; without the
# term they are null and never read.
_FORWARD_INSTANCES = r'''
#define TURN_FWD_INSTANCE(D, QPT) \
extern "C" __global__ void __launch_bounds__(NT_VALUE) \
turn_attn_fwd_f16_d##D(const _Float16* q, const _Float16* k, const _Float16* v, _Float16* o, \
                       const int* cu, int sq, int sk, int sv, int so, float scale_log2, \
                       const int* kstart, const int* kcount, const int* qlife, const int* klife, \
                       const int* qpos, const int* kpos, const float* tab) \
{ attn_fwd<NT_VALUE, QPT, BK_VALUE, D, false, false, DIST_VALUE, true>( \
      q, k, v, o, cu, sq, sk, sv, so, scale_log2, nullptr, 0, nullptr, qpos, tab, \
      kstart, kcount, qlife, klife, kpos); } \
extern "C" __global__ void __launch_bounds__(NT_VALUE) \
turn_attn_fwd_lse_f16_d##D(const _Float16* q, const _Float16* k, const _Float16* v, _Float16* o, \
                           const int* cu, int sq, int sk, int sv, int so, float scale_log2, \
                           float* lse, int ls, const int* life, const int* pos, const float* tab) \
{ attn_fwd<NT_VALUE, QPT, BK_VALUE, D, true, false, DIST_VALUE, true>( \
      q, k, v, o, cu, sq, sk, sv, so, scale_log2, lse, ls, nullptr, pos, tab, \
      nullptr, nullptr, life, life, pos); }
TURN_FWD_INSTANCE(32, QPT32_VALUE)
TURN_FWD_INSTANCE(64, QPT64_VALUE)
'''

_BACKWARD_INSTANCES = r'''
#define TURN_BWD_INSTANCE(D, QPT, KPT, BQ) \
extern "C" __global__ void __launch_bounds__(NT_VALUE) \
turn_attn_bwd_dq_f16_d##D(const _Float16* q, const _Float16* k, const _Float16* v, const _Float16* o, \
                          const _Float16* g, const float* lse, float* delta, _Float16* dq, const int* cu, \
                          int sq, int sk, int sv, int so, int sg, int sdq, int ls, float scale_log2, \
                          float scale, const int* life, const int* pos, const float* tab, float* dtab) \
{ attn_bwd_dq<NT_VALUE, QPT, BK_VALUE, D, DIST_VALUE, true>( \
      q, k, v, o, g, lse, delta, dq, cu, sq, sk, sv, so, sg, sdq, ls, scale_log2, scale, pos, tab, dtab, life); } \
extern "C" __global__ void __launch_bounds__(NT_VALUE) \
turn_attn_bwd_dkdv_f16_d##D(const _Float16* q, const _Float16* k, const _Float16* v, const _Float16* g, \
                            const float* lse, const float* delta, _Float16* dk, _Float16* dv, \
                            const int* cu, int sq, int sk, int sv, int sg, int sdk, int sdv, int ls, \
                            float scale_log2, float scale, const int* life, const int* pos, const float* tab) \
{ attn_bwd_dkdv<NT_VALUE, KPT, BQ, D, DIST_VALUE, true>( \
      q, k, v, g, lse, delta, dk, dv, cu, sq, sk, sv, sg, sdk, sdv, ls, scale_log2, scale, pos, tab, life); }
TURN_BWD_INSTANCE(32, DQ_QPT32, KV_KPT32, KV_BQ32)
TURN_BWD_INSTANCE(64, DQ_QPT64, KV_KPT64, KV_BQ64)
'''


def _forward_source(distance: bool) -> str:
    return tiled_forward(_FORWARD_INSTANCES.replace("DIST_VALUE", "true" if distance else "false"))


def _backward_source(distance: bool) -> str:
    return tiled_backward(_BACKWARD_INSTANCES.replace("DIST_VALUE", "true" if distance else "false"))


class TurnForward(_Kernels):
    """The forward's module on one device, with the term (`distance`) or without."""

    def __init__(self, device: torch.device, distance: bool):
        self.distance = distance
        super().__init__(device, _forward_source(distance), "wesnoth_turn_fwd.hip",
                         {"plain": "turn_attn_fwd_f16", "lse": "turn_attn_fwd_lse_f16"})

    def launch(self, q, k, v, out, cu, max_len: int, life, places=None, tab=None,
               lse: Optional[torch.Tensor] = None, keys: Optional[Tuple] = None) -> None:
        """The attention of the rows of q, whose segments are `cu`'s. `keys`:
        (kstart, kcount, klife, kplaces) where the keys are other rows than
        the queries; else k, v are the queries' own rows. With `lse` (float32
        [heads, rows]; the queries' own rows only), the variant that also
        writes each row's log-sum-exp. `places` and the raw table `tab` with
        the term, None without."""
        _total, heads, d = q.shape
        bq = _NT * _QPT[d]
        grid = ((max_len + bq - 1) // bq, heads, cu.numel() - 1)
        args = [q, k, v, out, cu, q.stride(0), k.stride(0), v.stride(0), out.stride(0), _LOG2E / math.sqrt(d)]
        if lse is not None:
            if keys is not None:
                raise ValueError("the log-sum-exp is written for whole segments only")
            launch(self.hip, self.functions["lse"][d], grid, _NT, args + [lse, lse.stride(0), life, places, tab],
                   q.device)
            return
        kstart, kcount, klife, kplaces = (None, None, life, places) if keys is None else keys
        launch(self.hip, self.functions["plain"][d], grid, _NT,
               args + [kstart, kcount, life, klife, places, kplaces, tab], q.device)


class TurnBackward(_Kernels):
    """The backward's module on one device, with the term (`distance`) or without."""

    def __init__(self, device: torch.device, distance: bool):
        self.distance = distance
        super().__init__(device, _backward_source(distance), "wesnoth_turn_bwd.hip",
                         {"dq": "turn_attn_bwd_dq_f16", "dkdv": "turn_attn_bwd_dkdv_f16"})

    def launch(self, q, k, v, o, g, lse, delta, dq, dk, dv, cu, max_len: int, life, places=None,
               tab=None) -> Optional[torch.Tensor]:
        """dq (writing delta and the table's gradient by block), then dk and
        dv, on torch's current stream. Returns the raw table's gradient,
        float32 [heads, DISTANCE_ENTRIES]; None without the term."""
        _total, heads, d = q.shape
        segments = cu.numel() - 1
        scale = 1.0 / math.sqrt(d)
        ls = lse.stride(0)
        bq = _NT * _DQ_QPT[d]
        blocks = (max_len + bq - 1) // bq
        # The dq kernel's block (s, h, x) writes row (s * heads + h) * blocks + x; a block without a row, none.
        dtab = None if tab is None else torch.zeros((segments, heads, blocks, DISTANCE_ENTRIES),
                                                    dtype=torch.float32, device=q.device)
        launch(self.hip, self.functions["dq"][d], (blocks, heads, segments), _NT,
               [q, k, v, o, g, lse, delta, dq, cu, q.stride(0), k.stride(0), v.stride(0), o.stride(0),
                g.stride(0), dq.stride(0), ls, _LOG2E * scale, scale, life, places, tab, dtab], q.device)
        bk = _NT * _KV_KPT[d]
        launch(self.hip, self.functions["dkdv"][d], ((max_len + bk - 1) // bk, heads, segments), _NT,
               [q, k, v, g, lse, delta, dk, dv, cu, q.stride(0), k.stride(0), v.stride(0), g.stride(0),
                dk.stride(0), dv.stride(0), ls, _LOG2E * scale, scale, life, places, tab], q.device)
        return None if dtab is None else dtab.sum(dim=(0, 2))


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
    life: torch.Tensor

    @property
    def max_len(self) -> int:
        return max(hi - lo for lo, hi in zip(self.cu_host[:-1], self.cu_host[1:]))


def turn_problem(births: Sequence[np.ndarray], deaths: Sequence[np.ndarray], heads: int, d: int,
                 device: torch.device, seed: int) -> Turns:
    """A problem on turns given by their rows' births and deaths."""
    (q, k, v), g, places, table, cu_host, cu = fixed_problem([len(b) for b in births], heads, d, device, seed)
    birth, death = np.concatenate(births), np.concatenate(deaths)
    life = to_device(torch.from_numpy(life_codes(birth, death)), device)
    return Turns(q, k, v, g, places, table, cu_host, cu, birth, death, life)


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
    rows born there, against the keys and values kept so far. Each turn keeps
    its rows in a stretch of its own, the last turn's first, with rows
    between two stretches that belong to neither: those hold not-a-number
    under a life every query would see. A death still to come is not known."""
    device = turns.q.device
    _total, heads, d = turns.q.shape
    spans = list(zip(turns.cu_host[:-1], turns.cu_host[1:]))
    starts, room = [0] * len(spans), 3
    for s in reversed(range(len(spans))):
        starts[s] = room
        room += spans[s][1] - spans[s][0] + 3
    kept = torch.full((room, 2, heads, d), float("nan"), dtype=torch.float16, device=device)
    kept_places = torch.zeros(room, dtype=torch.int32, device=device)
    codes = life_codes(np.zeros(room), np.full(room, NEVER))
    tab = turns.table if kern.distance else None

    def ints(values) -> torch.Tensor:
        return to_device(torch.from_numpy(np.array(values, dtype=np.int32)), device)

    out = torch.full(turns.q.shape, float("nan"), dtype=torch.float16, device=device)
    for now in np.unique(turns.birth):
        fresh, counts = [], []
        for start, (lo, hi) in zip(starts, spans):
            n = int(np.searchsorted(turns.birth[lo:hi], now, side="right"))        # the turn's rows so far
            here, there = slice(start, start + n), slice(lo, lo + n)
            kept[here, 0], kept[here, 1] = turns.k[there], turns.v[there]
            kept_places[here] = turns.places[there]
            codes[here] = life_codes(turns.birth[there], np.where(turns.death[there] <= now, turns.death[there], NEVER))
            fresh.append(lo + np.flatnonzero(turns.birth[lo:hi] == now))
            counts.append(n)
        rows = to_device(torch.from_numpy(np.concatenate(fresh)), device)
        got = torch.empty((len(rows), heads, d), dtype=torch.float16, device=device)
        k, v = kept.unbind(1)
        places, kplaces = (turns.places[rows], kept_places) if kern.distance else (None, None)
        kern.launch(turns.q[rows], k, v, got, ints(np.cumsum([0] + [len(f) for f in fresh])),
                    max(len(f) for f in fresh), turns.life[rows], places, tab,
                    keys=(ints(starts), ints(counts), ints(codes), kplaces))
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
        kern.launch(t.q, t.k, t.v, out, t.cu, t.max_len, t.life, places, tab)
        masks = segment_masks(t.life, t.cu_host, torch.float32,
                              DistanceTerm(tab, places) if kern.distance else None)
        want = reference_turn_attention(t.q.float(), t.k.float(), t.v.float(), t.cu_host, masks)
        again = decision_by_decision(kern, t)
        return {"whole turns": (out.float() - want).abs().max().item(),
                "decision by decision": (again.float() - out.float()).abs().max().item()}


def backward_errors(fwd: TurnForward, bwd: TurnBackward, t: Turns) -> Dict[str, float]:
    """The forward with its log-sum-exp and each gradient against the
    closed-form float32 reference: the largest error over the reference's
    largest magnitude."""
    device = t.q.device
    with torch.no_grad(), torch.autocast(device.type, enabled=False):
        q, k, v = (_kernel_view(x) for x in (t.q, t.k, t.v))
        places, tab = (t.places, t.table) if bwd.distance else (None, None)
        out = torch.empty(q.shape, dtype=q.dtype, device=device)
        lse = torch.empty((q.shape[1], q.shape[0]), dtype=torch.float32, device=device)
        fwd.launch(q, k, v, out, t.cu, t.max_len, t.life, places, tab, lse=lse)
        dq, dk, dv = (torch.empty(q.shape, dtype=torch.float16, device=device) for _ in range(3))
        dtable = bwd.launch(q, k, v, out, t.g, lse, torch.empty_like(lse), dq, dk, dv, t.cu, t.max_len, t.life,
                            places, tab)
        want = closed_form_gradients(q, k, v, t.g, t.cu_host, t.life, tab, places)
        got = {"out": out, "dq": dq, "dk": dk, "dv": dv, "dtable": dtable}
        return {name: ((got[name].float() - w).abs().max() / w.abs().max()).item() for name, w in want.items()}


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


def _lives(life: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """The codes of `rows` [total, heads, head_dim] as the kernels read them:
    int32 [total], contiguous, on the rows' device."""
    if life.dtype != torch.int32 or life.numel() != rows.shape[0] or life.device != rows.device:
        raise ValueError(f"the rows' lives are int32, one a row: {life.dtype} {tuple(life.shape)} on {life.device} "
                         f"for {rows.shape[0]} rows on {rows.device}")
    return life.contiguous()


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


def hip_turn_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor, max_len: int,
                       life: torch.Tensor, distance: Optional[DistanceTerm] = None) -> torch.Tensor:
    """The attention of whole turns: `hip_kernels.hip_varlen_attention`'s
    convention, with the rows' lives (turn_attention.life_codes: int32
    [total], ordered by birth within a segment), and with the distance term
    if one is given. No backward. The caller has checked
    `hip_turn_applies`."""
    table, places = (None, None) if distance is None else (distance.table, distance.places)
    _no_backward("hip_turn_attention", q, k, v, table)
    _check_attention_args(q, k, v, cu_seqlens)
    life = _lives(life, q)
    places, tab = _term(table, places, q)
    q, k, v = (_kernel_view(t) for t in (q, k, v))
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    _forward_for(q.device, tab is not None).launch(q, k, v, out, _offsets(cu_seqlens), int(max_len), life, places, tab)
    return out


def hip_turn_attention_cached(q: torch.Tensor, cu_q: torch.Tensor, max_q: int, qlife: torch.Tensor,
                              k: torch.Tensor, v: torch.Tensor, kstart: torch.Tensor, kcount: torch.Tensor,
                              klife: torch.Tensor, table: Optional[torch.Tensor] = None,
                              qpos: Optional[torch.Tensor] = None, kpos: Optional[torch.Tensor] = None
                              ) -> torch.Tensor:
    """The attention of new rows over kept keys and values: fp16 [Q, heads,
    head_dim], contiguous. No backward.

    q [Q, heads, head_dim] and their lives `qlife` [Q] are packed by segment
    (offsets `cu_q` [B + 1], `max_q` the longest; a segment may have no new
    row). k, v [K, heads, head_dim] and their lives `klife` [K] are the kept
    rows: segment b's are `kcount`[b] rows from row `kstart`[b] on, wherever
    that lies; the rows of no segment are never read. All are fp16 rows as
    hip_varlen_attention's (any stride between rows) and int32 numbers on the
    device. The rows of a segment are ordered by birth, the queries' and the
    kept ones', and the queries' own keys are among the kept: a query that
    sees no key gives not-a-number, as a softmax over nothing does. Only the
    deaths up to the queries' births matter, so a death still to come may
    stand as NEVER.

    With `table` (the raw distance table [heads, DISTANCE_ENTRIES]), `qpos`
    [Q] and `kpos` [K] are the rows' places. The caller has checked
    `hip_turn_applies`."""
    _no_backward("hip_turn_attention_cached", q, k, v, table)
    _check_attention_args(q, q, q, cu_q)
    _check_attention_args(k, k, v, cu_q)
    segments = cu_q.numel() - 1
    if k.shape[1:] != q.shape[1:]:
        raise ValueError(f"kept rows {tuple(k.shape[1:])} for queries {tuple(q.shape[1:])}")
    for name, t in (("kstart", kstart), ("kcount", kcount)):
        if t.numel() != segments or t.device != q.device:
            raise ValueError(f"{name} has {t.numel()} numbers on {t.device} for {segments} segments on {q.device}")
    if (table is None) != (qpos is None) or (table is None) != (kpos is None):
        raise ValueError("the distance term takes the table and both rows' places")
    qlife, klife = _lives(qlife, q), _lives(klife, k)
    places, tab = _term(table, qpos, q)
    kplaces, _ = _term(table, kpos, k)
    q, k, v = (_kernel_view(t) for t in (q, k, v))
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    if q.shape[0]:                                                # a launch of no block is refused
        _forward_for(q.device, tab is not None).launch(
            q, k, v, out, _offsets(cu_q), int(max_q), qlife, places, tab,
            keys=(_offsets(kstart), _offsets(kcount), klife, kplaces))
    return out


class _HipTurnAttention(torch.autograd.Function):
    """The attention of whole turns and its backward: differentiable in q, k,
    v and the distance table (None without the term). `rows` as
    hip_attention_grad's; `life` and `places` as the kernels read them;
    `kernels`: the device's forward and backward."""

    @staticmethod
    def forward(ctx, q, k, v, table, cu_seqlens, max_len: int, rows: Optional[int], life, places, kernels):
        fwd, bwd = kernels
        qk, kk, vk = (_kernel_view(t) for t in (q, k, v))
        total, heads, _ = qk.shape
        out = torch.empty(qk.shape, dtype=qk.dtype, device=qk.device)
        lse = torch.empty((heads, total), dtype=torch.float32, device=qk.device)
        cu = _offsets(cu_seqlens)
        tab = None if table is None else table.float().contiguous()
        fwd.launch(qk, kk, vk, out, cu, int(max_len), life, places, tab, lse=lse)
        ctx.save_for_backward(qk, kk, vk, out, lse, cu, life, places, tab)
        ctx.max_len, ctx.rows, ctx.bwd = int(max_len), rows, bwd
        ctx.table_dtype = None if table is None else table.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, k, v, out, lse, cu, life, places, tab = ctx.saved_tensors
        g = _kernel_view(grad.to(torch.float16))
        alloc = torch.empty if ctx.rows is not None and ctx.rows >= q.shape[0] else torch.zeros
        dq, dk, dv = (alloc(q.shape, dtype=torch.float16, device=q.device) for _ in range(3))
        dtable = ctx.bwd.launch(q, k, v, out, g, lse, torch.empty_like(lse), dq, dk, dv, cu, ctx.max_len, life,
                                places, tab)
        return (dq, dk, dv, None if dtable is None else dtable.to(ctx.table_dtype),
                None, None, None, None, None, None)


def hip_turn_attention_trainable(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor,
                                 max_len: int, life: torch.Tensor, distance: Optional[DistanceTerm] = None,
                                 rows: Optional[int] = None) -> torch.Tensor:
    """`hip_turn_attention` (the same forward arithmetic) with a backward:
    differentiable in q, k, v and the distance table. The caller has checked
    `hip_turn_backward_applies`."""
    _check_attention_args(q, k, v, cu_seqlens)
    life = _lives(life, q)
    table, places = (None, None) if distance is None else (distance.table, distance.places)
    places, _ = _term(table, places, q)
    kernels = tuple(f(q.device, distance is not None) for f in (_forward_for, _backward_for))
    return _HipTurnAttention.apply(q, k, v, table, cu_seqlens, int(max_len), rows, life, places, kernels)
