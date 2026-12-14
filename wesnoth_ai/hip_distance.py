"""The attention's distance term on the RX 6600: the HIP varlen attention
and its backward (wesnoth_ai/hip_kernels.py, wesnoth_ai/hip_attention_grad.py)
with a learned number per head and hex distance added to every pair's score
(wesnoth_ai/attention_distance.py, which defines the term and is the
reference these kernels are checked against).

The kernels are the two modules' templates instantiated with their DIST
flag, in two modules of their own, so a device where these fail to build
keeps the kernels without the term. Each kernel reads the packed tokens'
places (int32 [total], attention_distance's codes) and the table times
log2 e (float32 [heads, DISTANCE_ENTRIES]; the kernels' scores are in
base 2), and computes a pair's entry from the two codes as
`attention_distance.pair_entries` does. The backward also returns the
table's gradient: the dq kernel sums dS, before its fp16 rounding, by entry
within each block, and the host sums the blocks.

Built with hiprtc and checked on first use per device, the forward against
SDPA with the term as a float mask and the backward against the closed-form
fp32 gradients, the table's included, with the caller's autocast off and
without autograd (hip_attention_grad's `_self_test` says why). A device
where a build or a check fails is reported once in the log, and the
callers keep the per-segment reference (`hip_distance_applies` and
`hip_distance_backward_applies` are False).
"""
from __future__ import annotations

import logging
import math
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.autograd.function import once_differentiable

from wesnoth_ai.attention_distance import (DISTANCE_ENTRIES, NO_PLACE_CODE, DistanceTerm, pair_entries,
                                           place_codes, segment_bias)
from wesnoth_ai.hip_attention_grad import _DQ_BK, _DQ_QPT, _KV_BQ, _KV_KPT, backward_template
from wesnoth_ai.hip_kernels import (
    HEAD_DIMS, compile_source, device_arch, forward_template, function_resources, hip_runtime,
    hip_varlen_applies, launch, load_module, module_function, reference_attention,
)
from wesnoth_ai.hip_kernels import _BK, _NT, _QPT, _check_attention_args, _kernel_view

log = logging.getLogger(__name__)

_LOG2E = 1.4426950408889634
_SELF_TEST_TOL = 2e-2       # the forward: fp16 inputs and output against an fp32 reference
_SELF_TEST_REL = 1e-2       # the backward: each gradient's largest error over its largest magnitude

_FORWARD_INSTANCES = r'''
#define DIST_FWD_INSTANCE(D, QPT) \
extern "C" __global__ void __launch_bounds__(NT_VALUE) \
dist_attn_fwd_f16_d##D(const _Float16* q, const _Float16* k, const _Float16* v, _Float16* o, \
                       const int* cu, int sq, int sk, int sv, int so, float scale_log2, \
                       const int* pos, const float* tab) \
{ attn_fwd<NT_VALUE, QPT, BK_VALUE, D, false, false, true>(q, k, v, o, cu, sq, sk, sv, so, scale_log2, \
                                                           nullptr, 0, nullptr, pos, tab); } \
extern "C" __global__ void __launch_bounds__(NT_VALUE) \
dist_attn_fwd_lse_f16_d##D(const _Float16* q, const _Float16* k, const _Float16* v, _Float16* o, \
                           const int* cu, int sq, int sk, int sv, int so, float scale_log2, \
                           float* lse, int ls, const int* pos, const float* tab) \
{ attn_fwd<NT_VALUE, QPT, BK_VALUE, D, true, false, true>(q, k, v, o, cu, sq, sk, sv, so, scale_log2, \
                                                          lse, ls, nullptr, pos, tab); }
DIST_FWD_INSTANCE(32, QPT32_VALUE)
DIST_FWD_INSTANCE(64, QPT64_VALUE)
'''

_BACKWARD_INSTANCES = r'''
#define DIST_BWD_INSTANCE(D, QPT, KPT, BQ) \
extern "C" __global__ void __launch_bounds__(NT_VALUE) \
dist_attn_bwd_dq_f16_d##D(const _Float16* q, const _Float16* k, const _Float16* v, const _Float16* o, \
                          const _Float16* g, const float* lse, float* delta, _Float16* dq, const int* cu, \
                          int sq, int sk, int sv, int so, int sg, int sdq, int ls, float scale_log2, \
                          float scale, const int* pos, const float* tab, float* dtab) \
{ attn_bwd_dq<NT_VALUE, QPT, BK_VALUE, D, true>(q, k, v, o, g, lse, delta, dq, cu, sq, sk, sv, so, sg, sdq, \
                                                ls, scale_log2, scale, pos, tab, dtab); } \
extern "C" __global__ void __launch_bounds__(NT_VALUE) \
dist_attn_bwd_dkdv_f16_d##D(const _Float16* q, const _Float16* k, const _Float16* v, const _Float16* g, \
                            const float* lse, const float* delta, _Float16* dk, _Float16* dv, \
                            const int* cu, int sq, int sk, int sv, int sg, int sdk, int sdv, int ls, \
                            float scale_log2, float scale, const int* pos, const float* tab) \
{ attn_bwd_dkdv<NT_VALUE, KPT, BQ, D, true>(q, k, v, g, lse, delta, dk, dv, cu, sq, sk, sv, sg, sdk, sdv, ls, \
                                            scale_log2, scale, pos, tab); }
DIST_BWD_INSTANCE(32, DQ_QPT32, KV_KPT32, KV_BQ32)
DIST_BWD_INSTANCE(64, DQ_QPT64, KV_KPT64, KV_BQ64)
'''


def _forward_source() -> str:
    """The forward's template at the tiling of the kernels without the term."""
    return forward_template() + (
        _FORWARD_INSTANCES.replace("NT_VALUE", str(_NT)).replace("BK_VALUE", str(_BK))
        .replace("QPT32_VALUE", str(_QPT[32])).replace("QPT64_VALUE", str(_QPT[64])))


def _backward_source() -> str:
    s = _BACKWARD_INSTANCES.replace("NT_VALUE", str(_NT)).replace("BK_VALUE", str(_DQ_BK))
    for d in HEAD_DIMS:
        s = (s.replace(f"DQ_QPT{d}", str(_DQ_QPT[d])).replace(f"KV_KPT{d}", str(_KV_KPT[d]))
             .replace(f"KV_BQ{d}", str(_KV_BQ[d])))
    return backward_template() + s


class _Kernels:
    """One compiled module on one device and its entry points by head size."""

    def __init__(self, device: torch.device, source: str, name: str, functions: Dict[str, str]):
        self.hip = hip_runtime()
        self.arch = device_arch(device)
        self.module = load_module(self.hip, compile_source(self.arch, source, name), device)
        self.functions = {key: {d: module_function(self.hip, self.module, f"{stem}_d{d}") for d in HEAD_DIMS}
                          for key, stem in functions.items()}

    def resources(self) -> Dict[str, Dict[str, int]]:
        """Registers and scratch bytes a thread per kernel (scratch > 0: the
        compiler spilled)."""
        return {f"{key}_d{d}": function_resources(self.hip, fn)
                for key, by_dim in self.functions.items() for d, fn in by_dim.items()}


class _Forward(_Kernels):
    def __init__(self, device: torch.device):
        super().__init__(device, _forward_source(), "wesnoth_dist_fwd.hip",
                         {"plain": "dist_attn_fwd_f16", "lse": "dist_attn_fwd_lse_f16"})

    def launch(self, q, k, v, out, cu, max_len: int, pos, tab, lse: Optional[torch.Tensor] = None) -> None:
        """The attention with the term; with `lse` (float32 [heads, rows]),
        the variant that also writes each row's log-sum-exp."""
        _total, heads, d = q.shape
        bq = _NT * _QPT[d]
        grid = ((max_len + bq - 1) // bq, heads, cu.numel() - 1)
        args = [q, k, v, out, cu, q.stride(0), k.stride(0), v.stride(0), out.stride(0), _LOG2E / math.sqrt(d)]
        if lse is None:
            launch(self.hip, self.functions["plain"][d], grid, _NT, args + [pos, tab], q.device)
        else:
            launch(self.hip, self.functions["lse"][d], grid, _NT, args + [lse, lse.stride(0), pos, tab], q.device)


class _Backward(_Kernels):
    def __init__(self, device: torch.device):
        super().__init__(device, _backward_source(), "wesnoth_dist_bwd.hip",
                         {"dq": "dist_attn_bwd_dq_f16", "dkdv": "dist_attn_bwd_dkdv_f16"})

    def launch(self, q, k, v, o, g, lse, delta, dq, dk, dv, cu, max_len: int, pos, tab) -> torch.Tensor:
        """dq (writing delta and the table's gradient by block), then dk and
        dv, on torch's current stream. Returns the table's gradient, float32
        [heads, DISTANCE_ENTRIES]."""
        _total, heads, d = q.shape
        segments = cu.numel() - 1
        scale = 1.0 / math.sqrt(d)
        ls = lse.stride(0)
        bq = _NT * _DQ_QPT[d]
        blocks = (max_len + bq - 1) // bq
        # The dq kernel's block (s, h, x) writes row (s * heads + h) * blocks + x; a block without a row, none.
        dtab = torch.zeros((segments, heads, blocks, DISTANCE_ENTRIES), dtype=torch.float32, device=q.device)
        launch(self.hip, self.functions["dq"][d], (blocks, heads, segments), _NT,
               [q, k, v, o, g, lse, delta, dq, cu, q.stride(0), k.stride(0), v.stride(0), o.stride(0),
                g.stride(0), dq.stride(0), ls, _LOG2E * scale, scale, pos, tab, dtab], q.device)
        bk = _NT * _KV_KPT[d]
        launch(self.hip, self.functions["dkdv"][d], ((max_len + bk - 1) // bk, heads, segments), _NT,
               [q, k, v, g, lse, delta, dk, dv, cu, q.stride(0), k.stride(0), v.stride(0), g.stride(0),
                dk.stride(0), dv.stride(0), ls, _LOG2E * scale, scale, pos, tab], q.device)
        return dtab.sum(dim=(0, 2))


_lock = threading.RLock()      # the backward's check builds the forward
_forward: Dict[int, Optional[_Forward]] = {}
_backward: Dict[int, Optional[_Backward]] = {}


def _built(cache: Dict[int, Optional[_Kernels]], device: torch.device, build, test, what: str):
    """The device's kernels of one module, built and self-tested on first
    use; None (reported once) where either fails."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    with _lock:
        if index not in cache:
            try:
                kern = build(torch.device("cuda", index))
                test(kern, torch.device("cuda", index))
                log.info("hip distance attention %s: built for %s on cuda:%d", what, kern.arch, index)
            except Exception as e:  # noqa: BLE001 -- any failure means: not served here
                log.warning("hip distance attention %s unavailable on cuda:%d: %s", what, index, e)
                kern = None
            cache[index] = kern
        return cache[index]


def _forward_for(device: torch.device) -> Optional[_Forward]:
    return _built(_forward, device, _Forward, _self_test_forward, "forward")


def _backward_for(device: torch.device) -> Optional[_Backward]:
    return _built(_backward, device, _Backward, _self_test_backward, "backward")


# ---------------------------------------------------------------------
# The references and the self-tests
# ---------------------------------------------------------------------

def fixed_problem(lens: List[int], heads: int, d: int, device: torch.device, seed: int):
    """A fixed problem for segments of `lens` tokens: fp16 q, k, v [total,
    heads, d], an upstream gradient of that shape, the tokens' places (a
    100 by 100 board at random, so pairs fall below and past the far entry,
    one token in seven nowhere), a table of unit scale, and the offsets on
    the host and the device."""
    gen = torch.Generator().manual_seed(seed)
    cu_host = [0]
    for n in lens:
        cu_host.append(cu_host[-1] + n)
    total = cu_host[-1]
    qkv = torch.randn(total, 3, heads, d, generator=gen).to(device, torch.float16)
    g = torch.randn(total, heads, d, generator=gen).to(device, torch.float16)
    xy = torch.randint(0, 100, (2, total), generator=gen).numpy()
    codes = place_codes(xy[0], xy[1])
    codes[::7] = NO_PLACE_CODE
    table = torch.randn(heads, DISTANCE_ENTRIES, generator=gen).to(device)
    places = torch.from_numpy(np.ascontiguousarray(codes)).to(device)
    return qkv.unbind(1), g, places, table, cu_host, torch.tensor(cu_host, dtype=torch.int32, device=device)


def reference_with_term(q, k, v, cu_host, table, places):
    """`hip_kernels.reference_attention` with the term as SDPA's float mask."""
    biases = [segment_bias(table.float(), places[lo:hi]) for lo, hi in zip(cu_host[:-1], cu_host[1:])]
    return reference_attention(q, k, v, cu_host, biases)


def closed_form_gradients(q, k, v, g, cu_host, table, places):
    """The attention with the term and its gradients for the upstream
    gradient g, in float32 by hip_attention_grad's formulas with the term in
    the scores, segment by segment and without autograd: "out", "dq", "dk",
    "dv" [rows, heads, head_dim] and "dtable" [heads, DISTANCE_ENTRIES], the
    sum of dS over the pairs of each entry. Any autocast is off here."""
    outs = {name: [] for name in ("out", "dq", "dk", "dv")}
    dtable = torch.zeros(table.shape, dtype=torch.float32, device=table.device)
    s = 1.0 / math.sqrt(q.shape[-1])
    with torch.autocast(q.device.type, enabled=False):
        for lo, hi in zip(cu_host[:-1], cu_host[1:]):
            qs, ks, vs, gs = (t[lo:hi].float().transpose(0, 1) for t in (q, k, v, g))     # [heads, n, d]
            entries = pair_entries(places[lo:hi])                                        # [n, n]
            p = torch.softmax(s * qs @ ks.transpose(1, 2) + table.float()[:, entries], dim=-1)
            o = p @ vs
            ds = p * (gs @ vs.transpose(1, 2) - (gs * o).sum(-1, keepdim=True))
            dtable.index_add_(1, entries.reshape(-1), ds.reshape(ds.shape[0], -1))
            for name, t in (("out", o), ("dq", s * ds @ ks), ("dk", s * ds.transpose(1, 2) @ qs),
                            ("dv", p.transpose(1, 2) @ gs)):
                outs[name].append(t.transpose(0, 1))
    return {**{name: torch.cat(ts) for name, ts in outs.items()}, "dtable": dtable}


def _self_test_forward(kern: _Forward, device: torch.device) -> None:
    """The forward with the term against SDPA with the term as a float mask
    (fp32), per head size, on segments that end inside, on and past a tile
    and one longer than a query block."""
    bq = _NT * _QPT[32]
    lens = [1, _BK - 1, _BK, _NT + 1, bq - 1, bq + 3, 2 * bq + _BK + 5]
    with torch.no_grad(), torch.autocast(device.type, enabled=False):
        for d in HEAD_DIMS:
            (q, k, v), _g, places, table, cu_host, cu = fixed_problem(lens, 3, d, device, seed=2)
            out = torch.empty(q.shape, dtype=q.dtype, device=device)
            kern.launch(q, k, v, out, cu, max(lens), places, (table * _LOG2E).contiguous())
            worst = (out.float() - reference_with_term(q, k, v, cu_host, table, places)).abs().max().item()
            if not worst <= _SELF_TEST_TOL:
                raise RuntimeError(f"self-test at head_dim {d}: max abs error {worst} > {_SELF_TEST_TOL}")


def _self_test_backward(kern: _Backward, device: torch.device) -> None:
    """The forward with its log-sum-exp and the four gradients against the
    closed-form fp32 reference, per head size, on segments that end inside,
    on and past a tile and a block, and one longer than a block."""
    fwd = _forward_for(device)
    if fwd is None:
        raise RuntimeError("the forward with the term is not served")
    lens = [1, 2, _DQ_BK - 1, _DQ_BK, _NT + 1, 2 * _NT * max(_DQ_QPT.values()) + 5]
    with torch.no_grad(), torch.autocast(device.type, enabled=False):
        for d in HEAD_DIMS:
            (q, k, v), g, places, table, cu_host, cu = fixed_problem(lens, 2, d, device, seed=3)
            q, k, v = (_kernel_view(t) for t in (q, k, v))
            tab = (table * _LOG2E).contiguous()
            out = torch.empty(q.shape, dtype=q.dtype, device=device)
            lse = torch.empty((q.shape[1], q.shape[0]), dtype=torch.float32, device=device)
            fwd.launch(q, k, v, out, cu, max(lens), places, tab, lse=lse)
            dq, dk, dv = (torch.empty(q.shape, dtype=torch.float16, device=device) for _ in range(3))
            dtable = kern.launch(q, k, v, out, g, lse, torch.empty_like(lse), dq, dk, dv, cu, max(lens),
                                 places, tab)
            ref = closed_form_gradients(q, k, v, g, cu_host, table, places)
            errors = {name: ((got.float() - ref[name]).abs().max() / ref[name].abs().max()).item()
                      for name, got in (("out", out), ("dq", dq), ("dk", dk), ("dv", dv), ("dtable", dtable))}
            if not max(errors.values()) <= _SELF_TEST_REL:
                raise RuntimeError(f"self-test at head_dim {d}: relative errors {errors} above {_SELF_TEST_REL}")


# ---------------------------------------------------------------------
# The entry points
# ---------------------------------------------------------------------

def hip_distance_applies(device: torch.device, dtype: torch.dtype, head_dim: Optional[int] = None) -> bool:
    """Whether `hip_distance_attention` serves this call: the kernel without
    the term does (hip_kernels.hip_varlen_applies: a ROCm build, a GPU,
    fp16, an instantiated head size), and the one with it is built and
    self-tested on the device (built here on first ask)."""
    return hip_varlen_applies(device, dtype, head_dim) and _forward_for(device) is not None


def hip_distance_backward_applies(device: torch.device, dtype: torch.dtype,
                                  head_dim: Optional[int] = None) -> bool:
    """Whether `hip_distance_attention_trainable` serves this call: the
    forward does, and the backward is built and self-tested on the device."""
    return hip_distance_applies(device, dtype, head_dim) and _backward_for(device) is not None


def kernel_form(table: torch.Tensor, places: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(places, table times log2 e) as the kernels read them: int32 [total]
    and float32 [heads, DISTANCE_ENTRIES], contiguous, on the table's
    device. The table is detached: its gradient comes back through the
    trainable kernel's `table` argument."""
    with torch.autocast(table.device.type, enabled=False):
        tab = (table.detach().float() * _LOG2E).contiguous()
    return places.contiguous(), tab


def hand_kernel_form(distance: DistanceTerm, form: Tuple[torch.Tensor, torch.Tensor]) -> DistanceTerm:
    """`distance`, with the kernel form `kernel_form` built for its table
    and places kept on it, so that `_kernel_term` reads it and builds none
    (packed_trunk's layers recomputed in turn: one form for the whole
    trunk)."""
    distance.cache["hip"] = form
    return distance


def _kernel_term(distance: DistanceTerm, q: torch.Tensor):
    """`kernel_form` of the term, on q's device. Kept on the term: one table
    serves every layer of the forward. The term is checked against q at
    every call, a handed form included: the kernels index by it, and the
    checks read shapes only."""
    total, heads, _ = q.shape
    if tuple(distance.table.shape) != (heads, DISTANCE_ENTRIES):
        raise ValueError(f"a distance table {tuple(distance.table.shape)} for {heads} heads of "
                         f"{DISTANCE_ENTRIES} entries")
    if distance.places.numel() != total or distance.places.device != q.device:
        raise ValueError(f"{distance.places.numel()} places on {distance.places.device} for {total} packed "
                         f"tokens on {q.device}")
    if "hip" not in distance.cache:
        distance.cache["hip"] = kernel_form(distance.table, distance.places)
    return distance.cache["hip"]


def _offsets(cu_seqlens: torch.Tensor) -> torch.Tensor:
    return (cu_seqlens if cu_seqlens.dtype == torch.int32 else cu_seqlens.to(torch.int32)).contiguous()


def hip_distance_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor,
                           max_len: int, distance: DistanceTerm) -> torch.Tensor:
    """`hip_kernels.hip_varlen_attention` with the distance term added to
    every pair's score. No backward. The caller has checked
    `hip_distance_applies`."""
    if torch.is_grad_enabled() and (distance.table.requires_grad or any(t.requires_grad for t in (q, k, v))):
        raise RuntimeError("hip_distance_attention has no backward")
    _check_attention_args(q, k, v, cu_seqlens)
    places, tab = _kernel_term(distance, q)
    q, k, v = (_kernel_view(t) for t in (q, k, v))
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    _forward_for(q.device).launch(q, k, v, out, _offsets(cu_seqlens), int(max_len), places, tab)
    return out


class _HipDistanceAttention(torch.autograd.Function):
    """The attention with the term and its backward: differentiable in q, k,
    v and the table. `rows` as hip_attention_grad's; `places` and `tab`:
    `_kernel_term`'s; `kernels`: the device's forward and backward."""

    @staticmethod
    def forward(ctx, q, k, v, table, cu_seqlens, max_len: int, rows: Optional[int], places, tab, kernels):
        fwd, bwd = kernels
        qk, kk, vk = (_kernel_view(t) for t in (q, k, v))
        total, heads, _ = qk.shape
        out = torch.empty(qk.shape, dtype=qk.dtype, device=qk.device)
        lse = torch.empty((heads, total), dtype=torch.float32, device=qk.device)
        cu = _offsets(cu_seqlens)
        fwd.launch(qk, kk, vk, out, cu, int(max_len), places, tab, lse=lse)
        ctx.save_for_backward(qk, kk, vk, out, lse, cu, places, tab)
        ctx.max_len, ctx.rows, ctx.bwd, ctx.table_dtype = int(max_len), rows, bwd, table.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, k, v, out, lse, cu, places, tab = ctx.saved_tensors
        g = _kernel_view(grad.to(torch.float16))
        alloc = torch.empty if ctx.rows is not None and ctx.rows >= q.shape[0] else torch.zeros
        dq, dk, dv = (alloc(q.shape, dtype=torch.float16, device=q.device) for _ in range(3))
        dtable = ctx.bwd.launch(q, k, v, out, g, lse, torch.empty_like(lse), dq, dk, dv, cu, ctx.max_len,
                                places, tab)
        return dq, dk, dv, dtable.to(ctx.table_dtype), None, None, None, None, None, None


def hip_distance_attention_trainable(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                     cu_seqlens: torch.Tensor, max_len: int, distance: DistanceTerm,
                                     rows: Optional[int] = None) -> torch.Tensor:
    """`hip_distance_attention` (the same forward arithmetic) with a
    backward: differentiable in q, k, v and the table. The caller has
    checked `hip_distance_backward_applies`."""
    _check_attention_args(q, k, v, cu_seqlens)
    places, tab = _kernel_term(distance, q)
    kernels = (_forward_for(q.device), _backward_for(q.device))
    return _HipDistanceAttention.apply(q, k, v, distance.table, cu_seqlens, int(max_len), rows, places, tab,
                                       kernels)
