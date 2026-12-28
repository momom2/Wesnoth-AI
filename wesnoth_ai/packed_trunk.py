"""Packed (variable-length) transformer trunk for batched inference and
for the sequence trainer's `--packed-trunk`
(docs/gpu_forward_design_20260904.md sections 4.3 and 5.3).

A padded batch [B, L_max, d] carries three interior pad runs per row
(hex, unit, recruit; five with the parity-memory recipe's sighting and
memory blocks). The packed trunk gathers the real tokens of every
row into one [total, d] tensor -- row b becomes the segment
hex(H_b) | unit(U_b) | recruit(R_b) | sighting(S_b) | memory(K_b) |
global | end_turn, the sighting and memory blocks empty but for that
recipe -- runs the
per-token layers (in/out projections, LayerNorms, MLP) on it, and runs
attention per segment through the flash varlen kernel with cumulative
sequence lengths. No pad token is computed and no attention mask
exists. The heads read the padded layout back through index_select, so
model.PaddedOutput and its consumers are unchanged.

Kernel (torch 2.5.1, aten/src/ATen/native/native_functions.yaml:14814):

    _flash_attention_forward(Tensor query, Tensor key, Tensor value,
        Tensor? cum_seq_q, Tensor? cum_seq_k, SymInt max_q, SymInt max_k,
        float dropout_p, bool is_causal, bool return_debug_mask, *,
        float? scale=None, SymInt? window_size_left=None,
        SymInt? window_size_right=None, Tensor? seqused_k=None,
        Tensor? alibi_slopes=None)
      -> (output, softmax_logsumexp, philox_seed, philox_offset, debug_attn_mask)

With cum_seq_* given, aten/src/ATen/native/transformers/cuda/attention.cu
:935-964 calls pytorch_flash::mha_varlen_fwd (.../cuda/flash_attn/
flash_api.cpp:543), whose checks fix the calling convention: q, k, v are
[total, heads, head_dim] with a unit-stride last dim (595-597, 640-644);
fp16 or bf16 only (572); cu_seqlens int32, contiguous, on the device,
shape [B+1] (579-584, 598-599, 650-651); head_dim a multiple of 8 and at
most 256 (633-635); sm80 or newer (567). The output is
[total, heads, head_dim] (678). The softmax scale defaults to
1/sqrt(head_dim) (attention.cu:915-916), the default
F.scaled_dot_product_attention applies as well. torch 2.10 keeps the same
positional signature (checked on the local wheel).

On a ROCm build the flash kernel is not used; fp16 calls go to the HIP
varlen kernel of wesnoth_ai/hip_kernels.py, which takes the same
arguments, and those that want a gradient to the same kernel with its
backward (wesnoth_ai/hip_attention_grad.py).

Outside the kernels' domain (CPU, fp32) the same packed bookkeeping runs
with F.scaled_dot_product_attention per segment, so the layout is tested
without a GPU; production callers get the packed trunk only where a
varlen kernel applies (WesnothModel._packed_trunk_applies).

Compiled variant (design note section 13): `CompiledPackedTrunk` runs
`torch.compile(dynamic=True, fullgraph=True)` over `packed_trunk_layers`,
the same layer loop written as a pure function of tensors with the
attention behind the custom op `wesnoth_ai::packed_attention`. The op is
opaque to dynamo and inductor (an extern kernel in the graph); its eager
kernel picks the flash varlen op or the per-segment SDPA at run time, so
neither the private flash schema nor the host-side segment loop is ever
traced. The weights come from `PackedTrunkWeights`, a native-dtype copy
of the encoder's parameters (bf16 on CUDA) held as nn.Parameters so
their shapes stay static; only `total`, the offsets' length and
`max_len` are symbolic.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from wesnoth_ai.attention_distance import DistanceTerm
from wesnoth_ai.host_copy import to_device
from wesnoth_ai.hip_attention_grad import hip_varlen_attention_trainable, hip_varlen_backward_applies
from wesnoth_ai.hip_distance import (hip_distance_applies, hip_distance_attention,
                                     hip_distance_attention_trainable, hip_distance_backward_applies)
from wesnoth_ai.hip_kernels import hip_varlen_applies, hip_varlen_attention
from wesnoth_ai.hip_turns import (hip_turn_applies, hip_turn_attention, hip_turn_attention_trainable,
                                  hip_turn_backward_applies)
from wesnoth_ai.turn_attention import TurnLives, reference_turn_attention, segment_masks

log = logging.getLogger(__name__)

_FLASH_DTYPES = (torch.float16, torch.bfloat16)


@dataclass
class PackedLayout:
    """Host-built (numpy int64) index arrays of one batch. Padded rows are
    addressed flat (b * L_max + position); packed rows by their offset in
    [total, d]. Padded actor, hex, unit and memory slots point at their
    row's end_turn token: a finite value no consumer reads (the priors
    masks exclude padded slots, as they do for the padded trunk's
    outputs)."""
    src: np.ndarray          # [total] padded flat row of each packed token
    kind: np.ndarray         # [total] TokenKind of each packed token
    actor: np.ndarray        # [B * A_max] packed row of each actor slot
    hex: np.ndarray          # [B * H_max] packed row of each hex slot
    unit: np.ndarray         # [B * U_max] packed row of each unit slot
    glob: np.ndarray         # [B] packed row of each global token
    cu_seqlens: np.ndarray   # [B + 1] segment offsets
    actor_kind: np.ndarray   # [B, A_max] ActorKind per slot
    max_len: int
    memory: Optional[np.ndarray] = None   # [B * K_max] packed row of each memory slot

    def to_device(self, device: torch.device) -> "PackedIndex":
        """One host->device copy of every array (wesnoth_ai/host_copy.py:
        pinned and not waited for on CUDA), split into views."""
        memory = self.memory if self.memory is not None else np.zeros(0, dtype=np.int64)
        parts = [self.src, self.kind, self.actor, self.hex, self.unit, self.glob, memory,
                 self.cu_seqlens]
        flat = to_device(torch.from_numpy(np.concatenate(parts)), device)
        src, kind, actor, hexes, unit, glob, mem, cu = torch.split(flat, [len(p) for p in parts])
        return PackedIndex(src=src, kind=kind, actor=actor, hex=hexes, unit=unit, glob=glob,
                           cu_seqlens=cu.to(torch.int32), cu_host=self.cu_seqlens.tolist(),
                           max_len=self.max_len, memory=mem)


@dataclass
class PackedIndex:
    """A PackedLayout on the compute device (int64 views of one buffer;
    cu_seqlens int32 as the kernel requires)."""
    src: torch.Tensor
    kind: torch.Tensor
    actor: torch.Tensor
    hex: torch.Tensor
    unit: torch.Tensor
    glob: torch.Tensor
    cu_seqlens: torch.Tensor
    cu_host: List[int]       # the same offsets on the host, for the SDPA fallback
    max_len: int
    memory: Optional[torch.Tensor] = None
    life: Optional[TurnLives] = None         # turns read as sequences: which row sees which (turn_attention.py)
    kept: Optional[object] = None            # what was kept of the turns the rows add to (turn_cache.py)


BatchCounts = Tuple[Tuple[Tuple[int, int, int], ...], Optional[Tuple[int, ...]], Optional[Tuple[int, ...]]]


def batch_counts(sizes, sightings: Optional[Sequence[int]], memory: Optional[Sequence[int]]) -> BatchCounts:
    """A batch's per-row counts as one comparable value: each row's (units,
    recruits, hexes), its sightings and its memory slots (None for a stream
    the batch does not carry). A trunk index built for a batch is valid for
    another exactly when their counts are equal."""
    return (tuple((int(u), int(r), int(h)) for u, r, h in sizes),
            None if sightings is None else tuple(int(s) for s in sightings),
            None if memory is None else tuple(int(k) for k in memory))


@dataclass
class PackedEmbeddedIndex:
    """A forward_embedded call's packed layout, built once and on the
    device (`WesnothModel.trunk_index`): the layout (its actor kinds read
    on the host), its device index, the stream rows of the memory's active
    slots (`memory.stream_row_index`; None for a batch without memory
    tokens), and the batch counts it was built for. A forward run twice
    (activation checkpointing) neither rebuilds it nor waits for a copy."""
    layout: PackedLayout
    index: PackedIndex
    memory_rows: Optional[torch.Tensor]
    counts: BatchCounts


def host_to_device(array: np.ndarray, device: torch.device) -> torch.Tensor:
    """A host array on `device` (wesnoth_ai/host_copy.py: pinned and not
    waited for on CUDA), the array itself on the CPU."""
    return to_device(torch.from_numpy(array), device)


def _ragged_arange(counts: np.ndarray) -> np.ndarray:
    """0 .. c-1 for every count c, concatenated: [sum(counts)]."""
    starts = np.zeros(counts.size, dtype=np.int64)
    np.cumsum(counts[:-1], out=starts[1:])
    return np.arange(int(counts.sum()), dtype=np.int64) - np.repeat(starts, counts)


def _exclusive_cumsum(a: np.ndarray) -> np.ndarray:
    out = np.zeros(a.size + 1, dtype=np.int64)
    np.cumsum(a, out=out[1:])
    return out


def _sizes_array(sizes: Sequence[Tuple[int, int, int]]) -> np.ndarray:
    """[B, 3] int64 of (U_b, R_b, H_b)."""
    return np.asarray(sizes, dtype=np.int64).reshape(len(sizes), 3)


# A sample's segment lists its tokens in these blocks, in this order. The
# sighting and memory blocks are the parity-memory recipe's
# (docs/parity_memory_design_20260929.md); they are empty for every
# other model, and the layout is then obs8's.
N_BLOCKS = 7
_VARIABLE_BLOCKS = 5     # hex, unit, recruit, sighting, memory; then global, end_turn


def _block_counts(sizes: Sequence[Tuple[int, int, int]],
                  sightings: Optional[Sequence[int]] = None,
                  memory: Optional[Sequence[int]] = None) -> np.ndarray:
    """[B, N_BLOCKS] int64: per sample, its hexes, units, recruits,
    sightings, memory slots, one global and one end_turn token."""
    sz = _sizes_array(sizes)
    B = len(sz)

    def column(counts):
        return (np.zeros(B, dtype=np.int64) if counts is None
                else np.asarray(counts, dtype=np.int64).reshape(B))
    ones = np.ones(B, dtype=np.int64)
    return np.stack([sz[:, 2], sz[:, 0], sz[:, 1], column(sightings), column(memory),
                     ones, ones], axis=1)


def _segment_sources(counts: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Source row of every packed token given, per sample, the number of
    tokens of each block (`counts` [B, N_BLOCKS]) and the source row of
    each block's first token (`starts` [B, N_BLOCKS]); the packed
    segment of a sample lists its blocks in that order."""
    flat = counts.reshape(-1)
    return np.repeat(starts.reshape(-1), flat) + _ragged_arange(flat)


def _padded_starts(B: int, widths: Sequence[int]) -> np.ndarray:
    """First-token rows in the flat padded layout, whose row b (at
    b * L_max) lists the blocks at `widths` [N_BLOCKS] slots each."""
    offsets = _exclusive_cumsum(np.asarray(widths, dtype=np.int64))
    row = np.arange(B, dtype=np.int64) * int(offsets[-1])
    return row[:, None] + offsets[None, :-1]


def _stream_starts(counts: np.ndarray) -> np.ndarray:
    """First-token rows in the stream-concatenated layout: every sample's
    tokens of each variable block, block after block, then one global
    row per sample and one end_turn row shared by all."""
    B = len(counts)
    starts = np.empty((B, N_BLOCKS), dtype=np.int64)
    base = 0
    for j in range(_VARIABLE_BLOCKS):
        starts[:, j] = base + _exclusive_cumsum(counts[:, j])[:-1]
        base += int(counts[:, j].sum())
    starts[:, _VARIABLE_BLOCKS] = base + np.arange(B, dtype=np.int64)
    starts[:, _VARIABLE_BLOCKS + 1] = base + B
    return starts


def _padded_widths(counts: np.ndarray, H_max: int, U_max: int, R_max: int,
                   S_max: Optional[int], K_max: Optional[int]) -> List[int]:
    """The block widths of the padded layout; the sighting and memory
    widths default to the batch's longest."""
    def widest(j, given):
        return int(given) if given is not None else (int(counts[:, j].max()) if len(counts) else 0)
    return [H_max, U_max, R_max, widest(3, S_max), widest(4, K_max), 1, 1]


def build_packed_layout(sizes: Sequence[Tuple[int, int, int]], H_max: int, U_max: int,
                        R_max: int, token_kind, actor_kind,
                        source: str = "padded", *,
                        sightings: Optional[Sequence[int]] = None,
                        memory: Optional[Sequence[int]] = None,
                        S_max: Optional[int] = None,
                        K_max: Optional[int] = None) -> PackedLayout:
    """Index arrays for per-sample sizes (U_b, R_b, H_b) and, for the
    parity-memory recipe, per-sample sighting and memory-slot counts.
    `src` addresses the tokens of `source`: "padded", the flat padded
    layout hex(H_max) | unit(U_max) | recruit(R_max) | sighting(S_max) |
    memory(K_max) | global | end_turn of model.forward_streams (row b at
    b * L_max); "streams", the stream-concatenated tokens of
    EmbeddedStreams with the memory rows after the sightings. The head
    arrays (actor, hex, unit, glob, memory) and the offsets address
    packed rows either way. `token_kind` and `actor_kind` are the model's
    TokenKind and ActorKind tables, passed in so this module imports
    nothing from the model. Vectorized numpy; no per-sample loop."""
    counts = _block_counts(sizes, sightings, memory)
    B = len(counts)
    Hs, Us, Rs, Ss, Ks = (counts[:, j] for j in range(_VARIABLE_BLOCKS))
    widths = _padded_widths(counts, H_max, U_max, R_max, S_max, K_max)
    A_max = U_max + R_max + 1
    lengths = counts.sum(axis=1)
    cu = _exclusive_cumsum(lengths)
    if source == "padded":
        starts = _padded_starts(B, widths)
    elif source == "streams":
        starts = _stream_starts(counts)
    else:
        raise ValueError(f"build_packed_layout: unknown source {source!r}")
    src = _segment_sources(counts, starts)
    block_kinds = np.array([token_kind.HEX, token_kind.UNIT, token_kind.RECRUIT,
                            token_kind.SIGHTING, token_kind.MEMORY, token_kind.GLOBAL,
                            token_kind.END_TURN], dtype=np.int64)
    kind = np.repeat(np.tile(block_kinds, B), counts.reshape(-1))
    seg0, end = cu[:-1, None], (cu[1:] - 1)[:, None]      # [B, 1] each
    a = np.arange(A_max, dtype=np.int64)[None, :]
    actor = np.where(a < (Us + Rs)[:, None], seg0 + Hs[:, None] + a, end)
    h = np.arange(H_max, dtype=np.int64)[None, :]
    hexes = np.where(h < Hs[:, None], seg0 + h, end)
    u = np.arange(U_max, dtype=np.int64)[None, :]
    unit = np.where(u < Us[:, None], seg0 + Hs[:, None] + u, end)
    k = np.arange(widths[4], dtype=np.int64)[None, :]
    mem = np.where(k < Ks[:, None], seg0 + (Hs + Us + Rs + Ss)[:, None] + k, end)
    kinds = np.full((B, A_max), actor_kind.END_TURN, dtype=np.int64)
    kinds[a < (Us + Rs)[:, None]] = actor_kind.RECRUIT
    kinds[a < Us[:, None]] = actor_kind.UNIT
    return PackedLayout(src=src, kind=kind, actor=actor.reshape(-1), hex=hexes.reshape(-1),
                        unit=unit.reshape(-1), glob=(end - 1).reshape(-1), cu_seqlens=cu,
                        actor_kind=kinds, max_len=int(lengths.max()) if B else 0,
                        memory=mem.reshape(-1))


@dataclass
class WindowHeadIndex:
    """Where the heads read every row of a window's time steps in the
    steps' packed trunk outputs, concatenated (`WesnothModel.window_heads`):
    each row's actor and hex slots at the window's widths and its global
    token (device views of one buffer), with the rows' actor kinds and sizes
    (host)."""
    actor: torch.Tensor                 # [n * A_max]
    hex: torch.Tensor                   # [n * H_max]
    glob: torch.Tensor                  # [n]
    actor_kind: torch.Tensor            # [n, A_max], on the host
    sizes: List[Tuple[int, int, int]]
    A_max: int
    H_max: int


def window_head_index(layouts: Sequence[PackedLayout], sizes: Sequence[Tuple[int, int, int]],
                      end_turn_kind: int, device: torch.device) -> WindowHeadIndex:
    """The heads' index over the concatenation of the steps' packed outputs,
    from each step's layout (`sizes`: every row's (U, R, H), step after
    step), at the widths one batch of all the rows has (the most units plus
    the most recruits plus one, the most hexes). A row's slots past its
    step's widths point at its end_turn token, as its step's padded slots
    do, with the end_turn kind."""
    A_max = max(u for u, _, _ in sizes) + max(r for _, r, _ in sizes) + 1
    H_max = max(h for _, _, h in sizes)
    actor, hexes, glob, kinds = [], [], [], []
    offset = 0
    for layout in layouts:
        B = len(layout.glob)
        end = layout.cu_seqlens[1:, None] - 1 + offset
        a = np.repeat(end, A_max, axis=1)
        a[:, :layout.actor_kind.shape[1]] = layout.actor.reshape(B, -1) + offset
        h = np.repeat(end, H_max, axis=1)
        h[:, :layout.hex.size // max(B, 1)] = layout.hex.reshape(B, -1) + offset
        k = np.full((B, A_max), end_turn_kind, dtype=np.int64)
        k[:, :layout.actor_kind.shape[1]] = layout.actor_kind
        actor.append(a.reshape(-1))
        hexes.append(h.reshape(-1))
        glob.append(layout.glob + offset)
        kinds.append(k)
        offset += int(layout.cu_seqlens[-1])
    parts = [np.concatenate(actor), np.concatenate(hexes), np.concatenate(glob)]
    flat = host_to_device(np.concatenate(parts), device)
    a, h, g = torch.split(flat, [len(x) for x in parts])
    return WindowHeadIndex(actor=a, hex=h, glob=g, actor_kind=torch.from_numpy(np.concatenate(kinds)),
                           sizes=[tuple(int(x) for x in s) for s in sizes], A_max=A_max, H_max=H_max)


def padded_gather_index(sizes: Sequence[Tuple[int, int, int]], H_max: int, U_max: int,
                        R_max: int, *, sightings: Optional[Sequence[int]] = None,
                        S_max: Optional[int] = None) -> np.ndarray:
    """Stream row (EmbeddedStreams order) of every slot of the flat
    padded layout hex | unit | recruit | sighting | global | end_turn
    ([B * L_max]); pad slots point one past the last stream row, so
    gathering from the stream tokens with a zero row appended yields the
    padded streams with zeros at the pads, as pad_sequence builds them.
    The memory has no rows here: forward_streams adds its block."""
    counts = _block_counts(sizes, sightings)
    B = len(counts)
    widths = _padded_widths(counts, H_max, U_max, R_max, S_max, 0)
    padded_rows = _segment_sources(counts, _padded_starts(B, widths))
    stream_rows = _segment_sources(counts, _stream_starts(counts))
    n_stream_rows = int(counts[:, :_VARIABLE_BLOCKS].sum()) + B + 1
    out = np.full(B * sum(widths), n_stream_rows, dtype=np.int64)
    out[padded_rows] = stream_rows
    return out


@dataclass
class EmbeddedStreams:
    """A batch's token embeddings before the token-kind term, concatenated
    per stream: the hex tokens of every sample, then the unit tokens of
    every sample, the recruit tokens, the sighting tokens (the parity
    observation's), one global row per sample and one end_turn row:
    [N, d], N = sum(H) + sum(U) + sum(R) + sum(S) + B + 1. Built by
    GameStateEncoder.encode_from_raw_embedded from one pinned host
    buffer; WesnothModel.forward_embedded orders the rows into the
    packed layout (build_packed_layout(source="streams")) or, for the
    padded trunk, into the padded streams (padded_gather_index).
    `positions`: the staged batch's fields, of which a network with the
    attention's distance term reads each stream's xs and ys
    (attention_distance.stream_places)."""
    tokens: torch.Tensor
    sizes: List[Tuple[int, int, int]]   # (U_b, R_b, H_b)
    sighting_counts: Optional[List[int]] = None   # S_b; None without the parity observation
    positions: Optional[Dict[str, torch.Tensor]] = None


# ---------------------------------------------------------------------
# One flat byte buffer for several typed arrays
# ---------------------------------------------------------------------

_NP_DTYPE = {torch.float64: np.float64, torch.float32: np.float32,
             torch.int64: np.int64, torch.int32: np.int32, torch.float16: np.float16,
             torch.int8: np.int8, torch.uint8: np.uint8}


class FlatLayout:
    """Byte layout of several typed arrays in one flat uint8 buffer, so
    a batch's arrays cross to the device in one copy. Fields are placed
    in decreasing element size, so every offset is a multiple of its
    field's element size (what `Tensor.view(dtype)` requires) with no
    padding bytes."""
    __slots__ = ("fields", "nbytes", "_dtype_ends")

    def __init__(self, fields: Sequence[Tuple[str, torch.dtype, Tuple[int, ...]]]):
        self.fields: List[Tuple[str, torch.dtype, Tuple[int, ...], int, int]] = []
        self._dtype_ends: Dict[torch.dtype, int] = {}
        off = 0
        for name, dt, shape in sorted(fields, key=lambda f: -f[1].itemsize):
            n = math.prod(shape) * dt.itemsize
            self.fields.append((name, dt, tuple(shape), off, n))
            off += n
            self._dtype_ends[dt] = off
        self.nbytes = off

    def torch_views(self, buf: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Each field as a contiguous view of `buf` (uint8). One view of the
        buffer per dtype, then one `as_strided` per field: every view is a
        dispatched op, and a step stages a few hundred fields."""
        typed: Dict[torch.dtype, torch.Tensor] = {}
        out = {}
        for name, dt, shape, off, _ in self.fields:
            whole = typed.get(dt)
            if whole is None:
                whole = typed[dt] = buf[:self._dtype_ends[dt]].view(dt)
            out[name] = whole.as_strided(shape, _contiguous_strides(shape),
                                         whole.storage_offset() + off // dt.itemsize)
        return out

    def numpy_views(self, buf: np.ndarray) -> Dict[str, np.ndarray]:
        return {name: buf[off:off + n].view(_NP_DTYPE[dt]).reshape(shape)
                for name, dt, shape, off, n in self.fields}


def _contiguous_strides(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    strides, step = [], 1
    for size in reversed(shape):
        strides.append(step)
        step *= max(size, 1)
    return tuple(reversed(strides))


# ---------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------

def flash_varlen_applies(device: torch.device, dtype: torch.dtype) -> bool:
    """Whether the flash varlen kernel serves this device and dtype
    (flash_api.cpp:567-575: CUDA, fp16 or bf16). A ROCm build reports its
    GPUs as "cuda" too, but its flash kernel is not this one and has no
    kernel for some of them (gfx1032, 2026-10-28): there the HIP kernel
    (wesnoth_ai/hip_kernels.py) serves instead."""
    return device.type == "cuda" and torch.version.hip is None and dtype in _FLASH_DTYPES


def varlen_attention_applies(device: torch.device, dtype: torch.dtype,
                             head_dim: Optional[int] = None) -> bool:
    """Whether a varlen kernel serves this device and dtype: flash on
    CUDA, the HIP kernel on a ROCm build (fp16, its head sizes)."""
    return flash_varlen_applies(device, dtype) or hip_varlen_applies(device, dtype, head_dim)


def _wants_grad(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    return torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)


def _hip_serves(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """The HIP inference kernel takes the call: it applies, and no gradient
    is wanted."""
    if _wants_grad(q, k, v):
        return False
    return hip_varlen_applies(q.device, q.dtype, q.shape[-1])


def _hip_trains(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """The HIP kernel with its backward takes the call: a gradient is
    wanted, and the forward kernel and the backward apply (a ROCm build,
    fp16, an instantiated head size, both built and self-tested)."""
    return _wants_grad(q, k, v) and hip_varlen_backward_applies(q.device, q.dtype, q.shape[-1])


def packed_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                     index: PackedIndex, distance: Optional[DistanceTerm] = None) -> torch.Tensor:
    """Self-attention within each segment. q, k, v are
    [total, heads, head_dim]; the result has the same shape. `distance`:
    the distance term of a network that has one. An index whose segments
    are turns read as sequences says which row sees which (`life`), or what
    was kept of the turns that its rows add to (`kept`)."""
    if index.life is not None or index.kept is not None:
        return _turn_attention(q, k, v, index, distance)
    if distance is not None:
        return _distance_attention(q, k, v, index, distance)
    if flash_varlen_applies(q.device, q.dtype):
        return _flash_varlen(q, k, v, index.cu_seqlens, index.max_len)
    if _hip_serves(q, k, v):
        return hip_varlen_attention(q, k, v, index.cu_seqlens, index.max_len)
    if _hip_trains(q, k, v):
        return hip_varlen_attention_trainable(q, k, v, index.cu_seqlens, index.max_len,
                                              rows=int(index.cu_host[-1]))
    return _segment_sdpa(q, k, v, index.cu_host)


def _distance_attention(q, k, v, index: PackedIndex, distance: DistanceTerm) -> torch.Tensor:
    """`packed_attention` with the distance term added to every pair's
    score (wesnoth_ai/attention_distance.py): the RX 6600's kernels where
    they apply (wesnoth_ai/hip_distance.py), the per-segment reference
    everywhere else. The flash kernel takes no such term, so a CUDA build
    runs the reference."""
    if _wants_grad(q, k, v) or (torch.is_grad_enabled() and distance.table.requires_grad):
        if hip_distance_backward_applies(q.device, q.dtype, q.shape[-1]):
            return hip_distance_attention_trainable(q, k, v, index.cu_seqlens, index.max_len, distance,
                                                    rows=int(index.cu_host[-1]))
    elif hip_distance_applies(q.device, q.dtype, q.shape[-1]):
        return hip_distance_attention(q, k, v, index.cu_seqlens, index.max_len, distance)
    return _segment_sdpa(q, k, v, index.cu_host, distance.segment_biases(index.cu_host, q.dtype))


def _turn_attention(q, k, v, index: PackedIndex, distance: Optional[DistanceTerm]) -> torch.Tensor:
    """`packed_attention` of turns read as sequences
    (wesnoth_ai/turn_attention.py), with or without the distance term: the
    RX 6600's kernels where they apply (wesnoth_ai/hip_turns.py), the
    per-segment reference everywhere else. A player's new rows read what was
    kept of their turn besides (wesnoth_ai/turn_cache.py)."""
    if index.kept is not None:
        return index.kept.attend(q, k, v, index, distance)
    termed = distance is not None
    if _wants_grad(q, k, v) or (termed and torch.is_grad_enabled() and distance.table.requires_grad):
        if hip_turn_backward_applies(q.device, q.dtype, q.shape[-1], termed):
            return hip_turn_attention_trainable(q, k, v, index.life, distance)
    elif hip_turn_applies(q.device, q.dtype, q.shape[-1], termed):
        return hip_turn_attention(q, k, v, index.life, distance)
    return reference_turn_attention(q, k, v, index.cu_host,
                                    segment_masks(index.life.codes, index.cu_host, q.dtype, distance))


def _flash_varlen(q, k, v, cu_seqlens: torch.Tensor, max_len: int) -> torch.Tensor:
    """Positional arguments in the order of the 2.5.1 schema quoted in
    the module docstring: dropout 0, not causal, no debug mask, default
    scale."""
    return torch.ops.aten._flash_attention_forward(
        q, k, v, cu_seqlens, cu_seqlens, max_len, max_len, 0.0, False, False)[0]


def _segment_sdpa(q, k, v, cu_host: List[int],
                  biases: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
    """Reference attention for the packed layout off the flash kernel's
    domain: one F.scaled_dot_product_attention call per segment. Rows
    past the last offset (the static-shape path's spare rows, which the
    flash kernel leaves untouched) come back as zeros, so the output has
    q's rows either way. `biases`: per non-empty segment, in order, a
    [heads, n, n] term added to the scores before the softmax (the
    distance term, DistanceTerm.segment_biases)."""
    outs = []
    for lo, hi in zip(cu_host[:-1], cu_host[1:]):
        if hi <= lo:
            continue
        seg = [t[lo:hi].transpose(0, 1).unsqueeze(0) for t in (q, k, v)]   # [1, heads, n, hd]
        bias = None if biases is None else biases[len(outs)]
        outs.append(F.scaled_dot_product_attention(*seg, attn_mask=bias)[0].transpose(0, 1))
    spare = q.shape[0] - int(cu_host[-1])
    if spare > 0:
        outs.append(q.new_zeros((spare,) + tuple(q.shape[1:])))
    return torch.cat(outs, dim=0)


# ---------------------------------------------------------------------
# The layer loop
# ---------------------------------------------------------------------

def check_packed_trunk_supported(encoder: nn.TransformerEncoder) -> None:
    """The packed loop re-implements nn.TransformerEncoderLayer's
    post-norm forward (torch 2.5.1 torch/nn/modules/transformer.py:902-906,
    _sa_block 911-927, _ff_block 930-932) over the layer's own
    parameters; it refuses the layer options it does not reproduce."""
    first = encoder.layers[0]
    for layer in encoder.layers:
        mha = layer.self_attn
        if layer.norm_first:
            raise NotImplementedError("packed trunk: norm_first layers")
        if mha.bias_k is not None or mha.bias_v is not None or mha.add_zero_attn:
            raise NotImplementedError("packed trunk: add_bias_kv / add_zero_attn")
        if not mha._qkv_same_embed_dim:
            raise NotImplementedError("packed trunk: separate q/k/v projection weights")
        # The compiled loop closes over one activation and one eps.
        if not _same_activation(layer.activation, first.activation) or \
                layer.norm1.eps != first.norm1.eps or layer.norm2.eps != first.norm1.eps:
            raise NotImplementedError("packed trunk: layers with different activations or eps")
    if encoder.norm is not None and encoder.norm.eps != first.norm1.eps:
        raise NotImplementedError("packed trunk: final norm with a different eps")


def _same_activation(a, b) -> bool:
    """Functions by identity; modules (nn.TransformerEncoder deep-copies
    its layer) by type."""
    return a is b or (isinstance(a, nn.Module) and type(a) is type(b))


class Segments(NamedTuple):
    """What a layer's attention reads of a `PackedIndex`: the segments'
    offsets on the device and on the host, the longest segment, and for
    turns read as sequences which row sees which. (`kept`, a player's: never
    under a gradient, so never here.)"""
    cu_seqlens: torch.Tensor
    cu_host: List[int]
    max_len: int
    life: Optional[TurnLives] = None
    kept: None = None


def _layer(layer: nn.TransformerEncoderLayer, x: torch.Tensor, index,
           distance: Optional[DistanceTerm] = None, casts=None) -> torch.Tensor:
    """One encoder layer on the packed tokens (post-norm, no dropout).
    `casts`: an autocast block's float16 weights (wesnoth_ai/fp16_weights.py,
    `RegionCasts`), which the linears read in place of their parameters;
    None for the parameters."""
    x = layer.norm1(x + _self_attention(layer.self_attn, x, index, distance, casts))
    return layer.norm2(x + _linear(layer.linear2, layer.activation(_linear(layer.linear1, x, casts)), casts))


def _linear(module: nn.Linear, x: torch.Tensor, casts) -> torch.Tensor:
    if casts is None:
        return module(x)
    return F.linear(x, *_pair(module.weight, module.bias, casts))


def _pair(weight: torch.Tensor, bias: Optional[torch.Tensor], casts):
    """A linear's (weight, bias): the parameters, or as `casts` gives them.
    The order in which the two nodes are made changes no bit, though
    autocast casts the bias first on the CPU wheel (a C++ argument pack's
    order is the compiler's): each node feeds its own parameter's gradient
    alone, and the nodes of one parameter keep their order in the graph.
    Both orders read the same in tests/test_fp16_weights.py (2026-12-18)."""
    if casts is None:
        return weight, bias
    return casts(weight), casts(bias)


def _layer_from_tensors(layer: nn.TransformerEncoderLayer, x: torch.Tensor, cu_seqlens: torch.Tensor,
                        cu_host: List[int], max_len: int, table: Optional[torch.Tensor],
                        places: Optional[torch.Tensor], life: Optional[TurnLives] = None,
                        casts=None) -> torch.Tensor:
    """`_layer` as a checkpoint runs it: everything on the device comes in
    as a tensor argument, which the step's own checkpoint then recomputes,
    so a layer's checkpoint holds nothing on the device between its two
    forwards. The distance term is built here, one a layer: what a kernel
    keeps on the term is then the same in a layer's two forwards. A
    recomputation runs after the autocast block of `casts` has closed, and
    takes autocast's casts as autocast's own block of it would."""
    distance = None if table is None else DistanceTerm(table, places)
    return _layer(layer, x, Segments(cu_seqlens, cu_host, max_len, life), distance, casts)


def packed_trunk(encoder: nn.TransformerEncoder, x: torch.Tensor,
                 index: PackedIndex, distance: Optional[DistanceTerm] = None,
                 recompute_layers_from: Optional[int] = None, casts=None) -> torch.Tensor:
    """The encoder stack on the packed [total, d] tensor. The layers'
    dropouts are omitted: identities in eval mode, and a network trained
    on this path (tools/sequence_train.py --packed-trunk) trains without
    dropout. Differentiable: the flash varlen kernel's backward is
    defined for its query, key and value (torch 2.5.1
    tools/autograd/derivatives.yaml:2862-2864,
    `_flash_attention_backward_symint` with the cumulative lengths), and
    so is the HIP kernel's on ROCm (wesnoth_ai/hip_attention_grad.py).
    `distance`: the distance term every layer's attention adds, for a
    network that has one. `recompute_layers_from`: where a gradient is
    taken over at least this many tokens (0: always; None: never), each
    layer's forward is recomputed in the backward pass
    (torch.utils.checkpoint, which nests inside a caller's own): one
    layer's activations are held at a time, for one forward more. The
    token count decides, so a forward and its recomputation agree.
    `casts`: as `_layer` takes it."""
    if recompute_layers_from is not None and x.shape[0] >= recompute_layers_from and torch.is_grad_enabled():
        table, places = (None, None) if distance is None else (distance.table, distance.places)
        for layer in encoder.layers:
            # No random draw in a layer, so no generator state to keep.
            x = checkpoint(_layer_from_tensors, layer, x, index.cu_seqlens, index.cu_host, index.max_len,
                           table, places, index.life, casts, use_reentrant=False, preserve_rng_state=False)
    else:
        for layer in encoder.layers:
            x = _layer(layer, x, index, distance, casts)
    return x if encoder.norm is None else encoder.norm(x)


def _self_attention(mha: nn.MultiheadAttention, x: torch.Tensor,
                    index: PackedIndex, distance: Optional[DistanceTerm] = None, casts=None) -> torch.Tensor:
    """F.multi_head_attention_forward's self-attention path on packed
    tokens (torch 2.5.1 torch/nn/functional.py: _in_projection_packed
    5501-5510, head split 6274-6276, scaled_dot_product_attention 6278,
    out projection 6285). Under bf16 autocast the two linears run in
    bf16, so the kernel receives bf16 q, k, v as the padded path's
    scaled_dot_product_attention does. `casts`: as `_layer` takes it."""
    total, E = x.shape
    heads = mha.num_heads
    qkv = F.linear(x, *_pair(mha.in_proj_weight, mha.in_proj_bias, casts)).view(total, 3, heads, E // heads)
    q, k, v = qkv.unbind(1)                    # [total, heads, head_dim], unit-stride last dim
    ctx = packed_attention(q, k, v, index, distance)
    return F.linear(ctx.reshape(total, E), *_pair(mha.out_proj.weight, mha.out_proj.bias, casts))


# ---------------------------------------------------------------------
# The attention as a custom op: the compile boundary
# ---------------------------------------------------------------------
#
# torch 2.5.1 torch/library.py: define (line 421) takes a schema string
# and tags; impl (502) with "CompositeExplicitAutograd" registers one
# kernel for every device; register_fake (684) gives the shape function
# used while tracing. `SymInt max_len` lets a symbolic length flow
# through under dynamic shapes (an `int` schema would specialize the
# graph on every value). The needs_fixed_stride_order tag makes inductor
# hand the kernel the strides the eager code has (torch/_inductor/
# lowering.py:106-127; the 2.5.1 default for custom ops is
# flexible_layout), i.e. the unbind views of the in-projection output,
# which the flash kernel reads directly.

PACKED_ATTENTION_OP = "wesnoth_ai::packed_attention"


def _packed_attention_impl(q, k, v, cu_seqlens, max_len: int) -> torch.Tensor:
    """Eager kernel of the op. Contiguous [total, heads, head_dim] output,
    as the fake kernel promises (flash_api.cpp:678 allocates the output
    with empty_like on the strided q view, which yields a contiguous
    tensor; .contiguous() is then a no-op)."""
    if flash_varlen_applies(q.device, q.dtype):
        q, k, v = (t if t.stride(-1) == 1 else t.contiguous() for t in (q, k, v))
        return _flash_varlen(q, k, v, cu_seqlens, int(max_len)).contiguous()
    if _hip_serves(q, k, v):
        return hip_varlen_attention(q, k, v, cu_seqlens, int(max_len))
    if _hip_trains(q, k, v):
        return hip_varlen_attention_trainable(q, k, v, cu_seqlens, int(max_len))
    return _segment_sdpa(q, k, v, cu_seqlens.tolist())


def _packed_attention_fake(q, k, v, cu_seqlens, max_len):
    return q.new_empty(q.shape)


def _register_packed_attention_op() -> None:
    """Defines the op once per process (torch refuses a second
    definition; the namespace lookup raises AttributeError before the
    first, torch/_ops.py:1207-1234 at v2.5.1)."""
    if hasattr(torch.ops.wesnoth_ai, "packed_attention"):
        return
    torch.library.define(
        PACKED_ATTENTION_OP,
        "(Tensor q, Tensor k, Tensor v, Tensor cu_seqlens, SymInt max_len) -> Tensor",
        tags=(torch._C.Tag.needs_fixed_stride_order,))
    torch.library.impl(PACKED_ATTENTION_OP, "CompositeExplicitAutograd", _packed_attention_impl)
    torch.library.register_fake(PACKED_ATTENTION_OP, _packed_attention_fake)


_register_packed_attention_op()


# ---------------------------------------------------------------------
# The layer loop as a pure function of tensors
# ---------------------------------------------------------------------

# One layer's weights in the order packed_trunk_layers unpacks them:
# in-projection weight [3, heads, head_dim, E] and bias [3, heads,
# head_dim], out-projection weight and bias, norm1 weight and bias,
# linear1 weight and bias, linear2 weight and bias, norm2 weight and
# bias. Absent biases / affine weights are None.
LayerWeights = Tuple[Optional[torch.Tensor], ...]


def make_packed_trunk_layers(activation: Callable, eps: float):
    """Builds the loop closed over the two layer constants that are not
    tensors. Under `dynamic=True` dynamo turns every int reaching the
    function through a local, a closure cell or an attribute into a
    symbol (torch 2.5.1 torch/_dynamo/variables/builder.py:1416-1445 and
    wrap_symint 1710-1800), so `heads` and `head_dim` are read from the
    static shape of the in-projection parameter instead of being passed;
    floats are specialized (config.specialize_float, config.py:64) and
    functions are constants."""
    def packed_trunk_layers(x, cu_seqlens, max_len, layers, final_norm):
        for (qkv_w, qkv_b, out_w, out_b, ln1_w, ln1_b,
             ff1_w, ff1_b, ff2_w, ff2_b, ln2_w, ln2_b) in layers:
            _, heads, head_dim, E = qkv_w.shape
            total = x.shape[0]
            qkv = F.linear(x.to(qkv_w.dtype), qkv_w.view(3 * E, E),
                           None if qkv_b is None else qkv_b.view(3 * E))
            q, k, v = qkv.view(total, 3, heads, head_dim).unbind(1)
            ctx = torch.ops.wesnoth_ai.packed_attention.default(q, k, v, cu_seqlens, max_len)
            sa = F.linear(ctx.view(total, E), out_w, out_b)
            x = F.layer_norm(x + sa.to(x.dtype), (E,), ln1_w, ln1_b, eps)
            ff = F.linear(activation(F.linear(x.to(ff1_w.dtype), ff1_w, ff1_b)), ff2_w, ff2_b)
            x = F.layer_norm(x + ff.to(x.dtype), (E,), ln2_w, ln2_b, eps)
        if final_norm is not None:
            x = F.layer_norm(x, (x.shape[1],), final_norm[0], final_norm[1], eps)
        return x
    return packed_trunk_layers


def _layer_sources(layer: nn.TransformerEncoderLayer, compute_dtype: torch.dtype,
                   norm_dtype: torch.dtype = torch.float32):
    """(source parameter or None, dtype of the copy, shape of the copy or
    None for the source's) per entry of LayerWeights: the linears in the
    compute dtype, the layer norms in `norm_dtype` (the residual stream's:
    float32, or the compute dtype for a bf16 residual stream)."""
    mha = layer.self_attn
    heads, E = mha.num_heads, mha.embed_dim
    c, f = compute_dtype, norm_dtype
    return [
        (mha.in_proj_weight, c, (3, heads, E // heads, E)),
        (mha.in_proj_bias, c, (3, heads, E // heads)),
        (mha.out_proj.weight, c, None), (mha.out_proj.bias, c, None),
        (layer.norm1.weight, f, None), (layer.norm1.bias, f, None),
        (layer.linear1.weight, c, None), (layer.linear1.bias, c, None),
        (layer.linear2.weight, c, None), (layer.linear2.bias, c, None),
        (layer.norm2.weight, f, None), (layer.norm2.bias, f, None),
    ]


@dataclass
class PackedTrunkWeights:
    """The encoder's parameters as packed_trunk_layers reads them: linear
    weights in the compute dtype (bf16 on CUDA), LayerNorm weights fp32,
    the in-projection shaped [3, heads, head_dim, E]. Distinct storage
    from the encoder's parameters, held as nn.Parameters so dynamo keeps
    their shapes static under dynamic=True (torch 2.5.1
    torch/_dynamo/utils.py:2307-2311, config.force_parameter_static_shapes).
    `refresh` copies the encoder's current values in place, so the
    compiled graph's guards see the same tensors. `sources`: each
    parameter of the encoder and its version counter when the copy was
    last made (`holds`). `halves`: the views of the copy that
    wesnoth_ai/fp16_weights.py reads, made at their first read after each
    build or refresh."""
    layers: List[LayerWeights]
    final_norm: Optional[Tuple[torch.Tensor, torch.Tensor]]
    dtype: torch.dtype
    device: torch.device
    version: int
    norm_dtype: torch.dtype = torch.float32
    sources: Tuple[Tuple[torch.Tensor, int], ...] = ()
    halves: Optional[dict] = None

    @classmethod
    def build(cls, encoder: nn.TransformerEncoder, dtype: torch.dtype, device: torch.device,
              version: int, norm_dtype: torch.dtype = torch.float32) -> "PackedTrunkWeights":
        def copy(src, dt, shape):
            if src is None:
                return None
            t = src.detach().to(device=device, dtype=dt, copy=True)
            return nn.Parameter(t.reshape(shape) if shape else t, requires_grad=False)
        layers = [tuple(copy(*entry) for entry in _layer_sources(layer, dtype, norm_dtype))
                  for layer in encoder.layers]
        final = None if encoder.norm is None else (
            copy(encoder.norm.weight, norm_dtype, None),
            copy(encoder.norm.bias, norm_dtype, None))
        return cls(layers, final, dtype, device, version, norm_dtype, _sources(encoder))

    def refresh(self, encoder: nn.TransformerEncoder, version: int) -> None:
        with torch.no_grad():
            for dst_layer, layer in zip(self.layers, encoder.layers):
                for dst, (src, _, _) in zip(dst_layer, _layer_sources(layer, self.dtype)):
                    if dst is not None:
                        dst.copy_(src.detach().reshape(dst.shape))
            if self.final_norm is not None:
                self.final_norm[0].copy_(encoder.norm.weight)
                self.final_norm[1].copy_(encoder.norm.bias)
        self.version = version
        self.sources = _sources(encoder)
        self.halves = None

    def holds(self, encoder: nn.TransformerEncoder) -> bool:
        """Whether the copy was made from `encoder`'s parameters as they
        stand: the same tensors, none written in place since. Every
        in-place write (an optimizer's, `copy_`, `load_state_dict`'s) moves
        a tensor's version counter; a write through `.data` does not."""
        now = list(encoder.parameters())
        return len(now) == len(self.sources) and all(
            p is q and p._version == v for p, (q, v) in zip(now, self.sources))

    def linears(self, encoder: nn.TransformerEncoder) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """(parameter, its copy) for each linear weight and bias of
        `encoder`, the in-projection's copy in its [3, heads, head_dim, ...]
        shape."""
        return [(src, dst) for layer, entries in zip(encoder.layers, self.layers)
                for k, ((src, _, _), dst) in enumerate(zip(_layer_sources(layer, self.dtype), entries))
                if k in _LINEAR_ENTRIES and src is not None]


# Where LayerWeights holds the linears' weights and biases (the norms' are the others).
_LINEAR_ENTRIES = (0, 1, 2, 3, 6, 7, 8, 9)


def _sources(encoder: nn.TransformerEncoder) -> Tuple[Tuple[torch.Tensor, int], ...]:
    return tuple((p, p._version) for p in encoder.parameters())


# ---------------------------------------------------------------------
# torch.compile of the loop, with recompile and fallback accounting
# ---------------------------------------------------------------------

def _dynamo_cache_entries(fn) -> int:
    """Compiled variants dynamo holds for fn's code object (torch 2.5.1
    torch/_dynamo/eval_frame.py:130-139); grows by one per recompile."""
    from torch._dynamo.eval_frame import _debug_get_cache_entry_list
    return len(_debug_get_cache_entry_list(fn.__code__))


def _dynamo_guard_failures(fn) -> List[str]:
    """Reasons of every guard failure on fn's code object, appended
    before dynamo decides between recompiling and giving up (torch 2.5.1
    torch/_dynamo/guards.py:2754 from convert_frame.py:828-833)."""
    from torch._dynamo.utils import guard_failures
    return guard_failures.get(fn.__code__, [])


class CompiledPackedTrunk:
    """`torch.compile(packed_trunk_layers, dynamic=True, fullgraph=True)`
    in the default inductor mode (no CUDA graphs: cudagraph trees would
    record one graph per distinct shape, design note section 3.4), or
    `mode="max-autotune-no-cudagraphs"` for the GEMM templates.

    Warmup compiles on the first batch and runs a second, distinct shape
    so that a graph specialized on the first shows up as a second cache
    entry (`recompiles`). Afterwards every call is checked against the
    per-function guard-failure list: a failure followed by a new cache
    entry is a recompile (logged, counted), a failure without one means
    dynamo gave up on the frame (the design's silent eager fallback:
    logged once, `active` drops and this object's own eager loop serves).
    With fullgraph=True, graph breaks, the cache-size limit and backend
    errors raise instead of falling back (torch 2.5.1 optimize_assert,
    eval_frame.py:1602, runs convert_frame_assert, which bypasses the
    suppress_errors swallow at convert_frame.py:1111); those raise into
    the same fallback. Calls run under no_grad with autocast disabled,
    the two global states dynamo guards on, so the caller's context
    cannot trigger a recompile."""

    def __init__(self, activation: Callable, eps: float, *, backend="inductor",
                 mode: Optional[str] = None, loop: Optional[Callable] = None):
        """`loop`: another layer loop of packed_trunk_layers' signature to
        compile in its place (the fp8 loop, wesnoth_ai/fp8_inference.py)."""
        self.backend, self.mode = backend, mode
        self._eager = loop if loop is not None else make_packed_trunk_layers(activation, eps)
        self._compiled = torch.compile(self._eager, dynamic=True, fullgraph=True,
                                       backend=backend, mode=mode)
        self._lock = threading.Lock()
        self.warmed = False
        self.active = False
        self.warmup_seconds: Optional[float] = None
        self.recompiles = 0
        self.fallback_reason: Optional[str] = None
        self._entries = 0
        self._failures = 0

    def run(self, x: torch.Tensor, index: PackedIndex, weights: PackedTrunkWeights) -> torch.Tensor:
        if not self.warmed:
            out = self._warmup(x, index, weights)
            if out is not None:
                return out
        if self.active:
            try:
                out = self._call(x, index.cu_seqlens, index.max_len, weights)
            except Exception as e:                       # noqa: BLE001 -- any compile or run error
                self._fall_back(f"compiled call raised {type(e).__name__}: {e}")
            else:
                self._check_after_call()
                return out
        return self._eager(x, index.cu_seqlens, index.max_len, weights.layers, weights.final_norm)

    def stats(self) -> dict:
        return {"active": self.active, "backend": str(self.backend), "mode": self.mode,
                "warmup_seconds": self.warmup_seconds, "recompiles": self.recompiles,
                "fallback_reason": self.fallback_reason,
                "cache_entries": _dynamo_cache_entries(self._eager)}

    def _call(self, x, cu_seqlens, max_len, weights):
        # The activation's token dim and the offsets' length are the
        # dynamic dims; marking them makes dynamo raise at compile time
        # if anything specializes them (RelaxedUnspecConstraint,
        # builder.py:2600-2611). The model dim is static.
        torch._dynamo.mark_dynamic(x, 0)
        torch._dynamo.mark_static(x, 1)
        torch._dynamo.mark_dynamic(cu_seqlens, 0)
        with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
            return self._compiled(x, cu_seqlens, max_len, weights.layers, weights.final_norm)

    def _warmup(self, x, index, weights):
        with self._lock:
            if self.warmed:
                return None
            t0 = time.perf_counter()
            try:
                before = _dynamo_cache_entries(self._eager)
                out = self._call(x, index.cu_seqlens, index.max_len, weights)
                first = _dynamo_cache_entries(self._eager)
                second = self._second_shape(x, index)
                if second is not None:
                    self._call(*second, weights)
                after = _dynamo_cache_entries(self._eager)
            except Exception as e:                       # noqa: BLE001 -- eager serves from here on
                self.warmed = True
                self._fall_back(f"warmup failed: {type(e).__name__}: {e}")
                return None
            self.warmup_seconds = time.perf_counter() - t0
            self.recompiles = after - first
            self._entries, self._failures = after, len(_dynamo_guard_failures(self._eager))
            self.warmed = self.active = True
            log.info("packed trunk compiled (%s, mode %s): warmup %.1f s, %d cache entries "
                     "(%d new), second shape %s",
                     self.backend, self.mode or "default", self.warmup_seconds, after,
                     after - before, "recompiled" if self.recompiles else "reused the graph")
            if self.recompiles:
                log.warning("packed trunk recompiled on the second warmup shape: the graph is "
                            "specialized (last guard failure: %s)",
                            (_dynamo_guard_failures(self._eager) or ["?"])[-1])
            return out

    @staticmethod
    def _second_shape(x, index):
        """One segment cut from the batch: another total, offsets of
        length 2, another max_len. None if the batch is too small."""
        n = index.cu_host[1]
        if len(index.cu_host) == 2 or n == index.max_len:
            n -= 1
        if n < 2:
            return None
        return x[:n], torch.tensor([0, n], dtype=torch.int32, device=x.device), n

    def _check_after_call(self):
        failures = _dynamo_guard_failures(self._eager)
        if len(failures) == self._failures:
            return
        self._failures = len(failures)
        entries = _dynamo_cache_entries(self._eager)
        if entries > self._entries:
            self.recompiles += entries - self._entries
            self._entries = entries
            log.warning("packed trunk recompiled (%d cache entries; guard failure: %s)",
                        entries, failures[-1])
        else:
            self._fall_back(f"dynamo guard failed without a new compile ({failures[-1]})")

    def _fall_back(self, reason: str):
        self.active = False
        if self.fallback_reason is None:
            self.fallback_reason = reason
            log.warning("packed trunk compile inactive, eager loop serves: %s", reason)
