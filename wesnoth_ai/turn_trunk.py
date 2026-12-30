"""The trunk of a network in the turn form run by kernels of its own on the
RX 6600 (wesnoth_ai/hip_trunk.py, and wesnoth_ai/hip_turns.py for the
attention): seven launches a layer forward and ten backward, where torch's
operations take about sixteen and forty-seven.

`turn_trunk` runs the layers: with a gradient for whole turns, and without one
for whole turns or a player's new rows. It reads the weights from
`TrunkWeights`, laid out for the kernels, in place of the frozen float16 copy
that packed_trunk's linears read; the gradients land in the float32
parameters' `.grad`. Where the kernels do not serve (`trunk_serves`), the
caller runs packed_trunk (`WesnothModel.turn_layers`).

**The way back over drawn rows** (`DrawnRows`). Most of a gradient is in few of
the rows. Where a caller allows it, the way back goes over a part of them, drawn
anew before each layer's in-projection: a row whose gradient there is shorter
than `under` goes on with the chance of its length over `under`, and is then
multiplied by one over that chance; a longer one always goes on. The gradient is
right on average, whatever the network and the loss, and what it loses in
accuracy is the least for the number of rows that it goes over (Wang et al.,
"Efficient Backpropagation with Variance-Controlled Adaptive Sampling",
https://arxiv.org/abs/2402.17227, whose rows are a layer's tokens and whose share
of them is one a layer). The forward is untouched: the rows left out are read by
the others as ever. The rows are drawn on the card, and no kernel waits for the
host to know how many they are. training/metrics/drawn_rows_20261230/README.md
has the noise it adds and the time it saves.

**In parts** (`parts_of`). What a forward does before and after the layers is many small operations, whose time hardly
grows with the rows, while the layers take longer for each row once a forward's rows no longer fit the card's cache. So
a forward may hold many turns, and they go through the layers a part at a time.
"""
from __future__ import annotations

import random
from functools import cached_property
from typing import Callable, List, NamedTuple, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from wesnoth_ai import gradient_parts
from wesnoth_ai.attention_distance import DistanceTerm
from wesnoth_ai.hip_trunk import SURE, TrunkKernels, pairs_for_gradients, pairs_for_rows, trunk_kernels
from wesnoth_ai.hip_turns import (
    Listed, _backward_for, _forward_for, _term, every_row, hip_turn_applies, hip_turn_backward_applies, tables_of,
)
from wesnoth_ai.host_copy import to_host
from wesnoth_ai.turn_attention import TurnLives


# ---------------------------------------------------------------------
# The weights
# ---------------------------------------------------------------------

def linears_of(layer: nn.TransformerEncoderLayer) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """(weight, bias) of the layer's four linears, by the kernels' numbers."""
    mha = layer.self_attn
    return [(mha.in_proj_weight, mha.in_proj_bias), (mha.out_proj.weight, mha.out_proj.bias),
            (layer.linear1.weight, layer.linear1.bias), (layer.linear2.weight, layer.linear2.bias)]


def norms_of(layer: nn.TransformerEncoderLayer) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    return [(norm.weight, norm.bias) for norm in (layer.norm1, layer.norm2)]


class LayerWeights(NamedTuple):
    """A layer's parameters as the kernels read them. The linears' weights float16 in pairs, for the rows and, where a
    gradient is wanted, for the way back; everything else float32."""
    rows: List[torch.Tensor]
    back: Optional[List[torch.Tensor]]
    biases: List[torch.Tensor]
    norms: List[Tuple[torch.Tensor, torch.Tensor]]


class TrunkWeights:
    """The trunk's weights on `device` as the kernels read them, made from the encoder's float32 parameters as they stood
    (`holds`). The biases and the norms' gains and shifts are the parameters' own memory where they are on the device."""

    def __init__(self, encoder: nn.TransformerEncoder, device: torch.device, version: int, backward: bool):
        self.device, self.version, self.backward = device, version, backward
        self.sources = tuple((p, p._version) for p in encoder.parameters())
        self.layers = []
        with torch.no_grad(), torch.autocast(device.type, enabled=False):
            for layer in encoder.layers:
                halves = [w.detach().to(device, torch.float16) for w, _ in linears_of(layer)]
                self.layers.append(LayerWeights(
                    rows=[pairs_for_rows(w) for w in halves],
                    back=[pairs_for_gradients(w) for w in halves] if backward else None,
                    biases=[b.detach().to(device, torch.float32) for _, b in linears_of(layer)],
                    norms=[tuple(p.detach().to(device, torch.float32) for p in ps) for ps in norms_of(layer)]))

    def holds(self, encoder: nn.TransformerEncoder, device: torch.device, version: int, backward: bool) -> bool:
        """Whether they are the encoder's as it stands, on `device`: the same tensors at the same version, none written in
        place since (`PackedTrunkWeights.holds`), and laid out for the way back too if that is asked for."""
        now = list(encoder.parameters())
        return (self.device == device and self.version == version and (self.backward or not backward)
                and len(now) == len(self.sources) and all(p is q and p._version == v for p, (q, v) in zip(now, self.sources)))


# ---------------------------------------------------------------------
# The parts of a forward
# ---------------------------------------------------------------------

PART_ROWS = 12_000          # about how many rows go through the layers together, of a forward with a gradient that has more


def parts_of(lives: TurnLives, size: int) -> List[Tuple[int, int, TurnLives]]:
    """A forward's turns in as many parts as it has `size` rows, about alike in rows: each one's first row, its end, and
    its turns' lives."""
    cu = np.asarray(lives.cu_host)
    n = -(-int(cu[-1]) // size)
    if n <= 1:
        return [(0, int(cu[-1]), lives)]
    cuts = sorted({0, len(cu) - 1, *(int(np.abs(cu - cu[-1] * k / n).argmin()) for k in range(1, n))})
    bounds = [(int(cu[a]), int(cu[b]), (cu[a:b + 1] - cu[a]).tolist()) for a, b in zip(cuts[:-1], cuts[1:])]
    return [(lo, hi, TurnLives(lives.codes[lo:hi], lives.host[lo:hi], turns)) for lo, hi, turns in bounds]


# ---------------------------------------------------------------------
# The rows of the way back
# ---------------------------------------------------------------------

class DrawnRows:
    """Lets the way back go over drawn rows (module docstring). `under`: the length of a row's gradient, in the units of the
    backward that is run (a loss scale times the loss's), from which it always goes on. `seed`: the draws', which are the same
    for the same backwards in the same order. `went`: per draw of a trunk, the last layer's output first and then the
    in-projections' from the last layer to the second, how many rows went on (int32, on the device), of `rows` each."""

    def __init__(self, under: float, seed: Union[int, str], layers: int, device: torch.device):
        if not under > 0:
            raise ValueError(f"a length above which every row goes on, not {under}")
        self.under, self.offsets = float(under), random.Random(seed)
        self.went, self.rows = torch.zeros(layers, dtype=torch.int32, device=device), 0

    def offset(self) -> int:
        return self.offsets.randrange(SURE)

    def counts(self) -> List[int]:
        """`went` in main memory."""
        return [int(n) for n in to_host(self.went)]


class _WayBack:
    """The rows that the gradient between the layers of a forward's part has: `listed`, None before the last layer's. Between two
    layers it is a tensor of every row's shape, as autograd wants it, that begins with those rows, in their order."""

    def __init__(self, rows: int, device: torch.device, drawn: Optional[DrawnRows], layers: int, first: int = 0):
        self.rows, self.device, self.drawn, self.layers = rows, device, drawn, layers
        self.first = first                                  # the part's first row in the forward
        self.listed: Optional[Listed] = None

    @cached_property
    def every(self) -> Listed:                              # a forward without a gradient makes none
        return every_row(self.rows, self.device)

    def drawn_from(self, kernels: TrunkKernels, dkdv, dq, past: torch.Tensor, listed: Listed, nth: int):
        """(rows drawn by their gradient, that of each of them): `TrunkKernels.draw` and `.take`. `nth`: the draw's number
        from the end of the trunk; the one after the last, at the first layer's input, takes every row as it is."""
        if nth == self.layers:
            return self.every, kernels.take(dkdv, dq, past, listed, self.every, None)
        if nth == 0:
            self.drawn.rows += self.rows
        rows, scale = kernels.draw(dkdv, dq, past, listed, self.drawn.under, self.drawn.offset(), self.drawn.went[nth:nth + 1])
        return rows, kernels.take(dkdv, dq, past, listed, rows, scale)


# ---------------------------------------------------------------------
# A layer
# ---------------------------------------------------------------------

class _Kept(NamedTuple):
    """What a layer's backward reads of its forward, beside the input rows."""
    qkv: torch.Tensor
    ctx: torch.Tensor
    lse: torch.Tensor
    y1: torch.Tensor
    h: torch.Tensor
    f: torch.Tensor
    y2: torch.Tensor


class _Layer:
    """A layer over whole turns: its kernels, its weights and what its attention reads. `way`: its forward's way back, in
    which its draw is the `nth` from the end of the trunk."""

    def __init__(self, kernels: TrunkKernels, weights: LayerWeights, heads: int, eps: float, lives: TurnLives,
                 places: Optional[torch.Tensor], distance: bool, recompute: bool, way: _WayBack, nth: int):
        self.kernels, self.weights, self.eps, self.lives, self.places = kernels, weights, eps, lives, places
        self.way, self.nth = way, nth
        self.shape = (heads, kernels.width // heads)
        self.attend, self.attend_back = (f(kernels.device, distance) for f in (_forward_for, _backward_for))
        self.recompute = recompute

    def _attention(self, qkv: torch.Tensor, tab: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        rows, (heads, d) = len(qkv), self.shape
        q, k, v = qkv.view(rows, 3, heads, d).unbind(1)
        ctx = torch.empty((rows, heads, d), dtype=torch.float16, device=qkv.device)
        lse = torch.empty((heads, rows), dtype=torch.float32, device=qkv.device)
        self.attend.launch(q, k, v, ctx, tables_of(self.lives, d).forward, self.places, tab, lse=lse)
        return ctx.view(rows, -1), lse

    def forward(self, x: torch.Tensor, tab: Optional[torch.Tensor], output: bool = True
                ) -> Tuple[_Kept, Optional[torch.Tensor]]:
        """(What the backward reads, the layer's output if asked for.)"""
        k, w, b, (norm1, norm2) = self.kernels, self.weights.rows, self.weights.biases, self.weights.norms
        qkv = k.linear(0, x, w[0], b[0])
        ctx, lse = self._attention(qkv, tab)
        y1 = k.linear(1, ctx, w[1], b[1])
        h = k.norm(x, y1, *norm1, self.eps)
        f = k.linear(2, h, w[2], b[2])
        y2 = k.linear(3, f, w[3], b[3])
        return _Kept(qkv, ctx, lse, y1, h, f, y2), k.norm(h, y2, *norm2, self.eps) if output else None

    def backward(self, do: torch.Tensor, x: torch.Tensor, tab: Optional[torch.Tensor], kept: _Kept):
        """The gradients of the input rows, of the raw distance table (None without) and of the parameters, in
        `_parameters`' order. `do` and the input rows' gradient are as `_WayBack` says."""
        k, w, way, (gain1, _), (gain2, _) = self.kernels, self.weights.back, self.way, *self.weights.norms
        rows, (heads, d), drawn = len(x), self.shape, way.drawn is not None
        qkv, ctx, lse, y1, h, f, y2 = kept
        listed, given = way.listed or way.every, do
        if drawn and way.listed is None:
            listed, (_, do) = way.drawn_from(k, None, None, do, way.every, 0)
        du2, part2 = k.norm_back(do, h, y2, gain2, self.eps, listed)
        df = k.back(3, du2, w[3], listed, f)
        dh = k.back(2, df, w[2], listed, du2)
        du1, part1 = k.norm_back(dh, x, y1, gain1, self.eps, listed)
        dctx = k.back(1, du1, w[1], listed)
        # The three together where every row goes on; a draw takes the queries' alone, which has a row for each listed one.
        parts = [torch.empty((rows, n, heads, d), dtype=torch.float16, device=x.device) for n in ((1, 2) if drawn else (3,))]
        dtable = self.attend_back.launch(
            *qkv.view(rows, 3, heads, d).unbind(1), ctx.view(rows, heads, d), dctx.view(rows, heads, d), lse,
            torch.empty_like(lse), *(g for part in parts for g in part.unbind(1)), tables_of(self.lives, d), self.lives.codes,
            listed, self.places, tab)
        dqkv, past, below = parts[0].view(rows, -1), du1, listed
        if drawn:
            below, (dqkv, past) = way.drawn_from(k, parts[1], parts[0], du1, listed, self.nth + 1)
        dx = k.back(0, dqkv, w[0], below, past)
        sums, told = ((dqkv, du1, df, du2), (x, ctx, h, f), (part1, part2), listed, below), gradient_parts.ACTIVE
        if told is None:
            weights, biases, norms = k.gradients(*sums)
        else:
            layer = way.layers - 1 - self.nth
            weights, biases, norms = told.gradients(layer, way.first, k, *sums)
            told.at_ends(layer, way.first, dx, given)
        way.listed = below
        return dx, dtable, [g for pair in zip(weights, biases) for g in pair] + [g for n in norms for g in n]


def _parameters(layer: nn.TransformerEncoderLayer) -> List[torch.Tensor]:
    return [p for pair in (*linears_of(layer), *norms_of(layer)) for p in pair]


class _TrunkLayer(torch.autograd.Function):
    """`_Layer` in torch's graph: differentiable in the rows x, the raw distance table (None without the term) and the
    layer's float32 parameters, whose values it reads from `layer.weights`."""

    @staticmethod
    def forward(ctx, x, table, layer: _Layer, *parameters):
        tab = None if table is None else table.float().contiguous()
        kept, out = layer.forward(x, tab)
        ctx.layer, ctx.table_dtype = layer, None if table is None else table.dtype
        ctx.save_for_backward(x, tab, *(() if layer.recompute else kept))
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, tab, *kept = ctx.saved_tensors
        layer = ctx.layer
        kept = _Kept(*kept) if kept else layer.forward(x, tab, output=False)[0]
        dx, dtable, gradients = layer.backward(grad.contiguous(), x, tab, kept)
        return (dx, None if dtable is None else dtable.to(ctx.table_dtype), None, *gradients)


# ---------------------------------------------------------------------
# The stack
# ---------------------------------------------------------------------

def trunk_serves(encoder: nn.TransformerEncoder, device: torch.device, distance: bool, backward: bool) -> bool:
    """Whether `turn_trunk` runs this encoder's layers on `device`: post-norm ReLU layers without a last norm
    (`packed_trunk.check_packed_trunk_supported` has seen the rest), of a shape the kernels are written for, where the
    turns' attention serves too, its backward if a gradient is asked for."""
    first = encoder.layers[0]
    width = first.self_attn.embed_dim
    if (encoder.norm is not None or first.linear1.bias is None
            or not (first.activation in (F.relu, torch.relu) or isinstance(first.activation, nn.ReLU))):
        return False
    applies = hip_turn_backward_applies if backward else hip_turn_applies
    return (applies(device, torch.float16, width // first.self_attn.num_heads, distance)
            and all(trunk_kernels(device, width, layer.linear1.out_features) is not None for layer in encoder.layers))


def wants_gradient(encoder: nn.TransformerEncoder, x: torch.Tensor, distance: Optional[DistanceTerm]) -> bool:
    return torch.is_grad_enabled() and (x.requires_grad or any(p.requires_grad for p in encoder.parameters())
                                        or (distance is not None and distance.table.requires_grad))


def turn_trunk(encoder: nn.TransformerEncoder, x: torch.Tensor, index, distance: Optional[DistanceTerm],
               weights: TrunkWeights, attend: Callable, recompute_layers_from: Optional[int] = None,
               drawn: Optional[DrawnRows] = None) -> torch.Tensor:
    """`packed_trunk.packed_trunk` of a network in the turn form by the kernels: float32 rows [rows, width]. `attend`:
    `packed_trunk.packed_attention`, which knows a player's kept rows; `recompute_layers_from`: as `packed_trunk` takes
    it; `drawn`: lets the way back go over drawn rows (None: over every row). The caller has asked `trunk_serves`."""
    first = encoder.layers[0]
    heads, eps = first.self_attn.num_heads, first.norm1.eps
    rows, width = x.shape
    kernels = [trunk_kernels(x.device, width, layer.linear1.out_features) for layer in encoder.layers]
    grad = wants_gradient(encoder, x, distance)
    x = x.to(torch.float16).contiguous()
    if grad:
        table = None if distance is None else distance.table
        places, _ = _term(table, None if distance is None else distance.places, x.view(rows, heads, width // heads))
        recompute = recompute_layers_from is not None and rows >= recompute_layers_from
        parts, outs = parts_of(index.life, PART_ROWS), []
        for (lo, hi, lives), y in zip(parts, x.split([hi - lo for lo, hi, _ in parts]) if len(parts) > 1 else [x]):
            way = _WayBack(hi - lo, x.device, drawn, len(kernels), first=lo)
            at = None if places is None else places[lo:hi]
            for n, (k, w, layer) in enumerate(zip(kernels, weights.layers, encoder.layers)):
                run = _Layer(k, w, heads, eps, lives, at, table is not None, recompute, way, len(kernels) - 1 - n)
                y = _TrunkLayer.apply(y, table, run, *_parameters(layer))
            outs.append(y)
        return (torch.cat(outs) if len(outs) > 1 else outs[0]).float()
    for run, w in zip(kernels, weights.layers):
        norm1, norm2 = w.norms
        q, k, v = run.linear(0, x, w.rows[0], w.biases[0]).view(rows, 3, heads, width // heads).unbind(1)
        y = run.linear(1, attend(q, k, v, index, distance).reshape(rows, width), w.rows[1], w.biases[1])
        h = run.norm(x, y, *norm1, eps)
        x = run.norm(h, run.linear(3, run.linear(2, h, w.rows[2], w.biases[2]), w.rows[3], w.biases[3]), *norm2, eps)
    return x.float()
