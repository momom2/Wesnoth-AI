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
"""
from __future__ import annotations

from typing import Callable, List, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from wesnoth_ai import gradient_parts
from wesnoth_ai.attention_distance import DistanceTerm
from wesnoth_ai.hip_trunk import TrunkKernels, pairs_for_gradients, pairs_for_rows, trunk_kernels
from wesnoth_ai.hip_turns import _backward_for, _forward_for, _term, hip_turn_applies, hip_turn_backward_applies, tables_of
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
    """A layer over whole turns: its kernels, its weights and what its attention reads."""

    def __init__(self, kernels: TrunkKernels, weights: LayerWeights, heads: int, eps: float, lives: TurnLives,
                 places: Optional[torch.Tensor], distance: bool, recompute: bool, number: int = 0):
        self.kernels, self.weights, self.eps, self.lives, self.places = kernels, weights, eps, lives, places
        self.shape = (heads, kernels.width // heads)
        self.attend, self.attend_back = (f(kernels.device, distance) for f in (_forward_for, _backward_for))
        self.recompute, self.number = recompute, number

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
        `_parameters`' order."""
        k, w, rows, (heads, d) = self.kernels, self.weights.back, len(x), self.shape
        (gain1, _), (gain2, _) = self.weights.norms
        qkv, ctx, lse, y1, h, f, y2 = kept
        du2, part2 = k.norm_back(do, h, y2, gain2, self.eps)
        df = k.back(3, du2, w[3], f)
        dh = k.back(2, df, w[2], du2)
        du1, part1 = k.norm_back(dh, x, y1, gain1, self.eps)
        dctx = k.back(1, du1, w[1])
        dqkv = torch.empty((rows, 3, heads, d), dtype=torch.float16, device=x.device)
        dtable = self.attend_back.launch(
            *qkv.view(rows, 3, heads, d).unbind(1), ctx.view(rows, heads, d), dctx.view(rows, heads, d), lse,
            torch.empty_like(lse), *dqkv.unbind(1), tables_of(self.lives, d), self.lives.codes, self.places, tab)
        dqkv = dqkv.view(rows, -1)
        dx = k.back(0, dqkv, w[0], du1)
        sums = (dqkv, du1, df, du2), (x, ctx, h, f), (part1, part2)
        parts = gradient_parts.ACTIVE
        weights, biases, norms = k.gradients(*sums) if parts is None else parts.gradients(self.number, k, *sums)
        if parts is not None and self.number == 0:
            parts.at_input(dx)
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
    width, hidden = first.self_attn.embed_dim, first.linear1.out_features
    if (encoder.norm is not None or first.linear1.bias is None
            or not (first.activation in (F.relu, torch.relu) or isinstance(first.activation, nn.ReLU))):
        return False
    applies = hip_turn_backward_applies if backward else hip_turn_applies
    return (applies(device, torch.float16, width // first.self_attn.num_heads, distance)
            and trunk_kernels(device, width, hidden) is not None)


def wants_gradient(encoder: nn.TransformerEncoder, x: torch.Tensor, distance: Optional[DistanceTerm]) -> bool:
    return torch.is_grad_enabled() and (x.requires_grad or any(p.requires_grad for p in encoder.parameters())
                                        or (distance is not None and distance.table.requires_grad))


def turn_trunk(encoder: nn.TransformerEncoder, x: torch.Tensor, index, distance: Optional[DistanceTerm],
               weights: TrunkWeights, attend: Callable, recompute_layers_from: Optional[int] = None) -> torch.Tensor:
    """`packed_trunk.packed_trunk` of a network in the turn form by the kernels: float32 rows [rows, width]. `attend`:
    `packed_trunk.packed_attention`, which knows a player's kept rows; `recompute_layers_from`: as `packed_trunk` takes
    it. The caller has asked `trunk_serves`."""
    first = encoder.layers[0]
    heads, eps = first.self_attn.num_heads, first.norm1.eps
    rows, width = x.shape
    kernels = trunk_kernels(x.device, width, first.linear1.out_features)
    grad = wants_gradient(encoder, x, distance)
    x = x.to(torch.float16).contiguous()
    if grad:
        table = None if distance is None else distance.table
        places, _ = _term(table, None if distance is None else distance.places, x.view(rows, heads, width // heads))
        recompute = recompute_layers_from is not None and rows >= recompute_layers_from
        for i, (w, layer) in enumerate(zip(weights.layers, encoder.layers)):
            x = _TrunkLayer.apply(x, table, _Layer(kernels, w, heads, eps, index.life, places, table is not None, recompute, i),
                                  *_parameters(layer))
        return x.float()
    for w in weights.layers:
        norm1, norm2 = w.norms
        q, k, v = kernels.linear(0, x, w.rows[0], w.biases[0]).view(rows, 3, heads, width // heads).unbind(1)
        y = kernels.linear(1, attend(q, k, v, index, distance).reshape(rows, width), w.rows[1], w.biases[1])
        h = kernels.norm(x, y, *norm1, eps)
        x = kernels.norm(h, kernels.linear(3, kernels.linear(2, h, w.rows[2], w.biases[2]), w.rows[3], w.biases[3]), *norm2, eps)
    return x.float()
