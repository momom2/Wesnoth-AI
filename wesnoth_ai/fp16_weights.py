"""The packed trunk's linear weights in float16, read from a copy, where a
pass differentiates the trunk under the float16 autocast.

Under `torch.autocast(float16)` each linear of the trunk casts its float32
weight and bias to float16, and each forward of a time step casts all of
them again: autocast keeps a cast only until the outermost autocast block
ends (torch/amp/autocast_mode.py, `__exit__`: the cache is dropped when
the nesting comes back to 0), and the whole-game pass enters one such
block in each of a step's two forwards (tools/pg_game_pass.py, `_step`,
recomputed in the backward pass). The cast reads the float32 weights and
writes the float16 ones in every forward.

Here the float16 values come from the model's frozen copy of the trunk
(WesnothModel._weight_copy, the one the fused fp16 loop reads), cast once
after each change of the weights by the same conversion. A linear then
reads them through `_CopiedCast`, which stands where autocast's cast
stands in the graph:
- forward: the copy, whose values are the cast's to the bit;
- backward: the gradient cast to float32, which is what autocast's cast
  gives its parameter (`_to_copy_backward(grad, self.options())`,
  torch/csrc/autograd/FunctionsManual.cpp; tools/autograd/derivatives.yaml,
  `_to_copy`).
`RegionCasts` makes one such node per parameter in a block, where
autocast's cache makes one cast: a weight read twice in a block reads
one node, and the gradients of its two reads are added in float16 before
the cast back, as under autocast. A gradient of the parameters is then
the same bit for bit (tests/test_fp16_weights.py). The float32 weights
stay where they are: the gradient lands in their `.grad` as before.

`WesnothModel.autocast_with_copy` opens a block. It reads the copy only
where no enabled autocast encloses the block when it is entered: inside
one, autocast's cache can hold a cast made before the block or keep one
for after it, and the trunk then takes autocast's casts as it would
without this. The pass enters its block outside any autocast, and torch's
checkpoint recomputes it inside disabled ones (torch/utils/checkpoint.py,
`recompute_fn`). One nesting this does not see: an enabled autocast
around a disabled one around the block. No caller nests so.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


class _CopiedCast(torch.autograd.Function):
    """`param` (float32) in float16, its value `half`, a copy cast from it:
    autocast's cast with the value read instead of computed."""

    @staticmethod
    def forward(ctx, param: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
        # A gradient that never arrives stays undefined, as autocast's cast leaves it: no zeros are added.
        ctx.set_materialize_grads(False)
        return half

    @staticmethod
    def backward(ctx, grad: Optional[torch.Tensor]):
        return (None if grad is None else grad.to(torch.float32)), None


def linear_halves(encoder: nn.TransformerEncoder, copy) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """{id(parameter): (the parameter, its float16 value in the copy)} for
    each linear weight and bias of `encoder`, the value viewed in the
    parameter's shape. `copy`: the encoder's `PackedTrunkWeights` in
    float16. A value whose strides are not the parameter's is refused: the
    matrix product's backward picks its form by the weight's strides, and
    autocast's cast keeps the parameter's."""
    out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for param, value in copy.linears(encoder):
        half = value.view(param.shape)
        if half.stride() != param.stride():
            raise ValueError(f"the float16 copy of a {tuple(param.shape)} weight has strides {half.stride()}, "
                             f"the weight {param.stride()}")
        out[id(param)] = (param, half)
    return out


class RegionCasts:
    """One autocast block's float16 trunk weights (module docstring): called
    with a parameter of the trunk's linears, it returns what autocast's cast
    of it would be in the block, made once and kept for the block's later
    reads where autocast would keep its cast. The parameter itself where
    autocast would not cast it (autocast off, not float16, or the block
    closed: a recomputation torch runs after the block, in a block of its
    own, takes autocast's casts)."""

    def __init__(self, halves: Dict[int, Tuple[torch.Tensor, torch.Tensor]]):
        self._halves = halves
        self._made: Dict[int, torch.Tensor] = {}
        self.open = True

    def __call__(self, p: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if p is None or not self.open:
            return p
        device = p.device.type
        if not torch.is_autocast_enabled(device) or torch.get_autocast_dtype(device) != torch.float16:
            return p
        made = self._made.get(id(p))
        if made is not None:
            return made
        held, half = self._halves[id(p)]
        if held is not p:
            raise RuntimeError("the float16 copy was made from another parameter than the one the trunk reads")
        # Autocast keeps the cast of a float32 leaf that asks for a gradient, where its cache is on and
        # inference mode off, and makes a cast it keeps with the gradient on whatever the caller's mode
        # (aten/src/ATen/autocast_mode.cpp at v2.14.1, `cached_cast`).
        if (torch.is_autocast_cache_enabled() and p.requires_grad and p.is_leaf and not p._is_view()
                and not torch.is_inference_mode_enabled()):
            with torch.enable_grad():
                out = self._made[id(p)] = _CopiedCast.apply(p, half)
            return out
        return _CopiedCast.apply(p, half)

    def close(self) -> None:
        self.open = False
        self._made.clear()
