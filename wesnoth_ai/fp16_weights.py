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
the cast back, as under autocast. The float32 weights stay where they
are: the gradient lands in their `.grad` as before.

Where this is autocast's gradient to the bit. Autocast's cache lives until
its count of open blocks comes back to 0, and every block counts, enabled
or not, of any device (`__enter__` raises the count for each). A block
opened at count 0 is the cache's whole life, so one node a block is one
cast a block. Inside another block the cache can hold a cast from before
the block and keep it for after, so autocast reads one cast in several
blocks where the copy would make a node in each. A graph that is kept
then adds those blocks' gradients in float32 where autocast adds them in
float16, and they differ (tests/test_fp16_weights.py, "inside a disabled
autocast"). So `copy_block` reads the copy only:
- where the block opens at count 0, as the pass's step does (`_step` is
  entered outside any autocast);
- or inside a backward, where torch's checkpoint recomputes a step: in
  autocast blocks of its own (torch/utils/checkpoint.py, `recompute_fn`),
  but the graph it builds there is thrown away; only the tensors it saves
  for the backward are kept, and their values are the casts'.
Anywhere else the trunk takes autocast's casts. Taken on trust: a block
opened inside a backward is a checkpoint's recomputation. A forward run
from a backward hook and differentiated again would not be one; nothing
here runs one.
"""
from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Callable, Dict, Iterator, Optional, Tuple

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from wesnoth_ai.packed_trunk import PackedTrunkWeights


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


def autocast_nesting() -> int:
    """How many autocast blocks are open around the caller, enabled or not,
    of any device. Torch keeps the count, one per thread, and reads it only
    by moving it: it is moved up and back down here, and only a block's
    `__exit__` acts on it (clearing the cache at 0)."""
    depth = torch.autocast_increment_nesting() - 1
    torch.autocast_decrement_nesting()
    return depth


def reads_copy(device_type: str, dtype: Optional[torch.dtype], enabled: bool) -> bool:
    """Whether in a block `torch.autocast(device_type, dtype, enabled)`
    opened here the copy gives the trunk autocast's values and gradient to
    the bit (module docstring)."""
    if not enabled or dtype != torch.float16 or torch.is_autocast_enabled(device_type):
        return False
    # The autograd engine's graph task: -1 outside a backward. Torch's checkpoint keys its recomputations by it
    # (torch/utils/checkpoint.py, `unpack_hook`), on whichever thread the backward runs them.
    return autocast_nesting() == 0 or torch._C._current_graph_task_id() != -1


def linear_halves(encoder: nn.TransformerEncoder,
                  copy: "PackedTrunkWeights") -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """{id(parameter): (the parameter, its float16 value in the copy)} for
    each linear weight and bias of `encoder`, the value viewed in the
    parameter's shape. `copy`: the encoder's `PackedTrunkWeights` in
    float16, which keeps the result until it is made again (`halves`). A
    value whose strides are not the parameter's is refused: the matrix
    product's backward picks its form by the weight's strides, and
    autocast's cast keeps the parameter's."""
    if copy.halves is None:
        out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for param, value in copy.linears(encoder):
            half = value.view(param.shape)
            if half.stride() != param.stride():
                raise ValueError(f"the float16 copy of a {tuple(param.shape)} weight has strides {half.stride()}, "
                                 f"the weight {param.stride()}")
            out[id(param)] = (param, half)
        copy.halves = out
    return copy.halves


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


@contextlib.contextmanager
def copy_block(device_type: str, dtype: Optional[torch.dtype], enabled: bool, encoder: nn.TransformerEncoder,
               fresh_copy: Callable[[], "PackedTrunkWeights"]) -> Iterator[Optional[RegionCasts]]:
    """torch.autocast(device_type, dtype, enabled), yielding the block's
    `RegionCasts` where the trunk reads the copy in it (`reads_copy`), None
    where it takes autocast's casts. `fresh_copy()` gives the float16 copy
    of `encoder`'s weights as they stand."""
    reads = reads_copy(device_type, dtype, enabled)
    with torch.autocast(device_type, dtype=dtype, enabled=enabled):
        if not reads:
            yield None
            return
        casts = RegionCasts(linear_halves(encoder, fresh_copy()))
        try:
            yield casts
        finally:
            casts.close()
