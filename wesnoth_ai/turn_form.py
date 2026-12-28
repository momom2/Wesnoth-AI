"""The network that reads a side's turn as one sequence: its rows on the device
(the rows' order is wesnoth_ai/turn_rows.py's, which row sees which
wesnoth_ai/turn_attention.py's, the forward `WesnothModel.forward_turns`).

The network is the one that reads each decision alone, layer for layer and
head for head: at a turn's first decision the two compute the same thing, and
a turn-form network can start from the other's weights. It has one table more,
the vector a row takes by its age (turn_rows.AGE_*): entered with the turn's
first decision, with a later one, or with the closing block, after which the
turn's memory is written.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from wesnoth_ai.attention_distance import DistanceTerm, stream_places
from wesnoth_ai.hex_refresh import HexRefresh
from wesnoth_ai.host_copy import to_device
from wesnoth_ai.memory import MemoryBatch
from wesnoth_ai.model_output import ActorKind, TokenKind
from wesnoth_ai.packed_trunk import EmbeddedStreams
from wesnoth_ai.tables import look_up
from wesnoth_ai.turn_rows import N_AGES, NEAR, TurnBuilder, TurnLayout, TurnRows, turn_layout


@dataclass
class TurnHeadIndex:
    """Where the heads read each decision's rows in the trunk's outputs of the
    rows that enter with the decisions (int64 views on the device but for the
    kinds and sizes)."""
    actor: torch.Tensor                 # [n * A_max]
    glob: torch.Tensor                  # [n]
    start: torch.Tensor                 # [n] the first of the rows that enter with the decision
    count: torch.Tensor                 # [n] how many the hexes read of them (hex_refresh.py): none at a turn's first one
    most: int                           # the largest count
    actor_kind: torch.Tensor            # [n, A_max], on the host
    sizes: List[Tuple[int, int, int]]
    A_max: int
    H_max: int
    hex_at: Optional[torch.Tensor] = None       # [hex rows] each one's offset
    hex_row: Optional[torch.Tensor] = None      # [n * H_max] each hex's row in force, by its number in hex_at


@dataclass
class TurnIndex:
    """A TurnLayout on the compute device (int64 views of one buffer; the
    offsets and the lives int32, as the kernels read them). The trunk reads
    it as it reads a packed_trunk.PackedIndex."""
    src: torch.Tensor
    kind: torch.Tensor
    age: torch.Tensor
    life: torch.Tensor
    cu_seqlens: torch.Tensor
    cu_host: List[int]
    max_len: int
    closing: Optional[torch.Tensor]
    heads: Optional[TurnHeadIndex]
    kept: Optional[object] = None           # a turn_cache.TurnCache's rows, which the new ones read besides


def turn_index(layout: TurnLayout, device: torch.device) -> TurnIndex:
    """One host-to-device copy of every array of `layout`, split into views."""
    closing = layout.closing if layout.closing is not None else np.zeros(0, dtype=np.int64)
    parts = [layout.src, layout.kind, layout.age, layout.life.astype(np.int64), layout.cu_seqlens, closing,
             layout.actor, layout.glob, layout.fresh_start, layout.fresh_count, layout.hex_at, layout.hex_row]
    flat = to_device(torch.from_numpy(np.concatenate(parts)), device)
    src, kind, age, life, cu, close, actor, glob, start, count, hex_at, hex_row = torch.split(flat, [len(p) for p in parts])
    heads = TurnHeadIndex(actor=actor, glob=glob, start=start, count=count, most=int(layout.fresh_count.max()),
                          actor_kind=torch.from_numpy(layout.actor_kind), sizes=layout.sizes, A_max=layout.A_max,
                          H_max=layout.H_max, hex_at=hex_at, hex_row=hex_row)
    return TurnIndex(src=src, kind=kind, age=age, life=life.to(torch.int32), cu_seqlens=cu.to(torch.int32),
                     cu_host=layout.cu_seqlens.tolist(), max_len=layout.max_len,
                     closing=close if layout.closing is not None else None, heads=heads)


def layout_of(turns: Sequence[TurnRows], slots: int, closing: bool = True, last_only: bool = False) -> TurnLayout:
    """`turn_rows.turn_layout` with the model's tables of kinds."""
    return turn_layout(turns, slots, TokenKind, ActorKind, closing=closing, last_only=last_only)


def turn_form_of(ck: Dict, near: int = NEAR, refresh: bool = False) -> Dict:
    """The checkpoint as a turn-form network's: `ck` itself if it is one,
    else its weights with the ages' vectors at zero, which computes at a
    turn's first decision what `ck` computes. `near`: how far from a unit
    that changed the hexes are read again; `refresh`: with the layer that
    brings the hexes up to date (hex_refresh.py), which adds nothing yet."""
    if ck.get("turn_form"):
        return ck
    d = int(ck["arch"]["d_model"])
    state = dict(ck["model_state"])
    state["turn_age_embed.weight"] = torch.zeros(N_AGES, d)
    if refresh:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            layer = HexRefresh(d, int(ck["arch"]["num_heads"]))
        state.update({f"hex_refresh.{k}": v for k, v in layer.state_dict().items()})
    return {**ck, "model_state": state, "turn_form": int(near), "hex_refresh": bool(refresh)}


def whole_turn(raws: Sequence, near: int) -> TurnRows:
    """The rows of a turn whose decisions are all known; `near`: the
    network's `turn_form`."""
    builder = TurnBuilder(near)
    for raw in raws:
        builder.add(raw)
    return builder.rows()


def turn_tokens(model, streams: EmbeddedStreams, index: TurnIndex,
                memory: Optional[MemoryBatch]) -> Tuple[torch.Tensor, Optional[DistanceTerm]]:
    """The packed rows as the first layer reads them [total, d], and the
    distance term of a network that has one. `streams`: the staged rows of
    the turns' decisions, embedded (each decision's own new hexes, units,
    recruits and sightings, a global row each); `memory`: what each turn
    reads, the same slots for every turn (None: no turn begins among the rows,
    turn_cache.py)."""
    tokens = streams.tokens
    if memory is not None:
        if any(k != memory.K_max for k in memory.counts):
            raise ValueError("the turns of a batch read the same number of memory slots")
        before = tokens.shape[0] - len(streams.sizes) - 1      # but the global rows and the end_turn row
        held = model.slot_memory.tokens(memory).reshape(-1, model.d_model)
        tokens = torch.cat([tokens[:before], held.to(tokens.dtype), tokens[before:]])
    x = look_up(tokens, index.src) + model.token_kind_embed(index.kind) + model.turn_age_embed(index.age)
    if not model.attention_distance:
        return x, None
    if streams.positions is None:
        raise ValueError("a network with the distance term needs the staged batch's position fields")
    places = stream_places(streams.positions, streams.sizes, streams.sighting_counts, tokens.shape[0])
    return x, DistanceTerm(model.distance_table, places.index_select(0, index.src))
