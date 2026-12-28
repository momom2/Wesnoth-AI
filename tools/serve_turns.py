"""A network that reads a side's turn as one sequence (wesnoth_ai/turn_form.py)
behind the match server (tools/eval_inference_server.py).

The player (tools/turn_player.py) keeps the rows of its side's turn and sends,
at each decision, what the decision adds to them (turn_rows.TurnStep) with its
legality masks; the server keeps the steps of every open turn and each
game-side's memory (`TurnStore`). A decision is answered by one forward over
its turn so far, whose closing block writes the memory the turn would leave if
it ended there; the next turn of the game-side reads what its last decision
wrote. So a game is played as a pass over its whole turns reads it.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch

from wesnoth_ai.byte_wire import decode_bundle, encode_bundle, encode_replies, raw_and_masks
from wesnoth_ai.host_copy import to_device
from wesnoth_ai.leaf_wire import ALL_FIELDS, _leaf_arrays
from wesnoth_ai.memory import MemoryBatch
from wesnoth_ai.model import autocast_dtype
from wesnoth_ai.turn_form import layout_of, turn_index
from wesnoth_ai.turn_rows import TurnRows, TurnStep, rows_of

_SCALARS = ("our_faction_id", "their_faction_id", "hex_subset", "n_units", "n_recruits", "n_hexes", "key", "at")


@dataclass(frozen=True)
class TurnAsk:
    """One decision asked of a turn-form server, in the place of a player's
    MemoryState: what it adds to its turn, the game-side's key among its
    client's, and the decision's number in the turn."""
    step: TurnStep
    key: int
    at: int


def encode_turn_request(items: Sequence[Tuple], prefix: Sequence[int] = ()) -> bytes:
    """The request of (RawEncoded, PackedMasks, TurnAsk) triples; the
    decision's whole observation stays with the player."""
    leaves = []
    for _, masks, ask in items:
        raw = ask.step.raw
        scalars = (int(raw.our_faction_id), int(raw.their_faction_id), int(bool(raw.hex_subset)), int(masks.n_units),
                   int(masks.n_recruits), int(masks.n_hexes), int(ask.key), int(ask.at))
        leaves.append((scalars, list(_leaf_arrays(raw, masks, None)) + [ask.step.hex_rows, ask.step.dead]))
    return encode_bundle(leaves, prefix)


def decode_turn_request(buf, offset: int = 0) -> List[Tuple]:
    """(PackedMasks, TurnAsk) per leaf of a message `encode_turn_request` wrote."""
    out = []
    for scalars, vals in decode_bundle(buf, len(_SCALARS), len(ALL_FIELDS) + 2, offset):
        raw, masks = raw_and_masks(scalars[:6], vals)
        step = TurnStep(raw=raw, hex_rows=vals[-2], dead=vals[-1])
        out.append((masks, TurnAsk(step=step, key=scalars[6], at=scalars[7])))
    return out


@dataclass
class _Open:
    """One game-side: the steps of its open turn, the row of the store its
    turn's memory is read from (0: the learned initial memory) and the one
    its decisions write."""
    write: int
    other: int
    read: int = 0
    steps: List[TurnStep] = field(default_factory=list)


class TurnStore:
    """The open turns and the memories of every game-side, by connection and
    key. Used by one serve thread."""

    def __init__(self, model, device: torch.device, max_keys: int = 64):
        self.slots, self.d = int(model.memory_slots), int(model.d_model)
        self.device = device
        self.states = torch.zeros(1 + 2 * int(max_keys), self.slots, self.d, device=device)
        self.states[0] = model.initial_memory(self.slots).detach().to(device)
        self._open: Dict[Tuple[int, int], _Open] = {}
        self._free: List[int] = []                     # the first of each free pair of rows
        self._rows = 1
        self.released = 0

    def take(self, cids: Sequence[int], asks: Sequence[TurnAsk]) -> List[_Open]:
        """The game-sides of a batch, each one's turn with the asked decision
        added. A turn's first decision closes the turn before it, whose
        memory it reads."""
        out = []
        for cid, ask in zip(cids, asks):
            held = self._open.get((cid, ask.key))
            if ask.at == 0:
                if held is None:
                    first = self._free.pop() if self._free else self._pair()
                    held = self._open[(cid, ask.key)] = _Open(write=first, other=first + 1)
                else:
                    held.read, held.write, held.other = held.write, held.other, held.write
                held.steps = []
            elif held is None or len(held.steps) != ask.at:
                raise ValueError(f"decision {ask.at} of a turn of which this server holds "
                                 f"{'nothing' if held is None else f'{len(held.steps)} decisions'}")
            held.steps.append(ask.step)
            out.append(held)
        return out

    def _pair(self) -> int:
        first = self._rows
        self._rows += 2
        if self._rows > self.states.shape[0]:
            grown = torch.zeros(2 * self._rows, self.slots, self.d, device=self.device)
            grown[:self.states.shape[0]] = self.states
            self.states = grown
        return first

    def read(self, held: Sequence[_Open]) -> MemoryBatch:
        rows = to_device(torch.tensor([h.read for h in held], dtype=torch.int64), self.device)
        return MemoryBatch(padded=self.states.index_select(0, rows), counts=[self.slots] * len(held))

    def write(self, held: Sequence[_Open], written: torch.Tensor) -> None:
        rows = to_device(torch.tensor([h.write for h in held], dtype=torch.int64), self.device)
        self.states.index_copy_(0, rows, written.float())

    def release_connection(self, cid: int) -> None:
        """The connection's game-sides go (its game ended, or it closed)."""
        for key in [k for k in self._open if k[0] == cid]:
            held = self._open.pop(key)
            self._free.append(min(held.write, held.other))
            self.released += 1

    def summary(self) -> Dict[str, int]:
        return {"held": len(self._open), "rows": int(self.states.shape[0]), "released": self.released}


def serve_turns(server, store: TurnStore, held: Sequence[_Open], packs: Sequence):
    """One forward over the turns `held`, each answered at its last decision
    (an inference_seam.ServedBatch), their memories written into `store`."""
    from tools.inference_seam import ServedBatch
    from wesnoth_ai.server_priors import start_priors
    model, device = server._model, server._device
    turns: List[TurnRows] = [rows_of(h.steps) for h in held]
    with torch.no_grad():
        layout = layout_of(turns, store.slots, last_only=True)
        streams = server._encoder.encode_from_raw_embedded([r for t in turns for r in t.raws], device=device)
        index = turn_index(layout, device)
        memory = store.read(held)
        if server._use_bf16():
            with torch.autocast("cuda", dtype=autocast_dtype(model)):
                out, written = model.forward_turns(streams, index, memory)
        else:
            out, written = model.forward_turns(streams, index, memory)
        out = out.float32()
        names = [n for n in ("value", "value_logits", "cliffness", "moves_left") if getattr(out, n) is not None]
        pending = start_priors(out, list(packs), [getattr(out, n) for n in names])
        store.write(held, written)
        compact, host = pending.finish()
    return ServedBatch(compact=compact, extras=dict(zip(names, host)), actor_kind=np.asarray(out.actor_kind.cpu()),
                       sizes=[tuple(s) for s in out.sizes])


def turn_infer_fn(server, store: TurnStore) -> Callable:
    """The service's infer_fn for a turn-form network: one reply message a
    request (tools/serve_loop.InferenceService)."""
    from tools.serve_loop import REQUEST_HEAD_BYTES, STATUS_OK

    def infer(requests, stats=None):
        t0 = time.perf_counter()
        leaves = [decode_turn_request(r.message, REQUEST_HEAD_BYTES) for r in requests]
        asks = [ask for of in leaves for _, ask in of]
        held = store.take([r.cid for r, of in zip(requests, leaves) for _ in of], asks)
        t1 = time.perf_counter()
        batch = serve_turns(server, store, held, [masks for of in leaves for masks, _ in of])
        t2 = time.perf_counter()
        replies, i = [], 0
        for r, of in zip(requests, leaves):
            replies.append(encode_replies([batch.wire(b) for b in range(i, i + len(of))], prefix=(r.rid, STATUS_OK),
                                          versions=[ask.at + 1 for _, ask in of]))
            i += len(of)
        if stats is not None:
            for key, seconds in (("t_decode", t1 - t0), ("t_forward", t2 - t1), ("t_wire", time.perf_counter() - t2)):
                stats[key] = stats.get(key, 0.0) + seconds
        return replies

    return infer
