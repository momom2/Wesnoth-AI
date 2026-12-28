"""A network that reads a side's turn as one sequence (wesnoth_ai/turn_form.py)
behind the match server (tools/eval_inference_server.py).

The player (tools/turn_player.py) keeps the rows of its side's turn and sends,
at each decision, what the decision adds to them (turn_rows.TurnStep) with its
legality masks. The server keeps what later decisions read of the rows already
read (wesnoth_ai/turn_cache.py) and each game-side's memory (`TurnStore`), and
forwards the new rows alone. A turn's memory is written once it is over: with
the batch in which a request says so, or before the batch in which the
game-side's next turn begins. So a game is played as a pass over its whole
turns reads it. A player that keeps the
memories for that pass (tools/memory_log.py) asks for the one each turn reads.

A batch is launched and then finished (`LaunchedTurns`). What the store holds
is written by the device in the order of the launches, so the next batch may be
launched before the last one is finished (tools/serve_pipelined.py).
"""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from tools.serve_launched import WAIT_POLL_S, LaunchedBatch
from wesnoth_ai.byte_wire import decode_bundle, encode_bundle, encode_replies, raw_and_masks
from wesnoth_ai.host_copy import to_device
from wesnoth_ai.leaf_wire import ALL_FIELDS, _leaf_arrays
from wesnoth_ai.memory import MemoryBatch
from wesnoth_ai.model import autocast_dtype
from wesnoth_ai.turn_cache import ROWS_A_GAME, KeptTurn, TurnCache
from wesnoth_ai.turn_rows import TurnStep

_SCALARS = ("our_faction_id", "their_faction_id", "hex_subset", "n_units", "n_recruits", "n_hexes", "key", "number",
            "at", "log")


@dataclass(frozen=True)
class TurnAsk:
    """One decision asked of a turn-form server, in the place of a player's
    MemoryState: what it adds to its turn, the game-side's key (no two of a
    server's clients use the same), its turn's number and the decision's in
    the turn, the turns that are over as (key, number), of any game-side, and
    whether the reply is to carry the memory the turn reads."""
    step: TurnStep
    key: int
    number: int
    at: int
    over: Tuple[Tuple[int, int], ...] = ()
    log: bool = False


def encode_turn_request(items: Sequence[Tuple], prefix: Sequence[int] = ()) -> bytes:
    """The request of (RawEncoded, PackedMasks, TurnAsk) triples; the
    decision's whole observation stays with the player."""
    leaves = []
    for _, masks, ask in items:
        raw = ask.step.raw
        scalars = (int(raw.our_faction_id), int(raw.their_faction_id), int(bool(raw.hex_subset)), int(masks.n_units),
                   int(masks.n_recruits), int(masks.n_hexes), int(ask.key), int(ask.number), int(ask.at), int(ask.log))
        leaves.append((scalars, list(_leaf_arrays(raw, masks, None))
                       + [ask.step.hex_rows, ask.step.dead, np.array(ask.over, dtype=np.int64).reshape(-1)]))
    return encode_bundle(leaves, prefix)


def decode_turn_request(buf, offset: int = 0) -> List[Tuple]:
    """(PackedMasks, TurnAsk) per leaf of a message `encode_turn_request` wrote."""
    out = []
    for scalars, vals in decode_bundle(buf, len(_SCALARS), len(ALL_FIELDS) + 3, offset):
        raw, masks = raw_and_masks(scalars[:6], vals)
        step = TurnStep(raw=raw, hex_rows=vals[-3], dead=vals[-2])
        out.append((masks, TurnAsk(step=step, key=scalars[6], number=scalars[7], at=scalars[8],
                                   over=tuple(map(tuple, vals[-1].reshape(-1, 2).tolist())), log=bool(scalars[9]))))
    return out


@dataclass
class _Open:
    """One game-side: the connection it plays on, the store's row of its memory
    (0, the learned initial memory, until its first turn is over), its open
    turn and that turn's number."""
    cid: int
    row: int = 0
    turn: Optional[KeptTurn] = None
    number: int = 0


class TurnStore:
    """The open turns and the memories of every game-side, by key. Used by one
    serve thread. `games`: how many are in flight, for the first size of the
    tables (0: turn_cache.START_MB)."""

    def __init__(self, model, device: torch.device, max_keys: int = 64, games: int = 0):
        self.slots, self.d = int(model.memory_slots), int(model.d_model)
        self.device = device
        self.cache = TurnCache(model, device, rows=games * ROWS_A_GAME)
        self.states = torch.zeros(1 + int(max_keys), self.slots, self.d, device=device)
        self.states[0] = model.initial_memory(self.slots).detach().to(device)
        self._open: Dict[int, _Open] = {}
        self._free: List[int] = []                     # rows of `states` whose game-side has gone
        self._rows = 1
        self.released = 0

    def check(self, asks: Sequence[TurnAsk]) -> None:
        """Refuses a decision that does not follow on what is held, before
        anything of it changes."""
        for ask in asks:
            held = self._open.get(ask.key)
            if ask.at and (held is None or held.turn is None or (held.number, held.turn.decisions) != (ask.number, ask.at)):
                raise ValueError(f"decision {ask.at} of turn {ask.number} of a side of which this server holds " + (
                    "none" if held is None or held.turn is None else f"{held.turn.decisions} of turn {held.number}"))

    def take(self, cids: Sequence[int], asks: Sequence[TurnAsk]) -> Tuple[List[_Open], List[_Open]]:
        """(The game-sides of a batch that `check` passed, those whose turn a
        request says is over: their memories are to be written with the batch,
        `wrote`). A turn that begins while the side's last one is open waits
        for its memory: that one is closed first. A turn said to be over late,
        after the side's next one began, is not that one: the numbers tell
        them apart."""
        out = [self._open.setdefault(ask.key, _Open(cid)) for cid, ask in zip(cids, asks)]
        begins = [(held, ask) for held, ask in zip(out, asks) if ask.at == 0]
        first = [held for held, _ in begins if held.turn is not None]
        if first:
            self.wrote(first, self.cache.close([held.turn for held in first], self.read(first)))
        for held, ask in begins:
            held.turn, held.number = KeptTurn(), ask.number
        over = {key: held for ask in asks for key, number in ask.over
                if (held := self._open.get(key)) is not None and held.turn is not None and held.number == number}
        return out, list(over.values())

    def wrote(self, over: Sequence[_Open], written: torch.Tensor) -> None:
        """The turns `over` are closed and left `written`."""
        for held in over:
            held.turn = None
            held.row = held.row or self._row()
        self.states.index_copy_(0, self._index(over), written)

    def _row(self) -> int:
        if self._free:
            return self._free.pop()
        self._rows += 1
        if self._rows > self.states.shape[0]:
            grown = torch.zeros(2 * self._rows, self.slots, self.d, device=self.device)
            grown[:self.states.shape[0]] = self.states
            self.states = grown
        return self._rows - 1

    def _index(self, held: Sequence[_Open]) -> torch.Tensor:
        return to_device(torch.tensor([h.row for h in held], dtype=torch.int64), self.device)

    def read(self, held: Sequence[_Open]) -> MemoryBatch:
        return MemoryBatch(padded=self.states.index_select(0, self._index(held)), counts=[self.slots] * len(held))

    def release_connection(self, cid: int) -> None:
        """The connection's game-sides go (its game ended, or it closed)."""
        for key in [k for k, held in self._open.items() if held.cid == cid]:
            held = self._open.pop(key)
            if held.turn is not None:
                self.cache.drop(held.turn)
            if held.row:
                self._free.append(held.row)
            self.released += 1

    def summary(self) -> Dict[str, int]:
        return {"held": len(self._open), "rows": int(self.states.shape[0]), "kept_rows": self.cache.rows,
                "released": self.released}


@contextlib.contextmanager
def _through_the_turns():
    from tools.serve_loop import StateLost
    try:
        yield
    except Exception as e:
        raise StateLost("a batch failed on its way through the open turns") from e


@dataclass
class LaunchedTurns(LaunchedBatch):
    """A batch whose work is queued on the device (`launch_turns`)."""
    priors: "PendingPriors"                 # noqa: F821 -- wesnoth_ai/server_priors.py
    names: List[str]                        # the head outputs that came with them, in order
    actor_kind: np.ndarray
    sizes: List[Tuple[int, int, int]]
    begun: Dict[int, int]                   # by leaf that asked for the memory its turn reads: its place among them
    requests: Sequence = ()                 # what `complete` replies to, and each one's leaves
    leaves: Sequence[Sequence[Tuple]] = ()
    stats: Optional[Dict[str, float]] = None

    def wait(self) -> None:
        if self.priors.done is not None:
            while not self.priors.done.query():
                time.sleep(WAIT_POLL_S)

    def finish(self):
        """(an inference_seam.ServedBatch, by leaf the memory its turn reads,
        float16 [slots, d], where it was asked for)."""
        from tools.inference_seam import ServedBatch
        with _through_the_turns():
            compact, host = self.priors.finish()
            batch = ServedBatch(compact=compact, extras=dict(zip(self.names, host)), actor_kind=self.actor_kind,
                                sizes=self.sizes)
            return batch, {leaf: host[-1][n] for leaf, n in self.begun.items()}

    def complete(self) -> List[bytes]:
        from tools.serve_loop import STATUS_OK
        t0 = time.perf_counter()
        batch, kept = self.finish()
        t1 = time.perf_counter()
        replies, i = [], 0
        for r, of in zip(self.requests, self.leaves):
            wires = [(*batch.wire(b)[:-1], kept.get(b)) for b in range(i, i + len(of))]            # its memory last
            replies.append(encode_replies(wires, prefix=(r.rid, STATUS_OK), versions=[ask.at + 1 for _, ask in of]))
            i += len(of)
        _add(self.stats, t_finish=t1 - t0, t_wire=time.perf_counter() - t1)
        return replies


def _add(stats: Optional[Dict[str, float]], **seconds: float) -> None:
    for key, s in seconds.items() if stats is not None else ():
        stats[key] = stats.get(key, 0.0) + s


def launch_turns(server, store: TurnStore, cids: Sequence[int], asks: Sequence[TurnAsk], packs: Sequence,
                 event: bool = False) -> LaunchedTurns:
    """One batch of decisions, `asks` with their masks `packs`, on its way
    through the device; `event`: another may be launched before it is finished.
    A decision that does not follow, or an observation the encoder refuses,
    fails with nothing changed. A failure after that, up to the batch's end,
    leaves turns half read, of this batch's sides and of those it closed:
    StateLost."""
    from wesnoth_ai.server_priors import start_priors
    model, device, low = server._model, server._device, server._use_bf16()
    begins = [i for i, ask in enumerate(asks) if ask.at == 0]
    store.check(asks)
    with torch.no_grad():
        with model.autocast_with_copy(device.type, autocast_dtype(model) if low else None, low):
            streams = server._encoder.encode_from_raw_embedded([ask.step.raw for ask in asks], device=device)
            with _through_the_turns():
                held, over = store.take(cids, asks)
                memory = store.read([held[i] for i in begins]) if begins else None
                out, written = store.cache.decide(streams, [h.turn for h in held], [ask.step for ask in asks], memory,
                                                  [h.turn for h in over], store.read(over) if over else None)
                if over:
                    store.wrote(over, written)
        with _through_the_turns():
            out = out.float32()
            names = [n for n in ("value", "value_logits", "cliffness", "moves_left") if getattr(out, n) is not None]
            begun = {i: n for n, i in enumerate(begins) if asks[i].log}
            extras = [getattr(out, n) for n in names] + ([memory.padded.to(torch.float16)] if begun else [])
            return LaunchedTurns(priors=start_priors(out, list(packs), extras, event=event), names=names,
                                 actor_kind=np.asarray(out.actor_kind.cpu()), sizes=[tuple(s) for s in out.sizes],
                                 begun=begun)


def serve_turns(server, store: TurnStore, cids: Sequence[int], asks: Sequence[TurnAsk], packs: Sequence):
    """`launch_turns`, finished."""
    return launch_turns(server, store, cids, asks, packs).finish()


def turn_launch_fn(server, store: TurnStore, event: bool = True) -> Callable:
    """The overlapping service's launch_fn for a turn-form network
    (tools/serve_pipelined.py)."""
    from tools.serve_loop import REQUEST_HEAD_BYTES

    def launch(requests, stats=None) -> LaunchedTurns:
        t0 = time.perf_counter()
        leaves = [decode_turn_request(r.message, REQUEST_HEAD_BYTES) for r in requests]
        t1 = time.perf_counter()
        batch = launch_turns(server, store, [r.cid for r, of in zip(requests, leaves) for _ in of],
                             [ask for of in leaves for _, ask in of], [masks for of in leaves for masks, _ in of], event)
        batch.requests, batch.leaves, batch.stats = requests, leaves, stats
        _add(stats, t_decode=t1 - t0, t_launch=time.perf_counter() - t1)
        return batch

    return launch


def turn_infer_fn(server, store: TurnStore) -> Callable:
    """The service's infer_fn for a turn-form network: one reply message a
    request (tools/serve_loop.InferenceService)."""
    launch = turn_launch_fn(server, store, event=False)
    return lambda requests, stats=None: launch(requests, stats).complete()
