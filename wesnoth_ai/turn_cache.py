"""A player's open turns on the device: what is kept of the rows already read.

`WesnothModel.forward_turns` reads whole turns. A player asks for one decision
at a time, and nothing a row reads comes after it: the rows of the earlier
decisions stay as they were computed. So a decision forwards the rows that
enter with it alone (about 100, where the board has 460), against what was kept
of the others: their keys and values at every layer, and what the heads read of
the hexes in force. The answer is the one the whole turn's forward gives
(tests/test_turn_form.py).

`TurnCache` keeps the rows of many turns in one table, a block a turn. The
rows that enter with a decision take the places of those that stop counting
with it, so a turn's block stays about as large as its board. Of a hex row's
output the table keeps what the heads read of it (turn_form.hex_reads), and of
the other rows' nothing: they leave with the next decision. A new row reads
its turn's places that hold a row, by their list (wesnoth_ai/hip_turns.py).

A turn's memory is written once the turn is over: the closing block's rows take
the memory rows' places and read all that was in force after the last decision.
They go through with the next decisions of other turns (`decide`), or by
themselves where a decision waits for that memory (`close`).

The larger network's rows take 51 KB each, a game's open turn about 40 MB.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from wesnoth_ai.attention_distance import NO_PLACE_CODE, DistanceTerm
from wesnoth_ai.hip_turns import hip_turn_applies, hip_turn_attention_cached, kept_blocks, told
from wesnoth_ai.host_copy import to_device
from wesnoth_ai.memory import MemoryBatch
from wesnoth_ai.model_output import ActorKind, TokenKind
from wesnoth_ai.packed_trunk import _exclusive_cumsum, _ragged_arange, _segment_sources, packed_trunk
from wesnoth_ai.turn_attention import reference_cached_attention
from wesnoth_ai.turn_form import TurnHeadIndex, TurnIndex, hex_reads, turn_tokens
from wesnoth_ai.turn_rows import AGE_CLOSING, AGE_FIRST, AGE_LATER, TurnStep

log = logging.getLogger("turn_cache")

# The places a turn's block has beyond its first decision's rows: enemies come into sight and hexes with them.
SPARE = 96
# The rows the table starts with for each game in flight, about one open turn's, or its memory in MB where their number
# is not known. It grows by half when a block does not fit: once where a server plays both sides of its games.
ROWS_A_GAME = 600
START_MB = 640
_NONE = np.zeros(0, dtype=np.int64)


@dataclass
class KeptTurn:
    """One open turn (host side). A place is a row's number in the turn's
    block, `start` + place its row in the cache's tables."""
    start: int = 0
    room: int = 0
    used: int = 0                                                       # the places that were ever taken
    decisions: int = 0
    free: np.ndarray = field(default_factory=lambda: _NONE)             # the places below `used` that hold no row
    memory: np.ndarray = field(default_factory=lambda: _NONE)           # the memory rows' places
    passing: np.ndarray = field(default_factory=lambda: _NONE)          # those of the rows the next decision replaces
    hexes: np.ndarray = field(default_factory=lambda: _NONE)            # by hex row of the turn, in order of entry


class _Blocks:
    """The free stretches of a table's rows, first fit."""

    def __init__(self, rows: int):
        self.free: List[Tuple[int, int]] = [(0, rows)]                  # (first row, rows), by first row

    def take(self, n: int) -> Optional[int]:
        for i, (at, room) in enumerate(self.free):
            if room >= n:
                self.free[i:i + 1] = [(at + n, room - n)] if room > n else []
                return at
        return None

    def give(self, at: int, n: int) -> None:
        if n:
            stretches: List[Tuple[int, int]] = []
            for a, m in sorted([*self.free, (at, n)]):
                if stretches and sum(stretches[-1]) == a:
                    stretches[-1] = (stretches[-1][0], stretches[-1][1] + m)
                else:
                    stretches.append((a, m))
            self.free = stretches


class _Kept:
    """What a forward's attentions read beside the new rows (TurnIndex.kept):
    the n-th call is the n-th layer's. `rows`: where the new rows are kept;
    `lists`: for each turn the kept rows in force, the new ones among them."""

    def __init__(self, cache: "TurnCache", rows: torch.Tensor, lists: Sequence[np.ndarray]):
        self.cache, self.rows, self.lists = cache, rows, lists
        self.layer = 0
        self.blocks = None                              # the kernels' of `lists`, made at the first layer

    def attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, index: TurnIndex,
               distance: Optional[DistanceTerm]) -> torch.Tensor:
        keys, values = self.cache._layer(self.layer, k)
        self.layer += 1
        keys.index_copy_(0, self.rows, k)
        values.index_copy_(0, self.rows, v)
        term = () if distance is None else (distance.table, distance.places, self.cache.places)
        if not hip_turn_applies(q.device, q.dtype, q.shape[-1], distance is not None):
            return reference_cached_attention(q, keys, values, index.cu_host, self.lists, *term)
        if self.blocks is None:
            self.blocks, = told([kept_blocks(index.cu_host, self.lists, q.shape[-1])], q.device)
        return hip_turn_attention_cached(q, keys, values, self.blocks, *term)


class TurnCache:
    """The kept rows of open turns (module docstring)."""

    def __init__(self, model, device: torch.device, rows: Optional[int] = None):
        self.model, self.device = model, device
        # A row's keys and values at every layer, and at most two vectors that the heads read, in float16.
        self.rows = int(rows or START_MB * 2 ** 20 // ((2 * len(model.encoder.layers) + 2) * 2 * model.d_model))
        self.keys: List[torch.Tensor] = []              # a layer's, [rows, heads, head_dim], made at its first use
        self.values: List[torch.Tensor] = []
        self.reads: Optional[torch.Tensor] = None       # [rows, width], the hex rows' (turn_form.hex_reads)
        self.places = (torch.full((self.rows,), NO_PLACE_CODE, dtype=torch.int32, device=device)
                       if model.attention_distance else None)
        self._held = np.zeros(self.rows, dtype=bool)    # the places that hold a row in force
        self._blocks = _Blocks(self.rows)

    # ---- the tables --------------------------------------------------------
    def _layer(self, layer: int, like: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """A layer's keys and values, in the type `like` was computed in."""
        if layer == len(self.keys):
            for held in (self.keys, self.values):
                held.append(torch.empty((self.rows, *like.shape[1:]), dtype=like.dtype, device=self.device))
        return self.keys[layer], self.values[layer]

    def _tables(self) -> List[torch.Tensor]:
        return [*self.keys, *self.values, *(t for t in (self.reads, self.places) if t is not None)]

    def _block(self, n: int) -> int:
        """The first row of a free block of `n`; the table grows until one fits."""
        while (at := self._blocks.take(n)) is None:
            old, more = self.rows, max(n, self.rows // 2)
            self.rows += more
            # One table after the other, each old one given back before the next: the device never holds two of all.
            for held in (self.keys, self.values):
                for layer in range(len(held)):
                    held[layer] = self._grown(held[layer])
            self.reads = None if self.reads is None else self._grown(self.reads)
            self.places = None if self.places is None else self._grown(self.places)
            self._held = np.concatenate([self._held, np.zeros(more, dtype=bool)])
            self._blocks.give(old, more)
            log.info("the kept rows' tables grew from %d to %d rows", old, self.rows)
        return at

    def _grown(self, t: torch.Tensor) -> torch.Tensor:
        new = torch.empty((self.rows, *t.shape[1:]), dtype=t.dtype, device=t.device)
        new[:t.shape[0]] = t
        if t.is_cuda:
            torch.cuda.empty_cache()                        # the table before this one
        return new

    def drop(self, turn: KeptTurn) -> None:
        """The turn's rows go."""
        self._held[turn.start:turn.start + turn.room] = False
        self._blocks.give(turn.start, turn.room)
        turn.room = turn.used = 0

    def _make_room(self, wants: Sequence[Tuple[KeptTurn, int]]) -> None:
        """Every turn a block of the rows it wants at least; one that has
        rows already takes them along."""
        moves = []
        for turn, n in wants:
            if n > turn.room:
                old, had = turn.start, turn.room
                room = n + SPARE
                turn.start, turn.room = self._block(room), room
                self._held[turn.start:turn.start + turn.used] = self._held[old:old + turn.used]
                self._held[turn.start + turn.used:turn.start + room] = False
                if had:
                    self._held[old:old + had] = False
                    self._blocks.give(old, had)
                    moves.append((old, turn.start, turn.used))
        if moves:
            # Read whole before anything is written: a block may have been given to another turn of this batch.
            old, new = (to_device(torch.from_numpy(np.concatenate([m[j] + np.arange(m[2]) for m in moves])), self.device)
                        for j in (0, 1))
            for t in self._tables():
                t.index_copy_(0, new, t.index_select(0, old))

    # ---- one forward of new rows -------------------------------------------
    def _places_for(self, turn: KeptTurn, gone: np.ndarray, n: int) -> np.ndarray:
        """`n` places of the turn's block for new rows, those of the rows
        `gone` first. The block has the room (`_make_room`)."""
        self._held[turn.start + gone] = False
        free = np.concatenate([turn.free, gone])
        more = max(0, n - len(free))
        taken = np.concatenate([free[:n], np.arange(turn.used, turn.used + more)])
        turn.free, turn.used = free[n:], turn.used + more
        self._held[turn.start + taken] = True
        return taken

    def _forward(self, turns: Sequence[KeptTurn], places: Sequence[np.ndarray], longs: Sequence[np.ndarray],
                 tokens_of) -> torch.Tensor:
        """The trunk's outputs of the new rows, which lie at `places` of
        `turns`. `longs`: further int64 arrays the caller wants on the device;
        `tokens_of(index, *longs)`: the rows as the first layer reads them,
        and their distance term."""
        lengths = np.array([len(p) for p in places], dtype=np.int64)
        cu = _exclusive_cumsum(lengths)
        longs = [np.concatenate([t.start + p for t, p in zip(turns, places)]), cu, *longs]
        rows, cu_d, *longs = torch.split(to_device(torch.from_numpy(np.concatenate(longs)), self.device),
                                         [len(x) for x in longs])
        lists = [t.start + np.flatnonzero(self._held[t.start:t.start + t.used]) for t in turns]
        index = TurnIndex(src=None, kind=None, age=None, life=None, cu_seqlens=cu_d.to(torch.int32), cu_host=cu.tolist(),
                          max_len=int(lengths.max()), closing=None, heads=None, kept=_Kept(self, rows, lists))
        x, distance = tokens_of(index, *longs)
        if distance is not None:
            self.places.index_copy_(0, rows, distance.places)
        return packed_trunk(self.model.encoder, x, index, distance, **self.model._trunk_options())

    # ---- the player's calls ------------------------------------------------
    @torch.no_grad()
    def decide(self, streams, turns: Sequence[KeptTurn], steps: Sequence[TurnStep], memory: Optional[MemoryBatch],
               over: Sequence[KeptTurn] = (), over_read: Optional[MemoryBatch] = None):
        """(The outputs of one decision of each of `turns`, in their order,
        `close`'s memories of the turns `over`, None without any). `steps`:
        what each decision adds to its turn; `streams`: the steps' rows
        embedded, in the same order; `memory`: what the turns that begin here
        read, in their order (None: none begins). `over`: other turns, over
        now, `over_read` what each of them read."""
        n, k = len(turns), 0 if memory is None else memory.K_max
        first = np.array([t.decisions == 0 for t in turns])
        raws = [s.raw for s in steps]
        counts = np.array([[len(r.hex_xs), len(r.unit_xs), len(r.recruit_type_ids),
                            0 if r.sight_type_ids is None else len(r.sight_type_ids), k * f, 1, 1]
                           for r, f in zip(raws, first)], dtype=np.int64)
        gone = [np.concatenate([t.passing, t.hexes[s.dead]]) for t, s in zip(turns, steps)]
        lengths = counts.sum(axis=1)
        self._make_room([(t, t.used + max(0, int(m) - len(t.free) - len(g)))
                         for t, m, g in zip(turns, lengths, gone)])

        # Each row's place in the stream order: the decisions' hexes, units, recruits and sightings, a block of memory
        # rows for each turn that begins, the global rows, the end_turn row (turn_form.turn_tokens).
        source = np.empty_like(counts)
        base = 0
        for j in range(4):
            source[:, j] = base + _exclusive_cumsum(counts[:, j])[:-1]
            base += int(counts[:, j].sum())
        source[:, 4] = base + (np.cumsum(first) - 1) * k
        base += int(first.sum()) * k
        source[:, 5], source[:, 6] = base + np.arange(n), base + n
        kinds = np.array([TokenKind.HEX, TokenKind.UNIT, TokenKind.RECRUIT, TokenKind.SIGHTING, TokenKind.MEMORY,
                          TokenKind.GLOBAL, TokenKind.END_TURN], dtype=np.int64)

        A_max = int((counts[:, 1] + counts[:, 2]).max()) + 1
        H = [len(s.hex_rows) for s in steps]
        starts = _exclusive_cumsum(lengths)[:-1]                     # each decision's rows among the new ones
        actor = np.repeat((starts + lengths - 1)[:, None], A_max, axis=1)
        actor_kind = np.full((n, A_max), ActorKind.END_TURN, dtype=np.int64)
        places, hexes, entered = [], np.zeros((n, max(H)), dtype=np.int64), []
        for i, (t, s, g) in enumerate(zip(turns, steps, gone)):
            t.hexes[s.dead] = -1
            h, u, r, sightings, m = counts[i, :5].tolist()
            taken = self._places_for(t, g, int(lengths[i]))
            t.hexes = np.concatenate([t.hexes, taken[:h]])
            entered.append(t.start + taken[:h])
            if first[i]:
                t.memory = taken[h + u + r + sightings:][:m]
            t.passing = np.concatenate([taken[h:h + u + r + sightings], taken[-2:]])
            t.decisions += 1
            in_force = t.hexes[s.hex_rows]
            if len(in_force) and in_force.min() < 0:
                raise ValueError("a hex of a decision has no row in force")
            actor[i, :u + r] = starts[i] + h + np.arange(u + r)
            actor_kind[i, :u], actor_kind[i, u:u + r] = ActorKind.UNIT, ActorKind.RECRUIT
            hexes[i, :H[i]], hexes[i, H[i]:] = t.start + in_force, t.start + in_force[0]
            places.append(taken)
        flat = counts.reshape(-1)
        longs = [_segment_sources(counts, source), np.repeat(np.tile(kinds, n), flat),
                 np.repeat(np.repeat(np.where(first, AGE_FIRST, AGE_LATER), 7), flat), actor.reshape(-1),
                 starts + lengths - 2, np.repeat(starts, counts[:, 0]) + _ragged_arange(counts[:, 0]),
                 np.concatenate(entered), hexes.reshape(-1)]
        held = {}

        def tokens_of(index, src, kind, age, *heads):
            index.src, index.kind, index.age, held["heads"] = src, kind, age, heads
            tokens, distance = turn_tokens(self.model, streams, index, memory)
            if not over:
                return tokens, distance
            closing, nowhere = self._closing_tokens(over_read)
            return torch.cat([tokens, closing]), None if distance is None else DistanceTerm(
                distance.table, torch.cat([distance.places, nowhere]))

        x = self._forward([*turns, *over], [*places, *self._closing_places(over, over_read)], longs, tokens_of)
        x, closed = x.split([int(lengths.sum()), x.shape[0] - int(lengths.sum())])
        at_actor, at_glob, hex_at, hex_place, in_force = held["heads"]
        reads = hex_reads(self.model, x.index_select(0, hex_at))
        if self.reads is None:
            self.reads = torch.empty((self.rows, reads.shape[1]), dtype=reads.dtype, device=self.device)
        self.reads.index_copy_(0, hex_place, reads)
        out = self.model.turn_heads(x, TurnHeadIndex(
            actor=at_actor, glob=at_glob, actor_kind=torch.from_numpy(actor_kind),
            sizes=[(int(c[1]), int(c[2]), h) for c, h in zip(counts, H)], A_max=A_max, H_max=max(H)),
            self.reads.index_select(0, in_force).view(n, max(H), -1))
        return out, self._written(over, closed, over_read) if over else None

    @torch.no_grad()
    def close(self, turns: Sequence[KeptTurn], memory: MemoryBatch) -> torch.Tensor:
        """The memories that `turns`, over now, leave [turns, slots, d];
        `memory`: what each of them read. Their rows go."""
        def tokens_of(index):
            tokens, nowhere = self._closing_tokens(memory)
            return tokens, None if nowhere is None else DistanceTerm(self.model.distance_table, nowhere)

        return self._written(turns, self._forward(turns, self._closing_places(turns, memory), [], tokens_of), memory)

    # ---- the closing blocks ------------------------------------------------
    def _closing_places(self, turns: Sequence[KeptTurn], memory: Optional[MemoryBatch]) -> List[np.ndarray]:
        return [self._places_for(t, t.memory, memory.K_max) for t in turns]

    def _closing_tokens(self, memory: MemoryBatch) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """The closing blocks of turns that read `memory`, as the first layer
        reads them, and their places on the board: none."""
        model = self.model
        x = model.slot_memory.tokens(memory).reshape(-1, model.d_model)
        kind, age = (torch.full((len(x),), int(v), dtype=torch.int64, device=self.device)
                     for v in (TokenKind.MEMORY, AGE_CLOSING))
        x = x + model.token_kind_embed(kind) + model.turn_age_embed(age)
        return x, None if self.places is None else torch.full((len(x),), NO_PLACE_CODE, dtype=torch.int32,
                                                              device=self.device)

    def _written(self, turns: Sequence[KeptTurn], x: torch.Tensor, memory: MemoryBatch) -> torch.Tensor:
        """The memories that the closing blocks' outputs `x` leave; the turns' rows go."""
        for t in turns:
            self.drop(t)
        return self.model.slot_memory.write(x.view(len(turns), memory.K_max, self.model.d_model), memory)
