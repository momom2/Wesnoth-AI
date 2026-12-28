"""The raw player of a network that reads its side's turn as one sequence
(wesnoth_ai/turn_form.py), behind a server that keeps the turns
(tools/serve_turns.py).

It decides as tools/raw_player.RawPolicyPlayer does, on the same priors and
with the same draws. What differs is what the network is shown: per side the
player keeps the rows of the turn it is in (turn_rows.TurnBuilder) and sends
what each decision adds. A decision the engine refused stays in the turn like
any other: the next one adds what the refusal changed.

Once a side has ended its turn, the process's next request to the same server
says so (`TurnAsk.over`), whichever game it is of: the server lets go of the
turn's rows then, not when the side's next turn begins.

With `log_memories` it keeps, per turn of a side, the memory the turn read
(tools/memory_log.py).
"""
from __future__ import annotations

import itertools
import os
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

import numpy as np

from tools.raw_player import RawPolicyPlayer, model_memory_slots
from tools.serve_turns import TurnAsk
from wesnoth_ai.turn_rows import TurnBuilder

_KEYS = itertools.count(os.getpid() << 32)              # a game-side's key: no other's on this machine
_OVER: Dict[str, Deque[Tuple[int, int]]] = {}           # by server, the turns over that it has not been told of


@dataclass
class _Side:
    key: int
    turn: int = -1                                      # the game's number of the turn it is in
    number: int = 0                                     # how many turns it has begun
    builder: Optional[TurnBuilder] = None


class TurnPlayer(RawPolicyPlayer):
    """`near`: the network's `turn_form` (wesnoth_ai/checkpoint_structure.py);
    `server`: the address of the server that `base` asks."""

    def __init__(self, base, temperature: float, near: int, server: str, **kw):
        super().__init__(base, temperature, **kw)
        self.near = int(near)
        self._over = _OVER.setdefault(server, deque())
        slots = model_memory_slots(base)
        if self.memory_slots != slots:
            raise ValueError(f"a turn-form network of {slots} memory slots plays with all of them, not "
                             f"{self.memory_slots}")
        self._sides: Dict[Tuple[str, int], _Side] = {}
        self._read: Dict[str, Tuple[int, np.ndarray]] = {}      # by game, the side to move and what its new turn read

    def _forward(self, base, encoded, game_label: str, game_state):
        side, turn = int(game_state.global_info.current_side), int(game_state.global_info.turn_number)
        held = self._sides.get((game_label, side))
        if held is None:
            held = self._sides[(game_label, side)] = _Side(key=next(_KEYS))
        if held.turn != turn:
            held.turn, held.number, held.builder = turn, held.number + 1, TurnBuilder(self.near)
        step = held.builder.add(encoded._raw)
        begins = len(held.builder) == 1
        output = base._inference_model(encoded, memory=TurnAsk(
            step=step, key=held.key, number=held.number, at=len(held.builder) - 1, over=self._ended(),
            log=self.log_memories and begins))
        if self.log_memories and begins:
            self._read[game_label] = (side, output.memory.numpy())
        return output

    def _ended(self) -> Tuple[Tuple[int, int], ...]:
        """The turns over that the server has not been told of, taken off the
        list one by one: the process's other threads take from it too."""
        out = []
        while True:
            try:
                out.append(self._over.popleft())
            except IndexError:
                return tuple(out)

    def _log_memory(self, game_label: str, output) -> None:
        """The turn's memory, with its first decision's entry and no other: a
        turn that logs no decision is none to the pass."""
        if game_label in self._read:
            side, read = self._read.pop(game_label)
            self._memory_logs.setdefault(game_label, {}).setdefault(side, []).append(read)

    def select_action(self, game_state, *, game_label: str = "default", sim=None) -> Dict:
        action = super().select_action(game_state, game_label=game_label, sim=sim)
        if action.get("type") == "end_turn":
            held = self._sides[(game_label, int(game_state.global_info.current_side))]
            self._over.append((held.key, held.number))
        return action

    def drop_pending(self, game_label: str) -> None:
        super().drop_pending(game_label)
        self._read.pop(game_label, None)
        for key in [k for k in self._sides if k[0] == game_label]:
            del self._sides[key]
