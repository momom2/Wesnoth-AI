"""The raw player of a network that reads its side's turn as one sequence
(wesnoth_ai/turn_form.py), behind a server that keeps the turns
(tools/serve_turns.py).

It decides as tools/raw_player.RawPolicyPlayer does, on the same priors and
with the same draws. What differs is what the network is shown: per side the
player keeps the rows of the turn it is in (turn_rows.TurnBuilder) and sends
what each decision adds. A decision the engine refused stays in the turn like
any other: the next one adds what the refusal changed.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, Tuple

from tools.raw_player import RawPolicyPlayer, model_memory_slots
from tools.serve_turns import TurnAsk
from wesnoth_ai.turn_rows import TurnBuilder

_KEYS = itertools.count()               # a game-side's key, never used twice in a process


@dataclass
class _Side:
    key: int
    turn: int
    builder: TurnBuilder


class TurnPlayer(RawPolicyPlayer):
    """`near`: what the network was taught with (turn_rows.NEAR)."""

    def __init__(self, base, temperature: float, **kw):
        super().__init__(base, temperature, **kw)
        slots = model_memory_slots(base)
        if self.memory_slots != slots:
            raise ValueError(f"a turn-form network of {slots} memory slots plays with all of them, not "
                             f"{self.memory_slots}")
        if self.log_memories:
            raise ValueError("the server keeps a turn-form network's memories: there is none to log")
        self._sides: Dict[Tuple[str, int], _Side] = {}

    def _forward(self, base, encoded, game_label: str, game_state):
        side, turn = int(game_state.global_info.current_side), int(game_state.global_info.turn_number)
        held = self._sides.get((game_label, side))
        if held is None:
            held = self._sides[(game_label, side)] = _Side(key=next(_KEYS), turn=turn, builder=TurnBuilder())
        elif held.turn != turn:
            held.turn, held.builder = turn, TurnBuilder()
        step = held.builder.add(encoded._raw)
        return base._inference_model(encoded, memory=TurnAsk(step=step, key=held.key, at=len(held.builder) - 1))

    def drop_pending(self, game_label: str) -> None:
        super().drop_pending(game_label)
        for key in [k for k in self._sides if k[0] == game_label]:
            del self._sides[key]
