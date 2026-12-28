"""The raw player of a network that reads its side's turn as one sequence
(wesnoth_ai/turn_form.py), behind a server that keeps the turns
(tools/serve_turns.py).

It decides as tools/raw_player.RawPolicyPlayer does, on the same priors and
with the same draws. What differs is what the network is shown: per side the
player keeps the rows of the turn it is in (turn_rows.TurnBuilder) and sends
what each decision adds. A decision the engine refused stays in the turn like
any other: the next one adds what the refusal changed.

Once a side has ended its turn, the process's next request says so
(`TurnAsk.over`): a server that both sides play on lets go of the turn's rows
at the other side's first decision, not at the side's own next one.

With `log_memories` it keeps, per turn of a side, the memory the turn read
(tools/memory_log.py).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, List, Tuple

from tools.raw_player import RawPolicyPlayer, model_memory_slots
from tools.serve_turns import TurnAsk
from wesnoth_ai.turn_rows import TurnBuilder

_KEYS = itertools.count()               # a game-side's key, never used twice in a process
_OVER: List[int] = []                   # the keys of the turns ended since the process's last request


@dataclass
class _Side:
    key: int
    turn: int
    builder: TurnBuilder


class TurnPlayer(RawPolicyPlayer):
    """`near`: the network's `turn_form` (wesnoth_ai/checkpoint_structure.py)."""

    def __init__(self, base, temperature: float, near: int, **kw):
        super().__init__(base, temperature, **kw)
        self.near = int(near)
        slots = model_memory_slots(base)
        if self.memory_slots != slots:
            raise ValueError(f"a turn-form network of {slots} memory slots plays with all of them, not "
                             f"{self.memory_slots}")
        self._sides: Dict[Tuple[str, int], _Side] = {}

    def _forward(self, base, encoded, game_label: str, game_state):
        side, turn = int(game_state.global_info.current_side), int(game_state.global_info.turn_number)
        held = self._sides.get((game_label, side))
        if held is None:
            held = self._sides[(game_label, side)] = _Side(key=next(_KEYS), turn=turn, builder=TurnBuilder(self.near))
        elif held.turn != turn:
            held.turn, held.builder = turn, TurnBuilder(self.near)
        step = held.builder.add(encoded._raw)
        over = tuple(_OVER)
        del _OVER[:len(over)]
        begins = len(held.builder) == 1
        output = base._inference_model(encoded, memory=TurnAsk(step=step, key=held.key, at=len(held.builder) - 1,
                                                               over=over, log=self.log_memories and begins))
        if self.log_memories and begins:
            self._memory_logs.setdefault(game_label, {}).setdefault(side, []).append(output.memory.numpy())
        return output

    def _log_memory(self, game_label: str, output) -> None:
        """Nothing for each decision: the turn's memory is kept at its first."""

    def select_action(self, game_state, *, game_label: str = "default", sim=None) -> Dict:
        action = super().select_action(game_state, game_label=game_label, sim=sim)
        if action.get("type") == "end_turn":
            _OVER.append(self._sides[(game_label, int(game_state.global_info.current_side))].key)
        return action

    def drop_pending(self, game_label: str) -> None:
        super().drop_pending(game_label)
        for key in [k for k in self._sides if k[0] == game_label]:
            del self._sides[key]
