"""A turn as it would have ended had one of its moves been another
(training/metrics/lesson_truth_20261230/README.md, "Every choice judged on the
finished turn").

A critic's word on a board holds once the turn on it is over. Within the turn it
does not count on the moves that are still to come, and so praises a good move
for being made now. The choices of a decision are therefore compared by the boards
that the turn leaves with them. For a move that the play drew beside the one it made
(tools/decision_log.py, `beside`), the turn is taken again from that decision on:
the drawn move first, then the orders that were given, in their order, each as
far as it is still possible (`finish`):

- a unit goes on if it stands where it stood, as far on its way as the rules and
  the moves it has left let it;
- a fight is fought if both units stand where they stood and the attacker has its
  attack, with the same dice;
- a recruit is made if there is the gold, the keep and a castle hex; a recruit
  that was drawn takes the place of the turn's next one.

A fight or a recruit that was drawn and is made in the turn as it was played too
has the dice it has there. So the two boards differ by the one exchange, whatever
else happened in the turn. The orders were given for the turn as it was played and
fit it better: `pg_loss.weights_beside` says how that cancels.
"""
from __future__ import annotations

from typing import Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from tools.preencode_sequences import ENCODING
from wesnoth_ai.classes import Position
from wesnoth_ai.pg_records import Decision
from wesnoth_ai.server_priors import KIND_ATTACK, KIND_END_TURN, CompactActions, compact_action


class Order(NamedTuple):
    """An order as it was given, with the units it was about: the one that moved or attacked, and the one attacked."""
    command: list
    who: Optional[str] = None
    whom: Optional[str] = None


def order_of(core, command: list, side: int) -> Order:
    """The command that `side` is about to give on the board of `core`."""
    if command[0] == "move":
        return Order(command, core.unit_id_at(command[1][0], command[2][0], side))
    if command[0] == "attack":
        return Order(command, core.unit_id_at(command[1], command[2], side), core.unit_id_at(command[3], command[4]))
    return Order(command)


def _won(core) -> Optional[int]:
    """The side whose leader alone lives, 0 where none does; None while both do."""
    alive = [side for side in core.leader_sides() if side in (1, 2)]
    return None if len(alive) == 2 else sum(alive)


def finish(cs, orders: Sequence[Order], side: int, scenario_id: str, recruited: bool = False) -> Optional[int]:
    """Gives `orders` on the board of `cs`, each as far as it is possible there, and says who has won by them (None: nobody). An
    end of the turn among them is not given. With `recruited`, another recruit has been made in the place of the first of theirs."""
    from tools.wesnoth_sim import WesnothSim
    core = cs.core
    for command, who, whom in orders:
        kind, waits = command[0], core.advance_options(side)
        if waits is not None:                               # a unit waits for what it becomes: what was chosen, where that was asked here too
            chosen = int(command[1]) if kind == "advance" else 0
            cs.apply_command(["advance", chosen if chosen < len(waits[3]) else 0])
        if kind == "move":
            if who is not None and core.unit_id_at(command[1][0], command[2][0], side) == who:
                core.apply_move(command[1], command[2], side, enforce_budget=True)
        elif kind == "attack":
            if who is not None and whom is not None and core.unit_id_at(command[1], command[2], side) == who and \
                    core.unit_id_at(command[3], command[4]) == whom and not core.unit_export(who)["has_attacked"]:
                cs.apply_command(command)
                if (winner := _won(core)) is not None:
                    return winner
        elif kind == "recruit" and recruited:
            recruited = False
        elif kind == "recruit":
            given = WesnothSim.on_core(cs, scenario_id).command_of(
                {"type": "recruit", "unit_type": command[1], "target_hex": Position(command[2], command[3])})
            if given is not None:
                cs.apply_command([*given[:4], *command[4:]])
    while core.advance_options(side) is not None:
        cs.apply_command(["advance", 0])
    return _won(core)


def handed_on(cs, side: int):
    """The board of `cs` as the other side finds it once `side` has ended its turn: `cs` itself. Where a third side takes turns
    (on no map of the ladder's), its fights are left out."""
    cs.apply_command(["end_turn"])
    cs.apply_command(["init_side", 3 - side])
    return cs


def _dice(orders: Sequence[Order]) -> Dict:
    """The dice of the first of each fight among `orders`, by attacker, enemy and weapon, and of each type's first recruit."""
    out: Dict = {}
    for command, who, whom in orders:
        if command[0] == "attack":
            out.setdefault((who, whom, int(command[5])), command[7])
        elif command[0] == "recruit":
            out.setdefault(command[1], command[4])
    return out


def exchanged(cs, orders: Sequence[Order], scenario_id: str, decision: Decision, salt: str,
              how: Dict) -> Iterator[Tuple[int, object, Optional[int]]]:
    """(which of the moves drawn beside `decision`'s, the board on which the turn then ends, who has won by it or None), for each
    but the one that was played; for a fight as many as it was drawn times, each with dice of its own, but one where it has those of
    an order of the turn's. `cs`: the board as the decision found it; `orders`: the turn's own from there on; `how` names the types
    and factions of the player's own view."""
    from tools.wesnoth_sim import WesnothSim
    actor, kind, target, weapon, often = np.array(decision.beside, dtype=np.int32).T
    drawn = CompactActions(actor=actor, kind=kind, target=target, weapon=weapon, prior=often)
    seen = cs.encode_raw(type_to_id=how["types"], faction_to_id=how["factions"], masks=False,
                         unit_row_version=how["unit_row_version"], **ENCODING)       # as its player sees it: the indices are its own
    sim = WesnothSim.on_core(cs.fork(), scenario_id)
    theirs, chooses = _dice(orders), cs.core.advance_options(decision.side) is not None        # what a unit becomes, asked for as a recruit
    for move, (*action, times) in enumerate(decision.beside):
        if tuple(action) == decision.action:
            continue
        if action[1] == KIND_END_TURN:
            yield move, cs.fork(), None
            continue
        order, dice = compact_action(drawn, move, seen), None
        recruit = order["type"] == "recruit" and not chooses
        if order["type"] == "attack":
            a, b = order["start_hex"], order["target_hex"]
            dice = theirs.get((cs.core.unit_id_at(a.x, a.y), cs.core.unit_id_at(b.x, b.y), int(order["attack_index"])))
        elif recruit:
            dice = theirs.get(order["unit_type"])
        for throw in range(times if action[1] == KIND_ATTACK and dice is None else 1):
            core, winner = sim.led_to(order, f"{salt} {move} {throw}", dice)
            if winner is None:
                winner = finish(core, orders, decision.side, scenario_id, recruited=recruit)
            yield move, core, winner


__all__: List[str] = ["Order", "exchanged", "finish", "handed_on", "order_of"]
