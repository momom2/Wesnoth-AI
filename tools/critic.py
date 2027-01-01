"""A critic: a network that training alone uses, to say who is winning
(training/metrics/lesson_truth_20261230/README.md, "A network that judges").

    python tools/critic.py --start critic.pt --out RUN [--sweeps N] NAME=DIR[,DIR] ... [read:NAME=DIR ...]

It may see what neither player sees (user ruling 2026-10-19), so it reads each
decision from its side's view with the fog off: every unit, the other side's
faction, gold and income (`open_view`). One turn is then all it needs, and it has
no memory of those before; and of the map no more may be read than what lies near
a unit, the villages, the keeps and the castles (--hexes-near). Its word comes from
the global row alone, so the recruits are read again only when one of them changes,
and a decision has no row for the end of the turn. Once a turn is over
it reads the board again as that turn leaves it, from the same side: so what it says
before a decision and right after it are one reader's words, the end of a turn too.
The other side's view of the same board, which comes next, may say something else.

It is taught by temporal differences (Sutton 1988): at each decision of a game,
both sides' in the order they were played, the lambda-return over its own
estimates of the later ones (side 1's chances),

    G_i = (1 - lam) v_{i+1} + lam G_{i+1},    after the last one the result,

by the cross-entropy of its value head, whose gradient reaches the whole
network. The readings of the turns that are over stand in that order too.
`Critic.walk` goes from a game's last turn to its first, so the
estimates that a turn learns from have just been read, by the same weights: a
forward and a backward a turn, as tools/turn_walk.py `walk_back` does for the
policy.

**The critic is the running mean of the network that learns** (`Critic.mean`,
--average; Polyak and Juditsky 1992). What all boards have in common is moved by all
weights at once, so each step overshoots there and the next ones bring it back: how
much better every reader finds its own side swings with a period of some six steps,
and a network that is stopped keeps the swing of that moment
(training/metrics/lesson_truth_20261230/README.md, "The judge's teaching rings").

Where the play drew more moves beside the one it made (tools/decision_log.py,
`beside`), the simulator plays each of them on that decision's board and the critic
reads what it leads to, right behind that board and by the same words as after a
move that was played (`boards_beside`). It learns nothing from those boards: no
game went on from there.

With --readings SHARE only that share of a game's readings is made where the network
learns from it, drawn at random. Two readings in a row show boards that differ by one
move, and what the returns hold of chance is nearly the same in both, so most of them
say again what the others said; but each costs a row for every unit. Each further sweep
over a game makes others, until all have been made.

With --sure S it learns nothing from a turn that began when it was surer than S of who
wins, by what it said of the same games before. Where a game is nearly decided no choice
counts for much: half of what such a game costs to read stands in turns that begin surer
than 0.5, three to one, and a fifth of what the critic tells the player's lesson
(training/metrics/lesson_truth_20261230/README.md, "Turns that begin decided"). In the
returns what it said there before stands.

With --throws N the dice of each fight are thrown N times more, and the critic reads
the boards that those throws lead to. What its word does at a fight is mostly the dice,
and they say nothing of the board before: so the returns that it is taught leave out how
far its word on the board that came lies off the mean over all the throws. That mean is also
what it says right after a fight, to those who weigh its decision. This is the variance
reduction of backgammon's rollouts and of AIVAT (Burch and others 2018,
https://arxiv.org/abs/1612.06915), by the critic's own words and the simulator's own odds.

With --own-view it sees what the side to move sees and no more, so that a player may ask it
before it moves. Of a walk or a recruit it reads the board that the side expects
of it (`expected`), not what the move uncovered: what a word right after such a move is
taught is then what comes of ordering it, the surprises too.

With --taught-by FOLDER it is taught not by its own later words but by those that another
critic left there on the same games, each moment's own word first (`OpenGame.taught_by`).
One that sees the whole board knows what each board is worth, one with --own-view can only
know what such boards are worth on average: with --lam 0 that average is all it is taught.
Its own later words would teach it less, for the other side's do not know what this side knows.

With --both-ends a set that is read is read from both ends of its boards, where a
board lies on itself when it is turned or mirrored (wesnoth_ai/board_turn.py), and
the critic's word is the mean of the two.

The program goes over stored games, one named set of folders after the other. A set
marked `read:` is read by the critic, the moves drawn beside too, and what it says
before and after each decision goes to RUN/NAME.npz (`estimates_in`, `beside_in`). By
those the learning pass weighs a round's decisions (tools/pg_game_pass.py
--critic-estimates). Any other set is learned from, its games in a drawn order, a step
of SOAP (wesnoth_ai/soap_after_adam.py) every --step-games games; its file holds what the learning network read of a
game before the step that the game is part of. scripts/simple_loop_local.py --critic
reads each round's games first and then learns from them: so a critic's word on a game
never comes from that game's own result. RUN/critic.pt, the critic, and state.pt, what
its learning goes on from, are written after each set learned from, right before the
set's own file gets its name, and a set whose file stands is not gone over again.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import random
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from scripts.local_machine import put_in_place  # noqa: E402
from tools.decided_games import worth  # noqa: E402
from tools.early import give_way, wait_for_turn  # noqa: E402
from tools.pg_adam_step import BETA1, BETA2, EPS  # noqa: E402
from tools.pg_loss_scale import LossScale  # noqa: E402
from tools.pg_positions import RECORD_SUFFIX, read_record, replayed, start_processes  # noqa: E402
from tools.preencode_sequences import ENCODING  # noqa: E402
from tools.turn_data import copies_in_queue_option, hold_the_mode  # noqa: E402
from tools.turn_walk import ROWS  # noqa: E402
from wesnoth_ai.board_turn import BoardTurn, board_turn, laid  # noqa: E402
from wesnoth_ai.columns import packed, unpacked  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run, to_device, to_host  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.pg_loss import result_cross_entropy  # noqa: E402
from wesnoth_ai.pg_records import Decision, decisions_of  # noqa: E402
from wesnoth_ai.server_priors import (  # noqa: E402
    KIND_ATTACK, KIND_END_TURN, KIND_MOVE, KIND_RECRUIT, CompactActions, compact_action)
from wesnoth_ai.soap_after_adam import SoapAfterAdam  # noqa: E402
from wesnoth_ai.turn_form import layout_of, turn_index, whole_turn  # noqa: E402
from wesnoth_ai.turn_rows import TurnRows, with_hexes_near, with_recruits_kept  # noqa: E402
from wesnoth_ai.turn_trunk import DrawnRows  # noqa: E402

log = logging.getLogger("critic")


# ---- the games ---------------------------------------------------------------------------------------------------
@dataclass
class Drawn:
    """The moves that the play drew beside those it made, in the log's order, and where they are read."""
    at: np.ndarray                      # int32 [moves]: the decision that each was drawn at
    read: np.ndarray                    # int32 [moves]: which of the game's readings is of the board it leads to; -1: it is the one played


@dataclass
class Luck:
    """What the dice of a turn's fights did to side 1's chances: of each fight `plus`, and the sum of `weight` times the word at
    the turn's reading `read` over the boards that are `of` it."""
    at: np.ndarray                      # int64 [fights]: the turn's moment that each was ordered at
    plus: np.ndarray                    # float32 [fights]: the part of throws that ended the game
    of: np.ndarray                      # int64 [boards]: the board that came among them
    read: np.ndarray                    # int64 [boards]
    weight: np.ndarray                  # float32 [boards]

    def told(self, read: np.ndarray) -> np.ndarray:
        """Each fight's luck, by the words at the turn's readings."""
        return self.plus + np.bincount(self.of, self.weight * read[self.read], len(self.plus))


@dataclass
class OpenGame:
    """A stored game read without fog, a turn of a side after the other, or
    those of its turns that `kept` says. A turn's readings: one before each of
    its decisions, behind it those of the moves drawn beside the one played and
    of a fight's other throws, and, if the game goes on after the turn, one once
    it is over."""
    name: str
    turns: List[TurnRows]
    lines: List[np.ndarray]             # which of each turn's readings are of the game as it was played
    drawn: Drawn
    sides: List[int]                    # whose turn each of the game's is
    z: float                            # side 1's result; a game that ended as decided counts as the estimate it was ended with
    logged: np.ndarray                  # the players' own estimates at its decisions, as side 1's chances
    places: List[np.ndarray]            # at which of its turn's moments each of `lines` stands: a decision's, or the turn's end
    spans: List[int]                    # how many such moments each of the game's turns has: all are read but where a share was asked for
    board: Optional[BoardTurn] = None   # what lays its board for the other end, if it is to be read from there too
    luck: Optional[List[Luck]] = None   # each turn's, if the dice of its fights were thrown again
    kept: Optional[np.ndarray] = None   # which of the game's turns are read; None: all
    stand: Optional[List[np.ndarray]] = None      # of the turns left out after each of them: at which moments words of an earlier
    #                                               reading stand, counted from its beginning, and the words ([2, words])
    goals: Optional[List[np.ndarray]] = None      # what each of `lines` is taught, if another critic's words say it (`taught_by`)

    def __post_init__(self):
        if self.kept is None:
            self.kept = np.arange(len(self.spans))
        if self.stand is None:
            self.stand = [np.zeros((2, 0))] * len(self.kept)

    @property
    def decisions(self) -> int:
        return len(self.logged)

    @property
    def side_of(self) -> np.ndarray:
        """Whose each decision is."""
        return np.repeat(self.sides, self._decisions_of()).astype(np.int8)

    @property
    def read(self) -> np.ndarray:
        """Which of its decisions are read."""
        sizes = np.array(self._decisions_of())
        first = np.cumsum([0, *sizes])
        return np.concatenate([a + x[x < n] for a, n, x in zip(first[self.kept], sizes[self.kept], self.places)])

    def _decisions_of(self) -> List[int]:
        last = len(self.spans) - 1
        return [n - (i < last) for i, n in enumerate(self.spans)]

    def moments(self, turns: range) -> Tuple[np.ndarray, int]:
        """Of the turns that are read, `turns` of them: (how many moments after the first one's beginning each reading stands that
        counts in the returns, and each earlier word of the turns left out (`standing`); how many after it the next turn's first
        reading does, or the game's result)."""
        begin = self._begin(turns)
        onward = int(self.places[turns.stop][0]) if turns.stop < len(self.kept) else 0
        at = [a + x for a, t in zip(begin, turns) for x in (self.places[t], self.stand[t][0].astype(np.int64))]
        return np.concatenate(at), int(begin[-1]) + onward

    def standing(self, turns: range) -> np.ndarray:
        """At the same moments the words that stand, as side 1's chances. NaN: it is read."""
        return np.concatenate([x for t in turns for x in (np.full(len(self.places[t]), np.nan), self.stand[t][1])])

    def _begin(self, turns: range) -> np.ndarray:
        """How many moments after the first of `turns` each of them and the next one begin, of those that are read."""
        first = np.cumsum([0, *self.spans])[np.append(self.kept, len(self.spans))[turns.start:turns.stop + 1]]
        return first - first[0]

    def closes(self, turn: int) -> bool:
        """Whether the last reading of this one of the turns that are read stands at no decision, but at the turn's end."""
        at = int(self.kept[turn])
        return at + 1 < len(self.spans) and int(self.places[turn][-1]) == self.spans[at] - 1

    def taught_by(self, said: np.ndarray, lam: float) -> None:
        """Its readings are to learn the lambda-returns over what another critic `said` of it ([2, decisions], before and right after
        each; NaN: nothing), where a moment's own word comes first."""
        words = _in_line(said, self._decisions_of(), self.spans)
        known = np.flatnonzero(np.isfinite(words))
        goals, ends = np.full(len(known) + 1, self.z), np.append(known, len(words))
        for k in reversed(range(len(known))):
            word = float(words[known[k]])
            goals[k] = word + lam ** int(ends[k + 1] - known[k]) * (goals[k + 1] - word)
        first = np.cumsum([0, *self.spans])
        self.goals = [goals[np.searchsorted(known, first[t] + at)].astype(np.float32) for t, at in zip(self.kept, self.places)]

    def fights(self, turns: range) -> np.ndarray:
        """How many moments after the first of `turns` begins each fight whose dice were thrown again was ordered."""
        return np.concatenate([a + self.luck[t].at for a, t in zip(self._begin(turns), turns)])

    def told(self, read: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """Of the estimates at each turn's readings, as side 1's chances: ([2, decisions], those before and right after each
        decision, where the game's result follows the last, and a fight the mean over its throws if there were others; [moves],
        that right after each move drawn beside). NaN: not read."""
        line, last, d = [np.full(n, np.nan, np.float32) for n in self.spans], len(self.spans) - 1, self.drawn
        for turn, r, x, at in zip(self.kept, read, self.lines, self.places):
            line[turn][at] = r[x]
        said = np.stack([np.concatenate([r if i == last else r[:-1] for i, r in enumerate(line)]),
                         np.concatenate([np.append(r[1:], self.z) if i == last else r[1:] for i, r in enumerate(line)])])
        first = np.cumsum([0, *self._decisions_of()])
        for turn, luck, words in zip(self.kept, self.luck or (), read):
            said[1][first[turn] + luck.at] -= luck.told(words)
        return said.astype(np.float32), np.where(d.read >= 0, np.concatenate(read)[d.read], said[1][d.at]).astype(np.float32)


def open_view(cs, types: Dict[str, int], factions: Dict[str, int], unit_row_version: int, hexes_near: Optional[int] = None,
              own_view: bool = False, over: bool = False):
    """The board of `cs` as the side to move would see it with the fog off,
    the other side's faction told (`own_view`: as it does see it): a RawEncoded without masks, and with
    `hexes_near` without most of the map (wesnoth_ai/turn_rows.py,
    `with_hexes_near`). `over`: as the
    end of its turn leaves it, with nothing more that a unit of its could do.
    None keeps its moves, one that never moved neither, though they were the
    only sign that it will rest: with them a turn that was ended early reads
    as one that still goes on, and its board as better than it is
    (training/metrics/lesson_truth_20261230/README.md, "What a turn ended
    early is worth")."""
    fork = cs.fork()
    at = fork.core.globals_export()
    if not own_view:
        fork.core.set_globals({**at, "fog_on": False})
    if over:
        for u in fork.core.units_export():
            if u["side"] == at["current_side"]:
                fork.core.update_unit(u["id"], {"current_moves": 0, "has_attacked": True})
    raw = fork.encode_raw(type_to_id=types, faction_to_id=factions, unit_row_version=unit_row_version, **ENCODING)
    told = raw.their_faction_probs
    if not own_view:
        told = np.zeros_like(told)
        told[raw.their_faction_id] = 1.0
    raw = dataclasses.replace(raw, observation=None, their_faction_probs=told, their_faction_id=0, core_masks=None)
    return raw if hexes_near is None else with_hexes_near(raw, hexes_near)


def _as_seen(cs, how: Dict):
    """The board as its player sees it: the indices of an order are of this view."""
    return cs.encode_raw(type_to_id=how["types"], faction_to_id=how["factions"], masks=False,
                         unit_row_version=how["unit_row_version"], **ENCODING)


def known(cs):
    """The board as the side to move knows it: a core of its own without the units that it does not see."""
    fork = cs.fork()
    side = fork.core.globals_export()["current_side"]
    seen = {*fork.core.visible_ids(side)}
    for unit in fork.core.units_export():
        if unit["side"] != side and unit["id"] not in seen:
            fork.core.remove_unit(unit["id"])
    return fork


def expected(cs, scenario_id: str, action: Sequence[int], name: str, how: Dict):
    """The board that the side to move expects of its walk or recruit `action` (actor, kind, target, weapon) at `cs`, as
    `open_view` reads it by `how`: nothing that it does not see stands in the way or comes in sight."""
    from tools.wesnoth_sim import WesnothSim
    actor, kind, target, weapon = (np.array([x], dtype=np.int32) for x in action)
    order = compact_action(CompactActions(actor=actor, kind=kind, target=target, weapon=weapon, prior=np.ones(1, np.float32)), 0,
                           _as_seen(cs, how))
    return open_view(WesnothSim.on_core(known(cs), scenario_id).led_to(order, name)[0], **how)


def boards_beside(cs, scenario_id: str, decision: Decision, name: str, how: Dict) -> Iterator[Tuple[int, object]]:
    """(which of the moves drawn beside `decision`'s, the board that it leads to as `open_view` reads it by `how`), but for the
    move that was played: its board is what came. A recruit's traits are drawn anew. Only walks and recruits are drawn beside
    (tools/decision_log.py), and neither ends a game. In the side's own view it is the board that the side expects."""
    from tools.wesnoth_sim import WesnothSim
    actor, kind, target, weapon, often = np.array(decision.beside, dtype=np.int32).T
    if not np.isin(kind, (KIND_MOVE, KIND_RECRUIT)).all():
        raise ValueError(f"{name}: a fight or an end of the turn was drawn beside: a record from before version 0.84")
    drawn = CompactActions(actor=actor, kind=kind, target=target, weapon=weapon, prior=often)
    seen, sim = _as_seen(cs, how), WesnothSim.on_core(known(cs) if how.get("own_view") else cs.fork(), scenario_id)
    for move, (*action, _) in enumerate(decision.beside):
        if tuple(action) != decision.action:
            yield move, open_view(sim.led_to(compact_action(drawn, move, seen), f"{name} {move}")[0], **how)


def other_throws(cs, scenario_id: str, decision: Decision, name: str, how: Dict, times: int) -> Tuple[Dict[int, Tuple], int]:
    """Where the fight that `decision` orders leads by so many other throws of its dice: (by their keys the boards, each with how
    many throws led to it; by how many more of the throws that ended the game side 1 won it than lost it)."""
    from tools.wesnoth_sim import WesnothSim
    actor, kind, target, weapon = (np.array([x], dtype=np.int32) for x in decision.action)
    fight = compact_action(CompactActions(actor=actor, kind=kind, target=target, weapon=weapon, prior=np.ones(1, np.float32)), 0,
                           _as_seen(cs, how))
    sim, boards, won = WesnothSim.on_core(cs.fork(), scenario_id), {}, 0
    for throw in range(times):
        board, winner = sim.led_to(fight, f"{name} throw {throw}")
        if winner is None:
            key = board.state_key()
            boards[key] = board, boards.get(key, (None, 0))[1] + 1
        else:
            won += 1 if winner == 1 else -1
    return boards, won


def side_turns(decisions: Sequence[Decision]) -> List[range]:
    """The decisions of each side's turn, by their places in the log."""
    starts = [i for i, d in enumerate(decisions)
              if i == 0 or d.side != decisions[i - 1].side or
              (decisions[i - 1].kind == KIND_END_TURN and not decisions[i - 1].refused)]
    return [range(a, b) for a, b in zip(starts, [*starts[1:], len(decisions)])]


def _read_at(spans: Sequence[int], share: float, draw: random.Random, sweep: int = 0) -> List[np.ndarray]:
    """Of each turn's so many moments those that are read: all, or each by the chance `share`, and one at least. By one and the
    same draw every `sweep` reads others, until all have been read."""
    if share >= 1.0:
        return [np.arange(n) for n in spans]
    places = []
    for n in spans:
        till = np.array([(draw.random() - sweep * share) % 1.0 for _ in range(n)])
        places.append(np.flatnonzero(till < share) if till.min() < share else np.array([till.argmin()]))
    return places


def _in_line(said: np.ndarray, sizes: Sequence[int], spans: Sequence[int]) -> np.ndarray:
    """Of a game's words before and right after each decision ([2, decisions]) those at its moments, turn after turn: `sizes`
    decisions each, and `spans` moments."""
    return np.concatenate([np.append(said[0, end - n:end], said[1, end - 1:end - 1 + span - n])
                           for end, n, span in zip(np.cumsum(sizes), sizes, spans)])


def _left_out(said: np.ndarray, turns: Sequence[range], spans: Sequence[int], sure: float) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Of a game's `turns` and what `said` ([2, decisions], before and right after each; NaN: nothing) holds of them: (those before
    which the last word was no surer than `sure`, one at least; of the others the words that stand, `OpenGame.stand`). A turn is
    chosen by what was known when it began: what came of it may not say whether it is learned from."""
    words = _in_line(said, [len(t) for t in turns], spans)
    first, known = np.cumsum([0, *spans]), np.flatnonzero(np.isfinite(words))
    last = np.searchsorted(known, first[:-1], side="right") - 1                # of the known words that before each turn
    keep = np.array([k < 0 or abs(words[known[k]]) <= sure for k in last])
    keep[0] |= not keep.any()
    kept = np.flatnonzero(keep)
    out = []
    for turn, after in zip(kept, np.append(kept[1:], len(turns))):
        at = known[(known >= first[turn + 1]) & (known < first[after])]
        out.append(np.stack([at - first[turn], words[at]]))
    return kept, out


def open_game(path: Path, checkpoint: Dict, beside: bool = True, both_ends: bool = False, share: float = 1.0,
              throws: int = 0, sweep: int = 0, sure: float = 1.0, said: Optional[np.ndarray] = None) -> OpenGame:
    """The game record at `path` as the network of `checkpoint` reads it, with what the moves drawn beside lead to if `beside`,
    to be read from the board's other end too if `both_ends` and it has one. Without `beside` only a `share` of its
    readings may be made, drawn at random, others in each `sweep`. With `throws` each fight's dice are thrown so many times more.
    `said`: the critic's words before and right after its decisions, from an earlier reading; the turns before which it was
    surer than `sure` are left out."""
    if beside and (share < 1.0 or said is not None):
        raise ValueError("a game is read whole with the moves drawn beside")
    rec = read_record(path)
    decisions = decisions_of(rec)
    how = {"types": checkpoint["unit_type_to_id"], "factions": checkpoint["faction_to_id"],
           "unit_row_version": int(checkpoint["unit_row_version"]), "hexes_near": checkpoint.get("hexes_near"),
           "own_view": bool(checkpoint.get("own_view"))}
    name, turns = path.name.removesuffix(RECORD_SUFFIX), side_turns(decisions)
    ends = {t[-1] for t in turns[:-1]}
    spans = [len(t) + (t[-1] in ends) for t in turns]
    kept, stand = (np.arange(len(turns)), None) if said is None else _left_out(said, turns, spans, sure)
    keep = np.isin(np.arange(len(turns)), kept)
    places = [x[:len(x) * on] for x, on in zip(_read_at(spans, share, random.Random(name), sweep), keep)]
    read: List[List] = [[]]
    lines: List[List[int]] = [[]]
    first = 0                                                                 # the turn's first reading, among the game's
    at = np.repeat(np.arange(len(decisions), dtype=np.int32), [len(beside and d.beside or ()) for d in decisions])
    led = np.full(len(at), -1, np.int32)
    end, z = None, {1: 1.0, 2: -1.0}.get(rec["winner"], 0.0) * worth(rec)
    fights: List[List[Tuple]] = [[] for _ in turns]                           # (moment, its luck's constant, (reading, weight) ...)
    fought = expects = None
    for i, cs in replayed(rec, decisions):
        if i > turns[kept[-1]][-1]:
            break
        if both_ends and not i:
            end = board_turn(cs.to_state().map.hexes)
        moment, asked = i - turns[len(read) - 1][0], places[len(read) - 1]
        if fought is not None:                                                # this is the board that the fight before led to
            (boards, won), came, some = fought, cs.state_key(), []
            for key, (board, n) in boards.items():
                if key != came:
                    some.append((len(read[-1]), -n / (throws + 1)))
                    read[-1].append(open_view(board, **how))
            some.append((len(read[-1]), (throws - boards.get(came, (None, 0))[1]) / (throws + 1)))
            if moment not in asked:
                read[-1].append(open_view(cs, **how))
            fights[len(read) - 1].append((moment - 1, -won / (throws + 1), *some))
            fought = None
        if throws and keep[len(read) - 1] and decisions[i].kind == KIND_ATTACK and not decisions[i].refused and i not in ends:
            fought = other_throws(cs, rec["scenario_id"], decisions[i], f"{name} {i}", how, throws)
        if moment in asked:
            lines[-1].append(len(read[-1]))
            read[-1].append(open_view(cs, **how) if expects is None else expects)
        expects, one = None, decisions[i]
        if how["own_view"] and one.kind in (KIND_MOVE, KIND_RECRUIT) and not one.refused and i not in ends and moment + 1 in asked:
            expects = expected(cs, rec["scenario_id"], one.action, f"{name} {i}", how)
        if beside and decisions[i].beside:
            of = int(np.searchsorted(at, i))
            for move, board in boards_beside(cs, rec["scenario_id"], decisions[i], f"{name} {i}", how):
                led[of + move] = first + len(read[-1])
                read[-1].append(board)
        if i in ends:
            if moment + 1 in asked:
                lines[-1].append(len(read[-1]))
                read[-1].append(open_view(cs, over=True, **how))
            first += len(read[-1])
            read.append([])
            lines.append([])
    if fought is not None and abs(z) == 1.0:                                  # the game ended with this fight
        (boards, won), some = fought, []
        for board, n in boards.values():
            some.append((len(read[-1]), -n / (throws + 1)))
            read[-1].append(open_view(board, **how))
        fights[-1].append((moment, (throws * z - won) / (throws + 1), *some))
    return OpenGame(name=name, z=z, sides=[decisions[t[0]].side for t in turns],
                    turns=[with_recruits_kept(whole_turn(read[k], int(checkpoint["turn_form"]))) for k in kept],
                    lines=[np.array(lines[k]) for k in kept], places=[places[k] for k in kept], spans=spans, board=end,
                    drawn=Drawn(at, led), logged=np.array([d.v if d.side == 1 else -d.v for d in decisions], np.float32),
                    luck=[_luck(fights[k]) for k in kept] if throws else None, kept=kept, stand=stand)


def _luck(fights: Sequence[Tuple]) -> Luck:
    """Of a turn's (moment, constant, (reading, weight) ...)."""
    boards = [(f, *board) for f, (_, _, *some) in enumerate(fights) for board in some]
    return Luck(at=np.array([f[0] for f in fights], np.int64), plus=np.array([f[1] for f in fights], np.float32),
                of=np.array([b[0] for b in boards], np.int64), read=np.array([b[1] for b in boards], np.int64),
                weight=np.array([b[2] for b in boards], np.float32))


def _idle() -> None:
    import psutil
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if sys.platform == "win32" else 19)


def _sent(path: Path, checkpoint: Dict, *how) -> object:
    return packed(open_game(path, checkpoint, *how))


def games_in_order(paths: Iterable[Path], checkpoint: Dict, pool: Optional[ProcessPoolExecutor], beside: bool = True,
                   ahead: int = 64, both_ends: bool = False, share: float = 1.0, throws: int = 0,
                   sweep: int = 0, sure: float = 1.0, said: Optional[Dict[str, np.ndarray]] = None) -> Iterator[OpenGame]:
    """The games of `paths` in their order (`open_game`), built by `pool` (None: here) at most `ahead` before they are asked for.
    `said`: by the games' names."""
    def words(path: Path) -> Optional[np.ndarray]:
        return None if said is None else said[path.name.removesuffix(RECORD_SUFFIX)]
    what = {k: checkpoint.get(k) for k in ("unit_type_to_id", "faction_to_id", "unit_row_version", "turn_form", "hexes_near",
                                           "own_view")}
    if pool is None:
        yield from (open_game(path, what, beside, both_ends, share, throws, sweep, sure, words(path)) for path in paths)
        return
    waiting: Deque = deque()
    it = iter(paths)
    try:
        while True:
            while len(waiting) < ahead and (path := next(it, None)) is not None:
                waiting.append(pool.submit(_sent, path, what, beside, both_ends, share, throws, sweep, sure, words(path)))
            if not waiting:
                return
            yield unpacked(waiting.popleft().result())
    finally:
        for f in waiting:
            f.cancel()


# ---- the network -------------------------------------------------------------------------------------------------
def returns_within(at: Sequence[np.ndarray], spans: Sequence[int], lam: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What gives the lambda-returns at the readings of some stretches of
    games, laid out one stretch after the other: (`own` [n, n], `value` [n],
    `later` [n]) with G = own v + value * (the estimate after the stretch) +
    later * (the return there). Those after a game's last turn are its result,
    both. `at`: the moments of each stretch that are read, `spans`: that of the
    next reading after it (`OpenGame.moments`). A moment that is not read counts
    as the next one that is."""
    n = sum(len(x) for x in at)
    own, value, later = np.zeros((n, n), np.float32), np.empty(n, np.float32), np.empty(n, np.float32)
    start = 0
    for x, span in zip(at, spans):
        ahead = np.append(x, span)[None] - x[:, None]                         # how many moments each reading, and the next, lies after another
        left = np.power(float(lam), np.maximum(ahead, 0))                     # what the return there still weighs
        takes, on = left[:, :-1] - left[:, 1:], slice(start, start + len(x))  # [readings, the next one's]: what each estimate weighs
        own[on, on] = np.pad(takes[:, :-1], ((0, 0), (1, 0)))
        value[on], later[on] = takes[:, -1], left[:, -1]
        start += len(x)
    return own, value, later


def luck_within(at: Sequence[np.ndarray], fights: Sequence[np.ndarray], lam: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What the luck of fights weighs in the lambda-returns at the readings of some stretches of games, both laid out one stretch
    after the other: (`within` [readings, fights]; `early` [stretches, fights], which come before their stretch's first reading;
    `last` [readings], what those of the next stretch weigh that do). `fights`: the moments of each stretch at which one was
    ordered. A fight counts from the last reading before it: all that the returns take from the next one on shows what came of it."""
    within = np.zeros((sum(map(len, at)), sum(map(len, fights))), np.float32)
    early, last, n, f = np.zeros((len(at), within.shape[1]), np.float32), np.empty(len(within), np.float32), 0, 0
    for stretch, (x, when) in enumerate(zip(at, fights)):
        since = np.searchsorted(x, when, side="right") - 1
        ahead = x[np.maximum(since, 0)][None] - x[:, None]                    # how many moments after each reading each fight counts
        here = np.s_[n:n + len(x), f:f + len(when)]
        within[here] = np.where((since >= 0) & (ahead >= 0), np.power(float(lam), np.maximum(ahead, 0)), 0.0)
        early[stretch, here[1]], last[here[0]] = since < 0, np.power(float(lam), x[-1] - x)
        n, f = n + len(x), f + len(when)
    return within, early, last


@dataclass(frozen=True)
class CriticConfig:
    lam: float = 0.95
    lr: float = 3e-5                    # the vectors', and the first steps'
    turned_lr: float = 1e-4             # the matrices', along the axes of their gradients (wesnoth_ai/soap_after_adam.py)
    average: float = 0.99               # what a step leaves of the mean of the weights before it; 0: no mean
    step_games: int = 16
    readings: float = 1.0               # of a game that it learns from, the share of the readings that are made, drawn at random
    throws: int = 0                     # how many times more the dice of each fight are thrown
    sure: float = 1.0                   # turns before which it was surer than this are not learned from; 1: every turn is
    taught_by: str = ""                 # the folder of the critic whose words it is taught; empty: its own
    rows: int = ROWS                    # a forward's, at most
    rows_under: float = 0.0             # the way back over drawn rows (wesnoth_ai/turn_trunk.py); 0: over all
    fp16: bool = True


class Critic:
    """The network, its estimates and its teaching. `mean`: the running mean of its weights over the `averaged` steps taken so
    far, which is the critic; None before the first, or without one: then the weights as they stand are."""

    def __init__(self, checkpoint: Dict, device: torch.device, config: CriticConfig):
        from tools.pg_pass import network_of
        if not checkpoint.get("turn_form"):
            raise SystemExit("a critic reads a side's turn as one sequence: this network reads each decision alone")
        self.ck, self.config, self.device = checkpoint, config, device
        self.encoder, self.model = network_of(checkpoint, device)
        self.fp16 = config.fp16 and device.type == "cuda"
        self.atoms = self.model._value_atoms.float()
        self.params = [p for m in (self.model, self.encoder) for p in m.parameters() if p.requires_grad]
        self.opt = SoapAfterAdam(self.params, config.lr, config.turned_lr, self.model.d_model, (BETA1, BETA2), EPS)
        self.scale, self.steps = LossScale(), 0
        self.mean: Optional[List[torch.Tensor]] = None
        self.averaged = 0

    def logits(self, turns: Sequence[TurnRows], boards: Sequence[Optional[BoardTurn]] = (None,), lying: bool = True) -> torch.Tensor:
        """The value head's logits [1, readings, atoms], turn after turn; if each turn has its board's turn in `boards`,
        [2, readings, atoms]: as the boards lie, and from their other ends. Without `lying` from these ends alone."""
        slots = self.model.memory_slots
        layout = layout_of(turns, slots, closing=False, ends=False)
        memory = self.model.initial_memory(slots).to(self.device)[None].expand(len(turns), -1, -1)
        staged = self.encoder.stage_raws([r for t in turns for r in t.raws], device=self.device)
        ends = [staged] if lying or None in boards else []
        if None not in boards:
            ends.append(laid(staged, [b for t, b in zip(turns, boards) for _ in t.raws]))
        index = turn_index(layout, self.device)
        with self.model.autocast_with_copy(self.device.type, torch.float16 if self.fp16 else None, self.fp16):
            held = MemoryBatch(padded=memory, counts=[slots] * len(turns))
            return torch.stack([self.model.turn_values(self.encoder.embed_staged(end), index, held).float() for end in ends])

    def _luck(self, games: Sequence[OpenGame], part: Dict[int, range], starts: np.ndarray,
              at: Sequence[np.ndarray]) -> Tuple[torch.Tensor, ...]:
        """What the luck of the fights in `part` makes of the returns at its readings, by what every board read there is told:
        (a, b, c, d, last) with `a @ told + b` at each reading and `c @ told + d` of each game's fights before its first one here;
        `last`: what the latter weigh at the readings of the turn before."""
        luck = [games[i].luck[t] for i, ts in part.items() for t in ts]
        fights = np.cumsum([0, *(len(x.plus) for x in luck)])
        weight, plus = np.zeros((fights[-1], starts[-1]), np.float32), np.concatenate([x.plus for x in luck])
        for f, r, x in zip(fights, starts, luck):
            weight[f + x.of, r + x.read] = x.weight
        within, early, last = luck_within(at, [games[i].fights(ts) for i, ts in part.items()], self.config.lam)
        return tuple(to_device(torch.from_numpy(x), self.device, pin=False)
                     for x in (within @ weight, within @ plus, early @ weight, early @ plus, last))

    def _parts(self, games: Sequence[OpenGame]) -> List[Dict[int, range]]:
        """The games' turns in forwards of at most `rows` rows: for each, which turns it reads of which games. The returns at a
        turn's readings go on from those of the turn after it, which is read in an earlier forward or in the same one. The games
        that are read from both ends stand apart from the others."""
        parts: List[Dict[int, range]] = []
        for one_end in (False, True):
            some, held = [i for i, g in enumerate(games) if (g.board is None) == one_end], math.inf
            for back in range(max((len(games[i].turns) for i in some), default=0)):
                for i, t in ((i, len(games[i].turns) - 1 - back) for i in some if back < len(games[i].turns)):
                    n = games[i].turns[t].rows + self.model.memory_slots
                    if held + n > self.config.rows:
                        parts.append({})
                        held = 0
                    parts[-1][i] = range(t, parts[-1][i].stop if i in parts[-1] else t + 1)
                    held += n
        return parts

    def walk(self, games: Sequence[OpenGame], teach: bool = False, scale: float = 1.0) -> Tuple[List[List[np.ndarray]], Dict]:
        """(per game its estimates at each turn's readings, as side 1's
        chances; the sums of the cross-entropy against the lambda-returns, over
        the readings of the games as they were played, and of the squared error
        against the results, over their decisions). With `teach` the gradient of
        `scale` times the cross-entropy's sum is added to the parameters': in
        float16 a mean's would round to nothing. A game that comes with its
        board's turn is read from both ends, and learned from at the other alone. Its fights' luck is left out of the returns
        where their dice were thrown again. A game's own `goals` stand for the returns."""
        z = to_device(torch.tensor([g.z for g in games], dtype=torch.float32), self.device, pin=False)
        after, onward = z.clone(), z.clone()                          # each game's estimate and return after the turns read next
        ahead, sooner = torch.zeros_like(z), torch.zeros_like(z)      # the luck in that return, and the fights' before its reading
        sums = torch.zeros(2, dtype=torch.float64, device=self.device)
        read, places, readings, played = [], [], [], 0
        with torch.set_grad_enabled(teach):
            for part in self._parts(games):
                which = [(games[i], t) for i, ts in part.items() for t in ts]
                turns, lines = [g.turns[t] for g, t in which], [g.lines[t] for g, t in which]
                starts, sizes = np.cumsum([0, *(t.decisions for t in turns)]), np.array([len(x) for x in lines])
                moments = [games[i].moments(ts) for i, ts in part.items()]
                stretches = np.array([len(at) for at, _ in moments])                                 # a game's readings and words that stand
                stand = np.concatenate([games[i].standing(ts) for i, ts in part.items()])
                closing = (np.cumsum(sizes) - 1)[[g.closes(t) for g, t in which]]                    # they stand at no decision
                logits = self.logits(turns, [g.board for g, _ in which], lying=not teach)
                with torch.no_grad():
                    of, v, new, sign, on, first, at, closing = (to_device(torch.from_numpy(x), self.device, pin=False) for x in (
                        np.repeat(list(part), stretches), np.nan_to_num(stand).astype(np.float32), np.flatnonzero(np.isnan(stand)),
                        np.repeat([1.0 if g.sides[g.kept[t]] == 1 else -1.0 for g, t in which], np.diff(starts)).astype(np.float32),
                        np.concatenate([a + x for a, x in zip(starts, lines)]), np.cumsum([0, *stretches[:-1]]),
                        np.array(list(part), dtype=np.int64), closing))
                    own, value, later = (to_device(torch.from_numpy(x), self.device, pin=False)
                                         for x in returns_within(*zip(*moments), self.config.lam))
                    every = (torch.softmax(logits, dim=-1) * self.atoms).sum(-1).mean(0) * sign
                    v.index_copy_(0, new, every[on])
                    g = own @ v + value * after[of] + later * onward[of]
                    chance = torch.zeros_like(g)
                    if games[0].luck is not None:
                        a, b, c, d, last = self._luck(games, part, starts, [x for x, _ in moments])
                        chance = a @ every + b + last * sooner[of] + later * ahead[of]
                        ahead.index_copy_(0, at, chance[first])
                        sooner.index_copy_(0, at, c @ every + d)
                    aim = (g - chance)[new]
                    if games[0].goals is not None:
                        aim = to_device(torch.from_numpy(np.concatenate([x.goals[t] for x, t in which])), self.device, pin=False)
                    goal, counts = torch.zeros_like(every), torch.zeros_like(every)          # a move not played teaches nothing
                    goal.index_copy_(0, on, (aim * sign[on]).clamp(-1.0, 1.0))
                    counts.index_fill_(0, on, 1.0)
                ce = result_cross_entropy(logits[0], goal) * counts
                if teach:
                    (ce.sum() * scale).backward()
                with torch.no_grad():
                    after.index_copy_(0, at, v[first])
                    onward.index_copy_(0, at, g[first])
                    miss = ((v - z[of])[new] ** 2).index_fill_(0, closing, 0.0)
                    sums += torch.stack([ce.detach().sum(), miss.sum()]).double()
                read.append(every)
                places += [(i, t) for i, ts in part.items() for t in ts]
                readings += np.diff(starts).tolist()
                played += len(on)
        all_v = to_host(torch.cat(read)).numpy()
        by_turn = dict(zip(places, np.split(all_v, np.cumsum(readings)[:-1])))
        estimates = [[by_turn[i, t] for t in range(len(g.turns))] for i, g in enumerate(games)]
        ce, se = (float(x) for x in to_host(sums))
        return estimates, {"decisions": sum(len(g.read) for g in games), "readings": played, "beside": len(all_v) - played,
                           "ce": ce, "se": se}

    def teach(self, games: Sequence[OpenGame]) -> Tuple[List[List[np.ndarray]], Dict]:
        """`walk` with a step after it, on the mean over the readings; the estimates are those before the step."""
        layers = len(self.model.encoder.layers)
        while True:
            scale = self.scale.scale if self.fp16 else 1.0
            drawn = None
            if self.config.rows_under:
                drawn = DrawnRows(self.config.rows_under * scale, f"{self.steps} {games[0].name}", layers, self.device)
            self.model.drawn_rows = drawn
            try:
                estimates, sums = self.walk(games, teach=True, scale=scale)
            finally:
                self.model.drawn_rows = None
            grads = [p.grad for p in self.params if p.grad is not None]
            torch._foreach_div_(grads, scale * sums["readings"])
            norm = float(to_host(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))))
            if math.isfinite(norm):
                break
            self.opt.zero_grad(set_to_none=True)
            self.scale.overflowed()
            log.info("a step's gradient overflowed: again at loss scale %g", self.scale.scale)
        if self.fp16:
            self.scale.finite()
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.model.weights_changed()
        self.steps += 1
        self._average()
        if drawn is not None:
            if not drawn.rows:
                raise RuntimeError("no row was drawn: the kernels of the trunk (wesnoth_ai/turn_trunk.py) did not run")
            sums["rows_kept"] = float(np.mean(drawn.counts())) / drawn.rows
        return estimates, {**sums, "grad_norm": norm, "step": self.steps}

    @torch.no_grad()
    def _average(self) -> None:
        """Takes the weights as they stand into their mean: the plain one of the first steps, until each step weighs less in it
        than 1 - `average`."""
        if not self.config.average:
            return
        self.averaged += 1
        if self.mean is None:
            self.mean = [p.detach().clone() for p in self.params]
        else:
            torch._foreach_lerp_(self.mean, [p.detach() for p in self.params], max(1.0 - self.config.average, 1.0 / self.averaged))

    @contextmanager
    def as_its_mean(self) -> Iterator[None]:
        """The network holds the mean of its weights inside, and its own again after."""
        if self.mean is None:
            yield
            return
        own = [p.detach().clone() for p in self.params]
        self._hold(self.mean)
        try:
            yield
        finally:
            self._hold(own)

    @torch.no_grad()
    def _hold(self, weights: Sequence[torch.Tensor]) -> None:
        torch._foreach_copy_(self.params, list(weights))
        self.model.weights_changed()

    # ---- the files -----------------------------------------------------------
    def checkpoint(self) -> Dict:
        def state(module):
            return {k: to_host(v.detach()).clone() for k, v in module.state_dict().items()}
        with self.as_its_mean():
            return {**self.ck, "model_state": state(self.model), "encoder_state": state(self.encoder),
                    "critic": {"steps": self.steps, **dataclasses.asdict(self.config)}}

    def save(self, out: Path) -> None:
        own = {} if self.mean is None else {"averaged": self.averaged, "weights": [to_host(p.detach()).clone() for p in self.params]}
        moments = {i: {k: to_host(v).clone() if torch.is_tensor(v) else v for k, v in s.items()}
                   for i, s in self.opt.state_dict()["state"].items()}
        for what, name in ((self.checkpoint(), "critic.pt"),
                           ({"moments": moments, "steps": self.steps, "scale": dataclasses.asdict(self.scale), **own}, "state.pt")):
            part = out / (name + ".part")
            torch.save(what, part)
            put_in_place(part, out / name)

    def take_up(self, state: Dict) -> None:
        """Goes on from the `state.pt` beside the `critic.pt` that this critic was made of. One without weights of its own is of a
        critic that was no mean: a mean of it begins with the next step."""
        if "weights" in state:
            if self.config.average:
                self.mean, self.averaged = [p.detach().clone() for p in self.params], int(state["averaged"])
            self._hold([to_device(w, p.device, pin=False) for w, p in zip(state["weights"], self.params)])
        for i, moments in state["moments"].items():
            p = self.params[int(i)]
            self.opt.state[p] = {k: to_device(v, p.device, pin=False) if torch.is_tensor(v) and k != "step" else v
                                 for k, v in moments.items()}
        self.steps, self.scale = int(state["steps"]), LossScale(**state["scale"])


# ---- the program -------------------------------------------------------------------------------------------------
def records_in(folder: Path) -> List[Path]:
    return sorted(folder.glob("*" + RECORD_SUFFIX))


def estimates_in(path: Path) -> Dict[str, np.ndarray]:
    """What `go_over` wrote: by game the critic's estimates before and right after each decision of its log, [2, decisions], as
    side 1's chances."""
    with np.load(path) as f:
        starts, said = np.searchsorted(f["game"], np.arange(len(f["names"]) + 1)), np.stack([f["critic"], f["after"]])
        return {str(name): said[:, a:b] for name, a, b in zip(f["names"], starts, starts[1:])}


def beside_in(path: Path) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """What it wrote of the moves drawn beside those that were played: by game (the decision that each was drawn at, in the log's
    order; the critic's estimate right after it, as side 1's chances)."""
    with np.load(path) as f:
        names, of, at, said = (f[k] for k in ("names", "beside_game", "beside_at", "beside"))
    starts = np.searchsorted(of, np.arange(len(names) + 1))
    return {str(name): (at[a:b], said[a:b]) for name, a, b in zip(names, starts, starts[1:])}


def words_on(folder: Path, games: Sequence[str]) -> Dict[str, np.ndarray]:
    """What the critic said before and right after each decision of `games`, by the file of `folder` over these very games that
    holds the most of its words."""
    games, best = sorted(games), None
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as f:
            if f["names"].tolist() == games:
                said, game = np.stack([f["critic"], f["after"]]), f["game"]
                if best is None or np.isfinite(said).sum() > np.isfinite(best[0]).sum():
                    best = said, game
    if best is None:
        raise ValueError(f"{folder} holds no words on these {len(games)} games, and --sure and --taught-by go by what was said of them")
    return dict(zip(games, np.split(best[0], np.flatnonzero(np.diff(best[1])) + 1, axis=1), strict=True))


def go_over(critic: Critic, folders: Sequence[Path], out: Path, teach: bool, sweeps: int = 1,
            pool: Optional[ProcessPoolExecutor] = None, limit: int = 0, both_ends: bool = False, begun: int = 0) -> Dict:
    """The critic reads the games of `folders`, or its network learns from them (`teach`) in so many `sweeps`; what was read of
    them first goes to `out`. With `both_ends` it reads them from both ends of their boards, and learns in every second sweep from
    the other ones. `begun`: the sweeps over these games that it has made before."""
    if not teach:
        with critic.as_its_mean():
            return _go_over(critic, folders, out, False, range(1), pool, limit, both_ends)
    return _go_over(critic, folders, out, True, range(begun, begun + sweeps), pool, limit, both_ends)


def _go_over(critic: Critic, folders: Sequence[Path], out: Path, teach: bool, sweeps: range, pool: Optional[ProcessPoolExecutor],
             limit: int, both_ends: bool) -> Dict:
    paths, seen, rows, begun = [p for d in folders for p in records_in(d)][:limit or None], {}, [], time.time()
    sure = critic.config.sure if teach else 1.0
    names = [p.name.removesuffix(RECORD_SUFFIX) for p in paths]
    said = words_on(out.parent, names) if sure < 1.0 else None
    told = words_on(Path(critic.config.taught_by), names) if teach and critic.config.taught_by else None
    for sweep in sweeps:
        order = list(paths)
        random.Random(f"{out.stem} {critic.steps} {sweep}").shuffle(order)
        source, group = games_in_order(order, critic.ck, pool, beside=not teach, both_ends=both_ends and sweep % 2 == int(teach),
                                       share=critic.config.readings if teach else 1.0, throws=critic.config.throws, sweep=sweep,
                                       sure=sure, said=said), []
        for i, game in enumerate(source):
            if told is not None:
                game.taught_by(told[game.name], critic.config.lam)
            group.append(game)
            if len(group) == critic.config.step_games or i == len(order) - 1:
                estimates, row = critic.teach(group) if teach else critic.walk(group)
                rows.append({**row, "sweep": sweep, "own_se": sum(float(((g.logged - g.z)[g.read] ** 2).sum()) for g in group)})
                for g, read in zip(group, estimates):
                    seen.setdefault(g.name, (*g.told(read), g.side_of, g.drawn.at))
                group = []
                if len(rows) % 10 == 0:
                    log.info("%s: %d of %d games, %d decisions in %.0f s; squared error %.4f, the players' %.4f", out.stem, i + 1,
                             len(order), sum(r["decisions"] for r in rows), time.time() - begun,
                             *(sum(r[k] for r in rows[-10:]) / sum(r["decisions"] for r in rows[-10:]) for k in ("se", "own_se")))
    names = sorted(seen)
    critic_, after = np.concatenate([seen[n][0] for n in names], axis=1)
    sizes, moves = ([len(seen[n][k]) for n in names] for k in (2, 3))
    part = out.with_suffix(".part.npz")
    np.savez(part, names=np.array(names), critic=critic_, after=after,
             game=np.repeat(np.arange(len(names), dtype=np.int32), sizes),
             index=np.concatenate([np.arange(n, dtype=np.int32) for n in sizes]),
             side=np.concatenate([seen[n][2] for n in names]),
             beside=np.concatenate([seen[n][1] for n in names]), beside_at=np.concatenate([seen[n][3] for n in names]),
             beside_game=np.repeat(np.arange(len(names), dtype=np.int32), moves))
    if teach:
        critic.save(out.parent)
    put_in_place(part, out)
    first = [r for r in rows if r["sweep"] == sweeps[0]]
    n, readings, more = (sum(r[k] for r in first) for k in ("decisions", "readings", "beside"))
    done = {"folders": [str(d) for d in folders], "taught": teach, "games": len(names), "decisions": n, "steps": critic.steps,
            "moves_beside": sum(moves), "boards_beside": more,
            **{k: sum(r[k] for r in first) / of for k, of in (("se", n), ("own_se", n), ("ce", readings))},
            "seconds": time.time() - begun,
            "rows_kept": float(np.mean([r["rows_kept"] for r in rows])) if "rows_kept" in rows[0] else None,
            "loss_scale": critic.scale.scale, "overflows": critic.scale.overflows}
    log.info("DONE %s: %s", out.stem, json.dumps(done))
    return done


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=Path, required=True,
                    help="the network that it starts from: a file, or a folder that this program wrote, whose optimizer goes on")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sweeps", type=int, default=1, help="how many times it goes over a set it learns from")
    ap.add_argument("--sweeps-before", type=int, default=0, metavar="N",
                    help="how many times it has gone over those sets in earlier runs: it goes on with the readings (--readings) and the "
                         "ends of the boards (--both-ends) whose turn it is")
    ap.add_argument("--games", type=int, default=0, help="of each set only so many (0: all)")
    ap.add_argument("--lam", type=float, default=CriticConfig.lam, help="the lambda of the returns that it is taught")
    ap.add_argument("--lr", type=float, default=CriticConfig.lr, help="the rate of the vectors, and of a matrix's first steps")
    ap.add_argument("--turned-lr", type=float, default=CriticConfig.turned_lr,
                    help="the matrices' rate along the axes of their gradients (wesnoth_ai/soap_after_adam.py)")
    ap.add_argument("--average", type=float, default=CriticConfig.average, metavar="DECAY",
                    help="the critic is the running mean of the weights that learn, of which a step leaves this much (0: the weights "
                         "as the last step left them)")
    ap.add_argument("--step-games", type=int, default=CriticConfig.step_games, help="games that a step is taken on")
    ap.add_argument("--readings", type=float, default=CriticConfig.readings, metavar="SHARE",
                    help="of a game that it learns from it makes this share of the readings, drawn at random, others in every sweep until "
                         "all have been made; what it writes of such a set has NaN at the others")
    ap.add_argument("--throws", type=int, default=CriticConfig.throws, metavar="N",
                    help="throw each fight's dice so many times more and leave their luck out of what it is taught, and out of its word "
                         "right after a fight (0: as they fell)")
    ap.add_argument("--sure", type=float, default=CriticConfig.sure, metavar="WORD",
                    help="learn nothing from the turns before which the critic was surer than this of who wins (0: even, 1: certain), by what "
                         "it said of the same games before: by the file of --out over them that holds the most words (default: learn from all)")
    ap.add_argument("--taught-by", default=CriticConfig.taught_by, metavar="FOLDER",
                    help="it learns the returns over the words that another critic left in this folder on the same games, each moment's own "
                         "word first (default: over its own later words)")
    ap.add_argument("--rows", type=int, default=CriticConfig.rows, help="rows a forward holds at most")
    ap.add_argument("--rows-under", type=float, default=CriticConfig.rows_under, metavar="LENGTH",
                    help="the way back goes over drawn rows: one whose gradient, of the summed loss, is shorter than this with "
                         "the chance of its length over it (0: over every row)")
    ap.add_argument("--near", type=int, default=None, metavar="RADIUS",
                    help="how far from a change the hexes are read again (wesnoth_ai/turn_rows.py), 1 at least; its network goes on so "
                         "(default: as it is)")
    ap.add_argument("--hexes-near", type=int, default=None, metavar="RADIUS",
                    help="of the map it reads the villages, the keeps, the castles and the hexes this near to a unit; its network goes on so "
                         "(default: as it is, and without the option ever given: every hex)")
    ap.add_argument("--own-view", action="store_true",
                    help="it sees no more than the side to move does; its network goes on so (default: as it is, and without the option "
                         "ever given: with the fog off)")
    ap.add_argument("--both-ends", action="store_true",
                    help="a set that is read is read from both ends of its boards, and a word is the mean of the two; one that it learns "
                         "from is gone over from their other ends in every second sweep (--sweeps)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fp32", action="store_true")
    copies_in_queue_option(ap)
    ap.add_argument("sets", nargs="+", metavar="[read:]NAME=DIR[,DIR]")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    hold_the_mode(a)
    if a.copies_in_queue:
        let_copies_run()
    give_way()
    pool = start_processes(a.workers, _idle)            # they load while this process does
    wait_for_turn()
    a.out.mkdir(parents=True, exist_ok=True)
    if not 0.0 <= a.average < 1.0:
        ap.error("--average lies from 0 to under 1")
    if not 0.0 < a.readings <= 1.0:
        ap.error("--readings is a share over 0, 1 at most")
    if a.throws < 0:
        ap.error("--throws is 0 at least")
    if not 0.0 < a.sure <= 1.0:
        ap.error("--sure lies over 0, 1 at most")
    if a.taught_by and a.throws:
        ap.error("--throws leaves the dice out of returns over its own words: --taught-by has others")
    config = CriticConfig(lam=a.lam, lr=a.lr, turned_lr=a.turned_lr, average=a.average, step_games=a.step_games, readings=a.readings,
                          throws=a.throws, sure=a.sure, taught_by=a.taught_by, rows=a.rows, rows_under=a.rows_under, fp16=not a.fp32)
    start = a.out if (a.out / "state.pt").exists() else a.start
    checkpoint = torch.load(start / "critic.pt" if start.is_dir() else start, map_location="cpu", weights_only=True)
    if a.near is not None:
        if a.near < 1:
            ap.error("--near is 1 at least")
        checkpoint["turn_form"] = a.near
    if a.hexes_near is not None:
        if a.hexes_near < 0:
            ap.error("--hexes-near is 0 at least")
        checkpoint["hexes_near"] = a.hexes_near
    if a.own_view:
        checkpoint["own_view"] = True
    critic = Critic(checkpoint, torch.device(a.device), config)
    if a.both_ends and critic.model.attention_distance:
        ap.error("--both-ends lays boards where a distance term would read other distances (wesnoth_ai/board_turn.py)")
    if start.is_dir():
        critic.take_up(torch.load(start / "state.pt", map_location="cpu", weights_only=True))
    for what in a.sets:
        name, _, folders = what.removeprefix("read:").partition("=")
        out, teach = a.out / f"{name}.npz", not what.startswith("read:")
        if out.exists():
            log.info("%s stands: not gone over again", out.name)
            continue
        done = go_over(critic, [Path(d) for d in folders.split(",")], out, teach, a.sweeps, pool, a.games, a.both_ends, a.sweeps_before)
        with open(a.out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"name": name, **done}) + "\n")
        if (a.out / "STOP").exists():
            log.info("STOP found after %s", name)
            break
    if pool is not None:
        pool.shutdown(cancel_futures=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
