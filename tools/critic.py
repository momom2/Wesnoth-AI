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

One result teaches little of a board's parts, and the game itself tells what became of
them. With --parts the network learns beside who wins how much of its hitpoints each
unit still has, and whose each village is, when the side-turns AHEAD begin
(`what_became`): a linear layer on their own rows, which training alone uses. The critic's
word stays who wins, and is taught by the results alone. (After KataGo's ownership
target, https://arxiv.org/abs/1902.10565.)

Where the play drew more moves beside the one it made (tools/decision_log.py,
`beside`), the simulator plays each of them on that decision's board and the critic
reads what it leads to, right behind that board and by the same words as after a
move that was played (`boards_beside`). It learns nothing from those boards: no
game went on from there.

With --readings SHARE only that share of a game's readings is made where the network
learns from it, drawn at random. Two readings in a row show boards that differ by one
move, and what the returns hold of chance is nearly the same in both, so most of them
say again what the others said; but each costs a row for every unit.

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
import itertools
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
from wesnoth_ai.model_output import TokenKind  # noqa: E402
from wesnoth_ai.pg_loss import result_cross_entropy  # noqa: E402
from wesnoth_ai.pg_records import Decision, decisions_of  # noqa: E402
from wesnoth_ai.server_priors import KIND_END_TURN, KIND_MOVE, KIND_RECRUIT, CompactActions, compact_action  # noqa: E402
from wesnoth_ai.soap_after_adam import SoapAfterAdam  # noqa: E402
from wesnoth_ai.turn_form import layout_of, turn_index, whole_turn  # noqa: E402
from wesnoth_ai.turn_rows import TurnLayout, TurnRows, villages_of, with_hexes_near, with_recruits_kept  # noqa: E402
from wesnoth_ai.turn_trunk import DrawnRows  # noqa: E402

log = logging.getLogger("critic")
AHEAD = (1, 2, 4, 8)                    # the side-turns from now whose beginnings tell what became of a board's parts (--parts)


# ---- the games ---------------------------------------------------------------------------------------------------
@dataclass
class Drawn:
    """The moves that the play drew beside those it made, in the log's order, and where they are read."""
    at: np.ndarray                      # int32 [moves]: the decision that each was drawn at
    read: np.ndarray                    # int32 [moves]: which of the game's readings is of the board it leads to; -1: it is the one played


@dataclass
class OpenGame:
    """A stored game read without fog, a turn of a side after the other. A
    turn's readings: one before each of its decisions, behind it those of the
    moves drawn beside the one played, and, if the game goes on after the
    turn, one once it is over."""
    name: str
    turns: List[TurnRows]
    lines: List[np.ndarray]             # which of each turn's readings are of the game as it was played
    drawn: Drawn
    sides: List[int]                    # whose turn each is
    z: float                            # side 1's result; a game that ended as decided counts as the estimate it was ended with
    logged: np.ndarray                  # the players' own estimates at its decisions, as side 1's chances
    places: List[np.ndarray]            # at which of its turn's moments each of `lines` stands: a decision's, or the turn's end
    spans: List[int]                    # how many such moments each turn has: all are read but where a share was asked for
    board: Optional[BoardTurn] = None   # what lays its board for the other end, if it is to be read from there too
    became: Optional[List[np.ndarray]] = None   # of each turn's rows of villages and units what became of them (`what_became`)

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
        sizes = self._decisions_of()
        return np.concatenate([a + x[x < n] for a, n, x in zip(np.cumsum([0, *sizes]), sizes, self.places)])

    def _decisions_of(self) -> List[int]:
        last = len(self.spans) - 1
        return [n - (i < last) for i, n in enumerate(self.spans)]

    def moments(self, turns: range) -> Tuple[np.ndarray, int]:
        """(how many moments after the first of `turns` begins each of their readings stands; how many after it the next turn's
        first reading does, or the game's result)."""
        begin = np.cumsum([0, *(self.spans[t] for t in turns)])
        onward = int(self.places[turns.stop][0]) if turns.stop < len(self.spans) else 0
        return np.concatenate([a + self.places[t] for a, t in zip(begin, turns)]), int(begin[-1]) + onward

    def told(self, read: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """Of the estimates at each turn's readings, as side 1's chances: ([2, decisions], those before and right after each
        decision, where the game's result follows the last; [moves], that right after each move drawn beside). NaN: not read."""
        line, last, d = [np.full(n, np.nan, np.float32) for n in self.spans], len(read) - 1, self.drawn
        for whole, r, x, at in zip(line, read, self.lines, self.places):
            whole[at] = r[x]
        said = np.stack([np.concatenate([r if i == last else r[:-1] for i, r in enumerate(line)]),
                         np.concatenate([np.append(r[1:], self.z) if i == last else r[1:] for i, r in enumerate(line)])])
        return said.astype(np.float32), np.where(d.read >= 0, np.concatenate(read)[d.read], said[1][d.at]).astype(np.float32)


def open_view(cs, types: Dict[str, int], factions: Dict[str, int], unit_row_version: int, hexes_near: Optional[int] = None,
              over: bool = False):
    """The board of `cs` as the side to move would see it with the fog off,
    the other side's faction told: a RawEncoded without masks, and with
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
    fork.core.set_globals({**at, "fog_on": False})
    if over:
        for u in fork.core.units_export():
            if u["side"] == at["current_side"]:
                fork.core.update_unit(u["id"], {"current_moves": 0, "has_attacked": True})
    raw = fork.encode_raw(type_to_id=types, faction_to_id=factions, unit_row_version=unit_row_version, **ENCODING)
    told = np.zeros_like(raw.their_faction_probs)
    told[raw.their_faction_id] = 1.0
    raw = dataclasses.replace(raw, observation=None, their_faction_probs=told, their_faction_id=0, core_masks=None)
    return raw if hexes_near is None else with_hexes_near(raw, hexes_near)


def boards_beside(cs, scenario_id: str, decision: Decision, name: str, how: Dict) -> Iterator[Tuple[int, object]]:
    """(which of the moves drawn beside `decision`'s, the board that it leads to as `open_view` reads it by `how`), but for the
    move that was played: its board is what came. A recruit's traits are drawn anew. Only walks and recruits are drawn beside
    (tools/decision_log.py), and neither ends a game."""
    from tools.wesnoth_sim import WesnothSim
    actor, kind, target, weapon, often = np.array(decision.beside, dtype=np.int32).T
    if not np.isin(kind, (KIND_MOVE, KIND_RECRUIT)).all():
        raise ValueError(f"{name}: a fight or an end of the turn was drawn beside: a record from before version 0.84")
    drawn = CompactActions(actor=actor, kind=kind, target=target, weapon=weapon, prior=often)
    seen = cs.encode_raw(type_to_id=how["types"], faction_to_id=how["factions"], masks=False,
                         unit_row_version=how["unit_row_version"], **ENCODING)       # as its player sees it: the indices are its own
    sim = WesnothSim.on_core(cs.fork(), scenario_id)
    for move, (*action, _) in enumerate(decision.beside):
        if tuple(action) != decision.action:
            yield move, open_view(sim.led_to(compact_action(drawn, move, seen), f"{name} {move}")[0], **how)


def side_turns(decisions: Sequence[Decision]) -> List[range]:
    """The decisions of each side's turn, by their places in the log."""
    starts = [i for i, d in enumerate(decisions)
              if i == 0 or d.side != decisions[i - 1].side or
              (decisions[i - 1].kind == KIND_END_TURN and not decisions[i - 1].refused)]
    return [range(a, b) for a, b in zip(starts, [*starts[1:], len(decisions)])]


def what_became(began: Sequence, read: Sequence[Sequence], sides: Sequence[int], rows: Sequence[TurnRows]) -> List[np.ndarray]:
    """Of each turn's rows of villages and units, a reading's after those of the reading before it and its villages first, what had
    become of them when each of the side-turns AHEAD began, [rows, AHEAD]: whose a village was (1: the reader's, 0: the other
    side's, 1/2: nobody's), and a unit's hitpoints as a share of the most it can have (0: it was dead). NaN: the game was over.
    `began`: the board as each turn began; `read`: every reading of each turn, whose it is in `sides`; `rows`: the turns, in which a
    hex stands where it is new."""
    names = {u: i for i, u in enumerate(dict.fromkeys(u for raw in itertools.chain(began, *read) for u in raw.unit_ids))}
    places = np.unique(np.concatenate([villages_of(raw)[1] for raw in began]))
    V, were = len(places), np.zeros((len(began), len(places) + len(names)), np.float32)
    for at, raw, side in zip(were, began, sides):
        which, where = villages_of(raw)
        ours, theirs = np.asarray(raw.hex_dynamic_flags)[which, 1:3].T
        at[np.searchsorted(places, where)] = (ours - theirs) * (1 if side == 1 else -1)
        at[[V + names[u] for u in raw.unit_ids]] = np.asarray(raw.unit_feats)[:, 1]
    out = []
    for k, (raws, side, turn) in enumerate(zip(read, sides, rows)):
        of = np.concatenate([x for raw, new in zip(raws, turn.raws) for x in (np.searchsorted(places, villages_of(new)[1]),
                                                                              [V + names[u] for u in raw.unit_ids])]).astype(np.int64)
        became = np.full((len(of), len(AHEAD)), np.nan, np.float32)
        for h, ahead in enumerate(AHEAD):
            if k + ahead < len(read):
                then = were[k + ahead][of]
                became[:, h] = np.where(of < V, 0.5 + (0.5 if side == 1 else -0.5) * then, then)
        out.append(became)
    return out


def _read_at(spans: Sequence[int], share: float, draw: random.Random) -> List[np.ndarray]:
    """Of each turn's so many moments those that are read: all, or each by the chance `share`, and one at least."""
    if share >= 1.0:
        return [np.arange(n) for n in spans]
    return [np.array([i for i in range(n) if draw.random() < share] or [draw.randrange(n)]) for n in spans]


def open_game(path: Path, checkpoint: Dict, beside: bool = True, both_ends: bool = False, share: float = 1.0) -> OpenGame:
    """The game record at `path` as the network of `checkpoint` reads it, with what the moves drawn beside lead to if `beside`,
    to be read from the board's other end too if `both_ends` and it has one. Where every reading is of the game as it was
    played, without `beside`, a network that learns it is told what became of the boards' parts, and only a `share` of the
    readings may be made, drawn at random."""
    if beside and share < 1.0:
        raise ValueError("a game is read whole with the moves drawn beside")
    rec = read_record(path)
    decisions = decisions_of(rec)
    how = {"types": checkpoint["unit_type_to_id"], "factions": checkpoint["faction_to_id"],
           "unit_row_version": int(checkpoint["unit_row_version"]), "hexes_near": checkpoint.get("hexes_near")}
    name, turns = path.name.removesuffix(RECORD_SUFFIX), side_turns(decisions)
    ends = {t[-1] for t in turns[:-1]}
    spans = [len(t) + (t[-1] in ends) for t in turns]
    places = _read_at(spans, share, random.Random(f"{name} {both_ends}"))
    parts, began = bool(checkpoint.get("parts_share")) and not beside, []
    read: List[List] = [[]]
    lines: List[List[int]] = [[]]
    first = 0                                                                 # the turn's first reading, among the game's
    at = np.repeat(np.arange(len(decisions), dtype=np.int32), [len(beside and d.beside or ()) for d in decisions])
    led = np.full(len(at), -1, np.int32)
    end = None
    for i, cs in replayed(rec, decisions):
        if both_ends and not i:
            end = board_turn(cs.to_state().map.hexes)
        moment, asked = i - turns[len(read) - 1][0], places[len(read) - 1]
        if moment in asked or parts and not moment:
            view = open_view(cs, **how)
            if parts and not moment:
                began.append(view)
            if moment in asked:
                lines[-1].append(len(read[-1]))
                read[-1].append(view)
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
    z = {1: 1.0, 2: -1.0}.get(rec["winner"], 0.0) * worth(rec)
    sides = [decisions[t[0]].side for t in turns]
    rows = [with_recruits_kept(whole_turn(raws, int(checkpoint["turn_form"]))) for raws in read]
    return OpenGame(name=name, z=z, sides=sides, turns=rows, lines=[np.array(x) for x in lines], places=places, spans=spans, board=end,
                    became=what_became(began, read, sides, rows) if parts else None,
                    drawn=Drawn(at, led), logged=np.array([d.v if d.side == 1 else -d.v for d in decisions], np.float32))


def _idle() -> None:
    import psutil
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if sys.platform == "win32" else 19)


def _sent(path: Path, checkpoint: Dict, beside: bool, both_ends: bool, share: float) -> object:
    return packed(open_game(path, checkpoint, beside, both_ends, share))


def games_in_order(paths: Iterable[Path], checkpoint: Dict, pool: Optional[ProcessPoolExecutor], beside: bool = True,
                   ahead: int = 64, both_ends: bool = False, share: float = 1.0) -> Iterator[OpenGame]:
    """The games of `paths` in their order (`open_game`), built by `pool` (None: here) at most `ahead` before they are asked for."""
    what = {k: checkpoint.get(k) for k in ("unit_type_to_id", "faction_to_id", "unit_row_version", "turn_form", "hexes_near",
                                           "parts_share")}
    if pool is None:
        yield from (open_game(path, what, beside, both_ends, share) for path in paths)
        return
    waiting: Deque = deque()
    it = iter(paths)
    try:
        while True:
            while len(waiting) < ahead and (path := next(it, None)) is not None:
                waiting.append(pool.submit(_sent, path, what, beside, both_ends, share))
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


@dataclass(frozen=True)
class CriticConfig:
    lam: float = 0.95
    lr: float = 3e-5                    # the vectors', and the first steps'
    turned_lr: float = 1e-4             # the matrices', along the axes of their gradients (wesnoth_ai/soap_after_adam.py)
    average: float = 0.99               # what a step leaves of the mean of the weights before it; 0: no mean
    step_games: int = 16
    readings: float = 1.0               # of a game that it learns from, the share of the readings that are made, drawn at random
    rows: int = ROWS                    # a forward's, at most
    rows_under: float = 0.0             # the way back over drawn rows (wesnoth_ai/turn_trunk.py); 0: over all
    fp16: bool = True


class Critic:
    """The network, its estimates and its teaching. `mean`: the running mean of its weights over the `averaged` steps taken so
    far, which is the critic; None before the first, or without one: then the weights as they stand are. `parts`: the layer that
    says what will have become of a unit (the first AHEAD outputs) and of a village (the others), on their own rows; None: it
    learns the results alone."""

    def __init__(self, checkpoint: Dict, device: torch.device, config: CriticConfig):
        from tools.pg_pass import network_of
        if not checkpoint.get("turn_form"):
            raise SystemExit("a critic reads a side's turn as one sequence: this network reads each decision alone")
        self.ck, self.config, self.device = checkpoint, config, device
        self.encoder, self.model = network_of(checkpoint, device)
        self.fp16 = config.fp16 and device.type == "cuda"
        self.atoms = self.model._value_atoms.float()
        self.params = [p for m in (self.model, self.encoder) for p in m.parameters() if p.requires_grad]
        self.parts: Optional[torch.nn.Linear] = None
        if checkpoint.get("parts_share"):
            self.parts = torch.nn.Linear(self.model.d_model, 2 * len(AHEAD)).to(device)
            self.parts.load_state_dict(checkpoint.get("parts") or {k: torch.zeros_like(v) for k, v in self.parts.state_dict().items()})
            self.params += self.parts.parameters()              # the last ones: a state from before them goes on for the others
        self.opt = SoapAfterAdam(self.params, config.lr, config.turned_lr, self.model.d_model, (BETA1, BETA2), EPS)
        self.scale, self.steps = LossScale(), 0
        self.mean: Optional[List[torch.Tensor]] = None
        self.averaged = 0

    def logits(self, turns: Sequence[TurnRows], boards: Sequence[Optional[BoardTurn]] = (None,), lying: bool = True) -> torch.Tensor:
        return self._forward(turns, boards, lying)[0]

    def _forward(self, turns: Sequence[TurnRows], boards: Sequence[Optional[BoardTurn]],
                 lying: bool = True) -> Tuple[torch.Tensor, torch.Tensor, TurnLayout]:
        """(the value head's logits [1, readings, atoms], turn after turn, the rows they come from, where each row stands); if each
        turn has its board's turn in `boards`, logits [2, readings, atoms]: as the boards lie, and from their other ends. Without
        `lying` from these ends alone."""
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
            said = [self.model.turn_values(self.encoder.embed_staged(end), index, held) for end in ends]
            return torch.stack([v.float() for v, _ in said]), said[0][1], layout

    def _of_the_parts(self, x: torch.Tensor, layout: TurnLayout, turns: Sequence[TurnRows], became: Sequence[np.ndarray]) -> torch.Tensor:
        """The cross-entropy of what the rows `x` say will have become of the boards' parts, summed over the turns' readings: for
        each the mean over its turn's rows of units and the AHEAD, and the same over the villages'. The layer's outputs are read the
        square root of its width times as large: it begins at zero, and at the rate of the weights inside it would take thousands
        of steps to reach what its rows tell."""
        village = np.concatenate([np.asarray(r.hex_modifier_flags)[:, 0] > 0 for t in turns for r in t.raws])
        rows = np.sort(np.concatenate([np.flatnonzero(layout.kind == TokenKind.UNIT), layout.hex_at[village]]))
        unit, came = layout.kind[rows] == TokenKind.UNIT, np.concatenate(became)
        if len(came) != len(rows):
            raise ValueError(f"what became of {len(came)} rows of units and villages is told, for {len(rows)}")
        one = 2 * (np.searchsorted(layout.cu_seqlens, rows, side="right") - 1) + unit             # which turn's, and which kind
        each = np.repeat([t.decisions for t in turns], 2) / np.maximum(np.bincount(one, minlength=2 * len(turns)), 1) / len(AHEAD)
        known = np.isfinite(came)
        rows, unit, came, weight = (to_device(torch.from_numpy(a), self.device, pin=False) for a in (
            rows, unit[:, None], np.where(known, came, 0.0).astype(np.float32), (known * each[one][:, None]).astype(np.float32)))
        said = self.parts(x.index_select(0, rows).float()) * math.sqrt(self.model.d_model)
        said = torch.where(unit, said[:, :len(AHEAD)], said[:, len(AHEAD):])
        return torch.nn.functional.binary_cross_entropy_with_logits(said, came, weight=weight, reduction="sum")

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
        board's turn is read from both ends, and learned from at the other
        alone. A network that learns what becomes of the parts adds
        `parts_share` of that cross-entropy's sum (`_of_the_parts`), which is
        the third of the sums then."""
        z = to_device(torch.tensor([g.z for g in games], dtype=torch.float32), self.device, pin=False)
        after, onward = z.clone(), z.clone()                          # each game's estimate and return after the turns read next
        sums = torch.zeros(3, dtype=torch.float64, device=self.device)
        read, places, readings, played = [], [], [], 0
        with torch.set_grad_enabled(teach):
            for part in self._parts(games):
                which = [(games[i], t) for i, ts in part.items() for t in ts]
                turns, lines = [g.turns[t] for g, t in which], [g.lines[t] for g, t in which]
                starts, sizes = np.cumsum([0, *(t.decisions for t in turns)]), np.array([len(x) for x in lines])
                moments = [games[i].moments(ts) for i, ts in part.items()]
                stretches = np.array([len(at) for at, _ in moments])                                 # a game's readings
                closing = (np.cumsum(sizes) - 1)[[t + 1 < len(g.turns) and g.places[t][-1] == g.spans[t] - 1
                                                  for g, t in which]]                                # they stand at no decision
                logits, x, layout = self._forward(turns, [g.board for g, _ in which], lying=not teach)
                with torch.no_grad():
                    of, sign, on, first, at, closing = (to_device(torch.from_numpy(x), self.device, pin=False) for x in (
                        np.repeat(list(part), stretches),
                        np.repeat([1.0 if g.sides[t] == 1 else -1.0 for g, t in which], np.diff(starts)).astype(np.float32),
                        np.concatenate([a + x for a, x in zip(starts, lines)]), np.cumsum([0, *stretches[:-1]]),
                        np.array(list(part), dtype=np.int64), closing))
                    own, value, later = (to_device(torch.from_numpy(x), self.device, pin=False)
                                         for x in returns_within(*zip(*moments), self.config.lam))
                    every = (torch.softmax(logits, dim=-1) * self.atoms).sum(-1).mean(0) * sign
                    v = every[on]
                    g = own @ v + value * after[of] + later * onward[of]
                    goal, counts = torch.zeros_like(every), torch.zeros_like(every)          # a move not played teaches nothing
                    goal.index_copy_(0, on, (g * sign[on]).clamp(-1.0, 1.0))
                    counts.index_fill_(0, on, 1.0)
                ce, of_parts = result_cross_entropy(logits[0], goal) * counts, torch.zeros((), device=self.device)
                if teach:
                    loss = ce.sum()
                    if self.parts is not None:
                        of_parts = self._of_the_parts(x, layout, turns, [g.became[t] for g, t in which])
                        loss = loss + self.ck["parts_share"] * of_parts
                    (loss * scale).backward()
                with torch.no_grad():
                    after.index_copy_(0, at, v[first])
                    onward.index_copy_(0, at, g[first])
                    miss = ((v - z[of]) ** 2).index_fill_(0, closing, 0.0)
                    sums += torch.stack([ce.detach().sum(), miss.sum(), of_parts.detach()]).double()
                read.append(every)
                places += [(i, t) for i, ts in part.items() for t in ts]
                readings += np.diff(starts).tolist()
                played += len(v)
        all_v = to_host(torch.cat(read)).numpy()
        by_turn = dict(zip(places, np.split(all_v, np.cumsum(readings)[:-1])))
        estimates = [[by_turn[i, t] for t in range(len(g.turns))] for i, g in enumerate(games)]
        ce, se, of_parts = (float(x) for x in to_host(sums))
        return estimates, {"decisions": sum(len(g.read) for g in games), "readings": played, "beside": len(all_v) - played,
                           "ce": ce, "se": se, **({"parts": of_parts} if teach and self.parts is not None else {})}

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
                    **({} if self.parts is None else {"parts": state(self.parts)}),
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
        critic that was no mean: a mean of it begins with the next step. One from before the critic learned of the parts has none
        for their layer, which begins."""
        if "weights" in state:
            if self.config.average:
                self.mean, self.averaged = [p.detach().clone() for p in self.params], int(state["averaged"])
            own = [to_device(w, p.device, pin=False) for w, p in zip(state["weights"], self.params)]
            self._hold([*own, *(p.detach().clone() for p in self.params[len(own):])])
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


def go_over(critic: Critic, folders: Sequence[Path], out: Path, teach: bool, sweeps: int = 1,
            pool: Optional[ProcessPoolExecutor] = None, limit: int = 0, both_ends: bool = False) -> Dict:
    """The critic reads the games of `folders`, or its network learns from them (`teach`) in so many `sweeps`; what was read of
    them first goes to `out`. With `both_ends` it reads them from both ends of their boards, and learns in every second sweep from
    the other ones."""
    if not teach:
        with critic.as_its_mean():
            return _go_over(critic, folders, out, False, 1, pool, limit, both_ends)
    return _go_over(critic, folders, out, True, sweeps, pool, limit, both_ends)


def _go_over(critic: Critic, folders: Sequence[Path], out: Path, teach: bool, sweeps: int, pool: Optional[ProcessPoolExecutor],
             limit: int, both_ends: bool) -> Dict:
    paths, seen, rows, begun = [p for d in folders for p in records_in(d)][:limit or None], {}, [], time.time()
    for sweep in range(sweeps):
        order = list(paths)
        random.Random(f"{out.stem} {critic.steps} {sweep}").shuffle(order)
        source, group = games_in_order(order, critic.ck, pool, beside=not teach, both_ends=both_ends and sweep % 2 == int(teach),
                                       share=critic.config.readings if teach else 1.0), []
        for i, game in enumerate(source):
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
    first = [r for r in rows if r["sweep"] == 0]
    n, readings, more = (sum(r[k] for r in first) for k in ("decisions", "readings", "beside"))
    done = {"folders": [str(d) for d in folders], "taught": teach, "games": len(names), "decisions": n, "steps": critic.steps,
            "moves_beside": sum(moves), "boards_beside": more,
            **{k: sum(r[k] for r in first) / of for k, of in (("se", n), ("own_se", n), ("ce", readings), ("parts", readings))
               if k in first[0]},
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
                    help="of a game that it learns from it makes this share of the readings, drawn at random; what it writes of such a set "
                         "has NaN at the others")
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
    ap.add_argument("--parts", type=float, default=None, metavar="SHARE",
                    help="it learns beside the results what becomes of each unit and village, whose cross-entropy counts this much beside "
                         "theirs; its network goes on so (default: as it is, and without the option ever given: the results alone)")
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
    config = CriticConfig(lam=a.lam, lr=a.lr, turned_lr=a.turned_lr, average=a.average, step_games=a.step_games, readings=a.readings,
                          rows=a.rows, rows_under=a.rows_under, fp16=not a.fp32)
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
    if a.parts is not None:
        if a.parts < 0:
            ap.error("--parts is no negative share")
        checkpoint["parts_share"] = a.parts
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
        done = go_over(critic, [Path(d) for d in folders.split(",")], out, teach, a.sweeps, pool, a.games, a.both_ends)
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
