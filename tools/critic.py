"""A critic: a network that training alone uses, to say who is winning
(training/metrics/lesson_truth_20261230/README.md, "A network that judges").

    python tools/critic.py --start critic.pt --out RUN [--sweeps N] NAME=DIR[,DIR] ... [read:NAME=DIR ...]

It may see what neither player sees (user ruling 2026-10-19), so it reads each
decision from its side's view with the fog off: every unit, the other side's
faction, gold and income (`open_view`). One turn is then all it needs, and it has
no memory of those before. Once a turn is over it reads the board again as that
turn leaves it, from the same side: so what it says before a decision and right
after it are one reader's words, the end of a turn too. The other side's view of
the same board, which comes next, may say something else.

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

Where the play drew more moves beside the one it made (tools/decision_log.py,
`beside`), the simulator takes the turn again with each of them in that one's
place (tools/finished_turns.py), and the critic reads the boards on which it then
ends, behind the one on which it did end: its word on a board does not count on
the moves that are still to come in the turn. Of those readings it learns nothing:
no game went on from there.

With `CriticConfig.moves` it learns to foretell the players' moves too, by its own policy heads on the same trunk: what a board is
worth hangs on what the network that plays will do on it, and every decision of a game tells that, where its result tells one
thing of them all.

The program goes over stored games, one named set of folders after the other and
each set's games in a drawn order, a step of Adam every --step-games games. What
it reads before and after each decision of a game and of the turns' ends, before the
step that the game is part of, it writes to RUN/NAME.npz (`estimates_in`,
`beside_in`): a critic's word on a game never comes from that game's own result. By those the learning pass weighs a
round's decisions (tools/pg_game_pass.py --critic-estimates;
scripts/simple_loop_local.py --critic runs both). A set marked `read:` is read and
not taught. RUN/critic.pt and state.pt, its optimizer's, are written after each
set, right before the set's own file gets its name, and a set whose file stands is
not gone over again.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from scripts.local_machine import put_in_place  # noqa: E402
from tools.decided_games import worth  # noqa: E402
from tools.finished_turns import exchanged, finish, order_of  # noqa: E402
from tools.early import wait_for_turn  # noqa: E402
from tools.pg_adam_step import BETA1, BETA2, EPS  # noqa: E402
from tools.pg_loss_scale import LossScale  # noqa: E402
from tools.pg_positions import RECORD_SUFFIX, action_is_legal, read_record, replayed, start_processes  # noqa: E402
from tools.preencode_sequences import ENCODING  # noqa: E402
from tools.turn_data import copies_in_queue_option, hold_the_mode  # noqa: E402
from tools.turn_walk import ROWS  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run, to_device, to_host  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.pg_loss import action_log_probs, result_cross_entropy, stage_actions  # noqa: E402
from wesnoth_ai.pg_records import ActionKey, Decision, decisions_of  # noqa: E402
from wesnoth_ai.server_priors import KIND_END_TURN, KIND_RECRUIT, PackedMasks, core_packed_masks  # noqa: E402
from wesnoth_ai.turn_form import layout_of, turn_index, whole_turn  # noqa: E402
from wesnoth_ai.turn_rows import TurnRows  # noqa: E402
from wesnoth_ai.turn_trunk import DrawnRows  # noqa: E402

log = logging.getLogger("critic")


# ---- the games ---------------------------------------------------------------------------------------------------
@dataclass
class Drawn:
    """The moves that the play drew beside those it made, in the log's order, and where they are read."""
    at: np.ndarray                      # int32 [moves]: the decision that each was drawn at
    boards: np.ndarray                  # int32 [moves]: the boards that stand for it; 0: it is the one played, and the turn ended as it did
    won: np.ndarray                     # float32 [moves]: side 1's results of those boards on which the game is over, added up
    read: np.ndarray                    # int32 [the others, 2]: which of the game's readings each is, and which move it is of


@dataclass
class OpenGame:
    """A stored game read without fog, a turn of a side after the other. A
    turn's readings: one before each of its decisions, behind it that of the
    same board with the turn over where its end was drawn beside the move
    played, then the one on which the turn ended, and those on which it would
    have ended with each other move that was drawn."""
    name: str
    turns: List[TurnRows]
    lines: List[np.ndarray]             # which of each turn's readings stand between the changes of the game as it was played
    made: List[List[Optional[Made]]]    # what the player did at each of those (None: nothing, or no legal move of this view)
    drawn: Drawn
    stopped: int                        # the last turn's reading of the board that the game stopped on, none of its `lines`; -1: a leader died
    sides: List[int]                    # whose turn each is
    z: float                            # side 1's result; a game that ended as decided counts as the estimate it was ended with
    logged: np.ndarray                  # the players' own estimates at its decisions, as side 1's chances

    @property
    def decisions(self) -> int:
        return len(self.logged)

    @property
    def side_of(self) -> np.ndarray:
        """Whose each decision is."""
        last = len(self.turns) - 1
        return np.repeat(self.sides, [len(x) - (i < last) for i, x in enumerate(self.lines)]).astype(np.int8)

    def told(self, read: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Of the estimates at each turn's readings, as side 1's chances: ([2, decisions], those before and right after each
        decision, where the game's result follows the last; [decisions], that of the board on which the decision's turn ended, or
        the result where a leader died in it; [moves], that of the board on which it would have ended with each move drawn
        beside, the mean over its boards)."""
        line, last = [r[x] for r, x in zip(read, self.lines)], len(read) - 1
        ends = [r[-1] for r in line[:-1]] + [self.z if self.stopped < 0 else read[-1][self.stopped]]
        ended = np.repeat(ends, [len(r) - (i < last) for i, r in enumerate(line)])
        said = np.stack([np.concatenate([r if i == last else r[:-1] for i, r in enumerate(line)]),
                         np.concatenate([np.append(r[1:], self.z) if i == last else r[1:] for i, r in enumerate(line)])])
        d = self.drawn
        total = d.won + np.bincount(d.read[:, 1], np.concatenate(read)[d.read[:, 0]], minlength=len(d.at))
        return said.astype(np.float32), ended.astype(np.float32), \
            np.where(d.boards > 0, total / np.maximum(d.boards, 1), ended[d.at]).astype(np.float32)


def open_view(cs, types: Dict[str, int], factions: Dict[str, int], unit_row_version: int, over: bool = False, masks: bool = False):
    """The board of `cs` as the side to move would see it with the fog off,
    the other side's faction told: a RawEncoded, with `masks` the legal moves of
    that view in it. `over`: as the
    end of its turn leaves it, with nothing more that a unit of its could do and
    no word of the recruits that were refused in it.
    None keeps its moves, one that never moved neither, though they were the
    only sign that it will rest: with them a turn that was ended early reads
    as one that still goes on, and its board as better than it is
    (training/metrics/lesson_truth_20261230/README.md, "What a turn ended
    early is worth")."""
    fork = cs.fork()
    at = fork.core.globals_export()
    fork.core.set_globals({**at, "fog_on": False})
    if over:
        fork.core.set_recruit_rejected([])
        for u in fork.core.units_export():
            if u["side"] == at["current_side"]:
                fork.core.update_unit(u["id"], {"current_moves": 0, "has_attacked": True})
    raw = fork.encode_raw(type_to_id=types, faction_to_id=factions, unit_row_version=unit_row_version, masks=masks, **ENCODING)
    told = np.zeros_like(raw.their_faction_probs)
    told[raw.their_faction_id] = 1.0
    return dataclasses.replace(raw, observation=None, their_faction_probs=told, their_faction_id=0,
                               core_masks=raw.core_masks if masks else None)


Made = Tuple[PackedMasks, ActionKey]                    # the legal moves of a view and one of them, in the view's own numbers


def made_there(cs, decision: Decision, view, how: Dict) -> Optional[Made]:
    """What `decision` chose on the board of `cs`, in the numbers of `view`, that board without fog and with its masks. None where
    it is no legal move there: a unit that the player did not see stands in its way."""
    masks = core_packed_masks(view)
    actor, kind, target, weapon = decision.action
    if kind == KIND_END_TURN:
        action = (masks.n_units + masks.n_recruits, kind, target, weapon)
        return (masks, action) if action_is_legal(masks, action) else None
    seen = cs.encode_raw(type_to_id=how["types"], faction_to_id=how["factions"], masks=False,
                         unit_row_version=how["unit_row_version"], **ENCODING)       # as its player saw it: the choice's numbers are its own

    def place(xs, ys, x, y) -> int:
        return next(iter(np.flatnonzero((xs == x) & (ys == y)).tolist()), -1)

    units = len(seen.unit_xs)
    actor = (masks.n_units + actor - units if kind == KIND_RECRUIT
             else place(view.unit_xs, view.unit_ys, seen.unit_xs[actor], seen.unit_ys[actor]))
    action = (actor, kind, place(view.hex_xs, view.hex_ys, seen.hex_xs[target], seen.hex_ys[target]), weapon)
    return (masks, action) if action_is_legal(masks, action) else None


def side_turns(decisions: Sequence[Decision]) -> List[range]:
    """The decisions of each side's turn, by their places in the log."""
    starts = [i for i, d in enumerate(decisions)
              if i == 0 or d.side != decisions[i - 1].side or
              (decisions[i - 1].kind == KIND_END_TURN and not decisions[i - 1].refused)]
    return [range(a, b) for a, b in zip(starts, [*starts[1:], len(decisions)])]


def open_game(path: Path, checkpoint: Dict, moves: bool = False) -> OpenGame:
    """The game record at `path` as the network of `checkpoint` reads it, with `moves` also what the players did."""
    rec = read_record(path)
    decisions = decisions_of(rec)
    how = {"types": checkpoint["unit_type_to_id"], "factions": checkpoint["faction_to_id"],
           "unit_row_version": int(checkpoint["unit_row_version"])}
    name, turns = path.name.removesuffix(RECORD_SUFFIX), side_turns(decisions)
    ends = {t[-1] for t in turns}
    read: List[List] = [[]]
    lines: List[List[int]] = [[]]
    made: List[List[Optional[Made]]] = [[]]
    first, stopped = 0, -1                                                    # the turn's first reading, among the game's
    at = np.repeat(np.arange(len(decisions), dtype=np.int32), [len(d.beside or ()) for d in decisions])
    boards, won, found = np.zeros(len(at), np.int32), np.zeros(len(at), np.float32), []
    orders, drawn = [], []                                                    # the turn's, and its decisions with moves drawn beside

    def stands_for(move: int, cs, winner: Optional[int] = None) -> None:
        boards[move] += 1
        if winner is not None:
            won[move] += {1: 1.0, 2: -1.0}.get(winner, 0.0)
        else:
            found.append((first + len(read[-1]), move))
            read[-1].append(open_view(cs, over=True, **how))

    for i, cs in replayed(rec, decisions):
        d, begun = decisions[i], len(orders)
        lines[-1].append(len(read[-1]))
        view = open_view(cs, masks=moves, **how)
        made[-1].append(made_there(cs, d, view, how) if moves else None)
        read[-1].append(dataclasses.replace(view, core_masks=None) if moves else view)
        if d.beside and d.kind != KIND_END_TURN:            # what would have followed another move than the turn's end, nobody knows
            of = int(np.searchsorted(at, i))
            drawn.append((of, d, begun, cs.fork(), f"{name} {i}"))
            for move, b in enumerate(d.beside):
                if b[1] == KIND_END_TURN:
                    stands_for(of + move, cs)
        if not d.refused:
            orders.append(order_of(cs.core, rec["commands"][d.cmd], d.side))
        if i not in ends:
            continue
        board = cs.fork()
        winner = finish(board, orders[begun:], d.side, rec["scenario_id"])
        if winner is None:
            if i < len(decisions) - 1:
                lines[-1].append(len(read[-1]))
                made[-1].append(None)
            else:
                stopped = len(read[-1])
            read[-1].append(open_view(board, over=True, **how))
        for of, d, begun, board, salt in drawn:
            for move, core, winner in exchanged(board, orders[begun:], rec["scenario_id"], d, salt, how):
                stands_for(of + move, core, winner)
        orders, drawn = [], []
        if i < len(decisions) - 1:
            first += len(read[-1])
            read.append([])
            lines.append([])
            made.append([])
    z = {1: 1.0, 2: -1.0}.get(rec["winner"], 0.0) * worth(rec)
    return OpenGame(name=name, z=z, sides=[decisions[t[0]].side for t in turns],
                    turns=[whole_turn(raws, int(checkpoint["turn_form"])) for raws in read],
                    lines=[np.array(x) for x in lines], made=made,
                    drawn=Drawn(at, boards, won, np.array(found, dtype=np.int32).reshape(-1, 2)), stopped=stopped,
                    logged=np.array([d.v if d.side == 1 else -d.v for d in decisions], dtype=np.float32))


def _idle() -> None:
    import psutil
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if sys.platform == "win32" else 19)


def games_in_order(paths: Iterable[Path], checkpoint: Dict, pool: Optional[ProcessPoolExecutor],
                   ahead: int = 64, moves: bool = False) -> Iterator[OpenGame]:
    """The games of `paths` in their order, built by `pool` (None: here) at most `ahead` before they are asked for."""
    what = {k: checkpoint[k] for k in ("unit_type_to_id", "faction_to_id", "unit_row_version", "turn_form")}
    if pool is None:
        yield from (open_game(path, what, moves) for path in paths)
        return
    waiting: Deque = deque()
    it = iter(paths)
    try:
        while True:
            while len(waiting) < ahead and (path := next(it, None)) is not None:
                waiting.append(pool.submit(open_game, path, what, moves))
            if not waiting:
                return
            yield waiting.popleft().result()
    finally:
        for f in waiting:
            f.cancel()


# ---- the network -------------------------------------------------------------------------------------------------
def returns_within(sizes: Sequence[int], lam: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What gives the lambda-returns at the readings of some turns, `sizes`
    of them each, laid out one turn after the other: (`own` [n, n], `value`
    [n], `later` [n]) with G = own v + value * (the estimate after the turn) +
    later * (the return there). The one after a game's last turn is its result,
    both times."""
    n = sum(sizes)
    own, value, later = np.zeros((n, n), np.float32), np.empty(n, np.float32), np.empty(n, np.float32)
    start = 0
    for size in sizes:
        ahead = np.arange(size)[None] - np.arange(size)[:, None]              # how far a decision lies after another
        own[start:start + size, start:start + size] = np.where(ahead > 0, (1 - lam) * lam ** np.maximum(ahead - 1, 0), 0.0)
        left = np.arange(size, 0, -1)                                         # the changes from each to the turn's end
        value[start:start + size], later[start:start + size] = (1 - lam) * lam ** (left - 1), lam ** left
        start += size
    return own, value, later


@dataclass(frozen=True)
class CriticConfig:
    lam: float = 0.95
    lr: float = 3e-5
    step_games: int = 16
    rows: int = ROWS                    # a forward's, at most
    rows_under: float = 0.0             # the way back over drawn rows (wesnoth_ai/turn_trunk.py); 0: over all
    fp16: bool = True
    moves: float = 0.0                  # what -log p of a move that a player made weighs beside a reading's cross-entropy


class Critic:
    """The network, its estimates and its teaching."""

    def __init__(self, checkpoint: Dict, device: torch.device, config: CriticConfig):
        from tools.pg_pass import head_shapes, network_of
        if not checkpoint.get("turn_form"):
            raise SystemExit("a critic reads a side's turn as one sequence: this network reads each decision alone")
        self.ck, self.config, self.device = checkpoint, config, device
        self.encoder, self.model = network_of(checkpoint, device)
        self.fp16 = config.fp16 and device.type == "cuda"
        self.atoms, self.shapes = self.model._value_atoms.float(), head_shapes(self.model)
        self.params = [p for m in (self.model, self.encoder) for p in m.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(self.params, lr=config.lr, betas=(BETA1, BETA2), eps=EPS)
        self.scale, self.steps = LossScale(), 0

    def logits(self, turns: Sequence[TurnRows], made: Sequence[Optional[Made]] = ()) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """(The value head's logits [readings, atoms], turn after turn; with `made`, the move made at each reading or None, the sum
        of -log p of those moves by the policy heads.)"""
        slots = self.model.memory_slots
        layout = layout_of(turns, slots, closing=False)
        memory = self.model.initial_memory(slots).to(self.device)[None].expand(len(turns), -1, -1)
        staged = self.encoder.stage_raws([r for t in turns for r in t.raws], device=self.device)
        index = turn_index(layout, self.device)
        with self.model.autocast_with_copy(self.device.type, torch.float16 if self.fp16 else None, self.fp16):
            held, streams = MemoryBatch(padded=memory, counts=[slots] * len(turns)), self.encoder.embed_staged(staged)
            if not any(made):
                return self.model.turn_values(streams, index, held).float(), None
            out, _ = self.model.forward_turns(streams, index, held)
        out, rows = out.float32(), [i for i, m in enumerate(made) if m is not None]
        batch = stage_actions(rows, *zip(*(made[i] for i in rows)), layout.A_max, layout.H_max, *self.shapes, self.device)
        return out.value_logits, -action_log_probs(out, batch).sum()

    def _parts(self, games: Sequence[OpenGame], live: Sequence[int], back: int) -> List[List[int]]:
        """The `back`th turns from the end of the games `live`, in forwards of at most `rows` rows."""
        parts, held = [], 0
        for g in live:
            n = games[g].turns[-1 - back].rows + self.model.memory_slots
            if not parts or held + n > self.config.rows:
                parts.append([])
                held = 0
            parts[-1].append(g)
            held += n
        return parts

    def walk(self, games: Sequence[OpenGame], teach: bool = False, scale: float = 1.0) -> Tuple[List[List[np.ndarray]], Dict]:
        """(per game its estimates at each turn's readings, as side 1's
        chances; the sums of the cross-entropy against the lambda-returns, over
        the readings of the games as they were played, and of the squared error
        against the results, over their decisions). With `teach` the gradient of
        `scale` times the cross-entropy's sum, and `config.moves` times that of
        the players' moves, is added to the parameters': in float16 a mean's
        would round to nothing."""
        z = to_device(torch.tensor([g.z for g in games], dtype=torch.float32), self.device, pin=False)
        after, onward = z.clone(), z.clone()                          # the estimate and the return after the turn read
        sums = torch.zeros(3, dtype=torch.float64, device=self.device)
        read, places, played, told = [], [], 0, 0
        with torch.set_grad_enabled(teach):
            for back in range(max(len(g.turns) for g in games)):
                live = [i for i, g in enumerate(games) if back < len(g.turns)]
                for part in self._parts(games, live, back):
                    turns, lines = ([getattr(games[i], what)[-1 - back] for i in part] for what in ("turns", "lines"))
                    starts, sizes = np.cumsum([0, *(t.decisions for t in turns)]), [len(x) for x in lines]
                    made: List[Optional[Made]] = [None] * int(starts[-1])
                    if teach and self.config.moves:
                        for i, a, line in zip(part, starts, lines):
                            for at, m in zip(line, games[i].made[-1 - back]):
                                made[a + at] = m
                    logits, missed = self.logits(turns, made)
                    with torch.no_grad():
                        of, sign, on, first = (to_device(torch.from_numpy(x), self.device, pin=False) for x in (
                            np.repeat(part, sizes), np.repeat([1.0 if games[i].sides[-1 - back] == 1 else -1.0 for i in part],
                                                              np.diff(starts)).astype(np.float32),
                            np.concatenate([a + x for a, x in zip(starts, lines)]), np.cumsum([0, *sizes[:-1]])))
                        own, value, later = (to_device(torch.from_numpy(x), self.device, pin=False)
                                             for x in returns_within(sizes, self.config.lam))
                        every = (torch.softmax(logits, dim=1) * self.atoms).sum(1) * sign
                        v = every[on]
                        g = own @ v + value * after[of] + later * onward[of]
                        goal, counts = torch.zeros_like(every), torch.zeros_like(every)      # a move not played teaches nothing
                        goal.index_copy_(0, on, (g * sign[on]).clamp(-1.0, 1.0))
                        counts.index_fill_(0, on, 1.0)
                    ce = result_cross_entropy(logits, goal) * counts
                    if teach:
                        loss = ce.sum() if missed is None else ce.sum() + self.config.moves * missed
                        (loss * scale).backward()
                    with torch.no_grad():
                        at = to_device(torch.tensor(part), self.device, pin=False)
                        after.index_copy_(0, at, v[first])
                        onward.index_copy_(0, at, g[first])
                        miss = (v - z[of]) ** 2
                        if back:                                      # these turns' last readings stand at no decision
                            ends = to_device(torch.from_numpy(np.cumsum(sizes) - 1), self.device, pin=False)
                            miss.index_fill_(0, ends, 0.0)
                        sums += torch.stack([ce.detach().sum(), miss.sum(), miss.new_zeros(()) if missed is None else missed]).double()
                    read.append(every)
                    places += [(i, back, int(n)) for i, n in zip(part, np.diff(starts))]
                    played += len(v)
                    told += sum(m is not None for m in made)
        by_turn: Dict[Tuple[int, int], np.ndarray] = {}
        all_v = to_host(torch.cat(read)).numpy()
        for (i, back, size), x in zip(places, np.split(all_v, np.cumsum([p[2] for p in places])[:-1])):
            by_turn[i, back] = x
        estimates = [[by_turn[i, back] for back in reversed(range(len(g.turns)))] for i, g in enumerate(games)]
        ce, se, missed = (float(x) for x in to_host(sums))
        return estimates, {"decisions": sum(g.decisions for g in games), "readings": played, "beside": len(all_v) - played,
                           "ce": ce, "se": se, "moves": told, "moves_ce": missed}

    def teach(self, games: Sequence[OpenGame]) -> Tuple[List[List[np.ndarray]], Dict]:
        """`walk` with a step of Adam after it, on the mean over the readings; the estimates are those before the step."""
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
        if drawn is not None:
            if not drawn.rows:
                raise RuntimeError("no row was drawn: the kernels of the trunk (wesnoth_ai/turn_trunk.py) did not run")
            sums["rows_kept"] = float(np.mean(drawn.counts())) / drawn.rows
        return estimates, {**sums, "grad_norm": norm, "step": self.steps}

    # ---- the files -----------------------------------------------------------
    def checkpoint(self) -> Dict:
        def state(module):
            return {k: to_host(v.detach()).clone() for k, v in module.state_dict().items()}
        return {**self.ck, "model_state": state(self.model), "encoder_state": state(self.encoder),
                "critic": {"steps": self.steps, **dataclasses.asdict(self.config)}}

    def save(self, out: Path) -> None:
        moments = {i: {k: to_host(v).clone() if torch.is_tensor(v) else v for k, v in s.items()}
                   for i, s in self.opt.state_dict()["state"].items()}
        for what, name in ((self.checkpoint(), "critic.pt"),
                           ({"moments": moments, "steps": self.steps, "scale": dataclasses.asdict(self.scale)}, "state.pt")):
            part = out / (name + ".part")
            torch.save(what, part)
            put_in_place(part, out / name)

    def take_up(self, state: Dict) -> None:
        """Goes on from a `state.pt` whose weights the critic already has."""
        for i, moments in state["moments"].items():
            p = self.params[int(i)]
            self.opt.state[p] = {k: to_device(v, p.device, pin=False) if v.shape == p.shape else v for k, v in moments.items()}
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


def beside_in(path: Path) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """What it wrote of the finished turns, as side 1's chances: by game (the decision that each move beside those played was drawn
    at, in the log's order; the critic's estimate where the turn ends with it; and for each decision that where its turn did end).
    Nothing of a file from before it read them there."""
    with np.load(path) as f:
        if "ended" not in f.files:
            return {}
        names, game, ended, of, at, said = (f[k] for k in ("names", "game", "ended", "beside_game", "beside_at", "beside"))
    starts, moves = (np.searchsorted(x, np.arange(len(names) + 1)) for x in (game, of))
    return {str(name): (at[a:b], said[a:b], ended[i:j]) for name, a, b, i, j in zip(names, moves, moves[1:], starts, starts[1:])}


def go_over(critic: Critic, folders: Sequence[Path], out: Path, teach: bool, sweeps: int = 1,
            pool: Optional[ProcessPoolExecutor] = None, limit: int = 0) -> Dict:
    """Reads the games of `folders` and, with `teach`, learns from them; what it read of them first goes to `out`."""
    paths, seen, rows, begun = [p for d in folders for p in records_in(d)][:limit or None], {}, [], time.time()
    for sweep in range(sweeps if teach else 1):
        order = list(paths)
        random.Random(f"{out.stem} {critic.steps} {sweep}").shuffle(order)
        source, group = games_in_order(order, critic.ck, pool, moves=teach and critic.config.moves > 0), []
        for i, game in enumerate(source):
            group.append(game)
            if len(group) == critic.config.step_games or i == len(order) - 1:
                estimates, row = critic.teach(group) if teach else critic.walk(group)
                rows.append({**row, "sweep": sweep, "own_se": sum(float(((g.logged - g.z) ** 2).sum()) for g in group)})
                for g, read in zip(group, estimates):
                    seen.setdefault(g.name, (*g.told(read), g.side_of, g.drawn.at))
                group = []
                if len(rows) % 10 == 0:
                    log.info("%s: %d of %d games, %d decisions in %.0f s; squared error %.4f, the players' %.4f", out.stem, i + 1,
                             len(order), sum(r["decisions"] for r in rows), time.time() - begun,
                             *(sum(r[k] for r in rows[-10:]) / sum(r["decisions"] for r in rows[-10:]) for k in ("se", "own_se")))
    names = sorted(seen)
    critic_, after = np.concatenate([seen[n][0] for n in names], axis=1)
    sizes, moves = ([len(seen[n][k]) for n in names] for k in (1, 2))
    part = out.with_suffix(".part.npz")
    np.savez(part, names=np.array(names), critic=critic_, after=after,
             game=np.repeat(np.arange(len(names), dtype=np.int32), sizes),
             index=np.concatenate([np.arange(n, dtype=np.int32) for n in sizes]),
             side=np.concatenate([seen[n][3] for n in names]), ended=np.concatenate([seen[n][1] for n in names]),
             beside=np.concatenate([seen[n][2] for n in names]), beside_at=np.concatenate([seen[n][4] for n in names]),
             beside_game=np.repeat(np.arange(len(names), dtype=np.int32), moves))
    if teach:
        critic.save(out.parent)
    put_in_place(part, out)
    first = [r for r in rows if r["sweep"] == 0]
    n, readings, more = (sum(r[k] for r in first) for k in ("decisions", "readings", "beside"))
    done = {"folders": [str(d) for d in folders], "taught": teach, "games": len(names), "decisions": n, "steps": critic.steps,
            "moves_beside": sum(moves), "boards_beside": more,
            **{k: sum(r[k] for r in first) / of for k, of in (("se", n), ("own_se", n), ("ce", readings))},
            **({"moves_ce": sum(r["moves_ce"] for r in first) / told} if (told := sum(r["moves"] for r in first)) else {}),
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
    ap.add_argument("--lr", type=float, default=CriticConfig.lr, help="Adam's rate")
    ap.add_argument("--step-games", type=int, default=CriticConfig.step_games, help="games that a step is taken on")
    ap.add_argument("--rows", type=int, default=CriticConfig.rows, help="rows a forward holds at most")
    ap.add_argument("--rows-under", type=float, default=CriticConfig.rows_under, metavar="LENGTH",
                    help="the way back goes over drawn rows: one whose gradient, of the summed loss, is shorter than this with "
                         "the chance of its length over it (0: over every row)")
    ap.add_argument("--moves", type=float, default=CriticConfig.moves, metavar="WEIGHT",
                    help="it learns to foretell the players' moves too: each -log p weighs this beside a reading's cross-entropy")
    ap.add_argument("--near", type=int, default=None, metavar="RADIUS",
                    help="how far from a change the hexes are read again (wesnoth_ai/turn_rows.py), 1 at least; its network goes on so "
                         "(default: as it is)")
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
    pool = start_processes(a.workers, _idle)            # they load while this process does
    wait_for_turn()
    a.out.mkdir(parents=True, exist_ok=True)
    config = CriticConfig(lam=a.lam, lr=a.lr, step_games=a.step_games, rows=a.rows, rows_under=a.rows_under, fp16=not a.fp32,
                          moves=a.moves)
    start = a.out if (a.out / "state.pt").exists() else a.start
    checkpoint = torch.load(start / "critic.pt" if start.is_dir() else start, map_location="cpu", weights_only=True)
    if a.near is not None:
        if a.near < 1:
            ap.error("--near is 1 at least")
        checkpoint["turn_form"] = a.near
    critic = Critic(checkpoint, torch.device(a.device), config)
    if start.is_dir():
        critic.take_up(torch.load(start / "state.pt", map_location="cpu", weights_only=True))
    for what in a.sets:
        name, _, folders = what.removeprefix("read:").partition("=")
        out, teach = a.out / f"{name}.npz", not what.startswith("read:")
        if out.exists():
            log.info("%s stands: not gone over again", out.name)
            continue
        done = go_over(critic, [Path(d) for d in folders.split(",")], out, teach, a.sweeps, pool, a.games)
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
