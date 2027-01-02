"""The position of every logged decision of a game record, replayed through
the Rust core (docs/training_design_20261019/build_contracts.md §1), for
the policy-gradient pass (tools/pg_pass.py) and the network evaluator
(tools/pg_eval.py).

A decision's position is the core before the first command it emitted
(its `cmd`), with the recruit rejections that happened before it at that
point applied, encoded as the player encodes (the recipe's encoding, the
core's legality masks). The record keeps each rejection at the index of the
command it preceded (`WesnothSim.reject_recruit_hex`); the decisions at one
command index sit in log order:

- a refused decision emitted nothing: it sits where the next decision that
  emitted a command sits (the side decided again at once), or at the end of
  the commands. It is a shadow row: in play its memory write was undone, so
  the trainer reads the memory from before it and writes nothing;
- a refused recruit left one rejection at its index (the match loop rejects
  the ordered hex), so the decisions after it at that index see it;
- the decision that emitted the command decides last at its index; a
  recruit the engine relocated left one rejection more there, on the
  ordered hex, which only later decisions see. Its action is the log's,
  the ordered hex, not the command's.

With `luck`, each position also carries the dice luck dealt before it: the
sum of tools/match_luck.attack_luck's terms over the attacks among the
commands before its index, in its side's frame (the label's per-decision
correction, tools/pg_corrections.py). Its own attack is never in it.

For a network that reads a side's turn as one sequence (`near`, its
`turn_form`), a position holds what its decision adds to the turn instead of
its whole observation: the processes that replay the games build the turns
too, at 0.17 ms a decision, and not the one that feeds the device.

So a decision sees, of its index's rejections, as many as the refused
recruits before it at that index. A record whose rejections do not fit
that count, whose decisions fall out of order, or whose logged action is
not legal at its replayed position is refused (`PositionError`); a decision
whose kind is not its command's (the simulator ended a turn for an
untranslatable action) or whose legal count is not the logged one is
counted.

    python tools/pg_positions.py --games DIR [DIR ...] --labels labels.jsonl --workers 30
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import logging
import math
import multiprocessing as mp
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from tools.decided_games import worth  # noqa: E402
from wesnoth_ai.board_turn import BoardTurn, board_turn  # noqa: E402
from wesnoth_ai.columns import packed, unpacked  # noqa: E402
from wesnoth_ai.near_credit import NO_EVENT, Event, event_of  # noqa: E402
from wesnoth_ai.pg_records import ActionKey, Decision, decisions_of, side_counts  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide  # noqa: E402
from wesnoth_ai.server_priors import KIND_ATTACK, KIND_END_TURN, KIND_RECRUIT, PackedMasks  # noqa: E402
from wesnoth_ai.turn_rows import TurnBuilder, TurnStep  # noqa: E402

log = logging.getLogger("pg_positions")

RECORD_SUFFIX = ".game.jsonl.gz"
# The command a decision of each kind emits. In a game record of format 5
# or earlier an attack could be ordered on an enemy the unit was not next
# to, and its decision sits at the simulator's approach move: the masks no
# longer offer that attack, so such a decision is refused as not legal
# (`_position`).
# A recruit-kind decision emits a recruit, or the advancement a unit waited
# for: its options stand in the recruit rows while it waits
# (tools/game_record.py, format 8).
KIND_COMMANDS = {KIND_ATTACK: ("attack",), 1: ("move",), KIND_RECRUIT: ("recruit", "advance"),
                 KIND_END_TURN: ("end_turn",)}
# The first game record format played with a unit attacking only an enemy
# on a hex that touches its own (tools/game_record.py, "Formats").
ADJACENT_ATTACK_FORMAT = 6
# The counts with which `positions_of` tallies what it read (its last `counts.update`). Each other count it
# keeps is a disagreement with the record, and reads 0 in a sound replay.
REPLAY_TALLIES = ("decisions", "shadow", "side1", "side2")


class PositionError(ValueError):
    """A record's decision log does not replay onto its commands."""


@dataclass
class PGPosition:
    """One logged decision at its replayed position."""
    raw: object                     # RawEncoded: observation, true faction and masks left out; None with `step`
    masks: PackedMasks              # the legality masks the player decided under
    action: ActionKey
    shadow: bool                    # refused: reads the memory from before it, writes nothing
    index: int                      # its index in the record's decision log
    logp: float                     # the logged log probability of its action
    v: float = 0.0                  # the logged value head's reading, the deciding side's frame
    luck: Optional[Tuple[float, ...]] = None   # with `luck`: the luck dealt before it (match_luck.COLUMNS),
    #                                            its side's frame
    turn: int = 0                   # the game's turn it was decided in (its side's turn: only the side to move decides)
    step: Optional[TurnStep] = None    # with `near`: what it adds to that turn
    beside: Optional[Tuple[Tuple[int, ...], ...]] = None    # the moves drawn beside its own (pg_records.Decision)
    board: Optional[BoardTurn] = None      # with `both_ends`: what lays its board for the other end, if it has one
    event: Event = NO_EVENT                # whom and where it concerned (near_credit.py)


@dataclass
class GamePositions:
    game: str
    sides: Dict[int, List[PGPosition]] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Where each decision sits
# ---------------------------------------------------------------------------

def decision_slots(decisions: Sequence[Decision], rejections: Sequence[Sequence[int]],
                   n_commands: int) -> List[Tuple[int, int]]:
    """Per decision, (the command index it sits at, how many of that
    index's rejections it sees) (module docstring)."""
    slots = [0] * len(decisions)
    following = n_commands
    for i in range(len(decisions) - 1, -1, -1):
        d = decisions[i]
        if not d.refused:
            if not d.cmd < following:
                raise PositionError(f"decision {i} names command {d.cmd}, not before the next decision's "
                                    f"{following} (of {n_commands} commands)")
            following = d.cmd
        slots[i] = following
    by_slot: Dict[int, int] = Counter(int(k) for k, _x, _y in rejections)
    seen: Counter = Counter()
    out = []
    refused_recruits: Counter = Counter()
    last_recruit: Dict[int, bool] = {}
    for d, k in zip(decisions, slots):
        out.append((k, seen[k]))
        if d.refused and d.kind == KIND_RECRUIT:
            seen[k] += 1
            refused_recruits[k] += 1
        elif not d.refused:
            last_recruit[k] = d.kind == KIND_RECRUIT
    for k, n in by_slot.items():
        extra = n - refused_recruits[k]
        if extra not in (0, 1) or (extra == 1 and not last_recruit.get(k, False)):
            raise PositionError(f"command index {k} holds {n} recruit rejections for {refused_recruits[k]} "
                                f"refused recruits and a {'recruit' if last_recruit.get(k) else 'non-recruit'} "
                                f"decision")
    return out


def _bit(packed_row, t: int) -> bool:
    return 0 <= t < 8 * len(packed_row) and bool((int(packed_row[t // 8]) >> (7 - t % 8)) & 1)


def action_is_legal(masks: PackedMasks, action: ActionKey) -> bool:
    """Whether the masks allow the action: its actor, its type, its target
    and its weapon."""
    a, kind, t, w = action
    U, R = masks.n_units, masks.n_recruits
    if not 0 <= a < U + R + 1 or not masks.actor_mask[a]:
        return False
    if kind == KIND_END_TURN:
        return a == U + R
    if kind == KIND_RECRUIT:
        return U <= a < U + R and _bit(masks.union_valid[a], t)
    if a >= U or not masks.type_valid[a, kind]:
        return False
    if kind == KIND_ATTACK:
        return _bit(masks.attack_valid[a], t) and 0 <= w < int(masks.n_attacks[a])
    return _bit(masks.move_valid[a], t)


# ---------------------------------------------------------------------------
# The replay
# ---------------------------------------------------------------------------

def replayed(rec: dict, decisions: Sequence[Decision], verify: bool = False,
             before: Optional[Callable] = None) -> Iterator[Tuple[int, object]]:
    """(i, the core where decision i of the record was taken), in log order.
    The core is the walk's own: a reader forks it or leaves it unchanged.
    `before`: called with the core and each command about to be applied. With
    `verify`, the record's fingerprints are checked as `game_record.walk`
    checks them, the last one once the walk is read to its end."""
    from tools.game_record import _check, start_core
    commands = rec["commands"]
    rejections = [(int(k), int(x), int(y)) for k, x, y in rec.get("rejections", ())]
    slots = decision_slots(decisions, rejections, len(commands))
    by_slot: Dict[int, List[Tuple[int, int]]] = {}
    for k, x, y in rejections:
        by_slot.setdefault(k, []).append((x, y))
    digests = {int(k): d for k, d in rec.get("turn_digests", ())} if verify else {}
    cs, applied, seen = start_core(rec, verify=verify), 0, Counter()

    def reject_up_to(k: int, n: int) -> None:
        for x, y in by_slot.get(k, [])[seen[k]:n]:
            cs.core.add_recruit_rejected(x, y)
        seen[k] = max(seen[k], n)

    for i, (k, r) in enumerate([*slots, (len(commands), None)]):
        while applied < k:
            reject_up_to(applied, len(by_slot.get(applied, ())))
            if before is not None:
                before(cs, commands[applied])
            cs.apply_command(list(commands[applied]))
            _check(rec, cs, digests.get(applied), f"after command {applied} ({commands[applied][0]})")
            applied += 1
        reject_up_to(k, len(by_slot.get(k, ())) if r is None else r)
        if i < len(slots):
            yield i, cs
    if "final_side" in rec:
        cs.core.set_global_int("current_side", int(rec["final_side"]))
    _check(rec, cs, rec.get("final_digest") if verify else None, "at the end")


def positions_of(rec: dict, type_to_id: Dict[str, int], faction_to_id: Dict[str, int],
                 game: Optional[str] = None, verify: bool = True, luck: bool = False,
                 unit_row_version: int = 1, near: int = 0, both_ends: bool = False) -> GamePositions:
    """Every logged decision of `rec` at its position, by side, in log
    order. With `verify`, the record's fingerprints are checked as
    `game_record.walk` checks them; with `luck`, each position carries the
    luck dealt before it (module docstring), and with `both_ends` what lays
    its board for the other end (wesnoth_ai/board_turn.py). `unit_row_version` is the
    unit row the positions are encoded with, the reading network's
    (encoder.py, "The unit row, version 2"), and `near` its `turn_form`
    (module docstring)."""
    from tools.match_luck import COLUMNS, attack_luck
    decisions = decisions_of(rec)
    out = GamePositions(game=game or str(rec.get("game_label")), sides={1: [], 2: []})
    counts: Counter = Counter()
    distance_attacks = int(rec.get("format", 1)) < ADJACENT_ATTACK_FORMAT
    dealt = [0.0] * len(COLUMNS)              # the luck of the attacks applied so far, side 1's frame

    def deal(cs, command) -> None:
        terms = attack_luck(cs, list(command), 1).terms if command[0] == "attack" else None    # read on a fork
        if terms is not None:
            for j, col in enumerate(COLUMNS):
                dealt[j] += terms[col]

    board, event = None, NO_EVENT
    numbers: Dict[str, int] = {}              # the units that have acted or been attacked
    for i, cs in replayed(rec, decisions, verify, deal if luck else None):
        d = decisions[i]
        position = _position(cs, d, i, type_to_id, faction_to_id, counts, out.game, unit_row_version,
                             distance_attacks)
        if both_ends and i == 0:
            board = board_turn(cs.to_state().map.hexes)
        position.board = board
        if luck:                      # the luck terms flip sign with the frame (match_luck's side_sign)
            position.luck = tuple(dealt) if d.side == 1 else tuple(-x for x in dealt)
        if not d.refused:
            position.event = event = event_of(cs.core, rec["commands"][d.cmd], numbers, event)
        out.sides[d.side].append(position)
        if not d.refused and rec["commands"][d.cmd][0] not in KIND_COMMANDS.get(d.kind, ()):
            counts["command_mismatch"] += 1
    counts.update(decisions=len(decisions), shadow=sum(d.refused for d in decisions),
                  side1=len(out.sides[1]), side2=len(out.sides[2]))
    out.counts = dict(counts)
    if near:
        for positions in out.sides.values():
            for _, turn in itertools.groupby(positions, key=lambda p: p.turn):
                builder = TurnBuilder(near)
                for p in turn:
                    p.step, p.raw = builder.add(p.raw), None
    return out


def _position(cs, d: Decision, i: int, type_to_id, faction_to_id, counts: Counter, game: str,
              unit_row_version: int = 1, distance_attacks: bool = False) -> PGPosition:
    """Decision i at the core's position, checked against the log.
    `distance_attacks`: the record's format let a player order an attack
    from a distance, which the error names when an attack is not legal."""
    from tools.preencode_sequences import ENCODING
    from wesnoth_ai.server_priors import _legal_capacity, core_packed_masks
    from wesnoth_ai.model_output import MAX_ATTACKS
    side = int(cs.core.current_side)
    if side != d.side:
        raise PositionError(f"{game}: decision {i} is side {d.side}'s, and side {side} is to move there")
    raw = cs.encode_raw(type_to_id=type_to_id, faction_to_id=faction_to_id, masks=True,
                        unit_row_version=unit_row_version, **ENCODING)
    masks = core_packed_masks(raw)
    if not action_is_legal(masks, d.action):
        why = ""
        if distance_attacks and d.action[1] == KIND_ATTACK:
            why = (f" (the record is of a format before {ADJACENT_ATTACK_FORMAT}: its player could order an "
                   f"attack on an enemy its unit was not next to, which the legality mask no longer offers)")
        raise PositionError(f"{game}: decision {i}'s action {d.action} is not legal at its replayed "
                            f"position{why}")
    if not all(action_is_legal(masks, b[:4]) for b in d.beside or ()):
        raise PositionError(f"{game}: one of the moves {d.beside} drawn beside decision {i}'s is not legal at its "
                            f"replayed position")
    if _legal_capacity(masks, MAX_ATTACKS) != d.n:
        counts["legal_count_mismatch"] += 1
    # What the trainer stages, as the sequence records store it
    # (preencode_sequences.sequence_position): the true state's observation
    # and the true enemy faction stay out.
    raw = dataclasses.replace(raw, observation=None, their_faction_id=0, core_masks=None)
    return PGPosition(raw=raw, masks=masks, action=d.action, shadow=d.refused, index=i, logp=d.logp,
                      v=finite_v(d.v, counts), turn=int(cs.core.turn_number), beside=d.beside)


def finite_v(v, counts: Counter) -> float:
    """A logged value reading, 0 (the decision's label left uncorrected) when
    it is missing or not finite, which `counts["v_nonfinite"]` reports: one
    NaN would otherwise carry into every weight of the pass's gradient."""
    x = float(v) if v is not None else math.nan
    if math.isfinite(x):
        return x
    counts["v_nonfinite"] += 1
    return 0.0


def disagreements(counts: Dict[str, int]) -> List[str]:
    """The names of a replay's counts (`positions_of`) other than its
    tallies that do not read 0, sorted: each is a disagreement with the
    record."""
    return sorted(k for k, n in counts.items() if n and k not in REPLAY_TALLIES)


# ---------------------------------------------------------------------------
# The records and their loader
# ---------------------------------------------------------------------------

def read_record(path: Path) -> dict:
    from tools.game_record import read_records
    records = list(read_records(path))
    if len(records) != 1:
        raise PositionError(f"{path} holds {len(records)} records, not one")
    return records[0]


class RecordIndex:
    """The game records of match directories, by game name: the record's
    stem (`<stem>.game.jsonl.gz`), or `<directory>__<stem>`
    (tools/own_trajectories.py's names). A stem two directories share
    answers only to the second form."""

    def __init__(self, dirs: Iterable[Path]):
        self.by_name: Dict[str, Path] = {}
        stems: Dict[str, List[Path]] = {}
        for d in dirs:
            for p in sorted(Path(d).glob("*" + RECORD_SUFFIX)):
                stem = p.name[:-len(RECORD_SUFFIX)]
                self.by_name[f"{Path(d).name}__{stem}"] = p
                stems.setdefault(stem, []).append(p)
        for stem, paths in stems.items():
            if len(paths) == 1:
                self.by_name.setdefault(stem, paths[0])

    def path(self, game: str) -> Path:
        p = self.by_name.get(game)
        if p is None:
            raise PositionError(f"no game record answers to {game!r}")
        return p


# The procedure tag of a raw player at temperature 1 with no end_turn offset
# (tools/eval_procedure.py): the law the decision log records is the law
# the player sampled from.
SELF_PLAY_PROCEDURE = "raw:t1"


class ForeignGameError(ValueError):
    """A labelled game-side was not played by the pass's network as the
    pass's player."""


def result_path(record: Path) -> Path:
    """The match result beside a game record (`<stem>.json`)."""
    return record.with_name(record.name[:-len(RECORD_SUFFIX)] + ".json")


# The server's numerics paths beside its autocast, which a match result
# records (tools/elo_eval_game.py) and tools/eval_inference_server.py serves
# for self-play generation: the residual stream in bf16, the fused ReLU
# (cuBLASLt's epilogue), each side's fp8 products. Each is another rounding
# than the plain autocast the precision floor reads (tools/pg_floor.py).
OTHER_NUMERICS = ("infer_bf16_residual", "infer_fused_relu", "infer_fp8_a", "infer_fp8_b")


def serving_precision(result: Optional[dict]) -> Optional[str]:
    """The precision a match result's game was served in, as its precision
    fields record it (tools/elo_eval_game.py): "float16" under the server's
    --infer-fp16 (the local RX 6600), "bfloat16" under its bf16 autocast (a
    4090 box), "float32" otherwise (fp32 serving, or a result older than
    the fields: an absent field reads False, as elo_eval_game's own resume
    guard reads it), followed by each of OTHER_NUMERICS the game was served
    on ("bfloat16+infer_bf16_residual", say; the floor refuses those); None
    without a result."""
    if result is None:
        return None
    base = "float16" if result.get("infer_fp16") else "bfloat16" if result.get("infer_bf16") else "float32"
    return "+".join([base] + [f for f in OTHER_NUMERICS if result.get(f)])


def _record_facts(path: str) -> Dict[int, dict]:
    """Per side of one record: its logged decisions, the procedure and
    memory its player recorded (tools/elo_eval_game.py), and the checkpoint,
    memory reset, serving precision and result its match result names (None
    without a result). `z` is the side's result as the match result gives
    it (+1 a win, -1 a loss, 0 a game without a winner; of a game ended as
    decided its chances then, tools/decided_games.py) and `winner` the
    record's own winning side, for a reader to hold against it."""
    record = Path(path)
    rec = read_record(record)
    counts = side_counts(decisions_of(rec))
    players = {int(p.get("side", 0)): p for p in rec.get("players", {}).values()}
    res = json.loads(result_path(record).read_text(encoding="utf-8")) if result_path(record).is_file() else None
    z_a = None if res is None else {"win": 1.0, "loss": -1.0}.get(res.get("outcome_a") or "", 0.0) * worth(res)
    facts = {}
    for side in (1, 2):
        player = players.get(side, {})
        x = None if res is None else ("a" if int(res["side_a"]) == side else "b")
        facts[side] = {"decisions": counts[side], "procedure": player.get("procedure"),
                       "memory": player.get("memory"),
                       "checkpoint_sha256": None if x is None else res.get(f"checkpoint_sha256_{x}"),
                       "memory_reset": None if x is None else bool(res.get(f"memory_reset_{x}")),
                       "serving": serving_precision(res),
                       "z": None if x is None else (z_a if x == "a" else -z_a),
                       "winner": rec.get("winner")}
    return facts


def servings(facts: Dict[str, Dict[int, dict]]) -> List[Optional[str]]:
    """The serving precision of each game of `facts`, once a game."""
    return [next(iter(sides.values()))["serving"] for sides in facts.values() if sides]


def start_processes(workers: int, initializer: Optional[Callable[[], None]] = None) -> Optional[ProcessPoolExecutor]:
    """`workers` processes for `record_facts` and `PositionLoader`, all
    started now: each takes seconds to import torch. None for 0."""
    if workers <= 0:
        return None
    pool = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=initializer)
    for _ in range(workers):
        pool.submit(int)                   # a pool starts a process when a call finds none idle
    return pool


def record_facts(paths: Dict[str, Path], workers: int = 0,
                 pool: Optional[ProcessPoolExecutor] = None) -> Dict[str, Dict[int, dict]]:
    """`_record_facts` of every game, read by `pool`, or without one on
    `workers` processes of their own (0: here)."""
    games = list(paths)
    if pool is None and workers <= 0:
        return {g: _record_facts(str(paths[g])) for g in games}
    own = start_processes(workers) if pool is None else None
    try:
        return dict(zip(games, (pool or own).map(_record_facts, [str(paths[g]) for g in games], chunksize=16)))
    finally:
        if own is not None:
            own.shutdown()


def _estimates(path: str) -> Dict[int, List[Tuple[int, float]]]:
    out: Dict[int, List[Tuple[int, float]]] = {1: [], 2: []}
    for i, d in enumerate(decisions_of(read_record(Path(path)))):
        out[d.side].append((i, float(d.v)))
    return out


def logged_estimates(paths: Dict[str, Path], pool: Optional[ProcessPoolExecutor] = None) -> Dict[GameSide, List[Tuple[int, float]]]:
    """(its place in the game's log, the logged value estimate) of each
    decision of both sides of every game, read by `pool` (none: here)."""
    games = sorted(paths)
    read = (map if pool is None else pool.map)(_estimates, [str(paths[g]) for g in games])
    return {GameSide(g, side): x for g, of in zip(games, read) for side, x in of.items()}


def side_lengths(facts: Dict[str, Dict[int, dict]]) -> Dict[GameSide, int]:
    """Each game-side's logged decisions, refused ones included."""
    return {GameSide(g, side): f["decisions"] for g, sides in facts.items() for side, f in sides.items()}


def foreign_sides(facts: Dict[str, Dict[int, dict]], checkpoint_sha256: str, slots: int,
                  procedure: str = SELF_PLAY_PROCEDURE) -> Dict[GameSide, str]:
    """The game-sides whose player was not `checkpoint_sha256` at `slots`
    memory slots, carried all game, under `procedure`, with the reason
    (tools/own_trajectories.py selects its own game-sides alike)."""
    out = {}
    for game, sides in facts.items():
        for side, f in sides.items():
            if f["procedure"] != procedure:
                why = f"procedure {f['procedure']!r}, not {procedure!r}"
            elif f["memory"] != slots:
                why = f"memory {f['memory']!r}, not {slots}"
            elif f["checkpoint_sha256"] is None:
                why = "no match result names its checkpoint"
            elif f["checkpoint_sha256"] != checkpoint_sha256:
                why = f"checkpoint {f['checkpoint_sha256'][:12]}, not {checkpoint_sha256[:12]}"
            elif f["memory_reset"]:
                why = "its memory was reset each turn"
            else:
                continue
            out[GameSide(game, side)] = why
    return out


def refuse_foreign(facts: Dict[str, Dict[int, dict]], checkpoint_sha256: str, slots: int,
                   procedure: str = SELF_PLAY_PROCEDURE) -> None:
    """Raise `ForeignGameError` naming the game-sides `foreign_sides` finds."""
    foreign = foreign_sides(facts, checkpoint_sha256, slots, procedure)
    if foreign:
        shown = "; ".join(f"{g.file} side {g.side}: {why}" for g, why in sorted(foreign.items())[:5])
        raise ForeignGameError(f"{len(foreign)} labelled game-sides were not played by the network at "
                               f"{slots} slots under {procedure}: {shown}")


def _build(game: str, path: str, settings: Dict) -> object:
    return packed(positions_of(read_record(Path(path)), game=game, **settings))


class PositionLoader:
    """Games' positions built ahead by `pool` (`start_processes`), which
    `close` ends, or without one on `workers` processes of its own (0: on
    the calling thread, when asked), and kept until `keep_only` drops them.
    The other arguments are `positions_of`'s."""

    def __init__(self, paths: Dict[str, Path], type_to_id: Dict[str, int], faction_to_id: Dict[str, int],
                 workers: int = 0, verify: bool = True, luck: bool = False, unit_row_version: int = 1, near: int = 0,
                 pool: Optional[ProcessPoolExecutor] = None, both_ends: bool = False):
        self.paths = {g: Path(p) for g, p in paths.items()}
        self.settings = {"type_to_id": type_to_id, "faction_to_id": faction_to_id, "verify": bool(verify),
                         "luck": bool(luck), "unit_row_version": int(unit_row_version), "near": int(near),
                         "both_ends": bool(both_ends)}
        self._games: Dict[str, object] = {}
        # The replay's counts, summed over the games built (each once).
        self.counts: Counter = Counter()
        self._counted: set = set()
        self._pool = pool if pool is not None else start_processes(workers)
        self.wait_seconds = 0.0

    def prefetch(self, games: Iterable[str]) -> None:
        if self._pool is None:
            return
        for g in games:
            if g not in self._games:
                self._games[g] = self._pool.submit(_build, g, str(self.paths[g]), self.settings)

    def game(self, game: str) -> GamePositions:
        got = self._games.get(game)
        if got is None:
            if self._pool is not None:
                self.prefetch([game])
                got = self._games[game]
            else:
                got = self._games[game] = positions_of(read_record(self.paths[game]), game=game, **self.settings)
        if not isinstance(got, GamePositions):
            t0 = time.perf_counter()
            got = self._games[game] = unpacked(got.result())
            self.wait_seconds += time.perf_counter() - t0
        if game not in self._counted:
            self._counted.add(game)
            self.counts.update(got.counts)
        return got

    def side(self, game: str, side: int) -> List[PGPosition]:
        return self.game(game).sides[side]

    def keep_only(self, games: Iterable[str]) -> None:
        keep = set(games)
        for g in [g for g in self._games if g not in keep]:
            del self._games[g]

    def release(self, game: str) -> None:
        self._games.pop(game, None)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)
            self._pool = None


# ---------------------------------------------------------------------------
# The command line: every labelled game replayed, its counts summed
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Replay every labelled game's decisions and count them (I-count).")
    ap.add_argument("--games", type=Path, nargs="+", required=True, help="match directories")
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True, help="the network whose vocabularies encode")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(name)s %(levelname)s %(message)s")
    from tools.preencode_corpus import vocab_from_checkpoint
    from wesnoth_ai.pg_records import read_labels
    games = sorted({r.game for r in read_labels(args.labels)})
    index = RecordIndex(args.games)
    loader = PositionLoader({g: index.path(g) for g in games}, *vocab_from_checkpoint(args.checkpoint),
                            workers=args.workers)
    totals: Counter = Counter()
    errors: Dict[str, str] = {}
    ahead = max(1, 4 * args.workers)
    for i, g in enumerate(games):
        loader.prefetch(games[i:i + ahead])
        try:
            totals.update(loader.game(g).counts)
        except Exception as e:                # noqa: BLE001 - every game's verdict is reported
            errors[g] = f"{type(e).__name__}: {e}"[:300]
        loader.release(g)
    loader.close()
    print(json.dumps({"games": len(games), "errors": errors, "counts": dict(totals)}, indent=1))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
