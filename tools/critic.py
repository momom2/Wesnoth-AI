"""A critic: a network that training alone uses, to say who is winning, and
the stored games as it reads them (training/metrics/critic_20261228/README.md).

It may see what neither player sees (user ruling 2026-10-19), so each decision
is read from its side's view with the fog off: every unit, the other side's
faction, gold and income (`open_view`). A turn is then all a critic needs, and
it reads each turn by itself, with the memory a game begins with.
tools/critic_teach.py teaches one. In self-play tools/critic_round.py reads
each round's games with it (`estimates_of`), for tools/pg_game_pass.py
`--critic-estimates` to weigh their decisions by, and teaches it on.
"""
from __future__ import annotations

import dataclasses
import multiprocessing as mp
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from tools.decided_games import worth  # noqa: E402
from tools.pg_positions import read_record, replayed  # noqa: E402
from tools.preencode_sequences import ENCODING  # noqa: E402
from wesnoth_ai.host_copy import to_host  # noqa: E402
from wesnoth_ai.memory import MemoryBatch  # noqa: E402
from wesnoth_ai.pg_loss import lambda_weights  # noqa: E402
from wesnoth_ai.pg_records import Decision, decisions_of  # noqa: E402
from wesnoth_ai.server_priors import KIND_END_TURN  # noqa: E402
from wesnoth_ai.turn_form import layout_of, turn_index, whole_turn  # noqa: E402
from wesnoth_ai.turn_rows import TurnRows  # noqa: E402

ROWS = 12_000                           # a forward's, at most


@dataclass
class OpenTurn:
    """A side's turn read without fog."""
    game: str
    side: int
    turn: int                           # the game's turn
    first: int                          # its first decision's place in the game's log
    rows: TurnRows
    z: float                            # the side's result: +1, 0, -1
    own: np.ndarray                     # float32 [decisions]: the player's logged win estimates
    both: np.ndarray                    # their mean with the other side's latest one, turned to this side's view
    target: Optional[np.ndarray] = None  # what a critic is taught at each decision (`lambda_targets`); None: z


def open_view(cs, types: Dict[str, int], factions: Dict[str, int], unit_row_version: int):
    """The board of `cs` as the side to move would see it with the fog off,
    the other side's faction told: a RawEncoded without masks."""
    fork = cs.fork()
    fork.core.set_globals({**fork.core.globals_export(), "fog_on": False})
    raw = fork.encode_raw(type_to_id=types, faction_to_id=factions, unit_row_version=unit_row_version, **ENCODING)
    told = np.zeros_like(raw.their_faction_probs)
    told[raw.their_faction_id] = 1.0
    return dataclasses.replace(raw, observation=None, their_faction_probs=told, their_faction_id=0, core_masks=None)


def side_turns(decisions: Sequence[Decision]) -> List[range]:
    """The decisions of each side's turn, by their places in the log."""
    starts = [i for i, d in enumerate(decisions)
              if i == 0 or d.side != decisions[i - 1].side or
              (decisions[i - 1].kind == KIND_END_TURN and not decisions[i - 1].refused)]
    return [range(a, b) for a, b in zip(starts, [*starts[1:], len(decisions)])]


def estimates_of_both(decisions: Sequence[Decision]) -> np.ndarray:
    """Per decision the mean of the side's logged win estimate and of minus
    the other side's latest one before it; its own alone before there is one."""
    latest: Dict[int, float] = {}
    out = np.empty(len(decisions), dtype=np.float32)
    for i, d in enumerate(decisions):
        out[i] = d.v if 3 - d.side not in latest else (d.v - latest[3 - d.side]) / 2
        latest[d.side] = d.v
    return out


def open_turns(rec: dict, game: str, pick: Callable[[str, List[range], List[int]], Iterable[int]],
               checkpoint: Dict) -> List[OpenTurn]:
    """The side's turns of a game record that `pick` names by their numbers,
    given the game, the decisions of each turn and whose turn each is, as the
    network of `checkpoint` reads them."""
    decisions = decisions_of(rec)
    turns = side_turns(decisions)
    picked = sorted(set(pick(game, turns, [decisions[t[0]].side for t in turns])))
    if not picked:
        return []
    of = {i: k for k in picked for i in turns[k]}
    raws: Dict[int, List] = {k: [] for k in picked}
    number: Dict[int, int] = {}
    last = turns[picked[-1]][-1]
    for i, cs in replayed(rec, decisions):
        if i in of:
            raws[of[i]].append(open_view(cs, checkpoint["unit_type_to_id"], checkpoint["faction_to_id"],
                                         int(checkpoint["unit_row_version"])))
            number.setdefault(of[i], int(cs.core.turn_number))
        if i == last:
            break
    both = estimates_of_both(decisions)
    out = []
    for k in picked:
        side, at = decisions[turns[k][0]].side, turns[k]
        z = 0.0 if rec["winner"] not in (1, 2) else worth(rec) if rec["winner"] == side else -worth(rec)
        out.append(OpenTurn(game=game, side=side, turn=number[k], first=at[0], z=z, both=both[at.start:at.stop],
                            own=np.array([decisions[i].v for i in at], dtype=np.float32),
                            rows=whole_turn(raws[k], int(checkpoint["turn_form"]))))
    return out


def lambda_targets(estimates: Sequence[float], sides: Sequence[int], result: float, lam: float) -> np.ndarray:
    """What a critic can be taught at each decision of a game in place of the
    bare result: the blend of the later estimates and the result that
    `lambda_weights` sets an estimate against, over the decisions of both
    sides as they were played. `estimates`: each decision's, from its side's
    view, as the targets are; `result`: side 1's. The luck of what comes after
    a decision fades with lam, and the more so the further off it is; what the
    estimates get wrong comes in as much. lam = 1 is the result itself."""
    sign = np.where(np.asarray(sides) == 1, 1.0, -1.0)
    seen = np.asarray(estimates, dtype=np.float64) * sign
    return ((seen + lambda_weights(seen.tolist(), result, lam)) * sign).astype(np.float32)


@dataclass(frozen=True)
class Draw:
    """`count` of a game's side's turns, drawn alike and without repeat by a
    generator seeded with `seed` and the game's name."""
    count: int
    seed: str

    def __call__(self, game: str, turns: List[range], sides: List[int]) -> List[int]:
        rng = np.random.default_rng(list(f"{self.seed}/{game}".encode("utf-8")))
        return rng.choice(len(turns), min(self.count, len(turns)), replace=False).tolist()


@dataclass(frozen=True)
class OfSides:
    """All the turns of the sides `of` names for a game (None: of both)."""
    of: Optional[Dict[str, Tuple[int, ...]]] = None

    def __call__(self, game: str, turns: List[range], sides: List[int]) -> List[int]:
        return [k for k, side in enumerate(sides) if self.of is None or side in self.of[game]]


def _idle() -> None:
    import psutil
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if sys.platform == "win32" else 19)


def _build(path: str, pick, checkpoint: Dict) -> List[OpenTurn]:
    return open_turns(read_record(Path(path)), Path(path).name.split(".")[0], pick, checkpoint)


def idle_processes(workers: int) -> Optional[ProcessPoolExecutor]:
    """`workers` processes at idle priority for `turns_in_order`; None for 0."""
    return None if workers <= 0 else ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_idle)


def turns_in_order(paths: Iterable[Path], pick, checkpoint: Dict, pool: Optional[ProcessPoolExecutor] = None,
                   ahead: int = 128) -> Iterator[List[OpenTurn]]:
    """The turns `pick` names of each game, game by game in the order of
    `paths`, built by `pool` (None: here), at most `ahead` games before they
    are asked for."""
    what = {k: checkpoint[k] for k in ("unit_type_to_id", "faction_to_id", "unit_row_version", "turn_form")}
    if pool is None:
        for path in paths:
            yield _build(str(path), pick, what)
        return
    waiting: Deque = deque()
    it = iter(paths)
    try:
        while True:
            while len(waiting) < ahead and (path := next(it, None)) is not None:
                waiting.append(pool.submit(_build, str(path), pick, what))
            if not waiting:
                return
            yield waiting.popleft().result()
    finally:
        for f in waiting:
            f.cancel()


def batches_of(turns: Sequence[OpenTurn], rows: int, slots: int) -> List[List[OpenTurn]]:
    """`turns` in batches of at most `rows` rows, the longest first (one
    longer than that stands alone)."""
    out: List[Tuple[int, List[OpenTurn]]] = []
    for t in sorted(turns, key=lambda t: -t.rows.rows):
        size = t.rows.rows + slots
        at = next((i for i, (used, _) in enumerate(out) if used + size <= rows), None)
        if at is None:
            out.append((size, [t]))
        else:
            out[at] = (out[at][0] + size, [*out[at][1], t])
    return [b for _, b in out]


class CriticReader:
    """A critic's win estimates over turns read by themselves."""

    def __init__(self, checkpoint: Dict, device: torch.device, rows: int = ROWS, fp16: bool = True):
        from tools.pg_pass import network_of
        if not checkpoint.get("turn_form"):
            raise SystemExit("a critic reads a side's turn as one sequence: this network reads each decision alone")
        self.encoder, self.model = network_of(checkpoint, device)
        self.device, self.rows, self.fp16 = device, rows, bool(fp16) and device.type == "cuda"
        self.slots = self.model.memory_slots

    def logits(self, turns: Sequence[OpenTurn]) -> torch.Tensor:
        """The value head's logits [decisions, atoms], turn after turn."""
        layout = layout_of([t.rows for t in turns], self.slots, closing=False)
        memory = self.model.initial_memory(self.slots).to(self.device)[None].expand(len(turns), -1, -1)
        held = MemoryBatch(padded=memory, counts=[self.slots] * len(turns))
        staged = self.encoder.stage_raws([r for t in turns for r in t.rows.raws], device=self.device)
        index = turn_index(layout, self.device)
        with self.model.autocast_with_copy(self.device.type, torch.float16 if self.fp16 else None, self.fp16):
            return self.model.turn_values(self.encoder.embed_staged(staged), index, held).float()

    def values(self, turns: Sequence[OpenTurn]) -> List[np.ndarray]:
        """Per turn its decisions' win estimates, from its side's view."""
        out: Dict[int, np.ndarray] = {}
        with torch.no_grad():
            for batch in batches_of(turns, self.rows, self.slots):
                v = to_host((torch.softmax(self.logits(batch), dim=1) * self.model._value_atoms.float()).sum(1)).numpy()
                for t, x in zip(batch, np.split(v, np.cumsum([t.rows.decisions for t in batch])[:-1])):
                    out[id(t)] = x
        return [out[id(t)] for t in turns]


def estimates_of(reader: CriticReader, checkpoint: Dict, paths: Sequence[Path], pool: Optional[ProcessPoolExecutor] = None,
                 at_once: int = 32) -> Iterator[Tuple[Path, np.ndarray]]:
    """Per game record of `paths`, in their order, the critic's estimate at
    each decision of its log, as side 1's chances."""
    source = turns_in_order(paths, OfSides(), checkpoint, pool)
    for start in range(0, len(paths), at_once):
        some = [(path, next(source)) for path in paths[start:start + at_once]]
        read = iter(reader.values([t for _, turns in some for t in turns]))
        for path, turns in some:
            v = np.empty(sum(t.rows.decisions for t in turns), dtype=np.float32)
            for t in turns:
                v[t.first:t.first + t.rows.decisions] = next(read) * (1 if t.side == 1 else -1)
            yield path, v
