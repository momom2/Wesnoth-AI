"""Stored games as a critic reads them: whole side's turns without fog
(training/metrics/critic_20261228/README.md).

A critic is a network that training alone uses, to say who is winning. It may
see what neither player sees (user ruling 2026-10-19), so each decision is
read from its side's view with the fog off: every unit, the other side's
faction, gold and income (`open_view`). A turn is then all a critic needs, and
it reads each turn by itself, with the memory a game begins with.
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from tools.pg_positions import read_record, replayed  # noqa: E402
from tools.preencode_sequences import ENCODING  # noqa: E402
from wesnoth_ai.pg_records import Decision, decisions_of  # noqa: E402
from wesnoth_ai.server_priors import KIND_END_TURN  # noqa: E402
from wesnoth_ai.turn_form import whole_turn  # noqa: E402
from wesnoth_ai.turn_rows import TurnRows  # noqa: E402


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


def open_turns(rec: dict, game: str, wanted: Callable[[List[range]], Iterable[int]], checkpoint: Dict) -> List[OpenTurn]:
    """The side's turns of a game record that `wanted` picks from the list of
    all, by number, as the network of `checkpoint` reads them."""
    decisions = decisions_of(rec)
    turns = side_turns(decisions)
    picked = sorted(set(wanted(turns)))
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
        z = 0.0 if rec["winner"] not in (1, 2) else 1.0 if rec["winner"] == side else -1.0
        out.append(OpenTurn(game=game, side=side, turn=number[k], first=at[0], z=z, both=both[at.start:at.stop],
                            own=np.array([decisions[i].v for i in at], dtype=np.float32),
                            rows=whole_turn(raws[k], int(checkpoint["turn_form"]))))
    return out


@dataclass(frozen=True)
class Draw:
    """`count` of a game's side's turns, drawn alike and without repeat by a
    generator seeded with `seed` and the game's name."""
    count: int
    seed: str

    def __call__(self, game: str, turns: List[range]) -> List[int]:
        rng = np.random.default_rng(list(f"{self.seed}/{game}".encode("utf-8")))
        return rng.choice(len(turns), min(self.count, len(turns)), replace=False).tolist()


@dataclass(frozen=True)
class Every:
    """All of a game's side's turns."""

    def __call__(self, game: str, turns: List[range]) -> range:
        return range(len(turns))


_W: Dict[str, object] = {}


def _worker_init(checkpoint: Dict) -> None:
    import psutil
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if sys.platform == "win32" else 19)
    _W["checkpoint"] = checkpoint


def _build(path: str, pick, checkpoint: Optional[Dict] = None) -> List[OpenTurn]:
    game = Path(path).name.split(".")[0]
    return open_turns(read_record(Path(path)), game, lambda turns: pick(game, turns), checkpoint or _W["checkpoint"])


def turns_in_order(paths: Iterable[Path], pick, checkpoint: Dict, workers: int = 0, ahead: int = 128) -> Iterator[List[OpenTurn]]:
    """The turns `pick` draws from each game, game by game in the order of
    `paths`, built on `workers` processes at idle priority (0: here), at most
    `ahead` games before they are asked for."""
    what = {k: checkpoint[k] for k in ("unit_type_to_id", "faction_to_id", "unit_row_version", "turn_form")}
    if workers <= 0:
        for path in paths:
            yield _build(str(path), pick, what)
        return
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_worker_init, initargs=(what,)) as pool:
        waiting: Deque = deque()
        it = iter(paths)
        try:
            while True:
                while len(waiting) < ahead and (path := next(it, None)) is not None:
                    waiting.append(pool.submit(_build, str(path), pick))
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
