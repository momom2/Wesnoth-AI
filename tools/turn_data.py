"""Stored games as turns, for a network that reads a side's turn as one
sequence (wesnoth_ai/turn_form.py), with a teacher's laws where a file holds
them (docs/turn_sequence_prereg_20261228.md).

A game-side is its turns in order (`TurnSide`); a turn is its rows
(turn_rows.TurnRows) with, per decision, the legal choices, the action
played, its logged log probability and the logged win estimate. A refused
decision is a decision like any other here: the next one reads the board as
the refusal left it, and the memory is written once a turn.

Laws are kept one file a game-side (`write_laws`, `read_laws`): the log
probabilities of the teacher at the legal entries of every decision, in
float16, in the order of law_loss.Choices.
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from scripts.local_machine import put_in_place  # noqa: E402
from tools.pg_positions import _record_facts, positions_of, read_record  # noqa: E402
from wesnoth_ai.law_loss import Choices, Law, choices_of, law_fits  # noqa: E402
from wesnoth_ai.pg_records import ActionKey  # noqa: E402
from wesnoth_ai.turn_form import whole_turn  # noqa: E402
from wesnoth_ai.turn_rows import TurnRows  # noqa: E402

def copies_in_queue_option(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--copies-in-queue", action="store_true",
                    help="the runner gave this process the settings of that mode (scripts/unwaited.py): refuse others")


def hold_the_mode(args) -> None:
    """Under --copies-in-queue, no start with other settings of the runtime."""
    if args.copies_in_queue:
        from scripts.local_machine import copies_in_queue_refusal
        why = copies_in_queue_refusal(os.environ)
        if why:
            raise SystemExit(why)


_FACTORS = ("actor", "type", "target", "weapon")
SideKey = Tuple[str, int]               # (game, side)


@dataclass
class SideTurn:
    number: int                         # the game's turn
    rows: TurnRows
    choices: List[Choices]
    actions: List[ActionKey]
    logp: List[float]
    v: List[float]
    laws: Optional[List[Law]] = None


@dataclass
class TurnSide:
    game: str
    side: int
    z: float                            # its result: +1, 0, -1
    turns: List[SideTurn]

    @property
    def decisions(self) -> int:
        return sum(t.rows.decisions for t in self.turns)


def law_file(folder: Path, game: str, side: int) -> Path:
    return Path(folder) / f"{game}.s{side}.npz"


def hold_teacher(folder: Path, sha256: str) -> None:
    """Marks a folder of laws as one teacher's; another's is refused."""
    path = Path(folder) / "teacher.json"
    if path.is_file():
        held = teacher_of(folder)
        if held != sha256:
            raise SystemExit(f"{folder} holds the laws of another teacher ({held[:12]}, not {sha256[:12]})")
    else:
        part = path.with_suffix(".part")
        part.write_text(json.dumps({"checkpoint_sha256": sha256}) + "\n", encoding="utf-8")
        put_in_place(part, path)


def teacher_of(folder: Path) -> str:
    """The sha256 of the checkpoint whose laws `folder` holds."""
    return json.loads((Path(folder) / "teacher.json").read_text(encoding="utf-8"))["checkpoint_sha256"]


def write_laws(path: Path, laws: Sequence[Law]) -> None:
    """A game-side's laws, whole or not at all."""
    part = path.with_suffix(".part.npz")
    np.savez(part, **{f: np.concatenate([getattr(x, f) for x in laws]) for f in _FACTORS},
             value=np.stack([x.value for x in laws]),
             counts=np.array([[getattr(x, f).size for f in _FACTORS] for x in laws], dtype=np.int32))
    put_in_place(part, path)


def read_laws(path: Path) -> List[Law]:
    with np.load(path) as d:
        ends = np.cumsum(d["counts"], axis=0)
        parts = {f: np.split(d[f], ends[:-1, j]) for j, f in enumerate(_FACTORS)}
        value = d["value"]
    return [Law(value=value[i], **{f: parts[f][i] for f in _FACTORS}) for i in range(len(value))]


def side_turns(positions: Sequence, laws: Optional[Sequence[Law]], near: int) -> List[SideTurn]:
    """A game-side's positions (tools/pg_positions.PGPosition, in play
    order) as its turns, with the teacher's laws where given."""
    if laws is not None and len(laws) != len(positions):
        raise ValueError(f"{len(laws)} laws for {len(positions)} decisions")
    out, at = [], 0
    for number, group in itertools.groupby(positions, key=lambda p: p.turn):
        ps = list(group)
        choices, of = [choices_of(p.masks) for p in ps], None if laws is None else list(laws[at:at + len(ps)])
        if of is not None and not all(map(law_fits, of, choices)):
            raise ValueError(f"turn {number}: a law was written over other choices than its decision has")
        out.append(SideTurn(number=number, rows=whole_turn([p.raw for p in ps], near), choices=choices,
                            actions=[p.action for p in ps], logp=[p.logp for p in ps], v=[p.v for p in ps], laws=of))
        at += len(ps)
    return out


_W: Dict[str, object] = {}


def _worker_init(settings: Dict[str, object]) -> None:
    import psutil
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if sys.platform == "win32" else 19)
    _W.update(settings)


def _build(key: SideKey, path: str) -> TurnSide:
    game, side = key
    positions = positions_of(read_record(Path(path)), _W["types"], _W["factions"], game=game, verify=_W["verify"],
                             unit_row_version=_W["unit_row_version"]).sides[side]
    laws = None if _W["laws"] is None else read_laws(law_file(_W["laws"], game, side))
    z = _record_facts(path)[side]["z"]
    return TurnSide(game=game, side=side, z=float(z), turns=side_turns(positions, laws, _W["near"]))


class TurnLoader:
    """Game-sides built ahead as turns on `workers` processes at idle
    priority (0: here, when asked). `checkpoint`: the network that will read
    them, whose vocabularies, unit row version and radius they are built
    with; `laws`: the folder of the teacher's laws."""

    def __init__(self, paths: Dict[str, Path], checkpoint: Dict, laws: Optional[Path] = None,
                 workers: int = 0, verify: bool = False):
        self.paths = {g: str(p) for g, p in paths.items()}
        self._settings = dict(types=checkpoint["unit_type_to_id"], factions=checkpoint["faction_to_id"],
                              unit_row_version=int(checkpoint.get("unit_row_version", 1)),
                              near=int(checkpoint["turn_form"]),
                              laws=None if laws is None else Path(laws), verify=bool(verify))
        self._pool = (ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_worker_init,
                                          initargs=(self._settings,)) if workers > 0 else None)
        self._ahead: "OrderedDict[SideKey, object]" = OrderedDict()

    def prefetch(self, keys: Iterable[SideKey]) -> None:
        if self._pool is not None:
            for key in keys:
                if key not in self._ahead:
                    self._ahead[key] = self._pool.submit(_build, key, self.paths[key[0]])

    def take(self, key: SideKey) -> TurnSide:
        """The game-side, which the loader then forgets."""
        if self._pool is None:
            _W.update(self._settings)
            return _build(key, self.paths[key[0]])
        self.prefetch([key])
        return self._ahead.pop(key).result()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)
            self._pool = None
