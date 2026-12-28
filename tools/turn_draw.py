"""A weighted draw of the turns a pass learns from (tools/pg_game_pass.py, `--turn-share`).

Most of a round's lesson lies in few of its turns: a decision's weight is how its
side's chances changed after it, and in most turns they hardly change. So a pass
may take each turn with a chance of its own, p, and count it 1 / p times. Averaged
over the draws that is the gradient of all the turns, for part of the time and with
a little more noise.

For a given time the draw of least noise takes each turn in proportion to the size
of its gradient over the root of its time (Neyman's allocation). The size is not
known before the pass, and what the play logged stands in for it: the root of
sum w^2 (1 - pi)^2 over the turn's decisions, w a decision's weight and pi the
probability of its action, 1 - pi being about the size of grad log pi at the
network's outputs. No chance is under LEAST: a turn counts 1 / LEAST times at most.
"""
from __future__ import annotations

import hashlib
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, NamedTuple, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from tools.pg_positions import decisions_of, read_record  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide  # noqa: E402

LEAST = 0.1
# About the rows of a turn of n decisions in the trunk: FIRST for the board, the memory's read and its write, and EACH
# for a decision's own (training/metrics/turn_sequence_20261228: 124 a decision over whole turns of 13.8).
FIRST, EACH = 480.0, 98.0


class SideLog(NamedTuple):
    """What the play logged of a game-side's decisions, in play order."""
    place: np.ndarray                       # int64 [n]: the decision's place in the game's log
    v: np.ndarray                           # float64 [n]: the win estimate
    logp: np.ndarray                        # float64 [n]


def _side_logs(path: str) -> Dict[int, SideLog]:
    made = decisions_of(read_record(Path(path)))
    out = {}
    for side in (1, 2):
        mine = [(i, d.v, d.logp) for i, d in enumerate(made) if d.side == side]
        place, v, logp = zip(*mine) if mine else ((), (), ())
        out[side] = SideLog(np.array(place, dtype=np.int64), np.array(v, dtype=np.float64), np.array(logp, dtype=np.float64))
    return out


def side_logs(paths: Dict[str, Path], workers: int = 0) -> Dict[GameSide, SideLog]:
    """Both sides' logs of every game, read on `workers` processes (0: here)."""
    games = sorted(paths)
    if workers > 0:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            logs = list(pool.map(_side_logs, [str(paths[g]) for g in games], chunksize=4))
    else:
        logs = [_side_logs(str(paths[g])) for g in games]
    return {GameSide(g, side): x for g, of in zip(games, logs) for side, x in of.items()}


def turns_in(place: np.ndarray) -> List[slice]:
    """A game-side's turns as spans of its decisions: a turn is a run of the
    log that the other side's decisions do not break."""
    ends = [*(np.flatnonzero(np.diff(place) > 1) + 1).tolist(), len(place)]
    return [slice(a, b) for a, b in zip([0, *ends[:-1]], ends)] if len(place) else []


def chances(size: np.ndarray, cost: np.ndarray, share: float) -> np.ndarray:
    """Each turn's chance: in proportion to `size` over the root of `cost`,
    from LEAST to 1, so that `share` of the cost is drawn on average (LEAST of
    it at the least)."""
    of = np.maximum(size, 1e-12) / np.sqrt(cost)

    def at(log_scale: float) -> np.ndarray:
        return np.clip(np.exp(log_scale) * of, LEAST, 1.0)
    lo, hi = -np.log(of.max()) + np.log(LEAST), -np.log(of.min())          # every chance at LEAST; every chance at 1
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if (at(mid) * cost).sum() < share * cost.sum() else (lo, mid)
    return at(hi)


def draw_turns(logs: Dict[GameSide, SideLog], weights: Dict[GameSide, Sequence[float]], share: float,
               seed: str) -> Dict[GameSide, np.ndarray]:
    """For each game-side of `weights` (its decisions' weights) how many times
    each of its turns counts: 1 / its chance, or 0 where it was not drawn. The
    same draw for the same games and `seed`."""
    sides = sorted(g for g in weights if len(logs[g].place))
    spans = [turns_in(logs[g].place) for g in sides]
    size, cost = [], []
    for g, turns in zip(sides, spans):
        each = (np.asarray(weights[g], dtype=np.float64) * -np.expm1(logs[g].logp)) ** 2
        size += [np.sqrt(each[t].sum()) for t in turns]
        cost += [FIRST + EACH * (t.stop - t.start) for t in turns]
    p = chances(np.array(size), np.array(cost), share)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed.encode("utf-8")).digest()[:16], "little"))
    times = np.where(rng.random(len(p)) < p, 1.0 / p, 0.0)
    return dict(zip(sides, np.split(times, np.cumsum([len(t) for t in spans])[:-1])))
