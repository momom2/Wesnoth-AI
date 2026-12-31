"""What a judge's words on finished turns say of a choice, and what they promise along a direction whose worth is known by games
(README.md, "Every choice judged on the finished turn").

    python finished.py GAMES_FOLDER JUDGE.npz [SLOPES.npz]

GAMES_FOLDER holds games whose decisions log the moves drawn beside the one played (the loop's --beside), and JUDGE.npz what a
critic reads of them (tools/critic.py from 0.83.0 until 0.84.0: `ended` and `beside`, its words on the boards that a turn leaves). x is the
word on the turn as it was played less the mean word on it with the other moves drawn. By kind of the move played: x's size (rms),
and what can be told from x, as shares of it with errors over games, of what comes after: its word on the board that the same side
leaves a turn later, and the result. Were its words true of the choice, nothing could be told from x.

SLOPES.npz (moved_beside.py) says how each move's log probability changes along a direction. The weights that the pass gave
them in those versions (`weights_of`) times those slopes are what the lesson promises there, in Elo a root nat: in all, and by what differs
between the move played and the one drawn.
"""
from __future__ import annotations

import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(Path(__file__).resolve().parent)]
from taken_back import KINDS, SUFFIX, told  # noqa: E402

ELO = 800 / np.log(10)                  # of the result (-1..1), for one player's step
ATTACK, MOVE, RECRUIT, END = (dict(KINDS)[k] for k in ("attack", "move", "recruit", "end of turn"))


def weights_of(played, others, times, ends) -> List[float]:
    """The move played's weight, then the others': each drawn one against the one played, half their difference a draw; a drawn end
    of the turn counts twice."""
    m = sum(times)
    w = [n * (q - played) * (1.0 if end else 0.5) / m for q, n, end in zip(others, times, ends)]
    return [-sum(w), *w]


def choices(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """A game's actions [decisions, 4] and the moves drawn beside them [moves, (decision, the action, times)]."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        decisions = json.load(f)["decisions"]
    beside = [(i, *b) for i, d in enumerate(decisions) for b in d.get("beside") or ()]
    return np.array([d["action"] for d in decisions], np.int32), np.array(beside, np.int32).reshape(-1, 6)


@dataclass
class Finished:
    """Games as a judge reads their finished turns, decision after decision, by the side that decides."""
    names: List[str]
    first: np.ndarray                   # [games]: where each begins
    game: np.ndarray
    side: np.ndarray
    played: np.ndarray                  # [decisions, 4]
    drawn: np.ndarray                   # [moves, (decision, the action, times)], decisions counted through all games
    ended: np.ndarray
    beside: np.ndarray                  # [moves]
    result: np.ndarray

    def __post_init__(self) -> None:
        self.times = np.bincount(self.drawn[:, 0], self.drawn[:, 5], len(self.game))
        self.on = (self.times > 0) & (self.played[:, 1] != END)
        turns = np.cumsum(np.r_[True, (self.side[1:] != self.side[:-1]) | (self.game[1:] != self.game[:-1])]) - 1
        self.stops = np.flatnonzero(np.r_[turns[1:] != turns[:-1], True])
        self.turn = turns


def read(folder: Path, judge: Path) -> Finished:
    """The games of `folder` that the judge's file holds."""
    with np.load(judge) as f:
        if "ended" not in f.files:
            raise SystemExit(f"{judge} has no words on finished turns (taken_back.py reads it)")
        j = {k: f[k] for k in ("names", "game", "side", "after", "ended", "beside", "beside_game")}
    names = [str(x).removesuffix(SUFFIX) for x in j["names"]]
    keep = [i for i, x in enumerate(names) if (folder / (x + SUFFIX)).exists()]
    with ProcessPoolExecutor(3) as pool:
        got = list(pool.map(choices, [folder / (names[i] + SUFFIX) for i in keep], chunksize=20))
    cell, move = np.isin(j["game"], keep), np.isin(j["beside_game"], keep)
    first = np.cumsum([0, *(len(p) for p, _ in got)])
    drawn = np.concatenate([np.concatenate([d[:, :1] + at, d[:, 1:]], 1) for at, (_, d) in zip(first, got)])
    if first[-1] != cell.sum() or len(drawn) != move.sum():
        raise SystemExit(f"{judge} is not of the games in {folder}")
    game, side = np.searchsorted(keep, j["game"][cell]), j["side"][cell]
    sign = np.where(side == 1, 1.0, -1.0)
    return Finished([names[i] for i in keep], first[:-1], game, side, np.concatenate([p for p, _ in got]), drawn, sign * j["ended"][cell],
                    sign[drawn[:, 0]] * j["beside"][move], sign * j["after"][cell][first[1:] - 1][game])


def report(r: Finished) -> None:
    x = r.ended - np.bincount(r.drawn[:, 0], r.drawn[:, 5] * r.beside, len(r.game)) / np.maximum(r.times, 1)
    again = np.minimum(r.turn + 2, len(r.stops) - 1)                                    # the side's next turn, where the game holds one
    goes_on = (r.turn + 2 < len(r.stops)) & (r.game[r.stops[again]] == r.game)
    follow = {"its word a turn later": np.where(goes_on, r.ended[r.stops[again]], r.result) - r.ended, "the result": r.result - r.ended}
    print(f"{len(r.names)} games, {len(x)} decisions, {r.on.sum()} of them weighed")
    for name, on in (("all", r.on), *((w, r.on & (r.played[:, 1] == k)) for w, k in KINDS if k != END)):
        rms = 1000 * np.sqrt(np.mean(x[on] ** 2))
        share = {w: told(x[on, None], y[on], r.game[on], len(r.names))[:, 0] for w, y in follow.items()}
        print(f"  {name:8s} x {rms:4.1f} thousandths; told from it: " + ", ".join(f"{w} {m:+.2f} ± {e:.2f}" for w, (m, e) in share.items()))


def along(r: Finished, path: Path) -> None:
    way = np.load(path)
    number = {name: i for i, name in enumerate(r.names)}
    place = np.array([number.get(str(x).removesuffix(SUFFIX), -1) for x in way["names"]])[way["game"]]
    ok = place >= 0
    at, k, slope = r.first[place[ok]] + way["index"][ok], way["place"][ok], way["slope"][ok].astype(float)
    sizes = np.bincount(r.drawn[:, 0], minlength=len(r.game))
    begin, own, other, have = np.cumsum(np.r_[0, sizes]), np.zeros(len(r.game)), np.zeros(len(r.drawn)), np.zeros(len(r.game), bool)
    own[at[k == 0]], have[at[k == 0]] = slope[k == 0], True
    other[begin[at[k > 0]] + k[k > 0] - 1] = slope[k > 0]
    promise, end = np.zeros(len(r.drawn)), r.drawn[:, 2] == END
    for i in np.flatnonzero(r.on & have):
        s = slice(begin[i], begin[i + 1])
        weights = weights_of(r.ended[i], r.beside[s], r.drawn[s, 5], end[s])
        promise[s] = np.asarray(weights[1:]) * (other[s] - own[i])                      # the move played has the rest of the weight
    of, kinds = r.drawn[:, 0], (r.played[r.drawn[:, 0], 1], r.drawn[:, 2])
    def one(k): return (kinds[0] == k) | (kinds[1] == k)
    moves = (kinds[0] == MOVE) & (kinds[1] == MOVE)
    same = r.played[of, 0] == r.drawn[:, 1]
    parts = {"in all": np.ones(len(of), bool), "where to": moves & same, "whom to move": moves & ~same, "with an attack": one(ATTACK) & ~one(END),
             "with a recruit": one(RECRUIT) & ~one(ATTACK) & ~one(END), "with an end of the turn": one(END)}
    games, unit = np.unique(r.game[have]), ELO / 2 / np.sqrt(float(way["kl"]))
    def elo(on):
        q = np.bincount(r.game[of[on]], promise[on] * unit, len(r.names))[games]
        return f"{q.mean():+.0f} ± {q.std() / np.sqrt(len(games)):.0f}"
    print(f"  along {path.name}, {len(games)} games, Elo a root nat: " + ", ".join(f"{w} {elo(on)}" for w, on in parts.items()))


def main() -> None:
    folder = Path(sys.argv[1])
    r = read(folder / "games_self" if (folder / "games_self").exists() else folder, Path(sys.argv[2]))
    report(r)
    for path in sys.argv[3:]:
        along(r, Path(path))


if __name__ == "__main__":
    main()
