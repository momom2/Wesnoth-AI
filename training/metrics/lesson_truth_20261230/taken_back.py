"""How much of what a judge says of a choice it takes back itself, and how much the results do (README.md, "The judge takes back
most of what it says of a move before the turn is over").

    python taken_back.py ROUND_FOLDER JUDGE.npz [JUDGE.npz ...]

For games whose decisions log more moves drawn beside the one played (the loop's --beside), all of them read by a judge that says
what it thinks right after each, as it did in 0.81 and 0.82 (since 0.83.0 it reads finished turns: finished.py). x is
its word after the move played less its mean word after the others drawn. If its word is true, nothing that comes later can be
told from x. Told from it, as shares of x with errors over games: the changes of its word over the rest of the turn, where the
mean over all the draws stands for each later move (the same on average as the one played, with less noise); at the pass of the
turn (its two views of one board); over the turns after it; and the result less its word after the move. `worth` is the length
of the lesson that is true by its word once the turn is over, E[x (1 + told) x] / rms x, in thousandths of the result.
For moves also apart: where the unit goes (against the draws of the same unit) and whom to move (its draws against the others').
"""
from __future__ import annotations

import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SUFFIX = ".game.jsonl.gz"
KINDS = (("move", 1), ("attack", 0), ("recruit", 2), ("end of turn", 3))


def choices(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """A game's actions [decisions, (actor, kind)] and the moves drawn beside them [moves, (decision, actor, kind, times)]."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        decisions = json.load(f)["decisions"]
    beside = [(i, b[0], b[1], b[4]) for i, d in enumerate(decisions) for b in d.get("beside") or ()]
    return np.array([d["action"][:2] for d in decisions], np.int32), np.array(beside, np.int32).reshape(-1, 4)


@dataclass
class Read:
    """Games as a judge reads them, decision after decision; its words as side 1's chances."""
    names: List[str]
    game: np.ndarray
    sign: np.ndarray                    # 1 where side 1 decides, -1 where side 2 does
    played: np.ndarray                  # [decisions, (actor, kind)]
    drawn: np.ndarray                   # [moves, (decision, actor, kind, times)], decisions counted through all games
    before: np.ndarray
    after: np.ndarray
    beside: np.ndarray                  # its word after each move drawn

    def __post_init__(self) -> None:
        self.last = np.r_[self.game[1:] != self.game[:-1], True]
        self.ends = np.r_[self.sign[1:] != self.sign[:-1], True] | self.last                # a turn's last decision
        self.times = np.bincount(self.drawn[:, 0], self.drawn[:, 3], len(self.game))
        self.total = np.bincount(self.drawn[:, 0], self.drawn[:, 3] * self.beside, len(self.game))
        self.result = self.after[self.last][self.game]
        self.turn = np.r_[0, np.cumsum(self.ends)[:-1]]

    def later(self, turns: int = 6) -> Dict[str, np.ndarray]:
        """What each decision's word is followed by: "rest", "pass", and for each of the `turns` after it (its changes, its pass)."""
        mean = (self.total + self.after) / (1 + self.times) - self.before
        jump = np.where(self.last, 0.0, np.r_[self.before[1:], 0.0] - self.after)
        n, of = self.turn[-1] + 1, self.turn
        whose = np.zeros(n, int)
        whose[of] = self.game
        summed, stop = np.r_[0.0, np.cumsum(mean)], np.flatnonzero(self.ends)[of]
        inside, passed = np.bincount(of, mean, n), np.bincount(of, np.where(self.ends, jump, 0.0), n)
        out = {"rest": summed[stop + 1] - summed[np.arange(len(of)) + 1], "pass": passed[of]}
        for k in range(1, turns + 1):
            at = np.minimum(of + k, n - 1)
            on = (of + k < n) & (whose[at] == self.game)
            out[f"turn {k}"], out[f"pass {k}"] = np.where(on, inside[at], 0.0), np.where(on, passed[at], 0.0)
        return out


def read(folder: Path, judge: Path) -> Read:
    """The games of `folder` that the judge's file holds."""
    with np.load(judge) as f:
        if "ended" in f.files:
            raise SystemExit(f"{judge}: its words on the moves drawn are those on finished turns (finished.py reads them)")
        j = {k: f[k] for k in ("names", "game", "side", "critic", "after", "beside", "beside_game")}
    names = [str(x).removesuffix(SUFFIX) for x in j["names"]]
    keep = [i for i, x in enumerate(names) if (folder / (x + SUFFIX)).exists()]
    with ProcessPoolExecutor(3) as pool:
        got = list(pool.map(choices, [folder / (names[i] + SUFFIX) for i in keep], chunksize=20))
    cell, move = np.isin(j["game"], keep), np.isin(j["beside_game"], keep)
    first = np.cumsum([0, *(len(p) for p, _ in got[:-1])])
    drawn = np.concatenate([np.concatenate([d[:, :1] + at, d[:, 1:]], 1) for at, (_, d) in zip(first, got)])
    played = np.concatenate([p for p, _ in got])
    if len(played) != cell.sum() or len(drawn) != move.sum():
        raise SystemExit(f"{judge} is not of the games in {folder}")
    return Read([names[i] for i in keep], np.searchsorted(keep, j["game"][cell]), np.where(j["side"][cell] == 1, 1.0, -1.0), played, drawn,
                j["critic"][cell].astype(float), j["after"][cell].astype(float), j["beside"][move].astype(float))


def told(x: np.ndarray, y: np.ndarray, game: np.ndarray, games: int) -> np.ndarray:
    """The slopes of y on the columns of x and their errors over games: [2, columns]."""
    inverse = np.linalg.inv(x.T @ x)
    b = inverse @ (x.T @ y)
    scores = np.stack([np.bincount(game, x[:, k] * (y - x @ b), games) for k in range(x.shape[1])], 1) @ inverse
    return np.stack([b, np.sqrt((scores ** 2).sum(0))])


def report(r: Read) -> None:
    n, later = len(r.names), r.later()
    has, sign = r.times > 0, r.sign
    x = (r.after - r.total / np.maximum(r.times, 1)) * sign
    off = ((r.total + r.after) / (1 + r.times) - r.before)[has]
    follow = {"the rest of the turn": later["rest"], "the pass": later["pass"],
              "turns 1-2": sum(later[f"{w} {k}"] for w in ("turn", "pass") for k in (1, 2)),
              "turns 3-6": sum(later[f"{w} {k}"] for w in ("turn", "pass") for k in (3, 4, 5, 6)), "the result": r.result - r.after}
    print(f"  {n} games, {len(x)} decisions, {has.sum()} with moves drawn beside; the squared error of its word against the results "
          f"{np.mean((r.result - r.before) ** 2):.4f}; the mean word after all the draws lies {1000 * np.sqrt(np.mean(off ** 2)):.1f} thousandths off the one before (rms)")
    for name, on in (("all", has), *((w, has & (r.played[:, 1] == k)) for w, k in KINDS)):
        rms, out = np.sqrt(np.mean(x[on] ** 2)), {w: told(x[on, None], (y * sign)[on], r.game[on], n)[:, 0] for w, y in follow.items()}
        over = told(x[on, None], ((later["rest"] + later["pass"]) * sign)[on], r.game[on], n)[:, 0]
        print(f"  {name:12s} x {1000 * rms:4.1f}; told from it: " + ", ".join(f"{w} {m:+.2f} ± {e:.2f}" for w, (m, e) in out.items())
              + f"; worth {1000 * rms * (1 + over[0]):+.1f} ± {1000 * rms * over[1]:.1f}")
    at, own = r.drawn[:, 0], (r.drawn[:, 1] == r.played[r.drawn[:, 0], 0]) & (r.drawn[:, 2] == 1)
    ours, times = np.bincount(at[own], (r.drawn[:, 3] * r.beside)[own], len(x)), np.bincount(at[own], r.drawn[own, 3], len(x))
    on = (r.played[:, 1] == 1) & (times > 0) & (r.times > times)
    where = r.after[on] - ours[on] / times[on]
    whom = (ours[on] + r.after[on]) / (1 + times[on]) - (r.total - ours)[on] / (r.times - times)[on]
    both = np.stack([where, whom], 1) * sign[on, None]
    print(f"  a move apart  where to {1000 * np.sqrt(np.mean(where ** 2)):.1f}, whom {1000 * np.sqrt(np.mean(whom ** 2)):.1f}; " + "; ".join(
        f"{w}: where to {m[0]:+.2f} ± {e[0]:.2f}, whom {m[1]:+.2f} ± {e[1]:.2f}" for w in ("the rest of the turn", "the result")
        for m, e in [told(both, (follow[w] * sign)[on], r.game[on], n)]))


def main() -> None:
    folder = Path(sys.argv[1]) / "games_self"
    for path in sys.argv[2:]:
        print(path)
        report(read(folder, Path(path)))


if __name__ == "__main__":
    main()
