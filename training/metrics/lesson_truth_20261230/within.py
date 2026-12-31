"""Does a judge weigh one kind of action rightly against the others at the same decision? (README.md, "What a turn ended early
is worth")

    python within.py ROUND_FOLDER JUDGE.npz [JUDGE.npz ...]

For games whose decisions log more moves drawn beside the one played (the loop's --beside). A decision's action is one draw of
the player's law and those beside it are others, so the action's kind less the share of the kind among the others is 0 on
average at every decision: what a judge has wrong about the position as a whole drops out. Regressed on it, for each kind
against a move: the judge's credit, and the game's result less the judge's word after the action, which is 0 for a true judge.
In thousandths of the result, with errors over games.
"""
from __future__ import annotations

import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Tuple

import numpy as np

SUFFIX = ".game.jsonl.gz"
KINDS = (("end of turn", 3), ("attack", 0), ("recruit", 2))


def drawn(path: Path) -> Tuple[np.ndarray, np.ndarray, float]:
    """A game's played kinds less the drawn ones' shares, [decisions, kinds]; which decisions have any; side 1's result."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rec = json.loads(f.read())
    decided = rec.get("decided")
    size = 1.0 if not decided or decided["played_out"] else abs(decided["estimate"])
    less, has = np.zeros((len(rec["decisions"]), len(KINDS))), np.zeros(len(rec["decisions"]), bool)
    for i, d in enumerate(rec["decisions"]):
        beside = d.get("beside")
        if beside:
            times = sum(b[4] for b in beside)
            has[i] = True
            less[i] = [(d["action"][1] == k) - sum(b[4] for b in beside if b[1] == k) / times for _, k in KINDS]
    return less, has, {1: size, 2: -size}.get(rec["winner"], 0.0)


def main() -> None:
    folder, paths = Path(sys.argv[1]), sys.argv[2:]
    names = sorted(p.name.removesuffix(SUFFIX) for p in (folder / "games_self").glob("*" + SUFFIX))
    with ThreadPoolExecutor(3) as pool:
        of = list(pool.map(drawn, [folder / "games_self" / (n + SUFFIX) for n in names]))
    x, has, game = np.concatenate([o[0] for o in of]), np.concatenate([o[1] for o in of]), np.repeat(np.arange(len(of)), [len(o[1]) for o in of])
    z1 = np.repeat([o[2] for o in of], [len(o[1]) for o in of])
    print(f"{len(of)} games, {len(has)} decisions, {has.sum()} with moves drawn beside; the kinds' squares " + ", ".join(
        f"{name} {s:.0f}" for (name, _), s in zip(KINDS, (x ** 2).sum(0))))
    inverse = np.linalg.inv(x.T @ x)

    def fitted(y: np.ndarray) -> str:
        b = inverse @ (x.T @ y)
        scores = np.stack([np.bincount(game, x[:, k] * (y - x @ b), len(of)) for k in range(x.shape[1])], 1) @ inverse
        return ", ".join(f"{name} {1000 * m:+6.1f} ± {1000 * e:4.1f}" for (name, _), m, e in zip(KINDS, b, np.sqrt((scores ** 2).sum(0))))

    for path in paths:
        with np.load(path) as f:
            judge = {k: f[k] for k in ("names", "game", "side", "critic", "after")}
        place = {str(n).removesuffix(SUFFIX): i for i, n in enumerate(judge["names"])}
        starts = np.searchsorted(judge["game"], np.arange(len(place) + 1))
        at = np.concatenate([np.arange(starts[place[n]], starts[place[n] + 1]) for n in names])
        assert len(at) == len(game)
        sign = np.where(judge["side"][at] == 1, 1.0, -1.0)
        before, after = (judge[k][at].astype(float) * sign for k in ("critic", "after"))
        print(f"{path}\n  the judge's credit, against a move's:        {fitted(np.where(has, after - before, 0.0))}\n"
              f"  the result less its word after the action:   {fitted(np.where(has, z1 * sign - after, 0.0))}")


if __name__ == "__main__":
    main()
