"""What a judge's lesson promises along a direction of the policy, and by which actions (README.md, "What a turn ended early is worth").

    python line_way.py ALONG.npz GAMES_FOLDER JUDGE.npz [JUDGE.npz ...]

ALONG.npz holds each decision's log probability under the network that played it (`logged`) and under the same moved a little
along the direction (`moved`), with `names`, `game`, `side` and `index`; a JUDGE.npz is a file of tools/critic.py on the same
games. In Elo a root nat of the direction's KL, as directions.py: the lesson's slope by lambda, then for lambda 0 the part of
each kind of action by the chance that the player gave it. A match between the networks moved forward and back says what the
direction is worth.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from by_chance import KINDS, SUFFIX, played  # noqa: E402  (beside this file)
from directions import ELO, LAMS, along  # noqa: E402  (beside this file)

CHANCES = (0.0, 0.2, 0.6, 0.95, 1.01)


def main() -> None:
    with np.load(sys.argv[1]) as f:
        way = {k: f[k] for k in f.files}
    names = [str(n).removesuffix(SUFFIX) for n in way["names"]]
    order = np.lexsort((way["index"], way["game"]))
    game, side, index = (way[k][order].astype(int) for k in ("game", "side", "index"))
    ratio, sign = (way["moved"] - way["logged"])[order].astype(float), np.where(side == 1, 1.0, -1.0)
    rho, kl = np.expm1(ratio), float(np.mean(ratio ** 2) / 2)
    with ThreadPoolExecutor(3) as pool:
        of = list(pool.map(played, [Path(sys.argv[2]) / (n + SUFFIX) for n in names]))
    kind = np.concatenate([np.array(k)[index[game == i]] for i, (k, _, _) in enumerate(of)])
    chance = np.exp(np.concatenate([np.array(p)[index[game == i]] for i, (_, p, _) in enumerate(of)]))
    n, unit = len(names), ELO / np.sqrt(kl) / 2
    length = np.bincount(game, minlength=n)
    on = np.arange(length.max())[None] < length[:, None]
    laid = np.zeros(on.shape)
    laid[on] = rho * sign
    print(f"{n} games, {len(game)} decisions, a KL of {kl:.5f} a decision")

    def said(x: np.ndarray) -> str:
        return f"{x.mean() * unit:+6.0f} ± {x.std() / np.sqrt(n) * unit:3.0f}"

    for path in sys.argv[3:]:
        with np.load(path) as f:
            judge = {k: f[k] for k in ("names", "game", "side", "index", "critic", "after")}
        place = {str(x).removesuffix(SUFFIX): i for i, x in enumerate(judge["names"])}
        starts = np.searchsorted(judge["game"], np.arange(len(judge["names"]) + 1))
        at = starts[np.array([place[x] for x in names])[game]] + index
        assert np.array_equal(judge["index"][at], index) and np.array_equal(judge["side"][at], side)
        change = (judge["after"] - judge["critic"])[at].astype(float)
        d = np.zeros(on.shape)
        d[on] = change
        got = along(d, laid, on, np.arange(n), n)["games"]
        print(path)
        print("  by lambda  " + "  ".join(f"{lam:g}: {said(got[i])}" for i, lam in enumerate(LAMS)))
        for name, k in KINDS:
            part = [np.bincount(game[cell], (rho * sign * change)[cell], n)
                    for lo, hi in zip(CHANCES, CHANCES[1:]) for cell in [(kind == k) & (chance >= lo) & (chance < hi)]]
            print(f"  {name:12s} {said(sum(part))}   by chance  " + "  ".join(
                f"{lo:g}-{min(hi, 1):g}: {said(x)}" for (lo, hi), x in zip(zip(CHANCES, CHANCES[1:]), part)))


if __name__ == "__main__":
    main()
