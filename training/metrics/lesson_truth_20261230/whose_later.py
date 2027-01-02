"""By whose later events the judge's advice on a walk is taken back, and whose bring the noise (README, "Credit by nearness").

    python whose_later.py KIND LAMBDA:STEPS[,...] GAMES_DIR[,GAMES_DIR]=WORDS.npz[=BETTER.npz] ...

KIND: 1 walks, 2 recruits, of games whose moves were drawn beside (`tools/critic.py` read them into WORDS.npz). Of each choice
the judge's word right after the move played less the mean over its like draws is the advice; the later changes of the word, each
counting for LAMBDA times the one before it, STEPS decisions far, are summed apart by whom they concern (`CLASSES`), and each
class's slope on the advice tells how much of it that class takes back. In brackets a class's mean square, in millionths of a
squared result. With a second judge's words of the same games its advice less the first one's stands beside the advice: that
slope tells by whose later events what the second judge knows besides is shown. One sum a game. Run it from the repository's
root."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import completed  # noqa: E402

SUFFIX = ".game.jsonl.gz"
CLASSES = (
    "the choice itself", "its unit, this turn", "its unit, later turns", "its unit attacked", "others near its start",
    "others near its goal only", "ends of turns", "others farther away", "the result",
)  # fmt: skip
OWN, THIS_TURN, LATER_TURNS, ATTACKED, NEAR_START, NEAR_GOAL, ENDS, FAR, RESULT = range(9)
NEAR = 3  # hexes


def apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The distance between 0-indexed hexes [..., 2], the odd columns half a hex lower."""
    dq = a[..., 0] - b[..., 0]
    dr = (a[..., 1] - (a[..., 0] >> 1)) - (b[..., 1] - (b[..., 0] >> 1))
    return np.maximum(np.maximum(np.abs(dq), np.abs(dr)), np.abs(dq + dr))


def events(commands: list) -> tuple:
    """Of each command its two hexes [n, 2, 2] (where a walk begins and ends, those of the two that fight, twice a recruit's; the
    choice of an advancement has the fight's before it; -1: none), the unit that acts and the one it attacks, by numbers."""
    n, at, many, last = len(commands), {}, 0, None
    places, actor, struck = np.full((n, 2, 2), -1, np.int32), np.full(n, -1), np.full(n, -1)

    def unit(hex_: tuple) -> int:
        nonlocal many
        if hex_ not in at:  # a leader, or one that was stopped on its way
            many += 1
            at[hex_] = many
        return at[hex_]

    for i, c in enumerate(commands):
        if c[0] == "recruit":
            here = (c[2], c[3])
            at.pop(here, None)
            places[i], actor[i] = [here, here], unit(here)
        elif c[0] == "move":
            start, goal = (c[1][0], c[2][0]), (c[1][-1], c[2][-1])
            actor[i] = unit(start)
            at[goal] = at.pop(start)
            places[i] = [start, goal]
        elif c[0] == "attack":
            a, b = (c[1], c[2]), (c[3], c[4])
            places[i], actor[i], struck[i] = [a, b], unit(a), unit(b)
            last = places[i]
        elif c[0] == "advance" and last is not None:
            places[i] = last
    return places, actor, struck


def load(spec: str) -> dict:
    """Every decision of the games that the words cover: how the word changed (side 1's view), whom and where it concerned."""
    folders, words = spec.split("=")
    z = np.load(words)
    files = {p.name[: -len(SUFFIX)]: p for d in folders.split(",") for p in Path(d).glob("*" + SUFFIX)}
    cuts, out = np.r_[0, np.flatnonzero(np.diff(z["game"])) + 1, len(z["game"])], [[] for _ in range(5)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        rec = json.loads(gzip.open(files[str(z["names"][z["game"][a]])], "rt", encoding="utf-8").read())
        places, actor, struck = events(rec["commands"])
        ds = [rec["decisions"][j] for j in z["index"][a:b]]
        cmd = np.array([-1 if d["cmd"] is None else d["cmd"] for d in ds])
        given, c = cmd >= 0, np.maximum(cmd, 0)
        parts = (np.where(given[:, None, None], places[c], -1), np.where(given, actor[c], -1), np.where(given, struck[c], -1),
                 np.array([d["action"][1] for d in ds]), np.array([d["logp"] for d in ds], float))  # fmt: skip
        for column, part in zip(out, parts):
            column.append(part)
    places, actor, struck, kind, logp = (np.concatenate(column) for column in out)
    side, game = z["side"], z["game"]
    return {
        "change": z["after"].astype(float) - z["critic"].astype(float), "places": places, "actor": actor, "struck": struck,
        "kind": kind, "logp": logp, "side": side, "game": game, "index": z["index"],
        "turn": np.cumsum(np.r_[True, (np.diff(side) != 0) | (np.diff(game) != 0)]), "last": np.append(np.diff(game) != 0, True),
    }  # fmt: skip


def returns_by_class(f: dict, lam: float, steps: int) -> np.ndarray:
    """[decisions, classes]: each decision's changes from its own on, in its side's view, by whom they concern."""
    n, change, places, game = len(f["game"]), f["change"], f["places"], f["game"]
    out = np.zeros((n, len(CLASSES)))
    out[np.arange(n), np.where(f["last"], RESULT, OWN)] = change
    for k in range(1, steps):
        t = np.flatnonzero(game[: n - k] == game[k:])
        if not len(t):
            break
        e = t + k
        hexes = (places[t, 0, 0] >= 0) & (places[e, 0, 0] >= 0)
        near = [hexes & (apart(places[t, which][:, None], places[e]).min(1) <= NEAR) for which in (0, 1)]
        same = (f["actor"][t] >= 0) & (f["actor"][e] == f["actor"][t])
        of = np.full(len(t), FAR)
        for is_so, name in (
            (near[1], NEAR_GOAL), (near[0], NEAR_START), ((f["actor"][t] >= 0) & (f["struck"][e] == f["actor"][t]), ATTACKED),
            (same, LATER_TURNS), (same & (f["turn"][e] == f["turn"][t]), THIS_TURN), (f["kind"][e] == 3, ENDS), (f["last"][e], RESULT),
        ):  # fmt: skip
            of[is_so] = name
        out[t, of] += lam**k * change[e]
    return out * np.where(f["side"] == 1, 1.0, -1.0)[:, None]


def read(spec: str, kind: int, lams: list) -> tuple:
    """Over the choices of `kind` with two like draws or more, a game's sums: of the products of what is told of a choice (the
    advice; with a second judge's words also its advice less the first one's) [told, told, games], and for each lambda
    (told times class [told, classes, games], the classes' and the whole return's sums of squares, the number of choices)."""
    folders, *words = spec.split("=")
    readings = [completed.read(f"{folders}={w}") for w in words]
    f, played, drawn, *_ = readings[0]
    g, n, cell = load(f"{folders}={words[0]}"), len(played), drawn[:, 0]
    if not all(np.array_equal(r[0]["index"], g["index"]) for r in readings):
        raise ValueError(f"{spec}: the readings of the games differ")
    sign = np.where(f["side"] == 1, 1.0, -1.0)
    times = drawn[:, 5].astype(float) * np.all([np.isfinite(r[0]["beside"]) for r in readings], 0)
    many = np.bincount(cell, times, n)
    use = (many >= 2) & (played[:, 1] == kind) & ~g["last"]
    told = []
    for r, *_ in readings:
        word = np.nan_to_num(r["beside"]).astype(float) * sign[cell]
        told.append((r["after"] * sign - np.bincount(cell, times * word, n) / np.maximum(many, 1))[use])
    told = [told[0], *(t - told[0] for t in told[1:])]
    share, game, games = 1 / (1 + 1 / many[use]), f["game"][use], int(f["game"].max()) + 1
    squares = np.stack([[np.bincount(game, x * y * share, games) for y in told] for x in told])
    out = []
    for lam, steps in lams:
        w = returns_by_class(g, lam, steps)[use]
        products = np.stack([[np.bincount(game, x * w[:, c], games) for c in range(1, w.shape[1])] for x in told])
        out.append((products, (w[:, 1:] ** 2).sum(0), (w.sum(1) ** 2).sum(), len(w)))
    return squares, out


def main() -> None:
    kind, lams = int(sys.argv[1]), [(float(a), int(b)) for a, b in (x.split(":") for x in sys.argv[2].split(","))]
    got = [read(spec, kind, lams) for spec in sys.argv[3:]]
    squares = np.concatenate([s for s, _ in got], 2)
    solve = np.linalg.inv(squares.sum(2))
    for i, (lam, _) in enumerate(lams):
        products = np.concatenate([rows[i][0] for _, rows in got], 2)
        noise, whole, choices = (sum(rows[i][j] for _, rows in got) for j in (1, 2, 3))
        products = np.concatenate([products.sum(1, keepdims=True), products], 1)
        slopes = solve @ products.sum(2)
        left = products - np.einsum("abg,bc->acg", squares, slopes)
        errors = np.sqrt((np.einsum("ab,bcg->acg", solve, left) ** 2).sum(2))
        size = ", ".join(f"{s / choices * 1e6:.0f}" for s in np.diagonal(squares.sum(2)))
        print(f"lambda {lam}: {choices} choices, squares {size}; slopes on the advice" + " and on the second judge's less it" * (len(slopes) > 1))
        for c, (name, square) in enumerate(zip(("in all", *CLASSES[1:]), [whole, *noise])):
            said = "   ".join(f"{slopes[a, c]:+.3f} ± {errors[a, c]:.3f}" for a in range(len(slopes)))
            print(f"  {name:26} {said}  ({square / choices * 1e6:.0f})", flush=True)


if __name__ == "__main__":
    main()
