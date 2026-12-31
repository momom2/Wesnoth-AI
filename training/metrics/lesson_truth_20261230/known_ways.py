"""What judges promise along directions whose worth matches have told (README, "The judge's own lesson knows its errors").

    python known_ways.py RUNS FOLDER [FOLDER ...]

A direction is a change of the small network's weights. A match of the network moved forward along it against the one moved back
tells what a root nat of it is worth in Elo (WAYS). On stored games `moved_beside.py` tells how much likelier it makes each move
that was drawn; that, times a judge's word on the move, summed over a game, is what the judge promises. A FOLDER holds one judge's
words on those games (r6, harm, step2, way2 .npz). Of each direction it is told

- what the words on all the moves drawn promise, whole and by the parts of a word (`by_truth.py`; "fights" is what is left where
  fights were among the draws);
- what the word on the board right after the move that was played promises, and in its place the return that the judge is taught
  there, which does not hold that word. Where the two differ, the judge's own lesson says that it is wrong. Returns of other
  lambdas beside it: at 0 the judge's word one decision later, at 1 the game's result.

All in Elo a root nat, with errors over games; from the second FOLDER on also how far each lies above the first one's. At the end,
over the directions: how far the promises are off, and the cosine between promises and truths, which a word's size does not
touch. A policy's step of a set length does not feel that size either."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import by_truth  # noqa: E402
import completed  # noqa: E402

TAUGHT, LAMBDAS = 0.95, (0.0, 0.5, 0.8, 0.87, 0.92, 0.95, 0.97, 0.99, 1.0)
ELO = 1600 / np.log(10) / 2                                     # Elo for one of a game's result, near even
ROUND_6 = "small_quick/round_0006/games_self,small_quick/round_0006/games_past"
# its name, its worth and the error, the games it is read on, the judges' file of them, its slopes
WAYS = (("the way of rounds 2 to 5", -78, 11, ROUND_6, "r6", "cause_20261231/along/way_beside_0006.npz"),
        ("the known loss", 157, 14, "beside_tests/harm/games/round_0001/games_self", "harm", "beside_tests/harm/slopes.npz"),
        ("round 2's step", 83, 11, "beside_tests/step2/games/round_0001/games_self", "step2", "beside_tests/step2/slopes.npz"),
        ("the way of rounds 7 to 11", 24, 5, "fresh_06/games/round_0007/games_self", "way2",
         "finished_20261231/way_07_11/slopes.npz"),
        ("the completed word's second step", 22, 14, ROUND_6, "r6", "parts_20261231/small/slopes.npz"),
        ("the true parts' step", 21, 14, ROUND_6, "r6", "parts_20261231/own/slopes.npz"))


def slopes(f, played, drawn, way):
    """(how much likelier the direction makes each move played, then each drawn one; which decisions are told of)"""
    count, bare = len(played), [str(n).removesuffix(completed.SUFFIX) for n in f["names"]]
    number = {n: i for i, n in enumerate(bare)}
    place = np.array([number.get(str(n).removesuffix(completed.SUFFIX), -1) for n in way["names"]])[way["game"]]
    first = np.searchsorted(f["game"], np.arange(len(bare)))
    begin = np.searchsorted(drawn[:, 0], np.arange(count))
    known = place >= 0
    cell, nth, slope = first[place[known]] + way["index"][known], way["place"][known], way["slope"][known]
    out, have = np.zeros(count + len(drawn)), np.zeros(count, bool)
    own = nth == 0
    out[cell[own]], have[cell[own]] = slope[own], True
    out[count + begin[cell[~own]] + nth[~own] - 1] = slope[~own]
    same = np.flatnonzero((drawn[:, 1:5] == played[drawn[:, 0]]).all(1))
    out[count + same] = out[drawn[same, 0]]
    return out, have


def returns(f, stop, lam):
    """What a judge taught at `lam` learns of the board right after each decision, as side 1's chances: within a turn that board is
    the next decision's, and at a turn's end the closing word stands between it and the next side's first."""
    before, after = f["critic"].astype(float), f["after"].astype(float)
    last = np.append(np.diff(f["game"]) != 0, True)
    ends = stop == np.arange(len(stop))
    out, onward = np.empty(len(after)), 0.0                     # onward: the return at the next decision's own reading
    for i in range(len(after) - 1, -1, -1):
        if last[i]:
            onward = after[i]
        elif ends[i]:
            onward = (1 - lam) * before[i + 1] + lam * onward
        out[i] = onward
        onward = (1 - lam) * after[i] + lam * onward
    return out


def promises(runs, games, words, way):
    """{what: per game its promise}"""
    f, played, drawn, stop, _ = completed.read(",".join(str(runs / g) for g in games.split(",")) + f"={words}")
    cell, times, word, x, _, _, sign, total = completed.numbers(f, played, drawn)
    count = len(played)
    along, have = slopes(f, played, drawn, way)
    mean = np.bincount(cell, times * along, count) / total
    use = (total > 1) & have & np.append(np.diff(f["game"]) == 0, False)      # what follows a game's last move is its result
    unit = ELO / np.sqrt(float(way["kl"])) / 2
    of_game, told = np.unique(f["game"][have]), {}

    def by_game(v):
        return np.bincount(f["game"], np.where(use, v * unit / np.maximum(total - 1, 1), 0.0), len(f["names"]))[of_game]

    def drawn_by(v):
        return by_game(np.bincount(cell, times * v * (along - mean[cell]), count))

    parts = by_truth.parts_of(cell, times, word, np.concatenate([played, drawn[:, 1:5]]), count)
    told["the word on the moves drawn"] = drawn_by(x)
    told.update({f"  {name}": drawn_by(part) for name, part in zip(by_truth.PARTS, parts.T)})
    told["  fights"] = drawn_by(x - parts.sum(1))

    def on_played(y):
        return by_game((y - f["critic"]) * sign * (along[:count] - mean) * total)

    told["the word on the moves played"] = own = on_played(f["after"])
    for lam in LAMBDAS:
        told[f"returns, lambda {lam:g}"] = on_played(returns(f, stop, lam))
    told[f"  those of {TAUGHT}, which it is taught, less the word"] = told[f"returns, lambda {TAUGHT:g}"] - own
    return told


def say(v):
    return f"{v.mean():+.0f} ± {v.std() / np.sqrt(len(v)):.0f}"


def main():
    runs, folders = Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]]
    told = {str(folder): {} for folder in folders}              # of each folder: {what: its promise along each direction}
    truths = []
    for name, truth, error, games, file, way in WAYS:
        if not (runs / way).exists():
            continue
        with np.load(runs / way) as f:
            way = {k: f[k] for k in f.files}
        got = [promises(runs, games, folder / f"{file}.npz", way) for folder in folders]
        print(f"\n{name}: truly {truth:+d} ± {error}, over {len(next(iter(got[0].values())))} games")
        for what in got[0]:
            print(f"  {what}: " + "; ".join(say(g[what]) + ("" if g is got[0] else f" ({say(g[what] - got[0][what])})") for g in got))
        truths.append(truth)
        for folder, g in zip(folders, got):
            for what in g:
                told[str(folder)].setdefault(what, []).append(g[what].mean())
    truths = np.array(truths, float)
    print("\nover the directions: how far a promise is off (the root of the mean square), its cosine with the truth, each miss")
    for folder, by_what in told.items():
        print(f"  {folder}")
        for what, promise in by_what.items():
            if what.startswith(" "):
                continue
            promise = np.array(promise)
            miss, cosine = promise - truths, promise @ truths / np.linalg.norm(promise) / np.linalg.norm(truths)
            print(f"    {what}: {np.sqrt(np.mean(miss ** 2)):.0f}, {cosine:.2f} (" + ", ".join(f"{m:+.0f}" for m in miss) + ")")


if __name__ == "__main__":
    main()
