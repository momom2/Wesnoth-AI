"""Where the gain that the judge promises is kept, and where it is lost.

    python kept_gain.py MATCH_FOLDER GAMES[,GAMES]=WORDS.npz [...]

MATCH_FOLDER holds the part files of `tilted.py match`, whose games keep the judge's word before every
decision of the player that follows it (`log`). The others are plain games of the same network against
itself and the judge's words on them (tools/critic.py). A word is the mover's own chances, -1 to 1. Over
a turn of one side it goes from the word before its first decision to the word before its last one, and
to its next turn's first over the other side's turn. In plain games these changes say what the judge's
words do by themselves; what a judged game's changes hold beyond them is the gain. In Elo at an even
score, a side and a game, by the game's turns; the errors are over games.
"""

import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
SUFFIX = ".game.jsonl.gz"
ELO = 347  # of a unit of the mean result at an even score: 1600 / ln 10 / 2
CUTS = ((1, 4), (5, 8), (9, 12), (13, 18), (19, 200))


def of_rows(turn, word, end):
    """[(the turn's number, the change within it, the change until the side's next turn or the game's end)], the first word"""
    first = np.flatnonzero(np.r_[True, np.diff(turn) != 0])
    last = np.r_[first[1:] - 1, len(turn) - 1]
    onward = np.r_[word[first[1:]], end]
    return turn[first], word[last] - word[first], onward - word[last], word[first[0]]


def result(path):
    """what the game was worth to side 1 (a decided game counts as the estimate it was ended with)"""
    from tools.decided_games import worth

    with gzip.open(path, "rt", encoding="utf-8") as f:
        game = json.load(f)
    return {1: 1.0, 2: -1.0}.get(game["winner"], 0.0) * float(worth(game))


def judged(folder):
    for p in sorted(Path(folder).glob("part_*.jsonl")):
        for line in open(p, encoding="utf-8"):
            g = json.loads(line)
            log = g["log"]
            if not log or g["winner"] not in (1, 2):
                continue
            turn, word = np.array([r[0] for r in log]), np.array([r[2] for r in log], float)
            gain = np.array([r[5] if len(r) > 3 else 0.0 for r in log])
            yield turn, word, 1.0 if g["winner"] == g["side_a"] else -1.0, gain


def plain(specs):
    for spec in specs:
        games, words = spec.split("=")
        f = dict(np.load(words))
        where = {p.name.removesuffix(SUFFIX): p for d in games.split(",") for p in Path(d).glob("*" + SUFFIX)}
        with ProcessPoolExecutor(3) as pool:
            results = list(pool.map(result, [where[str(n)] for n in f["names"]], chunksize=20))
        start = np.flatnonzero(np.r_[True, np.diff(f["game"]) != 0])
        for a, b in zip(start, np.r_[start[1:], len(f["game"])]):
            side, word = f["side"][a:b], f["critic"][a:b].astype(float)
            number = np.cumsum(np.r_[0, np.diff(side) != 0]) // 2 + 1  # two turns of a side each are one of the game's
            for s, sign in ((1, 1.0), (2, -1.0)):
                own = side == s
                if own.any():
                    yield number[own], sign * word[own], sign * results[f["game"][a]], np.zeros(own.sum())


def table(rows):
    """per game: for each stretch of turns the sums of the changes within turns, over the other side's turns, and of the gain promised; the first word, the result"""
    out = []
    for turn, word, z, gain in rows:
        t, inside, onward, first = of_rows(turn, word, z)
        line = []
        for lo, hi in CUTS:
            m, k = (t >= lo) & (t <= hi), (turn >= lo) & (turn <= hi)
            line += [inside[m].sum(), onward[m].sum(), gain[k].sum(), m.sum()]
        out.append([first, z, *line])
    return np.array(out, float)


def said(x):
    return f"{ELO * x.mean():+7.0f} ± {ELO * x.std() / len(x) ** 0.5:3.0f}"


def main():
    a = table(judged(sys.argv[1]))
    b = table(plain(sys.argv[2:])) if len(sys.argv) > 2 else None
    print(f"{len(a)} judged games: the first word {said(a[:, 0])}, the result {said(a[:, 1])}")
    if b is not None:
        print(f"{len(b)} sides of plain games: the first word {said(b[:, 0])}, the result {said(b[:, 1])}")
    print("| turns | promised | within the turns, judged | plain | over the other's turns, judged | plain | kept: judged less plain, both |")
    for i, (lo, hi) in enumerate(CUTS):
        x, y = a[:, 2 + 4 * i : 6 + 4 * i], b[:, 2 + 4 * i : 6 + 4 * i] if b is not None else None
        # a stretch that fewer games reach: the changes a turn, times the judged games' turns
        scale = x[:, 3].mean() / y[:, 3].mean() if y is not None else 1.0
        both = x[:, 0] + x[:, 1]
        other = scale * (y[:, 0] + y[:, 1])
        kept = ELO * (both.mean() - other.mean())
        error = ELO * (both.var() / len(both) + other.var() / len(other)) ** 0.5
        print(f"| {lo} to {hi if hi < 200 else 'the end'} | {said(x[:, 2])} | {said(x[:, 0])} | {said(scale * y[:, 0])} | {said(x[:, 1])} | {said(scale * y[:, 1])} | {kept:+.0f} ± {error:.0f} |")


if __name__ == "__main__":
    main()
