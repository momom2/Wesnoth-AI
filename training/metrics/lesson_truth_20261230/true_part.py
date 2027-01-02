"""How far the policy's returns should look: their true part, their noise, and what a word changes by at a move (README, "How far the
returns should look").

    python true_part.py ways RUNS FOLDER [FOLDER ...]
    python true_part.py noise ROUND_FOLDER [ROUND_FOLDER ...]
    python true_part.py drift GAMES_DIR=WORDS.npz

The returns w = sum lambda^k x (the change of the judge's word k decisions later), in the pass's own form. `ways` reads what they
promise along the directions whose worth matches have told (`known_ways.WAYS`; a FOLDER holds one judge's words on those games), and the
true part, sum of promise times truth over the truths' squares, its error over the games and the matches. The six directions came from
lessons that followed the judge's word at once, so short returns look better along them than elsewhere. `noise` reads the returns' mean
square on a line's own rounds. `drift` splits the change of the word at a move on games with free draws: the choice among the draws, and
the draws' mean less the word before the move, which a perfect judge would not have; no fights, whose dice are in the words."""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import completed  # noqa: E402
import known_ways  # noqa: E402

LAMBDAS = (0.0, 0.2, 0.35, 0.5, 0.6, 0.7, 0.8, 0.87, 0.92, 0.95, 0.98)
DRAWS = 400


def returns(change, game, lam):
    """of each decision the later changes of its game, each one counting for `lam` times the one before it"""
    out, cuts = np.empty(len(change)), np.r_[0, np.flatnonzero(np.diff(game)) + 1, len(change)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        out[a:b] = lfilter([1.0], [1.0, -lam], change[a:b][::-1])[::-1]
    return out


def promise(runs, games, words, way):
    """[lambdas, games]: what the returns promise along a direction, in Elo a root nat"""
    f, played, drawn, stop, _ = completed.read(",".join(str(runs / g) for g in games.split(",")) + f"={words}")
    cell, times, _, _, _, _, sign, total = completed.numbers(f, played, drawn)
    along, have = known_ways.slopes(f, played, drawn, way)
    mean = np.bincount(cell, times * along, len(played)) / total
    use = (total > 1) & have & np.append(np.diff(f["game"]) == 0, False)
    unit = known_ways.ELO / np.sqrt(float(way["kl"])) / 2
    change = f["after"].astype(float) - f["critic"].astype(float)
    by = np.where(use, sign * (along[:len(played)] - mean) * total * unit / np.maximum(total - 1, 1), 0.0)
    of_game = np.unique(f["game"][have])
    return np.array([np.bincount(f["game"], returns(change, f["game"], lam) * by, len(f["names"]))[of_game] for lam in LAMBDAS])


def ways(args):
    runs, rng = Path(args[0]), np.random.default_rng(0)
    truth, error = (np.array([way[i] for way in known_ways.WAYS], float) for i in (1, 2))
    for folder in map(Path, args[1:]):
        told = []
        for _, _, _, games, file, slopes in known_ways.WAYS:
            with np.load(runs / slopes) as f:
                told.append(promise(runs, games, folder / f"{file}.npz", {k: f[k] for k in f.files}))
        mean, again = np.array([x.mean(1) for x in told]), []
        for _ in range(DRAWS):
            p = np.array([x[:, rng.integers(0, x.shape[1], x.shape[1])].mean(1) for x in told])
            t = truth + error * rng.normal(size=len(truth))
            again.append(p.T @ t / (t @ t))
        part, err = mean.T @ truth / (truth @ truth), np.std(again, 0)
        print(f"{folder.name}; the truths: " + " ".join(f"{t:+.0f}" for t in truth))
        for i, lam in enumerate(LAMBDAS):
            print(f"  lambda {lam:4}: promises " + " ".join(f"{p:+.0f}" for p in mean[:, i]) + f"; true part {part[i]:.2f} ± {err[i]:.2f}")


def noise(args):
    change, game, count = [], [], 0
    for folder in map(Path, args):
        with np.load(folder / "critic/games.npz") as f:
            change.append((f["after"] - f["critic"]).astype(float))
            game.append(f["game"] + count)
            count += len(f["names"])
    change, game = np.concatenate(change), np.concatenate(game)
    print(f"{len(change)} decisions of {count} games: the returns' mean square")
    for lam in LAMBDAS:
        print(f"  lambda {lam:4}: {np.mean(returns(change, game, lam) ** 2):.5f}")


def drift(args):
    f, played, drawn, _, _ = completed.read(args[0])
    sign, n, cell = np.where(f["side"] == 1, 1.0, -1.0), len(played), drawn[:, 0]
    read = np.isfinite(f["beside"]) * drawn[:, 5].astype(float)
    word = np.nan_to_num(f["beside"]).astype(float) * sign[cell]
    many = np.bincount(cell, read, n)
    mean = np.bincount(cell, read * word, n) / np.maximum(many, 1)
    spread = (np.bincount(cell, read * word ** 2, n) / np.maximum(many, 1) - mean ** 2) * many / np.maximum(many - 1, 1)
    before, after = f["critic"].astype(float) * sign, f["after"].astype(float) * sign
    fights = np.bincount(cell, read * (drawn[:, 2] == 0), n)
    use = (many >= 6) & (fights == 0) & (played[:, 1] != 0) & np.append(np.diff(f["game"]) == 0, False)
    off = (mean - before)[use]
    print(f"{use.sum()} of {n} decisions: the change's mean square {np.mean((after - before)[use] ** 2):.6f}, the choice's spread "
          f"{np.mean(spread[use]):.6f}, the drift's square {np.mean(off ** 2 - spread[use] / many[use]):.6f}")


if __name__ == "__main__":
    {"ways": ways, "noise": noise, "drift": drift}[sys.argv[1]](sys.argv[2:])
