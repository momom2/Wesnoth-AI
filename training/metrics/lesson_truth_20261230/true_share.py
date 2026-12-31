"""How much of what a judge says of a single move is true, by the results of the games.

    python true_share.py ROUND_FOLDER [JUDGE_FILE.npz ...]

ROUND_FOLDER is a round that was played with moves drawn beside those made (`--beside`), and a JUDGE_FILE a critic's word on its
games (tools/critic.py; by default the round's own, critic/games.npz), its words on the board that the turn ends on with each move.

Given the board, the move played is one draw from the player's law like those beside it. So on average (the game's result, less what
the judge said before the move) times (its word on the move played, less its mean word on the others) is how the moves' true worth and
the judge's go together over that law, and the judge's word on the moves drawn varies by its own spread. The first over the second is
the slope of the truth on the judge's word: 1 where a move is worth what the judge says, 0 where its word means nothing. `gain` is
that sum's square over the judge's spread: what the judge's word is worth to a lesson, up to a factor that is the same for every judge
of the same games. Errors are over games."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from tools.critic import beside_in, estimates_in  # noqa: E402  (the repository's root first)
from tools.decided_games import worth  # noqa: E402
from tools.pg_positions import read_record  # noqa: E402

ATTACK = 0


def drawn(path: Path):
    """(the game's name, its result for side 1, each decision's side, those with moves beside: its place, how often each was drawn,
    whether one of its moves is a fight)"""
    rec = read_record(path)
    result = {1: 1.0, 2: -1.0}.get(rec["winner"], 0.0) * worth(rec)
    sides = np.array([d["side"] for d in rec["decisions"]])
    held = [(i, [b[4] for b in d["beside"]], d["action"][1] == ATTACK or any(b[1] == ATTACK for b in d["beside"]))
            for i, d in enumerate(rec["decisions"]) if d.get("beside")]
    return path.name.split(".")[0], result, sides, held


def rows(games, judge: Path) -> np.ndarray:
    """[decisions with a choice, (game, result less the judge's word before, its word on the move played less the others' mean, its
    spread, whether a fight was drawn, its word before)], all as the mover sees them"""
    before_after, beside, out = estimates_in(judge), beside_in(judge), []
    for g, (name, result, sides, held) in enumerate(games):
        if name not in before_after:
            continue
        (before, _), (at, said, after) = before_after[name], beside[name]
        k = 0
        for i, times, fight in held:
            n, q = np.array(times, dtype=float), said[k:k + len(times)].astype(float)
            assert (at[k:k + len(times)] == i).all(), (name, i)
            k += len(times)
            m, sign = n.sum(), 1.0 if sides[i] == 1 else -1.0
            mean = (after[i] + (n * q).sum()) / (1 + m)
            spread = ((after[i] - mean) ** 2 + (n * (q - mean) ** 2).sum()) / m
            out.append((g, sign * (result - before[i]), sign * (after[i] - (n * q).sum() / m), spread, fight, sign * before[i]))
    return np.array(out)


def said_true(r: np.ndarray, games: int, of: np.ndarray, name: str) -> None:
    per_game = np.bincount(r[:, 0].astype(int), r[:, 1] * r[:, 2] * of, minlength=games)
    total, error, spread = per_game.sum(), per_game.std() * games ** 0.5, (r[:, 3] * of).sum()
    print(f"  {name:34s} {of.sum():8.0f} decisions, spread {(spread / max(1, of.sum())) ** 0.5:.4f} rms, true share {total / spread:+.3f} +- {error / spread:.3f}, "
          f"gain {total ** 2 / spread / games * 1e3:.3f}", flush=True)


def main() -> None:
    folder, judges = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]] or [Path(sys.argv[1]) / "critic/games.npz"]
    paths = sorted(p for s in ("games_self", "games_past") for p in (folder / s).glob("*.game.jsonl.gz"))
    with ProcessPoolExecutor(3) as pool:
        games = list(pool.map(drawn, paths, chunksize=16))
    for judge in judges:
        r = rows(games, judge)
        print(f"{judge}: {len(games)} games")
        said_true(r, len(games), np.ones(len(r)), "all")
        said_true(r, len(games), r[:, 4] == 0, "no fight among the moves drawn")
        said_true(r, len(games), r[:, 4] == 1, "a fight among them")
        for lo, hi in ((0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.01)):
            said_true(r, len(games), (abs(r[:, 5]) >= lo) & (abs(r[:, 5]) < hi), f"the judge's word before {lo} to {hi}")


if __name__ == "__main__":
    main()
