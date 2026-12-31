"""Of a judge's words only the parts that came true (README, "How true each part of a word is"): which walk of its unit, and which
recruit.

    python own_words.py OUT.npz GAMES[,GAMES]=JUDGE.npz

OUT.npz is the same file, but each move played or drawn beside it has the judge's estimate before the decision plus how far its
word is above the mean of the draws of its like: the walks of the same unit, or the recruits. Fights and ends of a turn have the
estimate itself. So a pass over it (tools/pg_game_pass.py --lam 0) learns where a unit goes and what is recruited, and nothing of
which unit acts now or when a side stops: what the draws of one unit share cancels out of its gradient.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import completed  # noqa: E402


def main() -> None:
    out, spec = sys.argv[1:]
    f, played, drawn, _, _ = completed.read(spec)
    cell, times, word, _, _, kind, sign, _ = completed.numbers(f, played, drawn)
    actor, count = np.concatenate([played[:, 0], drawn[:, 1]]), len(played)
    unit = np.where(kind == completed.WALK, actor, 4000 + kind)
    _, like = np.unique(cell.astype(np.int64) * 8192 + unit, return_inverse=True)
    own = word - (np.bincount(like, times * word) / np.bincount(like, times))[like]
    own[(kind != completed.WALK) & (kind != completed.RECRUIT)] = 0.0
    said = (f["critic"].astype(float)[cell] + own * sign[cell]).astype(np.float32)
    f["after"], f["beside"] = said[:count], said[count:]
    np.savez(out, **f)
    for name, k in (("walks", completed.WALK), ("recruits", completed.RECRUIT)):
        on = kind == k
        print(f"{name}: {np.average(own[on] != 0, weights=times[on]):.2f} of the draws have another of their like beside them; "
              f"rms of their words {1000 * np.sqrt(np.average(own[on] ** 2, weights=times[on])):.1f} thousandths")
    print("written:", out, len(f["names"]), "games")


if __name__ == "__main__":
    main()
