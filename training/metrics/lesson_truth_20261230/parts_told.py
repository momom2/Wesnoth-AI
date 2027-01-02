"""In which part of a decision a way promises something, and by whose later events (README, "Credit by part").

    python parts_told.py LAMBDA:STEPS CLIP MOVED.npz=GAMES_DIR[,GAMES_DIR]=WORDS.npz ...

MOVED.npz is `moved_parts.py`'s, of networks a tenth of a way ahead of START; only sides that START itself played count (their
logged chances tell). To first order the way promises, of each part of the move played, ten times the change of its chance
over that chance, times the lambda-return of the judge's word (`whose_later.py`), in Elo. Changes past CLIP along the whole way
are cut to it: less error, but then a part also seems to promise a little of what the word changes by whatever is chosen. KL:
half the changes' squares. The share is a part's of all the way promises. One sum a game-side. Run it from the repository's
root."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import whose_later as wl  # noqa: E402

PARTS = (  # a name, the kinds of move (0 attack, 1 walk, 2 recruit, 3 end), which of `own_loss.PARTS`
    ("a unit, a recruit, the end", (0, 1, 2, 3), 0), ("which unit", (0, 1), 1), ("attack or walk", (0, 1), 2), ("a walk's hex", (1,), 3),
    ("whom to attack, how", (0,), 3), ("what to recruit", (2,), 1), ("where to recruit", (2,), 3),
)  # fmt: skip
NEAR = [wl.OWN, wl.THIS_TURN, wl.LATER_TURNS, wl.ATTACKED, wl.NEAR_START]
ELO, AHEAD = 347.44, 0.1


def read(spec: str, lam: float, steps: int, clip: float) -> dict:
    """Of each way, by game-side and part: (what near events promise, what the others do, the KL)."""
    moved, folders, words = spec.split("=")
    f, s, z = wl.load(f"{folders}={words}"), np.load(moved), np.load(words)
    n, number = len(f["game"]), {str(name): i for i, name in enumerate(z["names"])}
    first = np.full(len(z["names"]), n)
    np.minimum.at(first, f["game"], np.arange(n))
    game = np.array([number.get(str(name), -1) for name in s["names"]])[s["game"]]
    row = np.where(game >= 0, first[game] + s["index"], n)
    told = row < n
    told[told] = (f["game"][row[told]] == game[told]) & (f["index"][row[told]] == s["index"][told])

    def laid(name: str) -> np.ndarray:
        out = np.full((n, 4), np.nan)
        out[row[told], s["place"][told]] = s[name][told]
        return out

    start = laid("START")
    key = f["game"].astype(int) * 2 + f["side"].astype(int) - 1
    off = (start.sum(1) - f["logp"]) ** 2
    seen = np.isfinite(off)
    own = np.bincount(key, seen)
    its = (own > 0) & (np.bincount(key, np.where(seen, off, 0)) < 0.01 * own)
    use, at, sides = np.isfinite(start[:, 0]) & its[key], np.cumsum(its)[key] - 1, int(its.sum())
    w = wl.returns_by_class(f, lam, steps) * ELO
    by = np.stack([w[:, NEAR].sum(1), np.delete(w, NEAR, 1).sum(1)])
    out = {}
    for name in s.files:
        if name in ("names", "game", "side", "index", "place", "START"):
            continue
        d, rows = np.clip(np.expm1(laid(name) - start) / AHEAD, -clip, clip), []
        for _, kinds, part in PARTS:
            m = use & np.isin(f["kind"], kinds)
            rows.append([np.bincount(at[m], x[m] * d[m, part], sides) for x in (*by, d[:, part] / 2)])
        out[name] = np.array(rows)
    return out


def main() -> None:
    lam, steps = sys.argv[1].split(":")
    got = [read(spec, float(lam), int(steps), float(sys.argv[2])) for spec in sys.argv[3:]]
    for name in got[0]:
        rows = np.concatenate([g[name] for g in got], 2)  # [parts, (near, others, KL), sides]
        gain = rows[:, :2].sum(1)
        whole, kl, sides = gain.sum(0), rows[:, 2].mean(1), rows.shape[2]
        said = lambda x: f"{x.mean():+6.1f} ± {x.std() / sides**0.5:4.1f}"  # noqa: E731
        print(f"{name}: {sides} sides, lambda {lam}, KL a side {kl.sum():.0f}, promised {said(whole)}")
        for i, (part, *_) in enumerate(PARTS):
            share = gain[i].mean() / whole.mean()
            error = (gain[i] - share * whole).std() / sides**0.5 / abs(whole.mean())
            print(f"  {part:27} KL {kl[i] / kl.sum():.2f}  {said(gain[i])}, share {share:+.2f} ± {error:.2f}"
                  f"  (near {said(rows[i, 0])}, others {said(rows[i, 1])})", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
