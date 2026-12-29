"""By what kind of event a decision's credit comes to it: what the changes of the win estimate over fights, over other
decisions and over the ends of turns, of either side, keep of the lesson, and their noise (README.md, "Fourth").

    python credit_by_event.py games GAMES_DIR FIRST LAST OUT.npz      on the games a critic has read (read_critic.py games)
    python credit_by_event.py read OUT.npz REFERENCE.npz              the table (REFERENCE: lesson_slopes.py reference)

The estimate is the lesson's own, the mean of the critic's and of both sides', here at every decision of either side. Slopes,
"keeps", the wrong part and the noise are lesson_slopes.py's.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lesson_slopes import FROM, directions, spans  # noqa: E402

LAMBDAS = (0.85, 0.9, 0.93, 0.95, 0.97, 0.99, 1.0)
EVENTS = ("own fight", "own move or recruit", "own end of turn", "enemy fight", "enemy move or recruit", "enemy end of turn")
E = len(EVENTS)


def later(x: np.ndarray, lam: float) -> np.ndarray:
    """At each decision, the changes from the next one on, each counting lam times the one before it."""
    out, a = np.empty_like(x), np.zeros(x.shape[1])
    for t in range(len(x) - 1, -1, -1):
        out[t] = a
        a = x[t] + lam * a
    return out * lam


def changes(v: np.ndarray, kind: np.ndarray, side: np.ndarray, result: float, s: int) -> tuple:
    """(side s's decisions, [decisions, events]: the change of v from each of them to the next one, by what it came over).
    v and result: side 1's chances."""
    n, at = len(v), np.flatnonzero(side == s)
    event = np.where(kind == 0, 0, np.where(kind == 3, 2, 1)) + np.where(side == s, 0, 3)
    total = np.zeros((n + 1, E))
    np.add.at(total, (np.arange(n) + 1, event), (np.append(v[1:], result) - v) * (1 if s == 1 else -1))
    total = total.cumsum(0)
    return at, total[np.append(at[1:], n)] - total[at]


def of_span(args):
    import psutil
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    folder, first, last, a = args
    feats, names = directions()
    slopes, fisher, noise, n = [], 0, np.zeros((len(LAMBDAS), 2 * E, 2 * E)), 0
    for a0, b0, d in spans(a, a):
        X, T = feats(d)[0], d["s_T"]
        off = np.concatenate([[0], np.cumsum(T)])
        for r in range(max(a0, first), min(b0, last) + 1):
            with np.load(folder / f"round_{r:04d}_games_self.npz") as z:
                c = {k: z[k] for k in z.files}
            told, by = {}, {}
            for ix in np.split(np.arange(len(c["game"])), np.flatnonzero(np.diff(c["game"])) + 1):
                for s in (1, 2):
                    at = ix[c["side"][ix] == s]
                    if len(at):
                        told.setdefault(len(at), []).append((at, ix))
            for i in np.flatnonzero((d["s_round"] == r) & ~d["s_past"]):       # the same side in the logs: the same log probabilities
                lp = d["logp"][off[i]:off[i + 1]].astype(np.float32)
                far, k = min((float(np.abs(lp - c["logp"][at]).max()), k) for k, (at, _) in enumerate(told[int(T[i])]))
                assert far < 0.02
                at, ix = told[int(T[i])][k]
                by.setdefault(ix[0], []).append((i, at, ix))
            for two in by.values():
                if len(two) != 2:
                    continue
                ix, kind = two[0][2], np.zeros(len(two[0][2]), int)
                for i, at, _ in two:
                    kind[at - ix[0]] = d["kind"][off[i]:off[i + 1]]
                side = c["side"][ix]
                v = (c["critic"][ix].astype(np.float64) + c["both"][ix]) / 2 * np.where(side == 1, 1, -1)
                row = np.zeros((len(LAMBDAS), 2 * E, len(names)))
                for i, at, _ in two:
                    s = int(side[at[0] - ix[0]])
                    own, x = changes(v, kind, side, float(c["z"][at[0]]) * (1 if s == 1 else -1), s)
                    assert (own + ix[0] == at).all()
                    f = X[off[i]:off[i + 1]].astype(np.float64)
                    q = (1 - np.exp(np.minimum(c["logp"][at].astype(np.float64), 0))) ** 2
                    for j, lam in enumerate(LAMBDAS):
                        p = np.concatenate([x, later(x, lam)], 1)
                        row[j] += p.T @ f
                        noise[j] += (p * q[:, None]).T @ p
                    fisher, n = fisher + f.T @ f, n + len(at)
                slopes.append(row)
    return np.stack(slopes), fisher, noise, n, names


def games(folder: str, first: str, last: str, out: str) -> None:
    first, last = int(first), int(last)
    jobs = [(Path(folder), first, last, max(a, first)) for a, b, _ in spans(first, last)]
    with ProcessPoolExecutor(2) as pool:
        got = list(pool.map(of_span, jobs))
    n = sum(g[3] for g in got)
    np.savez(out, G=np.concatenate([g[0] for g in got]), F=sum(g[1] for g in got) / n, M=sum(g[2] for g in got) / n, names=np.array(got[0][4]))


def read(new: str, against: str) -> None:
    N, R = np.load(new), np.load(against)
    G, M, F = N["G"], N["M"], N["F"]
    here = R["R"] >= FROM
    old, old_c, c = R["G"][here], R["c"][here].astype(float), np.full(len(G), 2.0)
    inverse = np.linalg.inv(F + 1e-6 * np.trace(F) / len(F) * np.eye(len(F)))
    blocks = np.arange(len(c)) * 48 // len(c)

    def square(g, c):
        mean = g.sum(0) / c.sum()
        rest = g - c[:, None] * mean
        return mean @ inverse @ mean - ((rest @ inverse) * rest).sum() / c.sum() ** 2

    size = square(old, old_c)
    u = inverse @ (old.sum(0) / old_c.sum()) / size
    whole = np.ones(2 * E)
    unit = whole @ M[LAMBDAS.index(0.9)] @ whole
    for j, lam in enumerate(LAMBDAS):
        kept, folds = G[:, j].sum(0) / c.sum() @ u, np.stack([G[blocks != b, j].sum(0) / c[blocks != b].sum() @ u for b in range(48)])
        for less in (0.0, 0.5, 0.75, 1.0):
            w = whole.copy()
            w[[3, E, E + 3]] -= less                                        # the enemy's fights before the next decision, and all later ones
            f, g = folds @ w, np.einsum("gcd,c->gd", G[:, j], w)
            part = np.array([square(g[blocks != b], c[blocks != b]) / size / f[b] ** 2 for b in range(48)])
            err = [np.sqrt(47 / 48 * ((x - x.mean()) ** 2).sum()) for x in (f, part)]
            print(f"lam {lam:4.2f}, later fights less {less:4.2f}: keeps {kept @ w:.2f} ± {err[0]:.2f}, wrong part "
                  f"{100 * (square(g, c) / size / (kept @ w) ** 2 - 1):4.0f} ± {100 * err[1]:.0f}%, noise {w @ M[j] @ w / unit:.2f} of today's (0.90)")
        if lam == 0.9:
            for i in range(2 * E):
                err = np.sqrt(47 / 48 * ((folds[:, i] - folds[:, i].mean()) ** 2).sum())
                print(f"    {EVENTS[i % E]:22s} {'later' if i >= E else 'before the next decision':24s} keeps {kept[i]:+.2f} ± {err:.2f}, "
                      f"its noise alone {M[j, i, i] / unit:.3f}")


if __name__ == "__main__":
    t0 = time.time()
    {"games": games, "read": read}[sys.argv[1]](*sys.argv[2:])
    print(f"{time.time() - t0:.0f} s")
