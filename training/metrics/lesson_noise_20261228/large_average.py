"""Both sides' logged estimates on the LARGER network's own self games: what the
plain average of the two does to the weight and to the gradient's noise along
four exact directions. No network is run. Prints only.

    python large_average.py <folder of games_self> [<folder> ...]

"own" is the side's logged estimate, "other" minus the other side's latest one
before the decision (the side's own before the other has decided), "average"
their mean. Errors: games drawn again (1,000 draws).
"""
import psutil

psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)

import gzip  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

SUFFIX = ".game.jsonl.gz"
LAMS = (1.0, 0.99, 0.98, 0.95, 0.9)
DIRS = ("end_turn", "attack", "recruit", "inverse temperature")
FORMS = ("own", "average", "other")


def weights(v, z):
    d = np.append(v[1:], z) - v
    L = np.array(LAMS)
    out, acc = np.empty((len(L), len(v))), np.zeros(len(L))
    for t in range(len(v) - 1, -1, -1):
        acc = d[t] + L * acc
        out[:, t] = acc
    return out


def main():
    T, S, Q, N, D, FITS, THIRD, JUMP = [], [], [], [], [], [], [], []
    players = set()
    for folder in sys.argv[1:]:
        for path in sorted(Path(folder).glob("*" + SUFFIX)):
            with gzip.open(path, "rt", encoding="utf-8") as f:
                rec = json.loads(f.readline())
            r = json.loads(path.with_name(path.name[: -len(SUFFIX)] + ".json").read_text(encoding="utf-8"))
            assert r["checkpoint_sha256_a"] == r["checkpoint_sha256_b"], path
            players.add(r["checkpoint_sha256_a"][:8])
            w = rec.get("winner")
            z1 = 1.0 if w == 1 else -1.0 if w == 2 else 0.0
            cols, latest = {1: [], 2: []}, {1: None, 2: None}
            for d in rec["decisions"]:
                s, v = d["side"], d["v"]
                o, kind = latest[3 - s], d["action"][1]
                cols[s].append((v, v if o is None else -o, (kind == 3) - d["p_end"], (kind == 0) - d["p_att"],
                                (kind == 2) - d["p_rec"], d["logp"] + d["H"]))
                latest[s] = v
            tot, sq, n = np.zeros((3, len(LAMS), 4)), np.zeros((3, len(LAMS))), 0
            diff, xx, third, jump = 0.0, np.zeros((3, 4)), np.zeros((3, 4)), np.zeros(3)
            for s, z in ((1, z1), (2, -z1)):
                a = np.array(cols[s], float)
                if not len(a):
                    continue
                assert np.isfinite(a).all(), path
                n += len(a)
                diff += float(((a[:, 0] - a[:, 1]) ** 2).sum())
                X = np.stack([a[:, 0], a[:, 1], np.ones(len(a))], 1)
                xx[:, :3] += X.T @ X
                xx[:, 3] += X.T @ np.full(len(a), z)
                part = np.arange(len(a)) * 3 // len(a)
                for i, b in enumerate((a[:, 0], (a[:, 0] + a[:, 1]) / 2, a[:, 1])):
                    W = weights(b, z)
                    tot[i] += W @ a[:, 2:]
                    sq[i] += (W**2).sum(1)
                    jump[i] += (np.abs(np.diff(b)) > 0.3).sum()
                    third[i] += [((z - b) ** 2)[part == k].sum() for k in range(3)] + [0]
                third[:, 3] = 0
                THIRD.append((np.bincount(part, minlength=3)))
            T.append(third[:, :3])
            S.append(tot / 2)
            Q.append(sq)
            N.append(n)
            D.append(diff)
            FITS.append(xx)
            JUMP.append(jump)
    S, Q, N, D, FITS, T, JUMP = map(np.array, (S, Q, N, D, FITS, T, JUMP))
    G = len(N)
    per_third = np.array(THIRD).sum(0)
    rng = np.random.default_rng(0)
    draws = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(1000)]).astype(float)
    one = np.ones((1, G))

    def boot(fn):
        x = fn(one)[0]
        return x, fn(draws).std(0, ddof=1)

    print(f"{G} games, {int(N.sum())} decisions, players {sorted(players)}")
    print("\nE[(z - b)^2] (lambda 1) and the weight's mean square under it")
    for row, lam in enumerate(LAMS):
        line = []
        for i, name in enumerate(FORMS):
            m, e = boot(lambda c: (c @ Q[:, i, row]) / (c @ N))
            line.append(f"{name} {m:.4f} +- {e:.4f}")
        for i in (1, 2):
            m, e = boot(lambda c: (c @ Q[:, i, row]) / (c @ Q[:, 0, row]))
            line.append(f"{FORMS[i]}/own {m:.3f} +- {e:.3f}")
        print(f"  lambda {lam}: " + "   ".join(line))
    m, e = boot(lambda c: (c @ D) / (c @ N))
    print(f"  the two estimates' mean squared difference {m:.4f} +- {e:.4f}")
    print("  moves by more than 0.3 from a decision to the next: "
          + ", ".join(f"{name} {JUMP[:, i].sum() / N.sum():.3f}" for i, name in enumerate(FORMS)))
    for k in range(3):
        print(f"  third {k + 1} of a side's decisions: "
              + "  ".join(f"{name} {T[:, i, k].sum() / per_third[k]:.4f}" for i, name in enumerate(FORMS)))
    # Fitted, each half of the games read with the other half's coefficients.
    half = np.arange(G) % 2
    for cols, name in (((0, 2), "own, fitted"), ((0, 1, 2), "own and other, fitted")):
        k = list(cols)
        num = np.zeros(G)
        coef = []
        for h in (0, 1):
            A = FITS[half != h].sum(0)
            c = np.linalg.solve(A[np.ix_(k, k)], A[k, 3])
            coef.append(np.round(c, 3).tolist())
            for g in np.where(half == h)[0]:
                x = FITS[g]
                num[g] = N[g] - 2 * c @ x[k, 3] + c @ x[np.ix_(k, k)] @ c
        m, e = boot(lambda q: (q @ num) / (q @ N))
        d, de = boot(lambda q: (q @ (Q[:, 0, 0] - num)) / (q @ N))
        print(f"  {name}: {m:.4f} +- {e:.4f}, under own by {d:.4f} +- {de:.4f}; coefficients {coef}")

    print("\nalong four directions: the derivative a game-side, and the noise of the average against own's")
    for j, name in enumerate(DIRS):
        for row, lam in enumerate(LAMS):
            def var(c, i):
                x = S[:, i, row, j]
                k = c.sum(1)
                return (c @ x**2) / k - ((c @ x) / k) ** 2
            r, re = boot(lambda c: var(c, 1) / var(c, 0))
            mean = [S[:, i, row, j].mean() for i in range(2)]
            se = [S[:, i, row, j].std(ddof=1) / G**0.5 for i in range(2)]
            d = S[:, 1, row, j] - S[:, 0, row, j]
            print(f"  {name:20s} lambda {lam}: own {mean[0]:+.3f} +- {se[0]:.3f}   average {mean[1]:+.3f} +- {se[1]:.3f}"
                  f"   difference {d.mean():+.3f} +- {d.std(ddof=1) / G**0.5:.3f}   noise x{r:.3f} +- {re:.3f}")


main()
