"""What is left of a self-play lesson when games end once they are decided: its slopes along the survey's 30 directions
(../critic_20261228/lesson_slopes.py), its noise and its decisions, by the threshold.

    python lesson.py GAMES_DIR REFERENCE.npz        the games of rounds 1001 to 1040 as the critic read them
                                                    (read_critic.py games), and lesson_slopes.py's reference

A game stops before the first decision at which the mean of both sides' estimates passes the threshold, and the
estimator's own value there stands for the result. "Pace squared a decision": kept squared over noise and over decisions.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "critic_20261228"))
import lesson_slopes as ls  # noqa: E402

WHOLE = 9.0
STOPS = (WHOLE, 0.98, 0.95, 0.9, 0.85, 0.8, 0.7)
LESSONS = (("both", 0.95), ("mean", 0.9))                   # the running test's, and the one with the critic
SETS = (("all 30 directions", ("end", "att", "rec", "cls", "in")), ("a sharper law (12)", ("cls", "in")))


def sides_of(folder, first, last, feats):
    """Per game its sides: (what the 30 directions read, the critic's row numbers), and the round's arrays."""
    for a, b, d in ls.spans(first, last):
        X, T = feats(d)[0], d["s_T"]
        off = np.concatenate([[0], np.cumsum(T)])
        for r in range(max(a, first), min(b, last) + 1):
            with np.load(folder / f"round_{r:04d}_games_self.npz") as z:
                c = {k: z[k] for k in z.files}
            told, by = {}, {}
            for ix in np.split(np.arange(len(c["game"])), np.flatnonzero(np.diff(c["game"])) + 1):
                for s in (1, 2):
                    at = ix[c["side"][ix] == s]
                    if len(at):
                        told.setdefault(len(at), []).append((ix[0], at))
            for i in np.flatnonzero((d["s_round"] == r) & ~d["s_past"]):
                lp = d["logp"][off[i]:off[i + 1]].astype(np.float32)
                far, g, at = min(((float(np.abs(lp - c["logp"][at]).max()), g, at) for g, at in told[int(T[i])]), key=lambda x: x[0])
                assert far < 0.02
                by.setdefault(g, []).append((X[off[i]:off[i + 1]].astype(np.float64), at))
            for two in by.values():
                yield two, c


def main(folder, against):
    feats, names = ls.directions()
    ways = [(e, lam, t) for e, lam in LESSONS for t in STOPS]
    slopes, noise, cost, fisher, sides = [], [], [], 0, 0
    for two, c in sides_of(folder, 1001, 1040, feats):
        row, no, co = np.zeros((len(ways), len(names))), np.zeros(len(ways)), np.zeros(len(ways))
        order = np.sort(np.concatenate([at for _, at in two]))
        both, at_all = c["both"].astype(np.float64), {"both": c["both"].astype(np.float64)}
        at_all["mean"] = (both + c["critic"]) / 2
        hit = {t: np.flatnonzero(np.abs(both[order]) > t) for t in STOPS}
        for x, at in two:
            q, side = (1 - np.exp(np.minimum(c["logp"][at].astype(np.float64), 0))) ** 2, c["side"][at[0]]
            for w, (e, lam, t) in enumerate(ways):
                m, end = len(at), float(c["z"][at[0]])
                if len(hit[t]):
                    k = order[hit[t][0]]
                    m, end = int(np.searchsorted(at, k)), float(at_all[e][k]) * (1 if c["side"][k] == side else -1)
                if m:
                    weight = ls.credit(at_all[e][at][:m], end, lam)
                    row[w] += weight @ x[:m]
                    no[w] += (weight * weight * q[:m]).sum()
                co[w] += m
            fisher, sides = fisher + x.T @ x, sides + 1
        slopes.append(row)
        noise.append(no)
        cost.append(co)
    G, N, C = np.stack(slopes), np.stack(noise), np.stack(cost)
    with np.load(against) as z:
        here = z["R"] >= ls.FROM
        old, old_c = z["G"][here], z["c"][here].astype(float)
    blocks = np.arange(len(G)) * 48 // len(G)
    for label, kinds in SETS:
        keep = [i for i, x in enumerate(names) if x.split(".")[0] in kinds]
        F = fisher[np.ix_(keep, keep)] / sides
        inv, ref = np.linalg.inv(F + 1e-6 * np.trace(F) / len(keep) * np.eye(len(keep))), old[:, keep]
        mean = ref.sum(0) / old_c.sum()
        rest = ref - old_c[:, None] * mean
        size = mean @ inv @ mean - ((rest @ inv) * rest).sum() / old_c.sum() ** 2
        proj = G[:, :, keep] @ inv @ mean / size

        def value(some):
            k, n, co = proj[some].sum(0) / (2 * some.sum()), N[some].sum(0), C[some].sum(0)
            return k, n, co, k ** 2 / n / co

        def error(x):
            return np.sqrt(47 / 48 * ((x - x.mean()) ** 2).sum())
        k, n, co, pace = value(np.ones(len(G), bool))
        out = [value(blocks != b) for b in range(48)]
        print(label)
        for i, (e, lam, t) in enumerate(ways):
            whole = ways.index((e, lam, WHOLE))
            kept, paces = (np.array([o[j][i] / o[j][whole] for o in out]) for j in (0, 3))
            print(f"  {e} {lam}, threshold {t:4.2f}: decisions {co[i] / co[whole]:.3f}, kept {k[i] / k[whole]:.3f} ± {error(kept):.3f}, "
                  f"noise {n[i] / n[whole]:.3f}, pace squared a decision {pace[i] / pace[whole]:.2f} ± {error(paces):.2f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
