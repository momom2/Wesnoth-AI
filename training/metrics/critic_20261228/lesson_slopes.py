"""What each way of weighing self-play's decisions finds along 30 readable directions of the policy, and its noise
(../speed_survey_20261228/algorithm.md, 3.7: offsets on a kind of action, or a sharper law, by phase, estimate and place
in the turn). The estimates compared (`estimate`): the mean of both sides' logged ones ("both"), a critic's, the mean of
the two, and the critic read at each turn's first decision only.

    python lesson_slopes.py reference FIRST LAST OUT.npz         the directions' slopes from the players' own estimates alone,
                                                                 over many rounds: what the others are held against
    python lesson_slopes.py games GAMES_DIR FIRST LAST OUT.npz   the slopes of every way, on the games a critic has read
                                                                 (read_critic.py games)
    python lesson_slopes.py read GAMES.npz REFERENCE.npz         the table

A way's "kept" is its slopes' product with the reference's over the reference's own square, in the metric of the policy's
law; the two come from other games, so the product carries no noise. "Its square" less the square of what it keeps is what
it pushes wrongly (and the noise of this reading). The logs of all rounds and the survey's own programs lie in SURVEY.
"""
import sys
import time
from pathlib import Path

import numpy as np

SURVEY = Path("C:/Users/momom2/wesnoth_runs/surveys_20261228")
LAMBDAS = (0.0, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97)
ESTIMATES = ("both", "mean", "critic", "critic at starts", "mean at starts")
TODAY, REFERENCE, FROM = "both 0.95", "d0.99+o.5", 625                          # the test's lesson; the reference's; its first round


def directions():
    """The survey's directions: the function that scores each logged decision along them, and their names."""
    of = {"np": np}
    text = (SURVEY / "slopes.py").read_text(encoding="utf-8")
    exec(text[text.index("BASE = ["):text.index("def weights(")], of)
    return of["feats"], of["NAMES"]


def spans(first: int, last: int):
    """The logs' files that hold rounds `first` to `last`: (first round, last round, arrays)."""
    for p in sorted((SURVEY / "logs").glob("r_*.npz")):
        a, b = int(p.stem[2:6]), int(p.stem[7:11])
        if b >= first and a <= last:
            with np.load(p) as z:
                yield a, b, {k: z[k] for k in z.files}


def estimate(name: str, critic: np.ndarray, both: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """At each of a side's decisions. "At starts": the critic's part is what it said at the turn's first decision, and the
    changes within the turn are the players'."""
    first = np.concatenate([[True], turn[1:] != turn[:-1]])
    if name.endswith("at starts"):
        critic = (critic - both)[np.flatnonzero(first)[np.cumsum(first) - 1]] + both
    return both if name == "both" else critic if name.startswith("critic") else (critic + both) / 2


def credit(e: np.ndarray, z: float, lam: float) -> np.ndarray:
    dv, out, a = np.append(e[1:], z) - e, np.empty(len(e)), 0.0
    for t in range(len(e) - 1, -1, -1):
        a = dv[t] + lam * a
        out[t] = a
    return out


def reference(first: int, last: int, out: str) -> None:
    feats, names = directions()
    text, of = (SURVEY / "slopes3.py").read_text(encoding="utf-8"), {"np": np}
    exec(text[text.index("def est("):text.index("G, GN, R, F, Fr, W2, U2 = ")], of)
    slopes, sides, rounds = [], [], []
    for a, _, d in spans(first, last):
        X, T, n, M = feats(d)[0], d["s_T"], len(d["s_T"]), int(d["s_T"].max())
        mask = np.arange(M)[None] < T[:, None]
        V, turn, partner, by = np.zeros((n, M), np.float32), np.zeros((n, M), np.int32), np.full(n, -1), {}
        V[mask], turn[mask] = d["v"], d["turn"]
        for i in np.flatnonzero(~d["s_past"]):
            by.setdefault(int(d["s_game"][i]), []).append(i)
        for two in by.values():
            if len(two) == 2:
                partner[two[0]], partner[two[1]] = two[1], two[0]
        latest, (rr, cc) = np.full((n, int(turn.max()) + 1), np.nan, np.float32), np.where(mask)
        latest[rr, turn[rr, cc]] = V[rr, cc]                       # a turn's last estimate; the other side's before my turn:
        look, ok, there = turn - (d["s_side"] == 1)[:, None], partner >= 0, np.full((n, M), np.nan, np.float32)
        there[ok] = -np.where(look >= 0, latest[np.maximum(partner, 0)[:, None], np.maximum(look, 0)], np.nan)[ok]
        of["Z"] = d["s_z"].astype(np.float32)
        w = of["est"](REFERENCE, V, mask, T, turn, there)[ok[:, None] & mask].astype(np.float64)
        starts = np.concatenate([[0], np.cumsum(T[ok])])[:-1]
        s = np.add.reduceat(w[:, None] * X[np.repeat(ok, T)], starts, axis=0)
        games, at = np.unique(d["s_game"][ok], return_inverse=True)
        g = np.zeros((len(games), len(names)))
        np.add.at(g, at, s)
        slopes.append(g)
        sides.append(np.bincount(at))
        rounds.append(np.full(len(games), a))
    np.savez(out, G=np.concatenate(slopes), c=np.concatenate(sides), R=np.concatenate(rounds), names=np.array(names))


def games(folder: Path, first: int, last: int, out: str) -> None:
    feats, names = directions()
    ways = [(a, lam) for a in ESTIMATES for lam in LAMBDAS]
    slopes, sides, fisher, noise, n, wrong = [], [], 0, 0, 0, np.zeros(len(ESTIMATES))
    real, size = np.zeros((len(ESTIMATES), 5)), np.zeros((len(ESTIMATES), 5))
    for a, b, d in spans(first, last):
        X, T = feats(d)[0], d["s_T"]
        off = np.concatenate([[0], np.cumsum(T)])
        for r in range(max(a, first), min(b, last) + 1):
            with np.load(folder / f"round_{r:04d}_games_self.npz") as z:
                c = {k: z[k] for k in z.files}
            told = {}                                              # the critic's game-sides, by their number of decisions
            for ix in np.split(np.arange(len(c["game"])), np.flatnonzero(np.diff(c["game"])) + 1):
                for s in (1, 2):
                    at = ix[c["side"][ix] == s]
                    if len(at):
                        told.setdefault(len(at), []).append((ix[0], at))
            by = {}
            for i in np.flatnonzero((d["s_round"] == r) & ~d["s_past"]):       # the same side in the logs: the same log probabilities
                lp = d["logp"][off[i]:off[i + 1]].astype(np.float32)
                far, g, at = min(((float(np.abs(lp - c["logp"][at]).max()), g, at) for g, at in told[int(T[i])]), key=lambda x: x[0])
                assert far < 0.02
                by.setdefault(g, []).append((i, at))
            for two in by.values():
                row = np.zeros((len(ways), len(names)))
                for i, at in two:
                    x, kind = X[off[i]:off[i + 1]].astype(np.float64), d["kind"][off[i]:off[i + 1]]
                    q, result = (1 - np.exp(np.minimum(c["logp"][at].astype(np.float64), 0))) ** 2, float(c["z"][at[0]])
                    for m, name in enumerate(ESTIMATES):
                        e = estimate(name, c["critic"][at].astype(np.float64), c["both"][at].astype(np.float64), c["turn"][at])
                        dv = np.append(e[1:], result) - e
                        wrong[m] += ((e - result) ** 2).sum()
                        for k in range(5):
                            of = np.ones(len(e), bool) if k == 4 else kind == k
                            real[m, k] += (dv * (result - e))[of].sum()
                            size[m, k] += (dv * dv)[of].sum()
                        for j, lam in enumerate(LAMBDAS):
                            w = credit(e, result, lam)
                            row[m * len(LAMBDAS) + j] += w @ x
                            noise = noise + np.eye(1, len(ways), m * len(LAMBDAS) + j)[0] * (w * w * q).sum()
                    fisher, n = fisher + x.T @ x, n + len(at)
                slopes.append(row)
                sides.append(len(two))
    np.savez(out, G=np.stack(slopes), c=np.array(sides, float), F=fisher, noise=noise / n, names=np.array(names),
             ways=np.array([f"{a} {lam}" for a, lam in ways]))
    print("estimate, squared error | the share of a one-decision change that lasts, at attacks, moves, recruits, ends of turn, all "
          "(mean square of the changes, e-3 a decision of all)")
    for m, name in enumerate(ESTIMATES):
        print(f"{name:16s} {wrong[m] / n:.4f} |", " ".join(f"{x:.3f} ({y:.2f})" for x, y in zip(real[m] / size[m], size[m] / n * 1e3)))


def read(new: str, against: str) -> None:
    N, R = np.load(new), np.load(against)
    ways, names, G, c = [str(x) for x in N["ways"]], [str(x) for x in N["names"]], N["G"], N["c"]
    here = R["R"] >= FROM
    old, old_c, old_r = R["G"][here], R["c"][here].astype(float), R["R"][here]
    n, today, blocks = c.sum(), ways.index(TODAY), np.arange(len(c)) * 48 // len(c)

    def square(g, c, inverse):
        mean = g.sum(0) / c.sum()
        rest = g - c[:, None] * mean
        return mean @ inverse @ mean - ((rest @ inverse) * rest).sum() / c.sum() ** 2

    def error(x):
        return np.sqrt((len(x) - 1) / len(x) * ((x - x.mean(0)) ** 2).sum(0))

    for label, kinds in (("all 30 directions", ("end", "att", "rec", "cls", "in")), ("a sharper law (12)", ("cls", "in")),
                         ("kinds of action (18)", ("end", "att", "rec"))):
        keep = [i for i, x in enumerate(names) if x.split(".")[0] in kinds]
        F = N["F"][np.ix_(keep, keep)] / n
        inverse = np.linalg.inv(F + 1e-6 * np.trace(F) / len(keep) * np.eye(len(keep)))
        ref, g = old[:, keep], G[:, :, keep]
        mean, size = ref.sum(0) / old_c.sum(), square(ref, old_c, inverse)
        kept = g.sum(0) / n @ inverse @ mean / size
        out = np.stack([(g[blocks != b].sum(0) / c[blocks != b].sum()) @ inverse @ mean / size for b in range(48)])
        out_r = np.stack([g.sum(0) / n @ inverse @ (ref[old_r != s].sum(0) / old_c[old_r != s].sum())
                          / square(ref[old_r != s], old_c[old_r != s], inverse) for s in sorted(set(old_r.tolist()))])
        part, noise = error(out / out[:, today:today + 1]), N["noise"] / N["noise"][today]
        print(f"== {label}: the reference's square {size * 1e3:.3f}e-3 ({int(old_c.sum())} sides); {int(n)} sides read")
        for i, w in enumerate(ways):
            print(f"{w:21s} keeps {kept[i]:5.2f} ± {np.hypot(error(out)[i], error(out_r)[i]):.2f}, its square "
                  f"{square(g[:, i], c, inverse) / size:5.2f} | noise {noise[i]:.3f} of today's | pace over today's "
                  f"{kept[i] / kept[today] / np.sqrt(noise[i]):.2f} ± {part[i] / np.sqrt(noise[i]):.2f}")


if __name__ == "__main__":
    import psutil
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    t0, what, args = time.time(), sys.argv[1], sys.argv[2:]
    if what == "reference":
        reference(int(args[0]), int(args[1]), args[2])
    elif what == "games":
        games(Path(args[0]), int(args[1]), int(args[2]), args[3])
    else:
        read(*args)
    print(f"{time.time() - t0:.0f} s")
