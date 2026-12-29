"""Where in the changes of the win estimate a decision's credit lies, and whether another weighing than lambda by decisions keeps
more of it for its noise: the slopes along the survey's 30 directions of the policy, bin by bin of the distance between the
decision and the change (rounds 1,001 to 1,040, ../critic_20261228/lesson_slopes.py's games and reference).

    python credit_bins.py games FIRST LAST OUT.npz [both|mean|critic]
    python credit_bins.py read OUT.npz

"Keeps" is the slopes' product with the reference's over the reference's own square, "wrong" the slopes' square less that of
what they keep, "pace" what is kept over the root of the noise; today's lesson is lambda 0.95 over both sides' estimates."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "critic_20261228"))
from lesson_slopes import SURVEY, directions, estimate, spans  # noqa: E402

CRITIC = Path("C:/Users/momom2/wesnoth_runs/critic_20261228")
GAMES = CRITIC / "games"
# Within the decision's own turn: its own change, then the later decisions' by distance. A switch is the change from a turn's last
# decision to the side's next turn's first, the opponent's turn in between (the last one runs to the result).
BINS = ["own", "in 1", "in 2-3", "in 4-7", "in 8+", "switch 0"] + [f"{a} {k}" for k in ("1", "2", "3", "4-5", "6-8", "9+")
                                                                  for a in ("turn", "switch")]
B = len(BINS)


def split(e, z, turn):
    """[decisions, bins]: the sum of the changes in each bin after each decision."""
    n = len(e)
    dv = np.append(e[1:], z) - e
    last = np.append(turn[1:] != turn[:-1], True)                    # the decision's change crosses to the next turn
    no = np.cumsum(np.concatenate([[0], last[:-1]]))                 # the side's turns, counted
    turns = no[-1] + 1
    sw, inner = np.zeros(turns), np.zeros(turns)
    sw[no[last]] = dv[last]
    np.add.at(inner, no[~last], dv[~last])
    out = np.zeros((n, B))
    out[:, 0] = np.where(last, 0.0, dv)
    c = np.concatenate([[0.0], np.cumsum(np.where(last, 0.0, dv))])  # c[j]: the inner changes before decision j
    end = np.flatnonzero(last)[no]                                   # each decision's turn's last decision
    t = np.arange(n)
    edges = [1, 2, 4, 8]
    for k, lo in enumerate(edges):
        hi = edges[k + 1] if k < 3 else 10 ** 9
        a, b = np.minimum(t + lo, end), np.minimum(t + hi, end)      # the turn's last decision's change is the switch
        out[:, 1 + k] = c[b] - c[a]
    out[:, 5] = sw[no]
    ci, cs = (np.concatenate([[0.0], np.cumsum(x)]) for x in (inner, sw))
    for k, (lo, hi) in enumerate(((1, 2), (2, 3), (3, 4), (4, 6), (6, 9), (9, 10 ** 9))):
        a, b = np.minimum(no + lo, turns), np.minimum(no + hi, turns)
        out[:, 6 + 2 * k] = ci[b] - ci[a]
        out[:, 7 + 2 * k] = cs[b] - cs[a]
    return out


def of_span(args):
    first, last, a, b, which = args
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    feats, names = directions()
    G, sides, F, M, n = [], [], 0, np.zeros((B, B)), 0
    for a0, b0, d in spans(a, a):
        X, T = feats(d)[0], d["s_T"]
        off = np.concatenate([[0], np.cumsum(T)])
        for r in range(max(a0, first), min(b0, last) + 1):
            with np.load(GAMES / f"round_{r:04d}_games_self.npz") as z:
                c = {k: z[k] for k in z.files}
            told = {}
            for ix in np.split(np.arange(len(c["game"])), np.flatnonzero(np.diff(c["game"])) + 1):
                for s in (1, 2):
                    at = ix[c["side"][ix] == s]
                    if len(at):
                        told.setdefault(len(at), []).append((ix[0], at))
            by = {}
            for i in np.flatnonzero((d["s_round"] == r) & ~d["s_past"]):
                lp = d["logp"][off[i]:off[i + 1]].astype(np.float32)
                far, g, at = min(((float(np.abs(lp - c["logp"][at]).max()), g, at) for g, at in told[int(T[i])]), key=lambda x: x[0])
                assert far < 0.02
                by.setdefault(g, []).append((i, at))
            for two in by.values():
                row = np.zeros((B, len(names)))
                for i, at in two:
                    x = X[off[i]:off[i + 1]].astype(np.float64)
                    q, result = (1 - np.exp(np.minimum(c["logp"][at].astype(np.float64), 0))) ** 2, float(c["z"][at[0]])
                    e = estimate(which, c["critic"][at].astype(np.float64), c["both"][at].astype(np.float64), c["turn"][at])
                    p = split(e, result, c["turn"][at])
                    row += p.T @ x
                    M += (p * q[:, None]).T @ p
                    F, n = F + x.T @ x, n + len(at)
                G.append(row)
                sides.append(len(two))
    return np.stack(G), np.array(sides, float), F, M, n, names


def games(first, last, out, which="both"):
    jobs = [(first, last, max(int(p.stem[2:6]), first), int(p.stem[7:11]), which) for p in sorted((SURVEY / "logs").glob("r_*.npz"))
            if int(p.stem[7:11]) >= first and int(p.stem[2:6]) <= last]
    with ProcessPoolExecutor(2) as pool:
        got = list(pool.map(of_span, jobs))
    np.savez(out, G=np.concatenate([g[0] for g in got]), c=np.concatenate([g[1] for g in got]), F=sum(g[2] for g in got),
             M=sum(g[3] for g in got), n=sum(g[4] for g in got), names=np.array(got[0][5]))


def by_turns(inside, across):
    """The bins' weights when credit fades by `inside` a decision within a turn and by `across` at a switch: 6 decisions left in
    the decision's own turn, 13 a turn."""
    left, full = inside ** 6, inside ** 12
    k = [1, inside, inside ** 2.5, inside ** 5.5, inside ** 11, left]
    for m in (1, 2, 3, 4.5, 7, 11.5):
        base = left * across ** m * full ** (m - 1)
        k += [base * inside ** 6, base * full]
    return np.array(k)


def read(path):
    from scipy.optimize import minimize
    N, R, W = np.load(path), np.load(CRITIC / "slopes_ref.npz"), np.load(CRITIC / "slopes.npz")
    G, c, M, F = N["G"], N["c"], N["M"] / float(N["n"]), N["F"] / float(N["n"])
    here = R["R"] >= 625
    old, old_c = R["G"][here], R["c"][here].astype(float)
    inverse = np.linalg.inv(F + 1e-6 * np.trace(F) / len(F) * np.eye(len(F)))
    mean = old.sum(0) / old_c.sum()
    rest = old - old_c[:, None] * mean
    size = mean @ inverse @ mean - ((rest @ inverse) * rest).sum() / old_c.sum() ** 2
    white = np.einsum("gjd,de->gje", G, np.linalg.cholesky(inverse))
    block = np.arange(len(c)) * 48 // len(c)

    def forms(sel):
        """(what each bin keeps, the products of the bins' slopes with their noise taken out)"""
        g, n = white[sel], c[sel]
        m = g.sum(0) / n.sum()
        r = g - n[:, None, None] * m
        return (G[sel].sum(0) / n.sum()) @ inverse @ mean / size, (m @ m.T - np.einsum("gje,gke->jk", r, r) / n.sum() ** 2) / size

    today = [str(x) for x in W["ways"]].index("both 0.95")
    noise = W["noise"][today]
    pace = (W["G"][:, today].sum(0) / W["c"].sum()) @ inverse @ mean / size / noise ** 0.5
    everything = np.ones(len(c), bool)
    s, S = forms(everything)
    folds = np.stack([forms(block != b)[0] for b in range(48)])
    err = np.sqrt(47 / 48 * ((folds - folds.mean(0)) ** 2).sum(0))
    for j, b in enumerate(BINS):
        print(f"{b:10s} keeps {s[j]:6.3f} ± {err[j]:.3f}, noise {M[j, j] / noise:.3f} of today's, pace alone {s[j] / M[j, j] ** .5 / pace:5.2f}")

    def show(name, k, s=s, S=S):
        keep = k @ s
        print(f"{name:42s} keeps {keep:5.2f}, wrong {100 * (k @ S @ k / keep ** 2 - 1):4.0f}% of it, noise {k @ M @ k / noise:.2f}, "
              f"pace {keep / (k @ M @ k) ** .5 / pace:.2f}")
    for inside, across in ((.95, .95), (.97, .97), (1, .7), (1, .5), (1, .3), (1, .15), (.98, .5), (.95, .5), (.9, .5)):
        show(f"{inside} a decision, {across} at a switch", by_turns(inside, across))
    for limit in (0.15, 0.4):
        for name, a, b in (("all games", everything, everything), ("half the games, read on the other", block % 2 == 0, block % 2 == 1),
                           ("the other way round", block % 2 == 1, block % 2 == 0)):
            sa, Sa = forms(a)

            def cost(k):
                keep = k @ sa
                return (-keep / (k @ M @ k) ** 0.5 / pace + 200 * max(0.0, k @ Sa @ k / keep ** 2 - 1 - limit) ** 2 + 10 * (keep <= 0))
            got = min((minimize(cost, by_turns(x, x), method="Powell", options={"maxiter": 20000}) for x in (.9, .95, .98)), key=lambda g: g.fun)
            show(f"best at {100 * limit:.0f}% wrong, {name}", got.x / got.x[0], *forms(b))


if __name__ == "__main__":
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    if sys.argv[1] == "games":
        games(int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:])
    else:
        read(sys.argv[2])
