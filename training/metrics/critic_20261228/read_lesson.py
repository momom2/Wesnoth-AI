"""What self-play's lesson would be with a critic's estimates in the players' place (README.md, "At every decision").

    python read_lesson.py ESTIMATES [--rounds FIRST LAST]        ESTIMATES: the folder `read_critic.py games` wrote

For the player's own estimate, the mean of both sides' and the critic's:
- the squared error, by the side's turn;
- how much of a change over one decision lasts: the slope of (result - estimate before) on the change, 1 for a true chance;
- at each lambda, the noise of the credit w = sum_k lambda^k (e_{t+k+1} - e_{t+k}), w^2 (1 - p)^2 a decision; and what the
  credit gives along the critic's changes, over what the plain result gives along them: 1 where nothing is made up;
- for the critic, whose later decision brings the credit's squares, by kind, one's own and the enemy's.
Each error is a bootstrap's over the games.
"""
import argparse
import json
from pathlib import Path

import numpy as np

KINDS = ("attack", "move", "recruit", "end_turn")
ESTIMATES = ("v", "both", "critic")
LAMBDAS = (0.0, 0.5, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.99, 1.0)
BANDS = ((1, 5), (6, 10), (11, 20), (21, 999))


def faded(x: np.ndarray, lam: float) -> np.ndarray:
    """sum_k lam^k x[t + k] along the last axis."""
    out, later = np.empty_like(x), np.zeros(x.shape[:-1])
    for t in range(x.shape[-1] - 1, -1, -1):
        later = x[..., t] + lam * later
        out[..., t] = later
    return out


def by_decision(critic: np.ndarray, side: np.ndarray, z_last: float) -> np.ndarray:
    """The critic's change over each decision of either side, from the view of the one that decides."""
    return np.append(np.where(side[1:] == side[:-1], critic[1:], -critic[1:]), z_last) - critic


def bootstrap(sums: np.ndarray, of, draws: int = 400) -> tuple:
    """`of` the sums over the games [games, ...], and its error."""
    rng = np.random.default_rng(0)
    n = len(sums)
    got = np.array([of(np.tensordot(np.bincount(rng.integers(0, n, n), minlength=n), sums, 1)) for _ in range(draws)])
    return of(sums.sum(0)), got.std(0)


def read(files) -> list:
    """One dict of arrays a game."""
    games = []
    for f in files:
        with np.load(f) as d:
            d = {k: d[k].astype(np.float64) if d[k].dtype.kind == "f" else d[k] for k in d.files}
        cuts = np.flatnonzero(np.diff(d["game"])) + 1
        games += [dict(zip(d, x)) for x in zip(*(np.split(v, cuts) for v in d.values()))]
    return games


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("estimates", type=Path)
    ap.add_argument("--rounds", type=int, nargs=2, default=(0, 9999))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    files = [f for f in sorted(a.estimates.glob("round_*.npz")) if a.rounds[0] <= int(f.name[6:10]) <= a.rounds[1]]
    games, result = read(files), {}
    print(f"{len(files)} rounds, {len(games)} games, {sum(len(g['z']) for g in games)} decisions")

    # each side's own decisions: the changes of each estimate, and the result less it
    sides = []
    for i, g in enumerate(games):
        for s in (1, 2):
            at = np.flatnonzero(g["side"] == s)
            if len(at):
                e = np.stack([g[k][at] for k in ESTIMATES])
                change = np.diff(np.concatenate([e, np.full((3, 1), g["z"][at[0]])], 1), axis=1)
                sides.append((i, g["kind"][at], g["turn"][at], change, g["z"][at[0]] - e, (1 - np.exp(np.minimum(g["logp"][at], 0))) ** 2))
    n_games = len(games)

    # the error
    err = np.zeros((n_games, 1 + len(BANDS), 1 + len(ESTIMATES)))
    for i, _, turn, _, rest, _ in sides:
        for b, (lo, hi) in enumerate(((1, 999), *BANDS)):
            on = (turn >= lo) & (turn <= hi)
            err[i, b] += np.append(on.sum(), (rest[:, on] ** 2).sum(1))
    e, se = bootstrap(err, lambda x: x[:, 1:] / x[:, :1])
    d, sd = bootstrap(err, lambda x: (x[:, 3] - x[:, 2]) / x[:, 0])
    print("\nsquared error             own     both   critic   critic less both")
    for b, (lo, hi) in enumerate(((1, 999), *BANDS)):
        print(f"  turns {lo:2d} to {hi:3d}      " + "  ".join(f"{x:.4f}" for x in e[b]) + f"   {d[b]:+.4f} ± {sd[b]:.4f}")
    result["squared_error"] = {f"{lo}-{hi}": [*e[b].tolist(), d[b], sd[b]] for b, (lo, hi) in enumerate(((1, 999), *BANDS))}

    # what a change is worth: its mean by kind taken off first
    mean = np.zeros((4, 1 + 3))
    for _, kind, _, change, _, _ in sides:
        for k in range(4):
            mean[k] += np.append((kind == k).sum(), change[:, kind == k].sum(1))
    mean = (mean[:, 1:] / np.maximum(mean[:, :1], 1)).T                                 # [estimate, kind]
    last = np.zeros((n_games, 3, 5, 3))
    for i, kind, _, change, rest, _ in sides:
        c = change - mean[:, kind]
        for k in range(5):
            on = kind == k if k < 4 else slice(None)
            last[i, :, k] += np.stack([(c[:, on] ** 2).sum(1), (c[:, on] * rest[:, on]).sum(1), np.full(3, c[:, on].shape[1])], 1)
    b, sb = bootstrap(last, lambda x: x[..., 1] / x[..., 0])
    total = last.sum(0)
    print("\nshare of a change that lasts (and its mean square a decision, e-3)")
    for j, name in enumerate(ESTIMATES):
        print(f"  {name:7s}" + "   ".join(f"{(*KINDS, 'all')[k]} {b[j, k]:.2f} ± {sb[j, k]:.2f} ({1e3 * total[j, k, 0] / total[j, k, 2]:.1f})" for k in range(5)))
        result[f"lasts_{name}"] = {(*KINDS, "all")[k]: [b[j, k], sb[j, k], total[j, k, 0] / total[j, k, 2]] for k in range(5)}

    # the credits
    sums = np.zeros((n_games, 3, len(LAMBDAS), 1 + 5 + 1))                              # noise; along the critic's changes; n
    plain = np.zeros((n_games, 5))
    for i, kind, _, change, rest, q in sides:
        x = change[2] - mean[2, kind]
        for k in range(5):
            on = kind == k if k < 4 else np.ones(len(kind), bool)
            plain[i, k] += (rest[2] * x * on).sum()
        for at, lam in enumerate(LAMBDAS):
            w = faded(change, lam)
            sums[i, :, at, 0] += (w * w * q).sum(1)
            for k in range(5):
                on = kind == k if k < 4 else np.ones(len(kind), bool)
                sums[i, :, at, 1 + k] += (w * x * on).sum(1)
            sums[i, :, at, 6] += len(kind)
    today = sums[:, 0, LAMBDAS.index(0.99), 0].sum()
    ref = sums[:, 1, LAMBDAS.index(0.95), 0].sum()
    joined = np.concatenate([sums.reshape(n_games, -1), plain], 1)
    size = 3 * len(LAMBDAS) * 7
    along, sa = bootstrap(joined, lambda x: x[:size].reshape(3, len(LAMBDAS), 7)[:, :, 1:6] / x[size:])
    print("\ncredits: noise over that of the old loop (own, 0.99) and over the test's (both, 0.95); what they give along the critic's "
          "changes over what the results give")
    for j, name in enumerate(ESTIMATES):
        for at, lam in enumerate(LAMBDAS):
            u = sums[:, j, at, 0].sum()
            print(f"  {name:7s} λ {lam:4.2f}  noise {u / today:6.3f}  {u / ref:6.3f}   along: " + "  ".join(
                f"{(*KINDS, 'all')[k]} {along[j, at, k]:5.2f} ± {sa[j, at, k]:4.2f}" for k in range(5)))
            result[f"credit_{name}_{lam}"] = {"noise_over_old": u / today, "noise_over_test": u / ref, "along": along[j, at].tolist(), "error": sa[j, at].tolist()}

    # whose decisions the critic's credit comes from
    names = ["its own change"] + [f"{who} {k}" for who in ("own later", "the enemy's") for k in KINDS]
    print("\nthe critic's credit, in squares, by the decisions that bring it")
    for lam in (0.8, 0.9, 0.95):
        c, n = np.zeros((9, 9)), 0
        for g in games:
            y = by_decision(g["critic"], g["side"], g["z"][-1])
            for s in (1, 2):
                at = np.flatnonzero(g["side"] == s)
                if not len(at):
                    continue
                of = np.searchsorted(at, np.arange(len(y)), side="right") - 1
                parts = np.zeros((9, len(at)))
                for who, mine in ((0, True), (4, False)):
                    for k in range(4):
                        on = (of >= 0) & ((g["side"] == s) == mine) & (g["kind"] == k)
                        parts[1 + who + k] = np.bincount(of[on], (y if mine else -y)[on], len(at))
                own = y[at]
                later = faded(parts, lam)
                later[1 + g["kind"][at], np.arange(len(at))] -= own
                later[0] = own
                c += later @ later.T
                n += len(at)
        share = c.sum(1) / c.sum()
        alone = np.diag(c) / c.sum()
        print(f"  λ {lam}: mean square {c.sum() / n:.5f}: " + ", ".join(f"{m} {x:.3f} (alone {o:.3f})" for m, x, o in zip(names, share, alone)))
        result[f"parts_{lam}"] = {"mean_square": c.sum() / n, "share": dict(zip(names, share.tolist())), "alone": dict(zip(names, alone.tolist()))}
    if a.out:
        a.out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
