"""What a player gains that lets a judge choose its walks and recruits, read from stored games without playing one (README,
"What following a judge is worth, from stored games").

    python rule_worth.py RUNS WORDS JUDGE[,JUDGE ...] SET[,SET ...] [TAU ...]

RUNS, WORDS, the judges and the sets as in results_told.py. At a decision the move played and the eight drawn beside it are nine
draws of one law, so any of them might as well have been the one played. A rule that takes each draw with a chance w, which
looks at all nine alike, therefore gains the mean of (9 w(played) - 1) t, where t is what came after the move played. Here w goes
as exp(half the judge's word / TAU), a player's rule in the matches of December 31 and January 1 (half, because the
words count from -1 to 1). A line gives the gain in Elo, summed over one side's choices, with t by each lambda of
results_told.py; then by half the judge's own words; then the rule's distance from the play in nats a choice.

It is a first-order number: each choice is changed by itself, and the rest of the game stays as it was played."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import completed  # noqa: E402
from results_told import LAMBDAS, SETS, ahead  # noqa: E402

TAUS = (0.02, 0.01, 0.005, 0.0025, 0.00125, 1e-5)
ELO = 347.4355855                # of a result's whole point, near even play


def gains(runs, name, words, judges, taus):
    """{(judge, tau): (by lambda and game what came, by game the judge's own half words, by game the nats, the choices)}"""
    f, played, drawn, stop, _ = completed.read(",".join(str(runs / g) for g in SETS[name]) + f"={words / name}.npz")
    count, games = len(played), int(f["game"].max()) + 1
    sign = np.where(f["side"] == 1, 1.0, -1.0)
    t = ahead(f, stop, LAMBDAS) * sign
    cell, kind = drawn[:, 0], drawn[:, 2]
    like = (kind == played[cell, 1]) & ((kind == 2) | (kind == 1) & (drawn[:, 1] == played[cell, 0]))
    cell, often = cell[like], drawn[like, 5].astype(float)
    use = (np.bincount(cell, often, count) == 8) & np.append(np.diff(f["game"]) == 0, False)
    of, out = f["game"][use], {}

    def by_game(x):
        return np.bincount(of, x[use], games)

    for judge in judges:
        with np.load(judge / f"{name}.npz") as g:
            if list(g["names"]) != list(f["names"]) or len(g["beside"]) != len(f["beside"]):
                raise ValueError(f"{judge / name}.npz was not made from the games of {words / name}.npz")
            one, other = g["after"] * sign, (g["beside"].astype(float) * sign[drawn[:, 0]])[like]
        top = one.copy()
        np.maximum.at(top, cell, other)
        mean = (one + np.bincount(cell, often * other, count)) / 9
        for tau in taus:
            a, b = np.exp((one - top) * 0.5 / tau), np.exp((other - top[cell]) * 0.5 / tau)
            total = a + np.bincount(cell, often * b, count)
            own = 0.5 * ((a * one + np.bincount(cell, often * b * other, count)) / total - mean)
            logs = [np.log(np.maximum(9 * x, 1e-300)) for x in (a / total, b / total[cell])]
            nats = (a * logs[0] + np.bincount(cell, often * b * logs[1], count)) / total
            chance = 9 * a / total - 1
            out[judge.name, tau] = np.stack([by_game(chance * y) for y in t]), by_game(own), by_game(nats), use.sum()
    return out


def main():
    runs, words, judges = Path(sys.argv[1]), Path(sys.argv[2]), [Path(d) for d in sys.argv[3].split(",")]
    sets = [gains(runs, name, words, judges, [float(x) for x in sys.argv[5:]] or TAUS) for name in sys.argv[4].split(",")]
    for key in sets[0]:
        came, own, nats = (np.concatenate([s[key][i] for s in sets], -1) for i in range(3))
        sides, many = 2 * len(own), sum(s[key][3] for s in sets)
        cells = [f"{ELO * x.sum() / sides:+4.0f} ± {ELO * x.std() * len(own) ** 0.5 / sides:2.0f}" for x in came]
        print(f"{key[0]:22s} tau {key[1]:<8g}", *cells, f"| own {ELO * own.sum() / sides:+4.0f} | {nats.sum() / many:.3f} nats")
    print(f"{sides // 2} games, {many / sides:.0f} choices a side; lambda", *LAMBDAS)


if __name__ == "__main__":
    main()
