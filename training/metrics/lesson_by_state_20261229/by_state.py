"""Is the lesson clearer in some states than in others, and does it lean to a kind of action? (README.md)

    python by_state.py take TREE OUT.npz RUN:FIRST-LAST ...     the stored games of loops' rounds, the network against itself; on 3 processes
    python by_state.py read TREE OUT.npz                        the tables

Both are read along directions of the policy whose score each stored decision gives: a sharper law (log p(a) + entropy) and a higher
weight of one kind of action (1 if it was taken, less its probability). TREE holds `both_sides_estimates` and `turns_in`.
"""
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [sys.argv[2], sys.argv[2] + "/tools"]
RUNS = Path("C:/Users/momom2/wesnoth_runs")
ELO = 347.0                                              # of a unit of the expected result
LAM = 0.95


def one(path):
    from tools.turn_draw import turns_in
    from wesnoth_ai.pg_loss import both_sides_estimates, lambda_weights
    record = json.loads(gzip.open(path, "rt", encoding="utf-8").read())
    made, out = record["decisions"], []
    ended = record.get("decided") and not record.get("play_out")
    for side in (1, 2):
        own, other = ([(i, d["v"]) for i, d in enumerate(made) if d["side"] == s and d.get("v") is not None] for s in (side, 3 - side))
        if len(own) < 2 or not other:
            return None
        end = (1.0 if record["winner"] == side else -1.0) if record["winner"] in (1, 2) else 0.0
        full = end
        if ended:
            end = record["decided"]["estimate"] * (1 if side == 1 else -1)
        at = np.array([i for i, _ in own])
        v = both_sides_estimates(own, other)
        turn = np.zeros(len(at), int)
        for t, s in enumerate(turns_in(at)):
            turn[s] = t
        rows = [made[i] for i in at]
        out.append(np.stack([lambda_weights(v, end, LAM), full - np.array(v), v, turn, [d["action"][1] for d in rows],
                             *([d[k] for d in rows] for k in ("logp", "H", "p_end", "p_att", "p_rec"))]).astype(np.float32))
    return np.concatenate(out, 1)


def take(out, spans) -> None:
    paths = []
    for span in spans:
        run, rounds = span.split(":")
        first, last = map(int, rounds.split("-"))
        for k in range(first, last + 1):
            paths += sorted(str(p) for p in (RUNS / run / f"round_{k:04d}/games_self").glob("*.game.jsonl.gz"))
    with ProcessPoolExecutor(3) as pool:
        got = [g for g in pool.map(one, paths, chunksize=32) if g is not None]
    np.savez(out, n=[g.shape[1] for g in got], x=np.concatenate(got, 1))


def read(path) -> None:
    held = np.load(path)
    n = held["n"]
    games = len(n)
    game = np.repeat(np.arange(games), n)
    w, w1, v, turn, kind, logp, H, p_end, p_att, p_rec = held["x"].astype(np.float64)
    print(f"{games} games, {len(w)} decisions, both sides of each; the weights' mean square {np.mean(w ** 2):.4f}")

    def slope(weight, score, some=slice(None)):
        per = np.bincount(game[some], weights=(weight * score)[some], minlength=games)
        return ELO * per.mean() / 2, ELO * per.std() / games ** 0.5 / 2                    # a side
    sharper = logp + H
    print("\nWhat one unit of a direction is worth to a side, Elo: by the lesson | by the result itself | the difference")
    for name, score in (("a sharper law", sharper), ("ending the turn", (kind == 3) - p_end), ("attacking", (kind == 0) - p_att),
                        ("recruiting", (kind == 2) - p_rec)):
        print(f"  {name:16s}" + " | ".join("{:+6.1f} ± {:4.1f}".format(*slope(x, score)) for x in (w, w1, w - w1)))

    print("\nA sharper law, by the state: decisions' share, weights' mean square, worth, signal over noise (the whole: 1), worth a nat (the whole: 1)")
    foretold = np.minimum(turn, 20).astype(int) * 10 + np.minimum((np.abs(v) * 10).astype(int), 9)
    foretold = (np.bincount(foretold, weights=w ** 2, minlength=210) / np.maximum(np.bincount(foretold, minlength=210), 1))[foretold]
    fifths = [0.2, 0.4, 0.6, 0.8]
    for name, bins in (("the turn (1-2, 3-4, 5-6, 7-9, 10-13, later)", np.digitize(turn, [2, 4, 6, 9, 13])),
                       ("the estimate's size (to 0.15, 0.3, 0.5, 0.7, 1)", np.digitize(np.abs(v), [0.15, 0.3, 0.5, 0.7])),
                       ("the square of the weight that turn and estimate foretell, in fifths", np.digitize(foretold, np.quantile(foretold, fifths))),
                       ("the law's entropy, in fifths", np.digitize(H, np.quantile(H, fifths)))):
        rows = []
        for b in range(int(bins.max()) + 1):
            m = bins == b
            rows.append((m.mean(), (w[m] ** 2).mean(), *slope(w, sharper, m), (w[m] ** 2 * sharper[m] ** 2).sum(), (sharper[m] ** 2).sum()))
        share, square, worth, error, noise, nats = np.array(rows).T
        best = ((worth ** 2 - error ** 2) / noise).sum() / (worth.sum() ** 2 / noise.sum())
        print(f"  by {name}: the best weights by it are worth {best:.2f} times as many games")
        for r in zip(share, square, worth, error, worth / noise * noise.sum() / worth.sum(), worth / nats * nats.sum() / worth.sum()):
            print("    {:.2f}  {:.3f}  {:+5.1f} ± {:.1f}  {:.2f}  {:.2f}".format(*r))


if __name__ == "__main__":
    if sys.argv[1] == "take":
        take(sys.argv[3], sys.argv[4:])
    else:
        read(sys.argv[3])
