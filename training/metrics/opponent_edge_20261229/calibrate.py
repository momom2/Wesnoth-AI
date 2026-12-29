"""Is the win estimate right in games against weaker opponents, and what does the lesson weigh there? (README.md)

    python calibrate.py take TREE OUT.npz RUN FIRST LAST     both sides' estimates at the learner's decisions, with the results,
                                                             of a loop's rounds: its games against past selves, and one side
                                                             of each game against itself; on 3 processes
    python calibrate.py read TREE OUT.npz                    the tables

TREE has `with_edge` (branch exp/board-turn).
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [sys.argv[2], sys.argv[2] + "/tools"]
KINDS = ("attack", "move", "recruit", "end of turn")
LAM = 0.95


def one(job):
    from tools.pg_positions import decisions_of, read_record
    from tools.turn_draw import turns_in
    from wesnoth_ai.pg_loss import both_sides_estimates
    k, past, path = job
    told = json.loads(path.with_name(path.name.split(".")[0] + ".json").read_text(encoding="utf-8"))
    if told.get("outcome_a") not in ("win", "loss"):
        return None
    made = decisions_of(read_record(path))
    side = int(told["side_a"]) if past else 1 + int(told["seed"]) % 2
    logs = {s: [(i, float(d.v)) for i, d in enumerate(made) if d.side == s] for s in (1, 2)}
    if not logs[side] or not logs[3 - side]:
        return None
    place = np.array([i for i, _ in logs[side]])
    turn = np.concatenate([np.full(s.stop - s.start, t) for t, s in enumerate(turns_in(place))])
    won = (told["outcome_a"] == "win") == (side == int(told["side_a"]))
    return k, past, won, np.array(both_sides_estimates(logs[side], logs[3 - side])), turn, np.array([int(made[i].action[1]) for i in place])


def take(out: str, run: Path, first: int, last: int) -> None:
    jobs = [(k, past, p) for k in range(first, last + 1) for past in (True, False)
            for p in sorted((run / f"round_{k:04d}" / f"games_{'past' if past else 'self'}").glob("*.game.jsonl.gz"))]
    with ProcessPoolExecutor(3) as pool:
        got = [g for g in pool.map(one, jobs, chunksize=32) if g]
    np.savez(out, round=[g[0] for g in got], past=[g[1] for g in got], won=[g[2] for g in got], n=[len(g[3]) for g in got],
             v=np.concatenate([g[3] for g in got]), turn=np.concatenate([g[4] for g in got]), kind=np.concatenate([g[5] for g in got]))


def read(path: str) -> None:
    from wesnoth_ai import pg_loss
    d = np.load(path)
    n, past, won = d["n"], d["past"], d["won"].astype(float)
    game = np.repeat(np.arange(len(n)), n)
    turn, v = d["turn"], d["v"]
    first = np.r_[True, (np.diff(game) != 0) | (np.diff(turn) != 0)]
    once = 1.0 / np.bincount(game[first], minlength=len(n))[game]
    chance = (1 + v) / 2
    print("The share won less the chance the estimate gives, at the start of the learner's turns: against past selves | against itself")
    bins = np.arange(0, 1, 0.2)
    print("turns   " + "".join(f"{f'{a:.1f} to {a + 0.2:.1f}':>18s}" for a in bins))
    for a, b in ((0, 3), (4, 6), (7, 9), (10, 13), (14, 99)):
        row = f"{a + 1:2d}-{b + 1:<4d} "
        for low in bins:
            cell = [first & (past[game] == w) & (turn >= a) & (turn <= b) & (chance >= low) & (chance < low + 0.2) for w in (True, False)]
            row += f"{' | '.join(f'{won[game][m].mean() - chance[m].mean():+.2f}' if m.sum() > 60 else '  -  ' for m in cell):>18s}"
        print(row)

    def fit(m):
        return pg_loss.fitted_edge(v[m], turn[m], won[game][m], once[m])

    def loss(m, edge):
        q = np.clip((1 + np.array(pg_loss.with_edge(v[m], turn[m], edge))) / 2, 1e-9, 1 - 1e-9)
        w = won[game][m]
        return -once[m] * (w * np.log(q) + (1 - w) * np.log(1 - q))
    rounds, half = np.unique(d["round"][past]), np.random.default_rng(1).integers(0, 2, len(n))
    held = {}
    for turns in (None, 4.0, 6.0, 8.0, 9.0, 10.0, 12.0, 15.0, 1e9):
        pg_loss.EDGE_TURNS = turns or 9.0
        held[turns] = np.zeros(len(n))
        for k in rounds:
            for h in (0, 1):
                fitted, told = (first & (past & (d["round"] == k) & (half == s))[game] for s in (h, 1 - h))
                np.add.at(held[turns], game[told], loss(told, 0.0 if turns is None else fit(fitted)))
    pg_loss.EDGE_TURNS = 9.0
    print("\nHeld-out log loss a game against past selves, one edge an opponent, by how many turns it lasts:")
    for turns, x in held.items():
        apart = (x - held[9.0])[past]
        print(f"  {'no edge' if turns is None else f'{turns:g} turns' if turns < 1e6 else 'all the game':>12s} {x[past].mean():.4f}"
              f"  ({apart.mean():+.4f} ± {apart.std() / len(apart) ** 0.5:.4f} against 9)")
    new = v.copy()
    edges = {}
    for k in rounds:
        m = (past & (d["round"] == k))[game]
        edges[int(k)] = fit(m & first)
        new[m] = pg_loss.with_edge(v[m], turn[m], edges[int(k)])
    print("\nThe edge by round, in log-odds:", ", ".join(f"{k}: {e:.2f}" for k, e in edges.items()))
    old_w, new_w = np.zeros(len(v)), np.zeros(len(v))
    at = np.r_[0, np.cumsum(n)]
    for i in np.flatnonzero(past):
        s = slice(at[i], at[i + 1])
        old_w[s], new_w[s] = (pg_loss.lambda_weights(list(x[s]), 2 * won[i] - 1, LAM) for x in (v, new))
    m = past[game]
    print(f"\nThe lesson's weights there: mean square {np.mean(old_w[m] ** 2):.4f}, with the edge {np.mean(new_w[m] ** 2):.4f}; "
          f"mean {old_w[m].mean():+.3f} and {new_w[m].mean():+.3f}; correlation {np.corrcoef(old_w[m], new_w[m])[0, 1]:.3f}")
    for i, name in enumerate(KINDS):
        rows = [m & (d["kind"] == i) & (turn >= a) & (turn <= b) for a, b in ((0, 3), (4, 7), (8, 12), (13, 99))]
        print(f"  {name:12s} mean by turns 1-4, 5-8, 9-13, later: " + ", ".join(f"{old_w[r].mean():+.3f} -> {new_w[r].mean():+.3f}" for r in rows))
    last = turn[at[1:] - 1]
    for name, of in (("won by turn 12", (won > 0) & (last < 12)), ("won later", (won > 0) & (last >= 12)),
                     ("lost by turn 12", (won == 0) & (last < 12)), ("lost later", (won == 0) & (last >= 12))):
        q = (of & past)[game]
        print(f"  {name:15s} {(of & past).sum() / past.sum():.2f} of the games, the weights' sum a game {old_w[q].sum() / (of & past).sum():+.1f} -> {new_w[q].sum() / (of & past).sum():+.1f}")


if __name__ == "__main__":
    if sys.argv[1] == "take":
        take(sys.argv[3], Path(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]))
    else:
        read(sys.argv[3])
