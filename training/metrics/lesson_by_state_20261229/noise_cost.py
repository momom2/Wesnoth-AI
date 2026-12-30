"""What noise in the policy costs, by the state it falls on, told by the lesson's own credits.

    noise_cost.py take OUT.npz RUN_FOLDER FIRST LAST     the games of the learner against itself, both sides of each
    noise_cost.py read OUT.npz

Noise of variance s2 on the logits of a law pi moves its worth by -s2 * sum(pi^2 A), A the advantage of each choice, and is a KL of
s2 / 2 * (1 - sum(pi^2)). The mean of w * (pi(a) - E[pi(a)]) over the choices drawn tells the sum, w a choice's credit: here inside the
kind of action that was drawn (which unit, where to, whom to attack), E taken over the choices of that kind whose laws were as open.
It counts a decision's own effect alone, all later ones being played as before."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
NAMES = ("w", "logp", "H", "turn", "v", "p_end", "p_att", "p_rec", "kind")
ELO, SIDE = 347, 175                                   # Elo in a unit of the result (-1..1) at even play; a side's decisions in a game


def one(path):
    from tools.pg_positions import decisions_of, read_record
    from wesnoth_ai.pg_loss import both_sides_estimates, lambda_weights, own_turns
    told = json.loads(path.with_name(path.name.split(".")[0] + ".json").read_text(encoding="utf-8"))
    rec = read_record(path)
    made, raw = decisions_of(rec), rec["decisions"]
    logs = {s: [(i, float(d.v)) for i, d in enumerate(made) if d.side == s] for s in (1, 2)}
    if told.get("outcome_a") not in ("win", "loss") or len(raw) != len(made) or not logs[1] or not logs[2]:
        return None
    decided, out = told.get("decided") or {}, []
    for s in (1, 2):
        end = 1.0 if (told["outcome_a"] == "win") == (s == int(told["side_a"])) else -1.0
        if decided and not decided.get("played_out") and decided.get("estimate") is not None:
            end *= abs(float(decided["estimate"]))
        v, place = both_sides_estimates(logs[s], logs[3 - s]), [i for i, _ in logs[s]]
        out.append((lambda_weights(v, end, 0.95), [raw[i]["logp"] for i in place], [raw[i]["H"] for i in place], own_turns(place), v,
                    *([raw[i].get(x) or 0.0 for i in place] for x in ("p_end", "p_att", "p_rec")), [int(made[i].action[1]) for i in place]))
    return [np.concatenate([np.asarray(o[c], dtype=np.float32) for o in out]) for c in range(len(NAMES))]


def take(out, run, first, last):
    games = [p for k in range(first, last + 1) for p in sorted((run / f"round_{k:04d}/games_self").glob("*.game.jsonl.gz"))]
    with ProcessPoolExecutor(3) as pool:
        got = [g for g in pool.map(one, games, chunksize=32) if g]
    np.savez(out, n=[len(g[0]) for g in got], **{name: np.concatenate([g[c] for g in got]) for c, name in enumerate(NAMES)})


def read(path):
    d = {k: x.astype(float) for k, x in np.load(path).items()}
    n = d["n"].astype(int)
    game, w, kind = np.repeat(np.arange(len(n)), n), d["w"], d["kind"].astype(int)
    kinds = np.stack([d["p_att"], 1 - d["p_att"] - d["p_rec"] - d["p_end"], d["p_rec"], d["p_end"]], 1).clip(0, 1)
    kinds /= kinds.sum(1, keepdims=True)
    inner = (np.exp(d["logp"]) / kinds[np.arange(len(w)), kind].clip(1e-9)).clip(0, 1)
    openness = d["H"] + (kinds * np.log(kinds.clip(1e-30))).sum(1)
    mean = np.empty_like(inner)
    for k in range(4):
        m = kind == k
        bins = np.searchsorted(np.unique(np.quantile(openness[m], np.linspace(0, 1, 201)[1:-1])), openness[m])
        mean[m] = (np.bincount(bins, weights=inner[m]) / np.bincount(bins))[bins]
    cost, kl = 2 * w * (inner - mean), 1 - mean
    print(len(n), "games,", len(w), "decisions")

    def row(name, sel):
        a, b = cost[sel].sum(), kl[sel].sum()
        error = np.sqrt((np.bincount(game[sel], weights=(cost - a / b * kl)[sel], minlength=len(n)) ** 2).sum()) / b
        print(f"{name:16s} of the decisions {sel.mean():.3f}  of the KL {b / kl.sum():.3f}  mean squared credit {(w[sel] ** 2).mean():.4f}  "
              f"Elo a nat {ELO * SIDE * a / b:6.1f} +- {ELO * SIDE * error:5.1f}")
    row("all", np.ones(len(w), bool))
    for name, x, cuts in (("turn", d["turn"] + 1, (1, 2, 3, 4, 6, 9, 13, 18, 99)), ("|estimate|", np.abs(d["v"]), (0, .2, .4, .6, .8, 1.01))):
        for lo, hi in zip(cuts, cuts[1:]):
            row(f"{name} {lo} to {hi}", (x >= lo) & (x < hi))


if __name__ == "__main__":
    if sys.argv[1] == "take":
        take(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    else:
        read(sys.argv[2])
