"""Readings from a round's stored self games, for the diagnosis of 2026-12-04
(reads only).

1. How random the sampled play is: the law's entropy and the probability of
   the action sampled, by kind of action.
2. The value estimate against the result, by the difference in villages
   (the side's less the other's, as owned on the board).
3. The training weight of a decision, w_t at lambda 0.99 and z - v_t, by
   kind of action, village-taking moves apart.

Usage: sampled_play_and_weights.py <games dir> <out json> [seconds]
"""
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from tools.game_record import read_records, walk_core  # noqa: E402
from tools.pg_game_pass import lambda_weights  # noqa: E402

LAM = 0.99
games_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2])
budget = float(sys.argv[3]) if len(sys.argv) > 3 else 480.0


class Acc:
    """Mean and standard error of a stream."""

    def __init__(self):
        self.n, self.s, self.ss = 0, 0.0, 0.0

    def add(self, x):
        self.n += 1
        self.s += x
        self.ss += x * x

    def out(self):
        if not self.n:
            return None
        m = self.s / self.n
        var = max(0.0, self.ss / self.n - m * m)
        return {"n": self.n, "mean": round(m, 4), "se": round(math.sqrt(var / self.n), 4)}


def villages(cs):
    owners = getattr(cs.to_state().global_info, "_village_owner", None) or {}
    count = defaultdict(int)
    for side in owners.values():
        if side:
            count[int(side)] += 1
    return count


entropy, prob, legal = defaultdict(Acc), defaultdict(Acc), defaultdict(Acc)
low10, low02 = defaultdict(Acc), defaultdict(Acc)
by_diff_v, by_diff_z = defaultdict(Acc), defaultdict(Acc)
weight, plain = defaultdict(Acc), defaultdict(Acc)
first_change = defaultdict(Acc)
started, games, sides_done = time.time(), 0, 0
for path in sorted(games_dir.glob("*.game.jsonl.gz")):
    if time.time() - started > budget:
        break
    for rec in read_records(path):
        decisions = rec.get("decisions") or []
        if not decisions or rec.get("winner") is None:
            continue
        commands = rec["commands"]
        count_at = {}
        for k, cs, _cmd in walk_core(rec, verify=False):
            count_at[k] = villages(cs)
        last = count_at[len(commands) - 1]
        winner = int(rec["winner"])
        for side in (1, 2):
            mine = [d for d in decisions if int(d["side"]) == side]
            if not mine:
                continue
            z = 0.0 if winner == 0 else (1.0 if winner == side else -1.0)
            v = [float(d["v"]) for d in mine]
            w = lambda_weights(v, z, LAM)
            sides_done += 1
            for t, d in enumerate(mine):
                k = d.get("cmd")
                if d.get("refused") or k is None or int(k) >= len(commands):
                    kind = "refused"
                else:
                    k = int(k)
                    kind = commands[k][0]
                    before = count_at[k]
                    after = count_at.get(k + 1, last)
                    if kind == "move":
                        kind = "move taking a village" if after[side] > before[side] else "other move"
                    diff = before[side] - before[3 - side]
                    bucket = max(-6, min(6, 2 * round(diff / 2)))
                    by_diff_v[bucket].add(v[t])
                    by_diff_z[bucket].add(z)
                p = math.exp(float(d["logp"]))
                for key in (kind, "all"):
                    entropy[key].add(float(d["H"]))
                    prob[key].add(p)
                    legal[key].add(float(d["n"]))
                    low10[key].add(float(p < 0.10))
                    low02[key].add(float(p < 0.02))
                    weight[key].add(w[t])
                    plain[key].add(z - v[t])
                    if t + 1 < len(v):
                        first_change[key].add(v[t + 1] - v[t])
        games += 1

result = {
    "games": games, "game_sides": sides_done, "lambda": LAM, "seconds": round(time.time() - started, 1),
    "by_kind": {k: {"entropy": entropy[k].out(), "probability_of_the_action_sampled": prob[k].out(),
                    "legal_actions": legal[k].out(), "share_under_10pct": low10[k].out(),
                    "share_under_2pct": low02[k].out(), "weight_lambda": weight[k].out(),
                    "z_minus_v": plain[k].out(), "next_estimate_less_this": first_change[k].out()}
                for k in sorted(entropy)},
    "by_village_difference": {str(b): {"value": by_diff_v[b].out(), "result": by_diff_z[b].out()}
                              for b in sorted(by_diff_v)},
}
out_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
print(f"{games} games, {sides_done} game-sides, {result['seconds']} s")
print("kind                      n      H     p(sampled)  <10%   <2%   legal   w(0.99)          z-v              dv next")
for k, r in result["by_kind"].items():
    print(f"{k:24s} {r['entropy']['n']:6d} {r['entropy']['mean']:6.2f} {r['probability_of_the_action_sampled']['mean']:8.3f}"
          f" {r['share_under_10pct']['mean']:8.3f} {r['share_under_2pct']['mean']:6.3f} {r['legal_actions']['mean']:7.0f}"
          f" {r['weight_lambda']['mean']:+8.4f}±{r['weight_lambda']['se']:.4f} {r['z_minus_v']['mean']:+8.4f}±{r['z_minus_v']['se']:.4f}"
          f" {(r['next_estimate_less_this'] or {}).get('mean', float('nan')):+8.4f}±{(r['next_estimate_less_this'] or {}).get('se', float('nan')):.4f}")
print("villages (own - other)   n     value    result    result - value")
for b, r in result["by_village_difference"].items():
    print(f"{b:>6s} {r['value']['n']:8d} {r['value']['mean']:+8.3f} {r['result']['mean']:+8.3f}"
          f" {r['result']['mean'] - r['value']['mean']:+8.3f}")
