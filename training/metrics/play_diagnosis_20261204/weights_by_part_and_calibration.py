"""sampled_play_and_weights.py's readings with errors clustered by game and a split by turn
(reads only).

For each kind of action and each part of the game (turns 1-3, 4-8, 9 on):
the training weight w_t at lambda 0.99, the result less the estimate
(z - v_t), and the estimate's change to the side's next decision. Then the
estimate against the result by its own size (is it sure enough?), and by
the difference in villages inside each band of the estimate.

Usage: weights_by_part_and_calibration.py <games dir> <out json>
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from tools.game_record import read_records, walk_core  # noqa: E402
from tools.pg_game_pass import lambda_weights  # noqa: E402

LAM = 0.99
games_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2])


class Clustered:
    """A mean over decisions with its error clustered by game."""

    def __init__(self):
        self.s = defaultdict(float)
        self.n = defaultdict(int)

    def add(self, game, x):
        self.s[game] += x
        self.n[game] += 1

    def out(self):
        total = sum(self.n.values())
        if not total:
            return None
        m = sum(self.s.values()) / total
        g = len(self.n)
        var = sum((self.s[k] - m * self.n[k]) ** 2 for k in self.n) * (g / max(1, g - 1))
        return {"n": total, "games": g, "mean": round(m, 4), "se": round(math.sqrt(var) / total, 4)}


def villages(cs):
    owners = getattr(cs.to_state().global_info, "_village_owner", None) or {}
    count = defaultdict(int)
    for side in owners.values():
        if side:
            count[int(side)] += 1
    return count


def part_of(turn):
    return "turns 1-3" if turn <= 3 else "turns 4-8" if turn <= 8 else "turns 9 on"


def band(v):
    a = abs(v)
    name = "under 0.2" if a < 0.2 else "0.2 to 0.6" if a < 0.6 else "0.6 on"
    return ("ahead " if v >= 0 else "behind ") + name


w_acc, zv_acc, dv_acc = defaultdict(Clustered), defaultdict(Clustered), defaultdict(Clustered)
calib = defaultdict(Clustered)
calib_v = defaultdict(Clustered)
by_band_diff = defaultdict(Clustered)
signed = defaultdict(Clustered)
games = 0
for path in sorted(games_dir.glob("*.game.jsonl.gz")):
    for rec in read_records(path):
        decisions = rec.get("decisions") or []
        if not decisions or rec.get("winner") is None:
            continue
        commands = rec["commands"]
        count_at, turn_at, turn = {}, {}, 0
        for k, cs, cmd in walk_core(rec, verify=False):
            if cmd[0] == "init_side" and int(cmd[1]) == 1:
                turn += 1
            count_at[k], turn_at[k] = villages(cs), max(1, turn)
        last = count_at[len(commands) - 1]
        winner = int(rec["winner"])
        for side in (1, 2):
            mine = [d for d in decisions if int(d["side"]) == side]
            if not mine:
                continue
            z = 0.0 if winner == 0 else (1.0 if winner == side else -1.0)
            v = [float(d["v"]) for d in mine]
            w = lambda_weights(v, z, LAM)
            for t, d in enumerate(mine):
                k = d.get("cmd")
                if d.get("refused") or k is None or int(k) >= len(commands):
                    continue
                k = int(k)
                kind = commands[k][0]
                before, after = count_at[k], count_at.get(k + 1, last)
                if kind == "move":
                    kind = "move taking a village" if after[side] > before[side] else "other move"
                diff = before[side] - before[3 - side]
                lead = "more villages" if diff >= 2 else "fewer villages" if diff <= -2 else "level"
                for key in ((kind, "whole game"), (kind, part_of(turn_at[k])), ("all", part_of(turn_at[k])),
                            ("all", "whole game")):
                    w_acc[key].add(games, w[t])
                    zv_acc[key].add(games, z - v[t])
                    if t + 1 < len(v):
                        dv_acc[key].add(games, v[t + 1] - v[t])
                calib[band(v[t])].add(games, z)
                calib_v[band(v[t])].add(games, v[t])
                by_band_diff[(band(v[t]), lead)].add(games, z - v[t])
                if lead != "level":
                    x = (z - v[t]) * (1.0 if lead == "more villages" else -1.0)
                    signed["every position"].add(games, x)
                    if abs(v[t]) < 0.6:
                        signed["estimate under 0.6 either way"].add(games, x)
        games += 1

rows = {f"{k[0]} | {k[1]}": {"weight_lambda": w_acc[k].out(), "z_minus_v": zv_acc[k].out(),
                             "next_estimate_less_this": dv_acc[k].out()} for k in sorted(w_acc)}
result = {"games": games, "lambda": LAM, "by_kind_and_part": rows,
          "estimate_bands": {b: {"estimate": calib_v[b].out(), "result": calib[b].out()} for b in sorted(calib)},
          "result_less_estimate_by_band_and_villages": {f"{b} | {lead}": by_band_diff[(b, lead)].out()
                                                        for b, lead in sorted(by_band_diff)}}
out_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
print(f"{games} games; errors clustered by game")
print(f"{'kind | part':40s} {'n':>6s}  {'w(0.99)':>16s}  {'z - v':>16s}  {'v next - v':>16s}")
for name, r in rows.items():
    dv = r["next_estimate_less_this"] or {"mean": float("nan"), "se": float("nan")}
    print(f"{name:40s} {r['weight_lambda']['n']:6d}  {r['weight_lambda']['mean']:+.4f}±{r['weight_lambda']['se']:.4f}"
          f"  {r['z_minus_v']['mean']:+.4f}±{r['z_minus_v']['se']:.4f}  {dv['mean']:+.4f}±{dv['se']:.4f}")
print("the estimate's bands: estimate, result")
for b, r in result["estimate_bands"].items():
    print(f"  {b:20s} n={r['estimate']['n']:6d}  estimate {r['estimate']['mean']:+.3f}  result {r['result']['mean']:+.3f}±{r['result']['se']:.3f}")
print("result less estimate, toward the side with 2 or more villages more:")
for name in signed:
    r = signed[name].out()
    print(f"  {name:34s} n={r['n']:6d}  {r['mean']:+.4f}+-{r['se']:.4f}")
result["toward_the_village_lead"] = {name: signed[name].out() for name in signed}
out_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
print("result less estimate, by band and villages")
for name, r in result["result_less_estimate_by_band_and_villages"].items():
    print(f"  {name:36s} n={r['n']:6d}  {r['mean']:+.3f}±{r['se']:.3f}")
