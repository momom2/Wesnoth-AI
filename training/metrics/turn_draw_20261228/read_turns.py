"""How much of self-play's lesson each turn carries, and what learning from a weighted draw of the turns would
cost in noise (README.md).

    read_turns.py OUT --net pi.pt --adam adam.pt --run <simple_loop> --rounds 1033 1040 [--games 5] [--read-only]

One line a turn in OUT/turns.jsonl: its rows, its decisions, what the play logged of them, and per weight of the
lesson the squared size of its own gradient, the memory it read held fixed; one line a game-side in OUT/sides.jsonl:
the squared size of its turns' sum, and how far that is from the uncut gradient. OUT/result.json has what a draw of
a share of the rows costs.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO), str(HERE.parent / "lesson_weight_20261228")]

from read_weights import WEIGHTS, Reading  # noqa: E402
from tools.pg_game_pass import GamePassConfig  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.turn_walk import turns_of  # noqa: E402
from wesnoth_ai.host_copy import to_device, to_host  # noqa: E402

UNCUT = "0.99"                      # the weight whose uncut gradient is taken too
SHARES = (1.0, 0.7, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1)
LEAST = 0.05                        # a turn's least chance to be drawn, so that none weighs over 20 times


def read_side(p, side, metric, scale):
    """(a line a turn, the side's line), or None where a gradient was not finite."""
    rows = p.loader.side(side.file, side.side)
    weights = [w[0] for w in p.weights_of([side], [rows])]
    turns = turns_of(rows, [0.0] * len(rows), None, p.model.turn_form)
    params = [x for _, x in p.named]
    cuts = np.cumsum([len(t.positions) for t in turns])[:-1]
    of_turn = [np.split(np.asarray(w, dtype=np.float32), cuts) for w in weights]

    def size(grads):
        return sum((g.float() ** 2 * m).sum(dtype=torch.float64) for g, m in zip(grads, metric) if g is not None)

    def gradient(logp, w, inputs, wrote=None, owed=None):
        ends = [(to_device(torch.from_numpy(w), p.device, pin=False) * logp).sum() * scale]
        begins = [None]
        if owed is not None:
            ends.append(wrote.float())
            begins.append(owed)
        return torch.autograd.grad(ends, inputs, begins, retain_graph=True, allow_unused=True)

    def add(total, grads):
        for s, g in zip(total, grads):
            if g is not None:
                s += g.float()

    memory = p.model.initial_memory(p.config.slots).to(p.device)[None].detach()
    kept, sizes = [], []
    sums = [[torch.zeros_like(x, dtype=torch.float32) for x in params] for _ in WEIGHTS]
    for t, turn in enumerate(turns):
        kept.append(memory)
        logp, wrote = p.forward_turns([turn], memory, t + 1 < len(turns))
        for k in range(len(WEIGHTS)):
            grads = gradient(logp, of_turn[k][t], params)
            sizes.append(size(grads))
            add(sums[k], grads)
        memory = None if wrote is None else wrote.detach().float()
        del logp, wrote, grads
    uncut, owed = [torch.zeros_like(x, dtype=torch.float32) for x in params], None
    for t in reversed(range(len(turns))):
        held = kept[t].requires_grad_()
        logp, wrote = p.forward_turns([turns[t]], held, t + 1 < len(turns))
        *grads, owed = gradient(logp, of_turn[list(WEIGHTS).index(UNCUT)][t], [*params, held], wrote, owed)
        add(uncut, grads)
        del logp, wrote, grads
    whole = [size(s) for s in sums]
    own = sums[list(WEIGHTS).index(UNCUT)]
    whole += [size(uncut), size([a - b for a, b in zip(uncut, own)])]
    read = to_host(torch.stack([*sizes, *whole])).numpy() / scale ** 2
    if not np.isfinite(read).all():
        return None
    per_turn = read[:len(sizes)].reshape(len(turns), len(WEIGHTS))
    lines = []
    for t, turn in enumerate(turns):
        chance = np.exp([x.logp for x in turn.positions])
        w = {name: of_turn[k][t].astype(np.float64) for k, name in enumerate(WEIGHTS)}
        lines.append({"game": side.file, "side": side.side, "turn": t, "decisions": len(turn.positions),
                      "rows": int(turn.rows.rows) + 2 * p.config.slots,
                      "w2": {n: float((x ** 2).sum()) for n, x in w.items()},
                      "w2_unlikely": {n: float((x ** 2 * (1 - chance) ** 2).sum()) for n, x in w.items()},
                      "g2": dict(zip(WEIGHTS, per_turn[t].tolist()))})
    sides = read[len(sizes):]
    return lines, {"game": side.file, "side": side.side, "turns": len(turns),
                   "g2": dict(zip(WEIGHTS, sides[:len(WEIGHTS)].tolist())), "uncut_g2": float(sides[-2]),
                   "cut_part_g2": float(sides[-1])}


def draw(strength, cost, share):
    """Each turn's chance, in proportion to its strength over the root of its cost, at least LEAST and at most 1, so
    that the rows drawn are `share` of all on average."""
    lo, hi = 0.0, 1e12
    of = strength / np.sqrt(cost) / np.mean(strength / np.sqrt(cost))
    for _ in range(200):
        mid = (lo + hi) / 2 if hi < 1e11 else max(1.0, lo * 2)
        p = np.clip(mid * of, LEAST, 1.0)
        if (p * cost).sum() < share * cost.sum():
            lo = mid
            if mid > 1e11:
                break
        else:
            hi = mid
    return np.clip(hi * of, LEAST, 1.0)


def verdict(out):
    """Per weight of the lesson and rule: how much a draw of a share of the rows raises the noise of a round's sum,
    in squares. The drawing adds g^2 (1 / p - 1) a turn to what the game-sides' sums vary by already."""
    turns, sides = ([json.loads(x) for x in open(out / name, encoding="utf-8")] for name in ("turns.jsonl", "sides.jsonl"))
    cost = np.array([t["rows"] for t in turns], dtype=float)
    result = {"turns": len(turns), "sides": len(sides), "rows": cost.sum(),
              "memory_part": sum(s["cut_part_g2"] for s in sides) / sum(s["uncut_g2"] for s in sides), "noise": {}}
    for name in WEIGHTS:
        g2 = np.array([t["g2"][name] for t in turns])
        whole = sum(s["g2"][name] for s in sides)
        rules = {"even": np.ones_like(g2), "w": np.sqrt([t["w2"][name] for t in turns]),
                 "w, unlikely": np.sqrt([t["w2_unlikely"][name] for t in turns]), "the size itself": np.sqrt(g2)}
        of = {"turns_together": whole / g2.sum()}
        for rule, strength in rules.items():
            of[rule] = {}
            for share in SHARES:
                p = draw(np.maximum(strength, 1e-12), cost, share)
                of[rule][str(share)] = 1.0 + float((g2 * (1.0 / p - 1.0)).sum() / whole)
        result["noise"][name] = of
        print(name, json.dumps({k: v if isinstance(v, float) else {s: round(x, 3) for s, x in v.items()}
                                for k, v in of.items()}), flush=True)
    print("the memory's part of the uncut gradient, squares:", result["memory_part"])
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--adam", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--rounds", type=int, nargs=2, required=True)
    ap.add_argument("--games", type=int, default=5, help="games a round")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--read-only", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.read_only:
        device = torch.device(args.device)
        network = network_of(torch.load(args.net, map_location="cpu", weights_only=True), device)
        state = torch.load(args.adam, map_location="cpu", weights_only=True)
        second = {n: state["optimizer"]["state"][i]["exp_avg_sq"] for i, n in enumerate(state["names"])}
        begun = time.time()
        with open(args.out / "turns.jsonl", "w", encoding="utf-8") as a, \
                open(args.out / "sides.jsonl", "w", encoding="utf-8") as b:
            for k in range(args.rounds[0], args.rounds[1] + 1):
                folder = args.run / f"round_{k:04d}" / "games_self"
                records = {q.name.split(".")[0]: q for q in sorted(folder.glob("game_*.game.jsonl.gz"))[:args.games]}
                p = Reading(None, records, device, GamePassConfig(streams=1, workers=args.workers, recompute=False, packed=True,
                                                                  fp16=device.type == "cuda"), network=network)
                # The optimizer's own metric: 1 / sqrt(its second average); 0 for a table it has not met.
                metric = [to_device(1.0 / second[n].float().sqrt().clamp_min(1e-12)
                                    if n in second and second[n].shape == x.shape else torch.zeros(x.shape), device, pin=False)
                          for n, x in p.named]
                p.loader.prefetch({g.file for g in p.sides})
                scale = 2.0 ** 12 if device.type == "cuda" else 1.0
                for side in p.sides:
                    while (got := read_side(p, side, metric, scale)) is None:
                        scale /= 2
                    for line in got[0]:
                        a.write(json.dumps({"round": k, **line}) + "\n")
                    b.write(json.dumps({"round": k, **got[1]}) + "\n")
                p.loader.close()
                print(f"round {k}: {len(p.sides)} game-sides, {time.time() - begun:.0f} s in all, scale {scale:g}", flush=True)
    verdict(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
