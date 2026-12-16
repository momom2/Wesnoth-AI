"""same_group_again.py: does the card give one group's gradient twice?

Departure 11's first check (docs/large_network_prereg_20261204.md) read
one step of sixteen whose gradient norm agreed to 10 digits between the
two ways of waiting for the card, where 12 were registered. On every step
that differed at all, only the encoder's part differed. The check took for
granted that a gradient computed twice with nothing changed is the same.
This program measures that.

One group of the teaching (--chunk and --group, as the step's line in
log.jsonl names them) is differentiated --takes times in one process, from
the run's saved state, with the wait at each launch. Nothing is applied
between two takes: the weights, the games, the loss scale and the way of
the layers are the same. Each take's gradient is compared with the
first's, parameter by parameter.

    set HIP_VISIBLE_DEVICES=1
    <the ROCm venv>/python same_group_again.py --run <the teaching's folder> \
        --games-run <the simple loop's folder> --rounds 609 1027 --chunk 84 --group 25 --out <a new folder>

The run must be stopped first (a STOP file in its directory, and its tool
gone): one job is on the card at a time. Nothing is written in the run's
directory. It does not start while the machine's user's programs have the
card, and ends if they take it.

Exit status: 0 measured (out/result.json), 2 not run, 5 the tool failed or
a display reset happened.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from scripts.gpu_yield import GpuYield, tree_pids  # noqa: E402
from scripts.local_machine import ToolStopped, display_resets_since, require_visible_gpu, run_tool  # noqa: E402
from two_steps_both_ways import OTHERS_MB, tools_alive  # noqa: E402

TOOL = "training/metrics/wait_cause_20261216/same_group_again.py"


def compare(first: Dict, other: Dict) -> Dict:
    """`other` against `first`, two gradients {parameter: tensor}: per
    parameter group, the elements that differ, the largest difference in
    units of the float32 spacing at the element, and the group's norms;
    the parameters that differ, by name; the whole gradient's norms."""
    import torch

    from wesnoth_ai.param_groups import group_of

    groups: Dict[str, Dict] = {}
    names = []
    for name, a in first.items():
        b = other[name]
        g = groups.setdefault(group_of(name), {"elements": 0, "differ": 0, "largest_ulps": 0.0,
                                               "square_first": 0.0, "square_other": 0.0, "square_diff": 0.0})
        g["elements"] += a.numel()
        g["square_first"] += float((a.double() ** 2).sum())
        g["square_other"] += float((b.double() ** 2).sum())
        unlike = a != b
        n = int(unlike.sum())
        if not n:
            continue
        d = (a.double() - b.double())[unlike]
        # The spacing of float32 at the larger of the two: a difference of a few of them is a rounding's.
        spacing = torch.maximum(a[unlike].abs(), b[unlike].abs())
        spacing = torch.nextafter(spacing, torch.full_like(spacing, float("inf"))) - spacing
        ulps = float((d.abs() / spacing.double()).max())
        g["differ"] += n
        g["largest_ulps"] = max(g["largest_ulps"], ulps)
        g["square_diff"] += float((d ** 2).sum())
        rows = sorted({int(i) for i in unlike.nonzero()[:, 0]}) if a.dim() else []
        names.append({"parameter": name, "shape": list(a.shape), "differ": n, "largest_ulps": ulps,
                      "largest": float(d.abs().max()), "rows": rows[:16], "rows_in_all": len(rows)})
    out = {"groups": {}, "parameters": names}
    square = {"first": 0.0, "other": 0.0, "diff": 0.0}
    for k, g in groups.items():
        for which in square:
            square[which] += g[f"square_{which}"]
        out["groups"][k] = {"elements": g["elements"], "differ": g["differ"], "largest_ulps": g["largest_ulps"],
                            "norm_first": g["square_first"] ** 0.5, "norm_other": g["square_other"] ** 0.5,
                            "norm_of_difference": g["square_diff"] ** 0.5}
    first_norm, other_norm = square["first"] ** 0.5, square["other"] ** 0.5
    out.update({"grad_norm_first": first_norm, "grad_norm_other": other_norm,
                "grad_norm_relative_difference": abs(first_norm - other_norm) / first_norm if first_norm else 0.0,
                "norm_of_difference": square["diff"] ** 0.5,
                "same": not names})
    return out


def worker(a: argparse.Namespace) -> int:
    import torch

    from tools.pg_game_pass import GamePassConfig
    from tools.pg_loss_scale import LossScale
    from tools.pg_pass import network_of
    from tools.pg_teach import TeachPass, round_games

    c = json.loads((a.run / "config.json").read_text(encoding="utf-8"))
    state = torch.load(a.run / "state.pt", map_location="cpu", weights_only=True)
    device = torch.device("cuda")
    encoder, model = network_of(state["checkpoint"], device)
    records, players = round_games(a.games_run, *a.rounds)
    if len(records) != c["games"]:
        raise SystemExit(f"{len(records)} games where the teaching holds {c['games']}")
    order = sorted(records)
    random.Random(c["seed"]).shuffle(order)
    order = order[c["probe_games"]:]
    games = order[a.chunk * c["chunk_games"]:(a.chunk + 1) * c["chunk_games"]]
    config = GamePassConfig(streams=c["streams"], group_decisions=c["group_decisions"], slots=c["slots"],
                            workers=a.workers, fp16=c["fp16"], packed=c["packed"], verify=True,
                            recompute_layers_from=0)
    p = TeachPass((encoder, model), {g: records[g] for g in games}, {g: players[g] for g in games}, device,
                  config, f"{c['seed']}:{a.chunk}")
    scale = float(state["loss_scale"])
    p.loss_scale = LossScale()
    p.keep_layers_together(not a.layers_in_turn)
    print(json.dumps({"state_step": int(state["step"]), "chunk": a.chunk, "group": a.group, "groups": len(p.groups),
                      "loss_scale": scale, "layers_together": not a.layers_in_turn}), flush=True)
    first: Optional[Dict] = None
    try:
        for take in range(1, a.takes + 1):
            p.loss_scale.scale = p.loss_scale.smallest = scale       # the same scale at each take: none grows it
            p.loss_scale.finite_run = 0
            gradients = p.group_gradients(a.group)
            k, group, grad, r, seconds = next(gradients)
            host = {n: g.to("cpu", torch.float32) for n, g in grad.items()}
            row = {"take": take, "group": k, "game_sides": len(group), "decisions": int(r["decisions"]),
                   "loss": r["loss"], "sums": [float(x) for x in r["sums"]], "scale": r["scale"],
                   "finite": r["finite"], "seconds": seconds, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            del grad, r
            gradients.close()
            if first is None:
                first = host
            else:
                row["against_the_first"] = compare(first, host)
            del host
            with open(a.out / "takes.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row)[:1200], flush=True)
    finally:
        p.loader.close()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="the teaching's directory (read only)")
    ap.add_argument("--games-run", type=Path, required=True, help="the simple-loop run whose rounds hold the games")
    ap.add_argument("--rounds", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--group", type=int, required=True)
    ap.add_argument("--takes", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3, help="replay processes")
    ap.add_argument("--layers-in-turn", action="store_true", help="the layers in turn (default: kept together)")
    ap.add_argument("--out", type=Path, required=True, help="a new folder")
    ap.add_argument("--cut-min", type=float, default=30.0)
    ap.add_argument("--worker", action="store_true", help="(the program's own second process)")
    a = ap.parse_args(argv)
    if a.worker:
        return worker(a)
    if not (a.run / "STOP").exists() or tools_alive():
        print("the run is not stopped: a STOP file in its directory first, and its tool gone")
        return 2
    if a.out.exists() and any(a.out.iterdir()):
        print(f"{a.out} is not empty")
        return 2
    require_visible_gpu()
    policy = GpuYield(threshold=25.0, memory_mb=OTHERS_MB)

    def theirs() -> Optional[str]:
        return policy.busy_now(tree_pids(os.getpid()))

    why = theirs()
    if why:
        print(f"not started, the card is the user's ({why})")
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    cmd = [TOOL, "--worker", "--run", str(a.run), "--games-run", str(a.games_run), "--rounds",
           str(a.rounds[0]), str(a.rounds[1]), "--chunk", str(a.chunk), "--group", str(a.group), "--takes",
           str(a.takes), "--workers", str(a.workers), "--out", str(a.out)] + (
               ["--layers-in-turn"] if a.layers_in_turn else [])
    t0 = time.time()
    try:
        rc = run_tool(a.out, "takes", cmd, "takes.log", a.cut_min, sys.executable, poll=theirs, poll_s=30.0,
                      cwd=REPO, serialize=True)
    except ToolStopped as e:
        print(f"stopped ({e})")
        return 2
    resets = display_resets_since(t0)
    if rc != 0 or resets:
        print(f"the tool ended rc={rc}, display resets {resets}")
        return 5
    rows = [json.loads(line) for line in (a.out / "takes.jsonl").read_text(encoding="utf-8").splitlines()]
    result = {"takes": rows, "same": all(r["against_the_first"]["same"] for r in rows[1:])}
    (a.out / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for r in rows[1:]:
        c = r["against_the_first"]
        print(f"take {r['take']}: {'the same to the bit' if c['same'] else 'DIFFERENT'}; the gradient's norm "
              f"differs by {c['grad_norm_relative_difference']:.1e} of itself; "
              + "; ".join(f"{k}: {g['differ']} of {g['elements']} elements, at most {g['largest_ulps']:.1f} spacings"
                          for k, g in c["groups"].items() if g["differ"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
