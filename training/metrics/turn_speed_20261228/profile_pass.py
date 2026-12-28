"""Where self-play's learning pass spends its time, by operation and by the place in the code that asks for it.

    AMD_SERIALIZE_KERNEL=3 <ROCm python> profile_pass.py OUT.json --net PI --games FOLDER [--loss-scale-from GRAD_JSON]

One group of the games (32 game-sides) is walked back over the memories its play kept. With each launch waited for, the
host's time in an operation is the card's. The group is taken three times unprofiled first: its time as it runs, and
what is made at a first use is made.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parents[3] / "tools")]

from tools.pg_game_pass import GamePass, GamePassConfig, game_records  # noqa: E402

OURS = ("wesnoth_ai", "turn_walk", "pg_")
BACKWARD = "autograd::engine::evaluate_function: "


def place_of(event) -> str:
    """Our function that an operation was asked from, or the forward operation whose backward it is in."""
    up = event.cpu_parent
    while up is not None and not up.name.startswith("autograd::engine"):
        if ".py(" in up.name and any(w in up.name for w in OURS):
            break
        up = up.cpu_parent
    return "none" if up is None else up.name.replace("\\", "/").split("/")[-1].replace(BACKWARD, "back of ")


def profiled(p: GamePass, group, stack: bool):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_stack=stack) as prof:
        p._group_gradient(group)
    return prof


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--loss-scale-from", type=Path)
    ap.add_argument("--streams", type=int, default=32)
    ap.add_argument("--group-decisions", type=int, default=8192)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cuda = a.device != "cpu"
    left = json.loads(a.loss_scale_from.read_text(encoding="utf-8"))["loss_scale"] if a.loss_scale_from and cuda else None
    p = GamePass(a.net, game_records([a.games]), torch.device(a.device), GamePassConfig(
        streams=a.streams, group_decisions=a.group_decisions, fp16=cuda, packed=True, lam=0.95, both_estimates=True,
        played_memories=True, loss_scale=left))
    group, told = p.groups[0], {}
    for _ in range(3 if cuda else 1):
        begun = p._clock()
        r = p._group_gradient(group)[1]
        told = {"decisions": r["decisions"], "forwards": r["steps"], "ms_a_decision": 1e3 * (p._clock() - begun) / r["decisions"]}
        print(told, flush=True)
    ops = profiled(p, group, stack=False).key_averages()
    told["ops"] = [{"op": e.key, "calls": e.count, "ms": round(e.self_cpu_time_total / 1e3, 2)}
                   for e in sorted(ops, key=lambda e: -e.self_cpu_time_total)[:90]]
    places = defaultdict(lambda: [0, 0.0])
    for e in profiled(p, group, stack=True).events():
        if ".py(" not in e.name and not e.name.startswith("<"):          # a Python function's operations are its children
            at = places[(e.name, place_of(e))]
            at[0], at[1] = at[0] + 1, at[1] + e.self_cpu_time_total / 1e3
    told["places"] = [{"op": op, "at": at, "calls": n, "ms": round(ms, 2)}
                      for (op, at), (n, ms) in sorted(places.items(), key=lambda x: -x[1][1])[:200]]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(told, indent=1) + "\n", encoding="utf-8")
    for row in told["places"][:60]:
        print(f"{row['ms']:9.1f} ms {row['calls']:7d}  {row['op']:36s} {row['at']}")


if __name__ == "__main__":
    main()
