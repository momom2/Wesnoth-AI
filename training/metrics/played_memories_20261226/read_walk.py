"""read_walk.py: the own games' pass as it is, two forwards a decision, and walked back over the memories the play
kept, with one, over the same games of the larger network. README.md beside this file registers the reading.

    <.venv python> read_walk.py <network> <short games> <out, new>

Plays GAMES games of the network against itself by the loop's own command, the memories kept, and runs the loop's own
pass over them in both forms: the times, what each holds of the card, how far the two gradients are apart. Then both
over the two short games that reference.py prepared, against their float32 gradient. The card must be free: it runs at
a stop of the run (scripts/move_pin.py's program after `--`). <out>/result.json has the readings and the rule's
answers. The gradients stay, 640 MB each, until the reading is written down.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.gpu_yield import GpuYield  # noqa: E402
from scripts.local_machine import require_visible_gpu  # noqa: E402
from scripts.simple_loop_play import GAME_TIMEOUT_MIN, count_results, play_argv  # noqa: E402
from training.metrics.large_network_20261204.chain_20261207 import IN_TURN_FROM, MATCH_MB  # noqa: E402
from training.metrics.serve_memory_20261225.pass_memory import pass_cmd  # noqa: E402
from training.metrics.serve_memory_20261225.serve_memory import (  # noqa: E402
    FORWARD_CAP, SEED_BASE, WORKER_GAMES, last_counters, watched,
)

GAMES = 8
WAYS = {"two_forwards": [], "walk_back": ["--played-memories"]}
CUT_S = 900.0                    # the play's, and each pass's
READ = ("decisions", "shadow", "norm", "replay", "value", "rate", "peak_memory_mb", "loss_scale", "groups")
# The rule (README.md).
FASTER, NEAR, FARTHER, APART, MORE_MB, GAP = 0.85, 0.02, 2.0, 0.05, 100, 0.001


def apart(one: Path, two: Path) -> Dict[str, Dict[str, float]]:
    """{group of parameters, "all" first: the norm of `one`'s gradient, the
    difference's in units of it, and their cosine}."""
    import torch
    from wesnoth_ai.param_groups import GROUP_ORDER, group_of
    a, b = (torch.load(p, map_location="cpu", weights_only=True)["total"] for p in (one, two))
    sums = {g: [0.0] * 4 for g in ("all", *GROUP_ORDER)}
    for n in a:
        x, y = a[n].double().flatten(), b[n].double().flatten()
        for g in ("all", group_of(n)):
            for i, v in enumerate(((x - y).square().sum(), x.square().sum(), y.square().sum(), x @ y)):
                sums[g][i] += float(v)
    return {g: {"norm": x2 ** 0.5, "difference": (d2 / x2) ** 0.5, "cosine": xy / (x2 * y2) ** 0.5}
            for g, (d2, x2, y2, xy) in sums.items() if x2 > 0 and y2 > 0}


def verdict(r: Dict) -> Dict[str, bool]:
    one, two = (r[w] for w in WAYS)
    far = r["from_float32"]
    return {"time": r["seconds_ratio"] <= FASTER,
            "gradient": r["apart"]["all"]["difference"] <= APART and all(
                far["walk_back"][g]["difference"] <= max(NEAR, FARTHER * now["difference"])
                for g, now in far["two_forwards"].items()),
            "card": max(two["held_mb"]) <= max(one["held_mb"]) + MORE_MB,
            "memories": all(r[w]["replay"].get("memory_gap", float("inf")) <= GAP
                            for w in ("walk_back", "short_walk_back"))}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("network", type=Path)
    ap.add_argument("short", type=Path, help="reference.py's folder: two games, their memories and float32.pt")
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    require_visible_gpu()
    yields = GpuYield(threshold=25.0, memory_mb=MATCH_MB)
    why = yields.busy_now({os.getpid()})
    if why:
        print(f"not started, the card is the user's ({why})")
        return 2
    a.out.mkdir(parents=True)
    games, result = a.out / "games", {}
    play = play_argv("a", a.network, "b", a.network, games, GAMES, SEED_BASE, GAMES, WORKER_GAMES, GAME_TIMEOUT_MIN,
                     FORWARD_CAP, log_memories=True)
    parts = [("play", play)] + [
        (which + way, pass_cmd(a.network, folder, a.out / f"{which}{way}.pt")
         + ["--recompute-layers-from", str(IN_TURN_FROM), *more])
        for which, folder in (("", games), ("short_", a.short)) for way, more in WAYS.items()]
    for name, cmd in parts:
        got = result[name] = watched(cmd, REPO, a.out / f"{name}.log", CUT_S, yields)
        well = got["ended_by_itself"] == 0
        if name == "play":
            got["games"], got["served"] = count_results(games), last_counters(games)
            well = got["ended_by_itself"] in (0, 4) and got["games"] == GAMES
        elif well:
            kept = json.loads((a.out / f"{name}.json").read_text(encoding="utf-8"))
            got.update({k: kept[k] for k in READ})
        print(name, {k: v for k, v in got.items() if k not in ("every_5_s", "groups", "code", "served")}, flush=True)
        if not well or got["stepped_aside"] or got["display_resets"]:
            print("it did not end well: the parts after it are not run")
            break
    else:
        one, two = (result[w] for w in WAYS)
        result["seconds_ratio"] = two["rate"]["seconds"] / one["rate"]["seconds"]
        result["apart"] = apart(*(a.out / f"{w}.pt" for w in WAYS))
        result["from_float32"] = {w: apart(a.short / "float32.pt", a.out / f"short_{w}.pt") for w in WAYS}
        result["verdict"] = verdict(result)
        for x, y in zip(one["groups"], two["groups"]):
            print(f"group of {x['decisions']} decisions, {x['steps']} time steps: {x['seconds']:.1f} s and "
                  f"{y['seconds']:.1f}, memory gap {y.get('memory_gap')}")
        for name, r in (("the two forms", result["apart"]), *result["from_float32"].items()):
            print(name, {g: f"{v['difference']:.3g} ({v['cosine']:.6f})" for g, v in r.items()})
        print("seconds", result["seconds_ratio"], "verdict", result["verdict"])
    (a.out / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0 if "verdict" in result else 1


if __name__ == "__main__":
    raise SystemExit(main())
