"""one_group_both_ways.py: does the trunk's float16 copy give the card's gradient, and faster?

The teaching's step casts the trunk's float32 weights to float16 in both
forwards of every time step, under the float16 autocast. Since
feature/fp16-trunk-weights the trunk's linears read them from a copy made
once a change of the weights (wesnoth_ai/fp16_weights.py). On the CPU the
gradient is the same to the bit (tests/test_fp16_weights.py). This program
reads it on the card, with the speed and the memory the copy changes.

One group of the teaching is differentiated from its saved state in the
two ways, layers kept together as the run keeps them, with the wait at
each launch (AMD_SERIALIZE_KERNEL=3). The group is the one the teaching
takes next, or the first after it in its chunk of at most MAX_TIME_STEPS
time steps (or --chunk and --group):
- old: torch's autocast alone, as `_step` entered it before the branch
  (the trunk then runs main's code at d14dfc12 to the call);
- new: `WesnothModel.autocast_with_copy`.

Three fresh processes, one after the other:
- `paired`: a first take the old way, which also warms the process, then
  new, old, old, new. Each take's gradient is compared on the host with
  the first take of its way and with the other way's. Readings: the
  loss, the sums and the seconds of each take.
- `old` and `new`: one take each in a process of its own. Readings: what
  the process holds on the card after it (`own_mb`, Windows' counters, as
  the teaching reads it before a step) and torch's peaks. The old process
  holds the fused loop's float16 copy before its take, as the teaching's
  process does from its first probe on.

    set HIP_VISIBLE_DEVICES=1
    <the ROCm venv>\\python training\\metrics\\fp16_weights_20261218\\one_group_both_ways.py --run <the teaching's folder> --games-run <the simple loop's folder> --rounds 609 1027 --out <a new folder>

The run must be stopped first (a STOP file in its directory, and its tool
gone). Nothing is written in the run's directory. It does not start while
the machine's user's programs hold the card, and ends if they take it.
README.md beside it holds the decision rule.

It prints ADOPT, OPEN (run it again) or DO NOT ADOPT. Exit status: 0
measured (out/result.json), 2 not run, 5 a tool failed or a display reset
or a start of the display driver happened.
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
WAIT_CAUSE = REPO / "training" / "metrics" / "wait_cause_20261216"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WAIT_CAUSE))

from scripts.gpu_yield import GpuYield, tree_pids  # noqa: E402
from scripts.local_machine import (ToolStopped, display_driver_starts_since, display_resets_since,  # noqa: E402
                                   require_visible_gpu, run_tool)
from same_group_again import compare  # noqa: E402
from two_steps_both_ways import OTHERS_MB, tools_alive  # noqa: E402

TOOL = "training/metrics/fp16_weights_20261218/one_group_both_ways.py"
ORDERS = {"paired": ["old", "new", "old", "old", "new"], "old": ["old"], "new": ["new"]}
# A take is one group's pass: about 0.44 s a time step serialized with the layers together (the run's log.jsonl,
# steps 1,813 to 2,504, median), so at most 88 s at this many time steps, and seven takes about 10 card-minutes.
# The median group of the run's first 4,000 steps has 241 time steps, the largest 1,361.
MAX_TIME_STEPS = 200
CUT_MIN = {"paired": 15.0, "old": 6.0, "new": 6.0}      # the takes at most, and the loading
# What the card does not repeat by itself in one way, and the most float32 spacings between two takes it was
# read at: the one token row every position reads (training/metrics/wait_cause_20261216/README.md,
# same_group_again.py: about 30 of its 1,024 elements, at most 32 spacings, in three takes against a first).
UNREPEATED_ULPS = {"encoder.end_turn_token": 32.0}


def worker(a: argparse.Namespace) -> int:
    import torch

    from tools.pg_game_pass import GamePassConfig
    from tools.pg_loss_scale import LossScale
    from tools.pg_pass import network_of
    from tools.pg_teach import TeachPass, card_memory, round_games
    from wesnoth_ai.model import WesnothModel

    with_copy = WesnothModel.autocast_with_copy

    def autocast_alone(self, device_type, dtype, enabled):
        return torch.autocast(device_type, dtype=dtype, enabled=enabled)

    c = json.loads((a.run / "config.json").read_text(encoding="utf-8"))
    state = torch.load(a.run / "state.pt", map_location="cpu", weights_only=True)
    chunk = int(state["chunk"]) if a.chunk is None else a.chunk
    group = int(state["group"]) if a.group is None else a.group
    device = torch.device("cuda")
    encoder, model = network_of(state["checkpoint"], device)
    records, players = round_games(a.games_run, *a.rounds)
    if len(records) != c["games"]:
        raise SystemExit(f"{len(records)} games where the teaching holds {c['games']}")
    order = sorted(records)
    random.Random(c["seed"]).shuffle(order)
    order = order[c["probe_games"]:]
    games = order[chunk * c["chunk_games"]:(chunk + 1) * c["chunk_games"]]
    config = GamePassConfig(streams=c["streams"], group_decisions=c["group_decisions"], slots=c["slots"],
                            workers=a.workers, fp16=c["fp16"], packed=c["packed"], verify=True,
                            recompute_layers_from=0)
    p = TeachPass((encoder, model), {g: records[g] for g in games}, {g: players[g] for g in games}, device,
                  config, f"{c['seed']}:{chunk}")

    def time_steps(k: int) -> int:
        return max(p.lengths[g] for g in p.groups[k])

    if a.group is None:
        group = next((k for k in range(group, len(p.groups)) if time_steps(k) <= MAX_TIME_STEPS), len(p.groups))
    if group >= len(p.groups):
        p.loader.close()
        print(f"chunk {chunk}'s {len(p.groups)} groups hold none to take (--group, or of at most {MAX_TIME_STEPS} "
              f"time steps from the teaching's next on): pass --chunk and --group", flush=True)
        return 2
    scale = float(state["loss_scale"])
    p.loss_scale = LossScale()
    p.keep_layers_together(True)
    if a.part == "old":
        model._weight_copy(torch.float16, torch.float32, device)    # the fused loop's copy, as after a probe
    print(json.dumps({"part": a.part, "state_step": int(state["step"]), "chunk": chunk, "group": group,
                      "time_steps": time_steps(group), "groups": len(p.groups), "loss_scale": scale,
                      "hip": torch.version.hip,
                      "device": torch.cuda.get_device_name(device)}), flush=True)
    firsts: Dict[str, Dict] = {}
    try:
        for take, way in enumerate(ORDERS[a.part], start=1):
            WesnothModel.autocast_with_copy = with_copy if way == "new" else autocast_alone
            p.loss_scale.scale = p.loss_scale.smallest = scale      # the same scale at each take: none grows it
            p.loss_scale.finite_run = 0
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            gradients = p.group_gradients(group)
            k, sides, grad, r, seconds = next(gradients)
            host = {n: g.to("cpu", torch.float32) for n, g in grad.items()}
            del grad
            gradients.close()
            reading = card_memory()
            row = {"take": take, "way": way, "chunk": chunk, "group": k, "game_sides": len(sides), "decisions": int(r["decisions"]),
                   "time_steps": int(r["steps"]), "loss": r["loss"], "sums": [float(x) for x in r["sums"]],
                   "scale": r["scale"], "finite": r["finite"], "seconds": seconds,
                   "peak_allocated_mb": torch.cuda.max_memory_allocated(device) / 2 ** 20,
                   "peak_reserved_mb": torch.cuda.max_memory_reserved(device) / 2 ** 20,
                   "own_mb": None if reading is None else reading[1],
                   "others_mb": None if reading is None else reading[0],
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            del r
            for other, first in firsts.items():
                row[f"against_the_first_{other}"] = compare(first, host)
            firsts.setdefault(way, host)
            del host
            with open(a.out / "takes.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"part": a.part, **row}) + "\n")
            print(json.dumps(row)[:1200], flush=True)
    finally:
        p.loader.close()
    return 0


def decide(rows: List[Dict]) -> Dict:
    """The decision rule of README.md on the takes' rows."""
    paired = [r for r in rows if r["part"] == "paired"]
    # Per parameter that differs, its widest difference in float32 spacings: between the old way's takes (what
    # the card does not repeat by itself), between the new way's, and between the two ways.
    spread: Dict[str, Dict[str, float]] = {"old": {}, "new": {}, "across": {}}
    for r in paired:
        for key, c in r.items():
            if key.startswith("against_the_first_"):
                held = spread[r["way"]] if key == f"against_the_first_{r['way']}" else spread["across"]
                for d in c["parameters"]:
                    held[d["parameter"]] = max(held.get(d["parameter"], 0.0), d["largest_ulps"])
    card = spread["old"]
    widest = {n: max(spread["across"].get(n, 0.0), spread["new"].get(n, 0.0))
              for n in set(spread["across"]) | set(spread["new"])}
    # A parameter the card repeats must not differ; one it does not repeat may differ as much as it does by itself:
    # in this check's old way, or, for the token row, as it was read before (UNREPEATED_ULPS).
    unlike = sorted(n for n in widest if n not in card and n not in UNREPEATED_ULPS)
    wider = sorted(n for n, u in widest.items() if n in card and n not in UNREPEATED_ULPS and u > card[n])
    token_wider = sorted(n for n, u in widest.items()
                         if n in UNREPEATED_ULPS and u > max(card.get(n, 0.0), UNREPEATED_ULPS[n]))
    readings = {w: {(r["loss"], tuple(r["sums"])) for r in paired if r["way"] == w} for w in ("old", "new")}
    repeated = all(len(v) == 1 for v in readings.values())
    same = repeated and readings["old"] == readings["new"]
    if unlike or wider or not same:
        exact = "no"
    else:
        # Only the token row past its bar, every other parameter the same: chance, most likely, since a change in
        # the trunk's arithmetic would show in the trunk's own gradients, which the card repeats.
        exact = "open" if token_wider else "yes"
    timed = paired[1:]                                   # the first take warms the process
    seconds = {w: [r["seconds"] for r in timed if r["way"] == w] for w in ("old", "new")}
    mean = {w: sum(v) / len(v) for w, v in seconds.items()}
    # Faster or slower only by more than the takes of one way differ among themselves.
    noise = max(max(v) - min(v) for v in seconds.values())
    gap = mean["old"] - mean["new"]
    speed = "faster" if gap > noise else "slower" if -gap > noise else "not resolved"
    if exact == "no" or speed == "slower":
        decision = "DO NOT ADOPT"
    elif exact == "yes" and speed == "faster":
        decision = "ADOPT"
    else:
        decision = "OPEN"
    alone = {r["part"]: r for r in rows if r["part"] in ("old", "new")}
    return {"decision": decision, "exact": exact, "speed": speed,
            "differ_where_the_old_way_repeats": unlike, "differ_wider_than_the_old_way": wider,
            "token_row_wider_than_its_bar": token_wider,
            "not_repeated_by_the_old_way": card, "not_repeated_by_the_new_way": spread["new"],
            "widest_against_the_old_way": spread["across"],
            "loss_and_sums_repeated_within_each_way": repeated, "loss_and_sums_the_same": same,
            "seconds": seconds, "seconds_old": mean["old"], "seconds_new": mean["new"],
            "seconds_within_a_way": noise, "time_saved": 1.0 - mean["new"] / mean["old"],
            "own_mb": {w: alone[w]["own_mb"] for w in alone},
            "peak_allocated_mb": {w: alone[w]["peak_allocated_mb"] for w in alone},
            "peak_reserved_mb": {w: alone[w]["peak_reserved_mb"] for w in alone}}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="the teaching's directory (read only)")
    ap.add_argument("--games-run", type=Path, required=True, help="the simple-loop run whose rounds hold the games")
    ap.add_argument("--rounds", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    ap.add_argument("--chunk", type=int, default=None, help="default: the state's, the group the teaching takes next")
    ap.add_argument("--group", type=int, default=None)
    ap.add_argument("--workers", type=int, default=3, help="replay processes")
    ap.add_argument("--out", type=Path, required=True, help="a new folder")
    ap.add_argument("--part", choices=sorted(ORDERS), help="(the program's own second process)")
    a = ap.parse_args(argv)
    if a.part:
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
    t0 = time.time()
    for part in ("paired", "old", "new"):
        cmd = [TOOL, "--part", part, "--run", str(a.run), "--games-run", str(a.games_run), "--rounds",
               str(a.rounds[0]), str(a.rounds[1]), "--workers", str(a.workers), "--out", str(a.out)]
        cmd += ["--chunk", str(a.chunk)] if a.chunk is not None else []
        cmd += ["--group", str(a.group)] if a.group is not None else []
        try:
            rc = run_tool(a.out, part, cmd, "takes.log", CUT_MIN[part], sys.executable, poll=theirs, poll_s=30.0,
                          cwd=REPO, serialize=True)
        except ToolStopped as e:
            print(f"stopped ({e})")
            return 2
        resets, starts = display_resets_since(t0), display_driver_starts_since(t0)
        if rc == 2 and not resets and not starts:
            print(f"{part}: not run (takes.log)")
            return 2
        if rc != 0 or resets or starts:
            print(f"{part}: the tool ended rc={rc}, display resets {resets}, display driver starts {starts}")
            return 5
    rows = [json.loads(line) for line in (a.out / "takes.jsonl").read_text(encoding="utf-8").splitlines()]
    taken = {(r["chunk"], r["group"]) for r in rows}
    if len(taken) != 1:
        print(f"the three processes took different groups {sorted(taken)}: not read")
        return 2
    result = {"decision": decide(rows), "takes": rows}
    (a.out / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    d = result["decision"]
    print(f"exact: {d['exact']} (loss and sums the same: {d['loss_and_sums_the_same']}; differ where the old way "
          f"repeats: {d['differ_where_the_old_way_repeats'] or 'none'}; wider than the old way: "
          f"{d['differ_wider_than_the_old_way'] or 'none'}; the token row past its bar: "
          f"{d['token_row_wider_than_its_bar'] or 'no'}; not repeated by the old way: "
          f"{d['not_repeated_by_the_old_way'] or 'none'})")
    print(f"speed: {d['speed']}: seconds a take old {d['seconds']['old']}, new {d['seconds']['new']} "
          f"({100 * d['time_saved']:+.1f}% saved, takes of one way within {d['seconds_within_a_way']:.2f} s); "
          f"own_mb {d['own_mb']}; torch's peak allocated {d['peak_allocated_mb']}")
    print({"ADOPT": "ADOPT", "OPEN": "OPEN: run the check again", "DO NOT ADOPT": "DO NOT ADOPT"}[d["decision"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
