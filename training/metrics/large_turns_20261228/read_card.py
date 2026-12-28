"""The larger network in the turn form on the card: the time, the memory and the
gradient of teaching steps on real games, by how many rows a forward of turns
holds and whether it takes its layers in turn (README.md).

    read_card.py OUT --start pi_ema.pt --teacher pi.pt --run <simple_loop> --round 1040 [--games 6]

Run it as the runs' passes are (the copies in the kernels' queue), at a stop of
the run. OUT/result.json takes each setting's reading as it comes.

--profile ROWS IN_TURN_FROM: in place of the settings, where one group's
gradient spends its time at this one, by operation (OUT/profile.json). Run that
with AMD_SERIALIZE_KERNEL=3, under which an operation's time on the processor is
its kernel's on the card.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.pg_game_pass import GamePassConfig  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_teach import TeachPass, round_games, step_readings  # noqa: E402
from tools.turn_laws import Teacher  # noqa: E402
from wesnoth_ai.turn_form import turn_form_of  # noqa: E402

# (rows a forward holds at most, the rows from which it takes its layers in turn; None: never)
SETTINGS = ((2_500, 2_750), (4_000, 2_750), (4_000, 4_500), (6_000, 2_750), (6_000, 4_500), (12_000, 2_750))


def profile(p: TeachPass, out: Path, cuda: bool) -> None:
    groups = p.group_gradients()
    next(groups)                                               # the pool filled, the kernels compiled
    if cuda:
        torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        k, _, grad, r, seconds = next(groups)
        del grad
    ops = sorted(prof.key_averages(), key=lambda e: -e.self_cpu_time_total)
    rows = [{"op": e.key, "calls": e.count, "ms": round(e.self_cpu_time_total / 1e3, 2)} for e in ops[:60]]
    told = {"group": k, "decisions": r["decisions"], "rows": r["rows"], "forwards": r["steps"], "seconds": seconds,
            "all_ops_ms": round(sum(e.self_cpu_time_total for e in ops) / 1e3, 1), "ops": rows}
    (out / "profile.json").write_text(json.dumps(told, indent=1) + "\n", encoding="utf-8")
    print({x: y for x, y in told.items() if x != "ops"}, flush=True)
    for row in rows[:40]:
        print(f"{row['ms']:9.1f} ms {row['calls']:7d}  {row['op']}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--start", type=Path, required=True)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--games", type=int, default=6)
    ap.add_argument("--near", type=int, default=1)
    ap.add_argument("--groups", type=int, default=3)
    ap.add_argument("--minutes", type=float, default=12.0, help="no setting starts later than this")
    ap.add_argument("--profile", type=int, nargs=2, default=None, metavar=("ROWS", "IN_TURN_FROM"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.profile and args.device == "cuda" and os.environ.get("AMD_SERIALIZE_KERNEL") != "3":
        ap.error("the profile needs AMD_SERIALIZE_KERNEL=3")
    begun, device, cuda = time.time(), torch.device(args.device), args.device == "cuda"
    args.out.mkdir(parents=True, exist_ok=True)
    records, players = round_games(args.run, args.round, args.round)
    names = sorted(records)[:args.games]
    records, players = {g: records[g] for g in names}, {g: players[g] for g in names}
    teacher = Teacher(args.teacher, args.out / "laws", device, workers=3)
    laws = teacher.write(records, [(g, s) for g in names for s in (1, 2)])
    del teacher
    print("the teacher's laws:", laws, flush=True)
    start = torch.load(args.start, map_location="cpu", weights_only=True)
    network = network_of(turn_form_of(start, args.near, refresh=True), device)
    with torch.no_grad():                       # its layer is made at zero, where most of its gradients are too
        network[1].hex_refresh.out.weight.normal_(std=0.01, generator=torch.Generator(device).manual_seed(0))
    result = {"laws": laws, "settings": []}
    first = None
    for rows, in_turn_from in ([args.profile] if args.profile else (*SETTINGS, SETTINGS[0])):
        if time.time() - begun > 60 * args.minutes:
            print("out of time: the settings left are not read", flush=True)
            break
        config = GamePassConfig(streams=4, group_decisions=2600, workers=0, fp16=cuda, recompute=True, packed=True,
                                recompute_layers_from=in_turn_from, turn_rows=rows)
        p = TeachPass(network, records, players, device, config, "read_card", args.out / "laws")
        if args.profile:
            profile(p, args.out, cuda)
            return 0
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        row = {"rows": rows, "in_turn_from": in_turn_from, "groups": []}
        grads = []
        try:
            for k, _, grad, r, seconds in p.group_gradients():
                row["groups"].append({"decisions": r["decisions"], "rows": r["rows"], "forwards": r["steps"],
                                      "seconds": round(seconds, 2), "scale": r["scale"], **step_readings(r)})
                grads.append({n: g.cpu().double() for n, g in grad.items()})
                del grad
                if k + 1 == args.groups:
                    break
        except torch.OutOfMemoryError as e:
            row["out_of_memory"] = str(e).splitlines()[0]
        if cuda:
            row["peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
            row["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 2 ** 20)
        if first is None:
            first = grads
        elif len(grads) == len(first):
            apart = [sum(float(((g[n] - f[n]) ** 2).sum()) for n in f) for f, g in zip(first, grads)]
            size = [sum(float((x ** 2).sum()) for x in f.values()) for f in first]
            row["gradient_apart"] = [round((a / s) ** 0.5, 7) for a, s in zip(apart, size)]
            row["same_bits"] = [all(torch.equal(g[n], f[n]) for n in f) for f, g in zip(first, grads)]
        n, seconds = (sum(g[x] for g in row["groups"]) for x in ("decisions", "seconds"))
        row["ms_a_decision"] = round(1e3 * seconds / max(1, n), 2)
        result["settings"].append(row)
        (args.out / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print({k: v for k, v in row.items() if k != "groups"}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
