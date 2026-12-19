"""checks.py: the count of step_tokens.py held against the independent
readings (README.md, "The gates"), and its per-step table.

    python training/metrics/step_tokens_20261219/checks.py step5 <steps.jsonl> <result.json>
    python training/metrics/step_tokens_20261219/checks.py pause-a <result.json> [--workers 3]
    python training/metrics/step_tokens_20261219/checks.py table <steps.jsonl> <steps.csv>

- step5: the chunks 50 to 63 of step 5's count (docs/large_network_prereg_20261204.md,
  2026-12-14: 418 groups, 113,397 time steps, the heaviest 3,542 staged
  tokens, the median 1,720 trunk tokens, 5% under 816). Its "staged tokens"
  are the encoder's stream tokens (hexes, units, recruits, sightings), its
  "trunk tokens" the trunk's input, which adds each row's 64 memory slots,
  global and end_turn tokens;
- pause-a: pause A's pass (2026-12-18), its 6 games rebuilt into its groups
  (tools/pg_game_pass.py's dealing, its network's game-sides) and counted,
  held against the heaviest time step its pass noted in each group
  (pause A's result/b_tokens.json, noted on the card by pass_tokens.py) and
  the groups' decisions and time steps (result/b_grad.json);
- table: the per-step sums, one row a step, as a CSV.

Its folders are named here, not on the command line.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

import step_tokens  # noqa: E402

# Step 5's reading of chunks 50 to 63 (docs/large_network_prereg_20261204.md, "A threshold on a step's tokens
# buys almost nothing" and "The heaviest step of the 14 chunks has 3,542 staged tokens").
STEP5 = {"chunks": list(range(50, 64)), "groups": 418, "time_steps": 113_397, "heaviest": 3_542, "median": 1_720,
         "light": 816, "light_share": 0.05}
RUNS = Path("C:/Users/momom2/wesnoth_runs")
PAUSE_A_GAMES = RUNS / "pause_a_20261218" / "b_pass" / "games"
PAUSE_A_RESULT = REPO / "training" / "metrics" / "pause_a_20261218" / "result"
# The network whose vocabularies encode: the teaching's start (every later network of it keeps them).
START = RUNS / "large_network" / "fresh_d1024_l12_seed20261204.pt"
TABLE = ("step", "chunk", "group", "game_sides", "decisions", "time_steps", "shadow", "tokens_sum", "tokens_sq_sum",
         "tokens_max", "staged_sum", "staged_max", "side_sq_sum", "rows_longest_sq_sum", "seconds_logged",
         "layers_together", "agrees")


def step5(steps: Path, out: Path) -> int:
    rows = [r for r in step_tokens.read_jsonl(steps) if r["chunk"] in STEP5["chunks"]]
    tokens = np.concatenate([np.asarray(r["tokens"], dtype=np.int64) for r in rows])
    staged = np.concatenate([np.asarray(r["staged"], dtype=np.int64) for r in rows])
    heaviest = max(rows, key=lambda r: r["staged_max"])
    at = int(np.argmax(heaviest["staged"]))
    got = {"groups": len(rows), "time_steps": int(tokens.size), "heaviest": int(staged.max()),
           "heaviest_at": {"step": heaviest["step"], "chunk": heaviest["chunk"], "group": heaviest["group"],
                           "time_step": at, "rows": heaviest["rows"][at], "trunk_tokens": heaviest["tokens"][at]},
           "heaviest_trunk_tokens": int(tokens.max()),
           "median": float(np.median(tokens)), "light_share": float((tokens < STEP5["light"]).mean()),
           "rows_agreeing": sum(bool(r["agrees"]) for r in rows)}
    verdict = {"groups": got["groups"] == STEP5["groups"], "time_steps": got["time_steps"] == STEP5["time_steps"],
               "heaviest": got["heaviest"] == STEP5["heaviest"], "median": round(got["median"]) == STEP5["median"],
               "light_share": round(got["light_share"], 2) == STEP5["light_share"],
               "rows_agree": got["rows_agreeing"] == len(rows)}
    result = {"reading": "step 5, 2026-12-14", "expected": STEP5, "counted": got, "verdict": verdict,
              "pass": all(verdict.values())}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0 if result["pass"] else 1


def pause_a(out: Path, workers: int) -> int:
    from tools.pg_game_pass import game_records
    from tools.pg_teach import TeachPass
    noted = json.loads((PAUSE_A_RESULT / "b_tokens.json").read_text(encoding="utf-8"))["groups"]
    passed = json.loads((PAUSE_A_RESULT / "b_grad.json").read_text(encoding="utf-8"))
    sha = passed["checkpoint_sha256"]
    records = game_records([PAUSE_A_GAMES])
    t0 = time.perf_counter()
    network = step_tokens.stand_in_network(START)
    config = step_tokens.pass_config({"streams": 4, "group_decisions": 2600, "slots": 64, "fp16": True,
                                      "packed": True}, workers, verify=True)
    # Every game-side the pass's network played: a TeachPass with that one player is GamePass's own choice
    # (`own_sides` with its checkpoint's sha256); only the groups' order differs, and they are matched by size.
    the_pass = TeachPass(network, records, {g: sha for g in records}, step_tokens.CPU, config, "groups")
    counted: List[Dict] = []
    try:
        the_pass.loader.prefetch(records)
        for group in the_pass.groups:
            g = step_tokens.group_tokens(the_pass, group)
            counted.append({**g.summary(), "tokens": g.tokens})
    finally:
        the_pass.loader.close()
    seconds = time.perf_counter() - t0
    key = [(g["game_sides"], g["decisions"]) for g in noted]
    same = Counter(key) == Counter((c["game_sides"], c["decisions"]) for c in counted)
    mine = {(c["game_sides"], c["decisions"]): c for c in counted}
    rows = []
    for g, run in zip(noted, passed["groups"]):
        c = mine.get((g["game_sides"], g["decisions"]))
        rows.append({"game_sides": g["game_sides"], "decisions": g["decisions"], "noted_most_tokens": g["most_tokens"],
                     "noted_time_steps": run["steps"], "counted_most_tokens": None if c is None else c["tokens_max"],
                     "counted_time_steps": None if c is None else c["time_steps"],
                     "agrees": c is not None and c["tokens_max"] == g["most_tokens"] and c["time_steps"] == run["steps"]
                     and g["trunk_calls"] == run["steps"]})
    result = {"reading": "pause A's pass (2026-12-18), pass_tokens.py on the card",
              "groups_counted": sorted((c["game_sides"], c["decisions"], c["time_steps"]) for c in counted),
              "same_groups": same, "groups": rows, "seconds": seconds,
              "pass": same and all(r["agrees"] for r in rows)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0 if result["pass"] else 1


def table(steps: Path, out: Path) -> int:
    rows = sorted(step_tokens.read_jsonl(steps), key=lambda r: r["step"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(TABLE)
        for r in rows:
            w.writerow([r.get(k) for k in TABLE])
    print(f"{len(rows)} steps written to {out}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="step_tokens.py's count held against the independent readings.")
    sub = ap.add_subparsers(dest="what", required=True)
    a = sub.add_parser("step5")
    a.add_argument("steps", type=Path)
    a.add_argument("out", type=Path)
    b = sub.add_parser("pause-a")
    b.add_argument("out", type=Path)
    b.add_argument("--workers", type=int, default=3)
    c = sub.add_parser("table")
    c.add_argument("steps", type=Path)
    c.add_argument("out", type=Path)
    args = ap.parse_args(argv)
    step_tokens.one_thread()
    if args.what == "step5":
        return step5(args.steps, args.out)
    if args.what == "pause-a":
        return pause_a(args.out, args.workers)
    return table(args.steps, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
