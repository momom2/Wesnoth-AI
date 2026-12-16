#!/usr/bin/env python3
"""Is the low estimate at a turn's first decision the memory's?
(docs/audit_fixes_prereg_20261125.md, "2026-12-16".) The network is run
again, on the CPU, over its own stored games.

At each decision the network reads the memory it wrote at its previous
decision (wesnoth_ai/memory.py). At a turn's first decision that memory
was written before the enemy's turn. Here every decision of a game-side
is run again with its memory carried along, as in play; the estimate must
come out as logged. At a turn's first decision and, as a control, at its
fourth, the same position is then run twice more:

- a second look: with the memory the first run has just written, so the
  memory has seen this board once;
- no memory: with the game-side's initial memory.

Beside the estimate, each of the two is read for the choice of action:
the KL from the action distribution as played to the one it gives, by
its unbiased estimate, the played action's log probability as played
less its log probability there (pg_loss.action_log_probs; the played
action was drawn from the distribution as played).

The games must be the checkpoint's own: round K + 1's self games for
round K's `pi.pt`. A game-side is read up to its `--turns`th own turn.

    python training/metrics/value_reliability_20261120/second_look.py \\
        --run C:/Users/momom2/wesnoth_runs/simple_loop --round 1009 --games 24 --workers 4 --out look_1009.json
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

RECORD_SUFFIX = ".game.jsonl.gz"
END_TURN = 3                       # wesnoth_ai/server_priors.py, as where_optimism.py
LOOK_PLACES = (0, 3)               # a turn's first decision, and its fourth as the control
COLUMNS = ("game", "side", "turn", "place", "z", "logged", "v", "second", "no_memory", "kl_second", "kl_no_memory")
_NET = None                        # a worker's (encoder, model)
_TURNS = 0                         # a worker's limit of own turns


def _init(checkpoint: str, turns: int) -> None:
    global _NET, _TURNS
    import torch

    from tools.pg_pass import load_network
    torch.set_num_threads(1)
    _NET, _TURNS = load_network(Path(checkpoint), torch.device("cpu")), turns


def _game(job) -> List[tuple]:
    """One self game's rows (COLUMNS), both sides."""
    import torch

    from tools.pg_pass import stage_step
    from tools.pg_positions import positions_of, read_record
    from wesnoth_ai.memory import MemoryBatch
    from wesnoth_ai.pg_loss import action_log_probs
    game, path = job
    encoder, model = _NET
    path = Path(path)
    res = json.loads(path.with_name(path.name[:-len(RECORD_SUFFIX)] + ".json").read_text(encoding="utf-8"))
    side_a = int(res["side_a"])
    z_a = {"win": 1.0, "loss": -1.0}.get(res.get("outcome_a") or "", 0.0)
    k = int(res["memory_a"])
    positions = positions_of(read_record(path), dict(encoder.unit_type_to_id), dict(encoder.faction_to_id),
                             game=path.name, unit_row_version=encoder.unit_row_version)
    device = torch.device("cpu")

    def look(embedded, memory):
        out = model.forward_embedded(embedded, memory=MemoryBatch(padded=memory[None], counts=[k]), packed=False)
        return out, out.memory_padded[0, :k].float()

    rows = []
    with torch.no_grad():
        for side, ps in positions.sides.items():
            first = model.initial_memory(k).to(device).float()
            memory, turn, place = first, 0, 0
            for p in ps:
                if turn >= _TURNS:
                    break
                staged = encoder.stage_raws([p.raw], device=device)
                embedded = encoder.embed_staged(staged)
                out, written = look(embedded, memory)
                if p.shadow:                       # refused in play: it wrote nothing and is no decision of the turn
                    continue
                second = no_memory = kl_second = kl_no_memory = math.nan
                if place in LOOK_PLACES:
                    batch = stage_step([p], staged, model, device)
                    again, none = look(embedded, written)[0], look(embedded, first)[0]
                    second, no_memory = float(again.value[0, 0]), float(none.value[0, 0])
                    played = float(action_log_probs(out, batch)[0])
                    kl_second = played - float(action_log_probs(again, batch)[0])
                    kl_no_memory = played - float(action_log_probs(none, batch)[0])
                rows.append((game, side, turn, place, z_a if side == side_a else -z_a, float(p.v),
                             float(out.value[0, 0]), second, no_memory, kl_second, kl_no_memory))
                memory = written
                if int(p.action[1]) == END_TURN:
                    turn, place = turn + 1, 0
                else:
                    place += 1
    return rows


def mean(x: np.ndarray, games: np.ndarray, n_games: int) -> dict:
    """The mean of x with games as the units (a ratio of sums, linearised)."""
    if x.size == 0:
        return {"n": 0}
    m = float(x.mean())
    s = np.bincount(games, weights=x, minlength=n_games)
    c = np.bincount(games, minlength=n_games).astype(float)
    return {"n": int(x.size), "mean": m, "se": float(math.sqrt(((s - m * c) ** 2).sum()) / c.sum())}


def read(t: Dict[str, np.ndarray], n_games: int) -> dict:
    res: dict = {"decisions": int(t["v"].size),
                 "run_again_less_logged": {"mean": float((t["v"] - t["logged"]).mean()),
                                           "mean_abs": float(np.abs(t["v"] - t["logged"]).mean()),
                                           "max_abs": float(np.abs(t["v"] - t["logged"]).max())},
                 "by_turns": {}}
    spans = {"1": (0, 0), "2": (1, 1), "3": (2, 2), "4": (3, 3), "5": (4, 4), "6 to 10": (5, 9), "11 on": (10, 10**6),
             "2 to 5": (1, 4), "all": (0, 10**6)}
    for name, (a, b) in spans.items():
        span = (t["turn"] >= a) & (t["turn"] <= b)
        row = {}
        for place in LOOK_PLACES:
            at = span & (t["place"] == place)
            g = t["game"][at]
            row[f"place_{place + 1}"] = {
                "estimate_less_result": mean((t["v"] - t["z"])[at], g, n_games),
                "second_look_less_first": mean((t["second"] - t["v"])[at], g, n_games),
                "no_memory_less_first": mean((t["no_memory"] - t["v"])[at], g, n_games),
                "kl_to_second_look": mean(t["kl_second"][at], g, n_games),
                "kl_to_no_memory": mean(t["kl_no_memory"][at], g, n_games)}
        res["by_turns"][name] = row
    return res


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--round", type=int, required=True, help="the round whose self games are read; the network is "
                                                             "the round before's pi.pt")
    ap.add_argument("--games", type=int, default=24, help="the round's first self games, in name order")
    ap.add_argument("--turns", type=int, default=12, help="a game-side's first own turns to read")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    checkpoint = args.run / f"round_{args.round - 1:04d}" / "pi.pt"
    paths = sorted((args.run / f"round_{args.round:04d}" / "games_self").glob("*" + RECORD_SUFFIX))[:args.games]
    if not checkpoint.is_file() or not paths:
        raise SystemExit(f"no network at {checkpoint} or no self game of round {args.round}")
    jobs = [(i, str(p)) for i, p in enumerate(paths)]
    rows: List[tuple] = []
    with multiprocessing.Pool(args.workers, initializer=_init,
                              initargs=(str(checkpoint), args.turns)) as pool:
        for n, part in enumerate(pool.imap_unordered(_game, jobs), 1):
            rows += part
            print(f"{n} of {len(jobs)} games, {len(rows)} decisions", flush=True)
    t = {name: np.array([r[i] for r in rows], dtype=np.int64 if name in ("game", "side", "turn", "place")
                        else np.float64) for i, name in enumerate(COLUMNS)}
    res = {"round": args.round, "checkpoint": str(checkpoint), "games": len(jobs), "turns": args.turns,
           **read(t, len(jobs))}
    args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    again = res["run_again_less_logged"]
    print(f"{res['decisions']} decisions; run again less logged: mean {again['mean']:+.5f}, mean abs "
          f"{again['mean_abs']:.5f}, max abs {again['max_abs']:.4f}")
    print("own turns   place   estimate less result   second look less first   no memory less first   "
          "KL to the second look   KL to no memory")
    for name, row in res["by_turns"].items():
        for place, cell in row.items():
            if not cell["estimate_less_result"]["n"]:
                continue
            print(f"{name:>9s}   {place:7s} " + "   ".join(
                f"{cell[key]['mean']:+.3f} +- {cell[key]['se']:.3f}"
                for key in ("estimate_less_result", "second_look_less_first", "no_memory_less_first",
                            "kl_to_second_look", "kl_to_no_memory"))
                + f"   n={cell['estimate_less_result']['n']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
