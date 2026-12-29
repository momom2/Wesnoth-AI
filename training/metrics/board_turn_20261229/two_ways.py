"""Does a network play the second side's positions alike when they are laid as the first side's (wesnoth_ai/board_turn.py)?

    python two_ways.py NET.pt STATE.pt GAMES_DIR OUT.json [--sides 4] [--device cuda]

By board: the KL a decision from the network's laws at the second side's stored decisions to its laws at the same ones on the
turned board (`turned`), on the turned board with the input that names the side to move set to side 1's (`as side 1`), and with that
input alone changed (`named 1`), the memory carried through the turns likewise. And on the boards that have a turn: how far two ways
share what is learnt, c = <g, g'> / (|g| |g'|) in the metric of STATE.pt (the step tool's, of NET), g the gradient of the moves' log laws
under a random sign each, g' the same moves' and signs' the other way. 1: whatever one way teaches holds for the other; 0: they
are learnt apart.
"""
import argparse
import copy
import gzip
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(TREE), str(TREE / "tools")]
from tools.pg_game_pass import game_records  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_positions import PositionLoader, record_facts, start_processes  # noqa: E402
from tools.policy_curvature import PolicyWalk  # noqa: E402
from tools.turn_walk import TurnWalk  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run, to_host  # noqa: E402
from wesnoth_ai.natural_step import Metric, Preconditioner  # noqa: E402
from wesnoth_ai.param_groups import OWN_LOSS, group_of, named_model_parameters  # noqa: E402

SCALE = 2.0 ** 10
NAMES_SIDE = 1                      # the global row's column that names the side to move


def named(positions, value: float):
    """The positions with the side to move named by `value`."""
    out = []
    for p in positions:
        p, step, raw = copy.copy(p), copy.copy(p.step), copy.copy(p.step.raw)
        raw.global_feats = np.array(raw.global_feats, copy=True)
        raw.global_feats[..., NAMES_SIDE] = value
        step.raw, p.step = raw, step
        out.append(p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    for a in ("net", "state", "games", "out"):
        ap.add_argument(a, type=Path)
    ap.add_argument("--sides", type=int, default=4, help="of each board")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda and os.environ.get("PAL_DISABLE_SDMA") == "1":
        let_copies_run()
    pool = start_processes(6 if cuda else 2)
    encoder, model = network_of(torch.load(args.net, map_location="cpu", weights_only=True), device)
    if cuda:
        from wesnoth_ai.hip_trunk import trunk_kernels
        trunk_kernels(device, model.d_model, model.encoder.layers[0].linear1.out_features)
    params = {n: p for n, p in named_model_parameters(model, encoder) if group_of(n) not in OWN_LOSS}
    kept = torch.load(args.state, map_location="cpu", weights_only=True)
    metric = Metric({n: p.shape for n, p in params.items()})
    metric.load_state_dict(kept["metric"])
    precondition = Preconditioner(metric, device)
    how = dict(autocast=torch.float16 if cuda else None, slots=64, recompute=False, value_loss=False)
    laws, score = PolicyWalk(encoder, model, device, **how), TurnWalk(encoder, model, device, **how)

    records = game_records([args.games])
    boards = defaultdict(list)
    for name in sorted(records, key=str):
        with gzip.open(records[name], "rt", encoding="utf-8") as f:
            boards[json.loads(f.read())["scenario_id"]].append(name)
    names = []
    for board in sorted(boards):
        random.Random(1229).shuffle(boards[board])
        boards[board] = boards[board][:args.sides]
        names += boards[board]
    records = {n: records[n] for n in names}
    facts = record_facts(dict(records), pool=pool)
    loaders = [PositionLoader(records, dict(encoder.unit_type_to_id), dict(encoder.faction_to_id), unit_row_version=v,
                              near=model.turn_form, pool=pool) for v in (3, 4)]
    for x in loaders:
        x.prefetch(set(names))
    rng = np.random.default_rng(1229)
    out, sums = {}, {}
    for board in sorted(boards):
        t0 = time.time()
        now, turned = ([x.side(n, 2) for n in boards[board] if int(facts[n][2]["decisions"])] for x in loaders)
        laid = any(not np.array_equal(s[0].step.raw.hex_xs, t[0].step.raw.hex_xs) for s, t in zip(now, turned))
        one = float(np.ravel(loaders[0].side(boards[board][0], 1)[0].step.raw.global_feats)[NAMES_SIDE])
        ways = {"now": now, "named 1": [named(x, one) for x in now], "turned": turned, "as side 1": [named(x, one) for x in turned]}
        zeros, z = [[0.0] * len(x) for x in now], [0.0] * len(now)
        n = sum(len(x) for x in now)
        with torch.no_grad():
            held = laws.laws(now)
            kl = {k: float(laws.forward(rows, zeros, z, held)[0]) / n for k, rows in ways.items()}
        out[board] = {"decisions": n, "kl": kl, "turned": laid, "named": [float(np.ravel(now[0][0].step.raw.global_feats)[NAMES_SIDE]), one]}
        if laid:
            signs = [(2.0 * rng.integers(0, 2, len(x)) - 1).tolist() for x in now]
            for way, rows in ways.items():
                for i in range(len(rows)):                  # a game-side at a time
                    loss, _ = score.forward([rows[i]], [signs[i]], [0.0])
                    (loss * SCALE).backward()
                    g = to_host(precondition.flat.vector({n: p.grad for n, p in params.items() if p.grad is not None})) / SCALE
                    sums[way] = sums[way] + g if way in sums else g.clone()
                    for p in list(model.parameters()) + list(encoder.parameters()):
                        p.grad = None
        print(f"{board[12:]:28s} {n:5d} decisions: KL " + ", ".join(f"{k} {x:.3f}" for k, x in kl.items()) + f"  {time.time() - t0:.0f} s", flush=True)
        args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    solved = {k: precondition(g) for k, g in sums.items()}
    out["overlap"] = {f"{a} / {b}": float(sums[a] @ solved[b]) / (float(sums[a] @ solved[a]) * float(sums[b] @ solved[b])) ** 0.5
                      for a in sums for b in sums if a < b}
    print(json.dumps(out["overlap"]), flush=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
