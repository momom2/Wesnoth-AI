"""The KL a decision of one round's step, by whole laws: on games of its own gradient, and on games that had no part in it.

    python kl_where.py NET.pt GRAD.pt SET=GAMES_DIR[:own|:other] ... [--sides 12] [--device cpu]

NET is the network the step was made for (the one that played the round), GRAD.pt what the round's pass left (its `step`).
A set's game-sides are drawn from its folder's games: `own`, those that NET's round learnt from or would (every side of a game
against itself, the learner's of one against a past self), `other`, a past self's.
"""
import argparse
import logging
import os
import random
import sys
import time
from pathlib import Path

import psutil
import torch

TREE = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(TREE), str(TREE / "tools")]
from tools.pg_game_pass import deal_groups, game_records  # noqa: E402
from tools.pg_loss_scale import LossScale  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_positions import PositionLoader, record_facts, start_processes  # noqa: E402
from tools.policy_curvature import SCALE, PolicyCurvature, PolicyWalk  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run  # noqa: E402
from wesnoth_ai.param_groups import OWN_LOSS, group_of, named_model_parameters  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("net")
    ap.add_argument("grad")
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--sides", type=int, default=12)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda and os.environ.get("PAL_DISABLE_SDMA") == "1":
        let_copies_run()
    if not cuda:
        psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
        torch.set_num_threads(args.threads)
    pool = start_processes(1 if not cuda else 6)
    encoder, model = network_of(torch.load(args.net, map_location="cpu", weights_only=True), device)
    if cuda:
        from wesnoth_ai.hip_trunk import trunk_kernels
        trunk_kernels(device, model.d_model, model.encoder.layers[0].linear1.out_features)
    kept = torch.load(args.grad, map_location="cpu", weights_only=True)
    params = {n: p for n, p in named_model_parameters(model, encoder) if group_of(n) not in OWN_LOSS}
    walk = PolicyWalk(encoder, model, device, autocast=torch.float16 if cuda else None, slots=64, recompute=False, value_loss=False)
    print(f"the loop read {kept['natural']['read']:.5f}", flush=True)
    for told in args.sets:
        label, _, rest = told.partition("=")
        folder, _, whose = rest.rpartition(":") if rest.endswith((":own", ":other")) else (rest, "", "own")
        t0, records = time.time(), game_records([Path(folder)])
        names = sorted(records, key=str)
        random.Random(1229).shuffle(names)
        names = names[:args.sides]
        records = {n: records[n] for n in names}
        facts = record_facts(dict(records), pool=pool)
        shas = [f["checkpoint_sha256"] for g in facts.values() for f in g.values()]
        mine = max(set(shas), key=shas.count)              # the learner has a side in every game, a past self in one
        sides = [GameSide(g, s) for g in names for s, f in facts[g].items() if (f["checkpoint_sha256"] == mine) == (whose == "own")
                 and int(f["decisions"])][:args.sides]
        loader = PositionLoader(records, dict(encoder.unit_type_to_id), dict(encoder.faction_to_id),
                                unit_row_version=encoder.unit_row_version, near=model.turn_form, pool=pool)
        loader.prefetch({g.file for g in sides})
        groups = deal_groups({g: int(facts[g.file][g.side]["decisions"]) for g in sides}, 4 if not cuda else 16, 5200)
        F = PolicyCurvature(walk, params, [[loader.side(g.file, g.side) for g in x] for x in groups], LossScale(scale=SCALE) if cuda else None)
        step = {n: kept["step"][n] for n in params}
        print(f"{label:28s} {F.kl(F.flat.vector(step)):.5f} over {F.decisions} decisions of {len(sides)} game-sides ({whose}), "
              f"{time.time() - t0:.0f} s", flush=True)
    pool.shutdown() if hasattr(pool, "shutdown") else None


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
