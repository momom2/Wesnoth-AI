"""One round's natural step solved with products over its own games, or over game-sides that its gradient has nothing from: which
climbs further for its length?

    python products_where.py NET.pt GRAD.pt STATE.pt ROUND_FOLDER ROUND_BEFORE_FOLDER [--device cuda]

NET played ROUND_FOLDER's games, GRAD.pt is what the pass over them left (`total`), STATE.pt the step tool's state at NET. For a
gradient that is nearly all noise, of the covariance of F over the number of games, the best step along it is the one with the
largest b.x / sqrt(2 KL(x)), b the gradient. The KL is read on games of the round before, which neither the gradient nor any
product has seen, and on the round's own. Printed as Elo at first order a root nat, and against the step without products.
"""
import argparse
import logging
import os
import random
import sys
import time
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(TREE), str(TREE / "tools")]
from tools.pg_game_pass import deal_groups, game_records  # noqa: E402
from tools.pg_loss_scale import LossScale  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_positions import PositionLoader, record_facts, start_processes  # noqa: E402
from tools.policy_curvature import SCALE, PolicyCurvature, PolicyWalk  # noqa: E402
from wesnoth_ai.fisher_solve import solve  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run  # noqa: E402
from wesnoth_ai.natural_step import Metric, Preconditioner  # noqa: E402
from wesnoth_ai.param_groups import OWN_LOSS, group_of, named_model_parameters  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide  # noqa: E402

ELO = 347.0


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("net", "grad", "state", "round", "before"):
        ap.add_argument(name)
    ap.add_argument("--sides", type=int, default=16, help="of a product")
    ap.add_argument("--read", type=int, default=64, help="game-sides that read a step's KL")
    ap.add_argument("--products", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device, t0 = torch.device(args.device), time.time()
    cuda = device.type == "cuda"
    if cuda and os.environ.get("PAL_DISABLE_SDMA") == "1":
        let_copies_run()
    pool = start_processes(6 if cuda else 1)
    encoder, model = network_of(torch.load(args.net, map_location="cpu", weights_only=True), device)
    if cuda:
        from wesnoth_ai.hip_trunk import trunk_kernels
        trunk_kernels(device, model.d_model, model.encoder.layers[0].linear1.out_features)
    params = {n: p for n, p in named_model_parameters(model, encoder) if group_of(n) not in OWN_LOSS}
    metric = Metric({n: p.shape for n, p in params.items()})
    metric.load_state_dict(torch.load(args.state, map_location="cpu", weights_only=True)["metric"])
    first = Preconditioner(metric, device)
    records = {**game_records([Path(args.round) / "games_self", Path(args.round) / "games_past"]),
               **game_records([Path(args.before) / "games_self"])}
    facts = record_facts(dict(records), pool=pool)
    drawn, kinds = random.Random(1229), {"own": [], "other": [], "before": []}
    shas = [f["checkpoint_sha256"] for g in facts for f in facts[g].values() if Path(args.round) in Path(records[g]).parents]
    mine = max(set(shas), key=shas.count)
    for g in sorted(facts):
        for s, f in facts[g].items():
            kind = "before" if Path(args.round) not in Path(records[g]).parents else "own" if f["checkpoint_sha256"] == mine else "other"
            if int(f["decisions"]):
                kinds[kind].append(GameSide(g, s))
    for some in kinds.values():
        drawn.shuffle(some)
    loader = PositionLoader(records, dict(encoder.unit_type_to_id), dict(encoder.faction_to_id),
                            unit_row_version=encoder.unit_row_version, near=model.turn_form, pool=pool)
    walk = PolicyWalk(encoder, model, device, autocast=torch.float16 if cuda else None, slots=64, recompute=True, value_loss=False)

    def curvature(sides) -> PolicyCurvature:
        loader.prefetch({g.file for g in sides})
        groups = deal_groups({g: int(facts[g.file][g.side]["decisions"]) for g in sides}, 16, 5200)
        return PolicyCurvature(walk, params, [[loader.side(g.file, g.side) for g in x] for x in groups], LossScale(scale=SCALE) if cuda else None)

    readers = {"the round before's": curvature(kinds["before"][:args.read]), "the round's own": curvature(kinds["own"][-args.read:]),
               "the past selves'": curvature(kinds["other"][-args.read:])}
    flat = next(iter(readers.values())).flat
    b = flat.vector(torch.load(args.grad, map_location="cpu", weights_only=True)["total"])
    print(f"{time.time() - t0:.0f} s: {', '.join(f'{k} {r.decisions} decisions' for k, r in readers.items())}", flush=True)
    steps = {"no product": first(b)}
    for kind in ("own", "other"):
        for products in args.products:
            sets = [kinds[kind][i * args.sides:(i + 1) * args.sides] for i in range(products)]
            if any(len(s) < args.sides for s in sets):
                print(f"too few game-sides of {kind} for {products} products")
                continue
            per_square = 0.0

            def product(d: torch.Tensor) -> torch.Tensor:
                nonlocal per_square
                c = curvature(sets.pop(0))
                c.per_square = per_square
                w, per_square = c.product(d), c.per_square
                return w
            steps[f"{products} products, {kind} games"] = solve(b, first, product, products).x
            print(f"{time.time() - t0:.0f} s: {products} products over {kind} games", flush=True)
    base = {}
    for name, x in steps.items():
        x, told = 0.3 * x / float(x.norm()), []
        x = x * (0.002 / readers["the round before's"].kl(x)) ** 0.5
        for k, r in readers.items():
            kl = r.kl(x)
            q = ELO * float(torch.dot(b, x)) / kl ** 0.5
            base.setdefault(k, q)
            told.append(f"by {k} games: KL {kl:.5f}, {q:.0f} ({q / base[k]:.3f})")
        print(f"{name:26s} {'; '.join(told)}", flush=True)
    loader.close()
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
