"""One long step along the evidence of all past rounds, by the policy's own Fisher matrix, every product over games of its own.

    python long_step.py solve NET.pt EVIDENCE.pt OUT GAMES_DIR [GAMES_DIR ...] [--steps 24 --fit 24 --held 24 --kl 0.04 0.08 0.16]
    python long_step.py read OUT BANK [BANK ...]                                                               (processor)

EVIDENCE: what `fisher_cg.py prep` wrote, the summed gradients of past rounds and the step tool's metric. `solve` makes the
solution of F x = b from `--steps` products (wesnoth_ai/fisher_solve.py). No two of them see the same games, so a direction
that one product's games happen to find flat is not found flat by the next. `--held` further games read the KL of the
solution after some numbers of products (TELL), and how far it is to be followed for each `--kl`: OUT/step_KL.pt are NET
moved so far.
`read`: what gradients that EVIDENCE does not have say of each solution, the Elo at first order over the root of its KL.
"""
import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
sys.path[:0] = [str(HERE), str(TREE), str(TREE / "tools")]
from recycle import Blocks  # noqa: E402

from tools.pg_game_pass import deal_groups, game_records  # noqa: E402
from tools.pg_loss_scale import LossScale  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_positions import PositionLoader, record_facts, start_processes  # noqa: E402
from tools.policy_curvature import AT, SCALE, PolicyCurvature, PolicyWalk  # noqa: E402
from wesnoth_ai.fisher_solve import _coefficients, solve as solution  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run, to_device, to_host  # noqa: E402
from wesnoth_ai.param_groups import named_model_parameters  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide  # noqa: E402

ELO = 347.0
TELL = (1, 2, 3, 4, 6, 8, 12, 16, 20)


def solve(args) -> None:
    device, t0, out = torch.device(args.device), time.time(), Path(args.out)
    cuda = device.type == "cuda"
    if cuda and os.environ.get("PAL_DISABLE_SDMA") == "1":
        let_copies_run()
    out.mkdir(parents=True, exist_ok=True)
    pool = start_processes(args.workers)
    kept = torch.load(args.net, map_location="cpu", weights_only=True)
    encoder, model = network_of(kept, device)
    if cuda:
        from wesnoth_ai.hip_trunk import trunk_kernels
        trunk_kernels(device, model.d_model, model.encoder.layers[0].linear1.out_features)
    records = game_records([Path(g) for g in args.games])
    names = sorted(records, key=str)
    random.Random(20261229).shuffle(names)
    names = names[:args.held + args.steps * args.fit]
    if len(names) < args.held + args.steps * args.fit:
        raise SystemExit(f"{len(names)} games are too few for {args.steps} products over {args.fit} each and {args.held} held out")
    records = {n: records[n] for n in names}
    facts = record_facts(dict(records), pool=pool)
    loader = PositionLoader(records, dict(encoder.unit_type_to_id), dict(encoder.faction_to_id),
                            unit_row_version=encoder.unit_row_version, near=model.turn_form, pool=pool)
    walk = PolicyWalk(encoder, model, device, autocast=torch.float16 if cuda else None, slots=64, recompute=True, value_loss=False)
    past, everything = Blocks(args.evidence), dict(named_model_parameters(model, encoder))
    params, scale = {n: everything[n] for x in past.blocks for n in x["names"]}, LossScale(scale=SCALE) if cuda else None
    axes = [{k: x[k].to(device) for k in ("U", "V", "F") if k in x} for x in past.blocks]

    def precondition(r):
        parts = past.matrices(to_device(r, device, pin=False))
        return to_host(past.flat([x["U"] @ ((x["U"].T @ y @ x["V"]) / x["F"]) @ x["V"].T if "U" in x else y / x["F"]
                                  for y, x in zip(parts, axes)]))

    def curvature(games) -> PolicyCurvature:
        lengths = {GameSide(g, side): int(f["decisions"]) for g in games for side, f in facts[g].items()}
        return PolicyCurvature(walk, params, [[loader.side(g.file, g.side) for g in group] for group in deal_groups(lengths, 16, 5200)], scale)

    sets = [names[args.held + k * args.fit:args.held + (k + 1) * args.fit] for k in range(args.steps)]
    loader.prefetch({*names[:args.held], *sets[0]})
    reader, pairs, size = curvature(names[:args.held]), [], [0.0]
    print(f"{time.time() - t0:.0f} s: {reader.decisions} decisions of {args.held} games read the KL; b's own size {float(past.b.norm()):.4g}", flush=True)

    def product(d):
        k = len(pairs)
        loader.keep_only({*sets[k], *(sets[k + 1] if k + 1 < args.steps else ())})
        if k + 1 < args.steps:
            loader.prefetch(set(sets[k + 1]))
        c = curvature(sets[k])
        c.per_square = size[0]
        w = past.of(c.flat.tensors(c.product(c.flat.vector(past.tensors(d)))))
        size[0] = c.per_square
        pairs.append((d, w))
        torch.save({"direction": d, "product": w}, out / f"pair_{k + 1:02d}.pt")
        print(f"{time.time() - t0:.0f} s: product {k + 1} over {c.decisions} decisions; loss scale {scale.scale if scale else 1:g}", flush=True)
        return w

    got = solution(past.b, precondition, product, args.steps)
    A = np.array([[float(torch.dot(d, w)) for _, w in pairs] for d, _ in pairs])
    c = np.array([float(torch.dot(d, past.b)) for d, _ in pairs])
    np.savez(out / "products.npz", A=A, c=c, gains=np.array(got.gains))
    print("b x", " ".join(f"{x:.4g}" for x in got.gains), f"; asymmetry {np.abs(A - A.T).max() / np.abs(A).max():.3f}", flush=True)

    def after(k):
        x = torch.zeros_like(past.b)
        for y, (d, _) in zip(_coefficients(torch.from_numpy(A[:k, :k]), c[:k].tolist()), pairs):
            x.add_(d, alpha=y)
        return x

    rows = []
    for k in sorted({k for k in TELL if k < args.steps} | {args.steps}):
        x = after(k)
        s = (2 * AT / got.gains[k]) ** 0.5
        kl = reader.kl(reader.flat.vector(past.tensors(s * x)))
        rows.append({"products": k, "gain": got.gains[k], "stretch": kl / AT, "kl_of_x": kl / (s * s)})
        print(f"{time.time() - t0:.0f} s: {k} products: b x {got.gains[k]:.4g}, a KL of {kl:.5f} on the held-out games where the products say {AT}", flush=True)
    (out / "solve.json").write_text(json.dumps({"net": args.net, "evidence": args.evidence, "games": args.games, "fit": args.fit, "held": args.held,
                                                "rows": rows}, indent=1) + "\n", encoding="utf-8")
    x, unit = after(args.steps), (1 / rows[-1]["kl_of_x"]) ** 0.5
    for kl in args.kl:
        s = unit * kl ** 0.5
        for _ in range(3):
            read = reader.kl(reader.flat.vector(past.tensors(s * x)))
            if abs(read / kl - 1) < 0.05:
                break
            s *= (kl / read) ** 0.5
        new = {**kept, "model_state": dict(kept["model_state"]), "encoder_state": dict(kept["encoder_state"])}
        for n, d in past.tensors(s * x).items():
            where, _, key = n.partition(".")
            old = new[where + "_state"][key]
            new[where + "_state"][key] = old + d.reshape(old.shape).to(old.dtype)
        path = out / f"step_{round(1e4 * kl):05d}.pt"
        torch.save(new, path)
        print(f"{time.time() - t0:.0f} s: {path.name}: a KL of {read:.4f}, {s:.4g} of the solution, {s / (unit * kl ** 0.5):.3f} of the length "
              f"that the smallest step's KL gives", flush=True)
    loader.close()


def read(out: str, banks) -> None:
    out = Path(out)
    z, told = np.load(out / "products.npz"), json.loads((out / "solve.json").read_text(encoding="utf-8"))
    past, K = Blocks(told["evidence"]), len(z["c"])
    D = [torch.load(out / f"pair_{k + 1:02d}.pt", map_location="cpu", weights_only=True)["direction"] for k in range(K)]
    slopes = []
    for path in sorted(p for bank in banks for p in Path(bank).glob("grad_*.pt")):
        g = past.of(torch.load(path, map_location="cpu", weights_only=True)["total"])
        slopes.append([float(torch.dot(g, d)) for d in D])
    slopes, first = np.array(slopes), None
    for row in told["rows"]:
        k = row["products"]
        y = np.array(_coefficients(torch.from_numpy(z["A"][:k, :k]), z["c"][:k].tolist()))
        a = ELO * slopes[:, :k] @ y / row["kl_of_x"] ** 0.5
        first = a if first is None else first
        se = 1 / len(a) ** 0.5
        print(f"{k} products: a = {a.mean():+.0f} ± {a.std(ddof=1) * se:.0f} Elo a root nat over {len(a)} rounds; over the first {(a - first).mean():+.0f} ± "
              f"{(a - first).std(ddof=1) * se:.0f}; the held-out games' KL over the products' {row['stretch']:.2f}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    one = sub.add_parser("solve")
    for word in ("net", "evidence", "out"):
        one.add_argument(word)
    one.add_argument("games", nargs="+")
    one.add_argument("--steps", type=int, default=24, help="products with F")
    one.add_argument("--fit", type=int, default=24, help="games that each product is taken over")
    one.add_argument("--held", type=int, default=24, help="games that read the KLs")
    one.add_argument("--kl", type=float, nargs="*", default=[0.04, 0.08, 0.16])
    one.add_argument("--device", default="cuda")
    one.add_argument("--workers", type=int, default=6)
    one = sub.add_parser("read")
    one.add_argument("out")
    one.add_argument("bank", nargs="+")
    args = ap.parse_args()
    if args.what == "solve":
        solve(args)
    else:
        read(args.out, args.bank)
