"""Whether the products that rounds before made spare a round most of its own (tools/policy_curvature.py, wesnoth_ai/fisher_solve.py).

    python recycle.py solve NET.pt SOLVED EVIDENCE.pt GAMES_DIR OUT [--first 2 --steps 2 --fit 8 --held 10 --device cuda]
    python recycle.py show OUT

SOLVED: what `fisher_cg.py solve` wrote for several rounds' gradients, a folder each, named as the files the right sides are
in. Each round is solved again with the first `--first` directions of the other rounds and their products as given, and
`--steps` products of its own. `show`: what the past evidence in EVIDENCE.pt, which has none of these rounds, says of each
solution, the slope over the root of its KL on the held-out games, by the number of products of its own; and the same of
fisher_cg.py's solutions, which started from nothing.
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
sys.path[:0] = [str(HERE), str(TREE), str(TREE / "tools")]
from tools.pg_game_pass import deal_groups, game_records  # noqa: E402
from tools.pg_loss_scale import LossScale  # noqa: E402
from tools.pg_pass import network_of  # noqa: E402
from tools.pg_positions import PositionLoader, record_facts, start_processes  # noqa: E402
from tools.policy_curvature import SCALE, PolicyCurvature, PolicyWalk  # noqa: E402
from wesnoth_ai.fisher_solve import solve as solution  # noqa: E402
from wesnoth_ai.host_copy import let_copies_run  # noqa: E402
from wesnoth_ai.natural_step import matrix_of  # noqa: E402
from wesnoth_ai.param_groups import named_model_parameters  # noqa: E402
from wesnoth_ai.sequence_streams import GameSide  # noqa: E402


class Blocks:
    """An evidence file of fisher_cg.py: its right side as one flat vector, and the step tool's metric."""

    def __init__(self, path):
        self.blocks = torch.load(path, map_location="cpu", weights_only=True)["blocks"]
        self.ends = np.cumsum([x["b"].numel() for x in self.blocks]).tolist()
        self.b = self.flat([x["b"] for x in self.blocks])

    @staticmethod
    def flat(matrices):
        return torch.cat([x.float().reshape(-1) for x in matrices])

    def matrices(self, vector):
        return [v.reshape(x["b"].shape) for v, x in zip(torch.tensor_split(vector, self.ends[:-1]), self.blocks)]

    def tensors(self, vector):
        """The parameters' tensors in it, by name."""
        out = {}
        for x, d in zip(self.blocks, self.matrices(vector)):
            if len(x["names"]) == 2:
                out[x["names"][1]], d = d[:, -1], d[:, :-1]
            out[x["names"][0]] = d.reshape(x["shape"])
        return out

    def of(self, tensors):
        return self.flat([matrix_of(x["names"], tensors) for x in self.blocks])

    def precondition(self, r):
        return self.flat([x["U"] @ ((x["U"].T @ y @ x["V"]) / x["F"]) @ x["V"].T if "U" in x else y / x["F"]
                          for y, x in zip(self.matrices(r), self.blocks)])


def kept(folder: Path, first: int):
    """The first directions of a solution with their products over the fitted games and over the held-out ones."""
    n = min(first, len(np.load(folder / "products.npz")["c"]))
    return [tuple(Blocks.flat(torch.load(folder / f"{what}_{k + 1}.pt", map_location="cpu", weights_only=True))
                  for what in ("direction", "product_fit", "product_held")) for k in range(n)]


def matrix(rows, columns):
    return np.array([[float(torch.dot(a, b)) for b in columns] for a in rows]).reshape(len(rows), len(columns))


def solve(args) -> None:
    device, t0, out = torch.device(args.device), time.time(), Path(args.out)
    cuda = device.type == "cuda"
    if cuda and os.environ.get("PAL_DISABLE_SDMA") == "1":
        let_copies_run()
    pool = start_processes(args.workers)
    encoder, model = network_of(torch.load(args.net, map_location="cpu", weights_only=True), device)
    if cuda:
        from wesnoth_ai.hip_trunk import trunk_kernels
        trunk_kernels(device, model.d_model, model.encoder.layers[0].linear1.out_features)
    records = dict(list(game_records([Path(args.games)]).items())[:args.fit + args.held])
    names, facts = list(records), record_facts(dict(records), pool=pool)
    loader = PositionLoader(records, dict(encoder.unit_type_to_id), dict(encoder.faction_to_id),
                            unit_row_version=encoder.unit_row_version, near=model.turn_form, pool=pool)
    loader.prefetch(set(names))
    walk = PolicyWalk(encoder, model, device, autocast=torch.float16 if cuda else None, slots=64, recompute=True, value_loss=False)
    past = Blocks(args.evidence)
    everything = dict(named_model_parameters(model, encoder))
    params, scale = {n: everything[n] for x in past.blocks for n in x["names"]}, LossScale(scale=SCALE) if cuda else None
    read = []
    for part in (names[:args.fit], names[args.fit:]):
        lengths = {GameSide(g, side): int(f["decisions"]) for g in part for side, f in facts[g].items()}
        groups = [[loader.side(g.file, g.side) for g in group] for group in deal_groups(lengths, 8, 2600)]
        read.append(PolicyCurvature(walk, params, groups, scale))
    print(f"{time.time() - t0:.0f} s: the laws of", [c.decisions for c in read], "decisions", flush=True)
    solved = {f.name: kept(f, args.first) for f in sorted(Path(args.solved).iterdir()) if (f / "products.npz").exists() and f.name != Path(args.evidence).stem}
    for name in list(solved)[:args.rounds]:
        at, held = Blocks(Path(args.evidence).with_name(name + ".pt")), []
        given = [x for other, pairs in solved.items() if other != name for x in pairs]

        def product(d, at=at, held=held):
            fit, other = (at.of(c.flat.tensors(c.product(c.flat.vector(at.tensors(d))))) for c in read)
            held.append(other)
            return fit

        got = solution(at.b, at.precondition, product, args.steps, [(d, w) for d, w, _ in given])
        S = [d for d, _, _ in given] + [d for d, _ in got.pairs]
        Y, Z = [w for _, w, _ in given] + [w for _, w in got.pairs], [h for _, _, h in given] + held
        (out / name).mkdir(parents=True, exist_ok=True)
        np.savez(out / name / "products.npz", fit=matrix(S, Y), held=matrix(S, Z), c=matrix(S, [at.b])[:, 0], told=matrix(S, [past.b])[:, 0],
                 given=len(given), gains=np.array(got.gains))
        print(f"{time.time() - t0:.0f} s: {name}, {len(given)} given; b x", " ".join(f"{x:.4g}" for x in got.gains), flush=True)
    loader.close()


def reading(z, n: int) -> float:
    """What the past evidence says of the solution from the first n directions."""
    fit = z["fit"][:n, :n]
    size = np.sqrt(np.maximum(np.diag(fit), 1e-300))
    values, axes = np.linalg.eigh((fit + fit.T) / 2 / size[:, None] / size)
    on = values > 1e-3
    y = axes[:, on] @ (axes[:, on].T @ (z["c"][:n] / size) / values[on]) / size
    return float(z["told"][:n] @ y / np.sqrt(y @ z["held"][:n, :n] @ y))


def show(out: str) -> None:
    rows = {f.name: np.load(f / "products.npz") for f in sorted(Path(out).iterdir()) if (f / "products.npz").exists()}
    for name, z in rows.items():
        g = int(z["given"])
        print(name, " ".join(f"{reading(z, g + k):.4g}" for k in range(len(z["c"]) - g + 1)))
    first = next(iter(rows.values()))
    for k in range(len(first["c"]) - int(first["given"]) + 1):
        x = np.array([reading(z, int(z["given"]) + k) for z in rows.values()])
        print(json.dumps({"products of its own": k, "mean": float(x.mean()), "se": float(x.std(ddof=1) / len(x) ** 0.5)}))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    one = sub.add_parser("solve")
    for word in ("net", "solved", "evidence", "games", "out"):
        one.add_argument(word)
    one.add_argument("--first", type=int, default=2)
    one.add_argument("--steps", type=int, default=2)
    one.add_argument("--fit", type=int, default=8)
    one.add_argument("--held", type=int, default=10)
    one.add_argument("--rounds", type=int, default=None, help="only the first so many of SOLVED's rounds")
    one.add_argument("--device", default="cuda")
    one.add_argument("--workers", type=int, default=3)
    sub.add_parser("show").add_argument("out")
    args = ap.parse_args()
    solve(args) if args.what == "solve" else show(args.out)
