"""The start of a line of a network given the marks of reach (docs/new_parts_prereg_20261229.md): the network with the two new
tables, moved a first step along what the reading of earlier games told of them, and the step tool's state with their metric.

    python start.py NET.pt BANK OUT READING.npz [READING.npz ...] [--kl 0.02]

NET: a network of unit row version 3. BANK: the folder of earlier rounds' gradients, each with its .json, that tell the metric of
its older parts. READING: `new_parts.py read`'s files, whose `marks` hold the groups' gradients of the tables. Writes OUT/pi.pt and
OUT/adam.pt; the loop finds the second where round 0 leaves its state (<line>/round_0000/adam.pt).

A group's gradient over the root of its square, u, has the policy's Fisher matrix F as its covariance. So the groups tell each
table's metric (natural_step.py, as two sides), and what KL a step of the tables makes: the mean of (u.x)^2 / 2. The groups' tale
of the metric stands for as many rounds as the bank's of the rest.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(TREE), str(TREE / "tools")]

from tools.eval_provenance import file_sha256  # noqa: E402
from tools.pg_adam_step import _atomic_save, metric_of, noise_of  # noqa: E402
from tools.pg_pass import load_network  # noqa: E402
from tools.widen_unit_rows import MARK_WEIGHTS, widen  # noqa: E402
from wesnoth_ai.natural_step import Metric, Preconditioner  # noqa: E402
from wesnoth_ai.param_groups import named_model_parameters  # noqa: E402

ELO = 347.0


def told(paths) -> tuple:
    """(the groups' gradients of each table over the root of their square, the groups' weights sides^2 / square)."""
    files = [np.load(p) for p in paths]
    marks, square, sides = (torch.from_numpy(np.concatenate([z[n] for z in files]).astype(np.float64)) for n in ("marks", "square", "sides"))
    units, at = {}, 0
    for name, columns in MARK_WEIGHTS.items():
        units["encoder." + name] = marks[:, :, at:at + columns] / square.sqrt()[:, None, None]
        at += columns
    assert at == marks.shape[2]
    return units, sides ** 2 / square


def step_of(units, weight, metric: Metric, kl: float) -> tuple:
    """(the tables' step of that KL, its slope read by the same groups in Elo a root nat)."""
    solve = Preconditioner(metric)
    toward = {n: ((weight.sqrt()[:, None, None] * u).sum(0) / weight.sum()).float() for n, u in units.items()}
    x = solve.flat.tensors(solve(solve.flat.vector(toward)))
    along = sum((u * x[n].double()).sum((1, 2)) for n, u in units.items())                 # each group's u.x
    size = float((along ** 2).mean() / 2) ** 0.5
    slope = ELO * float((weight.sqrt() * along).sum() / weight.sum()) / size
    return {n: t * (kl ** 0.5 / size) for n, t in x.items()}, slope


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("net", type=Path)
    ap.add_argument("bank", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("reading", type=Path, nargs="+")
    ap.add_argument("--kl", type=float, default=0.02, help="of the tables' first step, a decision (0: none)")
    ap.add_argument("--lr", type=float, default=2e-5, help="the step tool's, for the heads that keep Adam")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    widen(args.net, args.out / "pi.pt")
    encoder, model = load_network(args.out / "pi.pt", torch.device("cpu"))
    named = named_model_parameters(model, encoder)
    names, shapes = [n for n, _ in named], {n: p.shape for n, p in named}
    units, weight = told(args.reading)

    old = metric_of([n for n in names if n not in units], shapes)
    grads = sorted(args.bank.glob("*.pt"))
    for path in grads:
        old.take(torch.load(path, map_location="cpu", weights_only=True)["total"], noise_of(path))
    tables = Metric({n: shapes[n] for n in units})
    tables.rounds, tables.weight = old.rounds, old.weight
    tables.sums = {n: [(s * old.weight / len(u)).float() for s in (torch.einsum("gij,gkj->ik", u, u), torch.einsum("gij,gik->jk", u, u))]
                   for n, u in units.items()}
    metric = metric_of(names, shapes)
    assert list(metric.shapes)[-len(units):] == list(units)
    metric.rounds, metric.weight, metric.sums = old.rounds, old.weight, {**old.sums, **tables.sums}
    print(f"{len(grads)} rounds told the older parts, {len(weight)} groups the tables; the mean eigenvalue {old.mean_eigenvalue():.3g} "
          f"without them, {metric.mean_eigenvalue():.3g} with, theirs {tables.mean_eigenvalue():.3g}")

    record = {"net": str(args.net), "readings": [str(p) for p in args.reading], "kl": args.kl}
    if args.kl:
        step, slope = step_of(units, weight, tables, args.kl)
        kept = torch.load(args.out / "pi.pt", map_location="cpu", weights_only=True)
        for n, d in step.items():
            kept["encoder_state"][n.partition(".")[2]] += d
        _atomic_save(kept, args.out / "pi.pt")
        record["slope_by_its_own_groups"] = slope
        print(f"the tables' step: a KL of {args.kl:g}, its slope by its own groups {slope:.0f} Elo a root nat (far too high: they made it); "
              f"their norms {', '.join(f'{float(d.norm()):.3g}' for d in step.values())}")
    optimizer = torch.optim.Adam([p for _, p in named], lr=args.lr, maximize=True)
    _atomic_save({"names": names, "optimizer": optimizer.state_dict(), "step": 0, "checkpoint_sha256": file_sha256(args.out / "pi.pt"),
                  "metric": metric.state_dict()}, args.out / "adam.pt")
    record["checkpoint_sha256"] = file_sha256(args.out / "pi.pt")
    (args.out / "start.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print("written:", record["checkpoint_sha256"][:12])


if __name__ == "__main__":
    main()
