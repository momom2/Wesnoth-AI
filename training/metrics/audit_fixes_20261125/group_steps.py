"""How far a parameter group moved between two kept checkpoints, and how straight.

The run keeps a checkpoint every 16 rounds. Between two of them a group
made 16 steps, whose norms are in each round's `pi.step.json`. Set against
those, the distance between the checkpoints says how straight the path was:

- if every step pointed the same way, the distance is the sum of the norms;
- if the steps were unrelated in direction, it is the root of the sum of
  their squares (a quarter of the sum, for 16 equal steps).

"straightness" is the mean cosine between two different steps of the span,
(distance**2 - sum of squares) / (sum**2 - sum of squares): 0 for unrelated
steps, 1 for a straight line. Per tensor of the group, the distance and its
share of the group's squared distance say which tensors carry the move.

    python -I -X utf8 group_steps.py --group value_head --out X.json <run dir> <round> [<round> ...]

Each round given is the end of a span; `--back` is the span's length.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from wesnoth_ai.param_groups import group_of  # noqa: E402  (after the path bootstrap)


def states(run: Path, round_number: int) -> dict:
    ck = torch.load(run / f"round_{round_number:04d}" / "pi.pt", map_location="cpu", weights_only=True)
    named = {"model." + k: v for k, v in ck["model_state"].items()}
    named.update({"encoder." + k: v for k, v in ck["encoder_state"].items()})
    return named


def span(run: Path, last: int, back: int, group: str) -> dict:
    before, after = states(run, last - back), states(run, last)
    tensors = {}
    total = 0.0
    for name, value in after.items():
        if group_of(name) != group or not value.is_floating_point():
            continue
        square = float((value.double() - before[name].double()).pow(2).sum())
        if square == 0.0:
            continue
        total += square
        tensors[name] = {"elements": value.numel(), "distance": math.sqrt(square)}
    for cell in tensors.values():
        cell["share_of_the_group_distance_squared"] = cell["distance"] ** 2 / total
    norms = []
    for r in range(last - back + 1, last + 1):
        record = json.loads((run / f"round_{r:04d}" / "pi.step.json").read_text(encoding="utf-8"))
        norms.append(float(record["update_norms"][group]))
    own, summed = sum(n * n for n in norms), sum(norms)
    return {
        "rounds": [last - back + 1, last],
        "group": group,
        "distance": math.sqrt(total),
        "sum_of_step_norms": summed,
        "if_unrelated": math.sqrt(own),
        "straightness": (total - own) / (summed ** 2 - own),
        "mean_step_norm": summed / len(norms),
        "tensors": tensors,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("rounds", nargs="+", type=int)
    ap.add_argument("--group", default="value_head")
    ap.add_argument("--back", type=int, default=16)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rows = [span(args.run, r, args.back, args.group) for r in args.rounds]
    for row in rows:
        print(f"rounds {row['rounds'][0]} to {row['rounds'][1]}: the {row['group']} moved {row['distance']:.5f}; "
              f"mean step {row['mean_step_norm']:.5f}, sum {row['sum_of_step_norms']:.5f}, "
              f"if unrelated {row['if_unrelated']:.5f}, straightness {row['straightness']:+.3f}")
        for name, cell in row["tensors"].items():
            print(f"  {name:44s} {cell['elements']:8d} elements  distance {cell['distance']:.5f}  "
                  f"share {cell['share_of_the_group_distance_squared']:.2f}")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
