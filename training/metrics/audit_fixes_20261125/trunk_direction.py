"""Where in the trunk the direction its moves share is, and whether it is
along the weights themselves.

    python -I -X utf8 trunk_direction.py --out X.json <run dir> --first 0 --last 1024

`span_cosines.py` reads that the trunk's moves over separate spans of
sixteen rounds share a direction. The dot product of two spans' moves is
the sum of its tensors' dot products, so the shared part can be placed.
Over the pairs of spans `--far` apart or more (where Adam's averaging
alone gives nothing), for each class of tensors (a layer, or a kind such as
the feed-forward's first matrix):

- its share of the pairs' summed dot products: the shared part it holds;
- its share of the spans' summed squared moves: how much it moves at all;
- the mean cosine between its own moves, with an error from leaving each
  span out in turn.

A class with more of the first than of the second holds the shared part
more than its size in the move says.

Along the weights: the cosine of each span's move with the weights at the
span's start (a move that only scales the weights reads 1), the trunk's
norm at each checkpoint, and the pairs' mean cosine once each move's part
along the weights is taken out.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from wesnoth_ai.param_groups import group_of  # noqa: E402  (after the path bootstrap)

SPAN = 16
LAYER = re.compile(r"\.layers\.(\d+)\.")


def trunk_of(run: Path, round_number: int) -> dict:
    """The trunk's trained tensors at a round, by name, each flat."""
    ck = torch.load(run / f"round_{round_number:04d}" / "pi.pt", map_location="cpu", weights_only=True)
    return {"model." + k: v.reshape(-1).double() for k, v in ck["model_state"].items()
            if v.is_floating_point() and group_of("model." + k) == "trunk"}


def kind_of(name: str) -> str:
    """The tensor's kind, the layer's number taken out of its name."""
    return LAYER.sub(".", name).replace("model.encoder.", "").replace("model.", "")


def layer_of(name: str) -> str:
    found = LAYER.search(name)
    return f"layer {int(found.group(1)) + 1}" if found else "outside the layers"


def far_cosine(gram: torch.Tensor, far: int) -> dict:
    """The mean cosine over the pairs of spans `far` apart or more, from the
    moves' Gram matrix, with the jackknife error over the spans."""
    n = gram.shape[0]
    norms = gram.diagonal().clamp_min(0).sqrt()
    pairs = {(i, j): float(gram[i, j] / (norms[i] * norms[j]))
             for i in range(n) for j in range(i + far, n) if norms[i] > 0 and norms[j] > 0}
    if not pairs:
        return {"n": 0}
    mean = sum(pairs.values()) / len(pairs)
    left_out = []
    for s in range(n):
        rest = [c for (i, j), c in pairs.items() if s not in (i, j)]
        if rest and len(rest) < len(pairs):
            left_out.append(sum(rest) / len(rest))
    k = len(left_out)
    se = math.sqrt((k - 1) / k * sum((x - mean) ** 2 for x in left_out)) if k > 1 else None
    return {"n": len(pairs), "mean": mean, "se": se}


def far_sum(gram: torch.Tensor, far: int) -> float:
    """The summed dot products of the pairs `far` apart or more."""
    n = gram.shape[0]
    return float(sum(gram[i, j] for i in range(n) for j in range(i + far, n)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--far", type=int, default=4, help="the least lag, in spans, of the pairs read")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rounds = list(range(args.first, args.last + 1, SPAN))
    n = len(rounds) - 1
    before = trunk_of(args.run, rounds[0])
    names = [name for name in sorted(before) if before[name].numel() > 0]
    moves = {name: [] for name in names}
    along, norms_of_weights = [], [float(torch.cat([before[x] for x in names]).norm())]
    flat_moves, flat_starts = [], []
    for r in rounds[1:]:
        after = trunk_of(args.run, r)
        for name in names:
            moves[name].append((after[name] - before[name]).float())
        move = torch.cat([after[x] - before[x] for x in names])
        start = torch.cat([before[x] for x in names])
        along.append(float(move @ start / (move.norm() * start.norm())))
        flat_moves.append(move.float())
        flat_starts.append((start / start.norm()).float())
        norms_of_weights.append(float(torch.cat([after[x] for x in names]).norm()))
        before = after
    grams = {}
    for name in names:
        stack = torch.stack(moves[name]).double()
        grams[name] = stack @ stack.T
    whole = sum(grams.values())
    shared, squared = far_sum(whole, args.far), float(whole.diagonal().sum())
    size = {name: moves[name][0].numel() for name in names}
    weights = sum(size.values())

    def classes(key) -> dict:
        out: dict = {}
        for name in names:
            cell = out.setdefault(key(name), {"gram": torch.zeros_like(whole), "weights": 0})
            cell["gram"] += grams[name]
            cell["weights"] += size[name]
        return {label: {"weights": cell["weights"], "share_of_the_weights": cell["weights"] / weights,
                        "share_of_the_shared_part": far_sum(cell["gram"], args.far) / shared,
                        "share_of_the_squared_moves": float(cell["gram"].diagonal().sum()) / squared,
                        "cosine": far_cosine(cell["gram"], args.far)}
                for label, cell in out.items()}

    # each move with its part along the weights at its span's start taken out
    stack = torch.stack([m - (m @ s) * s for m, s in zip(flat_moves, flat_starts)]).double()
    out = {"run": str(args.run), "rounds": [rounds[0], rounds[-1]], "span": SPAN, "far": args.far,
           "weights": weights, "spans": n,
           "trunk": {"cosine": far_cosine(whole, args.far),
                     "cosine_without_the_part_along_the_weights": far_cosine(stack @ stack.T, args.far),
                     "move_with_the_weights": {"mean": sum(along) / n, "min": min(along), "max": max(along),
                                               "by_span": along},
                     "norm_of_the_weights": norms_of_weights},
           "by_kind": classes(kind_of), "by_layer": classes(layer_of)}
    trunk = out["trunk"]
    print(f"trunk ({weights} weights, {n} spans): cosine {trunk['cosine']['mean']:+.4f} +- {trunk['cosine']['se']:.4f}; "
          f"without the part along the weights {trunk['cosine_without_the_part_along_the_weights']['mean']:+.4f}")
    print(f"  a move with the weights at its start: mean {trunk['move_with_the_weights']['mean']:+.4f} "
          f"({trunk['move_with_the_weights']['min']:+.4f} to {trunk['move_with_the_weights']['max']:+.4f}); "
          f"the weights' norm {norms_of_weights[0]:.3f} -> {norms_of_weights[-1]:.3f}")
    for title in ("by_kind", "by_layer"):
        print(title)
        for label, cell in sorted(out[title].items()):
            c = cell["cosine"]
            cos = f"{c['mean']:+.4f} +- {c['se']:.4f}" if c.get("n") else "none"
            print(f"  {label:32s} weights {cell['share_of_the_weights']:6.1%}  squared moves "
                  f"{cell['share_of_the_squared_moves']:6.1%}  shared part {cell['share_of_the_shared_part']:6.1%}  "
                  f"cosine {cos}")
    if args.out:
        args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
